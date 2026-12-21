//! Qwen4 ("D97 Everywhere", Option A) static-bill arena planning, dry probes, and Cooler execution wrappers.
//! Both narrow decode/verify/MTP/sample passes and wide prefill/vision-encode passes execute over one shared
//! Metal arena region (`plan_region`) sized at load by worst-case dry probes.
const std = @import("std");
const mlx = @import("../mlx.zig");
const core = @import("../tensor/core.zig");
const arena_host = @import("../tensor/plan/arena_host.zig");
const plan = @import("../tensor/plan/plan_api.zig");
const plan_trace = @import("../tensor/plan/plan_trace.zig");
const kv_cache = @import("../kv_cache.zig");
const ssm_cache = @import("../ssm_cache.zig");
const kv_quant = @import("../kv_quant.zig");
const expert_stream = @import("../expert_stream.zig");
const log = @import("../log.zig");
const mrope = @import("../mrope.zig");
const mtp_mod = @import("../mtp.zig");
const prefill_plan = @import("../prefill_plan.zig");
const sampler = @import("../sampler.zig");
const spec_types = @import("../spec_types.zig");
const trunk_mod = @import("../trunk.zig");
const qwen4_forward = @import("qwen4_forward.zig");
const qwen4_common = @import("qwen4_common.zig");
const qwen4_mtp = @import("qwen4_mtp.zig");
const qwen4_plan_exec = @import("qwen4_plan_exec.zig");
const qwen4_qsa_gather = @import("qwen4_qsa_gather.zig");
const qwen4_ssm_group = @import("qwen4_ssm_group.zig");
const qwen4_store = @import("qwen4_store.zig");
const qwen4_sample_plan = @import("qwen4_sample_plan.zig");
const qwen4_encode_plan = @import("qwen4_encode_plan.zig");
const qwen_vision = @import("qwen_vision.zig");
const manifest = @import("../pipeline_manifest.zig");
const cooler_pipelines = @import("../arch/cooler_pipelines.zig");
const exl3 = @import("sushi_exl3");
const expectError = @import("../test_expect.zig").expectError;

const Trunk = trunk_mod.Trunk;
const KVCache = kv_cache.KVCache;
const SSMCacheEntry = ssm_cache.SSMCacheEntry;
const ForwardCtx = trunk_mod.ForwardCtx;
const KVQuantConfig = kv_quant.KVQuantConfig;
const MAX_BATCH_ROWS = trunk_mod.MAX_BATCH_ROWS;
const Arr = mlx.mlx_array;

pub const ids_slots = qwen4_plan_exec.ids_slots;
pub const verify_logits_slots = qwen4_plan_exec.verify_logits_slots;
pub const hidden_slots = qwen4_plan_exec.hidden_slots;
pub const hidden_all_slots = qwen4_plan_exec.hidden_all_slots;
pub const capture_layers_slots = qwen4_plan_exec.capture_layers_slots;
pub const mtp_stream_slots = qwen4_plan_exec.mtp_stream_slots;
pub const draft_tok_slots = qwen4_plan_exec.draft_tok_slots;
pub const shortlist_slots = qwen4_plan_exec.shortlist_slots;
pub const glue_i32_slots = qwen4_plan_exec.glue_i32_slots;
pub const glue_i64_slots = qwen4_plan_exec.glue_i64_slots;
pub const glue_u32_slots = qwen4_plan_exec.glue_u32_slots;
pub const glue_f32_small_slots = qwen4_plan_exec.glue_f32_small_slots;
pub const glue_f32_vocab_slots = qwen4_plan_exec.glue_f32_vocab_slots;
pub const glue_f32_verify_slots = qwen4_plan_exec.glue_f32_verify_slots;
pub const glue_bf16_small_slots = qwen4_plan_exec.glue_bf16_small_slots;
pub const glue_bf16_slots = qwen4_plan_exec.glue_bf16_slots;

pub const ArenaHost = qwen4_plan_exec.ArenaHost;
pub const BorrowMode = qwen4_plan_exec.BorrowMode;

pub const Encode = struct {
    tower: *qwen_vision.QwenVision,
    max_patches: u64,
};

pub const SampleState = qwen4_plan_exec.SampleState;
pub const Plans = qwen4_plan_exec.Plans;
pub const Exec = qwen4_plan_exec.Exec;
pub const narrowMaxRows = qwen4_plan_exec.narrowMaxRows;
pub const beginExec = qwen4_plan_exec.beginExec;
pub const endExec = qwen4_plan_exec.endExec;
pub const abortExec = qwen4_plan_exec.abortExec;
pub const logExecRefusal = qwen4_plan_exec.logExecRefusal;
pub const idsInput = qwen4_plan_exec.idsInput;
pub const keepInFixedSlice = qwen4_plan_exec.keepInFixedSlice;
pub const keepInFixed = qwen4_plan_exec.keepInFixed;
pub const keepInFixedOne = qwen4_plan_exec.keepInFixedOne;
pub const keepMtpStream = qwen4_plan_exec.keepMtpStream;
pub const keepMtpMixed = qwen4_plan_exec.keepMtpMixed;
pub const keepMtpLogits = qwen4_plan_exec.keepMtpLogits;
pub const keepCaptureLayer = qwen4_plan_exec.keepCaptureLayer;
pub const keepGlue = qwen4_plan_exec.keepGlue;
pub const keepShortlist = qwen4_plan_exec.keepShortlist;
const clearExecCaches = qwen4_plan_exec.clearExecCaches;

// ── Dry Slot & Probe Harness ───────────────────────────────────────────────────

const DrySlot = struct {
    gpa: std.mem.Allocator,
    cache: KVCache,
    off: usize = 0,
    entries: []SSMCacheEntry,
    ctx: ForwardCtx = undefined,
    head: ?*qwen4_mtp.Qwen4MtpState = null,
    head_live: qwen4_common.Qwen4MtpLive = undefined,
    reserved: bool = false,

    fn init(xfm: *Trunk, gpa: std.mem.Allocator, kv: KVQuantConfig, has_mtp: bool) !*DrySlot {
        const n_layers: u32 = xfm.config.num_hidden_layers;
        const sl = try gpa.create(DrySlot);
        errdefer gpa.destroy(sl);
        var cache = try KVCache.initWithConfig(gpa, n_layers, kv);
        errdefer cache.deinit();
        const entries = try gpa.alloc(SSMCacheEntry, n_layers);
        errdefer gpa.free(entries);
        for (entries) |*e| e.* = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = false };
        var head: ?*qwen4_mtp.Qwen4MtpState = null;
        if (has_mtp) {
            const hst = try gpa.create(qwen4_mtp.Qwen4MtpState);
            errdefer gpa.destroy(hst);
            hst.* = try qwen4_mtp.qwen4MtpStateNew(xfm);
            head = hst;
        }
        sl.* = .{
            .gpa = gpa,
            .cache = cache,
            .entries = entries,
            .head = head,
        };
        sl.ctx = .{
            .cache = &sl.cache,
            .moe_seq_offset = &sl.off,
            .ssm_entries = sl.entries,
            .capture_hidden = null,
            .vision_embeddings = null,
        };
        if (sl.head) |h| sl.head_live = qwen4_mtp.qwen4MtpLiveState(h);
        return sl;
    }

    fn deinit(sl: *DrySlot) void {
        if (sl.ctx.arch_ctx.qwen4.qsa_blocks.ctx != null) _ = mlx.mlx_array_free(sl.ctx.arch_ctx.qwen4.qsa_blocks);
        if (sl.ctx.arch_ctx.qwen4.qsa_mask.ctx != null) _ = mlx.mlx_array_free(sl.ctx.arch_ctx.qwen4.qsa_mask);
        if (sl.head) |h| {
            h.deinit();
            sl.gpa.destroy(h);
        }
        for (sl.entries) |*e| {
            ssm_cache.ssmFreeSpecCapture(e);
            ssm_cache.ssmFreeFixed(e);
            if (e.conv_state.ctx != null) _ = mlx.mlx_array_free(e.conv_state);
            if (e.ssm_state.ctx != null) _ = mlx.mlx_array_free(e.ssm_state);
            @import("qwen4_qsa_state.zig").ssmFreeQsaState(e);
        }
        sl.gpa.free(sl.entries);
        sl.cache.deinit();
        sl.gpa.destroy(sl);
    }

    fn localMtpCap(xfm: *const Trunk) ?usize {
        const rt = xfm.arch_state.qwen4.kv_offload orelse return null;
        if (rt.mtp_layer_ord != null) return null;
        return if (xfm.config.indexer_budget > 0) @as(usize, xfm.config.indexer_budget) else 2048;
    }

    /// Initializes persistent fixed buffers (once per slot) & resets/reseeds KV/QSA/SSM/PLE metadata
    /// to logical depth `n` inside an isolated dry state pass (`0 MB` Metal memory).
    fn seedAt(sl: *DrySlot, xfm: *Trunk, reach: usize, n: usize, probe_rows: usize) !void {
        if (!sl.reserved) {
            try qwen4_store.reserveFor(xfm, &sl.cache, sl.entries, reach, if (sl.head != null) &sl.head_live else null);
            sl.reserved = true;
        }
        if (sl.ctx.arch_ctx.qwen4.qsa_blocks.ctx != null) {
            _ = mlx.mlx_array_free(sl.ctx.arch_ctx.qwen4.qsa_blocks);
            sl.ctx.arch_ctx.qwen4.qsa_blocks = .{ .ctx = null };
        }
        if (sl.ctx.arch_ctx.qwen4.qsa_mask.ctx != null) {
            _ = mlx.mlx_array_free(sl.ctx.arch_ctx.qwen4.qsa_mask);
            sl.ctx.arch_ctx.qwen4.qsa_mask = .{ .ctx = null };
        }
        sl.off = n;
        sl.cache.step = n;
        const ml = xfm.moe_layers orelse return;
        const n_layers: usize = @min(@as(usize, xfm.config.num_hidden_layers), ml.len);
        const cfg = &xfm.config;
        const s = xfm.s;
        const idx_hd: c_int = @intCast(cfg.indexer_head_dim);
        const qsa_ratio: c_int = @intCast(@max(cfg.indexer_compress_ratio, 1));
        const qsa_keep: c_int = @min(@as(c_int, @intCast(n)), trunk_mod.QSA_RING_ROWS);
        const nb: c_int = @divTrunc(@as(c_int, @intCast(n)), qsa_ratio);
        const dk: c_int = @intCast(cfg.linear_key_head_dim);
        const dv: c_int = @intCast(cfg.linear_value_head_dim);
        const hk: c_int = @intCast(cfg.linear_num_key_heads);
        const hv: c_int = @intCast(cfg.linear_num_value_heads);
        const conv_dim: c_int = dk * hk * 2 + dv * hv;
        const km1: c_int = @intCast(@max(cfg.linear_conv_kernel_dim, 1) - 1);
        const ple_state_len: c_int = @intCast((cfg.ple_conv_kernel -| 1) * cfg.ngram_size);
        const hc_hidden: c_int = @intCast(cfg.hc_count * cfg.hidden_size);
        const qsa_st = @import("qwen4_qsa_state.zig");

        for (ml[0..n_layers], 0..) |*lw, li| {
            var e = &sl.entries[li];
            ssm_cache.ssmFreeSpecCapture(e);
            switch (lw.attn) {
                .full => |*fa| {
                    sl.cache.entries[li].offset = n;
                    if (fa.idx_qk_w.ctx != null and idx_hd > 0) {
                        const qa = qsa_st.qsaAccel(e);
                        e.qsa_ratio = qsa_ratio;
                        e.qsa_hist_rows = @intCast(n);
                        freeAndNull(&e.aux_state);
                        freeAndNull(&e.qsa_pooled);
                        freeAndNull(&qa.score_bank);
                        qa.key_rows = 0;
                        qa.pooled_blocks = 0;
                        qa.score_blocks = 0;
                        if (qsa_keep > 0) {
                            try reslice3(qa.key_buf.array, &e.aux_state, qsa_keep, 1, s);
                            qa.key_rows = qsa_keep;
                        }
                        if (nb > 0) {
                            try reslice3(qa.pooled_buf.array, &e.qsa_pooled, nb, 1, s);
                            qa.pooled_blocks = nb;
                        }
                        if (qa.score_buf.array.ctx != null and nb > 0) {
                            try reslice4(qa.score_buf.array, &qa.score_bank, nb, 3, s);
                            qa.score_blocks = nb;
                        }
                    }
                },
                .linear => {
                    freeAndNull(&e.conv_state);
                    freeAndNull(&e.ssm_state);
                    freeAndNull(&e.aux_state);
                    e.conv_turn = 0;
                    e.ssm_turn = 0;
                    e.ple_turn = 0;
                    e.initialized = false;
                    e.ple_prev_valid = false;
                    if (n > 0) {
                        e.initialized = true;
                        e.conv_state = try sliceAs(e.conv_fixed[0].?, &.{ 1, km1, conv_dim }, s);
                        e.ssm_state = try sliceAs(e.ssm_fixed[0].?, &.{ 1, hv, dv, dk }, s);
                        if (lw.ple != null) {
                            e.aux_state = try sliceAs(e.ple_fixed[0].?, &.{ 1, ple_state_len, hc_hidden }, s);
                            e.ple_prev_valid = true;
                        }
                    }
                },
            }
        }
        // Seed extra-pass GDN & QSA slots when loop is active so dry probes measure the exact looped arena peak.
        if (xfm.arch_state.qwen4.loop) |lp| if (lp.isActive()) {
            const cs: usize = @min(@as(usize, lp.meta.core_start), n_layers);
            const ce: usize = @min(@as(usize, lp.meta.core_end), n_layers);
            for (cs..ce) |li| {
                const le = qsa_st.loopExtraOf(&sl.entries[li]) orelse continue;
                switch (ml[li].attn) {
                    .full => |*fa| {
                        if (le.extra_kv) |*ekv| {
                            ekv.step = n;
                            for (ekv.entries) |*ke| ke.offset = n;
                        }
                        if (fa.idx_qk_w.ctx != null and idx_hd > 0) {
                            for (le.extra_ssm) |*xe| {
                                ssm_cache.ssmFreeSpecCapture(xe);
                                const qa = qsa_st.qsaAccel(xe);
                                xe.qsa_ratio = qsa_ratio;
                                xe.qsa_hist_rows = @intCast(n);
                                freeAndNull(&xe.aux_state);
                                freeAndNull(&xe.qsa_pooled);
                                freeAndNull(&qa.score_bank);
                                qa.key_rows = 0;
                                qa.pooled_blocks = 0;
                                qa.score_blocks = 0;
                                if (qsa_keep > 0) {
                                    try reslice3(qa.key_buf.array, &xe.aux_state, qsa_keep, 1, s);
                                    qa.key_rows = qsa_keep;
                                }
                                if (nb > 0) {
                                    try reslice3(qa.pooled_buf.array, &xe.qsa_pooled, nb, 1, s);
                                    qa.pooled_blocks = nb;
                                }
                                if (qa.score_buf.array.ctx != null and nb > 0) {
                                    try reslice4(qa.score_buf.array, &qa.score_bank, nb, 3, s);
                                    qa.score_blocks = nb;
                                }
                            }
                        }
                    },
                    .linear => {
                        for (le.extra_ssm) |*xe| {
                            ssm_cache.ssmFreeSpecCapture(xe);
                            freeAndNull(&xe.conv_state);
                            freeAndNull(&xe.ssm_state);
                            xe.conv_turn = 0;
                            xe.ssm_turn = 0;
                            xe.ple_turn = 0;
                            xe.initialized = false;
                            if (n > 0) {
                                xe.initialized = true;
                                xe.conv_state = try sliceAs(xe.conv_fixed[0].?, &.{ 1, km1, conv_dim }, s);
                                xe.ssm_state = try sliceAs(xe.ssm_fixed[0].?, &.{ 1, hv, dv, dk }, s);
                            }
                        }
                    },
                }
            }
        };
        if (sl.head) |h| {
            ssm_cache.ssmFreeSpecCapture(&h.entry);
            const hqa = qsa_st.qsaAccel(&h.entry);
            freeAndNull(&h.entry.aux_state);
            freeAndNull(&h.entry.qsa_pooled);
            freeAndNull(&hqa.score_bank);
            hqa.key_rows = 0;
            hqa.pooled_blocks = 0;
            hqa.score_blocks = 0;
            const head_n = if (localMtpCap(xfm)) |cap| @min(n, cap -| probe_rows) else n;
            if (head_n > 0) {
                const hl = @max(head_n, 1);
                h.seq_offset = hl;
                h.pos_base = 0;
                h.cache.step = hl;
                h.cache.entries[cfg.num_hidden_layers].offset = hl;
                h.entry.qsa_ratio = qsa_ratio;
                h.entry.qsa_hist_rows = @intCast(hl);
                const hq: c_int = @min(@as(c_int, @intCast(hl)), trunk_mod.QSA_RING_ROWS);
                const hnb: c_int = @divTrunc(@as(c_int, @intCast(hl)), qsa_ratio);
                if (hq > 0) {
                    try reslice3(hqa.key_buf.array, &h.entry.aux_state, hq, 1, s);
                    hqa.key_rows = hq;
                }
                if (hnb > 0) {
                    try reslice3(hqa.pooled_buf.array, &h.entry.qsa_pooled, hnb, 1, s);
                    hqa.pooled_blocks = hnb;
                }
                if (hqa.score_buf.array.ctx != null and hnb > 0) {
                    try reslice4(hqa.score_buf.array, &hqa.score_bank, hnb, 3, s);
                    hqa.score_blocks = hnb;
                }
            } else {
                h.seq_offset = 0;
                h.pos_base = 0;
                h.cache.step = 0;
                h.cache.entries[cfg.num_hidden_layers].offset = 0;
                h.entry.qsa_ratio = qsa_ratio;
                h.entry.qsa_hist_rows = 0;
            }
        }
    }
};

fn freeAndNull(arr: *Arr) void {
    if (arr.ctx != null) {
        _ = mlx.mlx_array_free(arr.*);
        arr.* = .{ .ctx = null };
    }
}

fn sliceAs(flat_buf: Arr, shape: []const c_int, s: mlx.mlx_stream) !Arr {
    var total: c_int = 1;
    for (shape) |d| total *= d;
    var head = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(head);
    try mlx.check(mlx.mlx_slice(&head, flat_buf, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ total, 1 }, 2, &[_]c_int{ 1, 1 }, 2, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_reshape(&out, head, shape.ptr, shape.len, s));
    return out;
}

fn reslice3(buf: Arr, view: *Arr, count: c_int, axis: usize, s: mlx.mlx_stream) !void {
    if (view.ctx != null) _ = mlx.mlx_array_free(view.*);
    view.* = .{ .ctx = null };
    const sh = mlx.getShape(buf);
    var stop = [_]c_int{ sh[0], sh[1], sh[2] };
    stop[axis] = count;
    view.* = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_slice(view, buf, &[_]c_int{ 0, 0, 0 }, 3, &stop, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
}

fn reslice4(buf: Arr, view: *Arr, count: c_int, axis: usize, s: mlx.mlx_stream) !void {
    if (view.ctx != null) _ = mlx.mlx_array_free(view.*);
    view.* = .{ .ctx = null };
    const sh = mlx.getShape(buf);
    var stop = [_]c_int{ sh[0], sh[1], sh[2], sh[3] };
    stop[axis] = count;
    view.* = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_slice(view, buf, &[_]c_int{ 0, 0, 0, 0 }, 4, &stop, 4, &[_]c_int{ 1, 1, 1, 1 }, 4, s));
}

const ProbeKind = enum {
    decode,
    verify,
    rollback,
    mtp_head,
    mtp_history,
    draft_select,
    decode_rows,
    decode_padded,
    verify_rows,
    mtp_batch,
    glue_ops,
    wide,
};

const Probe = struct {
    kind: ProbeKind,
    rows: usize = 1,
    n: usize = 0,
    batch_n: usize = 1,
    skip_lm_head: bool = false,
    capture_hidden: bool = false,
    capture_hidden_all: bool = false,
    capture_stream: bool = false,
    capture_layers: bool = false,
    capture_ssm_seq: bool = false,
    accepted: u32 = 0,
    has_img: bool = false,
    has_mrope: bool = false,
    tok_i64: bool = false,
    mtp_project: qwen4_mtp.Qwen4MtpProject = .last_row,
};

pub const Passes = plan.probe.Passes;

fn dryMropeTotal(probe: Probe) usize {
    return if (probe.rows > 1) probe.n + probe.rows else if (probe.n == 0) 1 else @min(probe.n, 64);
}

fn fillDryMropePos(buf: []i32, mrope_total: usize) void {
    for (0..3) |axis| {
        const dst = buf[axis * mrope_total ..][0..mrope_total];
        for (dst, 0..) |*slot, i| slot.* = @intCast(i);
    }
}

fn runOneDryProbe(xfm: *Trunk, p: *Plans, gpa: std.mem.Allocator, probe: Probe, fill: core.Fill, driver: *plan.Driver) !plan_trace.Trace {
    const s = xfm.s;
    const cfg = &xfm.config;
    const n_slots: usize = if (probe.kind == .decode_rows or probe.kind == .decode_padded or probe.kind == .verify_rows or probe.kind == .mtp_batch) probe.batch_n else 1;
    var slots: [MAX_BATCH_ROWS]*DrySlot = undefined;
    var made_slots: usize = 0;
    defer for (slots[0..made_slots]) |sl| sl.deinit();
    defer if (probe.kind == .decode_padded) {
        ssm_cache.ssmUnbindAll(&xfm.arch_state.qwen4.ssm_group);
        xfm.arch_state.qwen4.ssm_group.clear();
    };

    const old_offset = xfm.moe_seq_offset;
    defer xfm.moe_seq_offset = old_offset;
    xfm.moe_seq_offset = probe.n;

    const saved_fixed = p.takeFixedSnapshot();
    defer {
        p.freeFixedBlocks();
        p.restoreFixedSnapshot(saved_fixed);
    }
    const prev_dry_logits_cap = qwen4_plan_exec.dry_logits_cap;
    qwen4_plan_exec.dry_logits_cap = saved_fixed.logits_rows;
    defer qwen4_plan_exec.dry_logits_cap = prev_dry_logits_cap;

    var tok_ids_arr = mlx.mlx_array{ .ctx = null };
    defer if (tok_ids_arr.ctx != null) {
        _ = mlx.mlx_array_free(tok_ids_arr);
    };
    var mtp_stream_in = mlx.mlx_array{ .ctx = null };
    defer if (mtp_stream_in.ctx != null) {
        _ = mlx.mlx_array_free(mtp_stream_in);
    };
    var vision_emb = mlx.mlx_array{ .ctx = null };
    defer if (vision_emb.ctx != null) {
        _ = mlx.mlx_array_free(vision_emb);
    };

    {
        var rec = plan.Recorder.begin(gpa);
        defer rec.deinit();
        var prep_driver: plan.Driver = .{ .gpa = gpa };
        defer prep_driver.deinit();
        try core.beginRecording(.{ .dry = .{ .driver = &prep_driver } }, &rec);
        defer core.endRecording() catch {};
        qwen4_plan_exec.ownExecCaches(xfm);
        defer clearExecCaches(xfm);

        for (0..n_slots) |i| {
            slots[i] = try DrySlot.init(xfm, gpa, p.kv, p.has_mtp);
            made_slots += 1;
            try slots[i].seedAt(xfm, p.reach, probe.n, probe.rows);
        }
        if (probe.kind == .decode_padded) {
            const ml = xfm.moe_layers orelse return error.BatchedGdnRequiresMoeLayers;
            const kinds = try gpa.alloc(trunk_mod.SsmMergeKind, ml.len);
            defer gpa.free(kinds);
            for (ml, 0..) |*lw, l| kinds[l] = .{ .linear = lw.is_linear, .ple = lw.ple != null };
            var ctxs_prep: [MAX_BATCH_ROWS]*ForwardCtx = undefined;
            for (0..n_slots) |i| ctxs_prep[i] = &slots[i].ctx;
            xfm.arch_state.qwen4.ssm_group.allocator = gpa;
            _ = try qwen4_ssm_group.ssmBindTickState(gpa, s, &xfm.arch_state.qwen4.ssm_group, ctxs_prep[0..n_slots], kinds, true);
            try qwen4_store.reserveGroupFor(xfm, xfm.arch_state.qwen4.ssm_group.layers, n_slots);
        }
        p.wide_rows_cap = @max(p.wide_rows_cap, @as(c_int, @intCast(probe.rows)));
        if (!probe.skip_lm_head and probe.kind == .wide and probe.rows <= @as(usize, @intCast(@max(saved_fixed.logits_rows, 1)))) {
            p.logits_rows = @max(p.logits_rows, @as(c_int, @intCast(probe.rows)));
        }
        try p.makeLogitsBlocks(xfm);
        try p.makeIdsBlock(xfm);
        try p.makePassFixed(xfm);

        const id_data = try gpa.alloc(i32, probe.rows);
        defer gpa.free(id_data);
        @memset(id_data, 1);
        if (probe.has_img and cfg.image_token_id != 0 and probe.rows > 4) {
            const img_id: i32 = @intCast(cfg.image_token_id);
            id_data[1] = img_id;
            id_data[2] = img_id;
            try mlx.check(mlx.engine.freshArray(&vision_emb, &[_]c_int{ 1, 2, @intCast(cfg.hidden_size) }, .bfloat16));
        }
        tok_ids_arr = try mlx.newData(id_data.ptr, &[_]c_int{ 1, @intCast(probe.rows) }, .int32);
        if (p.has_mtp) {
            try mlx.check(mlx.engine.freshArray(&mtp_stream_in, &[_]c_int{ 1, @intCast(probe.rows), @intCast(cfg.hc_count * cfg.hidden_size) }, .bfloat16));
        }
        if (probe.kind == .rollback) {
            // Prepare spec capture arrays by seeding verify first
            const gs = try @import("sushi_exl3").linear.GemmScope.begin();
            defer gs.end();
            slots[0].ctx.capture_ssm_seq = true;
            defer slots[0].ctx.capture_ssm_seq = false;
            const verify_toks = try gpa.alloc(i32, probe.rows);
            defer gpa.free(verify_toks);
            @memset(verify_toks, 1);
            const v_arr = try mlx.newData(verify_toks.ptr, &[_]c_int{ 1, @intCast(probe.rows) }, .int32);
            defer _ = mlx.mlx_array_free(v_arr);
            _ = mlx.mlx_array_free(try qwen4_forward.forwardQwen4With(xfm, &slots[0].ctx, v_arr));
        }
    }

    var mrope_pos: []i32 = &.{};
    defer if (mrope_pos.len > 0) gpa.free(mrope_pos);
    var mrope_ctx: ?mrope.PositionContext = null;
    if (probe.has_mrope and cfg.mrope_section[0] != 0) {
        const mrope_total = dryMropeTotal(probe);
        mrope_pos = try gpa.alloc(i32, 3 * mrope_total);
        fillDryMropePos(mrope_pos, mrope_total);
        mrope_ctx = .{ .pos = mrope_pos, .total = mrope_total, .delta = 0 };
    }

    var rec = plan.Recorder.begin(gpa);
    defer rec.deinit();
    {
        try core.beginRecording(.{ .dry = .{ .driver = driver, .fill = fill } }, &rec);
        defer core.endRecording() catch {};
        qwen4_plan_exec.ownExecCaches(xfm);
        defer clearExecCaches(xfm);
        const gs = try @import("sushi_exl3").linear.GemmScope.begin();
        defer gs.end();
        try execDryProbeBody(xfm, p, gpa, probe, slots[0..n_slots], tok_ids_arr, mtp_stream_in, vision_emb, mrope_ctx);
    }
    return rec.end() catch |e| {
        if (e == error.PlanEscape) {
            const at = rec.escape.?;
            log.err("[qwen4-plan] PlanEscape in {t} rows={d} n={d} at ordinal {d} ({d} B, host={}, external={})\n", .{ probe.kind, probe.rows, probe.n, at, rec.asks.items[at].bytes, rec.asks.items[at].host, rec.asks.items[at].external });
        }
        return e;
    };
}

fn execDryProbeBody(
    xfm: *Trunk,
    _: *Plans,
    gpa: std.mem.Allocator,
    probe: Probe,
    slots: []*DrySlot,
    tok_ids_arr: Arr,
    mtp_stream_in: Arr,
    vision_emb: Arr,
    mrope_ctx: ?mrope.PositionContext,
) !void {
    const s = xfm.s;
    const cfg = &xfm.config;
    const n_slots = slots.len;
    switch (probe.kind) {
        .decode, .verify, .wide => {
            var hidden_cap: Arr = .{ .ctx = null };
            var hidden_all_cap: Arr = .{ .ctx = null };
            var stream_cap: Arr = .{ .ctx = null };
            defer {
                freeAndNull(&hidden_cap);
                freeAndNull(&hidden_all_cap);
                freeAndNull(&stream_cap);
            }
            const ctx = &slots[0].ctx;
            ctx.capture_ssm_seq = (probe.kind == .verify) or probe.capture_ssm_seq;
            ctx.skip_lm_head = probe.skip_lm_head;
            defer {
                ctx.capture_ssm_seq = false;
                ctx.skip_lm_head = false;
            }
            if (probe.capture_hidden) ctx.capture_hidden = &hidden_cap;
            if (probe.capture_hidden_all) ctx.capture_hidden_all = &hidden_all_cap;
            if (probe.capture_stream) ctx.arch_ctx.qwen4.capture_stream_all = &stream_cap;
            const cap_ids = [_]u32{0};
            var cap_out = [_]Arr{mlx.mlx_array_new()};
            defer _ = mlx.mlx_array_free(cap_out[0]);
            var cl: trunk_mod.CaptureLayers = .{ .ids = &cap_ids, .out = &cap_out, .hc_mean = cfg.hc_count };
            if (probe.capture_layers) ctx.capture_layers = &cl;
            if (probe.has_img and vision_emb.ctx != null) ctx.vision_embeddings = vision_emb;
            if (mrope_ctx) |mc| ctx.arch_ctx.qwen4.setMrope(mc.pos, mc.total, mc.delta);
            defer {
                ctx.capture_hidden = null;
                ctx.capture_hidden_all = null;
                ctx.arch_ctx.qwen4.capture_stream_all = null;
                ctx.capture_layers = null;
                ctx.vision_embeddings = null;
                if (mrope_ctx != null) ctx.arch_ctx.qwen4.setMrope(null, 0, 0);
            }
            const lg = try qwen4_forward.forwardQwen4With(xfm, ctx, tok_ids_arr);
            _ = mlx.mlx_array_free(lg);
        },
        .rollback => {
            for (slots[0].entries) |*e| {
                if (ssm_cache.ssmHasSpecCapture(e)) {
                    try trunk_mod.ssmRollbackFromCapture(e, probe.accepted, @intCast(probe.rows), s);
                }
            }
        },
        .mtp_head => {
            const out = try qwen4_mtp.qwen4MtpForwardOn(xfm, slots[0].head.?, mtp_stream_in, tok_ids_arr, @intCast(slots[0].head.?.pos_base + @as(c_int, @intCast(slots[0].head.?.seq_offset))), mrope_ctx, probe.mtp_project);
            if (out.logits.ctx != null) _ = mlx.mlx_array_free(out.logits);
            if (out.stream.ctx != null) _ = mlx.mlx_array_free(out.stream);
            if (out.mixed.ctx != null) _ = mlx.mlx_array_free(out.mixed);
        },
        .mtp_history => {
            const out = try qwen4_mtp.qwen4MtpForwardOn(xfm, slots[0].head.?, mtp_stream_in, tok_ids_arr, @intCast(slots[0].head.?.pos_base + @as(c_int, @intCast(slots[0].head.?.seq_offset))), mrope_ctx, .none);
            if (out.logits.ctx != null) _ = mlx.mlx_array_free(out.logits);
            if (out.stream.ctx != null) _ = mlx.mlx_array_free(out.stream);
            if (out.mixed.ctx != null) _ = mlx.mlx_array_free(out.mixed);
        },
        .draft_select => {
            var mixed_one = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(mixed_one);
            try mlx.check(mlx.engine.freshArray(&mixed_one, &[_]c_int{ 1, 1, @intCast(cfg.hidden_size) }, .bfloat16));
            const ds = try qwen4_mtp.qwen4DraftSelect(xfm, mixed_one, xfm.suppress_mask);
            _ = mlx.mlx_array_free(ds);
            if (try qwen4_mtp.qwen4DraftShortlist(xfm, mixed_one, xfm.suppress_mask)) |sl_c| {
                var sl = sl_c;
                sl.deinit();
            }
        },
        .decode_rows => {
            var ctxs: [MAX_BATCH_ROWS]*ForwardCtx = undefined;
            var toks: [MAX_BATCH_ROWS]u32 = @splat(1);
            for (0..n_slots) |i| ctxs[i] = &slots[i].ctx;
            var h_out: ?[]Arr = null;
            const lgs = try qwen4_forward.forwardQwen4DecodeRows(xfm, toks[0..n_slots], ctxs[0..n_slots], if (probe.capture_hidden) &h_out else null);
            for (lgs) |a| _ = mlx.mlx_array_free(a);
            xfm.allocator.free(lgs);
            if (h_out) |hs| {
                for (hs) |a| _ = mlx.mlx_array_free(a);
                xfm.allocator.free(hs);
            }
        },
        .decode_padded => {
            var ctxs: [MAX_BATCH_ROWS]*ForwardCtx = undefined;
            var toks: [MAX_BATCH_ROWS]u32 = @splat(1);
            var offs: [MAX_BATCH_ROWS]u32 = @splat(@intCast(probe.n));
            for (0..n_slots) |i| ctxs[i] = &slots[i].ctx;
            var h_out: ?[]Arr = null;
            const lgs = try qwen4_forward.forwardMoeBatchedDecode(xfm, toks[0..n_slots], ctxs[0..n_slots], offs[0..n_slots], if (probe.capture_hidden) &h_out else null);
            for (lgs) |a| _ = mlx.mlx_array_free(a);
            xfm.allocator.free(lgs);
            if (h_out) |hs| {
                for (hs) |a| _ = mlx.mlx_array_free(a);
                xfm.allocator.free(hs);
            }
        },
        .verify_rows => {
            var ctxs: [MAX_BATCH_ROWS]*ForwardCtx = undefined;
            var tok_rows: [MAX_BATCH_ROWS]Arr = undefined;
            var lgs: [MAX_BATCH_ROWS]Arr = undefined;
            var lasts: [MAX_BATCH_ROWS]Arr = undefined;
            var alls: [MAX_BATCH_ROWS]Arr = undefined;
            for (0..n_slots) |i| {
                ctxs[i] = &slots[i].ctx;
                tok_rows[i] = tok_ids_arr;
            }
            try qwen4_forward.forwardQwen4VerifyRows(xfm, tok_rows[0..n_slots], ctxs[0..n_slots], lgs[0..n_slots], lasts[0..n_slots], alls[0..n_slots]);
            xfm.releaseJoinedVerifyLogits();
            for (0..n_slots) |i| {
                _ = mlx.mlx_array_free(lgs[i]);
                _ = mlx.mlx_array_free(lasts[i]);
                _ = mlx.mlx_array_free(alls[i]);
            }
        },
        .mtp_batch => {
            var brows: [MAX_BATCH_ROWS]qwen4_mtp.Qwen4MtpBatchRow = undefined;
            for (0..n_slots) |i| {
                brows[i] = .{
                    .st = slots[i].head.?,
                    .stream = mtp_stream_in,
                    .token_ids = tok_ids_arr,
                    .pos_offset = @intCast(slots[i].head.?.pos_base + @as(c_int, @intCast(slots[i].head.?.seq_offset))),
                };
            }
            const proj = if (probe.mtp_project == .none) qwen4_mtp.Qwen4MtpProject.mixed_last_row else probe.mtp_project;
            const outs = try qwen4_mtp.qwen4MtpForwardBatched(xfm, brows[0..n_slots], proj, 1);
            for (outs) |out| {
                if (out.logits.ctx != null) _ = mlx.mlx_array_free(out.logits);
                if (out.stream.ctx != null) _ = mlx.mlx_array_free(out.stream);
                if (out.mixed.ctx != null) _ = mlx.mlx_array_free(out.mixed);
            }
            xfm.allocator.free(outs);
            var stacked_x = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(stacked_x);
            try mlx.check(mlx.engine.freshArray(&stacked_x, &[_]c_int{ @intCast(n_slots), 1, @intCast(cfg.hidden_size) }, .bfloat16));
            const ids_b = try qwen4_mtp.qwen4DraftSelectBatched(xfm, stacked_x, xfm.suppress_mask);
            _ = mlx.mlx_array_free(ids_b);
            var s_out: [MAX_BATCH_ROWS]mtp_mod.Shortlist = undefined;
            if (try qwen4_mtp.qwen4DraftShortlistsBatched(xfm, stacked_x, xfm.suppress_mask, s_out[0..n_slots])) {
                for (s_out[0..n_slots]) |*sl| sl.deinit();
            }
        },
        .glue_ops => {
            const vocab: c_int = @intCast(cfg.vocab_size);
            const m_drafts: usize = @min(probe.rows, mtp_mod.MAX_DEPTH);
            var v_logits = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(v_logits);
            try mlx.check(mlx.engine.freshArray(&v_logits, &[_]c_int{ 1, @intCast(m_drafts + 1), vocab }, .bfloat16));
            var argm = try spec_types.verifyArgmax(v_logits, xfm.suppress_mask, s);
            argm.deinit();
            var d_logits = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(d_logits);
            try mlx.check(mlx.engine.freshArray(&d_logits, &[_]c_int{ 1, 1, vocab }, .bfloat16));
            const sp = sampler.SamplingParams{ .temperature = 0.8, .top_k = 40, .top_p = 0.9, .min_p = 0.05, .repeat_penalty = 1.1, .presence_penalty = 0.5, .draw_root = 1, .draw = 1, .suppress_mask = xfm.suppress_mask };
            const prop = try sampler.logitsStepProposal(d_logits, sp, s);
            _ = mlx.mlx_array_free(prop.q);
            const conf = try @import("../mtp_round.zig").draftConfidenceGraph(d_logits, prop.id, s);
            _ = mlx.mlx_array_free(conf);
            _ = mlx.mlx_array_free(prop.id);
            {
                var d_ids: [mtp_mod.MAX_DEPTH]Arr = undefined;
                for (0..m_drafts) |k| {
                    d_ids[k] = mlx.mlx_array_new();
                    try mlx.check(mlx.engine.freshArray(&d_ids[k], &[_]c_int{1}, .int32));
                }
                defer for (0..m_drafts) |k| {
                    _ = mlx.mlx_array_free(d_ids[k]);
                };
                const probs_all = try sampler.probsAllPositions(v_logits, sp, s);
                defer _ = mlx.mlx_array_free(probs_all);
                const bg = try @import("../mtp_round.zig").mtpBatchedAcceptGraph(probs_all, d_ids[0..m_drafts], null, @intCast(m_drafts), sp, s);
                _ = mlx.mlx_array_free(bg.corr_samples);
                _ = mlx.mlx_array_free(bg.accept_p);
                if (bg.accept_q.ctx != null) _ = mlx.mlx_array_free(bg.accept_q);
            }
            // Sampled Cooler rounds draw via `verifyDraws` (position-keyed draws) and `shortlistDraw`/`shortlistProposal`.
            const v_draws = try sampler.verifyDraws(v_logits, @intCast(m_drafts), sp, s);
            _ = mlx.mlx_array_free(v_draws);
            {
                var sl_cands = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(sl_cands);
                try mlx.check(mlx.engine.freshArray(&sl_cands, &[_]c_int{32}, .uint32));
                var sl_exact = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(sl_exact);
                try mlx.check(mlx.engine.freshArray(&sl_exact, &[_]c_int{32}, .bfloat16));
                const sl: mtp_mod.Shortlist = .{ .cands = sl_cands, .exact = sl_exact, .rows = vocab };
                const sa = try mtp_mod.shortlistArgmax(s, sl);
                _ = mlx.mlx_array_free(sa);
                const sd = try sampler.shortlistDraw(sl, sp, s);
                _ = mlx.mlx_array_free(sd);
                const sprop = try sampler.shortlistProposal(sl, sp, s);
                _ = mlx.mlx_array_free(sprop.id);
                _ = mlx.mlx_array_free(sprop.q);
                var sp_unseeded = sp;
                sp_unseeded.seed = null;
                const sls = [_]mtp_mod.Shortlist{ sl, sl };
                const row_idxs = [_]usize{ 0, 1 };
                const row_draws = [_]sampler.SamplingParams{ sp_unseeded, sp_unseeded };
                const sgrp = try sampler.shortlistProposalRows(&sls, &row_idxs, sp_unseeded, &row_draws, s);
                for (0..2) |j| {
                    _ = mlx.mlx_array_free(sgrp.ids[j]);
                    _ = mlx.mlx_array_free(sgrp.qs[j]);
                }
                var amax_in = mlx.mlx_array_new();
                var amax_owned = true;
                errdefer if (amax_owned) {
                    _ = mlx.mlx_array_free(amax_in);
                };
                try mlx.check(mlx.engine.freshArray(&amax_in, &[_]c_int{ 1, 1 }, .uint32));
                amax_owned = false; // `argmaxStepProposal` consumes `amax_in`.
                const aprop = try sampler.argmaxStepProposal(amax_in, vocab, s);
                _ = mlx.mlx_array_free(aprop.id);
                _ = mlx.mlx_array_free(aprop.q);
                // Opening a greedy MTP round concatenates i32 target token with u32 draft tokens -> i64.
                var t_i32 = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(t_i32);
                try mlx.check(mlx.engine.freshArray(&t_i32, &[_]c_int{ 1, 1 }, .int32));
                var t_u32 = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(t_u32);
                try mlx.check(mlx.engine.freshArray(&t_u32, &[_]c_int{ 1, 1 }, .uint32));
                var t_i64 = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(t_i64);
                try mlx.check(mlx.engine.freshArray(&t_i64, &[_]c_int{ 1, 1 }, .int64));
                const cat_parts = [_]Arr{ t_i32, t_u32, t_i64 };
                const cat_vec = mlx.mlx_vector_array_new_data(&cat_parts, cat_parts.len);
                defer _ = mlx.mlx_vector_array_free(cat_vec);
                var cat_i64 = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(cat_i64);
                try mlx.check(mlx.mlx_concatenate_axis(&cat_i64, cat_vec, 1, s));
            }
            const seen_penalty = @import("../seen_penalty.zig");
            const committed = try seen_penalty.buildCounts(gpa, &.{ 1, 2, 2 }, cfg.vocab_size);
            defer _ = mlx.mlx_array_free(committed);
            const rows_c: c_int = @intCast(m_drafts + 1);
            const v_ids_raw = try gpa.alloc(i32, @intCast(rows_c));
            defer gpa.free(v_ids_raw);
            @memset(v_ids_raw, 1);
            const v_ids = try mlx.newData(v_ids_raw.ptr, &[_]c_int{ 1, rows_c }, .int32);
            defer _ = mlx.mlx_array_free(v_ids);
            var shifted = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(shifted);
            try seen_penalty.shiftRows(&shifted, v_logits, v_ids, committed, .{ .repeat = 1.1, .presence = 0.5, .frequency = 0.25 }, s);
            try keepGlue(xfm, &shifted);
            var s_argm = try spec_types.verifyArgmax(shifted, xfm.suppress_mask, s);
            defer s_argm.deinit();
            if (s_argm.present()) try keepGlue(xfm, &s_argm.arr);
        },
    }
}

// Keep arena measurement and pipeline discovery on the same wide verify shapes.
// Five tokens across eight slots exercises a partial tile and the joined lm_head.
fn wideVerifyProbes(cap: usize, reach: usize, mtp_bn: usize) [4]?Probe {
    var probes: [4]?Probe = @splat(null);
    // Two full sparse launches, including on SIMD plans capped at 16 or 32 rows.
    if (cap >= 16 and mtp_bn >= 8 and reach >= 2) {
        probes[3] = .{ .kind = .verify_rows, .rows = 2, .batch_n = 8, .n = reach - 2 };
    }
    for ([_]usize{ 4, 5, 8 }, 0..) |rows, i| {
        if (rows > reach or rows > mtp_mod.MAX_DEPTH + 1) continue;
        const bn = @min(cap / rows, if (rows == 5) @min(8, mtp_bn) else mtp_bn);
        if (rows * bn <= @as(usize, qwen4_common.SIMD_JOINED_MAX_ROWS)) continue;
        probes[i] = .{ .kind = .verify_rows, .rows = rows, .batch_n = bn, .n = reach - rows };
    }
    return probes;
}

test "wide verify probes cover full and partial tiles within joined and slot caps" {
    const probes = wideVerifyProbes(64, 128, 16);
    try std.testing.expectEqual(@as(usize, 64), probes[0].?.rows * probes[0].?.batch_n);
    try std.testing.expectEqual(@as(usize, 124), probes[0].?.n);
    try std.testing.expectEqual(@as(usize, 40), probes[1].?.rows * probes[1].?.batch_n);
    try std.testing.expectEqual(@as(usize, 123), probes[1].?.n);
    try std.testing.expectEqual(@as(usize, 64), probes[2].?.rows * probes[2].?.batch_n);
    try std.testing.expectEqual(@as(usize, 120), probes[2].?.n);
    try std.testing.expectEqual(@as(usize, 2), probes[3].?.rows);
    try std.testing.expectEqual(@as(usize, 8), probes[3].?.batch_n);
    try std.testing.expectEqual(@as(usize, 126), probes[3].?.n);
    for ([_]usize{ 16, 32, 64 }) |cap| {
        const pair = wideVerifyProbes(cap, 4, 8);
        for (pair[0..3]) |probe| try std.testing.expect(probe == null);
        try std.testing.expectEqual(@as(usize, 8), pair[3].?.batch_n);
        try std.testing.expectEqual(@as(usize, 2), pair[3].?.rows);
        try std.testing.expectEqual(@as(usize, 2), pair[3].?.n);
    }
    try std.testing.expect(wideVerifyProbes(16, 2, 7)[3] == null);
    try std.testing.expect(wideVerifyProbes(16, 1, 8)[3] == null);
    for (wideVerifyProbes(15, 128, 16)) |probe| try std.testing.expect(probe == null);
}

test "joinedMaxRows gates 64 on NAX Cooler, 32 on SIMD Cooler, and 16 on legacy MLX" {
    try mlx.requireGpu();
    const t = std.testing;
    const device = @import("sushi_device");
    const test_support = @import("../test_support.zig");
    try t.expectEqual(qwen4_common.MLX_JOINED_MAX_ROWS, qwen4_common.joinedMaxRows(mlx.gpuStream()));
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(was);
    const es = mlx.engine.stream();
    const scope = mlx.engine.enter(es);
    defer scope.end();

    const vocab: usize = 128;
    for ([_]struct { nax: bool, want_rows: c_int }{
        .{ .nax = true, .want_rows = qwen4_common.JOIN_LMHEAD_MAX_ROWS },
        .{ .nax = false, .want_rows = qwen4_common.SIMD_JOINED_MAX_ROWS },
    }) |c| {
        const mode = device.forceMatrix(c.nax);
        defer mode.end();
        try t.expectEqual(c.want_rows, qwen4_common.joinedMaxRows(es));

        var xfm = test_support.testTrunk("qwen4_exp");
        xfm.s = es;
        xfm.config.vocab_size = vocab;
        xfm.config.hidden_size = 64;
        xfm.config.hc_count = 4;
        xfm.config.max_concurrent = 4;
        const p = try t.allocator.create(Plans);
        p.* = .{ .gpa = t.allocator, .reach = 64, .joined = 64, .has_mtp = true };
        defer {
            p.deinit();
            t.allocator.destroy(p);
        }
        try p.makePassFixed(&xfm);
        try t.expectEqual(@as(usize, @intCast(c.want_rows)) * vocab, mlx.mlx_array_size(p.verify_joined_fixed[0].?));
        try t.expectEqual(@as(usize, @intCast(c.want_rows)) * vocab, mlx.mlx_array_size(p.verify_joined_fixed[1].?));
    }
}

/// Reusable dry-mode PSO-discovery session for Qwen4 Cooler loads: allocates dry fixed blocks and
/// `DrySlot`s ONCE per sweep, drives every `plan.choose` branch via the centralized `plan.DryStage`
/// without `rec.end()` `PlanEscape` overhead, and restores all real fixed blocks on `deinit()`.
const DryWarmSession = struct {
    xfm: *Trunk,
    p: *Plans,
    gpa: std.mem.Allocator,
    old_offset: usize,
    saved_fixed: Plans.FixedSnapshot,
    prev_dry_logits_cap: ?c_int,
    slots: [MAX_BATCH_ROWS]*DrySlot = undefined,
    slots_made: usize = 0,
    id_data_buf: []i32 = &.{},
    u32_buf: []u32 = &.{},
    mrope_pos_buf: []i32 = &.{},
    prep_stage: plan.DryStage,
    run_stage: plan.DryStage,
    probes_ran: usize = 0,
    passes_ran: usize = 0,

    fn init(xfm: *Trunk, p: *Plans, gpa: std.mem.Allocator, max_rows: usize) !DryWarmSession {
        if (xfm.arch_state.qwen4.plans != null) try p.host.releaseAliasLease();
        const saved_fixed = p.takeFixedSnapshot();
        const prev_dry_logits_cap = qwen4_plan_exec.dry_logits_cap;
        qwen4_plan_exec.dry_logits_cap = saved_fixed.logits_rows;
        @import("../forward_diag.zig").moe_dump_warmup_depth += 1;

        var self: DryWarmSession = .{
            .xfm = xfm,
            .p = p,
            .gpa = gpa,
            .old_offset = xfm.moe_seq_offset,
            .saved_fixed = saved_fixed,
            .prev_dry_logits_cap = prev_dry_logits_cap,
            .prep_stage = plan.DryStage.init(gpa),
            .run_stage = plan.DryStage.init(gpa),
        };
        errdefer self.deinit();

        const InitCtx = struct { xfm: *Trunk, p: *Plans, max_rows: usize };
        var prep_driver: plan.Driver = .{ .gpa = gpa };
        defer prep_driver.deinit();
        try self.prep_stage.recordOne(&prep_driver, .zeros, InitCtx{ .xfm = xfm, .p = p, .max_rows = max_rows }, struct {
            fn f(c: InitCtx) !void {
                qwen4_plan_exec.ownExecCaches(c.xfm);
                defer clearExecCaches(c.xfm);
                c.p.wide_rows_cap = @max(c.p.wide_rows_cap, @as(c_int, @intCast(@max(c.max_rows, 1))));
                try c.p.makeLogitsBlocks(c.xfm);
                try c.p.makeIdsBlock(c.xfm);
                try c.p.makePassFixed(c.xfm);
            }
        }.f);
        return self;
    }

    fn deinit(self: *DryWarmSession) void {
        for (self.slots[0..self.slots_made]) |sl| sl.deinit();
        self.slots_made = 0;
        if (self.id_data_buf.len > 0) {
            self.gpa.free(self.id_data_buf);
            self.id_data_buf = &.{};
        }
        if (self.u32_buf.len > 0) {
            self.gpa.free(self.u32_buf);
            self.u32_buf = &.{};
        }
        if (self.mrope_pos_buf.len > 0) {
            self.gpa.free(self.mrope_pos_buf);
            self.mrope_pos_buf = &.{};
        }
        self.p.freeFixedBlocks();
        self.p.restoreFixedSnapshot(self.saved_fixed);
        qwen4_plan_exec.dry_logits_cap = self.prev_dry_logits_cap;
        self.xfm.moe_seq_offset = self.old_offset;
        self.run_stage.deinit();
        self.prep_stage.deinit();
        @import("../forward_diag.zig").moe_dump_warmup_depth -= 1;
    }

    fn runProbe(self: *DryWarmSession, probe_in: Probe) !void {
        var probe = probe_in;
        if (DrySlot.localMtpCap(self.xfm)) |cap| {
            if ((probe.kind == .mtp_history or probe.kind == .mtp_head) and probe.rows > cap) {
                probe.rows = cap;
                probe.n = @min(probe.n, cap -| probe.rows);
            }
        }
        const cfg = &self.xfm.config;
        const need_ids = @max(probe.rows, 1);
        if (self.id_data_buf.len < need_ids) {
            const next_i32 = try self.gpa.alloc(i32, need_ids);
            errdefer self.gpa.free(next_i32);
            const next_u32 = try self.gpa.alloc(u32, need_ids);
            if (self.id_data_buf.len > 0) self.gpa.free(self.id_data_buf);
            if (self.u32_buf.len > 0) self.gpa.free(self.u32_buf);
            self.id_data_buf = next_i32;
            self.u32_buf = next_u32;
        }
        plan.probe.fillSpreadIds(self.u32_buf[0..probe.rows], .spread, cfg.vocab_size, cfg.image_token_id, 7);
        for (self.id_data_buf[0..probe.rows], self.u32_buf[0..probe.rows]) |*dst, src| {
            dst.* = @intCast(src);
        }
        if (probe.has_img and cfg.image_token_id != 0 and probe.rows > 4) {
            const img_id: i32 = @intCast(cfg.image_token_id);
            self.id_data_buf[1] = img_id;
            self.id_data_buf[2] = img_id;
        }
        if (probe.has_mrope and cfg.mrope_section[0] != 0) {
            const mrope_total = dryMropeTotal(probe);
            const need_pos = 3 * mrope_total;
            if (self.mrope_pos_buf.len < need_pos) {
                const next_pos = try self.gpa.alloc(i32, need_pos);
                if (self.mrope_pos_buf.len > 0) self.gpa.free(self.mrope_pos_buf);
                self.mrope_pos_buf = next_pos;
            }
            fillDryMropePos(self.mrope_pos_buf[0..need_pos], mrope_total);
        }

        const PassCtx = struct { s: *DryWarmSession, probe: Probe };
        const passes = try self.run_stage.runDriven(PassCtx{ .s = self, .probe = probe }, struct {
            fn f(c: PassCtx, stage: *plan.DryStage, driver: *plan.Driver) !void {
                try c.s.runPass(c.probe, stage, driver);
            }
        }.f);
        self.probes_ran += 1;
        self.passes_ran += passes;
    }

    fn runPass(self: *DryWarmSession, probe: Probe, stage: *plan.DryStage, driver: *plan.Driver) !void {
        const xfm = self.xfm;
        const p = self.p;
        const gpa = self.gpa;
        const n_slots: usize = if (probe.kind == .decode_rows or probe.kind == .decode_padded or probe.kind == .verify_rows or probe.kind == .mtp_batch) probe.batch_n else 1;

        var tok_ids_arr: Arr = .{ .ctx = null };
        defer freeAndNull(&tok_ids_arr);
        var mtp_stream_in: Arr = .{ .ctx = null };
        defer freeAndNull(&mtp_stream_in);
        var vision_emb: Arr = .{ .ctx = null };
        defer freeAndNull(&vision_emb);
        defer if (probe.kind == .decode_padded) {
            ssm_cache.ssmUnbindAll(&xfm.arch_state.qwen4.ssm_group);
            xfm.arch_state.qwen4.ssm_group.clear();
        };

        const PrepState = struct {
            s: *DryWarmSession,
            probe: Probe,
            n_slots: usize,
            tok_ids_arr: *Arr,
            mtp_stream_in: *Arr,
            vision_emb: *Arr,
        };
        var ps: PrepState = .{
            .s = self,
            .probe = probe,
            .n_slots = n_slots,
            .tok_ids_arr = &tok_ids_arr,
            .mtp_stream_in = &mtp_stream_in,
            .vision_emb = &vision_emb,
        };

        {
            var prep_driver: plan.Driver = .{ .gpa = gpa };
            defer prep_driver.deinit();
            try self.prep_stage.recordOne(&prep_driver, .zeros, &ps, struct {
                fn prep(st: *PrepState) !void {
                    const sess = st.s;
                    const tr = sess.xfm;
                    const pl = sess.p;
                    const pr = st.probe;
                    const cfg = &tr.config;
                    qwen4_plan_exec.ownExecCaches(tr);
                    defer clearExecCaches(tr);
                    tr.moe_seq_offset = pr.n;

                    for (0..st.n_slots) |i| {
                        if (i >= sess.slots_made) {
                            sess.slots[i] = try DrySlot.init(tr, sess.gpa, pl.kv, pl.has_mtp);
                            sess.slots_made = i + 1;
                        }
                        try sess.slots[i].seedAt(tr, pl.reach, pr.n, pr.rows);
                    }
                    if (pr.kind == .decode_padded) {
                        const ml = tr.moe_layers orelse return error.BatchedGdnRequiresMoeLayers;
                        const kinds = try sess.gpa.alloc(trunk_mod.SsmMergeKind, ml.len);
                        defer sess.gpa.free(kinds);
                        for (ml, 0..) |*lw, l| kinds[l] = .{ .linear = lw.is_linear, .ple = lw.ple != null };
                        var ctxs_prep: [MAX_BATCH_ROWS]*ForwardCtx = undefined;
                        for (0..st.n_slots) |i| ctxs_prep[i] = &sess.slots[i].ctx;
                        tr.arch_state.qwen4.ssm_group.allocator = sess.gpa;
                        _ = try qwen4_ssm_group.ssmBindTickState(sess.gpa, tr.s, &tr.arch_state.qwen4.ssm_group, ctxs_prep[0..st.n_slots], kinds, true);
                        try qwen4_store.reserveGroupFor(tr, tr.arch_state.qwen4.ssm_group.layers, st.n_slots);
                    }
                    if (pr.has_img and cfg.image_token_id != 0 and pr.rows > 4) {
                        try mlx.check(mlx.engine.freshArray(st.vision_emb, &[_]c_int{ 1, 2, @intCast(cfg.hidden_size) }, .bfloat16));
                    }
                    st.tok_ids_arr.* = try mlx.newData(sess.id_data_buf.ptr, &[_]c_int{ 1, @intCast(pr.rows) }, .int32);
                    if (pr.tok_i64) {
                        var tok64 = mlx.mlx_array_new();
                        errdefer _ = mlx.mlx_array_free(tok64);
                        try mlx.check(mlx.mlx_astype(&tok64, st.tok_ids_arr.*, .int64, tr.s));
                        _ = mlx.mlx_array_free(st.tok_ids_arr.*);
                        st.tok_ids_arr.* = tok64;
                    }
                    if (pl.has_mtp) {
                        try mlx.check(mlx.engine.freshArray(st.mtp_stream_in, &[_]c_int{ 1, @intCast(pr.rows), @intCast(cfg.hc_count * cfg.hidden_size) }, .bfloat16));
                    }
                    if (pr.kind == .rollback) {
                        const gs = try @import("sushi_exl3").linear.GemmScope.begin();
                        defer gs.end();
                        sess.slots[0].ctx.capture_ssm_seq = true;
                        defer sess.slots[0].ctx.capture_ssm_seq = false;
                        _ = mlx.mlx_array_free(try qwen4_forward.forwardQwen4With(tr, &sess.slots[0].ctx, st.tok_ids_arr.*));
                    }
                }
            }.prep);
        }

        const mrope_ctx: ?mrope.PositionContext = if (probe.has_mrope and xfm.config.mrope_section[0] != 0) blk: {
            const mrope_total = dryMropeTotal(probe);
            break :blk .{ .pos = self.mrope_pos_buf[0 .. 3 * mrope_total], .total = mrope_total, .delta = 0 };
        } else null;
        const ExecState = struct {
            xfm: *Trunk,
            p: *Plans,
            gpa: std.mem.Allocator,
            probe: Probe,
            slots: []*DrySlot,
            tok_ids_arr: Arr,
            mtp_stream_in: Arr,
            vision_emb: Arr,
            mrope_ctx: ?mrope.PositionContext,
        };
        try stage.recordOne(driver, .zeros, ExecState{
            .xfm = xfm,
            .p = p,
            .gpa = gpa,
            .probe = probe,
            .slots = self.slots[0..n_slots],
            .tok_ids_arr = tok_ids_arr,
            .mtp_stream_in = mtp_stream_in,
            .vision_emb = vision_emb,
            .mrope_ctx = mrope_ctx,
        }, struct {
            fn exec(es: ExecState) !void {
                es.xfm.moe_seq_offset = es.probe.n;
                qwen4_plan_exec.ownExecCaches(es.xfm);
                defer clearExecCaches(es.xfm);
                const gs = try @import("sushi_exl3").linear.GemmScope.begin();
                defer gs.end();
                try execDryProbeBody(es.xfm, es.p, es.gpa, es.probe, es.slots, es.tok_ids_arr, es.mtp_stream_in, es.vision_emb, es.mrope_ctx);
            }
        }.exec);
    }
};

fn dryWarmEligible(xfm: *Trunk) ?*Plans {
    if (!@import("../cooler_side.zig").onEngine(&xfm.config)) return null;
    if (!mlx.engine.isStream(xfm.s)) return null;
    const p = xfm.arch_state.qwen4.plans orelse xfm.arch_state.qwen4.recorded orelse return null;
    if (core.sealed or @import("../tp.zig").on()) return null;
    if (xfm.moe_layers == null) return null;
    return p;
}

/// Deduplicated wide prefill widths `> narrow_cap` and `<= wide_chunk` covering QSA split-K/gather
/// boundaries (`40`, `41`), GEMM tile/unaligned widths (`64`, `99`, `100`, `127`, `128`), active
/// INT8 NAX / non-NAX EXL3 cliff widths (`wide_cliffs`), `beside`, and `wide_chunk`.
pub fn coveringWarmWideWidths(
    narrow_cap: usize,
    wide_chunk: usize,
    beside: usize,
    wide_cliffs: []const usize,
    buf: *[18]usize,
) []const usize {
    const qsa_packed_max: usize = @intCast(@import("qwen4_qsa_attn.zig").QSA_ATTN_PACKED_MAX_S);
    const fixed = [_]usize{
        qsa_packed_max,
        qsa_packed_max + 1,
        64,
        99,
        100,
        127,
        128,
        beside,
        wide_chunk,
    };
    var len: usize = 0;
    for (fixed) |rw| {
        if (rw <= narrow_cap or rw > wide_chunk) continue;
        if (std.mem.indexOfScalar(usize, buf[0..len], rw) != null) continue;
        buf[len] = rw;
        len += 1;
    }
    for (wide_cliffs) |rw| {
        if (rw <= narrow_cap or rw > wide_chunk) continue;
        if (std.mem.indexOfScalar(usize, buf[0..len], rw) != null) continue;
        if (len < buf.len) {
            buf[len] = rw;
            len += 1;
        }
    }
    return buf[0..len];
}

/// Cooler-only dry trunk warmup (`[1, 1]` decode + `[1, 8]` prefill) on D97 planned loads.
/// Returns `false` on MLX loads, non-planned loads, mismatched KV config, TP, or after `core.sealed`.
pub fn warmTrunkDry(xfm: *Trunk, kv: KVQuantConfig) !bool {
    const p = dryWarmEligible(xfm) orelse return false;
    if (p.reach == 0) return false;
    if (!std.meta.eql(kv, p.kv) or !std.meta.eql(xfm.cache.config, p.kv)) return false;
    @import("qwen4_qsa_attn.zig").warmQsaEnvCaches();
    if (xfm.arch_state.qwen4.loop) |lp| if (lp.isActive()) {
        try lp.warmPipelines(xfm.s, if (xfm.arch_state.qwen4.stream_f32) .float32 else .bfloat16);
    };
    const dry = plan.DryMakesGuard.begin();
    defer dry.end();
    const made0 = core.pipelines;
    const t0 = @import("../load_clock.zig").now();
    const prefill_rows: usize = @min(@as(usize, 8), p.reach);
    var session = try DryWarmSession.init(xfm, p, xfm.allocator, prefill_rows);
    defer session.deinit();
    try session.runProbe(.{ .kind = .decode, .rows = 1, .n = 0 });
    if (prefill_rows > 1) {
        try session.runProbe(.{ .kind = .wide, .rows = prefill_rows, .n = 0, .skip_lm_head = false });
    }
    const ms = (@import("../load_clock.zig").now() - t0) / std.time.ns_per_ms;
    log.info("[qwen4-plan] dry trunk warm: {d} pipelines from {d} probes ({d} passes) in {d} ms\n", .{ core.pipelines - made0, session.probes_ran, session.passes_ran, ms });
    return true;
}

/// Cooler-only dry speculative verify/group/head warmup on D97 planned loads (`qwen4_load.warmVerify`).
/// Returns `false` on MLX loads, non-planned loads, mismatched KV config, TP, or after `core.sealed`.
pub fn warmSpecVerifyDry(xfm: *Trunk, max_width: u32, kv_config: KVQuantConfig) !bool {
    const p = dryWarmEligible(xfm) orelse return false;
    if (!p.has_mtp or !std.meta.eql(kv_config, p.kv)) return false;
    if (p.reach < 2) return false;
    const width_cap: usize = @min(@max(@as(usize, max_width), 1), 8);
    const prefill_rows: usize = @min(@as(usize, 64), p.reach);
    const dry = plan.DryMakesGuard.begin();
    defer dry.end();
    const made0 = core.pipelines;
    const t0 = @import("../load_clock.zig").now();
    var session = try DryWarmSession.init(xfm, p, xfm.allocator, prefill_rows);
    defer session.deinit();

    // 1. Prefill-shaped stream capture (mirrors `warmupSpecVerify`'s 64-row prefill slot).
    try session.runProbe(.{
        .kind = .wide,
        .rows = prefill_rows,
        .n = 0,
        .skip_lm_head = true,
        .capture_stream = true,
    });
    // 2. Solo verify widths 2..width_cap+1 at short and deep contexts.
    const v_max: usize = @min(width_cap + 1, p.reach);
    for (2..v_max + 1) |seq| {
        const n_short = @min(prefill_rows, p.reach -| seq);
        try session.runProbe(.{
            .kind = .verify,
            .rows = seq,
            .n = n_short,
            .capture_hidden = true,
            .capture_hidden_all = true,
        });
        const n_deep = p.reach -| seq;
        if (n_deep != n_short) {
            try session.runProbe(.{
                .kind = .verify,
                .rows = seq,
                .n = n_deep,
                .capture_hidden = true,
                .capture_hidden_all = true,
            });
        }
    }
    // 3. Grouped verify shapes (`forwardQwen4VerifyRows`) matching `specWarmGroupRows` / `specWarmGroupSeq`.
    if (p.joined > 1) {
        const group_cap: usize = if (@import("../nax_gate.zig").verifyQmmNaxAvailable())
            @min(@import("qwen4_sched.zig").rowCap(&xfm.config) orelse 16, MAX_BATCH_ROWS)
        else
            7;
        const max_group_rows: usize = if (group_cap >= 32) 8 else if (group_cap >= 16) 4 else 3;
        const n_lim: usize = @min(max_group_rows, @min(p.joined, qwen4_plan_exec.max_mtp_joined_slots));
        if (n_lim >= 2) {
            for (2..n_lim + 1) |n| {
                const per_row_cap = @min(group_cap / n -| 1, width_cap);
                const seq_lim = @min(per_row_cap + 1, p.reach);
                if (seq_lim >= 2) {
                    for (2..seq_lim + 1) |seq| {
                        const n_short = @min(prefill_rows, p.reach -| seq);
                        try session.runProbe(.{
                            .kind = .verify_rows,
                            .rows = seq,
                            .batch_n = n,
                            .n = n_short,
                        });
                        const n_deep = p.reach -| seq;
                        if (n_deep != n_short) {
                            try session.runProbe(.{
                                .kind = .verify_rows,
                                .rows = seq,
                                .batch_n = n,
                                .n = n_deep,
                            });
                        }
                    }
                }
            }
        }
    }
    // 4. MTP head width 1 (`.mixed_last_row` and `.none`).
    for ([_]qwen4_mtp.Qwen4MtpProject{ .mixed_last_row, .none }) |proj| {
        try session.runProbe(.{ .kind = .mtp_head, .rows = 1, .n = @min(@as(usize, 1), p.reach -| 1), .mtp_project = proj });
    }
    const ms = (@import("../load_clock.zig").now() - t0) / std.time.ns_per_ms;
    log.info("[qwen4-plan] dry spec warm: {d} pipelines from {d} probes ({d} passes) in {d} ms\n", .{ core.pipelines - made0, session.probes_ran, session.passes_ran, ms });
    return true;
}

fn isAffine8Linear(cfg: *const trunk_mod.ModelConfig, lin: *const @import("../layer_weights.zig").Linear, in_dim: ?u32) bool {
    const a = switch (lin.*) {
        .affine => |*af| af,
        else => return false,
    };
    if (a.w.ctx == null or a.s.ctx == null or a.b.ctx == null) return false;
    const qp = a.solvedParams() orelse (@import("../layer_weights.zig").computeQuantParams(cfg, a.w, a.s, in_dim) catch return false);
    return qp.mode == .affine and qp.bits == 8;
}

fn hasAffine8Hc(cfg: *const trunk_mod.ModelConfig, hc: *const @import("../layer_weights.zig").HcWeights) bool {
    const hc_in: ?u32 = if (cfg.hc_count > 0 and cfg.hidden_size > 0) cfg.hc_count * cfg.hidden_size else null;
    const down_sh = if (hc.down_w.ctx != null) mlx.getShape(hc.down_w) else &[_]c_int{};
    const up_in: ?u32 = if (down_sh.len >= 2 and down_sh[0] > 0) @intCast(down_sh[0]) else null;
    return isAffine8Linear(cfg, &hc.down, hc_in) or
        isAffine8Linear(cfg, &hc.up, up_in) or
        isAffine8Linear(cfg, &hc.inject, hc_in);
}

fn hasAffine8Layer(cfg: *const trunk_mod.ModelConfig, lw: *const @import("../layer_weights.zig").MoeLayerWeights) bool {
    const hidden = dimHint(cfg.hidden_size);
    if (lw.hc_attn) |*hc| if (hasAffine8Hc(cfg, hc)) return true;
    if (lw.hc_mlp) |*hc| if (hasAffine8Hc(cfg, hc)) return true;
    if (lw.ple) |*ple| {
        if (isAffine8Linear(cfg, &ple.key, hidden) or isAffine8Linear(cfg, &ple.value, hidden)) return true;
    }
    switch (lw.attn) {
        .full => |*fa| {
            const o_in = dimHint(cfg.num_attention_heads * cfg.head_dim);
            if (isAffine8Linear(cfg, &fa.q, hidden) or isAffine8Linear(cfg, &fa.k, hidden) or
                isAffine8Linear(cfg, &fa.v, hidden) or isAffine8Linear(cfg, &fa.o, o_in) or
                isAffine8Linear(cfg, &fa.idx_qk, hidden)) return true;
        },
        .linear => |*la| {
            const out_in = dimHint(cfg.linear_num_value_heads * cfg.linear_value_head_dim);
            if (isAffine8Linear(cfg, &la.qkv, hidden) or isAffine8Linear(cfg, &la.z, hidden) or
                isAffine8Linear(cfg, &la.a, hidden) or isAffine8Linear(cfg, &la.b, hidden) or
                isAffine8Linear(cfg, &la.ab, hidden) or isAffine8Linear(cfg, &la.out, out_in)) return true;
        },
    }
    switch (lw.mlp) {
        .dense => |*dw| {
            if (isAffine8Linear(cfg, &dw.gate, hidden) or isAffine8Linear(cfg, &dw.up, hidden) or
                isAffine8Linear(cfg, &dw.down, dimHint(cfg.intermediate_size))) return true;
        },
        .moe => |*mw| {
            if (isAffine8Linear(cfg, &mw.router, hidden) or
                isAffine8Linear(cfg, &mw.shared_gate, hidden) or isAffine8Linear(cfg, &mw.shared_up, hidden) or
                isAffine8Linear(cfg, &mw.shared_down, dimHint(cfg.shared_expert_intermediate_size)) or
                isAffine8Linear(cfg, &mw.shared_expert_gate, hidden)) return true;
        },
    }
    return false;
}

fn hasAffine8JoinedWeights(xfm: *const Trunk) bool {
    const cfg = &xfm.config;
    const hidden = dimHint(cfg.hidden_size);
    if (isAffine8Linear(cfg, &xfm.head.linear, hidden)) return true;
    if (xfm.arch_state.qwen4.mixer) |*mx| if (hasAffine8Hc(cfg, mx)) return true;
    if (xfm.moe_layers) |layers| {
        for (layers) |*lw| if (hasAffine8Layer(cfg, lw)) return true;
    }
    if (xfm.arch_state.qwen4.mtp) |*m| {
        if (isAffine8Linear(cfg, &m.fc_emb, hidden) or isAffine8Linear(cfg, &m.fc_hid, hidden)) return true;
        if (hasAffine8Hc(cfg, &m.mixer)) return true;
        if (hasAffine8Layer(cfg, &m.layer)) return true;
    }
    return false;
}

/// Discovers and compiles all served Qwen4 Cooler Metal pipelines dry (`core.dry_makes = true`) across
/// narrow (`1..narrow_max` cold/deep/QSA boundaries), speculative verify/rollback/MTP/DFlash, wide
/// (`40`, `41`, `64`, `99`, `100`, `127`, `128`, active INT8/EXL3 cliffs, `beside`, `chunk`, QSA gather
/// ceilings), joined decode/MTP, and vision splice paths without GPU forwards or SSD expert reads.
/// Returns `false` on MLX loads, non-planned loads, TP, or after `core.sealed`.
pub fn makeWarmPipelines(xfm: *Trunk, chunk: usize, beside: usize) !bool {
    const p = dryWarmEligible(xfm) orelse return false;
    const cfg = &xfm.config;
    const wide_chunk: usize = @min(@max(chunk, 1), p.reach);
    if (wide_chunk == 0) return false;
    const beside_use: usize = if (beside > 0 and beside < wide_chunk) beside else 0;

    @import("qwen4_qsa_attn.zig").warmQsaEnvCaches();
    if (core.poolGate() == .open) {
        try warmWideMlpRows(xfm, wide_chunk, p.reach);
        if (beside_use > 0) try warmWideMlpRows(xfm, beside_use, p.reach);
    }
    if (xfm.arch_state.qwen4.loop) |lp| if (lp.isActive()) {
        try lp.warmPipelines(xfm.s, if (xfm.arch_state.qwen4.stream_f32) .float32 else .bfloat16);
    };

    const dry = plan.DryMakesGuard.begin();
    defer dry.end();

    const made0 = core.pipelines;
    const t0 = @import("../load_clock.zig").now();
    const session_max_rows: usize = @min(
        p.reach,
        @max(wide_chunk, @max(mtp_mod.MAX_DEPTH + 2, @import("qwen4_gdn.zig").maxSpecVerifyRowsFor(cfg))),
    );
    var session = try DryWarmSession.init(xfm, p, xfm.allocator, session_max_rows);
    defer session.deinit();

    const narrow_max: usize = @as(usize, @import("../sampler_draw.zig").max_rows) * 2 + 1;
    const narrow_cap: usize = @min(narrow_max, wide_chunk);
    const has_affine8 = hasAffine8JoinedWeights(xfm);
    const ratio: usize = @max(cfg.indexer_compress_ratio, 1);
    const budget: usize = cfg.indexer_budget;
    const fused_min_q: usize = @intCast(trunk_mod.FUSED256_MIN_Q_LEN);

    // 1. Narrow prompt/tail widths 1..narrow_cap at cold (`n = 0`), deep (`reach - r`, covering `narrow_after`
    //    past QSA budget), plus key QSA/GDN leftover and budget-straddle depths.
    for (1..narrow_cap + 1) |r| {
        const k: ProbeKind = if (r == 1) .decode else .wide;
        const cap_h = p.has_mtp and r > 1;
        try session.runProbe(.{ .kind = k, .rows = r, .n = 0, .skip_lm_head = false, .capture_hidden = cap_h, .capture_hidden_all = cap_h });
        const n_deep = p.reach -| r;
        if (n_deep > 0) {
            try session.runProbe(.{ .kind = k, .rows = r, .n = n_deep, .skip_lm_head = false, .capture_hidden = cap_h, .capture_hidden_all = cap_h });
        }
        if (r == 1 or r == 2 or r == fused_min_q or r == narrow_cap) {
            const bounds = [_]usize{
                @min(@as(usize, 1), n_deep),
                @min(ratio -| 1, n_deep),
                if (budget >= 1024 and r <= 1024) @min(@as(usize, 1024) - r, n_deep) else 0,
                if (budget >= r) @min(budget - r, n_deep) else 0,
                @min(budget -| 1, n_deep),
                @min(budget + ratio, n_deep),
            };
            for (bounds, 0..) |bn, bi| {
                if (bn == 0 or bn == n_deep) continue;
                var dup = false;
                for (bounds[0..bi]) |prev| if (prev == bn) {
                    dup = true;
                    break;
                };
                if (dup) continue;
                try session.runProbe(.{ .kind = k, .rows = r, .n = bn, .skip_lm_head = false, .capture_hidden = cap_h, .capture_hidden_all = cap_h });
            }
        }
    }
    try session.runProbe(.{ .kind = .decode, .rows = 1, .n = p.reach -| 1, .capture_layers = true });
    if (p.has_mtp) {
        try session.runProbe(.{ .kind = .decode, .rows = 1, .n = 0, .capture_hidden = true, .capture_stream = true });
        try session.runProbe(.{ .kind = .decode, .rows = 1, .n = p.reach -| 1, .capture_hidden = true, .capture_stream = true });
    }

    // 2. Speculative verify (`capture_ssm_seq`), rollback, MTP head, draft select, glue ops, and DFlash.
    if (p.has_mtp) {
        const deep = p.reach -| 1;
        const v_max: usize = @min(mtp_mod.MAX_DEPTH + 1, p.reach);
        if (v_max >= 2) {
            for (2..v_max + 1) |vr| {
                try session.runProbe(.{
                    .kind = .verify,
                    .rows = vr,
                    .n = deep -| vr,
                    .capture_hidden = true,
                    .capture_hidden_all = true,
                });
                if (budget > 0) {
                    // Dense 2-pass SDPA (`1024 <= k_len <= budget`) for every verify width `2..v_max`,
                    // plus the `k_len == 1024` Max block-count edge and budget-straddle (`budget - 1`).
                    const v_bounds = [_]usize{
                        if (budget >= 1024 and (vr == 2 or vr == @min(@as(usize, 8), v_max))) @min(@as(usize, 1024) - vr, deep -| vr) else 0,
                        if (budget >= 1024 and budget >= vr) @min(budget - vr, deep -| vr) else 0,
                        if (vr == 2 or vr == v_max) @min(budget -| 1, deep -| vr) else 0,
                    };
                    for (v_bounds, 0..) |vn, vi| {
                        if (vn == 0 or vn == deep -| vr) continue;
                        var dup = false;
                        for (v_bounds[0..vi]) |prev| if (prev == vn) {
                            dup = true;
                            break;
                        };
                        if (dup) continue;
                        try session.runProbe(.{
                            .kind = .verify,
                            .rows = vr,
                            .n = vn,
                            .capture_hidden = true,
                            .capture_hidden_all = true,
                        });
                    }
                }
            }
            try session.runProbe(.{ .kind = .rollback, .rows = v_max, .n = deep -| v_max, .accepted = 0 });
            if (v_max > 2) {
                try session.runProbe(.{ .kind = .rollback, .rows = v_max, .n = deep -| v_max, .accepted = @intCast(v_max - 2) });
            }
            // Greedy MTP rounds promote `i32 + u32` `verify_input` to `i64`; warm `take`/`cast` on `i64` token ids.
            try session.runProbe(.{
                .kind = .verify,
                .rows = 2,
                .n = deep -| 2,
                .capture_hidden = true,
                .capture_hidden_all = true,
                .tok_i64 = true,
            });
        }
        const mtp_rows: usize = @min(mtp_mod.MAX_DEPTH + 2, p.reach);
        for ([_]qwen4_mtp.Qwen4MtpProject{ .last_row, .mixed_last_row, .none }) |proj| {
            try session.runProbe(.{ .kind = .mtp_head, .rows = 1, .n = 0, .mtp_project = proj });
            if (budget >= 1024) {
                const n_1024 = @min(@as(usize, 1023), deep);
                if (n_1024 > 0 and n_1024 != deep) {
                    try session.runProbe(.{ .kind = .mtp_head, .rows = 1, .n = n_1024, .mtp_project = proj });
                }
                const n_dense_hi = @min(budget -| 1, deep);
                if (n_dense_hi > 0 and n_dense_hi != deep and n_dense_hi != n_1024) {
                    try session.runProbe(.{ .kind = .mtp_head, .rows = 1, .n = n_dense_hi, .mtp_project = proj });
                }
            }
            if (deep > 0) try session.runProbe(.{ .kind = .mtp_head, .rows = 1, .n = deep, .mtp_project = proj });
            if (mtp_rows > 1) {
                try session.runProbe(.{ .kind = .mtp_head, .rows = mtp_rows, .n = deep -| mtp_rows, .mtp_project = proj });
            }
        }
        try session.runProbe(.{ .kind = .mtp_head, .rows = 1, .n = deep, .mtp_project = .mixed_last_row, .tok_i64 = true });
        if (budget >= 1024 and p.reach >= 2) {
            const n_hist_dense = @min(budget -| 2, deep -| 2);
            if (n_hist_dense > 0 and n_hist_dense != deep -| 2) {
                try session.runProbe(.{ .kind = .mtp_history, .rows = 2, .n = n_hist_dense });
            }
        }
        try session.runProbe(.{ .kind = .draft_select, .rows = 1, .n = deep });
        try session.runProbe(.{ .kind = .glue_ops, .rows = mtp_mod.MAX_DEPTH, .n = deep });
    }
    if (cfg.dflash.loaded) {
        const deep = p.reach -| 1;
        const dflash_rows: usize = @min(@import("qwen4_gdn.zig").maxSpecVerifyRowsFor(cfg), p.reach);
        if (dflash_rows >= 2) {
            try session.runProbe(.{
                .kind = .wide,
                .rows = dflash_rows,
                .n = deep -| dflash_rows,
                .skip_lm_head = false,
                .capture_layers = true,
                .capture_ssm_seq = true,
            });
            try session.runProbe(.{ .kind = .rollback, .rows = dflash_rows, .n = deep -| dflash_rows, .accepted = 0 });
            if (dflash_rows > 2) {
                try session.runProbe(.{ .kind = .rollback, .rows = dflash_rows, .n = deep -| dflash_rows, .accepted = @intCast(dflash_rows - 2) });
            }
        }
    }

    // 3. Wide prefill chunks: QSA split-K/gather edges (`40`, `41`), `64`, `99`, `100`, `127`, `128`,
    //    active INT8/EXL3 cliffs, `beside`, and `wide_chunk`, plus QSA gather ceilings & MTP history.
    const wctx = wideProbeContext(xfm, wide_chunk, p.reach);
    var cliffs_buf: [plan.cliffs.wide_buf_len]usize = undefined;
    const cliffs = wideProbeWidthsFor(xfm, wide_chunk, p.reach, &cliffs_buf);
    var wide_buf: [18]usize = undefined;
    const base_widths = coveringWarmWideWidths(narrow_cap, wide_chunk, beside_use, cliffs, &wide_buf);
    var wide_all: [20]usize = undefined;
    var wide_len: usize = base_widths.len;
    @memcpy(wide_all[0..wide_len], base_widths);
    const moe_cut = exl3.policy.moeI8CutoverWarmRowsFor(wide_chunk, cfg.num_experts, @intCast(cfg.num_experts_per_tok), exl3.device.current().class);
    for (moe_cut) |rw| {
        if (rw <= narrow_cap or rw > wide_chunk) continue;
        if (std.mem.indexOfScalar(usize, wide_all[0..wide_len], rw) != null) continue;
        wide_all[wide_len] = rw;
        wide_len += 1;
    }
    const wide_widths = wide_all[0..wide_len];
    for (wide_widths) |rw| {
        const is_chunk_or_beside = rw == wide_chunk or (beside_use > 0 and rw == beside_use);
        try session.runProbe(.{
            .kind = .wide,
            .rows = rw,
            .n = 0,
            .skip_lm_head = false,
            .capture_hidden = p.has_mtp,
            .capture_hidden_all = p.has_mtp,
            .capture_layers = cfg.dflash.loaded and rw == wide_chunk,
        });
        if (is_chunk_or_beside) {
            try session.runProbe(.{
                .kind = .wide,
                .rows = rw,
                .n = 0,
                .skip_lm_head = true,
                .capture_hidden = p.has_mtp,
                .capture_hidden_all = p.has_mtp,
                .capture_layers = cfg.dflash.loaded and rw == wide_chunk,
            });
        }
        const n_deep = p.reach -| rw;
        if (n_deep > 0) {
            try session.runProbe(.{
                .kind = .wide,
                .rows = rw,
                .n = n_deep,
                .skip_lm_head = false,
                .capture_hidden = p.has_mtp,
                .capture_hidden_all = p.has_mtp,
            });
            if (is_chunk_or_beside) {
                try session.runProbe(.{
                    .kind = .wide,
                    .rows = rw,
                    .n = n_deep,
                    .skip_lm_head = true,
                    .capture_hidden = p.has_mtp,
                    .capture_hidden_all = p.has_mtp,
                });
            }
        }
    }
    if (budget > 0) {
        const qsa_ceilings = [_]usize{
            @as(usize, @intCast(qwen4_qsa_gather.QSA_GATHER_MIN_KV_NAX)),
            @as(usize, @intCast(qwen4_qsa_gather.QSA_GATHER_MIN_KV_DEFAULT)),
            @as(usize, @intCast(@import("qwen4_qsa_attn.zig").QSA_DENSE_REBUILD_MAX_KV)),
        };
        const qsa_tail_rows: usize = @as(usize, @intCast(@import("qwen4_qsa_attn.zig").QSA_ATTN_PACKED_MAX_S)) + 1;
        const qsa_probe_rows = [_]usize{ wide_chunk, if (qsa_tail_rows <= wide_chunk and qsa_tail_rows != wide_chunk) qsa_tail_rows else 0 };
        for (qsa_probe_rows) |rw| {
            if (rw == 0) continue;
            var seen_n: [3]usize = .{ 0, 0, 0 };
            var seen_cnt: usize = 0;
            for (qsa_ceilings) |cap| {
                const eff = @min(p.reach, cap);
                if (eff <= rw) continue;
                const n_at = eff -| rw;
                if (n_at == 0 or n_at == p.reach -| rw) continue;
                if (std.mem.indexOfScalar(usize, seen_n[0..seen_cnt], n_at) != null) continue;
                seen_n[seen_cnt] = n_at;
                seen_cnt += 1;
                try session.runProbe(.{ .kind = .wide, .rows = rw, .n = n_at, .skip_lm_head = true });
                if (p.has_mtp and rw == wide_chunk) {
                    try session.runProbe(.{ .kind = .mtp_history, .rows = rw, .n = n_at });
                }
            }
        }
    }
    if (has_affine8) {
        // `mtp_qmv.matmul` templates on exact row count `M <= 32`; cover trunk prompt widths `narrow_cap+1..32` too.
        const qmv_lim: usize = @min(@as(usize, 32), wide_chunk);
        if (qmv_lim > narrow_cap) {
            for (narrow_cap + 1..qmv_lim + 1) |rw| {
                try session.runProbe(.{
                    .kind = .wide,
                    .rows = rw,
                    .n = 0,
                    .skip_lm_head = false,
                    .capture_hidden = p.has_mtp,
                    .capture_hidden_all = p.has_mtp,
                });
            }
        }
    }
    if (p.has_mtp) {
        // Cover dense-KV QSA split-K (`S=2`, `3..4`, `5..15`), `FUSED256_MIN_Q_LEN=16`, MTP-only MoE
        // width cliffs (`2..17`, or `2..32` on affine8 where `mtp_qmv` templates on `M <= 32`, plus
        // `33`, `40`, `41`, `64`, `99`, `100`, `127`, `128`), `beside`, `wide_chunk`,
        // and pre-threshold INT8 NAX widths at both cold (`n = 0`) and deep (`reach - r`) contexts.
        const mtp_narrow_lim: usize = @min(@as(usize, if (has_affine8) 32 else 17), wide_chunk);
        if (mtp_narrow_lim >= 2) {
            for (2..mtp_narrow_lim + 1) |mr| {
                try session.runProbe(.{ .kind = .mtp_history, .rows = mr, .n = 0 });
                const n_deep = p.reach -| mr;
                if (n_deep > 0 and mr <= 17) try session.runProbe(.{ .kind = .mtp_history, .rows = mr, .n = n_deep });
            }
        }
        var mtp_pre_buf: [3]usize = undefined;
        const mtp_pre = mtpPreThresholdWidths(wctx.r_use, wctx.span_lm, wctx.nax_avail, wctx.affine_on, wctx.fp8_block_on, wctx.mxfp8_on, &mtp_pre_buf);
        const mtp_fixed_wide = [_]usize{ 33, 40, 41, 64, 99, 100, 127, 128, beside_use, wide_chunk };
        var mtp_seen: [16]usize = @splat(0);
        var mtp_seen_len: usize = 0;
        for (mtp_fixed_wide) |mr| {
            if (mr <= mtp_narrow_lim or mr > wide_chunk) continue;
            if (std.mem.indexOfScalar(usize, mtp_seen[0..mtp_seen_len], mr) != null) continue;
            mtp_seen[mtp_seen_len] = mr;
            mtp_seen_len += 1;
            try session.runProbe(.{ .kind = .mtp_history, .rows = mr, .n = 0 });
            const n_deep = p.reach -| mr;
            if (n_deep > 0) try session.runProbe(.{ .kind = .mtp_history, .rows = mr, .n = n_deep });
        }
        for (mtp_pre) |mr| {
            if (mr <= mtp_narrow_lim or mr > wide_chunk) continue;
            if (std.mem.indexOfScalar(usize, mtp_seen[0..mtp_seen_len], mr) != null) continue;
            if (mtp_seen_len < mtp_seen.len) {
                mtp_seen[mtp_seen_len] = mr;
                mtp_seen_len += 1;
            }
            try session.runProbe(.{ .kind = .mtp_history, .rows = mr, .n = 0 });
            const n_deep = p.reach -| mr;
            if (n_deep > 0) try session.runProbe(.{ .kind = .mtp_history, .rows = mr, .n = n_deep });
        }
    }

    // 4. Joined decode / batched GDN decode / grouped verify / batched MTP at dense and deep QSA contexts.
    {
        const deep = p.reach -| 1;
        const n_dense = @min(@as(usize, 16), deep);
        if (p.joined > 1) {
            // `mtp_qmv.matmul` templates Metal PSOs on exact row count `M` when affine8 weights are active;
            // non-affine8 (STQ/BF16) models only change kernels at `decodeProbeWidths` boundaries.
            if (has_affine8) {
                for (2..p.joined + 1) |bn| {
                    try session.runProbe(.{ .kind = .decode_rows, .rows = 1, .batch_n = bn, .n = deep, .capture_hidden = true });
                }
            } else {
                const decode_bns = decodeProbeWidths(p.joined, cfg.num_experts, cfg.num_experts_per_tok);
                for (decode_bns.vals[0..decode_bns.len]) |bn| {
                    try session.runProbe(.{ .kind = .decode_rows, .rows = 1, .batch_n = bn, .n = deep, .capture_hidden = true });
                }
            }
            try session.runProbe(.{ .kind = .decode_rows, .rows = 1, .batch_n = 2, .n = deep, .capture_hidden = false });
            if (n_dense != deep) {
                try session.runProbe(.{ .kind = .decode_rows, .rows = 1, .batch_n = 2, .n = n_dense, .capture_hidden = true });
            }
            if (p.has_mtp) {
                const mtp_bn: usize = @min(p.joined, qwen4_plan_exec.max_mtp_joined_slots);
                for (2..mtp_bn + 1) |bn| {
                    if (!has_affine8 and bn != 2 and bn != 3 and bn != mtp_bn) continue;
                    try session.runProbe(.{ .kind = .mtp_batch, .rows = 1, .batch_n = bn, .n = deep, .mtp_project = .mixed_last_row });
                    try session.runProbe(.{ .kind = .mtp_batch, .rows = 1, .batch_n = bn, .n = deep, .mtp_project = .last_row });
                }
                if (n_dense != deep) {
                    try session.runProbe(.{ .kind = .mtp_batch, .rows = 1, .batch_n = 2, .n = n_dense, .mtp_project = .mixed_last_row });
                    try session.runProbe(.{ .kind = .mtp_batch, .rows = 1, .batch_n = 2, .n = n_dense, .mtp_project = .last_row });
                }
                const verify_cap: usize = @min(p.joined, @as(usize, @intCast(qwen4_common.joinedMaxRows(xfm.s))));
                for (wideVerifyProbes(verify_cap, p.reach, mtp_bn)) |maybe_probe| {
                    if (maybe_probe) |probe| try session.runProbe(probe);
                }
                // Ensure grouped verify (`forwardQwen4VerifyRows`) is covered even when `warmSpecVerifyDry` skipped.
                const vr_max: usize = @min(@as(usize, 3), p.reach);
                const vr_bn_max: usize = @min(p.joined, @as(usize, 3));
                if (vr_max >= 2) {
                    for (2..vr_bn_max + 1) |bn| {
                        for (2..vr_max + 1) |vr| {
                            const vn_short = @min(n_dense, p.reach -| vr);
                            try session.runProbe(.{ .kind = .verify_rows, .rows = vr, .batch_n = bn, .n = vn_short });
                            const vn_deep = p.reach -| vr;
                            if (vn_deep != vn_short) {
                                try session.runProbe(.{ .kind = .verify_rows, .rows = vr, .batch_n = bn, .n = vn_deep });
                            }
                        }
                    }
                }
            }
        } else {
            const loop_active = if (xfm.arch_state.qwen4.loop) |lp| lp.isActive() else false;
            if (@import("qwen4_sched.zig").batches(cfg) and !loop_active) {
                const batch_n: usize = @min(@max(@as(usize, cfg.max_concurrent), 2), MAX_BATCH_ROWS);
                for (2..batch_n + 1) |bn| {
                    if (!has_affine8 and bn != 2 and bn != batch_n) continue;
                    try session.runProbe(.{ .kind = .decode_padded, .rows = 1, .batch_n = bn, .n = deep, .capture_hidden = p.has_mtp });
                }
                try session.runProbe(.{ .kind = .decode_padded, .rows = 1, .batch_n = 2, .n = deep, .capture_hidden = !p.has_mtp });
                if (n_dense != deep) {
                    try session.runProbe(.{ .kind = .decode_padded, .rows = 1, .batch_n = 2, .n = n_dense, .capture_hidden = p.has_mtp });
                    if (batch_n > 2) {
                        try session.runProbe(.{ .kind = .decode_padded, .rows = 1, .batch_n = batch_n, .n = n_dense, .capture_hidden = p.has_mtp });
                    }
                }
            }
            if (p.has_mtp) {
                const mtp_bn: usize = @min(@max(@as(usize, cfg.max_concurrent), 3), qwen4_plan_exec.max_mtp_joined_slots);
                for (2..mtp_bn + 1) |bn| {
                    if (!has_affine8 and bn != 2 and bn != 3 and bn != mtp_bn) continue;
                    try session.runProbe(.{ .kind = .mtp_batch, .rows = 1, .batch_n = bn, .n = deep, .mtp_project = .mixed_last_row });
                    try session.runProbe(.{ .kind = .mtp_batch, .rows = 1, .batch_n = bn, .n = deep, .mtp_project = .last_row });
                }
                if (n_dense != deep) {
                    try session.runProbe(.{ .kind = .mtp_batch, .rows = 1, .batch_n = 2, .n = n_dense, .mtp_project = .mixed_last_row });
                    try session.runProbe(.{ .kind = .mtp_batch, .rows = 1, .batch_n = 2, .n = n_dense, .mtp_project = .last_row });
                }
            }
        }
    }

    // 5. Vision image splice + M-RoPE prefill/decode/verify/MTP paths when the pack carries a vision tower.
    if ((cfg.qwen_vision or cfg.keeps_tower) and cfg.image_token_id != 0 and cfg.image_token_id < cfg.vocab_size) {
        const use_mrope = cfg.mrope_section[0] != 0;
        const img_narrow: usize = @min(wide_chunk, @as(usize, 8));
        if (img_narrow > 4) {
            try session.runProbe(.{
                .kind = .wide,
                .rows = img_narrow,
                .n = 0,
                .has_img = true,
                .has_mrope = use_mrope,
                .skip_lm_head = false,
                .capture_hidden = p.has_mtp,
                .capture_hidden_all = p.has_mtp,
            });
        }
        if (wide_chunk > img_narrow and wide_chunk > 4) {
            try session.runProbe(.{
                .kind = .wide,
                .rows = wide_chunk,
                .n = 0,
                .has_img = true,
                .has_mrope = use_mrope,
                .skip_lm_head = false,
                .capture_hidden = p.has_mtp,
                .capture_hidden_all = p.has_mtp,
            });
        }
        if (use_mrope) {
            const deep = p.reach -| 1;
            const n_post = @min(@as(usize, 16), deep);
            if (n_post > 0) {
                try session.runProbe(.{ .kind = .decode, .rows = 1, .n = n_post, .has_mrope = true });
            }
            if (deep > 0 and deep != n_post) {
                try session.runProbe(.{ .kind = .decode, .rows = 1, .n = deep, .has_mrope = true });
            }
            if (p.has_mtp) {
                if (p.reach >= 2) {
                    const vn_post = @min(n_post, p.reach -| 2);
                    if (vn_post > 0) {
                        try session.runProbe(.{ .kind = .verify, .rows = 2, .n = vn_post, .has_mrope = true, .capture_hidden = true, .capture_hidden_all = true });
                    }
                    const vn_deep = p.reach -| 2;
                    if (vn_deep > 0 and vn_deep != vn_post) {
                        try session.runProbe(.{ .kind = .verify, .rows = 2, .n = vn_deep, .has_mrope = true, .capture_hidden = true, .capture_hidden_all = true });
                    }
                }
                if (img_narrow > 1) {
                    try session.runProbe(.{ .kind = .mtp_history, .rows = img_narrow, .n = 0, .has_mrope = true });
                }
                for ([_]qwen4_mtp.Qwen4MtpProject{ .mixed_last_row, .last_row }) |proj| {
                    if (n_post > 0) {
                        try session.runProbe(.{ .kind = .mtp_head, .rows = 1, .n = n_post, .has_mrope = true, .mtp_project = proj });
                    }
                    if (deep > 0 and deep != n_post) {
                        try session.runProbe(.{ .kind = .mtp_head, .rows = 1, .n = deep, .has_mrope = true, .mtp_project = proj });
                    }
                }
            }
        }
    }

    const ms = (@import("../load_clock.zig").now() - t0) / std.time.ns_per_ms;
    log.info("[qwen4-plan] dry warm: {d} pipelines from {d} probes ({d} passes) in {d} ms\n", .{ core.pipelines - made0, session.probes_ran, session.passes_ran, ms });
    return true;
}

pub fn recordChecked(xfm: *Trunk, p: *Plans, gpa: std.mem.Allocator, probe: Probe) !Passes {
    const Ctx = struct { xfm: *Trunk, p: *Plans, probe: Probe };
    const runOne = struct {
        fn f(c: Ctx, alloc: std.mem.Allocator, fill: core.Fill, driver: *plan.Driver) !plan_trace.Trace {
            return runOneDryProbe(c.xfm, c.p, alloc, c.probe, fill, driver);
        }
    }.f;
    var mm: plan.probe.Mismatch = undefined;
    return plan.probe.recordChecked(gpa, core.Fill.zeros, core.Fill.ramp, &mm, Ctx{ .xfm = xfm, .p = p, .probe = probe }, runOne) catch |e| switch (e) {
        error.ProbeDataSteers => {
            if (mm == .trace) {
                log.err("[qwen4-plan] probe {t} rows={d} n={d} differs between zeros and ramp ({t} at {d})\n", .{ probe.kind, probe.rows, probe.n, mm.trace.diff.what, mm.trace.diff.at });
            }
            return error.Qwen4PlanDataSteers;
        },
        else => return e,
    };
}

fn measureProbe(xfm: *Trunk, p: *Plans, target: *plan.region.Need, probe_in: Probe) !void {
    var probe = probe_in;
    if (DrySlot.localMtpCap(xfm)) |cap| {
        if ((probe.kind == .mtp_history or probe.kind == .mtp_head) and probe.rows > cap) {
            probe.rows = cap;
            probe.n = @min(probe.n, cap -| probe.rows);
        }
    }
    var passes = try recordChecked(xfm, p, p.gpa, probe);
    defer passes.deinit();
    try plan.probe.foldNeed(p.gpa, target, &passes, p.alignment, p.guard);
}

fn prepareSharedCaches(xfm: *Trunk, joined: usize) !void {
    const s = xfm.s;
    const cfg = &xfm.config;
    const scope = mlx.engine.enter(s);
    defer scope.end();
    try @import("sushi_exl3").rate_groups.prepareSharedCaches(s);
    _ = try @import("../hc_prefill.zig").sigmoidTable(s);
    _ = try trunk_mod.swigluSigTable(s, .bfloat16, xfm.allocator);
    _ = try trunk_mod.swigluSigTable(s, .float16, xfm.allocator);
    try @import("qwen4_hc.zig").prepareSharedCache(s, cfg.rms_norm_eps);
    try @import("qwen4_gdn.zig").prepareSharedConstants(xfm);
    if (xfm.arch_state.qwen4.gdn_q_scale) |qs| {
        const gdn_dec = @import("gdn_decode.zig");
        const a_log_dtype: mlx.mlx_dtype = blk: {
            if (xfm.moe_layers) |layers| {
                for (layers) |*lw| {
                    if (lw.attn == .linear and lw.attn.linear.A_log.ctx != null) {
                        break :blk mlx.mlx_array_dtype(lw.attn.linear.A_log);
                    }
                }
            }
            break :blk .float32;
        };
        try gdn_dec.prepareFoldAndReplay(.{
            .hk = @intCast(cfg.linear_num_key_heads),
            .hv = @intCast(cfg.linear_num_value_heads),
            .dk = @intCast(cfg.linear_key_head_dim),
            .dv = @intCast(cfg.linear_value_head_dim),
        }, @intCast(@min(mtp_mod.MAX_DEPTH + 1, gdn_dec.MAX_SEQ)), cfg.gdnStateDtype(), cfg.gdnGateDtype(), a_log_dtype, !cfg.kda_sigmoid_out_gate, qs, xfm.arch_state.qwen4.gdn_k_scale.?, xfm.arch_state.qwen4.gdn_eps.?, s);
    }
    if (xfm.yarn.mscale) |ym| _ = try trunk_mod.constTableAs(ym, .bfloat16, &xfm.yarn.mscale_cast, s);
    const rope_dims: c_int = @intFromFloat(@as(f32, @floatFromInt(cfg.head_dim)) * cfg.partial_rotary_factor);
    try xfm.prepareSharedConsts(rope_dims, cfg.rope_theta);
    // Warm the batched-decode dynamic RoPE stock PSO (`rope_[freqs_]bfloat16_[transpose]`)
    // before `core.seal()`: solo `cooler_warm` runs fused `sushi_qk_norm_rope*` and fused
    // `sushi_qsa_idx_q_norm_rope`, so dense BF16 models with `coolerRows.rows == 1` would
    // otherwise compile `rope_bfloat16_` late on the first concurrent batched decode.
    if (rope_dims > 0 and cfg.head_dim > 0) {
        const use_yarn = xfm.yarnActive();
        const rope_base = mlx.mlx_optional_float{ .value = cfg.rope_theta, .has_value = !use_yarn };
        const rope_freqs: mlx.mlx_array = if (use_yarn) xfm.yarn.freqs.? else .{ .ctx = null };
        var q_w = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(q_w);
        try mlx.check(mlx.mlx_zeros(&q_w, &[_]c_int{ 2, 1, 2, @intCast(cfg.head_dim) }, 4, .bfloat16, s));
        var q_t = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(q_t);
        const perm = [_]c_int{ 0, 2, 1, 3 };
        try mlx.check(mlx.mlx_transpose_axes(&q_t, q_w, &perm, 4, s));
        const off_w = try mlx.newData(&[_]i32{ 0, 1 }, &[_]c_int{2}, .int32);
        defer _ = mlx.mlx_array_free(off_w);
        var q_ro = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(q_ro);
        try mlx.check(mlx.mlx_fast_rope_dynamic(&q_ro, q_t, rope_dims, false, rope_base, 1.0, off_w, rope_freqs, s));
        try mlx.check(mlx.mlx_array_eval(q_ro));
    }
    if (!xfm.yarnActive()) {
        const idx_rope_dims: c_int = @intFromFloat(@as(f32, @floatFromInt(cfg.indexer_head_dim)) * cfg.partial_rotary_factor);
        const extra_dims = [_]c_int{
            idx_rope_dims,
            @intCast(cfg.indexer_head_dim),
            @intCast(cfg.head_dim),
        };
        for (extra_dims) |rd| {
            if (rd > 0 and rd != rope_dims and @rem(rd, 2) == 0) {
                const inv = try xfm.ropeInvFreq(rd, cfg.rope_theta);
                defer _ = mlx.mlx_array_free(inv);
                try mlx.check(mlx.mlx_array_eval(inv));
            }
        }
    }
    try @import("qwen4_qsa_select.zig").qsaScoreFusedArm(s);
    try @import("qwen4_qsa_gather.zig").qsaNaxArm(s);
    if (cfg.indexer_compress_ratio > 0 and cfg.indexer_budget >= cfg.indexer_compress_ratio) {
        const kb: c_int = @intCast(cfg.indexer_budget / cfg.indexer_compress_ratio);
        try @import("qwen4_qsa_select.zig").makeSelectAhead(s, kb);
    }
    // Warm every Cooler-native loop PSO before `core.seal()` so looped forwards compile `0` late pipelines.
    if (xfm.arch_state.qwen4.loop) |lp| if (lp.isActive()) {
        try lp.warmPipelines(s, if (xfm.arch_state.qwen4.stream_f32) .float32 else .bfloat16);
    };
    try @import("../moe_router.zig").prepareSharedCache(s, cfg.router_scaling_factor);
    if (xfm.arch_state.qwen4.mtp != null) {
        const seen_penalty = @import("../seen_penalty.zig");
        const vocab: c_int = @intCast(cfg.vocab_size);
        var blk_w = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(blk_w);
        try mlx.check(mlx.mlx_zeros(&blk_w, &[_]c_int{ 1, 2, vocab }, 3, .bfloat16, s));
        const ids_w = try mlx.newData(&[_]i32{ 1, 2 }, &[_]c_int{ 1, 2 }, .int32);
        defer _ = mlx.mlx_array_free(ids_w);
        const committed_w = try seen_penalty.buildCounts(xfm.allocator, &.{ 1, 2, 2 }, cfg.vocab_size);
        defer _ = mlx.mlx_array_free(committed_w);
        var shifted_w = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(shifted_w);
        try seen_penalty.shiftRows(&shifted_w, blk_w, ids_w, committed_w, .{ .repeat = 1.1, .presence = 0.5, .frequency = 0.25 }, s);
        try mlx.check(mlx.mlx_array_eval(shifted_w));
    }
    const vqmm = @import("../verify_qmm.zig");
    const qdim: usize = @as(usize, cfg.num_attention_heads) * cfg.head_dim;
    const kvdim: usize = @as(usize, cfg.num_key_value_heads) * cfg.head_dim;
    const kdim: usize = @as(usize, cfg.linear_num_key_heads) * cfg.linear_key_head_dim;
    const vdim: usize = @as(usize, cfg.linear_num_value_heads) * cfg.linear_value_head_dim;
    const hcdim: usize = @as(usize, cfg.hc_count) * cfg.hidden_size;
    const dims = [_]usize{
        1,
        cfg.hidden_size,
        cfg.intermediate_size,
        cfg.moe_intermediate_size,
        2 * cfg.moe_intermediate_size,
        cfg.shared_expert_intermediate_size,
        2 * cfg.shared_expert_intermediate_size,
        cfg.vocab_size,
        cfg.num_experts,
        @max(cfg.num_experts_per_tok, 1),
        qdim,
        2 * qdim,
        kvdim,
        2 * kdim + vdim,
        2 * kdim + 2 * vdim,
        vdim,
        cfg.linear_num_value_heads,
        2 * cfg.linear_num_value_heads,
        hcdim,
        cfg.hc_count,
        2 * cfg.hc_count,
        @as(usize, cfg.hc_count) * cfg.hc_count,
        cfg.hc_lowrank,
        @as(usize, cfg.hc_count) * cfg.hc_lowrank,
        @as(usize, cfg.hc_count) * cfg.hc_count + 2 * cfg.hc_count,
        cfg.ple_embed_dim,
        cfg.indexer_n_heads * cfg.indexer_head_dim,
        @as(usize, cfg.indexer_n_heads) + cfg.indexer_head_dim,
        32,
        2560,
        248320,
        10,
    };
    for (dims) |d| {
        if (d > 0) _ = try vqmm.cachedScalarInt(@intCast(d));
    }
    try warmLinearDims(xfm);
    const vr_cap: usize = mtp_mod.MAX_DEPTH + 1;
    const j_cap: usize = @min(joined, MAX_BATCH_ROWS);
    // Cooler `swiglu` allocates its own scalar via `mlx.newInt(ni)` rather than `side_cache.ints`,
    // so keep `warmMlpRows` bounded at 1..32 to avoid evicting active kernel dim scalars from the
    // 256-slot process-wide `side_cache.ints` LRU.
    for (1..33) |rows| try warmMlpRows(cfg, &.{rows});
    try warmMlpRows(cfg, &.{ mtp_mod.MAX_DEPTH + 1, mtp_mod.MAX_DEPTH + 2, j_cap, vr_cap * j_cap, vr_cap * 2 });
}

fn dimHint(d: u32) ?u32 {
    return if (d > 0) d else null;
}

fn warmTripleDims(cfg: *const trunk_mod.ModelConfig, w: Arr, s_arr: Arr, in_dim: ?u32) !void {
    if (w.ctx == null) return;
    const vqmm = @import("../verify_qmm.zig");
    const wsh = mlx.getShape(w);
    if (wsh.len < 2) return;
    const n = wsh[wsh.len - 2];
    const cols = wsh[wsh.len - 1];
    if (s_arr.ctx == null) {
        if (n > 0) _ = try vqmm.cachedScalarInt(n);
        if (cols > 0) _ = try vqmm.cachedScalarInt(cols);
        return;
    }
    const dt = mlx.mlx_array_dtype(w);
    if (dt == .uint16) return;
    if (dt == .uint8) {
        if (cols > 0) _ = try vqmm.cachedScalarInt(cols);
        if (n > 0) _ = try vqmm.cachedScalarInt(n);
        return;
    }
    const qp = try @import("../layer_weights.zig").computeQuantParams(cfg, w, s_arr, in_dim);
    const k: c_int = if (qp.bits > 0) @intCast(@as(usize, @intCast(cols)) * 32 / qp.bits) else cols;
    if (k > 0) _ = try vqmm.cachedScalarInt(k);
    if (n > 0) _ = try vqmm.cachedScalarInt(n);
}

fn warmLinear(cfg: *const trunk_mod.ModelConfig, lin: *const @import("../layer_weights.zig").Linear, in_dim: ?u32) !void {
    const vqmm = @import("../verify_qmm.zig");
    switch (lin.*) {
        .absent, .trellis => {},
        .dense => |w| try warmTripleDims(cfg, w, .{ .ctx = null }, in_dim),
        .fp8_block => |f| try warmTripleDims(cfg, f.w, f.s, in_dim),
        .affine => |*a| {
            const wsh = mlx.getShape(a.w);
            if (wsh.len < 2) return;
            const qp = a.solvedParams() orelse try @import("../layer_weights.zig").computeQuantParams(cfg, a.w, a.s, in_dim);
            const k: c_int = if (qp.bits > 0) @intCast(@as(usize, @intCast(wsh[wsh.len - 1])) * 32 / qp.bits) else wsh[wsh.len - 1];
            const n = wsh[wsh.len - 2];
            if (k > 0) _ = try vqmm.cachedScalarInt(k);
            if (n > 0) _ = try vqmm.cachedScalarInt(n);
        },
    }
}

fn warmHcDims(cfg: *const trunk_mod.ModelConfig, hc: *const @import("../layer_weights.zig").HcWeights) !void {
    const hc_in: ?u32 = if (cfg.hc_count > 0 and cfg.hidden_size > 0) cfg.hc_count * cfg.hidden_size else null;
    const down_sh = mlx.getShape(hc.down_w);
    const up_in: ?u32 = if (down_sh.len >= 2 and down_sh[0] > 0) @intCast(down_sh[0]) else null;
    try warmLinear(cfg, &hc.down, hc_in);
    try warmLinear(cfg, &hc.up, up_in);
    try warmLinear(cfg, &hc.inject, hc_in);
}

fn warmLayerLinearDims(cfg: *const trunk_mod.ModelConfig, lw: *const @import("../layer_weights.zig").MoeLayerWeights) !void {
    const hidden = dimHint(cfg.hidden_size);
    if (lw.hc_attn) |*hc| try warmHcDims(cfg, hc);
    if (lw.hc_mlp) |*hc| try warmHcDims(cfg, hc);
    if (lw.ple) |*ple| {
        try warmLinear(cfg, &ple.key, hidden);
        try warmLinear(cfg, &ple.value, hidden);
    }
    switch (lw.attn) {
        .full => |*fa| {
            const o_in = dimHint(cfg.num_attention_heads * cfg.head_dim);
            try warmLinear(cfg, &fa.q, hidden);
            try warmLinear(cfg, &fa.k, hidden);
            try warmLinear(cfg, &fa.v, hidden);
            try warmLinear(cfg, &fa.o, o_in);
            try warmLinear(cfg, &fa.idx_qk, hidden);
        },
        .linear => |*la| {
            const out_in = dimHint(cfg.linear_num_value_heads * cfg.linear_value_head_dim);
            try warmLinear(cfg, &la.qkv, hidden);
            try warmLinear(cfg, &la.z, hidden);
            try warmLinear(cfg, &la.a, hidden);
            try warmLinear(cfg, &la.b, hidden);
            try warmLinear(cfg, &la.ab, hidden);
            try warmLinear(cfg, &la.out, out_in);
        },
    }
    switch (lw.mlp) {
        .dense => |*dw| {
            try warmLinear(cfg, &dw.gate, hidden);
            try warmLinear(cfg, &dw.up, hidden);
            try warmLinear(cfg, &dw.down, dimHint(cfg.intermediate_size));
        },
        .moe => |*mw| {
            try warmLinear(cfg, &mw.router, hidden);
            try warmLinear(cfg, &mw.shared_gate, hidden);
            try warmLinear(cfg, &mw.shared_up, hidden);
            try warmLinear(cfg, &mw.shared_down, dimHint(cfg.shared_expert_intermediate_size));
            try warmLinear(cfg, &mw.shared_expert_gate, hidden);
            try warmTripleDims(cfg, mw.switch_gate_w, mw.switch_gate_s, hidden);
            try warmTripleDims(cfg, mw.switch_up_w, mw.switch_up_s, hidden);
            try warmTripleDims(cfg, mw.switch_down_w, mw.switch_down_s, dimHint(cfg.moe_intermediate_size));
        },
    }
}

fn warmLinearDims(xfm: *Trunk) !void {
    const cfg = &xfm.config;
    const hidden = dimHint(cfg.hidden_size);
    try warmLinear(cfg, &xfm.head.linear, hidden);
    try warmTripleDims(cfg, xfm.head.w, xfm.head.s, hidden);
    if (xfm.arch_state.qwen4.mixer) |*mx| try warmHcDims(cfg, mx);
    if (xfm.arch_state.qwen4.mtp) |*mtp| {
        try warmLinear(cfg, &mtp.fc_emb, hidden);
        try warmLinear(cfg, &mtp.fc_hid, hidden);
        try warmHcDims(cfg, &mtp.mixer);
        try warmLayerLinearDims(cfg, &mtp.layer);
    }
    if (xfm.moe_layers) |layers| {
        for (layers) |*lw| try warmLayerLinearDims(cfg, lw);
    }
}

fn warmMlpRows(cfg: *const trunk_mod.ModelConfig, row_counts: []const usize) !void {
    const vqmm = @import("../verify_qmm.zig");
    const mlp_dims = [_]usize{
        cfg.intermediate_size,
        cfg.moe_intermediate_size,
        cfg.shared_expert_intermediate_size,
    };
    for (mlp_dims) |d| {
        if (d == 0) continue;
        for (row_counts) |r| {
            if (r > 0) _ = try vqmm.cachedScalarInt(@intCast(r * d));
        }
    }
}

/// Measures all Qwen4 D97 narrow envelopes via worst-case dry probes.
pub fn record(xfm: *Trunk, gpa: std.mem.Allocator, reach: usize, kv: KVQuantConfig, joined: usize) !*Plans {
    const t0 = @import("../load_clock.zig").now();
    try prepareSharedCaches(xfm, joined);
    const cfg = &xfm.config;
    {
        const qsa_attn = @import("qwen4_qsa_attn.zig");
        const qhc = @import("qwen4_hc.zig");
        const scope = mlx.engine.enter(xfm.s);
        defer scope.end();
        try qsa_attn.settleQsaAttnWidth(xfm.s, cfg, kv);
        if (xfm.arch_state.qwen4.mtp != null) try qsa_attn.settleQsaAttnWidth(xfm.s, cfg, qwen4_common.qwen4MtpHeadKvConfig(kv));
        if (xfm.arch_state.qwen4.kv_offload) |rt| {
            try qsa_attn.settleQsaAttnSlabWidth(xfm.s, cfg, kv);
            if (rt.mtp_layer_ord != null and xfm.arch_state.qwen4.mtp != null) try qsa_attn.settleQsaAttnSlabWidth(xfm.s, cfg, qwen4_common.qwen4MtpHeadKvConfig(kv));
        }
        try qhc.settleHcFused8D(xfm);
    }
    const p = try gpa.create(Plans);
    errdefer gpa.destroy(p);
    const final_span: usize = @max(
        @as(usize, prefill_plan.final_span_rows),
        @as(usize, @import("../sampler_draw.zig").max_rows) * 2 + 1,
    );
    p.* = .{
        .gpa = gpa,
        .reach = reach,
        .joined = if (joined > 1) @min(joined, MAX_BATCH_ROWS) else 0,
        .kv = kv,
        .has_mtp = xfm.arch_state.qwen4.mtp != null,
        .ids_cap = @intCast(@max(prefill_plan.widestPrefillWidth(cfg), 8192)),
        .logits_rows = @intCast(@max(
            if (xfm.arch_state.qwen4.mtp != null) mtp_mod.MAX_DEPTH + 1 else 1,
            @max(joined, final_span),
        )),
    };
    errdefer p.deinit();

    try p.makeLogitsBlocks(xfm);
    try p.makeIdsBlock(xfm);
    try p.makePassFixed(xfm);
    if (xfm.expert_stream) |eng| try eng.fixSpecMaps();

    const ratio: usize = @max(cfg.indexer_compress_ratio, 1);
    const budget: usize = cfg.indexer_budget;
    var depths: [6]usize = .{
        0,
        @min(1, reach -| 1),
        @min(ratio, reach -| 1),
        @min(budget -| 1, reach -| 1),
        @min(budget + ratio, reach -| 1),
        reach -| 1,
    };
    var probes: usize = 0;

    // 1. Serial 1-row decode at key QSA/GDN context boundaries.
    for (depths, 0..) |n, idx| {
        var dup = false;
        for (depths[0..idx]) |prev| if (prev == n) {
            dup = true;
            break;
        };
        if (dup) continue;
        try measureProbe(xfm, p, &p.narrow, .{ .kind = .decode, .rows = 1, .n = n });
        probes += 1;
        if (p.has_mtp) {
            try measureProbe(xfm, p, &p.narrow, .{ .kind = .decode, .rows = 1, .n = n, .capture_hidden = true });
            try measureProbe(xfm, p, &p.narrow, .{ .kind = .decode, .rows = 1, .n = n, .capture_stream = true });
            probes += 2;
        }
    }
    // Cover DFlash / tap `capture_layers` (`hcStreamMean` + fixed retention) on narrow decode.
    try measureProbe(xfm, p, &p.narrow, .{ .kind = .decode, .rows = 1, .n = reach -| 1, .capture_layers = true });
    probes += 1;

    // 2. Spec verify blocks, rollback replay, MTP head, draft select, and glue ops.
    if (p.has_mtp) {
        const deep = reach -| 1;
        const v_max: usize = @min(mtp_mod.MAX_DEPTH + 1, reach);
        if (v_max >= 2) {
            var vr_buf: [plan.cliffs.verify_buf_len]usize = undefined;
            for (verifyProbeWidths(v_max, &vr_buf)) |vr| {
                try measureProbe(xfm, p, &p.narrow, .{
                    .kind = .verify,
                    .rows = vr,
                    .n = deep -| vr,
                    .capture_hidden = true,
                    .capture_hidden_all = true,
                });
                probes += 1;
            }
            try measureProbe(xfm, p, &p.narrow, .{ .kind = .rollback, .rows = v_max, .n = deep -| v_max, .accepted = 0 });
            if (v_max > 2) try measureProbe(xfm, p, &p.narrow, .{ .kind = .rollback, .rows = v_max, .n = deep -| v_max, .accepted = @intCast(v_max - 2) });
            probes += 2;
        }
        for ([3]qwen4_mtp.Qwen4MtpProject{ .last_row, .mixed_last_row, .none }) |proj| {
            const mtp_rows = @min(mtp_mod.MAX_DEPTH + 2, reach);
            try measureProbe(xfm, p, &p.narrow, .{ .kind = .mtp_head, .rows = 1, .n = deep, .mtp_project = proj });
            try measureProbe(xfm, p, &p.narrow, .{ .kind = .mtp_head, .rows = mtp_rows, .n = deep -| mtp_rows, .mtp_project = proj });
        }
        try measureProbe(xfm, p, &p.narrow, .{ .kind = .draft_select, .rows = 1, .n = deep });
        try measureProbe(xfm, p, &p.narrow, .{ .kind = .glue_ops, .rows = mtp_mod.MAX_DEPTH, .n = deep });
        probes += 8;
    }
    if (cfg.dflash.loaded) {
        const deep = reach -| 1;
        const replay_v_max: usize = @min(mtp_mod.MAX_DEPTH + 1, reach);
        if (!p.has_mtp and replay_v_max >= 2) {
            try measureProbe(xfm, p, &p.narrow, .{ .kind = .rollback, .rows = replay_v_max, .n = deep -| replay_v_max, .accepted = 0 });
            probes += 1;
            if (replay_v_max > 2) {
                try measureProbe(xfm, p, &p.narrow, .{ .kind = .rollback, .rows = replay_v_max, .n = deep -| replay_v_max, .accepted = @intCast(replay_v_max - 2) });
                probes += 1;
            }
        }
        const dflash_v_max: usize = @min(@import("qwen4_gdn.zig").maxSpecVerifyRowsFor(cfg), reach);
        if (dflash_v_max >= 2 and dflash_v_max != replay_v_max) {
            try measureProbe(xfm, p, &p.narrow, .{ .kind = .rollback, .rows = dflash_v_max, .n = deep -| dflash_v_max, .accepted = 0 });
            probes += 1;
            if (dflash_v_max > 2) {
                try measureProbe(xfm, p, &p.narrow, .{ .kind = .rollback, .rows = dflash_v_max, .n = deep -| dflash_v_max, .accepted = @intCast(dflash_v_max - 2) });
                probes += 1;
            }
        }
    }

    // 3. Grouped decode and grouped verify rows.
    if (p.joined > 1) {
        const deep = reach -| 1;
        const mtp_bn: usize = @min(p.joined, qwen4_plan_exec.max_mtp_joined_slots);
        // Probe the 16-row exact BF16 NAX ceiling (`mtp_bn`), the widest joined-MoE width below
        // `moeVerifyRows`'s solo-fallback cliff (`(4*E - 1) / top_k`), and the full `p.joined` ceiling
        // so `p.narrow` covers BF16 k-split partials, joined-MoE `>16` scratch (even with `--no-mtp`),
        // and `p.joined` `projectRowsI8` scratch.
        const decode_bns = decodeProbeWidths(p.joined, cfg.num_experts, cfg.num_experts_per_tok);
        var probed_slots_bn = false;
        const slots_bn: usize = @min(p.joined, @import("../attn_kernels.zig").QSA_ATTN_SLOTS_MAX);
        for (decode_bns.vals[0..decode_bns.len]) |bn| {
            if (bn == slots_bn) probed_slots_bn = true;
            try measureProbe(xfm, p, &p.narrow, .{ .kind = .decode_rows, .rows = 1, .batch_n = bn, .n = deep, .capture_hidden = true });
            probes += 1;
            if (p.has_mtp and (bn == 2 or bn == mtp_bn)) {
                const v_row_cap: usize = @min(mtp_mod.MAX_DEPTH + 1, reach);
                try measureProbe(xfm, p, &p.narrow, .{ .kind = .verify_rows, .rows = v_row_cap, .batch_n = bn, .n = deep -| v_row_cap });
                try measureProbe(xfm, p, &p.narrow, .{ .kind = .mtp_batch, .rows = 1, .batch_n = bn, .n = deep, .mtp_project = .mixed_last_row });
                try measureProbe(xfm, p, &p.narrow, .{ .kind = .mtp_batch, .rows = 1, .batch_n = bn, .n = deep, .mtp_project = .last_row });
                probes += 3;
            }
        }
        // Cover worst-case slot-batched QSA split-K `pacc` storage (`bn <= QSA_ATTN_SLOTS_MAX`) on decode.
        if (!probed_slots_bn and slots_bn >= 2) {
            try measureProbe(xfm, p, &p.narrow, .{ .kind = .decode_rows, .rows = 1, .batch_n = slots_bn, .n = deep, .capture_hidden = true });
            probes += 1;
        }
        if (p.has_mtp and mtp_bn == 16) {
            // Exercise `mtpCoarseNax`'s `m < 16` zero-pad branch (`naxPadTo16Mult`) in `record()` / `recordChecked`
            // even when `p.joined >= 16` (where `bn == 2` declines NAX and `bn == 16` skips padding).
            try measureProbe(xfm, p, &p.narrow, .{ .kind = .mtp_batch, .rows = 1, .batch_n = 3, .n = deep, .mtp_project = .mixed_last_row });
            try measureProbe(xfm, p, &p.narrow, .{ .kind = .mtp_batch, .rows = 1, .batch_n = 3, .n = deep, .mtp_project = .last_row });
            probes += 2;
        }
        if (p.has_mtp) {
            const v_row_cap: usize = @min(mtp_mod.MAX_DEPTH + 1, reach);
            // Cover worst-case slot-batched QSA verify `pacc` (`bn in {3, 4}`, `bn * rows <= joinedMaxRows`).
            const verify_joined_cap: usize = @min(p.joined, @as(usize, @intCast(qwen4_common.joinedMaxRows(xfm.s))));
            for (wideVerifyProbes(verify_joined_cap, reach, mtp_bn)) |maybe_probe| {
                const probe = maybe_probe orelse continue;
                try measureProbe(xfm, p, &p.narrow, probe);
                probes += 1;
            }
            for ([_]usize{ 3, 4 }) |sbn| {
                if (verify_joined_cap >= sbn * 2) {
                    const srows: usize = @min(v_row_cap, verify_joined_cap / sbn);
                    if (srows >= 2) {
                        try measureProbe(xfm, p, &p.narrow, .{ .kind = .verify_rows, .rows = srows, .batch_n = sbn, .n = deep -| srows });
                        probes += 1;
                    }
                }
            }
            // Joined lm_head (`row.seq <= 6` and `total <= p.joined`) and narrow `rows == 2` / `rows == 4` joined verify
            // (covering `CAP == 2` GDN nocap fold and up to 32-row joined projections) are not all reached at `v_row_cap == 9`.
            const join_rows: usize = @min(6, v_row_cap);
            if (join_rows >= 2 and join_rows < v_row_cap) {
                try measureProbe(xfm, p, &p.narrow, .{ .kind = .verify_rows, .rows = join_rows, .batch_n = 2, .n = deep -| join_rows });
                probes += 1;
                const wide_join_bn: usize = @min(verify_joined_cap / join_rows, mtp_bn);
                if (wide_join_bn > 2) {
                    try measureProbe(xfm, p, &p.narrow, .{ .kind = .verify_rows, .rows = join_rows, .batch_n = wide_join_bn, .n = deep -| join_rows });
                    probes += 1;
                }
            }
            if (v_row_cap >= 4 and p.joined >= 4) {
                const four_bn: usize = @min(verify_joined_cap / 4, mtp_bn, 8);
                try measureProbe(xfm, p, &p.narrow, .{ .kind = .verify_rows, .rows = 4, .batch_n = 4, .n = deep -| 4 });
                probes += 1;
                if (four_bn > 4) {
                    try measureProbe(xfm, p, &p.narrow, .{ .kind = .verify_rows, .rows = 4, .batch_n = four_bn, .n = deep -| 4 });
                    probes += 1;
                }
            }
            const fold_bn: usize = @min(p.joined / 2, mtp_bn);
            if (v_row_cap > 2 and fold_bn >= 2) {
                try measureProbe(xfm, p, &p.narrow, .{ .kind = .verify_rows, .rows = 2, .batch_n = fold_bn, .n = deep -| 2 });
                probes += 1;
            }
        }
    } else {
        const deep = reach -| 1;
        const loop_active = if (xfm.arch_state.qwen4.loop) |lp| lp.isActive() else false;
        if (@import("qwen4_sched.zig").batches(cfg) and !loop_active) {
            const batch_n: usize = @min(@max(@as(usize, cfg.max_concurrent), 2), MAX_BATCH_ROWS);
            try measureProbe(xfm, p, &p.narrow, .{ .kind = .decode_padded, .rows = 1, .batch_n = batch_n, .n = deep, .capture_hidden = p.has_mtp });
            probes += 1;
        }
        if (p.has_mtp) {
            try measureProbe(xfm, p, &p.narrow, .{ .kind = .mtp_batch, .rows = 1, .batch_n = 3, .n = deep, .mtp_project = .mixed_last_row });
            try measureProbe(xfm, p, &p.narrow, .{ .kind = .mtp_batch, .rows = 1, .batch_n = 3, .n = deep, .mtp_project = .last_row });
            probes += 2;
        }
    }

    // Cover 1-row multimodal QSA pooled-key M-RoPE (`qsaPooledKeys` triggers on every `ratio`-th token) inside `p.narrow`.
    if (cfg.mrope_section[0] != 0 and cfg.indexer_budget > 0 and reach >= 2) {
        const n_mrope: usize = if (reach > ratio) ((reach -| 1) / ratio) * ratio - 1 else reach -| 1;
        try measureProbe(xfm, p, &p.narrow, .{ .kind = .decode, .rows = 1, .n = n_mrope, .has_mrope = true, .capture_hidden = p.has_mtp });
        probes += 1;
        if (p.has_mtp) {
            try measureProbe(xfm, p, &p.narrow, .{ .kind = .mtp_head, .rows = 1, .n = n_mrope, .has_mrope = true, .mtp_project = .mixed_last_row });
            probes += 1;
        }
    }

    const narrow_layout = plan.region.withNarrowHeadroom(p.narrow, p.alignment);
    const ms = (@import("../load_clock.zig").now() - t0) / std.time.ns_per_ms;
    log.info("[qwen4-plan] {d} worst-case probes to {d}: raw narrow scratch {d} KB (with headroom {d} KB), host ring {d} KB x 2; recorded in {d} ms\n", .{
        probes,
        reach,
        p.narrow.scratch >> 10,
        narrow_layout.scratch >> 10,
        narrow_layout.host >> 10,
        ms,
    });
    return p;
}

pub fn recordEncode(p: *Plans, encode: Encode) !void {
    p.encode = try qwen4_encode_plan.need(encode.tower, p.gpa, encode.max_patches, p.alignment, p.guard);
}

fn trunkHasFp8Block(xfm: *const Trunk) bool {
    if (xfm.config.fp8_block128_trunk or xfm.head.linear == .fp8_block) return true;
    const layers = xfm.moe_layers orelse return false;
    for (layers) |*lw| {
        switch (lw.attn) {
            .full => |*fa| if (fa.q == .fp8_block or fa.k == .fp8_block or fa.v == .fp8_block or fa.o == .fp8_block or fa.idx_qk == .fp8_block) return true,
            .linear => |*la| if (la.qkv == .fp8_block or la.z == .fp8_block or la.a == .fp8_block or la.b == .fp8_block or la.ab == .fp8_block or la.out == .fp8_block) return true,
        }
        switch (lw.mlp) {
            .dense => |*dm| if (dm.gate == .fp8_block or dm.up == .fp8_block or dm.down == .fp8_block) return true,
            .moe => |*mm| if (mm.shared_gate == .fp8_block or mm.shared_up == .fp8_block or mm.shared_down == .fp8_block) return true,
        }
    }
    return false;
}

fn trunkHasMxfp8(xfm: *const Trunk) bool {
    return xfm.config.quant_mode == .mxfp8;
}

fn preThresholdWidths(
    r_use: usize,
    nax_avail: bool,
    affine_on: bool,
    fp8_block_on: bool,
    mxfp8_on: bool,
    buf: *[3]usize,
) []const usize {
    const affine_int8 = @import("../affine_int8_nax.zig");
    const fp8_int8 = @import("../fp8_int8_nax.zig");
    const raw = [_]usize{
        if (nax_avail and affine_on and affine_int8.MIN_M > 1 and r_use >= affine_int8.MIN_M)
            affine_int8.MIN_M - 1
        else
            0,
        if (nax_avail and fp8_block_on and fp8_int8.block_min_m > 1 and r_use >= fp8_int8.block_min_m)
            fp8_int8.block_min_m - 1
        else
            0,
        if (nax_avail and mxfp8_on and fp8_int8.mxfp8_min_m > 1 and r_use >= fp8_int8.mxfp8_min_m)
            fp8_int8.mxfp8_min_m - 1
        else
            0,
    };
    var len: usize = 0;
    for (raw) |r| {
        if (r == 0) continue;
        var dup = false;
        for (buf[0..len]) |prev| if (prev == r) {
            dup = true;
            break;
        };
        if (dup) continue;
        buf[len] = r;
        len += 1;
    }
    return buf[0..len];
}

/// Deduplicated serial verify probe widths covering `2`, `6` (TP4 `wo_pair` ceiling), both sides of
/// the non-NAX EXL3 `projectRows` (`<= PROJECT_ROWS_MAX = 8`) -> `gemm_simdmat` (`>= 9`) cliff, and `v_max`.
pub fn verifyProbeWidths(v_max: usize, buf: []usize) []const usize {
    return plan.cliffs.verifyCliffWidths(v_max, buf);
}

/// Deduplicated wide prefill probe widths covering `r_use`, `span_lm`, odd tail `r_use - 1`,
/// `no_cadence`, pre-threshold NAX INT8 widths (`MIN_M - 1` / `fp8_min_m - 1`), and on non-NAX
/// GPUs both sides of the EXL3 `projectRows` (`<= PROJECT_ROWS_MAX = 8`) -> `gemm_simdmat` (`>= 9`) cliff.
pub fn wideProbeWidths(
    r_use: usize,
    span_lm: usize,
    no_cadence: usize,
    nax_avail: bool,
    affine_on: bool,
    fp8_block_on: bool,
    mxfp8_on: bool,
    buf: []usize,
) []const usize {
    var pre_buf: [3]usize = .{ 0, 0, 0 };
    const pre = preThresholdWidths(r_use, nax_avail, affine_on, fp8_block_on, mxfp8_on, &pre_buf);
    var pre_fixed: [3]usize = .{ 0, 0, 0 };
    for (pre, 0..) |v, i| pre_fixed[i] = v;
    return plan.cliffs.wideCliffWidths(.{
        .rows = r_use,
        .span_lm = span_lm,
        .extra = no_cadence,
        .nax_avail = nax_avail,
        .pre_thresholds = pre_fixed,
    }, buf);
}

/// Deduplicated wide probe widths run with `skip_lm_head = false` (final prompt spans, `cooler_warm`
/// narrow prompts, and non-MTP/DFlash wide forwards). On non-NAX GPUs, also covers both sides of the
/// EXL3 `projectRows` (`<= PROJECT_ROWS_MAX = 8`) -> `ROWS_SMAT` (`9..16`) -> `gemm_simdmat` (`>= 17`) cliffs.
pub fn lmSpanProbeWidths(
    r_use: usize,
    span_lm: usize,
    no_cadence: usize,
    nax_avail: bool,
    buf: []usize,
) []const usize {
    return plan.cliffs.lmSpanCliffWidths(r_use, span_lm, no_cadence, nax_avail, buf);
}

/// Deduplicated pre-threshold INT8 NAX probe widths for `.mtp_history` that are not already
/// covered by `{r_use, span_lm}`. Unlike `.wide`, `.mtp_history` does not probe `r_use - 1`
/// or `no_cadence`, so exact threshold chunks (`r_use == MIN_M`, `block_min_m`, or
/// `mxfp8_min_m`) must still emit their `threshold - 1` width here.
pub fn mtpPreThresholdWidths(
    r_use: usize,
    span_lm: usize,
    nax_avail: bool,
    affine_on: bool,
    fp8_block_on: bool,
    mxfp8_on: bool,
    buf: *[3]usize,
) []const usize {
    var pre_buf: [3]usize = undefined;
    const pre = preThresholdWidths(r_use, nax_avail, affine_on, fp8_block_on, mxfp8_on, &pre_buf);
    var len: usize = 0;
    for (pre) |r| {
        if (r == r_use or r == span_lm) continue;
        buf[len] = r;
        len += 1;
    }
    return buf[0..len];
}

const WideProbeContext = struct {
    r_use: usize,
    span_lm: usize,
    no_cadence: usize,
    nax_avail: bool,
    affine_on: bool,
    fp8_block_on: bool,
    mxfp8_on: bool,
    moe_bm32_tail: usize,
};

fn wideProbeContext(xfm: *const Trunk, rows: usize, reach: usize) WideProbeContext {
    const r_use = @max(@min(rows, reach), 1);
    const span_lm = @min(@max(
        @as(usize, prefill_plan.final_span_rows),
        @as(usize, @import("../sampler_draw.zig").max_rows) * 2 + 1,
    ), r_use);
    const no_cadence = @min(@as(usize, trunk_mod.Trunk.PREFILL_EVAL_MIN_SEQ - 1), r_use);
    const nax_avail = @import("../nax_gate.zig").verifyQmmNaxAvailable();
    const affine_on = @import("../affine_int8_nax.zig").enabled();
    const fp8_ref = @import("../fp8_block.zig").reference_route;
    const fp8_int8 = @import("../fp8_int8_nax.zig");
    return .{
        .r_use = r_use,
        .span_lm = span_lm,
        .no_cadence = no_cadence,
        .nax_avail = nax_avail,
        .affine_on = affine_on,
        .fp8_block_on = !fp8_ref and fp8_int8.blockEnabled() and trunkHasFp8Block(xfm),
        .mxfp8_on = !fp8_ref and fp8_int8.mxfp8Enabled() and trunkHasMxfp8(xfm),
        .moe_bm32_tail = exl3.policy.moeI8Bm32WarmRowsFor(r_use, xfm.config.num_experts, @intCast(xfm.config.num_experts_per_tok), exl3.device.current().class),
    };
}

fn wideProbeWidthsFor(xfm: *const Trunk, rows: usize, reach: usize, buf: []usize) []const usize {
    const ctx = wideProbeContext(xfm, rows, reach);
    var pre_buf: [3]usize = .{ 0, 0, 0 };
    const pre = preThresholdWidths(ctx.r_use, ctx.nax_avail, ctx.affine_on, ctx.fp8_block_on, ctx.mxfp8_on, &pre_buf);
    var pre_fixed: [3]usize = .{ 0, 0, 0 };
    for (pre, 0..) |v, i| pre_fixed[i] = v;
    return plan.cliffs.wideCliffWidths(.{
        .rows = ctx.r_use,
        .span_lm = ctx.span_lm,
        .extra = ctx.no_cadence,
        .nax_avail = ctx.nax_avail,
        .pre_thresholds = pre_fixed,
        .moe_bm32_tail = ctx.moe_bm32_tail,
    }, buf);
}

fn warmWideMlpRows(xfm: *Trunk, rows: usize, reach: usize) !void {
    if (rows == 0 or reach == 0) return;
    const cfg = &xfm.config;
    var widths_buf: [plan.cliffs.wide_buf_len]usize = undefined;
    const widths = wideProbeWidthsFor(xfm, rows, reach, &widths_buf);
    const wide = core.widePhase();
    defer wide.end();
    const scope = mlx.engine.enter(xfm.s);
    defer scope.end();
    try warmMlpRows(cfg, widths);
}

/// Deduplicated interior starting depths `0 < n < reach - r_use` that `regionAt` must probe at
/// `r_use` rows because wide scratch is non-monotonic across context depth:
/// - QSA gather / dense-rebuild ceilings (`QSA_GATHER_MIN_KV_DEFAULT`, `QSA_GATHER_MIN_KV_NAX`,
///   `QSA_DENSE_REBUILD_MAX_KV`);
/// - QSA row-chunked score-sheet sawtooth peaks (`qsaScorePeakBlocks`) whenever `reach` lands in a
///   chunk-step trough (e.g., 786K context aligns `raw = 341` down to the 128-row `.h4` tile `256` ->
///   192 MiB sheet, while interior depths like `pos = 159744` hit 237 MiB and `nb = 34952` hits 256 MiB);
/// - `prefillEvalCadence` 4->1 cliff (`prefillEvalCadenceMaxKv`) plus its deepest QSA sawtooth tooth
///   whenever `reach` exceeds the 2 GiB cadence drain threshold.
pub fn wideInteriorProbeDepths(
    cfg: *const trunk_mod.ModelConfig,
    reach: usize,
    r_use: usize,
    kv_dequant: bool,
    qsa_fused: bool,
    buf: *[12]usize,
) []const usize {
    if (reach <= r_use or r_use == 0) return buf[0..0];
    const n_deep = reach - r_use;
    var len: usize = 0;
    const pushKv = struct {
        fn add(out: *[12]usize, count: *usize, kv: usize, r: usize, max_reach: usize, deep_n: usize) void {
            const eff = @min(max_reach, kv);
            if (eff <= r) return;
            const n = eff - r;
            if (n == 0 or n == deep_n) return;
            for (out[0..count.*]) |prev| if (prev == n) return;
            if (count.* < out.len) {
                out[count.*] = n;
                count.* += 1;
            }
        }
    }.add;

    const ratio: usize = @max(@as(usize, cfg.indexer_compress_ratio), 1);
    const qsa_select = @import("qwen4_qsa_select.zig");
    if (cfg.indexer_budget > 0) {
        const qsa_ceilings = [_]usize{
            @as(usize, @intCast(qwen4_qsa_gather.QSA_GATHER_MIN_KV_DEFAULT)),
            @as(usize, @intCast(qwen4_qsa_gather.QSA_GATHER_MIN_KV_NAX)),
            @as(usize, @intCast(@import("qwen4_qsa_attn.zig").QSA_DENSE_REBUILD_MAX_KV)),
        };
        for (qsa_ceilings) |cap| pushKv(buf, &len, cap, r_use, reach, n_deep);

        const nb_max: u64 = @intCast(reach / ratio);
        var peak_buf: [4]u64 = undefined;
        const sparse_floor: usize = @as(usize, cfg.indexer_budget) + ratio - 1;
        for (qsa_select.qsaScorePeakBlocks(cfg.indexer_n_heads, r_use, nb_max, qsa_fused, &peak_buf)) |pnb| {
            const kv = std.math.mul(usize, @intCast(pnb), ratio) catch continue;
            if (kv <= sparse_floor) continue;
            pushKv(buf, &len, kv, r_use, reach, n_deep);
        }
    }

    if (r_use <= std.math.maxInt(c_int) and trunk_mod.Trunk.prefillEvalCadenceApplies(@intCast(r_use))) {
        if (trunk_mod.Trunk.prefillEvalCadenceMaxKv(cfg.head_dim, cfg.num_attention_heads, cfg.num_key_value_heads, r_use, kv_dequant)) |cap_u64| {
            if (cap_u64 < reach) {
                const cap: usize = @intCast(cap_u64);
                pushKv(buf, &len, cap, r_use, reach, n_deep);
                if (cfg.indexer_budget > 0) {
                    const nb_cap: u64 = @intCast(cap / ratio);
                    var cap_peaks: [4]u64 = undefined;
                    const sparse_floor: usize = @as(usize, cfg.indexer_budget) + ratio - 1;
                    const peaks = qsa_select.qsaScorePeakBlocks(cfg.indexer_n_heads, r_use, nb_cap, qsa_fused, &cap_peaks);
                    if (peaks.len > 0) {
                        const deepest = peaks[peaks.len - 1];
                        if (std.math.mul(usize, @intCast(deepest), ratio)) |kv| {
                            if (kv > sparse_floor) pushKv(buf, &len, kv, r_use, reach, n_deep);
                        } else |_| {}
                    }
                }
            }
        }
    }

    return buf[0..len];
}

/// Measures worst-case wide prefill chunk demand at `rows` width (cached by `rows`).
pub fn regionAt(xfm: *Trunk, p: *Plans, rows: usize) !plan.region.Need {
    if (p.wide_cache.get(rows)) |cached| {
        if (core.poolGate() == .open) try warmWideMlpRows(xfm, rows, p.reach);
        p.region = cached;
        p.region_rows = rows;
        return cached;
    }
    const cfg = &xfm.config;
    const ctx = wideProbeContext(xfm, rows, p.reach);
    const r_use = ctx.r_use;
    const span_lm = ctx.span_lm;
    var widths_buf: [plan.cliffs.wide_buf_len]usize = undefined;
    const widths = wideProbeWidthsFor(xfm, rows, p.reach, &widths_buf);
    try warmWideMlpRows(xfm, rows, p.reach);
    var most: plan.region.Need = .{};
    for (widths) |r| {
        try measureProbe(xfm, p, &most, .{ .kind = .wide, .rows = r, .n = p.reach -| r, .skip_lm_head = true, .capture_hidden = p.has_mtp, .capture_hidden_all = p.has_mtp });
        try measureProbe(xfm, p, &most, .{ .kind = .wide, .rows = r, .n = 0, .skip_lm_head = true, .capture_hidden = p.has_mtp, .capture_hidden_all = p.has_mtp });
    }
    // Final prompt span (`SSM_SNAPSHOT_BACKOFF + 1` or `cooler_warm.narrow_max`) runs with lm_head enabled.
    var lm_spans_buf: [plan.cliffs.lm_span_buf_len]usize = undefined;
    for (lmSpanProbeWidths(ctx.r_use, ctx.span_lm, ctx.no_cadence, ctx.nax_avail, &lm_spans_buf)) |sr| {
        try measureProbe(xfm, p, &most, .{ .kind = .wide, .rows = sr, .n = p.reach -| sr, .skip_lm_head = false, .capture_hidden = p.has_mtp, .capture_hidden_all = p.has_mtp });
        try measureProbe(xfm, p, &most, .{ .kind = .wide, .rows = sr, .n = 0, .skip_lm_head = false, .capture_hidden = p.has_mtp, .capture_hidden_all = p.has_mtp });
    }
    // Wide forwards with `skip_lm_head = false` past `p.logits_rows` materialize last-row logits only:
    // measure `r_use` with `skip_lm_head = false` so host ring & scratch cover the 1-row tail projection.
    if (r_use > @as(usize, @intCast(@max(p.logits_rows, 1)))) {
        try measureProbe(xfm, p, &most, .{ .kind = .wide, .rows = r_use, .n = p.reach -| r_use, .skip_lm_head = false, .capture_hidden = p.has_mtp, .capture_hidden_all = p.has_mtp });
    }
    if (cfg.dflash.loaded) {
        try measureProbe(xfm, p, &most, .{ .kind = .wide, .rows = r_use, .n = p.reach -| r_use, .skip_lm_head = true, .capture_layers = true });
        const dflash_rows: usize = @min(@import("qwen4_gdn.zig").maxSpecVerifyRowsFor(cfg), p.reach);
        if (dflash_rows >= 2) {
            try measureProbe(xfm, p, &most, .{
                .kind = .wide,
                .rows = dflash_rows,
                .n = p.reach -| dflash_rows,
                .skip_lm_head = false,
                .capture_layers = true,
                .capture_ssm_seq = true,
            });
            if (p.reach > dflash_rows) {
                try measureProbe(xfm, p, &most, .{
                    .kind = .wide,
                    .rows = dflash_rows,
                    .n = 0,
                    .skip_lm_head = false,
                    .capture_layers = true,
                    .capture_ssm_seq = true,
                });
            }
        }
    }
    if (p.has_mtp) {
        try measureProbe(xfm, p, &most, .{ .kind = .mtp_history, .rows = r_use, .n = p.reach -| r_use });
        try measureProbe(xfm, p, &most, .{ .kind = .mtp_history, .rows = r_use, .n = 0 });
        if (span_lm != r_use) {
            try measureProbe(xfm, p, &most, .{ .kind = .mtp_history, .rows = span_lm, .n = p.reach -| span_lm });
        }
        var mtp_pre_buf: [3]usize = undefined;
        for (mtpPreThresholdWidths(ctx.r_use, ctx.span_lm, ctx.nax_avail, ctx.affine_on, ctx.fp8_block_on, ctx.mxfp8_on, &mtp_pre_buf)) |r| {
            try measureProbe(xfm, p, &most, .{ .kind = .mtp_history, .rows = r, .n = p.reach -| r });
        }
    }
    const use_mrope = cfg.mrope_section[0] != 0;
    const probe_img = cfg.qwen_vision and cfg.image_token_id != 0 and r_use > 4;
    if (cfg.dflash.loaded and use_mrope) {
        try measureProbe(xfm, p, &most, .{ .kind = .wide, .rows = r_use, .n = p.reach -| r_use, .has_img = probe_img, .has_mrope = true, .skip_lm_head = true, .capture_layers = true });
        const dflash_rows: usize = @min(@import("qwen4_gdn.zig").maxSpecVerifyRowsFor(cfg), p.reach);
        if (dflash_rows >= 2) {
            try measureProbe(xfm, p, &most, .{
                .kind = .wide,
                .rows = dflash_rows,
                .n = p.reach -| dflash_rows,
                .has_mrope = true,
                .skip_lm_head = false,
                .capture_layers = true,
                .capture_ssm_seq = true,
            });
            if (p.reach > dflash_rows) {
                try measureProbe(xfm, p, &most, .{
                    .kind = .wide,
                    .rows = dflash_rows,
                    .n = 0,
                    .has_mrope = true,
                    .skip_lm_head = false,
                    .capture_layers = true,
                    .capture_ssm_seq = true,
                });
            }
        }
    }
    {
        const qsa_select = @import("qwen4_qsa_select.zig");
        const qsa_fused = cfg.indexer_budget > 0 and
            qsa_select.qsaScoreFusedActiveFor(1, @intCast(cfg.indexer_n_heads), @intCast(cfg.indexer_head_dim)) and
            mlx.streamIsGpu(xfm.s);
        var interior_buf: [12]usize = undefined;
        for (wideInteriorProbeDepths(cfg, p.reach, r_use, p.kv.scheme != .off, qsa_fused, &interior_buf)) |n_mask| {
            try measureProbe(xfm, p, &most, .{
                .kind = .wide,
                .rows = r_use,
                .n = n_mask,
                .skip_lm_head = true,
                .capture_hidden = p.has_mtp,
                .capture_hidden_all = p.has_mtp,
                .capture_layers = cfg.dflash.loaded,
            });
            if (p.has_mtp) try measureProbe(xfm, p, &most, .{ .kind = .mtp_history, .rows = r_use, .n = n_mask });
            if (use_mrope) {
                try measureProbe(xfm, p, &most, .{
                    .kind = .wide,
                    .rows = r_use,
                    .n = n_mask,
                    .has_img = probe_img,
                    .has_mrope = true,
                    .skip_lm_head = true,
                    .capture_hidden = p.has_mtp,
                    .capture_hidden_all = p.has_mtp,
                    .capture_layers = cfg.dflash.loaded,
                });
                if (p.has_mtp) try measureProbe(xfm, p, &most, .{ .kind = .mtp_history, .rows = r_use, .n = n_mask, .has_mrope = true });
            }
        }
    }
    if ((probe_img or use_mrope) and p.reach >= r_use and r_use > 1) {
        try measureProbe(xfm, p, &most, .{
            .kind = .wide,
            .rows = r_use,
            .n = p.reach -| r_use,
            .has_img = probe_img,
            .has_mrope = use_mrope,
            .skip_lm_head = true,
            .capture_hidden = p.has_mtp,
            .capture_hidden_all = p.has_mtp,
        });
        if (use_mrope) {
            if (p.reach > r_use) {
                try measureProbe(xfm, p, &most, .{
                    .kind = .wide,
                    .rows = r_use,
                    .n = 0,
                    .has_img = probe_img,
                    .has_mrope = true,
                    .skip_lm_head = true,
                    .capture_hidden = p.has_mtp,
                    .capture_hidden_all = p.has_mtp,
                });
            }
            // Cover final multimodal spans (`span_lm` / `no_cadence` / non-NAX widths) with `skip_lm_head = false`
            // even when `r_use <= p.logits_rows`, plus full `r_use` tail projection when `r_use > p.logits_rows`.
            var mrope_lm_buf: [plan.cliffs.lm_span_buf_len]usize = undefined;
            for (lmSpanProbeWidths(ctx.r_use, ctx.span_lm, ctx.no_cadence, ctx.nax_avail, &mrope_lm_buf)) |sr| {
                if (sr <= 1) continue;
                try measureProbe(xfm, p, &most, .{
                    .kind = .wide,
                    .rows = sr,
                    .n = p.reach -| sr,
                    .has_img = probe_img and sr > 4,
                    .has_mrope = true,
                    .skip_lm_head = false,
                    .capture_hidden = p.has_mtp,
                    .capture_hidden_all = p.has_mtp,
                });
                if (p.reach > sr) {
                    try measureProbe(xfm, p, &most, .{
                        .kind = .wide,
                        .rows = sr,
                        .n = 0,
                        .has_img = probe_img and sr > 4,
                        .has_mrope = true,
                        .skip_lm_head = false,
                        .capture_hidden = p.has_mtp,
                        .capture_hidden_all = p.has_mtp,
                    });
                }
            }
            if (r_use > @as(usize, @intCast(@max(p.logits_rows, 1)))) {
                try measureProbe(xfm, p, &most, .{
                    .kind = .wide,
                    .rows = r_use,
                    .n = p.reach -| r_use,
                    .has_img = probe_img,
                    .has_mrope = true,
                    .skip_lm_head = false,
                    .capture_hidden = p.has_mtp,
                    .capture_hidden_all = p.has_mtp,
                });
            }
            if (p.has_mtp) {
                try measureProbe(xfm, p, &most, .{ .kind = .mtp_history, .rows = r_use, .n = p.reach -| r_use, .has_mrope = true });
                if (p.reach > r_use) {
                    try measureProbe(xfm, p, &most, .{ .kind = .mtp_history, .rows = r_use, .n = 0, .has_mrope = true });
                }
                if (span_lm != r_use and span_lm > 1) {
                    try measureProbe(xfm, p, &most, .{ .kind = .mtp_history, .rows = span_lm, .n = p.reach -| span_lm, .has_mrope = true });
                }
                var mtp_mrope_buf: [3]usize = undefined;
                for (mtpPreThresholdWidths(ctx.r_use, ctx.span_lm, ctx.nax_avail, ctx.affine_on, ctx.fp8_block_on, ctx.mxfp8_on, &mtp_mrope_buf)) |r| {
                    if (r <= 1) continue;
                    try measureProbe(xfm, p, &most, .{ .kind = .mtp_history, .rows = r, .n = p.reach -| r, .has_mrope = true });
                }
            }
        }
    }
    try p.wide_cache.put(p.gpa, rows, most);
    p.envelope_dirty = true;
    p.region = most;
    p.region_rows = rows;
    return most;
}

/// Test hook: allow `planBuild` to alias decoder slabs even on a resident load so tiny-fixture tests can
/// exercise lent-route paths without artificially forcing SSD streaming.
pub var force_alias_for_test: bool = false;

/// Returns `engine` for tail-aliasing only when experts stream from SSD (`!resident`), or under a test hook.
pub fn aliasEngineForServing(engine: ?*expert_stream.Engine) ?*expert_stream.Engine {
    return arena_host.aliasEngineForServingWith(expert_stream.Engine, engine, force_alias_for_test);
}

pub fn makeArenaWithBorrowBudget(xfm: *Trunk, p: *Plans, engine: ?*expert_stream.Engine, mode: BorrowMode) !void {
    p.wide_rows_cap = @max(p.wide_rows_cap, @as(c_int, @intCast(@max(p.region_rows, 1))));
    if (p.region_rows > 0) try warmWideMlpRows(xfm, p.region_rows, p.reach);
    try p.makeLogitsBlocks(xfm);
    try p.makeIdsBlock(xfm);
    try p.makePassFixed(xfm);
    if (engine) |eng| try eng.fixSpecMaps() else if (xfm.expert_stream) |eng| try eng.fixSpecMaps();
    if (p.sample.planned) try qwen4_sample_plan.makeTokens(xfm, &p.sample);
    try p.host.mount(p.narrow, p.region.max(p.encode), p.alignment, p.guard, engine, mode);
}

pub const envelope_arch = "qwen4-v6";

pub const VisionEncodeKey = struct {
    quantized: bool = false,
    bf16: bool = false,
    max_patches: u64 = 0,
    depth: u32 = 0,
    hidden: u32 = 0,
    heads: u32 = 0,
    inter: u32 = 0,
    merge: u32 = 0,
    out_hidden: u32 = 0,
    attn_rows: u32 = 0,
    feat: u64 = 0,
    eval_per_block: bool = true,
};

pub const LoopKey = struct {
    depth: u32 = 1,
    cd_armed: bool = false,
    cd_ref: u8 = 0,
    cd_rms_mode: u8 = 0,
    s_hat_mode: u8 = 0,
    digest: u64 = 0,
};

/// Exact inputs steering Qwen4's static-bill plan envelopes.
pub const EnvelopeKeyInput = struct {
    manifest_key: manifest.Key,
    reach: usize,
    joined: usize,
    kv: KVQuantConfig,
    mtp_head_kv: ?KVQuantConfig = null,
    max_concurrent: u32 = 1,
    sched_batches: bool = false,
    has_vision: bool = false,
    has_mrope: bool = false,
    encode: ?VisionEncodeKey = null,
    has_suppress: bool = false,
    alignment: u64 = plan.region.default_alignment,
    guard: u64 = plan.region.test_guard,
    ids_cap: c_int = 8192,
    logits_rows: c_int = 1,
    gdn_state_dtype: u32 = 0,
    gdn_gate_dtype: u32 = 0,
    yarn_active: bool = false,
    indexer_compress_ratio: u32 = 0,
    indexer_n_heads: u32 = 0,
    indexer_head_dim: u32 = 0,
    hc_count: u32 = 0,
    hc_lowrank: u32 = 0,
    ple_embed_dim: u32 = 0,
    ple_layer_idx: i32 = -1,
    intermediate_size: u32 = 0,
    shared_expert_intermediate_size: u32 = 0,
    num_key_value_heads: u32 = 0,
    head_dim: u32 = 0,
    linear_num_key_heads: u32 = 0,
    linear_num_value_heads: u32 = 0,
    linear_key_head_dim: u32 = 0,
    linear_value_head_dim: u32 = 0,
    linear_conv_kernel_dim: u32 = 0,
    kda_sigmoid_out_gate: bool = false,
    ngram_size: u32 = 0,
    ple_conv_kernel: u32 = 0,
    image_token_id: u32 = 0,
    streaming: cooler_pipelines.EnvelopeStreaming = .{},
    kv_offload: cooler_pipelines.EnvelopeKvOffload = .{},
    kv_offload_lookahead_k: u8 = 0,
    kv_offload_lookahead_rows: u8 = 0,
    kv_offload_mtp_offloaded: bool = false,
    dflash_loaded: bool = false,
    stream_f32: bool = false,
    decode_async_ladder: u32 = 0,
    qsa_gather_flags: u8 = 0,
    qsa_nax_enabled: bool = true,
    int8_nax_flags: u8 = 0,
    qsa_score_sheet_budget: u64 = 0,
    qsa_score_fused_configured: bool = true,
    num_experts_per_tok: u32 = 0,
    partial_rotary_bits: u32 = 0,
    layer_types_hash: [16]u8 = @splat('0'),
    loop: ?LoopKey = null,
};

fn layerTypesHash(xfm: *const Trunk) [16]u8 {
    var d: manifest.Digest = .{};
    if (xfm.moe_layers) |layers| {
        d.addInt("count", layers.len);
        for (layers) |*lw| {
            const code: u64 = @as(u64, @intFromBool(lw.is_linear)) |
                (@as(u64, @intFromBool(lw.ple != null)) << 1) |
                (@as(u64, @intFromBool(lw.mlp == .moe)) << 2);
            d.addInt("layer", code);
        }
    }
    return d.hex();
}

pub fn envelopeKey(in: EnvelopeKeyInput) [32]u8 {
    var norm = in;
    norm.joined = if (in.joined > 1) @min(in.joined, MAX_BATCH_ROWS) else 0;
    norm.ids_cap = @max(in.ids_cap, 0);
    norm.logits_rows = @max(in.logits_rows, 0);
    var d = cooler_pipelines.beginEnvelopeDigest(envelope_arch, norm.manifest_key, norm.reach, norm.joined, MAX_BATCH_ROWS);
    if (norm.kv.scheme == .off) d.addInt("dense bf16 solo split-k", 1);
    d.addInt("joined verify max rows", @intCast(qwen4_common.JOIN_LMHEAD_MAX_ROWS));
    d.addInt("mtp max depth", mtp_mod.MAX_DEPTH);
    if (norm.dflash_loaded) d.addInt("dflash verify max", @import("../sampler_draw.zig").max_rows);
    cooler_pipelines.hashStruct(&d, norm);
    return d.final();
}

/// Bitmask of active INT8 NAX routing flags affecting Qwen4 plan envelopes.
pub fn int8NaxFlags() u8 {
    return @as(u8, @intFromBool(@import("../nax_gate.zig").verifyQmmNaxAvailable())) |
        (@as(u8, @intFromBool(@import("../affine_int8_nax.zig").enabled())) << 1) |
        (@as(u8, @intFromBool(@import("../fp8_int8_nax.zig").blockEnabled())) << 2) |
        (@as(u8, @intFromBool(@import("../fp8_int8_nax.zig").mxfp8Enabled())) << 3) |
        (@as(u8, @intFromBool(@import("../fp8_block.zig").reference_route)) << 4);
}

pub fn envelopeKeyFor(
    manifest_key: manifest.Key,
    xfm: *const Trunk,
    reach: usize,
    kv: KVQuantConfig,
    joined: usize,
    tower: ?*const qwen_vision.QwenVision,
    max_patches: u64,
    has_suppress: bool,
) [32]u8 {
    return envelopeKeyForOffload(manifest_key, xfm, reach, kv, joined, tower, max_patches, has_suppress, .off);
}

pub fn envelopeKeyForOffload(
    manifest_key: manifest.Key,
    xfm: *const Trunk,
    reach: usize,
    kv: KVQuantConfig,
    joined: usize,
    tower: ?*const qwen_vision.QwenVision,
    max_patches: u64,
    has_suppress: bool,
    offload: cooler_pipelines.EnvelopeKvOffload,
) [32]u8 {
    const cfg = &xfm.config;
    const has_mtp = xfm.arch_state.qwen4.mtp != null;
    const runtime = if (offload.enabled) xfm.arch_state.qwen4.kv_offload else null;
    const loop_active = if (xfm.arch_state.qwen4.loop) |lp| lp.isActive() else false;
    const final_span: usize = @max(
        @as(usize, prefill_plan.final_span_rows),
        @as(usize, @import("../sampler_draw.zig").max_rows) * 2 + 1,
    );
    return envelopeKey(.{
        .manifest_key = manifest_key,
        .reach = reach,
        .joined = joined,
        .kv = kv,
        .mtp_head_kv = if (has_mtp) qwen4_common.qwen4MtpHeadKvConfig(kv) else null,
        .max_concurrent = cfg.max_concurrent,
        .sched_batches = @import("qwen4_sched.zig").batches(cfg) and !loop_active,
        .has_vision = cfg.qwen_vision,
        .has_mrope = cfg.mrope_section[0] != 0,
        .encode = if (tower) |t| .{
            .quantized = t.merger_fc1_q != null,
            .bf16 = @import("../vision_common.zig").vision_bf16,
            .max_patches = max_patches,
            .depth = t.depth,
            .hidden = t.hidden,
            .heads = t.heads,
            .inter = t.intermediate,
            .merge = t.merge,
            .out_hidden = t.out_hidden,
            .attn_rows = t.attn_rows,
            .feat = @intCast(mlx.getShape(t.patch_w)[1]),
            .eval_per_block = t.eval_per_block,
        } else null,
        .has_suppress = has_suppress,
        .ids_cap = @intCast(@max(prefill_plan.widestPrefillWidth(cfg), 8192)),
        .logits_rows = @intCast(@max(if (has_mtp) mtp_mod.MAX_DEPTH + 1 else 1, @max(joined, final_span))),
        .gdn_state_dtype = @bitCast(@backingInt(cfg.gdnStateDtype())),
        .gdn_gate_dtype = @bitCast(@backingInt(cfg.gdnGateDtype())),
        .yarn_active = xfm.yarnActive(),
        .indexer_compress_ratio = cfg.indexer_compress_ratio,
        .indexer_n_heads = cfg.indexer_n_heads,
        .indexer_head_dim = cfg.indexer_head_dim,
        .hc_count = cfg.hc_count,
        .hc_lowrank = cfg.hc_lowrank,
        .ple_embed_dim = cfg.ple_embed_dim,
        .ple_layer_idx = cfg.ple_layer_idx,
        .intermediate_size = cfg.intermediate_size,
        .shared_expert_intermediate_size = cfg.shared_expert_intermediate_size,
        .num_key_value_heads = cfg.num_key_value_heads,
        .head_dim = cfg.head_dim,
        .linear_num_key_heads = cfg.linear_num_key_heads,
        .linear_num_value_heads = cfg.linear_num_value_heads,
        .linear_key_head_dim = cfg.linear_key_head_dim,
        .linear_value_head_dim = cfg.linear_value_head_dim,
        .linear_conv_kernel_dim = cfg.linear_conv_kernel_dim,
        .kda_sigmoid_out_gate = cfg.kda_sigmoid_out_gate,
        .ngram_size = cfg.ngram_size,
        .ple_conv_kernel = cfg.ple_conv_kernel,
        .image_token_id = cfg.image_token_id,
        .streaming = cooler_pipelines.EnvelopeStreaming.fromEngine(cfg.expert_streaming, xfm.expert_stream),
        .kv_offload = offload,
        .kv_offload_lookahead_k = if (runtime) |rt| rt.lookahead_k else 0,
        .kv_offload_lookahead_rows = if (runtime) |rt| rt.lookahead_rows else 0,
        .kv_offload_mtp_offloaded = if (runtime) |rt| rt.mtp_layer_ord != null else false,
        .dflash_loaded = cfg.dflash.loaded,
        .stream_f32 = xfm.arch_state.qwen4.stream_f32 or trunk_mod.diagEnvOn("QWEN4_STREAM_F32"),
        .decode_async_ladder = xfm.arch_state.qwen4.decode_async_ladder,
        .qsa_gather_flags = @as(u8, @intFromBool(@import("qwen4_qsa_attn.zig").qsaBatchedGatherOn(1))) |
            (@as(u8, @intFromBool(@import("qwen4_qsa_attn.zig").qsaBatchedGatherOn(2))) << 1),
        .qsa_nax_enabled = qwen4_qsa_gather.qsaNaxEnabled(),
        .int8_nax_flags = int8NaxFlags(),
        .qsa_score_sheet_budget = @import("qwen4_qsa_select.zig").qsaScoreSheetBudget(),
        .qsa_score_fused_configured = @import("qwen4_qsa_select.zig").qsaScoreFusedConfigured(),
        .num_experts_per_tok = cfg.num_experts_per_tok,
        .partial_rotary_bits = @bitCast(cfg.partial_rotary_factor),
        .layer_types_hash = layerTypesHash(xfm),
        .loop = if (xfm.arch_state.qwen4.loop) |lp| (if (loop_active) LoopKey{
            .depth = lp.depth,
            .cd_armed = lp.cd_omega != 0.0 and lp.depth >= 2,
            .cd_ref = @backingInt(lp.cd_ref),
            .cd_rms_mode = @backingInt(lp.cd_rms_mode),
            .s_hat_mode = @backingInt(lp.s_hat_mode),
            .digest = lp.digest,
        } else null) else null,
    });
}

/// Restores `Plans` from a verified cached envelope while running all mandatory shared cache preparation,
/// QSA attention width settlement, fixed Metal allocations, `fixSpecMaps`, and sampler kernel settlement.
pub fn restoreFromEnvelope(
    xfm: *Trunk,
    gpa: std.mem.Allocator,
    reach: usize,
    kv: KVQuantConfig,
    joined: usize,
    masks: qwen4_sample_plan.Masks,
    env: *const manifest.LoadedPlanEnvelope,
) !*Plans {
    const t0 = @import("../load_clock.zig").now();
    try prepareSharedCaches(xfm, joined);
    const cfg = &xfm.config;
    {
        const qsa_attn = @import("qwen4_qsa_attn.zig");
        const qhc = @import("qwen4_hc.zig");
        const scope = mlx.engine.enter(xfm.s);
        defer scope.end();
        try qsa_attn.settleQsaAttnWidth(xfm.s, cfg, kv);
        if (xfm.arch_state.qwen4.mtp != null) try qsa_attn.settleQsaAttnWidth(xfm.s, cfg, qwen4_common.qwen4MtpHeadKvConfig(kv));
        if (xfm.arch_state.qwen4.kv_offload) |rt| {
            try qsa_attn.settleQsaAttnSlabWidth(xfm.s, cfg, kv);
            if (rt.mtp_layer_ord != null and xfm.arch_state.qwen4.mtp != null) try qsa_attn.settleQsaAttnSlabWidth(xfm.s, cfg, qwen4_common.qwen4MtpHeadKvConfig(kv));
        }
        try qhc.settleHcFused8D(xfm);
    }
    const p = try gpa.create(Plans);
    errdefer gpa.destroy(p);
    const final_span: usize = @max(
        @as(usize, prefill_plan.final_span_rows),
        @as(usize, @import("../sampler_draw.zig").max_rows) * 2 + 1,
    );
    p.* = .{
        .gpa = gpa,
        .reach = reach,
        .joined = if (joined > 1) @min(joined, MAX_BATCH_ROWS) else 0,
        .kv = kv,
        .has_mtp = xfm.arch_state.qwen4.mtp != null,
        .ids_cap = @intCast(@max(prefill_plan.widestPrefillWidth(cfg), 8192)),
        .logits_rows = @intCast(@max(
            if (xfm.arch_state.qwen4.mtp != null) mtp_mod.MAX_DEPTH + 1 else 1,
            @max(joined, final_span),
        )),
        .narrow = .{ .scratch = env.narrow.scratch, .host = env.narrow.host },
        .encode = .{ .scratch = env.encode.scratch, .host = env.encode.host },
        .envelope_key = env.key,
        .envelope_dirty = false,
    };
    errdefer p.deinit();
    try cooler_pipelines.restoreWideEntries(gpa, &p.wide_cache, env.wide);

    try p.makeLogitsBlocks(xfm);
    try p.makeIdsBlock(xfm);
    try p.makePassFixed(xfm);
    if (xfm.expert_stream) |eng| try eng.fixSpecMaps();
    try qwen4_sample_plan.initCached(xfm, p, masks);

    cooler_pipelines.logEnvelopeRestored("[qwen4-plan]", p.narrow, p.alignment, env.wide.len, t0, "; skipped dry probes");
    return p;
}

/// Persists `p`'s narrow, encode, and wide_cache envelopes beside the active manifest.
pub fn saveEnvelope(p: *Plans) void {
    cooler_pipelines.saveCachedEnvelope(p.gpa, envelope_arch, p.envelope_key, p.narrow, p.encode, &p.wide_cache, &.{}, &p.envelope_dirty);
}

test "qwen4 plan: envelopeKey normalizes joined, ids_cap, and logits_rows" {
    const t = std.testing;
    const base: EnvelopeKeyInput = .{
        .manifest_key = .{ .scope = @splat('q'), .build = @splat('1') },
        .reach = 32768,
        .joined = 4,
        .kv = KVQuantConfig.engine_default,
    };
    const k0 = envelopeKey(base);
    try t.expectEqualSlices(u8, &k0, &envelopeKey(base));

    var j0 = base;
    j0.joined = 0;
    var j1 = base;
    j1.joined = 1;
    try t.expectEqualSlices(u8, &envelopeKey(j0), &envelopeKey(j1));
    try t.expect(!std.mem.eql(u8, &k0, &envelopeKey(j0)));

    var jmax = base;
    jmax.joined = MAX_BATCH_ROWS;
    var jover = base;
    jover.joined = MAX_BATCH_ROWS + 7;
    try t.expectEqualSlices(u8, &envelopeKey(jmax), &envelopeKey(jover));

    var neg = base;
    neg.ids_cap = -1;
    neg.logits_rows = -3;
    var zero = base;
    zero.ids_cap = 0;
    zero.logits_rows = 0;
    try t.expectEqualSlices(u8, &envelopeKey(neg), &envelopeKey(zero));
}

test "qwen4 plan: envelopeKeyFor invalidates when engine.cache_bias or expert_plan.pick_tolerance toggles (N392-03)" {
    const t = std.testing;
    const expert_plan = @import("../expert_plan.zig");
    const saved_tol = expert_plan.pick_tolerance;
    defer expert_plan.pick_tolerance = saved_tol;
    expert_plan.pick_tolerance = 0;

    var xfm: Trunk = undefined;
    xfm.config = .{ .expert_streaming = true };
    xfm.arch_state = .{ .qwen4 = .{} };
    xfm.moe_layers = null;
    var eng: expert_stream.Engine = undefined;
    eng.layers = &.{};
    eng.plan = .{ .slots_per_layer = 32, .expert_bytes = 0, .cache_bytes = 0, .workspace_bytes = 0, .bounce_bytes = 0, .layer_bytes = 0, .prefill_peak_bytes = 0, .resident = false };
    eng.geometry = .{ .layers = 2, .experts = 64, .hidden = 64, .intermediate = 64 };
    eng.cache_bias = 0;
    eng.borrow_from = std.math.maxInt(u16);
    xfm.expert_stream = &eng;
    const mk: manifest.Key = .{ .scope = @splat('q'), .build = @splat('3') };
    const kv = KVQuantConfig.engine_default;

    const k_base = envelopeKeyFor(mk, &xfm, 4096, kv, 4, null, 0, false);
    try t.expectEqualSlices(u8, &k_base, &envelopeKeyFor(mk, &xfm, 4096, kv, 4, null, 0, false));

    eng.cache_bias = 0.5;
    const k_bias = envelopeKeyFor(mk, &xfm, 4096, kv, 4, null, 0, false);
    try t.expect(!std.mem.eql(u8, &k_base, &k_bias));

    eng.cache_bias = 0;
    expert_plan.pick_tolerance = 0.1;
    const k_tol = envelopeKeyFor(mk, &xfm, 4096, kv, 4, null, 0, false);
    try t.expect(!std.mem.eql(u8, &k_base, &k_tol));
    try t.expect(!std.mem.eql(u8, &k_bias, &k_tol));
}

test "qwen4 plan: wideProbeWidths covers pre-threshold INT8 NAX cliffs and int8NaxFlags tracks reference_route" {
    const t = std.testing;
    const affine_int8 = @import("../affine_int8_nax.zig");
    const fp8_int8 = @import("../fp8_int8_nax.zig");
    const fp8_block = @import("../fp8_block.zig");

    var buf: [9]usize = undefined;
    // NAX + affine active at r_use=300: must include pre-threshold width MIN_M-1 (255) and rows=64 Split-K cliff.
    const w_aff = wideProbeWidths(300, 17, 31, true, true, false, false, &buf);
    try t.expect(std.mem.indexOfScalar(usize, w_aff, 64) != null);
    try t.expect(std.mem.indexOfScalar(usize, w_aff, affine_int8.MIN_M - 1) != null);
    try t.expect(std.mem.indexOfScalar(usize, w_aff, 300) != null);
    try t.expect(std.mem.indexOfScalar(usize, w_aff, 299) != null);

    // At r_use == MIN_M (256), r_use - 1 is already 255 — must not duplicate.
    const w_edge = wideProbeWidths(affine_int8.MIN_M, 17, 31, true, true, false, false, &buf);
    var count_255: usize = 0;
    for (w_edge) |r| if (r == affine_int8.MIN_M - 1) {
        count_255 += 1;
    };
    try t.expectEqual(@as(usize, 1), count_255);

    // NAX + fp8_block + mxfp8 active at r_use=512: must include block_min_m-1 (128) and mxfp8_min_m-1 (63).
    const w_fp8 = wideProbeWidths(512, 17, 31, true, true, true, true, &buf);
    try t.expect(std.mem.indexOfScalar(usize, w_fp8, affine_int8.MIN_M - 1) != null);
    try t.expect(std.mem.indexOfScalar(usize, w_fp8, fp8_int8.block_min_m - 1) != null);
    try t.expect(std.mem.indexOfScalar(usize, w_fp8, fp8_int8.mxfp8_min_m - 1) != null);

    // Non-NAX emits the EXL3 scalar (8) -> ROWS_SMAT (9..16) -> gemm_simdmat cliffs instead of INT8 NAX thresholds;
    // NAX below all INT8 thresholds emits no extra probes.
    const w_nonax = wideProbeWidths(512, 17, 31, false, true, true, true, &buf);
    try t.expectEqualSlices(usize, &.{ 512, 17, 511, 31, 8, 9, 16 }, w_nonax);
    const w_small = wideProbeWidths(60, 17, 31, true, true, true, true, &buf);
    try t.expectEqualSlices(usize, &.{ 60, 17, 59, 31 }, w_small);

    // Exact-threshold chunk widths (r_use == MIN_M / block_min_m / mxfp8_min_m):
    // `.mtp_history` does not probe `r_use - 1`, so `mtpPreThresholdWidths` must still emit
    // `threshold - 1` rather than filtering it out as `r_use - 1`.
    var mtp_buf: [3]usize = undefined;
    const mtp_aff = mtpPreThresholdWidths(affine_int8.MIN_M, 17, true, true, false, false, &mtp_buf);
    try t.expectEqualSlices(usize, &.{affine_int8.MIN_M - 1}, mtp_aff);
    const mtp_blk = mtpPreThresholdWidths(fp8_int8.block_min_m, 17, true, true, true, false, &mtp_buf);
    try t.expectEqualSlices(usize, &.{fp8_int8.block_min_m - 1}, mtp_blk);
    const mtp_mx = mtpPreThresholdWidths(fp8_int8.mxfp8_min_m, 17, true, true, true, true, &mtp_buf);
    try t.expectEqualSlices(usize, &.{fp8_int8.mxfp8_min_m - 1}, mtp_mx);
    // All three pre-threshold cliffs emitted for wide chunks; span_lm collision skipped; non-NAX empty.
    const mtp_all = mtpPreThresholdWidths(512, 17, true, true, true, true, &mtp_buf);
    try t.expectEqualSlices(usize, &.{ affine_int8.MIN_M - 1, fp8_int8.block_min_m - 1, fp8_int8.mxfp8_min_m - 1 }, mtp_all);
    const mtp_span_dup = mtpPreThresholdWidths(fp8_int8.mxfp8_min_m, fp8_int8.mxfp8_min_m - 1, true, false, false, true, &mtp_buf);
    try t.expectEqualSlices(usize, &.{}, mtp_span_dup);
    const mtp_nonax = mtpPreThresholdWidths(512, 17, false, true, true, true, &mtp_buf);
    try t.expectEqualSlices(usize, &.{}, mtp_nonax);

    // Toggling fp8_block.reference_route must mutate int8NaxFlags() and invalidate envelopeKey.
    const saved_ref = fp8_block.reference_route;
    defer fp8_block.reference_route = saved_ref;
    fp8_block.reference_route = false;
    const f_off = int8NaxFlags();
    fp8_block.reference_route = true;
    const f_on = int8NaxFlags();
    try t.expect(f_off != f_on);
    const base_key: EnvelopeKeyInput = .{
        .manifest_key = .{ .scope = @splat('r'), .build = @splat('1') },
        .reach = 4096,
        .joined = 1,
        .kv = KVQuantConfig.engine_default,
        .int8_nax_flags = f_off,
    };
    var ref_key = base_key;
    ref_key.int8_nax_flags = f_on;
    try t.expect(!std.mem.eql(u8, &envelopeKey(base_key), &envelopeKey(ref_key)));
}

const DecodeProbeWidths = struct { vals: [6]usize = @splat(0), len: usize = 0 };

fn decodeProbeWidths(joined: usize, num_experts: u32, top_k: u32) DecodeProbeWidths {
    var out: DecodeProbeWidths = .{};
    if (joined < 2) return out;
    const simd_bn: usize = @min(joined, plan.cliffs.project_rows_max);
    const mtp_bn: usize = @min(joined, qwen4_plan_exec.max_mtp_joined_slots);
    const prep_bn: usize = @min(joined, @as(usize, @intCast(exl3.policy.PREPARED_GROUPED_ROWS_MAX)));
    const max_joined_moe: usize = if (num_experts > 0 and top_k > 0)
        @min(joined, (4 * @as(usize, num_experts) -| 1) / @as(usize, top_k))
    else
        joined;
    for ([_]usize{ 2, simd_bn, mtp_bn, prep_bn, max_joined_moe, joined }) |bn| {
        if (bn < 2) continue;
        var dup = false;
        for (out.vals[0..out.len]) |prev| if (prev == bn) {
            dup = true;
            break;
        };
        if (dup) continue;
        out.vals[out.len] = bn;
        out.len += 1;
    }
    return out;
}

test "qwen4 plan: decodeProbeWidths covers SIMD (8), BF16 NAX/SMAT (16), joined-MoE solo-fallback cliff, and full joined cap" {
    const t = std.testing;
    // 512-expert Qwen3.8 (top-10) on M5 NAX: max_joined_moe (32) deduplicates with joined (32).
    const q38 = decodeProbeWidths(32, 512, 10);
    try t.expectEqualSlices(usize, &.{ 2, 8, 16, 32 }, q38.vals[0..q38.len]);
    // 64-expert top-8 model on M5 NAX: includes bn=31 right below the solo-fallback cliff at 32.
    const tiny64 = decodeProbeWidths(32, 64, 8);
    try t.expectEqualSlices(usize, &.{ 2, 8, 16, 32, 31 }, tiny64.vals[0..tiny64.len]);
    // 64-row NAX cap on 256-expert top-8: covers the 32-row prepared-grouped cliff before 64.
    const wide64 = decodeProbeWidths(64, 256, 8);
    try t.expectEqualSlices(usize, &.{ 2, 8, 16, 32, 64 }, wide64.vals[0..wide64.len]);
    // Non-NAX SIMD joined=16: probes scalar ceiling (8) and ROWS_SMAT ceiling (16).
    const simd16 = decodeProbeWidths(16, 512, 10);
    try t.expectEqualSlices(usize, &.{ 2, 8, 16 }, simd16.vals[0..simd16.len]);
    // Capped joined=8: {2, 8}.
    const m1 = decodeProbeWidths(8, 512, 10);
    try t.expectEqualSlices(usize, &.{ 2, 8 }, m1.vals[0..m1.len]);
    // Dense (no experts) and degenerate tiny expert cliff (<2): skips invalid widths cleanly.
    const dense = decodeProbeWidths(32, 0, 0);
    try t.expectEqualSlices(usize, &.{ 2, 8, 16, 32 }, dense.vals[0..dense.len]);
    const tiny_cliff = decodeProbeWidths(32, 2, 8);
    try t.expectEqualSlices(usize, &.{ 2, 8, 16, 32 }, tiny_cliff.vals[0..tiny_cliff.len]);
}

test "qwen4 plan: narrowMaxRows gates multi-row narrow execution on loaded MTP head" {
    const t = std.testing;
    var xfm: Trunk = undefined;
    xfm.arch_state = .{ .qwen4 = .{} };
    try t.expectEqual(@as(c_int, 1), narrowMaxRows(&xfm));

    const dummy_mtp: qwen4_mtp.Qwen4Mtp = undefined;
    xfm.arch_state.qwen4.mtp = dummy_mtp;
    try t.expectEqual(@as(c_int, @intCast(@min(mtp_mod.MAX_DEPTH + 1, 17))), narrowMaxRows(&xfm));
}

test "qwen4 plan: verifyProbeWidths and lmSpanProbeWidths cover the non-NAX PROJECT_ROWS_MAX (8 -> 9) cliff" {
    const t = std.testing;
    var vr_buf: [5]usize = undefined;
    try t.expectEqualSlices(usize, &.{}, verifyProbeWidths(0, &vr_buf));
    try t.expectEqualSlices(usize, &.{}, verifyProbeWidths(1, &vr_buf));
    try t.expectEqualSlices(usize, &.{2}, verifyProbeWidths(2, &vr_buf));
    try t.expectEqualSlices(usize, &.{ 2, 6 }, verifyProbeWidths(6, &vr_buf));
    try t.expectEqualSlices(usize, &.{ 2, 6, 8 }, verifyProbeWidths(8, &vr_buf));
    try t.expectEqualSlices(usize, &.{ 2, 6, 8, 9 }, verifyProbeWidths(9, &vr_buf));
    try t.expectEqualSlices(usize, &.{ 2, 6, 8, 9, 12 }, verifyProbeWidths(12, &vr_buf));

    var lm_buf: [5]usize = undefined;
    try t.expectEqualSlices(usize, &.{ 17, 31 }, lmSpanProbeWidths(512, 17, 31, true, &lm_buf));
    try t.expectEqualSlices(usize, &.{ 17, 31, 8, 9, 16 }, lmSpanProbeWidths(512, 17, 31, false, &lm_buf));
    try t.expectEqualSlices(usize, &.{ 12, 8, 9 }, lmSpanProbeWidths(12, 12, 12, false, &lm_buf));
    try t.expectEqualSlices(usize, &.{ 9, 8 }, lmSpanProbeWidths(9, 9, 9, false, &lm_buf));
    try t.expectEqualSlices(usize, &.{8}, lmSpanProbeWidths(8, 8, 8, false, &lm_buf));
    try t.expectEqualSlices(usize, &.{5}, lmSpanProbeWidths(5, 5, 5, false, &lm_buf));

    var w_buf: [9]usize = undefined;
    try t.expectEqualSlices(usize, &.{ 12, 11, 8, 9 }, wideProbeWidths(12, 12, 12, false, false, false, false, &w_buf));
    try t.expectEqualSlices(usize, &.{ 9, 8 }, wideProbeWidths(9, 9, 9, false, false, false, false, &w_buf));
    try t.expectEqualSlices(usize, &.{ 8, 7 }, wideProbeWidths(8, 8, 8, false, false, false, false, &w_buf));
}

test "R4P-07 qwen4 plan: envelopeKeyFor invalidates on loop cd_omega, cd_ref, cd_rms_mode, and s_hat_mode" {
    const t = std.testing;
    const qwen4_loop_rt = @import("qwen4_loop_rt.zig");
    var lp: qwen4_loop_rt.LoopRuntime = .{
        .gpa = t.allocator,
        .meta = .{
            .sha256 = @splat(0),
            .num_passes = 2,
            .core_start = 2,
            .core_end = 6,
            .hc_count = 4,
            .hidden_size = 256,
            .mixer_source = .core_exit,
            .s_hat_mode = .mul_ref_rms,
            .coda_lora_layers = 0,
            .dtype = .bfloat16,
            .tensor_count = 0,
        },
        .depth = 2,
        .cd_omega = 0.0,
        .cd_ref = .prev,
        .cd_rms_mode = .global,
        .s_hat_mode = .mul_ref_rms,
        .w_dtype = .bfloat16,
        .digest = 0x1234_5678_9abc_def0,
        .resident_bytes = 0,
    };
    var xfm: Trunk = undefined;
    xfm.config = .{};
    xfm.arch_state = .{ .qwen4 = .{ .loop = &lp } };
    xfm.moe_layers = null;
    xfm.expert_stream = null;
    const mk: manifest.Key = .{ .scope = @splat('q'), .build = @splat('9') };
    const kv = KVQuantConfig.engine_default;

    const k_off = envelopeKeyFor(mk, &xfm, 4096, kv, 4, null, 0, false);
    lp.cd_omega = 0.5;
    const k_on = envelopeKeyFor(mk, &xfm, 4096, kv, 4, null, 0, false);
    try t.expect(!std.mem.eql(u8, &k_off, &k_on));

    lp.cd_ref = .first;
    const k_ref = envelopeKeyFor(mk, &xfm, 4096, kv, 4, null, 0, false);
    try t.expect(!std.mem.eql(u8, &k_on, &k_ref));

    lp.cd_rms_mode = .per_stream;
    const k_rms = envelopeKeyFor(mk, &xfm, 4096, kv, 4, null, 0, false);
    try t.expect(!std.mem.eql(u8, &k_ref, &k_rms));

    lp.s_hat_mode = .rms_match;
    const k_shat = envelopeKeyFor(mk, &xfm, 4096, kv, 4, null, 0, false);
    try t.expect(!std.mem.eql(u8, &k_rms, &k_shat));

    // With a Qwen4 config where `qwen4_sched.batches(cfg)` is true, toggling `lp.depth`
    // between 1 (loop inactive) and 2 (loop active) must invalidate the envelope key.
    xfm.config.model_type = "qwen4_exp";
    xfm.config.full_attention_interval = 4;
    try t.expect(@import("qwen4_sched.zig").batches(&xfm.config));
    lp.depth = 1;
    const k_d1 = envelopeKeyFor(mk, &xfm, 4096, kv, 1, null, 0, false);
    lp.depth = 2;
    const k_d2 = envelopeKeyFor(mk, &xfm, 4096, kv, 1, null, 0, false);
    try t.expect(!std.mem.eql(u8, &k_d1, &k_d2));
}

test "R4P-03 qwen4 plan: wide forward with skip_lm_head=false past logits_rows runs without WideFull (QWEN4_STQ_TINY)" {
    const t = std.testing;
    const contract = @import("../cooler_contract_test.zig");
    const qwen4_contract = @import("qwen4_contract.zig");
    try mlx.requireGpu();
    const raw = std.c.getenv("QWEN4_STQ_TINY") orelse return error.SkipZigTest;
    const dir = std.mem.span(raw);

    var ld: contract.Load = undefined;
    try ld.prepare(qwen4_contract, dir, true);
    ld.config.test_skip_warm = true;
    try ld.load(dir);
    defer _ = ld.close();

    const xfm = ld.xfm;
    const reach: usize = 256;
    const kv = KVQuantConfig.engine_default;
    const p = try record(xfm, t.allocator, reach, kv, 0);
    defer {
        xfm.arch_state.qwen4.plans = null;
        p.deinit();
        t.allocator.destroy(p);
    }
    _ = try regionAt(xfm, p, 128);
    try makeArenaWithBorrowBudget(xfm, p, null, .within_wide);
    xfm.arch_state.qwen4.plans = p;

    const sl = try DrySlot.init(xfm, t.allocator, kv, false);
    defer sl.deinit();
    sl.ctx.skip_lm_head = false;
    try qwen4_store.reserveFor(xfm, &sl.cache, sl.entries, reach, null);

    var ids_buf: [64]i32 = undefined;
    for (&ids_buf, 0..) |*v, i| v.* = @intCast((i * 7 + 3) % 128);
    const tok_arr = (try idsInput(xfm, &ids_buf)) orelse return error.ExpectedIdsInput;
    defer _ = mlx.mlx_array_free(tok_arr);

    const pool_was = core.poolGate();
    try core.closePool(.refuse);
    defer core.closePool(pool_was) catch {};
    const ref0 = core.pool_refusals;

    const out = try qwen4_forward.forwardQwen4With(xfm, &sl.ctx, tok_arr);
    defer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_array_eval(out));
    const sh = mlx.getShape(out);
    try t.expectEqual(@as(usize, 3), sh.len);
    try t.expectEqual(@as(c_int, 1), sh[0]);
    try t.expectEqual(@as(c_int, 1), sh[1]);
    try t.expectEqual(@as(c_int, @intCast(xfm.config.vocab_size)), sh[2]);
    try t.expectEqual(ref0, core.pool_refusals);
}

test "R4P-02 qwen4 plan: capture_layers retains slices in fixed ring without PlanEscape (QWEN4_STQ_TINY)" {
    const t = std.testing;
    const contract = @import("../cooler_contract_test.zig");
    const qwen4_contract = @import("qwen4_contract.zig");
    try mlx.requireGpu();
    const raw = std.c.getenv("QWEN4_STQ_TINY") orelse return error.SkipZigTest;
    const dir = std.mem.span(raw);

    var ld: contract.Load = undefined;
    try ld.prepare(qwen4_contract, dir, true);
    ld.config.test_skip_warm = true;
    try ld.load(dir);
    defer _ = ld.close();

    const xfm = ld.xfm;
    const reach: usize = 128;
    const kv = KVQuantConfig.engine_default;
    const p = try record(xfm, t.allocator, reach, kv, 0);
    defer {
        xfm.arch_state.qwen4.plans = null;
        p.deinit();
        t.allocator.destroy(p);
    }
    _ = try regionAt(xfm, p, 64);
    try makeArenaWithBorrowBudget(xfm, p, null, .within_wide);
    xfm.arch_state.qwen4.plans = p;

    const sl = try DrySlot.init(xfm, t.allocator, kv, false);
    defer sl.deinit();
    try qwen4_store.reserveFor(xfm, &sl.cache, sl.entries, reach, null);

    const cap_ids = [_]u32{0};
    const hidden: c_int = @intCast(xfm.config.hidden_size);
    const hc_hidden: c_int = @intCast(xfm.config.hc_count * xfm.config.hidden_size);

    const pool_was = core.poolGate();
    try core.closePool(.refuse);
    defer core.closePool(pool_was) catch {};
    const ref0 = core.pool_refusals;

    // 1. Narrow 1-row capture with both `cl.input` (full HC stream) and `cl.hc_mean > 0` layer tap.
    {
        var cap_in = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cap_in);
        var cap_out = [_]Arr{mlx.mlx_array_new()};
        defer _ = mlx.mlx_array_free(cap_out[0]);
        var cl: trunk_mod.CaptureLayers = .{
            .ids = &cap_ids,
            .out = &cap_out,
            .input = &cap_in,
            .hc_mean = xfm.config.hc_count,
        };
        sl.ctx.capture_layers = &cl;
        defer sl.ctx.capture_layers = null;

        const tok = (try idsInput(xfm, &.{7})) orelse return error.ExpectedIdsInput;
        defer _ = mlx.mlx_array_free(tok);
        const out = try qwen4_forward.forwardQwen4With(xfm, &sl.ctx, tok);
        defer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_array_eval(out));
        try t.expect(cap_in.ctx != null);
        try t.expect(cap_out[0].ctx != null);
        try mlx.check(mlx.mlx_array_eval(cap_in));
        try mlx.check(mlx.mlx_array_eval(cap_out[0]));
        try t.expectEqualSlices(c_int, &.{ 1, 1, hc_hidden }, mlx.getShape(cap_in));
        try t.expectEqualSlices(c_int, &.{ 1, 1, hidden }, mlx.getShape(cap_out[0]));
        try t.expectEqual(ref0, core.pool_refusals);
    }

    // 2. Multi-row (seq_len = 5) full-stream capture (`cl.hc_mean = 0`) with `cl.input != null`
    //    (exceeds `verify_max * hidden` when `hc_count == 4`, proving `hc_hidden` ring sizing).
    {
        var cap_in = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cap_in);
        var cap_out = [_]Arr{mlx.mlx_array_new()};
        defer _ = mlx.mlx_array_free(cap_out[0]);
        var cl: trunk_mod.CaptureLayers = .{
            .ids = &cap_ids,
            .out = &cap_out,
            .input = &cap_in,
            .hc_mean = 0,
        };
        sl.ctx.capture_layers = &cl;
        defer sl.ctx.capture_layers = null;

        const tok5 = (try idsInput(xfm, &.{ 1, 2, 3, 4, 5 })) orelse return error.ExpectedIdsInput;
        defer _ = mlx.mlx_array_free(tok5);
        const out5 = try qwen4_forward.forwardQwen4With(xfm, &sl.ctx, tok5);
        defer _ = mlx.mlx_array_free(out5);
        try mlx.check(mlx.mlx_array_eval(out5));
        try t.expect(cap_in.ctx != null);
        try t.expect(cap_out[0].ctx != null);
        try mlx.check(mlx.mlx_array_eval(cap_in));
        try mlx.check(mlx.mlx_array_eval(cap_out[0]));
        try t.expectEqualSlices(c_int, &.{ 1, 5, hc_hidden }, mlx.getShape(cap_in));
        try t.expectEqualSlices(c_int, &.{ 1, 5, hc_hidden }, mlx.getShape(cap_out[0]));
        try t.expectEqual(ref0, core.pool_refusals);
    }

    // 3. Oversized capture past `verify_max` under sealed pool refuses cleanly with
    //    `error.Qwen4FixedBlocksHeld` (never reallocates inside the scratch arena or corrupts slots).
    {
        var over_ids: [20]i32 = undefined;
        for (&over_ids, 0..) |*v, i| v.* = @intCast(i + 1);
        var cap_in = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cap_in);
        var cap_out = [_]Arr{mlx.mlx_array_new()};
        defer _ = mlx.mlx_array_free(cap_out[0]);
        var cl: trunk_mod.CaptureLayers = .{
            .ids = &cap_ids,
            .out = &cap_out,
            .input = &cap_in,
            .hc_mean = 0,
        };
        sl.ctx.capture_layers = &cl;
        defer sl.ctx.capture_layers = null;

        const tok20 = (try idsInput(xfm, &over_ids)) orelse return error.ExpectedIdsInput;
        defer _ = mlx.mlx_array_free(tok20);
        try expectError(error.Qwen4FixedBlocksHeld, qwen4_forward.forwardQwen4With(xfm, &sl.ctx, tok20));
        try t.expect(cap_in.ctx == null);
        try t.expectEqual(ref0, core.pool_refusals);
    }
}

test "R5A-01a qwen4 plan: DFlash verify (dflash.loaded=true, no MTP, rows=16, capture_ssm_seq + capture_layers) under sealed pool (QWEN4_STQ_TINY)" {
    const t = std.testing;
    const contract = @import("../cooler_contract_test.zig");
    const qwen4_contract = @import("qwen4_contract.zig");
    try mlx.requireGpu();
    const raw = std.c.getenv("QWEN4_STQ_TINY") orelse return error.SkipZigTest;
    const dir = std.mem.span(raw);

    var ld: contract.Load = undefined;
    try ld.prepare(qwen4_contract, dir, true);
    ld.config.test_skip_warm = true;
    try ld.load(dir);
    defer _ = ld.close();

    const xfm = ld.xfm;
    const saved_mtp = xfm.arch_state.qwen4.mtp;
    xfm.arch_state.qwen4.mtp = null;
    defer xfm.arch_state.qwen4.mtp = saved_mtp;
    const saved_dfl = xfm.config.dflash.loaded;
    xfm.config.dflash.loaded = true;
    defer xfm.config.dflash.loaded = saved_dfl;

    const reach: usize = 128;
    const kv = KVQuantConfig.engine_default;
    const p = try record(xfm, t.allocator, reach, kv, 0);
    defer {
        xfm.arch_state.qwen4.plans = null;
        p.deinit();
        t.allocator.destroy(p);
    }
    _ = try regionAt(xfm, p, 32);
    try makeArenaWithBorrowBudget(xfm, p, null, .within_wide);
    xfm.arch_state.qwen4.plans = p;

    const sl = try DrySlot.init(xfm, t.allocator, kv, false);
    defer sl.deinit();
    try qwen4_store.reserveFor(xfm, &sl.cache, sl.entries, reach, null);

    const pool_was = core.poolGate();
    try core.closePool(.refuse);
    defer core.closePool(pool_was) catch {};
    const ref0 = core.pool_refusals;

    var seed_ids: [16]i32 = undefined;
    for (&seed_ids, 0..) |*v, i| v.* = @intCast(i + 1);
    const tok_seed = (try idsInput(xfm, &seed_ids)) orelse return error.ExpectedIdsInput;
    defer _ = mlx.mlx_array_free(tok_seed);
    sl.ctx.skip_lm_head = true;
    const pre = try qwen4_forward.forwardQwen4With(xfm, &sl.ctx, tok_seed);
    try mlx.check(mlx.mlx_array_eval(pre));
    _ = mlx.mlx_array_free(pre);
    sl.ctx.skip_lm_head = false;

    const n_layers = xfm.config.num_hidden_layers;
    const cap_ids = [_]u32{ 0, @min(1, n_layers - 1), @min(2, n_layers - 1), @min(3, n_layers - 1) };
    var cap_out: [4]Arr = @splat(mlx.mlx_array_new());
    defer for (cap_out) |a| {
        _ = mlx.mlx_array_free(a);
    };
    var cl: trunk_mod.CaptureLayers = .{
        .ids = &cap_ids,
        .out = &cap_out,
        .hc_mean = xfm.config.hc_count,
    };
    sl.ctx.capture_layers = &cl;
    defer sl.ctx.capture_layers = null;
    sl.ctx.capture_ssm_seq = true;
    defer sl.ctx.capture_ssm_seq = false;

    var v_ids: [16]i32 = undefined;
    for (&v_ids, 0..) |*v, i| v.* = @intCast(i + 20);
    const tok_v = (try idsInput(xfm, &v_ids)) orelse return error.ExpectedIdsInput;
    defer _ = mlx.mlx_array_free(tok_v);
    const out = try qwen4_forward.forwardQwen4With(xfm, &sl.ctx, tok_v);
    defer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_array_eval(out));
    for (cap_out) |a| try mlx.check(mlx.mlx_array_eval(a));
    try t.expectEqual(ref0, core.pool_refusals);

    // Narrow rollback from the 16-row DFlash capture must also succeed under the sealed pool.
    var rolled: usize = 0;
    {
        var narrow = try p.host.beginNarrow();
        defer narrow.deinit();
        for (sl.entries) |*e| {
            if (ssm_cache.ssmHasSpecCapture(e)) {
                try trunk_mod.ssmRollbackFromCapture(e, 3, 16, xfm.s);
                rolled += 1;
            }
        }
        try narrow.finish();
    }
    try t.expect(rolled > 0);
    try t.expectEqual(ref0, core.pool_refusals);
}

test "R5A-01b qwen4 plan: DFlash verify (dflash.loaded=true, MTP on, rows=16, capture_ssm_seq + capture_layers) under sealed pool (QWEN4_STQ_TINY)" {
    const t = std.testing;
    const contract = @import("../cooler_contract_test.zig");
    const qwen4_contract = @import("qwen4_contract.zig");
    try mlx.requireGpu();
    const raw = std.c.getenv("QWEN4_STQ_TINY") orelse return error.SkipZigTest;
    const dir = std.mem.span(raw);

    var ld: contract.Load = undefined;
    try ld.prepare(qwen4_contract, dir, true);
    ld.config.test_skip_warm = true;
    try ld.load(dir);
    defer _ = ld.close();

    const xfm = ld.xfm;
    const saved_dfl = xfm.config.dflash.loaded;
    xfm.config.dflash.loaded = true;
    defer xfm.config.dflash.loaded = saved_dfl;

    const reach: usize = 128;
    const kv = KVQuantConfig.engine_default;
    const p = try record(xfm, t.allocator, reach, kv, 0);
    defer {
        xfm.arch_state.qwen4.plans = null;
        p.deinit();
        t.allocator.destroy(p);
    }
    _ = try regionAt(xfm, p, 32);
    try makeArenaWithBorrowBudget(xfm, p, null, .within_wide);
    xfm.arch_state.qwen4.plans = p;

    const sl = try DrySlot.init(xfm, t.allocator, kv, p.has_mtp);
    defer sl.deinit();
    try qwen4_store.reserveFor(xfm, &sl.cache, sl.entries, reach, if (sl.head != null) &sl.head_live else null);

    const pool_was = core.poolGate();
    try core.closePool(.refuse);
    defer core.closePool(pool_was) catch {};
    const ref0 = core.pool_refusals;

    const n_layers = xfm.config.num_hidden_layers;
    const cap_ids = [_]u32{ 0, @min(1, n_layers - 1), @min(2, n_layers - 1), @min(3, n_layers - 1) };
    var cap_out: [4]Arr = @splat(mlx.mlx_array_new());
    defer for (cap_out) |a| {
        _ = mlx.mlx_array_free(a);
    };
    var cl: trunk_mod.CaptureLayers = .{
        .ids = &cap_ids,
        .out = &cap_out,
        .hc_mean = xfm.config.hc_count,
    };
    sl.ctx.capture_layers = &cl;
    defer sl.ctx.capture_layers = null;
    sl.ctx.capture_ssm_seq = true;
    defer sl.ctx.capture_ssm_seq = false;

    var v_ids: [16]i32 = undefined;
    for (&v_ids, 0..) |*v, i| v.* = @intCast(i + 20);
    const tok_v = (try idsInput(xfm, &v_ids)) orelse return error.ExpectedIdsInput;
    defer _ = mlx.mlx_array_free(tok_v);
    const out = try qwen4_forward.forwardQwen4With(xfm, &sl.ctx, tok_v);
    defer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_array_eval(out));
    for (cap_out) |a| try mlx.check(mlx.mlx_array_eval(a));
    try t.expectEqual(ref0, core.pool_refusals);

    // Narrow rollback from the 16-row DFlash capture must also succeed under the sealed pool.
    var rolled: usize = 0;
    {
        var narrow = try p.host.beginNarrow();
        defer narrow.deinit();
        for (sl.entries) |*e| {
            if (ssm_cache.ssmHasSpecCapture(e)) {
                try trunk_mod.ssmRollbackFromCapture(e, 3, 16, xfm.s);
                rolled += 1;
            }
        }
        try narrow.finish();
    }
    try t.expect(rolled > 0);
    try t.expectEqual(ref0, core.pool_refusals);
}

test "851 qwen4 plan: wide region sized with M-RoPE covers live multimodal prefill and suffix without WideFull (QWEN4_STQ_TINY)" {
    const t = std.testing;
    const contract = @import("../cooler_contract_test.zig");
    const qwen4_contract = @import("qwen4_contract.zig");
    try mlx.requireGpu();
    const raw = std.c.getenv("QWEN4_STQ_TINY") orelse return error.SkipZigTest;
    const dir = std.mem.span(raw);

    var ld: contract.Load = undefined;
    try ld.prepare(qwen4_contract, dir, true);
    ld.config.test_skip_warm = true;
    try ld.load(dir);
    defer _ = ld.close();

    const xfm = ld.xfm;
    // Drive the vision+M-RoPE sizing/live paths on the tiny pack, whose
    // config ships no vision tower: install the served token id + sections.
    const saved_img = xfm.config.image_token_id;
    const saved_video = xfm.config.video_token_id;
    const saved_qv = xfm.config.qwen_vision;
    const saved_keep = xfm.config.keeps_tower;
    const saved_sec = xfm.config.mrope_section;
    const saved_inter = xfm.config.mrope_interleaved;
    defer {
        xfm.config.image_token_id = saved_img;
        xfm.config.video_token_id = saved_video;
        xfm.config.qwen_vision = saved_qv;
        xfm.config.keeps_tower = saved_keep;
        xfm.config.mrope_section = saved_sec;
        xfm.config.mrope_interleaved = saved_inter;
    }
    const img_id: u32 = 248056;
    xfm.config.image_token_id = img_id;
    xfm.config.video_token_id = 0;
    xfm.config.qwen_vision = true;
    xfm.config.keeps_tower = true;
    xfm.config.mrope_section = .{ 11, 11, 10 };
    xfm.config.mrope_interleaved = true;
    try t.expect(xfm.config.vocab_size > img_id);

    const reach: usize = 256;
    const kv = KVQuantConfig.engine_default;
    const trial_rows: usize = 64;

    // 1. Measure baseline wide demand without M-RoPE so we can assert the M-RoPE
    //    probe strictly raises both wide scratch and host staging demand.
    xfm.config.mrope_section = .{ 0, 0, 0 };
    const p_no_mrope = try record(xfm, t.allocator, reach, kv, 0);
    defer {
        p_no_mrope.deinit();
        t.allocator.destroy(p_no_mrope);
    }
    const need_no_mrope = try regionAt(xfm, p_no_mrope, trial_rows);

    // 2. Measure with M-RoPE enabled (as served on Qwen3.8/Qwen4-VL checkpoints).
    xfm.config.mrope_section = .{ 11, 11, 10 };
    const p = try record(xfm, t.allocator, reach, kv, 0);
    defer {
        xfm.arch_state.qwen4.plans = null;
        p.deinit();
        t.allocator.destroy(p);
    }
    const need = try regionAt(xfm, p, trial_rows);
    try t.expect(need.scratch >= need_no_mrope.scratch);
    try t.expect(need.host > need_no_mrope.host);

    // 2b. Directly compare the `skip_lm_head=true` wide probe with vs without
    //     M-RoPE to prove M-RoPE actually executes during dry probing (raising
    //     host staging demand for cos/sin tables) and that `regionAt` covers
    //     both its scratch and host peaks on M5 NAX and M1-M4 fallback paths.
    var plain_wide: plan.region.Need = .{};
    try measureProbe(xfm, p, &plain_wide, .{ .kind = .wide, .rows = trial_rows, .n = reach -| trial_rows, .has_img = false, .has_mrope = false, .skip_lm_head = true });
    var mrope_wide: plan.region.Need = .{};
    try measureProbe(xfm, p, &mrope_wide, .{ .kind = .wide, .rows = trial_rows, .n = reach -| trial_rows, .has_img = true, .has_mrope = true, .skip_lm_head = true });
    try t.expect(mrope_wide.host > plain_wide.host);
    try t.expect(need.scratch >= mrope_wide.scratch);
    try t.expect(need.host >= mrope_wide.host);

    // 3. Verify envelope key invalidates when has_mrope flips (preventing stale v1.9.3 cache reuse).
    const key_no_mrope = envelopeKey(.{ .manifest_key = .{ .scope = @splat('m'), .build = @splat('1') }, .reach = reach, .joined = 1, .kv = kv, .has_vision = true, .has_mrope = false });
    const key_mrope = envelopeKey(.{ .manifest_key = .{ .scope = @splat('m'), .build = @splat('1') }, .reach = reach, .joined = 1, .kv = kv, .has_vision = true, .has_mrope = true });
    try t.expect(!std.mem.eql(u8, &key_no_mrope, &key_mrope));

    try makeArenaWithBorrowBudget(xfm, p, null, .within_wide);
    xfm.arch_state.qwen4.plans = p;

    // Live state, seeded at depth reach-trial_rows like the region probe, but
    // paged for real and run with the scheduler's multimodal binding: a
    // [3 x reach] M-RoPE table + a real vision-embedding splice source.
    const sl = try DrySlot.init(xfm, t.allocator, kv, false);
    defer sl.deinit();
    const n0: usize = reach - trial_rows;
    try sl.seedAt(xfm, reach, n0, trial_rows);
    sl.ctx.skip_lm_head = true;

    const mrope_total: usize = reach;
    const mrope_pos = try t.allocator.alloc(i32, 3 * mrope_total);
    defer t.allocator.free(mrope_pos);
    fillDryMropePos(mrope_pos, mrope_total);
    sl.ctx.arch_ctx.qwen4.setMrope(mrope_pos, mrope_total, 0);

    const hidden: c_int = @intCast(xfm.config.hidden_size);
    var vision_emb = mlx.mlx_array_new();
    defer freeAndNull(&vision_emb);
    try mlx.check(mlx.engine.freshArray(&vision_emb, &[_]c_int{ 1, 2, hidden }, .bfloat16));
    sl.ctx.vision_embeddings = vision_emb;
    defer sl.ctx.vision_embeddings = null;
    defer sl.ctx.arch_ctx.qwen4.setMrope(null, 0, 0);

    const pool_was = core.poolGate();
    try core.closePool(.refuse);
    defer core.closePool(pool_was) catch {};
    const ref0 = core.pool_refusals;

    var ids_buf: [64]i32 = undefined;
    for (&ids_buf, 0..) |*v, i| v.* = @intCast((i * 7 + 3) % 128);
    ids_buf[1] = @intCast(img_id);
    ids_buf[2] = @intCast(img_id);
    const tok_arr = (try idsInput(xfm, &ids_buf)) orelse return error.ExpectedIdsInput;
    defer _ = mlx.mlx_array_free(tok_arr);

    const out = qwen4_forward.forwardQwen4With(xfm, &sl.ctx, tok_arr) catch |e| {
        log.err("[851-repro] live M-RoPE wide forward rows={d} n={d} failed {t} (region scratch={d} B, host={d} B)\n", .{ trial_rows, n0, e, need.scratch, need.host });
        return e;
    };
    defer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_array_eval(out));
    try t.expectEqual(ref0, core.pool_refusals);

    // 4. Short multimodal text suffix (2 rows, vision_embeddings=null, mrope bound) with skip_lm_head=false:
    //    must route to `.wide` rather than overflowing `.narrow`, and run with zero pool refusals.
    sl.ctx.vision_embeddings = null;
    sl.ctx.skip_lm_head = false;
    try sl.seedAt(xfm, reach, reach - 2, 2);
    const suffix_arr = (try idsInput(xfm, &[_]i32{ 5, 9 })) orelse return error.ExpectedIdsInput;
    defer _ = mlx.mlx_array_free(suffix_arr);
    const suffix_out = try qwen4_forward.forwardQwen4With(xfm, &sl.ctx, suffix_arr);
    defer _ = mlx.mlx_array_free(suffix_out);
    try mlx.check(mlx.mlx_array_eval(suffix_out));
    try t.expectEqual(ref0, core.pool_refusals);
}

test "qwen4 plan: coveringWarmWideWidths deduplicates QSA/GEMM/beside/cliff widths above narrow_cap" {
    const t = std.testing;
    var buf: [18]usize = undefined;
    const ws = coveringWarmWideWidths(33, 512, 256, &.{ 512, 17, 511, 31, 64, 255, 128 }, &buf);
    try t.expectEqualSlices(usize, &.{ 40, 41, 64, 99, 100, 127, 128, 256, 512, 511, 255 }, ws);

    // Small chunk clamps out wider candidates cleanly without duplicates.
    const small = coveringWarmWideWidths(33, 64, 0, &.{ 64, 63, 17 }, &buf);
    try t.expectEqualSlices(usize, &.{ 40, 41, 64, 63 }, small);

    // Chunk <= narrow_cap returns empty slice.
    const tiny = coveringWarmWideWidths(33, 33, 0, &.{33}, &buf);
    try t.expectEqualSlices(usize, &.{}, tiny);
}

test "qwen4 plan: makeWarmPipelines, warmTrunkDry, and warmSpecVerifyDry decline MLX, unplanned, and sealed trunks cleanly" {
    const t = std.testing;
    var xfm = @import("../test_support.zig").testTrunk("qwen4_exp");
    const dry_before = core.dry_makes;

    // 1. Default MLX / unplanned trunk declines cleanly and leaves core.dry_makes untouched.
    try t.expectEqual(false, try makeWarmPipelines(&xfm, 512, 0));
    try t.expectEqual(false, try warmTrunkDry(&xfm, KVQuantConfig.engine_default));
    try t.expectEqual(false, try warmSpecVerifyDry(&xfm, 4, KVQuantConfig.engine_default));
    try t.expectEqual(dry_before, core.dry_makes);

    // 2. Cooler config with plans but sealed engine declines cleanly.
    @import("../cooler_side.zig").forTest(&xfm.config, true);
    var dummy_plan: Plans = .{ .gpa = t.allocator, .reach = 512, .kv = KVQuantConfig.engine_default };
    xfm.arch_state.qwen4.plans = &dummy_plan;
    const sealed_before = core.sealed;
    core.sealed = true;
    defer core.sealed = sealed_before;
    try t.expectEqual(false, try makeWarmPipelines(&xfm, 512, 256));
    try t.expectEqual(false, try warmTrunkDry(&xfm, KVQuantConfig.engine_default));
    try t.expectEqual(false, try warmSpecVerifyDry(&xfm, 4, KVQuantConfig.engine_default));
    try t.expectEqual(dry_before, core.dry_makes);
}

test "qwen4 plan: isAffine8Linear distinguishes 8-bit affine from 4-bit and 2-bit packs even when unsolved" {
    const t = std.testing;
    const lw = @import("../layer_weights.zig");
    const cpu = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(cpu);

    const Case = struct { bits: u32, gs: u32, want: bool };
    const cases = [_]Case{
        .{ .bits = 8, .gs = 64, .want = true },
        .{ .bits = 8, .gs = 128, .want = true },
        .{ .bits = 4, .gs = 64, .want = false },
        .{ .bits = 4, .gs = 128, .want = false },
        .{ .bits = 2, .gs = 128, .want = false },
    };
    const in_dim: u32 = 256;
    const out_dim: c_int = 16;
    for (cases) |c| {
        const cfg: trunk_mod.ModelConfig = .{
            .model_type = "qwen4_exp",
            .hidden_size = in_dim,
            .quant_bits = c.bits,
            .quant_group_size = c.gs,
            .quant_mode = .affine,
        };
        const w_cols: c_int = @intCast(in_dim * c.bits / 32);
        const s_cols: c_int = @intCast(in_dim / c.gs);
        var w = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(w);
        var sc = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sc);
        var bi = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(bi);
        try mlx.check(mlx.mlx_zeros(&w, &[_]c_int{ out_dim, w_cols }, 2, .uint32, cpu));
        try mlx.check(mlx.mlx_zeros(&sc, &[_]c_int{ out_dim, s_cols }, 2, .bfloat16, cpu));
        try mlx.check(mlx.mlx_zeros(&bi, &[_]c_int{ out_dim, s_cols }, 2, .bfloat16, cpu));
        var solved: @import("../linear.zig").Affine.Solved = .{};
        const lin: lw.Linear = .{ .affine = .{ .w = w, .s = sc, .b = bi, .solved = &solved } };
        try t.expectEqual(c.want, isAffine8Linear(&cfg, &lin, in_dim));
    }
}

test "1165 qwen4 plan: wideInteriorProbeDepths covers QSA sawtooth peaks, cadence cliff, and envelope invalidation" {
    const t = std.testing;
    const qsa_select = @import("qwen4_qsa_select.zig");
    const saved_sheet = qsa_select.qsa_score_sheet_mb_override;
    const saved_fused = qsa_select.qsa_score_fused_override;
    defer {
        qsa_select.qsa_score_sheet_mb_override = saved_sheet;
        qsa_select.qsa_score_fused_override = saved_fused;
    }
    qsa_select.qsa_score_sheet_mb_override = 256;

    // Exact issue #1165 model config: Qwen3.8-Flash-Next (qwen4_exp, 48L, QSA 2048/4, reach=786432, rows=2048).
    const cfg: trunk_mod.ModelConfig = .{
        .model_type = "qwen4_exp",
        .hidden_size = 2560,
        .num_hidden_layers = 48,
        .num_attention_heads = 24,
        .num_key_value_heads = 2,
        .head_dim = 256,
        .full_attention_interval = 4,
        .indexer_n_heads = 4,
        .indexer_head_dim = 128,
        .indexer_budget = 2048,
        .indexer_compress_ratio = 4,
    };

    var buf: [12]usize = undefined;
    const depths_786k = wideInteriorProbeDepths(&cfg, 786_432, 2048, true, true, &buf);
    // Must include the QSA gather/rebuild ceilings plus all 4 sawtooth peak depths:
    // kv=131072 (n=129024), kv=139808 (n=137760), kv=262144 (n=260096), kv=699048 (n=697000).
    for ([_]usize{ 6144, 4, 63_488, 129_024, 137_760, 260_096, 697_000 }) |want_n| {
        try t.expect(std.mem.indexOfScalar(usize, depths_786k, want_n) != null);
    }

    // 1024-row chunk at 786K must also probe its interior peaks (256K..699K), preventing the same
    // sawtooth WideFull at ~260K depth that `--prefill-chunk-max 1024` only dodged at 162K.
    const depths_1024 = wideInteriorProbeDepths(&cfg, 786_432, 1024, true, true, &buf);
    for ([_]usize{ 262_144 - 1024, 299_592 - 1024, 524_288 - 1024, 699_048 - 1024 }) |want_n| {
        try t.expect(std.mem.indexOfScalar(usize, depths_1024, want_n) != null);
    }

    // Past 1M context with kv_quant=8 (dequant=2048 B/tok -> cadence drops 4->1 past 1,048,576),
    // wideInteriorProbeDepths must include the cadence cliff depth (1,048,576 - 2048).
    const depths_1500k = wideInteriorProbeDepths(&cfg, 1_500_000, 2048, true, true, &buf);
    try t.expect(std.mem.indexOfScalar(usize, depths_1500k, 1_048_576 - 2048) != null);

    // Below the unsplit QSA ceiling (reach=128000 <= 131072), no extra sawtooth probes are emitted.
    const depths_128k = wideInteriorProbeDepths(&cfg, 128_000, 2048, true, true, &buf);
    try t.expectEqualSlices(usize, &.{ 6144, 4, 63_488 }, depths_128k);

    // Narrow rows <= 16 never chunk the score sheet, so no extra sawtooth probes are emitted.
    const depths_16 = wideInteriorProbeDepths(&cfg, 786_432, 16, true, true, &buf);
    try t.expectEqualSlices(usize, &.{ 8176, 2036, 65_520 }, depths_16);

    // Envelope key must invalidate when qsa_score_fused_configured flips (e.g. MLX_ENABLE_TF32=0).
    const base_key: EnvelopeKeyInput = .{
        .manifest_key = .{ .scope = @splat('q'), .build = @splat('6') },
        .reach = 786_432,
        .joined = 1,
        .kv = KVQuantConfig.engine_default,
        .qsa_score_sheet_budget = 256 << 20,
        .qsa_score_fused_configured = true,
    };
    var composed_key = base_key;
    composed_key.qsa_score_fused_configured = false;
    try t.expect(!std.mem.eql(u8, &envelopeKey(base_key), &envelopeKey(composed_key)));
}

test "1165 qwen4 plan: regionAt covers sushi_qsa_score_simd and NAX sawtooth peaks at 160K..786K without WideFull" {
    try mlx.requireGpu();
    const t = std.testing;
    const device = @import("sushi_device");
    const arch_registry = @import("../arch/registry.zig");
    const lw_mod = @import("../layer_weights.zig");
    const test_support = @import("../test_support.zig");
    const qsa_select = @import("qwen4_qsa_select.zig");

    const eng_was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(eng_was);
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();

    const saved_sheet = qsa_select.qsa_score_sheet_mb_override;
    defer qsa_select.qsa_score_sheet_mb_override = saved_sheet;

    // Self-contained 1-layer full-attention QSA Qwen4 trunk (hidden=64, H=16, KV_H=2, D=256,
    // QSA budget 2048/4, n_idx=4, idx_hd=128) matching Qwen3.8-Flash-Next's QSA geometry.
    const hidden: c_int = 64;
    const hc: c_int = 4;
    const hc_hidden: c_int = hc * hidden;
    const hc_rank: c_int = 8;
    const vocab: c_int = 64;
    const n_heads: c_int = 8;
    const kv_heads: c_int = 1;
    const hd: c_int = 256;
    const inter: c_int = 64;
    const n_idx: c_int = 4;
    const idx_hd: c_int = 128;

    var xfm_bytes: [@sizeOf(Trunk)]u8 align(@alignOf(Trunk)) = @splat(0);
    const xfm: *Trunk = @ptrCast(&xfm_bytes);
    var dummy_qwen4_st: @import("qwen4_exp.zig").Qwen4State = std.mem.zeroInit(@import("qwen4_exp.zig").Qwen4State, .{});
    xfm.allocator = t.allocator;
    xfm.s = s;
    xfm.arch_state.qwen4.model = &dummy_qwen4_st;
    xfm.arch = arch_registry.ofModelType("qwen4_exp") orelse return error.SkipZigTest;
    xfm.config = .{
        .model_type = "qwen4_exp",
        .hidden_size = @intCast(hidden),
        .hc_count = @intCast(hc),
        .hc_lowrank = @intCast(hc_rank),
        .num_hidden_layers = 1,
        .vocab_size = @intCast(vocab),
        .num_attention_heads = @intCast(n_heads),
        .num_key_value_heads = @intCast(kv_heads),
        .head_dim = @intCast(hd),
        .intermediate_size = @intCast(inter),
        .hidden_act = .silu,
        .rms_norm_eps = 1e-6,
        .rope_theta = 1000000.0,
        .partial_rotary_factor = 0.25,
        .query_pre_attn_scalar = @intCast(hd),
        .attn_output_gate = true,
        .full_attention_interval = 1,
        .indexer_n_heads = @intCast(n_idx),
        .indexer_head_dim = @intCast(idx_hd),
        .indexer_budget = 2048,
        .indexer_compress_ratio = 4,
    };
    @import("../cooler_side.zig").forTest(&xfm.config, true);

    var owned: [40]Arr = undefined;
    var n_owned: usize = 0;
    defer {
        for (owned[0..n_owned]) |a| _ = mlx.mlx_array_free(a);
        if (xfm.scalars.one.ctx != null) _ = mlx.mlx_array_free(xfm.scalars.one);
        if (xfm.scalars.rms_eps_arr.ctx != null) _ = mlx.mlx_array_free(xfm.scalars.rms_eps_arr);
        if (xfm.arch_state.qwen4.ones_hidden) |a| _ = mlx.mlx_array_free(a);
        xfm.clearQkAngleCache();
        xfm.arch_state.qwen4.qsa_pooled_rope.deinit();
        xfm.arch_state.qwen4.qsa_consts.deinit();
    }
    const mkZero = struct {
        fn f(arrs: *[40]Arr, cnt: *usize, st: mlx.mlx_stream, sh: []const c_int) !Arr {
            var a = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(a);
            try mlx.check(mlx.mlx_zeros(&a, sh.ptr, sh.len, .bfloat16, st));
            try mlx.check(mlx.mlx_array_eval(a));
            arrs[cnt.*] = a;
            cnt.* += 1;
            return a;
        }
    }.f;

    const none: Arr = .{ .ctx = null };
    xfm.scalars = .{
        .one = try mlx.newFloat(1.0),
        .rms_eps_arr = try mlx.newFloat(xfm.config.rms_norm_eps),
    };
    {
        var ones_h = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(ones_h);
        try mlx.check(mlx.mlx_ones(&ones_h, &[_]c_int{hidden}, 1, .bfloat16, s));
        try mlx.check(mlx.mlx_array_eval(ones_h));
        xfm.arch_state.qwen4.ones_hidden = ones_h;
    }

    xfm.emb.w = try mkZero(&owned, &n_owned, s, &.{ vocab, hidden });
    xfm.head.w = try mkZero(&owned, &n_owned, s, &.{ vocab, hidden });
    xfm.head.linear = .{ .dense = try mkZero(&owned, &n_owned, s, &.{ hidden, vocab }) };

    var hc_w: lw_mod.HcWeights = .{
        .norm_w = try mkZero(&owned, &n_owned, s, &.{ hc, hidden }),
        .down_w = try mkZero(&owned, &n_owned, s, &.{ hc_hidden, hc_rank }),
        .down_s = none,
        .down_b = none,
        .up_w = try mkZero(&owned, &n_owned, s, &.{ hc_rank, hc_hidden }),
        .up_s = none,
        .up_b = none,
        .inject_flat = try mkZero(&owned, &n_owned, s, &.{ hc_hidden, hc }),
        .inject = .{ .dense = try mkZero(&owned, &n_owned, s, &.{ hc_hidden, hc }) },
    };
    try lw_mod.bindLinears(&hc_w, &xfm.config);
    var mixer_w = hc_w;
    mixer_w.inject = .absent;
    mixer_w.inject_flat = none;
    xfm.arch_state.qwen4.mixer = mixer_w;

    var fa: lw_mod.FullAttnWeights = .{
        .q_w = try mkZero(&owned, &n_owned, s, &.{ hidden, n_heads * hd * 2 }),
        .q_s = none,
        .q_b = none,
        .k_w = try mkZero(&owned, &n_owned, s, &.{ hidden, kv_heads * hd }),
        .k_s = none,
        .k_b = none,
        .v_w = try mkZero(&owned, &n_owned, s, &.{ hidden, kv_heads * hd }),
        .v_s = none,
        .v_b = none,
        .o_w = try mkZero(&owned, &n_owned, s, &.{ n_heads * hd, hidden }),
        .o_s = none,
        .o_b = none,
        .q_norm = try mkZero(&owned, &n_owned, s, &.{hd}),
        .k_norm = try mkZero(&owned, &n_owned, s, &.{hd}),
        .idx_qk_w = try mkZero(&owned, &n_owned, s, &.{ hidden, (n_idx + 1) * idx_hd }),
        .idx_q_norm = try mkZero(&owned, &n_owned, s, &.{idx_hd}),
        .idx_k_norm = try mkZero(&owned, &n_owned, s, &.{idx_hd}),
    };
    try lw_mod.bindLinears(&fa, &xfm.config);
    const mlp: lw_mod.DenseMlpWeights = .{
        .gate = .{ .dense = try mkZero(&owned, &n_owned, s, &.{ hidden, inter }) },
        .up = .{ .dense = try mkZero(&owned, &n_owned, s, &.{ hidden, inter }) },
        .down = .{ .dense = try mkZero(&owned, &n_owned, s, &.{ inter, hidden }) },
    };
    var layers = [_]lw_mod.MoeLayerWeights{.{
        .input_norm = none,
        .post_attn_norm = none,
        .is_linear = false,
        .attn = .{ .full = fa },
        .mlp = .{ .dense = mlp },
        .hc_attn = hc_w,
        .hc_mlp = hc_w,
    }};
    xfm.moe_layers = &layers;

    const kv = KVQuantConfig.engine_default; // 8-bit KV quant matching #1165
    const rows: usize = 2048;

    // Test both M1-M4 pure-SIMD (`sushi_qsa_score_simd`, exact #1165 path) and M5 NAX (`sushi_qsa_score`).
    const nax_hw = @import("../nax_gate.zig").verifyQmmNaxAvailable();
    const arms = [_]bool{ false, true };
    for (arms) |use_nax| {
        if (use_nax and !nax_hw) continue;
        const mode = device.forceMatrix(use_nax);
        defer mode.end();

        // Part A: Exact #1165 dry-mode reproduction at reach=786432, rows=2048, budget=256 MiB.
        {
            qsa_select.qsa_score_sheet_mb_override = 256;
            const reach: usize = 786_432;
            const p = try record(xfm, t.allocator, reach, kv, 0);
            defer {
                p.deinit();
                t.allocator.destroy(p);
            }
            const region_need = try regionAt(xfm, p, rows);

            var at_786k: plan.region.Need = .{};
            try measureProbe(xfm, p, &at_786k, .{ .kind = .wide, .rows = rows, .n = reach - rows, .skip_lm_head = true });
            var at_160k: plan.region.Need = .{};
            try measureProbe(xfm, p, &at_160k, .{ .kind = .wide, .rows = rows, .n = 159_744, .skip_lm_head = true });

            // Reproduce the exact #1165 non-monotonicity: pos=159744 (237 MiB sheet) strictly exceeds
            // reach-rows=784384 (192 MiB sheet) even past `withWideHeadroom` (+5% / 16 MiB floor)!
            try t.expect(at_160k.scratch > at_786k.scratch + (32 << 20));
            try t.expect(at_160k.scratch > plan.region.withWideHeadroom(at_786k, p.alignment).scratch);
            // `regionAt` must cover pos=159744 AND every interior sawtooth peak up to reach.
            for ([_]usize{ 129_024, 137_760, 159_744, 260_096, 522_240, 697_000, reach - rows }) |pos| {
                var probe_need: plan.region.Need = .{};
                try measureProbe(xfm, p, &probe_need, .{ .kind = .wide, .rows = rows, .n = pos, .skip_lm_head = true });
                try t.expect(region_need.scratch >= probe_need.scratch);
                try t.expect(region_need.host >= probe_need.host);
            }
            // Static bill (`billedArenaBytesWith`) must reflect the full sawtooth-covered wide scratch.
            const billed = p.billedArenaBytesWith(region_need);
            try t.expect(billed >= plan.region.withWideHeadroom(at_160k, p.alignment).scratch);
        }

        // Part B: Live GPU execution under a sealed pool (`core.closePool(.refuse)`) with 8-bit KV
        // (`KVQuantConfig.engine_default`, matching #1165), 128 MiB sheet budget, and reach=393216
        // (nb_max=98304 -> raw=341 -> rows_per=256 -> 96 MiB sheet; exact 1/2 scale mirror of
        // #1165's 786K@256 MiB!). At interior pos=77824 (kv=79872 > QSA_DENSE_REBUILD_MAX_KV,
        // nb=19968), rows_per=1664 -> 126.75 MiB sheet, exceeding even `withWideHeadroom(at_reach)`
        // and proving `regionAt` prevents live `WideFull` inside `sushi_qsa_score_simd` / `sushi_qsa_score`.
        {
            qsa_select.qsa_score_sheet_mb_override = 128;
            const reach: usize = 393_216;
            const peak_pos: usize = 77_824;
            const p = try record(xfm, t.allocator, reach, kv, 0);
            defer {
                xfm.arch_state.qwen4.plans = null;
                p.deinit();
                t.allocator.destroy(p);
            }
            const region_need = try regionAt(xfm, p, rows);
            var at_reach: plan.region.Need = .{};
            try measureProbe(xfm, p, &at_reach, .{ .kind = .wide, .rows = rows, .n = reach - rows, .skip_lm_head = true });
            var at_peak: plan.region.Need = .{};
            try measureProbe(xfm, p, &at_peak, .{ .kind = .wide, .rows = rows, .n = peak_pos, .skip_lm_head = true });
            try t.expect(at_peak.scratch > plan.region.withWideHeadroom(at_reach, p.alignment).scratch);
            try t.expect(region_need.scratch >= at_peak.scratch);

            try makeArenaWithBorrowBudget(xfm, p, null, .within_wide);
            xfm.arch_state.qwen4.plans = p;

            const sl = try DrySlot.init(xfm, t.allocator, kv, false);
            defer sl.deinit();
            try sl.seedAt(xfm, reach, peak_pos, rows);
            sl.ctx.skip_lm_head = true;

            const ids = try t.allocator.alloc(i32, rows);
            defer t.allocator.free(ids);
            for (ids, 0..) |*v, i| v.* = @intCast(i % @as(usize, @intCast(vocab)));
            const tok_arr = (try idsInput(xfm, ids)) orelse return error.ExpectedIdsInput;
            defer _ = mlx.mlx_array_free(tok_arr);

            // Warm pipelines once before sealing the pool.
            {
                const warm_out = try qwen4_forward.forwardQwen4With(xfm, &sl.ctx, tok_arr);
                defer _ = mlx.mlx_array_free(warm_out);
                try mlx.check(mlx.mlx_array_eval(warm_out));
            }
            // Re-seed at interior sawtooth peak pos=77824 and execute under a closed pool: zero WideFull!
            try sl.seedAt(xfm, reach, peak_pos, rows);
            sl.ctx.skip_lm_head = true;
            const pool_was = core.poolGate();
            try core.closePool(.refuse);
            defer core.closePool(pool_was) catch {};
            const ref0 = core.pool_refusals;

            const out = try qwen4_forward.forwardQwen4With(xfm, &sl.ctx, tok_arr);
            defer _ = mlx.mlx_array_free(out);
            try mlx.check(mlx.mlx_array_eval(out));
            try t.expectEqual(ref0, core.pool_refusals);
        }
    }
}

test "qwen4 plan: envelopeKeyForOffload tracks lookahead and MTP only with offload enabled" {
    const key = struct {
        fn get(xfm: *const Trunk, offload: cooler_pipelines.EnvelopeKvOffload) [32]u8 {
            const mk: manifest.Key = .{ .scope = @splat('q'), .build = @splat('4') };
            return envelopeKeyForOffload(mk, xfm, 4096, .engine_default, 1, null, 0, false, offload);
        }
    }.get;
    var rt: @import("qwen4_offload.zig").Runtime = undefined;
    var xfm: Trunk = undefined;
    xfm.config = .{};
    xfm.arch_state = .{ .qwen4 = .{ .kv_offload = &rt } };
    xfm.moe_layers = null;
    xfm.expert_stream = null;
    const on = cooler_pipelines.EnvelopeKvOffload.on(4096, 1, 32);
    rt.lookahead_k = 0;
    rt.lookahead_rows = 1;
    rt.mtp_layer_ord = null;
    const off = key(&xfm, .off);
    const base = key(&xfm, on);
    rt.lookahead_k = 1;
    const lookahead = key(&xfm, on);
    try std.testing.expect(!std.mem.eql(u8, &base, &lookahead));
    try std.testing.expectEqual(off, key(&xfm, .off));
    rt.lookahead_rows = 4;
    const wide = key(&xfm, on);
    try std.testing.expect(!std.mem.eql(u8, &lookahead, &wide));
    try std.testing.expectEqual(off, key(&xfm, .off));
    rt.mtp_layer_ord = 12;
    try std.testing.expect(!std.mem.eql(u8, &wide, &key(&xfm, on)));
    try std.testing.expectEqual(off, key(&xfm, .off));
}

test "1349 qwen4 plan: deep-context wide dry probe under kv_offload with plans installed does not grow dense KV or PlanEscape" {
    try mlx.requireGpu();
    const t = std.testing;
    const arch_registry = @import("../arch/registry.zig");
    const lw_mod = @import("../layer_weights.zig");
    const qwen4_offload = @import("qwen4_offload.zig");
    const test_support = @import("../test_support.zig");

    const eng_was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(eng_was);
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();

    const hidden: c_int = 64;
    const hc: c_int = 4;
    const hc_hidden: c_int = hc * hidden;
    const hc_rank: c_int = 8;
    const vocab: c_int = 64;
    const n_heads: c_int = 16;
    const kv_heads: c_int = 2;
    const hd: c_int = 256;
    const inter: c_int = 64;
    const n_idx: c_int = 4;
    const idx_hd: c_int = 128;

    var xfm_bytes: [@sizeOf(Trunk)]u8 align(@alignOf(Trunk)) = @splat(0);
    const xfm: *Trunk = @ptrCast(&xfm_bytes);
    var dummy_qwen4_st: @import("qwen4_exp.zig").Qwen4State = std.mem.zeroInit(@import("qwen4_exp.zig").Qwen4State, .{});
    xfm.allocator = t.allocator;
    xfm.s = s;
    xfm.arch_state.qwen4.model = &dummy_qwen4_st;
    xfm.arch = arch_registry.ofModelType("qwen4_exp") orelse return error.SkipZigTest;
    xfm.config = .{
        .model_type = "qwen4_exp",
        .hidden_size = @intCast(hidden),
        .hc_count = @intCast(hc),
        .hc_lowrank = @intCast(hc_rank),
        .num_hidden_layers = 1,
        .vocab_size = @intCast(vocab),
        .num_attention_heads = @intCast(n_heads),
        .num_key_value_heads = @intCast(kv_heads),
        .head_dim = @intCast(hd),
        .intermediate_size = @intCast(inter),
        .hidden_act = .silu,
        .rms_norm_eps = 1e-6,
        .rope_theta = 1000000.0,
        .partial_rotary_factor = 0.25,
        .query_pre_attn_scalar = @intCast(hd),
        .attn_output_gate = true,
        .full_attention_interval = 1,
        .indexer_n_heads = @intCast(n_idx),
        .indexer_head_dim = @intCast(idx_hd),
        .indexer_budget = 2048,
        .indexer_compress_ratio = 4,
        .kv_offload_active = true,
    };
    @import("../cooler_side.zig").forTest(&xfm.config, true);

    var owned: [40]Arr = undefined;
    var n_owned: usize = 0;
    defer {
        for (owned[0..n_owned]) |a| _ = mlx.mlx_array_free(a);
        if (xfm.scalars.one.ctx != null) _ = mlx.mlx_array_free(xfm.scalars.one);
        if (xfm.scalars.rms_eps_arr.ctx != null) _ = mlx.mlx_array_free(xfm.scalars.rms_eps_arr);
        if (xfm.arch_state.qwen4.ones_hidden) |a| _ = mlx.mlx_array_free(a);
        xfm.clearQkAngleCache();
        xfm.arch_state.qwen4.qsa_pooled_rope.deinit();
        xfm.arch_state.qwen4.qsa_consts.deinit();
    }
    const mkZero = struct {
        fn f(arrs: *[40]Arr, cnt: *usize, st: mlx.mlx_stream, sh: []const c_int) !Arr {
            var a = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(a);
            try mlx.check(mlx.mlx_zeros(&a, sh.ptr, sh.len, .bfloat16, st));
            try mlx.check(mlx.mlx_array_eval(a));
            arrs[cnt.*] = a;
            cnt.* += 1;
            return a;
        }
    }.f;

    const none: Arr = .{ .ctx = null };
    xfm.scalars = .{
        .one = try mlx.newFloat(1.0),
        .rms_eps_arr = try mlx.newFloat(xfm.config.rms_norm_eps),
    };
    {
        var ones_h = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(ones_h);
        try mlx.check(mlx.mlx_ones(&ones_h, &[_]c_int{hidden}, 1, .bfloat16, s));
        try mlx.check(mlx.mlx_array_eval(ones_h));
        xfm.arch_state.qwen4.ones_hidden = ones_h;
    }

    xfm.emb.w = try mkZero(&owned, &n_owned, s, &.{ vocab, hidden });
    xfm.head.w = try mkZero(&owned, &n_owned, s, &.{ vocab, hidden });
    xfm.head.linear = .{ .dense = try mkZero(&owned, &n_owned, s, &.{ hidden, vocab }) };

    var hc_w: lw_mod.HcWeights = .{
        .norm_w = try mkZero(&owned, &n_owned, s, &.{ hc, hidden }),
        .down_w = try mkZero(&owned, &n_owned, s, &.{ hc_hidden, hc_rank }),
        .down_s = none,
        .down_b = none,
        .up_w = try mkZero(&owned, &n_owned, s, &.{ hc_rank, hc_hidden }),
        .up_s = none,
        .up_b = none,
        .inject_flat = try mkZero(&owned, &n_owned, s, &.{ hc_hidden, hc }),
        .inject = .{ .dense = try mkZero(&owned, &n_owned, s, &.{ hc_hidden, hc }) },
    };
    try lw_mod.bindLinears(&hc_w, &xfm.config);
    var mixer_w = hc_w;
    mixer_w.inject = .absent;
    mixer_w.inject_flat = none;
    xfm.arch_state.qwen4.mixer = mixer_w;

    var fa: lw_mod.FullAttnWeights = .{
        .q_w = try mkZero(&owned, &n_owned, s, &.{ hidden, n_heads * hd * 2 }),
        .q_s = none,
        .q_b = none,
        .k_w = try mkZero(&owned, &n_owned, s, &.{ hidden, kv_heads * hd }),
        .k_s = none,
        .k_b = none,
        .v_w = try mkZero(&owned, &n_owned, s, &.{ hidden, kv_heads * hd }),
        .v_s = none,
        .v_b = none,
        .o_w = try mkZero(&owned, &n_owned, s, &.{ n_heads * hd, hidden }),
        .o_s = none,
        .o_b = none,
        .q_norm = try mkZero(&owned, &n_owned, s, &.{hd}),
        .k_norm = try mkZero(&owned, &n_owned, s, &.{hd}),
        .idx_qk_w = try mkZero(&owned, &n_owned, s, &.{ hidden, (n_idx + 1) * idx_hd }),
        .idx_q_norm = try mkZero(&owned, &n_owned, s, &.{idx_hd}),
        .idx_k_norm = try mkZero(&owned, &n_owned, s, &.{idx_hd}),
    };
    try lw_mod.bindLinears(&fa, &xfm.config);
    const mlp: lw_mod.DenseMlpWeights = .{
        .gate = .{ .dense = try mkZero(&owned, &n_owned, s, &.{ hidden, inter }) },
        .up = .{ .dense = try mkZero(&owned, &n_owned, s, &.{ hidden, inter }) },
        .down = .{ .dense = try mkZero(&owned, &n_owned, s, &.{ inter, hidden }) },
    };
    var layers = [_]lw_mod.MoeLayerWeights{.{
        .input_norm = none,
        .post_attn_norm = none,
        .is_linear = false,
        .attn = .{ .full = fa },
        .mlp = .{ .dense = mlp },
        .hc_attn = hc_w,
        .hc_mlp = hc_w,
    }};
    xfm.moe_layers = &layers;

    const kv = KVQuantConfig.affine(4);
    const layout = try qwen4_offload.SlabLayout.init(@intCast(kv_heads), @intCast(hd), 4, 4);
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(t.io, &dir_buf);
    const dir = dir_buf[0..dir_len];
    const rt = try qwen4_offload.Runtime.create(t.allocator, .{
        .hkv = @intCast(kv_heads),
        .head_dim = @intCast(hd),
        .ratio = 4,
        .trunk_kv = kv,
        .offloaded_layers = 1,
        .geometry = .{
            .page_bytes = layout.page_bytes,
            .page_tokens = @intCast(layout.page_tokens),
            .offloaded_layers = 1,
            .pinned_tail_slabs_per_layer = 2,
            .max_unique_pages_per_window = 10,
            .max_pinned_windows = 1,
        },
        .n_slabs = 16,
        .max_slots = 1,
        .dir = dir,
        .lru_headroom_slabs = 2,
        .keep_unsealed_tails = 1,
        .entries_per_window = 8192,
        .max_tail_rows_per_window = 128,
        .prefill_entries = 2_113_536,
        .prefill_max_tiles = 4096,
    });
    defer {
        xfm.arch_state.qwen4.kv_offload = null;
        rt.destroy();
    }
    xfm.arch_state.qwen4.kv_offload = rt;

    const reach: usize = 128_000;
    const p = try record(xfm, t.allocator, reach, kv, 0);
    defer {
        xfm.arch_state.qwen4.plans = null;
        p.deinit();
        t.allocator.destroy(p);
    }
    // Simulate post-planBuild state (`sealLedger` -> `chunkHoldingContext` -> `planArena` -> `regionAt`
    // probing a narrower chunk such as 4096 rows at 128k context while `xfm.arch_state.qwen4.plans != null`).
    xfm.arch_state.qwen4.plans = p;

    var need: plan.region.Need = .{};
    try measureProbe(xfm, p, &need, .{
        .kind = .wide,
        .rows = 4096,
        .n = reach - 4096,
        .skip_lm_head = true,
    });
    try t.expect(need.scratch > 0);
    var dec_need: plan.region.Need = .{};
    try measureProbe(xfm, p, &dec_need, .{
        .kind = .decode,
        .rows = 1,
        .n = reach - 1,
    });
    try t.expect(dec_need.scratch > 0);

    // Also verify `qwen4_store.reserveFor` on a deep-context slot under `--kv-offload` (both live and dry):
    // dense KV stays capped at dense_cap (never regrown to 124160), QSA hold stays monotone, and
    // `hasReservationFor` accepts full-reach deep steps while rejecting under-reserved ends.
    const sl = try DrySlot.init(xfm, t.allocator, kv, false);
    defer sl.deinit();
    try sl.seedAt(xfm, reach, reach - 4096, 4096);
    const cap_before = KVCache.bufferCapacity(sl.cache.entries[0].keys.array);
    try t.expect(cap_before <= 4096);
    try qwen4_store.reserveFor(xfm, &sl.cache, sl.entries, 4096, null);
    try t.expectEqual(cap_before, KVCache.bufferCapacity(sl.cache.entries[0].keys.array));
    {
        var dry_rec = plan.Recorder.begin(t.allocator);
        defer dry_rec.deinit();
        var dry_drv: plan.Driver = .{ .gpa = t.allocator };
        defer dry_drv.deinit();
        try core.beginRecording(.{ .dry = .{ .driver = &dry_drv } }, &dry_rec);
        defer core.endRecording() catch {};
        try qwen4_store.reserveFor(xfm, &sl.cache, sl.entries, 4096, null);
        try t.expectEqual(cap_before, KVCache.bufferCapacity(sl.cache.entries[0].keys.array));
    }
    const qsa_h = @import("qwen4_qsa_state.zig").qsaHold(&sl.entries[0]).?;
    try t.expectEqual(@as(u64, reach), qsa_h.end);
    try t.expectEqual(@as(u64, reach), qsa_h.reserve);
    try t.expect(qwen4_store.hasReservationFor(xfm, &sl.cache, sl.entries, reach));
    try t.expect(!qwen4_store.hasReservationFor(xfm, &sl.cache, sl.entries, reach + 1));
}
