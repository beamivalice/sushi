//! Scheduler hooks for Muse-Glimmer-1.5: per-request hybrid KV init, KV-quant admission,
//! joined plain decode batching, packed prefill, and prefix restore targeting.
//! NOTE: Every `pub` decl in this file is checked by `src/arch/registry_test.zig:known_sched_hooks`!
const std = @import("std");
const api = @import("../tensor/api.zig");
const mlx = @import("../tensor.zig");
const ForwardCtx = @import("../trunk.zig").ForwardCtx;
const Config = @import("../model.zig").ModelConfig;
const Trunk = @import("../trunk.zig").Trunk;
const PrefilledRow = @import("../model_handle.zig").PrefilledRow;
const KVQuantConfig = @import("../kv_quant_config.zig").KVQuantConfig;
const sched = @import("../arch/sched_types.zig");
const group_sched = @import("../group_sched.zig");

const g_cfg = @import("glimmer_config.zig");
const g_flags = @import("glimmer_flags.zig");
const types = @import("glimmer_types.zig");
const state = @import("glimmer_state.zig");
const fwd_call = @import("glimmer_forward_call.zig");

const Slot = sched.SlotView;
const SlotConst = sched.SlotConstView;
const BatchCtx = sched.BatchCtx;

pub const max_concurrent_slots: usize = types.max_batch;

/// Keep solo/dual requests on DFlash-2 speculative rounds; join `>= 3` concurrent slots
/// into `batchedForward` (`modelJoinPlain`), where a single dense weight pass beats serialized spec.
pub const rows_company_min: usize = 3;

pub const row_cap_override: sched.RowCapOverride = .{
    .rows = 64,
    .why = "Muse-Glimmer-1.5 dense resident model schedules up to 64 concurrent slots",
};

pub fn initRequest(_: std.mem.Allocator, config: *const Config) !?state.Request {
    const c = g_cfg.Config.ofPtr(config) orelse return error.GlimmerConfigMissing;
    const kv_mode = types.GlobalKvMode.ofModelConfig(config) orelse return error.GlimmerKvWidthUnsupported;
    return state.Request.initFor(c, kv_mode);
}

pub fn checkKvQuant(_: *const Config, kv: KVQuantConfig) !void {
    if (!g_flags.storesKv(kv)) return error.GlimmerKvWidthUnsupported;
}

pub fn coolerRows(_: *const Config) sched.CoolerRows {
    return .{
        .rows = row_cap_override.rows,
        .why = row_cap_override.why,
    };
}

pub fn batches(config: *const Config) bool {
    return coolerRows(config).rows > 1;
}

pub fn modelBatches(xfm: *const Trunk) bool {
    return batches(&xfm.config) and (fwd_call.of(xfm) catch null) != null;
}

pub fn rowCap(config: *const Config) ?usize {
    return group_sched.rowCapFrom(@min(max_concurrent_slots, coolerRows(config).rows));
}

pub fn padsBatch(_: *const Config) bool {
    return false;
}

pub fn tickClass(slot: *const SlotConst) sched.TickClass {
    if (!slot.is_decoding or slot.top_logprobs != null) return .none;
    if (slot.sampling.call_force) |cf| if (cf.pending()) return .none;
    return group_sched.drafterTickClass(slot, modelBatches);
}

pub fn facts(_: *const Config) sched.Facts {
    return .{ .bills_checkpoints = true, .caps_ssm_checkpoints = true };
}

pub fn readyToBatch(xfm: *const Trunk, ctx: *ForwardCtx) bool {
    if (state.ofConst(xfm).model == null) return false;
    const r = state.requestOf(ctx) orelse return false;
    return r.verify_start_pos == null and r.cache.pos > 0 and r.cache.pos == ctx.cache.step;
}

pub fn batchArm(xfm: *Trunk, ctxs: []const *ForwardCtx) ?sched.BatchArm {
    if (ctxs.len == 0 or ctxs.len > (rowCap(&xfm.config) orelse return null)) return null;
    for (ctxs) |ctx| if (!readyToBatch(xfm, ctx)) return null;
    return .{ .moe_positions = false, .advances_offset = false };
}

pub fn batchedForward(
    _: BatchCtx,
    allocator: std.mem.Allocator,
    xfm: *Trunk,
    batch: *[]*Slot,
    next_tokens: []const u32,
    ctxs: []const *ForwardCtx,
    _: []const u32,
    _: sched.BatchArm,
    hidden_rows: ?*?[]mlx.mlx_array,
) ![]mlx.mlx_array {
    if (hidden_rows) |out| out.* = null;
    const n = ctxs.len;
    if (n == 0 or n != batch.len or n != next_tokens.len or n > max_concurrent_slots) {
        return error.InvalidGlimmerInput;
    }
    const m = try fwd_call.of(xfm);
    const scope = api.enter(fwd_call.modelStream(m));
    defer scope.end();

    var reqs: [max_concurrent_slots]*state.Request = undefined;
    for (ctxs, 0..) |ctx, i| {
        const r = state.requestOf(ctx) orelse return error.GlimmerNoRequest;
        if (r.verify_start_pos != null or r.cache.pos != ctx.cache.step) return error.GlimmerCachePositionMismatch;
        for (reqs[0..i], ctxs[0..i]) |prev_r, prev_ctx| {
            if (prev_r == r or prev_ctx.cache == ctx.cache) return error.InvalidGlimmerInput;
        }
        reqs[i] = r;
    }

    const prev_pp = mlx.engine.setPassPhase(.{ .kind = .decode, .active_slots = @intCast(n), .total_rows = @intCast(n) });
    defer _ = mlx.engine.setPassPhase(prev_pp);

    const joined = try fwd_call.modelJoinPlain(m, reqs[0..n], next_tokens);
    defer api.free(joined);
    // All requests' KV caches & DFlash-2 rings have already advanced by 1 inside `modelJoinPlain`;
    // sync every `ctx.cache.step` upfront so an OOM slicing row `i` never desyncs remaining slots.
    for (0..n) |i| ctxs[i].cache.step = reqs[i].cache.pos;

    const jsh = api.getShape(joined);
    const vocab = jsh[1];

    const out_logits = try allocator.alloc(mlx.mlx_array, n);
    var built: usize = 0;
    errdefer {
        for (out_logits[0..built]) |a| api.free(a);
        allocator.free(out_logits);
    }

    for (0..n) |i| {
        const row_view = try types.rows(joined, i, i + 1);
        defer api.free(row_view);
        const owned = try api.copyOwned(row_view);
        defer api.free(owned);
        out_logits[i] = try api.reshape(owned, &.{ 1, 1, vocab });
        built += 1;
    }
    return out_logits;
}

pub fn packedMaxTokens(xfm: *const Trunk) usize {
    if (state.ofConst(xfm).model == null) return 0;
    const cfg = &xfm.config;
    var limit: usize = types.max_group_rows;
    for ([_]u32{ cfg.static_prefill_chunk, cfg.pinned_prefill_chunk, cfg.interleave_prefill_chunk }) |cap| {
        if (cap != 0) limit = @min(limit, cap);
    }
    return limit;
}

pub fn packedPrefillEligible(slot: *const SlotConst) bool {
    const xfm = slot.model.trunk orelse return false;
    if (slot.full_prompt.len == 0 or slot.full_prompt.len > packedMaxTokens(xfm)) return false;
    if (slot.cancelled.load(.acquire) or slot.cached_tokens != 0 or slot.cache.step != 0) return false;
    if (slot.has_vision_embeddings or slot.has_deferred_media or slot.media_start != null or
        slot.media_chain.len != 0 or slot.mrope_pos != null or slot.top_logprobs != null) return false;
    if (slot.prefill_driver_started or slot.prefill_hot_matched) return false;
    const gr = (if (slot.request.*) |*r| r.asConst(.glimmer, state.Request) else null) orelse return false;
    return gr.verify_start_pos == null and slot.full_prompt.len <= gr.limit;
}

pub fn forwardPrefillRows(xfm: *Trunk, tokens: []const mlx.mlx_array, ctxs: []const *ForwardCtx, rows: []const *PrefilledRow) !void {
    const n = tokens.len;
    const limit = packedMaxTokens(xfm);
    if (n == 0 or n > max_concurrent_slots or n != ctxs.len or n != rows.len or limit == 0) {
        return error.PackedPrefillUnsupported;
    }
    const m = try fwd_call.of(xfm);
    const m_cfg = fwd_call.modelConfig(m);
    const scope = api.enter(fwd_call.modelStream(m));
    defer scope.end();

    var ids_buf: [types.max_group_rows]u32 = undefined;
    var groups: [max_concurrent_slots]state.Group = undefined;
    var total: usize = 0;

    for (tokens, ctxs, rows, 0..) |a, ctx, row, i| {
        const sh = api.getShape(a);
        if (sh.len != 2 or sh[0] != 1 or sh[1] <= 0) return error.InvalidGlimmerInput;
        const len: usize = @intCast(sh[1]);
        if (ctx.vision_embeddings != null or ctx.skip_lm_head != ctxs[0].skip_lm_head or
            row.n_spans >= row.spans.len or total + len > limit) return error.PackedPrefillUnsupported;
        const r = state.requestOf(ctx) orelse return error.GlimmerNoRequest;
        if (r.verify_start_pos != null or (ctx.cache.step != 0 and r.cache.pos != ctx.cache.step)) return error.GlimmerCachePositionMismatch;
        for (groups[0..i], ctxs[0..i], rows[0..i]) |prev_g, prev_ctx, prev_row| {
            if (prev_g.req == r or prev_ctx.cache == ctx.cache or prev_row == row) return error.InvalidGlimmerInput;
        }
        if (len > r.limit -| ctx.cache.step) return error.GlimmerContextExceeded;
        if (api.dtype(a) != .int32 and api.dtype(a) != .uint32) return error.InvalidGlimmerInput;
        const host = try api.hostResult(u32, a, m_cfg.vocab_size);
        @memcpy(ids_buf[total .. total + len], host);
        groups[i] = .{ .req = r, .rows = len };
        total += len;
    }

    const prev_pp = mlx.engine.setPassPhase(.{ .kind = .prefill, .active_slots = @intCast(n), .total_rows = @intCast(total) });
    defer _ = mlx.engine.setPassPhase(prev_pp);

    var committed_spans: usize = 0;
    var mutated_kv = false;
    errdefer {
        for (rows[0..committed_spans]) |row| {
            if (row.n_spans > 0) {
                row.n_spans -= 1;
                const sp = &row.spans[row.n_spans];
                api.free(sp.logits);
                sp.logits = api.none;
                sp.len = 0;
            }
        }
        for (groups[0..n], ctxs) |g, ctx| {
            if (mutated_kv or ctx.cache.step == 0) {
                g.req.reset();
                ctx.cache.step = 0;
            }
        }
    }
    for (groups[0..n], ctxs) |g, ctx| {
        if (ctx.cache.step == 0) g.req.reset();
        try g.req.reserve(@max(ctx.cache.step + g.rows, @min(g.req.limit, ctx.cache.end_tokens)));
    }

    const emb = try fwd_call.modelEmbedNormed(m, ids_buf[0..total], null);
    defer api.free(emb);
    mutated_kv = true;
    const h = try fwd_call.modelForwardGroupsAutoTaps(m, groups[0..n], emb);
    defer api.free(h);

    var start: usize = 0;
    for (groups[0..n], ctxs, rows) |g, ctx, row| {
        const end = start + g.rows;
        try g.req.cache.advance(g.rows);
        ctx.cache.step = g.req.cache.pos;
        const span = &row.spans[row.n_spans];
        if (!ctx.skip_lm_head) {
            const last = try types.rows(h, end - 1, end);
            defer api.free(last);
            const logits = try fwd_call.modelLmHead(m, last, false);
            defer api.free(logits);
            span.logits = try api.reshape(logits, &.{ 1, 1, @intCast(m_cfg.vocab_size) });
        } else {
            span.logits = api.none;
        }
        span.len = g.rows;
        row.n_spans += 1;
        committed_spans += 1;
        start = end;
    }
}

pub fn modelStateBytes(slot: *const SlotConst) u64 {
    const r = if (slot.request.*) |*req| req.asConst(.glimmer, state.Request) else null;
    return if (r) |req| req.residentBytes() else 0;
}

pub fn restoreTarget(slot: *Slot, xfm: *Trunk) ?sched.RestoreTarget {
    const m = fwd_call.of(xfm) catch return null;
    const r = if (slot.request.*) |*req| req.as(.glimmer, state.Request) orelse return null else fwd_call.modelOwn(m);
    return .{ .rec = @import("../arch/prefix.zig").recurrent("glimmer", r), .log_tag = "[glimmer-prefix]" };
}

pub fn restoreEnd(_: *Slot, _: *Trunk) void {}

test "glimmer_sched: readyToBatch rejects open verify frame, pos 0, and cache mismatch" {
    const testing = std.testing;
    var xfm: Trunk = undefined;
    xfm.config = .{};
    xfm.arch_state = .{};
    var dummy_model: u8 = 0;
    state.of(&xfm).model = @ptrCast(&dummy_model);

    var req = state.Request{};
    req.cache.pos = 4;
    var kv: @import("../trunk.zig").KVCache = undefined;
    kv.step = 4;
    var ctx: ForwardCtx = undefined;
    ctx.cache = &kv;
    ctx.arch_ctx = .{};
    state.ctxOf(&ctx).request = &req;

    try testing.expect(readyToBatch(&xfm, &ctx));
    req.verify_start_pos = 4;
    try testing.expect(!readyToBatch(&xfm, &ctx));
    req.verify_start_pos = null;
    req.cache.pos = 0;
    kv.step = 0;
    try testing.expect(!readyToBatch(&xfm, &ctx));
    req.cache.pos = 5;
    kv.step = 4;
    try testing.expect(!readyToBatch(&xfm, &ctx));
}

test "glimmer_sched: tickClass classifies active DFlash-2 slots as rows_company with rows_company_min=3" {
    const testing = std.testing;
    const Generator = @import("../generate.zig").Generator;
    const KVCache = @import("../trunk.zig").KVCache;
    try testing.expectEqual(@as(usize, 3), rows_company_min);

    var xfm: Trunk = undefined;
    xfm.config = .{};
    xfm.arch_state = .{};
    var dummy_model: u8 = 0;
    state.of(&xfm).model = @ptrCast(&dummy_model);

    var gen_val: Generator = undefined;
    gen_val.drafter_on = true;
    gen_val.done = false;
    var gen_opt: ?Generator = gen_val;
    var kv: KVCache = undefined;
    var moe_off: usize = 0;
    var req_opt: std.meta.Child(@FieldType(SlotConst, "request")) = null;
    var ctx: ForwardCtx = undefined;
    var cancel = std.atomic.Value(bool).init(false);

    var slot: SlotConst = .{
        .is_decoding = true,
        .model = .{ .trunk = &xfm },
        .cache = &kv,
        .moe_seq_offset = &moe_off,
        .request = &req_opt,
        .ctx = &ctx,
        .legacy_gen = &gen_opt,
        .cancelled = &cancel,
    };

    try testing.expectEqual(sched.TickClass.rows_company, tickClass(&slot));

    slot.is_decoding = false;
    try testing.expectEqual(sched.TickClass.none, tickClass(&slot));
    slot.is_decoding = true;

    slot.top_logprobs = 1;
    try testing.expectEqual(sched.TickClass.none, tickClass(&slot));
    slot.top_logprobs = null;

    gen_opt.?.drafter_on = false;
    try testing.expectEqual(sched.TickClass.none, tickClass(&slot));
}
