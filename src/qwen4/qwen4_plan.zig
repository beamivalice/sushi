//! Qwen4 ("D97 Everywhere", Option A) static-bill arena planning, dry probes, and Cooler execution wrappers.
//! Both narrow decode/verify/MTP/sample passes and wide prefill/vision-encode passes execute over one shared
//! Metal arena region (`plan_region`) sized at load by worst-case dry probes.
const std = @import("std");
const mlx = @import("../mlx.zig");
const core = @import("../tensor/core.zig");
const plan = @import("../tensor/plan/plan_api.zig");
const plan_trace = @import("../tensor/plan/plan_trace.zig");
const fixed_ring = plan.fixed_ring;
const kv_cache = @import("../kv_cache.zig");
const ssm_cache = @import("../ssm_cache.zig");
const kv_quant = @import("../kv_quant.zig");
const expert_stream = @import("../expert_stream.zig");
const log = @import("../log.zig");
const mtp_mod = @import("../mtp.zig");
const prefill_plan = @import("../prefill_plan.zig");
const sampler = @import("../sampler.zig");
const spec_types = @import("../spec_types.zig");
const trunk_mod = @import("../trunk.zig");
const qwen4_forward = @import("qwen4_forward.zig");
const qwen4_common = @import("qwen4_common.zig");
const qwen4_mtp = @import("qwen4_mtp.zig");
const qwen4_qsa_gather = @import("qwen4_qsa_gather.zig");
const qwen4_ssm_group = @import("qwen4_ssm_group.zig");
const qwen4_store = @import("qwen4_store.zig");
const qwen4_sample_plan = @import("qwen4_sample_plan.zig");
const qwen4_encode_plan = @import("qwen4_encode_plan.zig");
const qwen_vision = @import("qwen_vision.zig");
const manifest = @import("../pipeline_manifest.zig");
const cooler_pipelines = @import("../arch/cooler_pipelines.zig");

const Trunk = trunk_mod.Trunk;
const KVCache = kv_cache.KVCache;
const SSMCacheEntry = ssm_cache.SSMCacheEntry;
const ForwardCtx = trunk_mod.ForwardCtx;
const KVQuantConfig = kv_quant.KVQuantConfig;
const MAX_BATCH_ROWS = trunk_mod.MAX_BATCH_ROWS;
const Arr = mlx.mlx_array;

pub const ids_slots = 16;
pub const verify_logits_slots = MAX_BATCH_ROWS + 2;
pub const hidden_slots = MAX_BATCH_ROWS + 8;
pub const hidden_all_slots = MAX_BATCH_ROWS + 8;
pub const mtp_stream_slots = 4;
pub const draft_tok_slots = 128;
pub const shortlist_slots = 128;
pub const glue_i32_slots = 128;
pub const glue_i64_slots = 128;
pub const glue_u32_slots = 128;
pub const glue_f32_small_slots = 128;
pub const glue_f32_vocab_slots = 96;
pub const glue_f32_verify_slots = MAX_BATCH_ROWS + 4;
pub const glue_bf16_small_slots = 128;
pub const glue_bf16_slots = MAX_BATCH_ROWS + 4;

const arena_host = plan.arena_host;
pub const ArenaHost = arena_host.ArenaHost;
pub const BorrowMode = arena_host.BorrowMode;

pub const Encode = struct {
    tower: *qwen_vision.QwenVision,
    max_patches: u64,
};

pub const SampleState = qwen4_sample_plan.State;

pub const Plans = struct {
    gpa: std.mem.Allocator,
    alignment: u64 = plan.region.default_alignment,
    guard: u64 = plan.region.test_guard,
    reach: usize,
    joined: usize = 0,
    kv: KVQuantConfig = KVQuantConfig.dense,
    has_mtp: bool = false,
    ids_cap: c_int = 8192,
    logits_rows: c_int = 1,
    wide_rows_cap: c_int = 0,
    narrow: plan.region.Need = .{},
    encode: plan.region.Need = .{},
    region: plan.region.Need = .{},
    region_rows: usize = 0,
    wide_cache: plan.probe.WideCache = .empty,
    sample: SampleState = .{},
    host: ArenaHost = .{},
    glue_guard: ArenaHost.NarrowGuard = .{},
    envelope_key: ?[32]u8 = null,
    envelope_dirty: bool = false,

    // Persistent fixed output & glue owners keeping all live values outside the scratch arena.
    wide_final_fixed: ?Arr = null,
    final_span_logits_fixed: ?Arr = null,
    decode_logits_fixed: [MAX_BATCH_ROWS + 4]?Arr = @splat(null),
    decode_logits_turn: usize = 0,
    verify_logits_fixed: [verify_logits_slots]?Arr = @splat(null),
    verify_logits_turn: usize = 0,
    hidden_fixed: [hidden_slots]?Arr = @splat(null),
    hidden_turn: usize = 0,
    hidden_all_fixed: [hidden_all_slots]?Arr = @splat(null),
    hidden_all_turn: usize = 0,
    wide_hidden_all_fixed: ?Arr = null,
    stream_fixed: [4]?Arr = @splat(null),
    stream_turn: usize = 0,
    verify_joined_fixed: [2]?Arr = @splat(null),
    verify_joined_turn: u1 = 0,
    ids_fixed: [ids_slots]?Arr = @splat(null),
    ids_turn: usize = 0,

    mtp_logits_fixed: [MAX_BATCH_ROWS][2]?Arr = @splat(@splat(null)),
    mtp_logits_turn: [MAX_BATCH_ROWS]u1 = @splat(0),
    mtp_stream_fixed: [MAX_BATCH_ROWS][mtp_stream_slots]?Arr = @splat(@splat(null)),
    mtp_stream_turn: [MAX_BATCH_ROWS]usize = @splat(0),
    mtp_mixed_fixed: [MAX_BATCH_ROWS][4]?Arr = @splat(@splat(null)),
    mtp_mixed_turn: [MAX_BATCH_ROWS]usize = @splat(0),

    draft_tok_fixed: [draft_tok_slots]?Arr = @splat(null),
    draft_tok_turn: usize = 0,
    shortlist_idx_fixed: [shortlist_slots]?Arr = @splat(null),
    shortlist_lp_fixed: [shortlist_slots]?Arr = @splat(null),
    shortlist_turn: usize = 0,

    glue_i32: [glue_i32_slots]?Arr = @splat(null),
    glue_i32_turn: usize = 0,
    glue_i64: [glue_i64_slots]?Arr = @splat(null),
    glue_i64_turn: usize = 0,
    glue_u32: [glue_u32_slots]?Arr = @splat(null),
    glue_u32_turn: usize = 0,
    glue_f32_small: [glue_f32_small_slots]?Arr = @splat(null),
    glue_f32_small_turn: usize = 0,
    glue_f32_vocab: [glue_f32_vocab_slots]?Arr = @splat(null),
    glue_f32_vocab_turn: usize = 0,
    glue_f32_verify: [glue_f32_verify_slots]?Arr = @splat(null),
    glue_f32_verify_turn: usize = 0,
    glue_bf16_small: [glue_bf16_small_slots]?Arr = @splat(null),
    glue_bf16_small_turn: usize = 0,
    glue_bf16: [glue_bf16_slots]?Arr = @splat(null),
    glue_bf16_turn: usize = 0,

    pub fn deinit(p: *Plans) void {
        p.host.deinit();
        p.freeFixedBlocks();
        p.sample.deinit();
        p.wide_cache.deinit(p.gpa);
    }

    fn freeFixedBlocks(p: *Plans) void {
        fixed_ring.freeOne(&p.wide_final_fixed);
        fixed_ring.freeOne(&p.final_span_logits_fixed);
        fixed_ring.freeSlice(&p.decode_logits_fixed);
        fixed_ring.freeSlice(&p.verify_logits_fixed);
        fixed_ring.freeSlice(&p.hidden_fixed);
        fixed_ring.freeSlice(&p.hidden_all_fixed);
        fixed_ring.freeOne(&p.wide_hidden_all_fixed);
        fixed_ring.freeSlice(&p.stream_fixed);
        fixed_ring.freeSlice(&p.verify_joined_fixed);
        fixed_ring.freeSlice(&p.ids_fixed);
        for (&p.mtp_logits_fixed) |*row| fixed_ring.freeSlice(row);
        for (&p.mtp_stream_fixed) |*row| fixed_ring.freeSlice(row);
        for (&p.mtp_mixed_fixed) |*row| fixed_ring.freeSlice(row);
        fixed_ring.freeSlice(&p.draft_tok_fixed);
        fixed_ring.freeSlice(&p.shortlist_idx_fixed);
        fixed_ring.freeSlice(&p.shortlist_lp_fixed);
        fixed_ring.freeSlice(&p.glue_i32);
        fixed_ring.freeSlice(&p.glue_i64);
        fixed_ring.freeSlice(&p.glue_u32);
        fixed_ring.freeSlice(&p.glue_f32_small);
        fixed_ring.freeSlice(&p.glue_f32_vocab);
        fixed_ring.freeSlice(&p.glue_f32_verify);
        fixed_ring.freeSlice(&p.glue_bf16_small);
        fixed_ring.freeSlice(&p.glue_bf16);
    }

    const FixedSnapshot = struct {
        logits_rows: c_int,
        wide_rows_cap: c_int,
        wide_final_fixed: ?Arr,
        final_span_logits_fixed: ?Arr,
        decode_logits_fixed: [MAX_BATCH_ROWS + 4]?Arr,
        decode_logits_turn: usize,
        verify_logits_fixed: [verify_logits_slots]?Arr,
        verify_logits_turn: usize,
        hidden_fixed: [hidden_slots]?Arr,
        hidden_turn: usize,
        hidden_all_fixed: [hidden_all_slots]?Arr,
        hidden_all_turn: usize,
        wide_hidden_all_fixed: ?Arr,
        stream_fixed: [4]?Arr,
        stream_turn: usize,
        verify_joined_fixed: [2]?Arr,
        verify_joined_turn: u1,
        ids_fixed: [ids_slots]?Arr,
        ids_turn: usize,
        mtp_logits_fixed: [MAX_BATCH_ROWS][2]?Arr,
        mtp_logits_turn: [MAX_BATCH_ROWS]u1,
        mtp_stream_fixed: [MAX_BATCH_ROWS][mtp_stream_slots]?Arr,
        mtp_stream_turn: [MAX_BATCH_ROWS]usize,
        mtp_mixed_fixed: [MAX_BATCH_ROWS][4]?Arr,
        mtp_mixed_turn: [MAX_BATCH_ROWS]usize,
        draft_tok_fixed: [draft_tok_slots]?Arr,
        draft_tok_turn: usize,
        shortlist_idx_fixed: [shortlist_slots]?Arr,
        shortlist_lp_fixed: [shortlist_slots]?Arr,
        shortlist_turn: usize,
        glue_i32: [glue_i32_slots]?Arr,
        glue_i32_turn: usize,
        glue_i64: [glue_i64_slots]?Arr,
        glue_i64_turn: usize,
        glue_u32: [glue_u32_slots]?Arr,
        glue_u32_turn: usize,
        glue_f32_small: [glue_f32_small_slots]?Arr,
        glue_f32_small_turn: usize,
        glue_f32_vocab: [glue_f32_vocab_slots]?Arr,
        glue_f32_vocab_turn: usize,
        glue_f32_verify: [glue_f32_verify_slots]?Arr,
        glue_f32_verify_turn: usize,
        glue_bf16_small: [glue_bf16_small_slots]?Arr,
        glue_bf16_small_turn: usize,
        glue_bf16: [glue_bf16_slots]?Arr,
        glue_bf16_turn: usize,
    };

    fn takeFixedSnapshot(p: *Plans) FixedSnapshot {
        const snap: FixedSnapshot = .{
            .logits_rows = p.logits_rows,
            .wide_rows_cap = p.wide_rows_cap,
            .wide_final_fixed = p.wide_final_fixed,
            .final_span_logits_fixed = p.final_span_logits_fixed,
            .decode_logits_fixed = p.decode_logits_fixed,
            .decode_logits_turn = p.decode_logits_turn,
            .verify_logits_fixed = p.verify_logits_fixed,
            .verify_logits_turn = p.verify_logits_turn,
            .hidden_fixed = p.hidden_fixed,
            .hidden_turn = p.hidden_turn,
            .hidden_all_fixed = p.hidden_all_fixed,
            .hidden_all_turn = p.hidden_all_turn,
            .wide_hidden_all_fixed = p.wide_hidden_all_fixed,
            .stream_fixed = p.stream_fixed,
            .stream_turn = p.stream_turn,
            .verify_joined_fixed = p.verify_joined_fixed,
            .verify_joined_turn = p.verify_joined_turn,
            .ids_fixed = p.ids_fixed,
            .ids_turn = p.ids_turn,
            .mtp_logits_fixed = p.mtp_logits_fixed,
            .mtp_logits_turn = p.mtp_logits_turn,
            .mtp_stream_fixed = p.mtp_stream_fixed,
            .mtp_stream_turn = p.mtp_stream_turn,
            .mtp_mixed_fixed = p.mtp_mixed_fixed,
            .mtp_mixed_turn = p.mtp_mixed_turn,
            .draft_tok_fixed = p.draft_tok_fixed,
            .draft_tok_turn = p.draft_tok_turn,
            .shortlist_idx_fixed = p.shortlist_idx_fixed,
            .shortlist_lp_fixed = p.shortlist_lp_fixed,
            .shortlist_turn = p.shortlist_turn,
            .glue_i32 = p.glue_i32,
            .glue_i32_turn = p.glue_i32_turn,
            .glue_i64 = p.glue_i64,
            .glue_i64_turn = p.glue_i64_turn,
            .glue_u32 = p.glue_u32,
            .glue_u32_turn = p.glue_u32_turn,
            .glue_f32_small = p.glue_f32_small,
            .glue_f32_small_turn = p.glue_f32_small_turn,
            .glue_f32_vocab = p.glue_f32_vocab,
            .glue_f32_vocab_turn = p.glue_f32_vocab_turn,
            .glue_f32_verify = p.glue_f32_verify,
            .glue_f32_verify_turn = p.glue_f32_verify_turn,
            .glue_bf16_small = p.glue_bf16_small,
            .glue_bf16_small_turn = p.glue_bf16_small_turn,
            .glue_bf16 = p.glue_bf16,
            .glue_bf16_turn = p.glue_bf16_turn,
        };
        p.wide_final_fixed = null;
        p.final_span_logits_fixed = null;
        p.decode_logits_fixed = @splat(null);
        p.decode_logits_turn = 0;
        p.verify_logits_fixed = @splat(null);
        p.verify_logits_turn = 0;
        p.hidden_fixed = @splat(null);
        p.hidden_turn = 0;
        p.hidden_all_fixed = @splat(null);
        p.hidden_all_turn = 0;
        p.wide_hidden_all_fixed = null;
        p.stream_fixed = @splat(null);
        p.stream_turn = 0;
        p.verify_joined_fixed = @splat(null);
        p.verify_joined_turn = 0;
        p.ids_fixed = @splat(null);
        p.ids_turn = 0;
        p.mtp_logits_fixed = @splat(@splat(null));
        p.mtp_logits_turn = @splat(0);
        p.mtp_stream_fixed = @splat(@splat(null));
        p.mtp_stream_turn = @splat(0);
        p.mtp_mixed_fixed = @splat(@splat(null));
        p.mtp_mixed_turn = @splat(0);
        p.draft_tok_fixed = @splat(null);
        p.draft_tok_turn = 0;
        p.shortlist_idx_fixed = @splat(null);
        p.shortlist_lp_fixed = @splat(null);
        p.shortlist_turn = 0;
        p.glue_i32 = @splat(null);
        p.glue_i32_turn = 0;
        p.glue_i64 = @splat(null);
        p.glue_i64_turn = 0;
        p.glue_u32 = @splat(null);
        p.glue_u32_turn = 0;
        p.glue_f32_small = @splat(null);
        p.glue_f32_small_turn = 0;
        p.glue_f32_vocab = @splat(null);
        p.glue_f32_vocab_turn = 0;
        p.glue_f32_verify = @splat(null);
        p.glue_f32_verify_turn = 0;
        p.glue_bf16_small = @splat(null);
        p.glue_bf16_small_turn = 0;
        p.glue_bf16 = @splat(null);
        p.glue_bf16_turn = 0;
        return snap;
    }

    fn restoreFixedSnapshot(p: *Plans, snap: FixedSnapshot) void {
        p.logits_rows = snap.logits_rows;
        p.wide_rows_cap = snap.wide_rows_cap;
        p.wide_final_fixed = snap.wide_final_fixed;
        p.final_span_logits_fixed = snap.final_span_logits_fixed;
        p.decode_logits_fixed = snap.decode_logits_fixed;
        p.decode_logits_turn = snap.decode_logits_turn;
        p.verify_logits_fixed = snap.verify_logits_fixed;
        p.verify_logits_turn = snap.verify_logits_turn;
        p.hidden_fixed = snap.hidden_fixed;
        p.hidden_turn = snap.hidden_turn;
        p.hidden_all_fixed = snap.hidden_all_fixed;
        p.hidden_all_turn = snap.hidden_all_turn;
        p.wide_hidden_all_fixed = snap.wide_hidden_all_fixed;
        p.stream_fixed = snap.stream_fixed;
        p.stream_turn = snap.stream_turn;
        p.verify_joined_fixed = snap.verify_joined_fixed;
        p.verify_joined_turn = snap.verify_joined_turn;
        p.ids_fixed = snap.ids_fixed;
        p.ids_turn = snap.ids_turn;
        p.mtp_logits_fixed = snap.mtp_logits_fixed;
        p.mtp_logits_turn = snap.mtp_logits_turn;
        p.mtp_stream_fixed = snap.mtp_stream_fixed;
        p.mtp_stream_turn = snap.mtp_stream_turn;
        p.mtp_mixed_fixed = snap.mtp_mixed_fixed;
        p.mtp_mixed_turn = snap.mtp_mixed_turn;
        p.draft_tok_fixed = snap.draft_tok_fixed;
        p.draft_tok_turn = snap.draft_tok_turn;
        p.shortlist_idx_fixed = snap.shortlist_idx_fixed;
        p.shortlist_lp_fixed = snap.shortlist_lp_fixed;
        p.shortlist_turn = snap.shortlist_turn;
        p.glue_i32 = snap.glue_i32;
        p.glue_i32_turn = snap.glue_i32_turn;
        p.glue_i64 = snap.glue_i64;
        p.glue_i64_turn = snap.glue_i64_turn;
        p.glue_u32 = snap.glue_u32;
        p.glue_u32_turn = snap.glue_u32_turn;
        p.glue_f32_small = snap.glue_f32_small;
        p.glue_f32_small_turn = snap.glue_f32_small_turn;
        p.glue_f32_vocab = snap.glue_f32_vocab;
        p.glue_f32_vocab_turn = snap.glue_f32_vocab_turn;
        p.glue_f32_verify = snap.glue_f32_verify;
        p.glue_f32_verify_turn = snap.glue_f32_verify_turn;
        p.glue_bf16_small = snap.glue_bf16_small;
        p.glue_bf16_small_turn = snap.glue_bf16_small_turn;
        p.glue_bf16 = snap.glue_bf16;
        p.glue_bf16_turn = snap.glue_bf16_turn;
    }

    pub fn layout(p: *const Plans) plan.region.Layout {
        return p.layoutWith(p.region);
    }

    pub fn layoutWith(p: *const Plans, wide_need: plan.region.Need) plan.region.Layout {
        return p.host.layoutFor(p.narrow, wide_need.max(p.encode), p.alignment, p.guard);
    }

    pub fn billedArenaBytesWith(p: *const Plans, wide_need: plan.region.Need) u64 {
        return p.host.billedArenaBytes(p.narrow, wide_need.max(p.encode), p.alignment, p.guard);
    }

    pub fn acquireAliasLease(p: *const Plans) !void {
        try p.host.acquireAliasLease();
    }

    pub fn releaseAliasLease(p: *const Plans) !void {
        try p.host.releaseAliasLease();
    }

    pub fn makeLogitsBlocks(p: *Plans, xfm: *Trunk) !void {
        const wide = core.widePhase();
        defer wide.end();
        const vocab: c_int = @intCast(xfm.config.vocab_size);
        const hidden: c_int = @intCast(xfm.config.hidden_size);
        const verify_max: c_int = @intCast(@min(mtp_mod.MAX_DEPTH + 1, 17));
        const wide_rows: c_int = @max(p.wide_rows_cap, @as(c_int, @intCast(p.region_rows)));
        try fixed_ring.ensureCap(&p.wide_final_fixed, wide_rows * hidden, .bfloat16, xfm.s);
        const d_slots: usize = @min(p.decode_logits_fixed.len, @max(@max(p.joined, @as(usize, xfm.config.max_concurrent)) * 2, 16));
        try fixed_ring.ensureSlice(p.decode_logits_fixed[0..d_slots], vocab, .bfloat16, xfm.s);
        if (p.logits_rows > verify_max) {
            try fixed_ring.ensureCap(&p.final_span_logits_fixed, p.logits_rows * vocab, .bfloat16, xfm.s);
        }
        // Ungrouped multi-slot verify (`forwardRowAxisVerify` when `verifyRowsGrouped == false`, e.g. streamed
        // BF16/STQ during `warmupSpecVerify` or live planner ticks) and grouped fallback both hold up to N verify
        // logits banks simultaneously (+2 for double-buffering / in-flight penalty shift).
        const v_slots: usize = if (p.has_mtp)
            @min(verify_logits_slots, @max(@max(p.joined, @as(usize, xfm.config.max_concurrent)), 8) + 2)
        else if (p.joined > 1)
            @min(verify_logits_slots, p.joined + 2)
        else
            2;
        try fixed_ring.ensureSlice(p.verify_logits_fixed[0..v_slots], verify_max * vocab, .bfloat16, xfm.s);
    }

    pub fn makeIdsBlock(p: *Plans, xfm: *Trunk) !void {
        const wide = core.widePhase();
        defer wide.end();
        try fixed_ring.ensureSlice(&p.ids_fixed, p.ids_cap, .int32, xfm.s);
    }

    pub fn makePassFixed(p: *Plans, xfm: *Trunk) !void {
        const wide = core.widePhase();
        defer wide.end();
        const cfg = &xfm.config;
        const s = xfm.s;
        const vocab: c_int = @intCast(cfg.vocab_size);
        const hc_hidden: c_int = @intCast(cfg.hc_count * cfg.hidden_size);
        const verify_max: c_int = @intCast(@min(mtp_mod.MAX_DEPTH + 1, 17));
        const stream_rows: c_int = @max(@as(c_int, 64), verify_max);
        const wide_cap: c_int = @max(p.wide_rows_cap, @max(@as(c_int, @intCast(p.region_rows)), @as(c_int, 64)));

        const h_slots: usize = @min(hidden_slots, @max(@as(usize, cfg.max_concurrent) + @max(p.joined, 1) + 4, 16));
        try fixed_ring.ensureSlice(p.hidden_fixed[0..h_slots], hc_hidden, .bfloat16, s);
        const ha_slots: usize = if (p.has_mtp)
            @min(hidden_all_slots, @max(@as(usize, cfg.max_concurrent) + @max(p.joined, 1) + 4, 16))
        else
            4;
        try fixed_ring.ensureSlice(p.hidden_all_fixed[0..ha_slots], verify_max * hc_hidden, .bfloat16, s);
        try fixed_ring.ensureSlice(&p.stream_fixed, stream_rows * hc_hidden, .bfloat16, s);
        if (p.has_mtp) {
            try fixed_ring.ensureCap(&p.wide_hidden_all_fixed, wide_cap * hc_hidden, .bfloat16, s);
        }
        if (p.joined > 1) {
            const joined_verify_rows: c_int = @max(qwen4_common.JOIN_LMHEAD_MAX_ROWS, verify_max);
            try fixed_ring.ensureSlice(&p.verify_joined_fixed, joined_verify_rows * vocab, .bfloat16, s);
        }
        const small_cap: c_int = @intCast(@max(MAX_BATCH_ROWS * 16, 128));
        try fixed_ring.ensureSlice(&p.glue_u32, small_cap, .uint32, s);
        if (p.has_mtp) {
            const mtp_head_max: c_int = @intCast(@min(mtp_mod.MAX_DEPTH + 2, 18));
            const mtp_rows: usize = @max(@min(@max(p.joined, @as(usize, cfg.max_concurrent)), MAX_BATCH_ROWS), 8);
            for (0..mtp_rows) |ri| {
                try fixed_ring.ensureSlice(&p.mtp_logits_fixed[ri], vocab, .bfloat16, s);
                try fixed_ring.ensureSlice(&p.mtp_stream_fixed[ri], mtp_head_max * hc_hidden, .bfloat16, s);
                try fixed_ring.ensureSlice(&p.mtp_mixed_fixed[ri], @intCast(cfg.hidden_size), .bfloat16, s);
            }
            try fixed_ring.ensureSlice(&p.draft_tok_fixed, @intCast(MAX_BATCH_ROWS), .int32, s);
            const sl_k: c_int = 32;
            try fixed_ring.ensureSlice(&p.shortlist_idx_fixed, sl_k, .uint32, s);
            try fixed_ring.ensureSlice(&p.shortlist_lp_fixed, sl_k, .bfloat16, s);
            try fixed_ring.ensureSlice(&p.glue_i32, small_cap, .int32, s);
            try fixed_ring.ensureSlice(&p.glue_i64, small_cap, .int64, s);
            try fixed_ring.ensureSlice(&p.glue_f32_small, small_cap, .float32, s);
            const f32_rows: usize = @max(@max(p.joined, @as(usize, cfg.max_concurrent)), 1);
            const f32_vocab_slots: usize = @min(glue_f32_vocab_slots, f32_rows * mtp_mod.MAX_DEPTH);
            try fixed_ring.ensureSlice(p.glue_f32_vocab[0..f32_vocab_slots], vocab, .float32, s);
            const f32_v_slots: usize = @min(glue_f32_verify_slots, @max(f32_rows, 2));
            try fixed_ring.ensureSlice(p.glue_f32_verify[0..f32_v_slots], verify_max * vocab, .float32, s);
            try fixed_ring.ensureSlice(&p.glue_bf16_small, small_cap, .bfloat16, s);
            const bf16_slots: usize = @min(glue_bf16_slots, @max(@max(p.joined, @as(usize, cfg.max_concurrent)) + 4, 12));
            try fixed_ring.ensureSlice(p.glue_bf16[0..bf16_slots], mtp_head_max * hc_hidden, .bfloat16, s);
        }
    }
};

/// Active Cooler execution guard on `qwen4`: opens `ArenaHost.beginWide`/`beginNarrow` when not already
/// inside a plan/recording session, automatically unwinding the tail alias lease on abort or `endWide` error.
pub const Exec = struct {
    guard: union(enum) { none, wide: ArenaHost.WideGuard, narrow: ArenaHost.NarrowGuard } = .none,
    plans: ?*Plans = null,
    xfm: ?*Trunk = null,
    gemm_scope: ?@import("sushi_exl3").linear.GemmScope = null,
};

pub fn beginExec(xfm: *Trunk, wide: bool) !Exec {
    const p = xfm.arch_state.qwen4.plans orelse return .{};
    if (plan.session.mode != .off) return .{};
    const gs = try @import("sushi_exl3").linear.GemmScope.begin();
    errdefer gs.end();
    const guard: @FieldType(Exec, "guard") = if (wide) .{ .wide = try p.host.beginWide() } else .{ .narrow = try p.host.beginNarrow() };
    xfm.arch_state.qwen4.exec_caches_owned = true;
    return .{
        .guard = guard,
        .plans = p,
        .xfm = xfm,
        .gemm_scope = gs,
    };
}

fn clearExecCaches(xfm: *Trunk) void {
    xfm.clearQkAngleCache();
    xfm.arch_state.qwen4.qsa_pooled_rope.deinit();
    xfm.arch_state.qwen4.exec_caches_owned = false;
}

pub fn endExec(ex: *Exec) !void {
    if (ex.guard == .none) return;
    if (ex.xfm) |xfm| clearExecCaches(xfm);
    if (ex.gemm_scope) |gs| {
        gs.end();
        ex.gemm_scope = null;
    }
    switch (ex.guard) {
        .none => {},
        .wide => |*g| {
            defer ex.guard = .none;
            try g.finish();
        },
        .narrow => |*g| {
            defer ex.guard = .none;
            try g.finish();
        },
    }
}

pub fn abortExec(ex: *Exec) void {
    if (ex.guard == .none) return;
    if (ex.xfm) |xfm| clearExecCaches(xfm);
    if (ex.gemm_scope) |gs| {
        gs.end();
        ex.gemm_scope = null;
    }
    switch (ex.guard) {
        .none => {},
        .wide => |*g| g.deinit(),
        .narrow => |*g| g.deinit(),
    }
    ex.guard = .none;
}

pub fn idsInput(xfm: *Trunk, ids: []const i32) !?Arr {
    const p = xfm.arch_state.qwen4.plans orelse return null;
    if (ids.len == 0 or ids.len > @as(usize, @intCast(p.ids_cap))) return null;
    try p.makeIdsBlock(xfm);
    const turn = try pickSoleSlice(&p.ids_fixed, &p.ids_turn, xfm.s);
    const blk_arr = p.ids_fixed[turn].?;
    const host = std.mem.bytesAsSlice(i32, try mlx.engine.hostWritable(blk_arr));
    @memcpy(host[0..ids.len], ids);
    var head = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(head);
    try mlx.check(mlx.mlx_slice(&head, blk_arr, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ @intCast(ids.len), 1 }, 2, &[_]c_int{ 1, 1 }, 2, xfm.s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_reshape(&out, head, &[_]c_int{ 1, @intCast(ids.len) }, 2, xfm.s));
    return out;
}

fn pickSoleSlice(blocks: []?Arr, turn_ptr: *usize, s: mlx.mlx_stream) !usize {
    return fixed_ring.pickSoleSlice(blocks, turn_ptr, s) catch |e| switch (e) {
        error.FixedBlocksHeld => error.Qwen4FixedBlocksHeld,
        else => e,
    };
}

/// Copies a live transient tensor into a sole slot of a multi-slot fixed ring bank.
pub fn keepInFixedSlice(blocks: []?Arr, turn_ptr: *usize, arr: *Arr, min_cap: c_int, s: mlx.mlx_stream) !void {
    return fixed_ring.keepSlice(blocks, turn_ptr, arr, min_cap, s) catch |e| switch (e) {
        error.FixedBlocksHeld => error.Qwen4FixedBlocksHeld,
        else => e,
    };
}

/// Copies a live transient tensor into the matching pre-allocated fixed ring owner so it outlives `endNarrow`/`endWide`.
pub fn keepInFixed(blocks: *[2]?Arr, turn_ptr: *u1, arr: *Arr, min_cap: c_int, s: mlx.mlx_stream) !void {
    return fixed_ring.keepPair(blocks, turn_ptr, arr, min_cap, s) catch |e| switch (e) {
        error.FixedBlocksHeld => error.Qwen4FixedBlocksHeld,
        else => e,
    };
}

/// Copies a live transient tensor into a single pre-allocated fixed ring slot so it outlives `endWide`.
pub fn keepInFixedOne(slot: *?Arr, arr: *Arr, min_cap: c_int, s: mlx.mlx_stream) !void {
    return fixed_ring.keepOne(slot, arr, min_cap, s);
}

/// Keeps a generic glue result from `mtp_round.zig` / `qwen4_mtp_batch.zig` inside `Plans` fixed ring banks.
pub fn keepGlue(xfm: *Trunk, arr: *Arr) !void {
    if (arr.ctx == null) return;
    const p = xfm.arch_state.qwen4.plans orelse return;
    if (!mlx.engine.isStream(xfm.s) or !mlx.engine.isOurs(arr.*)) return;
    const dt = mlx.mlx_array_dtype(arr.*);
    const n: c_int = @intCast(mlx.mlx_array_size(arr.*));
    const s = xfm.s;
    const bank: struct { slice: []?Arr, turn: *usize } = switch (dt) {
        .int32 => .{ .slice = &p.glue_i32, .turn = &p.glue_i32_turn },
        .int64 => .{ .slice = &p.glue_i64, .turn = &p.glue_i64_turn },
        .uint32 => .{ .slice = &p.glue_u32, .turn = &p.glue_u32_turn },
        .bfloat16 => blk: {
            if (p.glue_bf16_small[0]) |b| if (n <= mlx.getShape(b)[0]) break :blk .{ .slice = &p.glue_bf16_small, .turn = &p.glue_bf16_small_turn };
            if (p.glue_bf16[0]) |b| if (n <= mlx.getShape(b)[0]) break :blk .{ .slice = &p.glue_bf16, .turn = &p.glue_bf16_turn };
            if (p.decode_logits_fixed[0]) |b| if (n <= mlx.getShape(b)[0]) break :blk .{ .slice = &p.decode_logits_fixed, .turn = &p.decode_logits_turn };
            break :blk .{ .slice = &p.verify_logits_fixed, .turn = &p.verify_logits_turn };
        },
        .float32 => blk: {
            const fsmall_cap: c_int = if (p.glue_f32_small[0]) |b| mlx.getShape(b)[0] else @intCast(@max(MAX_BATCH_ROWS * 16, 128));
            if (n <= fsmall_cap) break :blk .{ .slice = &p.glue_f32_small, .turn = &p.glue_f32_small_turn };
            if (p.glue_f32_vocab[0]) |b| if (n <= mlx.getShape(b)[0]) break :blk .{ .slice = &p.glue_f32_vocab, .turn = &p.glue_f32_vocab_turn };
            break :blk .{ .slice = &p.glue_f32_verify, .turn = &p.glue_f32_verify_turn };
        },
        else => return error.Qwen4GlueUnsupportedDtype,
    };
    try keepInFixedSlice(bank.slice, bank.turn, arr, 1, s);
}

/// Keeps a `Shortlist` emitted by `qwen4DraftShortlist` / `qwen4DraftShortlistsBatched` outside the arena.
pub fn keepShortlist(xfm: *Trunk, sl: *mtp_mod.Shortlist) !void {
    const p = xfm.arch_state.qwen4.plans orelse return;
    const s = xfm.s;
    if (!mlx.engine.isStream(s)) return;
    const n = p.shortlist_idx_fixed.len;
    const first = p.shortlist_turn % n;
    var chosen: ?usize = null;
    const open = core.poolGate() == .open;
    for (0..n) |off| {
        const idx = (first + off) % n;
        const idx_ok = if (p.shortlist_idx_fixed[idx]) |b| (!mlx.engine.isOurs(b) or try mlx.engine.sole(b)) else open;
        const lp_ok = if (p.shortlist_lp_fixed[idx]) |b| (!mlx.engine.isOurs(b) or try mlx.engine.sole(b)) else open;
        if (idx_ok and lp_ok) {
            chosen = idx;
            break;
        }
    }
    const idx_slot = chosen orelse return error.Qwen4FixedBlocksHeld;
    p.shortlist_turn = (idx_slot + 1) % n;
    if (sl.cands.ctx != null and mlx.engine.isOurs(sl.cands)) {
        const cap = if (p.shortlist_idx_fixed[idx_slot]) |b| mlx.getShape(b)[0] else @as(c_int, @intCast(mlx.mlx_array_size(sl.cands)));
        try fixed_ring.keepOne(&p.shortlist_idx_fixed[idx_slot], &sl.cands, cap, s);
    }
    if (sl.exact.ctx != null and mlx.engine.isOurs(sl.exact)) {
        const cap = if (p.shortlist_lp_fixed[idx_slot]) |b| mlx.getShape(b)[0] else @as(c_int, @intCast(mlx.mlx_array_size(sl.exact)));
        try fixed_ring.keepOne(&p.shortlist_lp_fixed[idx_slot], &sl.exact, cap, s);
    }
}

// ── Dry Slot & Probe Harness ───────────────────────────────────────────────────

const DrySlot = struct {
    gpa: std.mem.Allocator,
    cache: KVCache,
    off: usize = 0,
    entries: []SSMCacheEntry,
    ctx: ForwardCtx = undefined,
    head: ?*qwen4_mtp.Qwen4MtpState = null,
    head_live: qwen4_common.Qwen4MtpLive = undefined,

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

    /// Initializes persistent fixed buffers & advances KV/QSA/SSM/PLE metadata to logical depth `n`
    /// inside an isolated dry state pass (`0 MB` Metal memory).
    fn seedAt(sl: *DrySlot, xfm: *Trunk, reach: usize, n: usize) !void {
        try qwen4_store.reserveFor(xfm, &sl.cache, sl.entries, reach, if (sl.head != null) &sl.head_live else null);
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

        for (ml[0..n_layers], 0..) |*lw, li| {
            switch (lw.attn) {
                .full => |*fa| {
                    sl.cache.entries[li].offset = n;
                    if (fa.idx_qk_w.ctx != null and idx_hd > 0) {
                        var e = &sl.entries[li];
                        e.qsa_ratio = qsa_ratio;
                        e.qsa_hist_rows = @intCast(n);
                        if (qsa_keep > 0) try reslice3(e.qsa_key_buf.array, &e.aux_state, qsa_keep, 1, s);
                        e.qsa_key_rows = qsa_keep;
                        if (nb > 0) try reslice3(e.qsa_pooled_buf.array, &e.qsa_pooled, nb, 1, s);
                        e.qsa_pooled_blocks = nb;
                        if (e.qsa_score_buf.array.ctx != null and nb > 0) {
                            try reslice4(e.qsa_score_buf.array, &e.qsa_score_bank, nb, 3, s);
                            e.qsa_score_blocks = nb;
                        }
                    }
                },
                .linear => {
                    if (n > 0) {
                        var e = &sl.entries[li];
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
        if (sl.head) |h| {
            if (n > 0) {
                const hl = @max(n, 1);
                h.seq_offset = hl;
                h.pos_base = 0;
                h.cache.step = hl;
                h.cache.entries[cfg.num_hidden_layers].offset = hl;
                h.entry.qsa_ratio = qsa_ratio;
                h.entry.qsa_hist_rows = @intCast(hl);
                const hq: c_int = @min(@as(c_int, @intCast(hl)), trunk_mod.QSA_RING_ROWS);
                const hnb: c_int = @divTrunc(@as(c_int, @intCast(hl)), qsa_ratio);
                if (hq > 0) try reslice3(h.entry.qsa_key_buf.array, &h.entry.aux_state, hq, 1, s);
                h.entry.qsa_key_rows = hq;
                if (hnb > 0) try reslice3(h.entry.qsa_pooled_buf.array, &h.entry.qsa_pooled, hnb, 1, s);
                h.entry.qsa_pooled_blocks = hnb;
                if (h.entry.qsa_score_buf.array.ctx != null and hnb > 0) {
                    try reslice4(h.entry.qsa_score_buf.array, &h.entry.qsa_score_bank, hnb, 3, s);
                    h.entry.qsa_score_blocks = hnb;
                }
            } else {
                h.seq_offset = 0;
                h.pos_base = 0;
                h.cache.step = 0;
                h.cache.entries[cfg.num_hidden_layers].offset = 0;
            }
        }
    }
};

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
    accepted: u32 = 0,
    has_img: bool = false,
    mtp_project: qwen4_mtp.Qwen4MtpProject = .last_row,
};

pub const Passes = plan.probe.Passes;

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

    var hidden_cap = mlx.mlx_array{ .ctx = null };
    defer if (hidden_cap.ctx != null) {
        _ = mlx.mlx_array_free(hidden_cap);
    };
    var hidden_all_cap = mlx.mlx_array{ .ctx = null };
    defer if (hidden_all_cap.ctx != null) {
        _ = mlx.mlx_array_free(hidden_all_cap);
    };
    var stream_cap = mlx.mlx_array{ .ctx = null };
    defer if (stream_cap.ctx != null) {
        _ = mlx.mlx_array_free(stream_cap);
    };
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
        xfm.arch_state.qwen4.exec_caches_owned = true;
        defer clearExecCaches(xfm);

        for (0..n_slots) |i| {
            slots[i] = try DrySlot.init(xfm, gpa, p.kv, p.has_mtp);
            made_slots += 1;
            try slots[i].seedAt(xfm, p.reach, probe.n);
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
        if (!probe.skip_lm_head and probe.kind == .wide) {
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

    var rec = plan.Recorder.begin(gpa);
    defer rec.deinit();
    {
        try core.beginRecording(.{ .dry = .{ .driver = driver, .fill = fill } }, &rec);
        defer core.endRecording() catch {};
        xfm.arch_state.qwen4.exec_caches_owned = true;
        defer clearExecCaches(xfm);
        const gs = try @import("sushi_exl3").linear.GemmScope.begin();
        defer gs.end();

        switch (probe.kind) {
            .decode, .verify, .wide => {
                defer {
                    if (hidden_cap.ctx != null) {
                        _ = mlx.mlx_array_free(hidden_cap);
                        hidden_cap = .{ .ctx = null };
                    }
                    if (hidden_all_cap.ctx != null) {
                        _ = mlx.mlx_array_free(hidden_all_cap);
                        hidden_all_cap = .{ .ctx = null };
                    }
                    if (stream_cap.ctx != null) {
                        _ = mlx.mlx_array_free(stream_cap);
                        stream_cap = .{ .ctx = null };
                    }
                }
                const ctx = &slots[0].ctx;
                ctx.capture_ssm_seq = (probe.kind == .verify);
                ctx.skip_lm_head = probe.skip_lm_head;
                defer {
                    ctx.capture_ssm_seq = false;
                    ctx.skip_lm_head = false;
                }
                if (probe.capture_hidden) ctx.capture_hidden = &hidden_cap;
                if (probe.capture_hidden_all) ctx.capture_hidden_all = &hidden_all_cap;
                if (probe.capture_stream) ctx.arch_ctx.qwen4.capture_stream_all = &stream_cap;
                if (probe.has_img and vision_emb.ctx != null) ctx.vision_embeddings = vision_emb;
                defer {
                    ctx.capture_hidden = null;
                    ctx.capture_hidden_all = null;
                    ctx.arch_ctx.qwen4.capture_stream_all = null;
                    ctx.vision_embeddings = null;
                }
                const lg = try qwen4_forward.forwardQwen4With(xfm, ctx, tok_ids_arr);
                _ = mlx.mlx_array_free(lg);
            },
            .rollback => {
                for (slots[0].entries) |*e| {
                    if (ssm_cache.ssmHasSpecCapture(e)) {
                        try ssm_cache.ssmRollbackFromCapture(e, probe.accepted, @intCast(probe.rows), s);
                    }
                }
            },
            .mtp_head => {
                const out = try qwen4_mtp.qwen4MtpForwardOn(xfm, slots[0].head.?, mtp_stream_in, tok_ids_arr, @intCast(slots[0].head.?.pos_base + @as(c_int, @intCast(slots[0].head.?.seq_offset))), null, probe.mtp_project);
                if (out.logits.ctx != null) _ = mlx.mlx_array_free(out.logits);
                if (out.stream.ctx != null) _ = mlx.mlx_array_free(out.stream);
                if (out.mixed.ctx != null) _ = mlx.mlx_array_free(out.mixed);
            },
            .mtp_history => {
                const out = try qwen4_mtp.qwen4MtpForwardOn(xfm, slots[0].head.?, mtp_stream_in, tok_ids_arr, @intCast(slots[0].head.?.pos_base + @as(c_int, @intCast(slots[0].head.?.seq_offset))), null, .none);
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
                const lgs = try qwen4_forward.forwardQwen4DecodeRows(xfm, toks[0..n_slots], ctxs[0..n_slots], &h_out);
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
                const lgs = try qwen4_forward.forwardMoeBatchedDecode(xfm, toks[0..n_slots], ctxs[0..n_slots], offs[0..n_slots], if (p.has_mtp) &h_out else null);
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
                    const sd = try sampler.shortlistDraw(sl, sp, s);
                    _ = mlx.mlx_array_free(sd);
                    const sprop = try sampler.shortlistProposal(sl, sp, s);
                    _ = mlx.mlx_array_free(sprop.id);
                    _ = mlx.mlx_array_free(sprop.q);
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
    return rec.end() catch |e| {
        if (e == error.PlanEscape) {
            const at = rec.escape.?;
            log.err("[qwen4-plan] PlanEscape in {t} rows={d} n={d} at ordinal {d} ({d} B)\n", .{ probe.kind, probe.rows, probe.n, at, rec.asks.items[at].bytes });
        }
        return e;
    };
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

fn measureProbe(xfm: *Trunk, p: *Plans, target: *plan.region.Need, probe: Probe) !void {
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
        try @import("qwen4_qsa.zig").makeSelectAhead(s, kb);
    }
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
    try warmMlpRows(cfg, &.{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, mtp_mod.MAX_DEPTH + 1, mtp_mod.MAX_DEPTH + 2, j_cap, vr_cap * j_cap, vr_cap * 2 });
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
        const scope = mlx.engine.enter(xfm.s);
        defer scope.end();
        try qsa_attn.settleQsaAttnWidth(xfm.s, cfg, kv);
        if (xfm.arch_state.qwen4.mtp != null) try qsa_attn.settleQsaAttnWidth(xfm.s, cfg, qwen4_common.qwen4MtpHeadKvConfig(kv));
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

    // 2. Spec verify blocks, rollback replay, MTP head, draft select, and glue ops.
    if (p.has_mtp) {
        const deep = reach -| 1;
        const v_max: usize = @min(mtp_mod.MAX_DEPTH + 1, reach);
        if (v_max >= 2) {
            for ([_]usize{ 2, v_max }) |vr| {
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

    // 3. Grouped decode and grouped verify rows.
    if (p.joined > 1) {
        const deep = reach -| 1;
        for ([_]usize{ 2, p.joined }, 0..) |bn, bi| {
            if (bi > 0 and bn == 2) continue;
            try measureProbe(xfm, p, &p.narrow, .{ .kind = .decode_rows, .rows = 1, .batch_n = bn, .n = deep });
            probes += 1;
            if (p.has_mtp) {
                const v_row_cap: usize = @min(mtp_mod.MAX_DEPTH + 1, reach);
                try measureProbe(xfm, p, &p.narrow, .{ .kind = .verify_rows, .rows = v_row_cap, .batch_n = bn, .n = deep -| v_row_cap });
                try measureProbe(xfm, p, &p.narrow, .{ .kind = .mtp_batch, .rows = 1, .batch_n = bn, .n = deep, .mtp_project = .mixed_last_row });
                try measureProbe(xfm, p, &p.narrow, .{ .kind = .mtp_batch, .rows = 1, .batch_n = bn, .n = deep, .mtp_project = .last_row });
                probes += 3;
            }
        }
        if (p.has_mtp) {
            const v_row_cap: usize = @min(mtp_mod.MAX_DEPTH + 1, reach);
            // Joined lm_head (`row.seq <= 6` and `total <= 16`) and narrow `rows == 2` / `rows == 4` joined verify
            // (covering `CAP == 2` GDN nocap fold and 16-row joined projections) are not all reached at `v_row_cap == 9`.
            const join_rows: usize = @min(6, v_row_cap);
            if (join_rows >= 2 and join_rows < v_row_cap) {
                try measureProbe(xfm, p, &p.narrow, .{ .kind = .verify_rows, .rows = join_rows, .batch_n = 2, .n = deep -| join_rows });
                probes += 1;
            }
            if (v_row_cap >= 4 and p.joined >= 4) {
                try measureProbe(xfm, p, &p.narrow, .{ .kind = .verify_rows, .rows = 4, .batch_n = 4, .n = deep -| 4 });
                probes += 1;
            }
            const fold_bn: usize = @min(p.joined, 8);
            if (v_row_cap > 2 and fold_bn >= 2) {
                try measureProbe(xfm, p, &p.narrow, .{ .kind = .verify_rows, .rows = 2, .batch_n = fold_bn, .n = deep -| 2 });
                probes += 1;
            }
        }
    } else {
        const deep = reach -| 1;
        if (@import("qwen4_sched.zig").batches(cfg)) {
            const batch_n: usize = @min(@max(@as(usize, cfg.max_concurrent), 2), MAX_BATCH_ROWS);
            try measureProbe(xfm, p, &p.narrow, .{ .kind = .decode_padded, .rows = 1, .batch_n = batch_n, .n = deep });
            probes += 1;
        }
        if (p.has_mtp) {
            try measureProbe(xfm, p, &p.narrow, .{ .kind = .mtp_batch, .rows = 1, .batch_n = 3, .n = deep, .mtp_project = .mixed_last_row });
            try measureProbe(xfm, p, &p.narrow, .{ .kind = .mtp_batch, .rows = 1, .batch_n = 3, .n = deep, .mtp_project = .last_row });
            probes += 2;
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

/// Deduplicated wide prefill probe widths covering `r_use`, `span_lm`, odd tail `r_use - 1`,
/// `no_cadence`, plus pre-threshold widths (`MIN_M - 1` / `fp8_min_m - 1`) where NAX INT8
/// producer fusion or FP8 weight-dequant avoidance drops out and scratch can be non-monotonic.
pub fn wideProbeWidths(
    r_use: usize,
    span_lm: usize,
    no_cadence: usize,
    nax_avail: bool,
    affine_on: bool,
    fp8_block_on: bool,
    mxfp8_on: bool,
    buf: *[7]usize,
) []const usize {
    var pre_buf: [3]usize = undefined;
    const pre = preThresholdWidths(r_use, nax_avail, affine_on, fp8_block_on, mxfp8_on, &pre_buf);
    const base = [_]usize{ r_use, span_lm, r_use -| 1, no_cadence };
    var len: usize = 0;
    for (base) |r| {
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
    for (pre) |r| {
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
    };
}

fn wideProbeWidthsFor(xfm: *const Trunk, rows: usize, reach: usize, buf: *[7]usize) []const usize {
    const ctx = wideProbeContext(xfm, rows, reach);
    return wideProbeWidths(ctx.r_use, ctx.span_lm, ctx.no_cadence, ctx.nax_avail, ctx.affine_on, ctx.fp8_block_on, ctx.mxfp8_on, buf);
}

fn warmWideMlpRows(xfm: *Trunk, rows: usize, reach: usize) !void {
    if (rows == 0 or reach == 0) return;
    const cfg = &xfm.config;
    var widths_buf: [7]usize = undefined;
    const widths = wideProbeWidthsFor(xfm, rows, reach, &widths_buf);
    const wide = core.widePhase();
    defer wide.end();
    const scope = mlx.engine.enter(xfm.s);
    defer scope.end();
    try warmMlpRows(cfg, widths);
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
    const no_cadence = ctx.no_cadence;
    var widths_buf: [7]usize = undefined;
    const widths = wideProbeWidths(ctx.r_use, ctx.span_lm, ctx.no_cadence, ctx.nax_avail, ctx.affine_on, ctx.fp8_block_on, ctx.mxfp8_on, &widths_buf);
    try warmWideMlpRows(xfm, rows, p.reach);
    var most: plan.region.Need = .{};
    for (widths) |r| {
        try measureProbe(xfm, p, &most, .{ .kind = .wide, .rows = r, .n = p.reach -| r, .skip_lm_head = true, .capture_hidden = p.has_mtp, .capture_hidden_all = p.has_mtp });
        try measureProbe(xfm, p, &most, .{ .kind = .wide, .rows = r, .n = 0, .skip_lm_head = true, .capture_hidden = p.has_mtp, .capture_hidden_all = p.has_mtp });
    }
    // Final prompt span (`SSM_SNAPSHOT_BACKOFF + 1` or `cooler_warm.narrow_max`) runs with lm_head enabled.
    const lm_spans = [_]usize{ span_lm, no_cadence };
    for (lm_spans, 0..) |sr, idx| {
        if (sr == 0) continue;
        if (idx > 0 and sr == lm_spans[0]) continue;
        try measureProbe(xfm, p, &most, .{ .kind = .wide, .rows = sr, .n = p.reach -| sr, .skip_lm_head = false, .capture_hidden = p.has_mtp, .capture_hidden_all = p.has_mtp });
        try measureProbe(xfm, p, &most, .{ .kind = .wide, .rows = sr, .n = 0, .skip_lm_head = false, .capture_hidden = p.has_mtp, .capture_hidden_all = p.has_mtp });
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
    if (cfg.indexer_budget > 0) {
        const qsa_ceilings = [_]usize{
            @as(usize, @intCast(qwen4_qsa_gather.QSA_GATHER_MIN_KV_DEFAULT)),
            @as(usize, @intCast(qwen4_qsa_gather.QSA_GATHER_MIN_KV_NAX)),
            @as(usize, @intCast(@import("qwen4_qsa_attn.zig").QSA_DENSE_REBUILD_MAX_KV)),
        };
        var seen_mask_n: [3]usize = .{ 0, 0, 0 };
        var seen_mask_count: usize = 0;
        for (qsa_ceilings) |cap| {
            const eff = @min(p.reach, cap);
            if (eff <= r_use) continue;
            const n_mask = eff -| r_use;
            if (n_mask == 0 or n_mask == p.reach -| r_use) continue;
            var dup = false;
            for (seen_mask_n[0..seen_mask_count]) |prev| if (prev == n_mask) {
                dup = true;
                break;
            };
            if (dup) continue;
            seen_mask_n[seen_mask_count] = n_mask;
            seen_mask_count += 1;
            try measureProbe(xfm, p, &most, .{ .kind = .wide, .rows = r_use, .n = n_mask, .skip_lm_head = true, .capture_hidden = p.has_mtp, .capture_hidden_all = p.has_mtp });
            if (p.has_mtp) try measureProbe(xfm, p, &most, .{ .kind = .mtp_history, .rows = r_use, .n = n_mask });
        }
    }
    if (cfg.qwen_vision and cfg.image_token_id != 0 and p.reach >= r_use and r_use > 4) {
        try measureProbe(xfm, p, &most, .{ .kind = .wide, .rows = r_use, .n = p.reach -| r_use, .has_img = true, .skip_lm_head = true, .capture_hidden = p.has_mtp, .capture_hidden_all = p.has_mtp });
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

pub const envelope_arch = "qwen4";

/// Exact inputs steering Qwen4's static-bill plan envelopes.
pub const EnvelopeKeyInput = struct {
    manifest_key: manifest.Key,
    reach: usize,
    joined: usize,
    kv: KVQuantConfig,
    mtp_head_kv: KVQuantConfig = KVQuantConfig.dense,
    has_mtp: bool = false,
    max_concurrent: u32 = 1,
    sched_batches: bool = false,
    has_vision: bool = false,
    has_encode: bool = false,
    vision_quantized: bool = false,
    vision_bf16: bool = false,
    max_patches: u64 = 0,
    vision_depth: u32 = 0,
    vision_hidden: u32 = 0,
    vision_heads: u32 = 0,
    vision_inter: u32 = 0,
    vision_merge: u32 = 0,
    vision_out_hidden: u32 = 0,
    vision_attn_rows: u32 = 0,
    vision_feat: u64 = 0,
    vision_eval_per_block: bool = true,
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
    streamed: bool = false,
    resident: bool = true,
    slots_per_layer: u16 = 0,
    drop_n: u16 = 0,
    stream_f32: bool = false,
    decode_async_ladder: u32 = 0,
    qsa_gather_flags: u8 = 0,
    qsa_nax_enabled: bool = true,
    int8_nax_flags: u8 = 0,
    qsa_score_sheet_budget: u64 = 0,
    num_experts_per_tok: u32 = 0,
    partial_rotary_bits: u32 = 0,
    layer_types_hash: [16]u8 = @splat('0'),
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
    var d: manifest.Digest = .{};
    d.add("plan envelope arch", envelope_arch);
    d.addInt("plan envelope version", manifest.envelope_version);
    d.add("manifest scope", &in.manifest_key.scope);
    d.add("manifest build", &in.manifest_key.build);
    d.addInt("reach", in.reach);
    d.addInt("joined", if (in.joined > 1) @min(in.joined, MAX_BATCH_ROWS) else 0);
    d.addInt("kv scheme", @intFromEnum(in.kv.scheme));
    d.addInt("kv bits", in.kv.bits);
    d.addInt("kv group", in.kv.group_size);
    d.addInt("mtp kv scheme", @intFromEnum(in.mtp_head_kv.scheme));
    d.addInt("mtp kv bits", in.mtp_head_kv.bits);
    d.addInt("mtp kv group", in.mtp_head_kv.group_size);
    d.addInt("has mtp", @intFromBool(in.has_mtp));
    d.addInt("mtp max depth", mtp_mod.MAX_DEPTH);
    d.addInt("max concurrent", in.max_concurrent);
    d.addInt("sched batches", @intFromBool(in.sched_batches));
    d.addInt("has vision", @intFromBool(in.has_vision));
    d.addInt("has encode", @intFromBool(in.has_encode));
    d.addInt("vision quantized", @intFromBool(in.vision_quantized));
    d.addInt("vision bf16", @intFromBool(in.vision_bf16));
    d.addInt("max patches", in.max_patches);
    d.addInt("vision depth", in.vision_depth);
    d.addInt("vision hidden", in.vision_hidden);
    d.addInt("vision heads", in.vision_heads);
    d.addInt("vision inter", in.vision_inter);
    d.addInt("vision merge", in.vision_merge);
    d.addInt("vision out", in.vision_out_hidden);
    d.addInt("vision attn rows", in.vision_attn_rows);
    d.addInt("vision feat", in.vision_feat);
    d.addInt("vision eval per block", @intFromBool(in.vision_eval_per_block));
    d.addInt("has suppress", @intFromBool(in.has_suppress));
    d.addInt("alignment", in.alignment);
    d.addInt("guard", in.guard);
    d.addInt("ids cap", @intCast(@max(in.ids_cap, 0)));
    d.addInt("logits rows", @intCast(@max(in.logits_rows, 0)));
    d.addInt("gdn state dtype", in.gdn_state_dtype);
    d.addInt("gdn gate dtype", in.gdn_gate_dtype);
    d.addInt("yarn active", @intFromBool(in.yarn_active));
    d.addInt("indexer ratio", in.indexer_compress_ratio);
    d.addInt("indexer heads", in.indexer_n_heads);
    d.addInt("indexer hd", in.indexer_head_dim);
    d.addInt("hc count", in.hc_count);
    d.addInt("hc lowrank", in.hc_lowrank);
    d.addInt("ple dim", in.ple_embed_dim);
    d.addInt("ple layer", @as(u32, @bitCast(in.ple_layer_idx)));
    d.addInt("inter", in.intermediate_size);
    d.addInt("shared inter", in.shared_expert_intermediate_size);
    d.addInt("kv heads", in.num_key_value_heads);
    d.addInt("head dim", in.head_dim);
    d.addInt("lin kh", in.linear_num_key_heads);
    d.addInt("lin vh", in.linear_num_value_heads);
    d.addInt("lin kd", in.linear_key_head_dim);
    d.addInt("lin vd", in.linear_value_head_dim);
    d.addInt("lin conv", in.linear_conv_kernel_dim);
    d.addInt("kda sigmoid", @intFromBool(in.kda_sigmoid_out_gate));
    d.addInt("ngram size", in.ngram_size);
    d.addInt("ple conv", in.ple_conv_kernel);
    d.addInt("image id", in.image_token_id);
    d.addInt("streamed", @intFromBool(in.streamed));
    d.addInt("resident", @intFromBool(in.resident));
    d.addInt("slots per layer", in.slots_per_layer);
    d.addInt("drop n", in.drop_n);
    d.addInt("stream f32", @intFromBool(in.stream_f32));
    d.addInt("decode ladder", in.decode_async_ladder);
    d.addInt("qsa gather flags", in.qsa_gather_flags);
    d.addInt("qsa nax", @intFromBool(in.qsa_nax_enabled));
    d.addInt("int8 nax flags", in.int8_nax_flags);
    d.addInt("qsa score sheet", in.qsa_score_sheet_budget);
    d.addInt("top k", in.num_experts_per_tok);
    d.addInt("partial rotary", in.partial_rotary_bits);
    d.add("layer types", &in.layer_types_hash);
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
    const cfg = &xfm.config;
    const has_mtp = xfm.arch_state.qwen4.mtp != null;
    const final_span: usize = @max(
        @as(usize, prefill_plan.final_span_rows),
        @as(usize, @import("../sampler_draw.zig").max_rows) * 2 + 1,
    );
    return envelopeKey(.{
        .manifest_key = manifest_key,
        .reach = reach,
        .joined = joined,
        .kv = kv,
        .mtp_head_kv = if (has_mtp) qwen4_common.qwen4MtpHeadKvConfig(kv) else KVQuantConfig.dense,
        .has_mtp = has_mtp,
        .max_concurrent = cfg.max_concurrent,
        .sched_batches = @import("qwen4_sched.zig").batches(cfg),
        .has_vision = cfg.qwen_vision,
        .has_encode = tower != null,
        .vision_quantized = if (tower) |t| (t.merger_fc1_q != null) else false,
        .vision_bf16 = @import("../vision_common.zig").vision_bf16,
        .max_patches = max_patches,
        .vision_depth = if (tower) |t| t.depth else 0,
        .vision_hidden = if (tower) |t| t.hidden else 0,
        .vision_heads = if (tower) |t| t.heads else 0,
        .vision_inter = if (tower) |t| t.intermediate else 0,
        .vision_merge = if (tower) |t| t.merge else 0,
        .vision_out_hidden = if (tower) |t| t.out_hidden else 0,
        .vision_attn_rows = if (tower) |t| t.attn_rows else 0,
        .vision_feat = if (tower) |t| @intCast(mlx.getShape(t.patch_w)[1]) else 0,
        .vision_eval_per_block = if (tower) |t| t.eval_per_block else true,
        .has_suppress = has_suppress,
        .ids_cap = @intCast(@max(prefill_plan.widestPrefillWidth(cfg), 8192)),
        .logits_rows = @intCast(@max(if (has_mtp) mtp_mod.MAX_DEPTH + 1 else 1, @max(joined, final_span))),
        .gdn_state_dtype = @bitCast(@intFromEnum(cfg.gdnStateDtype())),
        .gdn_gate_dtype = @bitCast(@intFromEnum(cfg.gdnGateDtype())),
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
        .streamed = cfg.expert_streaming,
        .resident = if (xfm.expert_stream) |e| e.plan.resident else true,
        .slots_per_layer = if (xfm.expert_stream) |e| e.plan.slots_per_layer else 0,
        .drop_n = if (xfm.expert_stream) |e| e.geometry.drop_n else 0,
        .stream_f32 = xfm.arch_state.qwen4.stream_f32 or trunk_mod.diagEnvOn("QWEN4_STREAM_F32"),
        .decode_async_ladder = xfm.arch_state.qwen4.decode_async_ladder,
        .qsa_gather_flags = @as(u8, @intFromBool(qwen4_qsa_gather.qsaBatchedGatherOn(1))) |
            (@as(u8, @intFromBool(qwen4_qsa_gather.qsaBatchedGatherOn(2))) << 1),
        .qsa_nax_enabled = qwen4_qsa_gather.qsaNaxEnabled(),
        .int8_nax_flags = int8NaxFlags(),
        .qsa_score_sheet_budget = @import("qwen4_qsa_attn.zig").qsaScoreSheetBudget(),
        .num_experts_per_tok = cfg.num_experts_per_tok,
        .partial_rotary_bits = @bitCast(cfg.partial_rotary_factor),
        .layer_types_hash = layerTypesHash(xfm),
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
        const scope = mlx.engine.enter(xfm.s);
        defer scope.end();
        try qsa_attn.settleQsaAttnWidth(xfm.s, cfg, kv);
        if (xfm.arch_state.qwen4.mtp != null) try qsa_attn.settleQsaAttnWidth(xfm.s, cfg, qwen4_common.qwen4MtpHeadKvConfig(kv));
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

    const narrow_layout = plan.region.withNarrowHeadroom(p.narrow, p.alignment);
    const ms = (@import("../load_clock.zig").now() - t0) / std.time.ns_per_ms;
    log.info("[qwen4-plan] loaded cached envelope ({d} KB scratch, {d} KB host ring, {d} wide widths) in {d} ms; skipped dry probes\n", .{
        narrow_layout.scratch >> 10,
        narrow_layout.host >> 10,
        env.wide.len,
        ms,
    });
    return p;
}

/// Persists `p`'s narrow, encode, and wide_cache envelopes beside the active manifest.
pub fn saveEnvelope(p: *Plans) void {
    cooler_pipelines.saveCachedEnvelope(p.gpa, envelope_arch, p.envelope_key, p.narrow, p.encode, &p.wide_cache, &.{}, &p.envelope_dirty);
}

test "qwen4 plan: envelopeKey invalidates on every key input mutation" {
    const t = std.testing;
    const base: EnvelopeKeyInput = .{
        .manifest_key = .{ .scope = @splat('q'), .build = @splat('1') },
        .reach = 32768,
        .joined = 4,
        .kv = KVQuantConfig.engine_default,
        .mtp_head_kv = KVQuantConfig.engine_default,
        .has_mtp = true,
        .max_concurrent = 4,
        .sched_batches = true,
        .has_vision = true,
        .has_encode = true,
        .max_patches = 4096,
        .vision_depth = 27,
        .vision_hidden = 1152,
        .vision_heads = 16,
        .vision_inter = 4304,
        .vision_merge = 2,
        .vision_out_hidden = 2048,
        .vision_attn_rows = 2048,
        .vision_feat = 1176,
        .has_suppress = true,
        .gdn_state_dtype = 1,
        .gdn_gate_dtype = 1,
        .yarn_active = false,
        .slots_per_layer = 32,
    };
    const k0 = envelopeKey(base);
    try t.expectEqualSlices(u8, &k0, &envelopeKey(base));

    var m_reach = base;
    m_reach.reach = 65536;
    try t.expect(!std.mem.eql(u8, &k0, &envelopeKey(m_reach)));

    var m_joined = base;
    m_joined.joined = 8;
    try t.expect(!std.mem.eql(u8, &k0, &envelopeKey(m_joined)));

    var m_kv = base;
    m_kv.kv = KVQuantConfig.dense;
    try t.expect(!std.mem.eql(u8, &k0, &envelopeKey(m_kv)));

    var m_mtp_kv = base;
    m_mtp_kv.mtp_head_kv = KVQuantConfig.dense;
    try t.expect(!std.mem.eql(u8, &k0, &envelopeKey(m_mtp_kv)));

    var m_mtp = base;
    m_mtp.has_mtp = false;
    try t.expect(!std.mem.eql(u8, &k0, &envelopeKey(m_mtp)));

    var m_enc = base;
    m_enc.has_encode = false;
    try t.expect(!std.mem.eql(u8, &k0, &envelopeKey(m_enc)));

    var m_patches = base;
    m_patches.max_patches = 8192;
    try t.expect(!std.mem.eql(u8, &k0, &envelopeKey(m_patches)));

    var m_gdn = base;
    m_gdn.gdn_state_dtype = 2;
    try t.expect(!std.mem.eql(u8, &k0, &envelopeKey(m_gdn)));

    var m_yarn = base;
    m_yarn.yarn_active = true;
    try t.expect(!std.mem.eql(u8, &k0, &envelopeKey(m_yarn)));

    var m_sup = base;
    m_sup.has_suppress = false;
    try t.expect(!std.mem.eql(u8, &k0, &envelopeKey(m_sup)));

    var m_manifest = base;
    m_manifest.manifest_key.build = @splat('2');
    try t.expect(!std.mem.eql(u8, &k0, &envelopeKey(m_manifest)));

    var m_vq = base;
    m_vq.vision_quantized = !base.vision_quantized;
    try t.expect(!std.mem.eql(u8, &k0, &envelopeKey(m_vq)));

    var m_vbf = base;
    m_vbf.vision_bf16 = !base.vision_bf16;
    try t.expect(!std.mem.eql(u8, &k0, &envelopeKey(m_vbf)));

    var m_nax = base;
    m_nax.qsa_nax_enabled = !base.qsa_nax_enabled;
    try t.expect(!std.mem.eql(u8, &k0, &envelopeKey(m_nax)));

    var m_i8 = base;
    m_i8.int8_nax_flags = base.int8_nax_flags ^ 0x3;
    try t.expect(!std.mem.eql(u8, &k0, &envelopeKey(m_i8)));

    var m_sheet = base;
    m_sheet.qsa_score_sheet_budget = 512 << 20;
    try t.expect(!std.mem.eql(u8, &k0, &envelopeKey(m_sheet)));

    var m_topk = base;
    m_topk.num_experts_per_tok = 8;
    try t.expect(!std.mem.eql(u8, &k0, &envelopeKey(m_topk)));
}

test "qwen4 plan: wideProbeWidths covers pre-threshold INT8 NAX cliffs and int8NaxFlags tracks reference_route" {
    const t = std.testing;
    const affine_int8 = @import("../affine_int8_nax.zig");
    const fp8_int8 = @import("../fp8_int8_nax.zig");
    const fp8_block = @import("../fp8_block.zig");

    var buf: [7]usize = undefined;
    // NAX + affine active at r_use=300: must include pre-threshold width MIN_M-1 (255) where
    // producer->int8 fusion drops out and BF16 intermediates remain live.
    const w_aff = wideProbeWidths(300, 17, 31, true, true, false, false, &buf);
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

    // Non-NAX or r_use below threshold must not emit extra pre-threshold probes.
    const w_nonax = wideProbeWidths(512, 17, 31, false, true, true, true, &buf);
    try t.expectEqualSlices(usize, &.{ 512, 17, 511, 31 }, w_nonax);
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
