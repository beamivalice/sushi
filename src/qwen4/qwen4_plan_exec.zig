//! Qwen4 ("D97 Everywhere", Option A) static-bill arena plan state, fixed-ring owners,
//! and execution guards (`beginExec` / `endExec` / `abortExec` / `keep*`).
//!
//! Pure leaf below `qwen4_forward`, `qwen4_mtp`, `qwen4_sample_plan`, `qwen4_encode_plan`,
//! and `qwen4_plan` so forward/MTP/sample/encode paths never import `qwen4_plan.zig`.
const std = @import("std");
const mlx = @import("../mlx.zig");
const core = @import("../tensor/core.zig");
const plan = @import("../tensor/plan/plan_api.zig");
const plan_host = @import("../tensor/plan/plan_host.zig");
const fixed_ring = plan_host.fixed_ring;
const kv_quant = @import("../kv_quant.zig");
const mtp_mod = @import("../mtp.zig");
const trunk_mod = @import("../trunk.zig");
const qwen4_common = @import("qwen4_common.zig");
const qwen4_state = @import("qwen4_state.zig");

const Trunk = trunk_mod.Trunk;
const KVQuantConfig = kv_quant.KVQuantConfig;
const MAX_BATCH_ROWS = trunk_mod.MAX_BATCH_ROWS;
const Arr = mlx.mlx_array;

/// Maximum concurrent request slots in MTP/verify-only fixed rings when decoupling them from the
/// 64-row joined decode/verify ceiling; explicit `max_concurrent > 16` still scales per-slot rings to match.
pub const max_mtp_joined_slots: usize = 16;

pub const ids_slots = 16;
pub const verify_logits_slots = MAX_BATCH_ROWS + 2;
pub const hidden_slots = 2 * MAX_BATCH_ROWS + 4;
pub const hidden_all_slots = MAX_BATCH_ROWS + max_mtp_joined_slots + 4;
pub const capture_layers_slots = 8;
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

const arena_host = plan_host.arena_host;
pub const ArenaHost = arena_host.ArenaHost;
pub const BorrowMode = arena_host.BorrowMode;
pub const SampleState = plan_host.sample_arena.State;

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
    wide_hidden_all_fixed: [2]?Arr = @splat(null),
    wide_hidden_all_turn: u1 = 0,
    capture_layers_fixed: [capture_layers_slots]?Arr = @splat(null),
    capture_layers_turn: usize = 0,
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

    pub fn freeFixedBlocks(p: *Plans) void {
        fixed_ring.freeOne(&p.wide_final_fixed);
        fixed_ring.freeOne(&p.final_span_logits_fixed);
        fixed_ring.freeSlice(&p.decode_logits_fixed);
        fixed_ring.freeSlice(&p.verify_logits_fixed);
        fixed_ring.freeSlice(&p.hidden_fixed);
        fixed_ring.freeSlice(&p.hidden_all_fixed);
        fixed_ring.freeSlice(&p.wide_hidden_all_fixed);
        fixed_ring.freeSlice(&p.capture_layers_fixed);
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

    pub const FixedSnapshot = struct {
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
        wide_hidden_all_fixed: [2]?Arr,
        wide_hidden_all_turn: u1,
        capture_layers_fixed: [capture_layers_slots]?Arr,
        capture_layers_turn: usize,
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

    pub fn takeFixedSnapshot(p: *Plans) FixedSnapshot {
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
            .wide_hidden_all_turn = p.wide_hidden_all_turn,
            .capture_layers_fixed = p.capture_layers_fixed,
            .capture_layers_turn = p.capture_layers_turn,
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
        p.wide_hidden_all_fixed = @splat(null);
        p.wide_hidden_all_turn = 0;
        p.capture_layers_fixed = @splat(null);
        p.capture_layers_turn = 0;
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

    pub fn restoreFixedSnapshot(p: *Plans, snap: FixedSnapshot) void {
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
        p.wide_hidden_all_turn = snap.wide_hidden_all_turn;
        p.capture_layers_fixed = snap.capture_layers_fixed;
        p.capture_layers_turn = snap.capture_layers_turn;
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
        // logits banks simultaneously (+2 for double-buffering / in-flight penalty shift). Decouple MTP/verify-only
        // slot counts from the 64-row joined decode ceiling (`max_mtp_joined_slots = 16`) unless `max_concurrent`
        // explicitly exceeds 16.
        const mtp_joined: usize = @min(p.joined, max_mtp_joined_slots);
        const v_slots: usize = if (p.has_mtp)
            @min(verify_logits_slots, @max(@max(mtp_joined, @as(usize, xfm.config.max_concurrent)), 8) + 2)
        else if (p.joined > 1)
            @min(verify_logits_slots, mtp_joined + 2)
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
        const mtp_joined: usize = @min(p.joined, max_mtp_joined_slots);

        const h_slots: usize = @min(hidden_slots, @max(@as(usize, cfg.max_concurrent) + @max(p.joined, 1) + 4, 16));
        try fixed_ring.ensureSlice(p.hidden_fixed[0..h_slots], hc_hidden, .bfloat16, s);
        const ha_slots: usize = if (p.has_mtp)
            @min(hidden_all_slots, @max(@as(usize, cfg.max_concurrent) + @max(mtp_joined, 1) + 4, 16))
        else
            4;
        try fixed_ring.ensureSlice(p.hidden_all_fixed[0..ha_slots], verify_max * hc_hidden, .bfloat16, s);
        try fixed_ring.ensureSlice(&p.capture_layers_fixed, verify_max * hc_hidden, .bfloat16, s);
        try fixed_ring.ensureSlice(&p.stream_fixed, stream_rows * hc_hidden, .bfloat16, s);
        if (p.has_mtp) {
            try fixed_ring.ensureSlice(&p.wide_hidden_all_fixed, wide_cap * hc_hidden, .bfloat16, s);
        }
        if (p.joined > 1) {
            const joined_verify_rows: c_int = @min(qwen4_common.joinedMaxRows(s), @max(@as(c_int, @intCast(p.joined)), verify_max));
            try fixed_ring.ensureSlice(&p.verify_joined_fixed, joined_verify_rows * vocab, .bfloat16, s);
        }
        const small_cap: c_int = @intCast(@max(MAX_BATCH_ROWS * 16, 128));
        try fixed_ring.ensureSlice(&p.glue_u32, small_cap, .uint32, s);
        if (p.has_mtp) {
            const mtp_head_max: c_int = @intCast(@min(mtp_mod.MAX_DEPTH + 2, 18));
            const mtp_rows: usize = @max(@min(@max(mtp_joined, @as(usize, cfg.max_concurrent)), MAX_BATCH_ROWS), 8);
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
            const f32_rows: usize = @max(@max(mtp_joined, @as(usize, cfg.max_concurrent)), 1);
            const f32_vocab_slots: usize = @min(glue_f32_vocab_slots, f32_rows * mtp_mod.MAX_DEPTH);
            try fixed_ring.ensureSlice(p.glue_f32_vocab[0..f32_vocab_slots], vocab, .float32, s);
            const f32_v_slots: usize = @min(glue_f32_verify_slots, @max(f32_rows, 2));
            try fixed_ring.ensureSlice(p.glue_f32_verify[0..f32_v_slots], verify_max * vocab, .float32, s);
            try fixed_ring.ensureSlice(&p.glue_bf16_small, small_cap, .bfloat16, s);
            const bf16_slots: usize = @min(glue_bf16_slots, @max(@max(mtp_joined, @as(usize, cfg.max_concurrent)) + 4, 12));
            try fixed_ring.ensureSlice(p.glue_bf16[0..bf16_slots], mtp_head_max * hc_hidden, .bfloat16, s);
        }
    }
};

/// Maximum sequence length routed to the narrow arena for a serial Qwen4 forward or MTP history step.
/// Mirrors `qwen4_plan.record()`, which probes verify rows `2..MAX_DEPTH+1` into `p.narrow` only when
/// `p.has_mtp` (`xfm.arch_state.qwen4.mtp != null`); without MTP, `p.narrow` is sized for 1-row decode
/// (plus joined rows when active), so multi-row forwards (`tok_seq > 1`) must run on the wide arena.
pub fn narrowMaxRows(xfm: *const Trunk) c_int {
    return if (qwen4_state.ofConst(xfm).mtp != null)
        @intCast(@min(mtp_mod.MAX_DEPTH + 1, 17))
    else
        1;
}

/// Active planned `logits_rows` cap during dry recording (`qwen4_plan.recordPass`), mirroring
/// `ex.plans.logits_rows` during live execution so wide `skip_lm_head = false` probes past
/// `logits_rows` slice to last-row logits identically in both dry and live paths.
pub var dry_logits_cap: ?c_int = null;

/// Active Cooler execution guard on `qwen4`: opens `plan_host.dispatch.enterArena` when not already
/// inside a plan/recording session, automatically unwinding the tail alias lease on abort or `endWide` error.
pub const Exec = struct {
    guard: plan_host.dispatch.Guard = .{},
    plans: ?*Plans = null,
    xfm: ?*Trunk = null,
    gemm_scope: ?@import("sushi_exl3").linear.GemmScope = null,
};

pub fn beginExec(xfm: *Trunk, wide: bool) !Exec {
    const p = qwen4_state.ofConst(xfm).plans orelse return .{};
    if (plan.current().mode != .off) return .{};
    const gs = try @import("sushi_exl3").linear.GemmScope.begin();
    errdefer gs.end();
    const kind: plan_host.dispatch.ExecKind = if (wide) .wide else .narrow;
    const guard = try plan_host.dispatch.enterArena(&p.host, kind, 0);
    ownExecCaches(xfm);
    return .{
        .guard = guard,
        .plans = p,
        .xfm = xfm,
        .gemm_scope = gs,
    };
}

/// Logs a narrow or wide arena refusal on `ex` when `core.refused_wide` latched.
pub fn logExecRefusal(ex: *const Exec, rows: usize, at: usize) bool {
    const p = ex.plans orelse return false;
    return plan_host.dispatch.logArenaRefusal("[qwen4-plan]", rows, at, p.region_rows);
}

pub fn ownExecCaches(xfm: *Trunk) void {
    qwen4_state.of(xfm).exec_caches_owned = true;
    xfm.qk_angle_cache_owned = true;
}

pub fn clearExecCaches(xfm: *Trunk) void {
    xfm.clearQkAngleCache();
    xfm.qk_angle_cache_owned = false;
    const qs = qwen4_state.of(xfm);
    qs.qsa_pooled_rope.deinit();
    qs.exec_caches_owned = false;
}

pub fn endExec(ex: *Exec) !void {
    if (!ex.guard.isActive()) return;
    if (ex.xfm) |xfm| clearExecCaches(xfm);
    if (ex.gemm_scope) |gs| {
        gs.end();
        ex.gemm_scope = null;
    }
    try ex.guard.finish();
}

pub fn abortExec(ex: *Exec) void {
    if (!ex.guard.isActive()) return;
    if (ex.xfm) |xfm| clearExecCaches(xfm);
    if (ex.gemm_scope) |gs| {
        gs.end();
        ex.gemm_scope = null;
    }
    ex.guard.deinit();
}

pub fn idsInput(xfm: *Trunk, ids: []const i32) !?Arr {
    const p = qwen4_state.ofConst(xfm).plans orelse return null;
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

fn keepInFixedMatrix(
    comptime cols: usize,
    comptime Turn: type,
    rows: *[MAX_BATCH_ROWS][cols]?Arr,
    turns: *[MAX_BATCH_ROWS]Turn,
    preferred_row: usize,
    arr: *Arr,
    s: mlx.mlx_stream,
) !void {
    if (arr.ctx == null) return;
    if (!mlx.engine.isStream(s) or !mlx.engine.isOurs(arr.*)) return;
    const n = std.math.cast(c_int, mlx.mlx_array_size(arr.*)) orelse return error.TensorShape;
    const dt = mlx.mlx_array_dtype(arr.*);
    const sealed = core.poolGate() != .open or plan.arenaActive();
    const start_row = preferred_row % MAX_BATCH_ROWS;

    // Pass 1: reuse any sole pre-allocated slot across all rows (starting at `preferred_row` so
    // batched MTP row `i` hits its own row in O(1) while concurrent solo MTP rows spill cleanly
    // across all pre-allocated `mtp_rows` without ever touching a closed pool).
    for (0..MAX_BATCH_ROWS) |row_off| {
        const ri = (start_row + row_off) % MAX_BATCH_ROWS;
        const first: usize = @as(usize, turns[ri]) % cols;
        for (0..cols) |col_off| {
            const ci = (first + col_off) % cols;
            const b = rows[ri][ci] orelse continue;
            if (sealed) {
                const bsh = mlx.getShape(b);
                if (mlx.mlx_array_dtype(b) != dt or bsh.len != 2 or bsh[1] != 1 or bsh[0] < n) continue;
            }
            if (!mlx.engine.isOurs(b) or try mlx.engine.sole(b)) {
                turns[ri] = @intCast((ci + 1) % cols);
                const cur_cap = @max(mlx.getShape(b)[0], @max(@as(c_int, 1), n));
                const fixed = fixed_ring.storeFixed(&rows[ri][ci], arr.*, cur_cap, s) catch |e| switch (e) {
                    error.FixedBlocksHeld => return error.Qwen4FixedBlocksHeld,
                    else => return e,
                };
                _ = mlx.mlx_array_free(arr.*);
                arr.* = fixed;
                return;
            }
        }
    }

    // Pass 2: under an open pool outside any active arena (dry probes / unsealed tests), populate the
    // first `null` slot starting at `preferred_row`. Sealed pools and active arenas strictly refuse `null` slots.
    if (core.poolGate() == .open and !plan.arenaActive()) {
        for (0..MAX_BATCH_ROWS) |row_off| {
            const ri = (start_row + row_off) % MAX_BATCH_ROWS;
            const first: usize = @as(usize, turns[ri]) % cols;
            for (0..cols) |col_off| {
                const ci = (first + col_off) % cols;
                if (rows[ri][ci] == null) {
                    turns[ri] = @intCast((ci + 1) % cols);
                    const fixed = fixed_ring.storeFixed(&rows[ri][ci], arr.*, @max(@as(c_int, 1), n), s) catch |e| switch (e) {
                        error.FixedBlocksHeld => return error.Qwen4FixedBlocksHeld,
                        else => return e,
                    };
                    _ = mlx.mlx_array_free(arr.*);
                    arr.* = fixed;
                    return;
                }
            }
        }
    }

    return error.Qwen4FixedBlocksHeld;
}

/// Copies a live MTP stream tensor into a sole slot of `p.mtp_stream_fixed`, preferring `preferred_row`
/// and spilling across all pre-allocated MTP rows so concurrent solo MTP slots never contend on row 0 alone.
pub fn keepMtpStream(p: *Plans, preferred_row: usize, arr: *Arr, s: mlx.mlx_stream) !void {
    return keepInFixedMatrix(mtp_stream_slots, usize, &p.mtp_stream_fixed, &p.mtp_stream_turn, preferred_row, arr, s);
}

/// Copies a live MTP rerank-mixed tensor into a sole slot of `p.mtp_mixed_fixed`, preferring `preferred_row`
/// and spilling across all pre-allocated MTP rows.
pub fn keepMtpMixed(p: *Plans, preferred_row: usize, arr: *Arr, s: mlx.mlx_stream) !void {
    return keepInFixedMatrix(4, usize, &p.mtp_mixed_fixed, &p.mtp_mixed_turn, preferred_row, arr, s);
}

/// Copies a live MTP logits tensor into a sole slot of `p.mtp_logits_fixed`, preferring `preferred_row`
/// and spilling across all pre-allocated MTP rows.
pub fn keepMtpLogits(p: *Plans, preferred_row: usize, arr: *Arr, s: mlx.mlx_stream) !void {
    return keepInFixedMatrix(2, u1, &p.mtp_logits_fixed, &p.mtp_logits_turn, preferred_row, arr, s);
}

/// Copies a live transient tensor into a single pre-allocated fixed ring slot so it outlives `endWide`.
pub fn keepInFixedOne(slot: *?Arr, arr: *Arr, min_cap: c_int, s: mlx.mlx_stream) !void {
    return fixed_ring.keepOne(slot, arr, min_cap, s) catch |e| switch (e) {
        error.FixedBlocksHeld => error.Qwen4FixedBlocksHeld,
        else => e,
    };
}

/// Retains a `ctx.capture_layers` slice (DFlash / tap / `cl.input`) into `p.capture_layers_fixed`
/// before `endExec` so arena-backed layer captures never escape with `error.PlanEscape` and an
/// oversized capture never reallocates a ring slot inside the active scratch arena.
pub fn keepCaptureLayer(xfm: *Trunk, p: *Plans, arr: *Arr) !void {
    if (arr.ctx == null) return;
    const s = xfm.s;
    if (!mlx.engine.isStream(s) or !mlx.engine.isOurs(arr.*)) return;
    const dt = mlx.mlx_array_dtype(arr.*);
    if (dt != .bfloat16) {
        try keepGlue(xfm, arr);
        return;
    }
    const n_usize = mlx.mlx_array_size(arr.*);
    if (n_usize > std.math.maxInt(c_int)) return error.TensorShape;
    const n: c_int = @intCast(n_usize);
    const idx = try pickSoleSlice(&p.capture_layers_fixed, &p.capture_layers_turn, s);
    const slot = &p.capture_layers_fixed[idx];
    const fits = if (slot.*) |b| blk: {
        const bsh = mlx.getShape(b);
        break :blk mlx.mlx_array_dtype(b) == dt and bsh.len == 2 and bsh[1] == 1 and bsh[0] >= n;
    } else false;
    if (!fits) {
        if (core.poolGate() != .open or plan.arenaActive()) return error.Qwen4FixedBlocksHeld;
        const wide = core.widePhase();
        defer wide.end();
        fixed_ring.ensureCap(slot, n, dt, s) catch |e| switch (e) {
            error.FixedBlocksHeld => return error.Qwen4FixedBlocksHeld,
            else => return e,
        };
    }
    const kept = fixed_ring.storeFixed(slot, arr.*, 1, s) catch |e| switch (e) {
        error.FixedBlocksHeld => return error.Qwen4FixedBlocksHeld,
        else => return e,
    };
    _ = mlx.mlx_array_free(arr.*);
    arr.* = kept;
}

/// Keeps a generic glue result from `mtp_round.zig` / `qwen4_mtp_batch.zig` inside `Plans` fixed ring banks.
pub fn keepGlue(xfm: *Trunk, arr: *Arr) !void {
    if (arr.ctx == null) return;
    const p = qwen4_state.ofConst(xfm).plans orelse return;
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
    const p = qwen4_state.ofConst(xfm).plans orelse return;
    const s = xfm.s;
    if (!mlx.engine.isStream(s)) return;
    const n = p.shortlist_idx_fixed.len;
    const first = p.shortlist_turn % n;
    var chosen: ?usize = null;
    const open = core.poolGate() == .open and !plan.arenaActive();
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
        try keepInFixedOne(&p.shortlist_idx_fixed[idx_slot], &sl.cands, cap, s);
    }
    if (sl.exact.ctx != null and mlx.engine.isOurs(sl.exact)) {
        const cap = if (p.shortlist_lp_fixed[idx_slot]) |b| mlx.getShape(b)[0] else @as(c_int, @intCast(mlx.mlx_array_size(sl.exact)));
        try keepInFixedOne(&p.shortlist_lp_fixed[idx_slot], &sl.exact, cap, s);
    }
}
