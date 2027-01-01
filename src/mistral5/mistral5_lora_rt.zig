//! Cooler-native GPU runtime binder for Mistral 5 regular (`T=1`, non-recurrent) `--lora <dir>`.
//!
//! - Uploads `mistral5_lora.CpuMistral5Lora` onto `s: api.Stream`, binding `W.LoraGpu` onto every
//!   targeted `DenseLin` across `ModelWeights.output`, `ModelWeights.mtp`, and `ModelWeights.blocks`.
//! - Enforces `bound_pairs == cpu.active_pairs` (`error.LoraUnmatchedTarget` fail-closed if any
//!   active adapter tensor failed to bind to a live weight projection).
//! - Pre-warms all `loop_ops` Metal PSOs (`L=1` decode/verify, `L=68` prefill, `.float32` router/head,
//!   and `K >= 1024` counted split-K `loraDown`) before `core.seal()`.
//!
//! Zero mutable module-level globals (`scripts/unit_globals.py` multi-unit invariant).
const std = @import("std");
const api = @import("../tensor/api.zig");
const fast6 = @import("../fast6_dense.zig");
const fast6_enc = @import("../fast6_g1_encode.zig");
const la = @import("../lora_adapter.zig");
const lora_rt = @import("../lora_rt.zig");
const model_mod = @import("../model.zig");
const m5_cfg = @import("mistral5_config.zig");
const m5_lora = @import("mistral5_lora.zig");
const types = @import("mistral5_types.zig");
const W = @import("mistral5_weights.zig");

pub const Error = m5_lora.Error || api.Error || error{
    LoraUnmatchedTarget,
    MetalKernelCompileFailed,
    HostArrayRefused,
};

const MtpMergeMode = enum { none, bf16, fast6 };

fn mtpLoraMergeMode() MtpMergeMode {
    const raw = std.c.getenv("SUSHI_M5_MTP_LORA_MERGE") orelse return .fast6;
    const s = std.mem.span(raw);
    if (std.mem.eql(u8, s, "0") or std.ascii.eqlIgnoreCase(s, "false") or
        std.ascii.eqlIgnoreCase(s, "off") or std.ascii.eqlIgnoreCase(s, "none"))
    {
        return .none;
    }
    if (std.ascii.eqlIgnoreCase(s, "bf16")) return .bf16;
    return .fast6;
}

fn loraElemToF32(p: *const m5_lora.CpuLoraPair, is_b: bool, idx: usize, w_dt: api.Dtype) f32 {
    return switch (w_dt) {
        .float32 => if (is_b) p.b_f32[idx] else p.a_t_f32[idx],
        .bfloat16 => la.bf16ToF32(if (is_b) p.b_u16[idx] else p.a_t_u16[idx]),
        .float16 => la.f16ToF32(if (is_b) p.b_u16[idx] else p.a_t_u16[idx]),
        else => 0.0,
    };
}

fn bindOne(
    gpa: std.mem.Allocator,
    s: api.Stream,
    pair_opt: ?*const m5_lora.CpuLoraPair,
    dst: *W.DenseLin,
    w_dt: api.Dtype,
    scale: f32,
    round: @import("../tensor/loop_ops.zig").Round,
    owned: *std.ArrayList(api.Arr),
    bound_count: *u32,
) !void {
    const p = pair_opt orelse return;
    if (!p.present()) return;
    if (dst.weight.ctx == null) return error.LoraUnmatchedTarget;
    const lp = try lora_rt.uploadCpuPair(gpa, s, p, w_dt, scale, round, owned);
    dst.lora = .{
        .a_t = lp.a_t,
        .b = lp.b,
        .scale = lp.scale,
        .round = lp.round,
    };
    bound_count.* += 1;
}

fn mergeOrBindOneMtp(
    gpa: std.mem.Allocator,
    s: api.Stream,
    pair_opt: ?*const m5_lora.CpuLoraPair,
    dst: *W.DenseLin,
    w_dt: api.Dtype,
    scale: f32,
    round: @import("../tensor/loop_ops.zig").Round,
    owned: *std.ArrayList(api.Arr),
    bound_count: *u32,
    merged_count: *u32,
    unmerged_count: *u32,
    merge_mode: MtpMergeMode,
) !void {
    const p = pair_opt orelse return;
    if (!p.present()) return;
    if (dst.weight.ctx == null) return error.LoraUnmatchedTarget;
    const can_merge = merge_mode != .none and dst.k_offset.isZero() and (dst.mode == .fast6_g1 or dst.mode == .bf16) and
        (w_dt == .float32 or w_dt == .bfloat16 or w_dt == .float16);
    if (!can_merge) {
        try bindOne(gpa, s, pair_opt, dst, w_dt, scale, round, owned, bound_count);
        unmerged_count.* += 1;
        return;
    }

    const out_dim: usize = p.out_dim;
    const in_dim: usize = p.in_dim;
    const rank: usize = p.rank;

    const base_bf16 = switch (dst.mode) {
        .fast6_g1 => try fast6.dequantizeChunk(s, dst.weight, dst.scales, 0, @intCast(out_dim)),
        .bf16 => try api.contiguous(dst.weight),
        else => unreachable,
    };
    defer api.free(base_bf16);
    try api.evalAll(&.{base_bf16});
    const base_u16 = try api.data(u16, base_bf16);
    if (base_u16.len != out_dim * in_dim) return error.LoraBadShape;

    const a_f32 = try gpa.alloc(f32, rank * in_dim);
    defer gpa.free(a_f32);
    for (0..rank * in_dim) |i| a_f32[i] = loraElemToF32(p, false, i, w_dt);

    const b_f32 = try gpa.alloc(f32, rank * out_dim);
    defer gpa.free(b_f32);
    for (0..rank * out_dim) |i| b_f32[i] = loraElemToF32(p, true, i, w_dt) * scale;

    const merged_f32 = try gpa.alloc(f32, out_dim * in_dim);
    defer gpa.free(merged_f32);
    for (0..out_dim) |o| {
        const w_row_off = o * in_dim;
        for (0..in_dim) |k| {
            var acc: f32 = la.bf16ToF32(base_u16[w_row_off + k]);
            for (0..rank) |r| {
                acc += b_f32[r * out_dim + o] * a_f32[r * in_dim + k];
            }
            merged_f32[w_row_off + k] = acc;
        }
    }

    if (merge_mode == .fast6 and dst.mode == .fast6_g1 and (in_dim % 128 == 0)) {
        const k_words = fast6_enc.wordsForK(in_dim);
        const words_u32 = try gpa.alloc(u32, out_dim * k_words);
        defer gpa.free(words_u32);
        const scales_f32 = try gpa.alloc(f32, out_dim);
        defer gpa.free(scales_f32);

        fast6_enc.encodeRowsParallel(gpa, merged_f32, out_dim, in_dim, words_u32, scales_f32, 8) catch return error.LoraNonFiniteWeight;

        try owned.ensureUnusedCapacity(gpa, 2);
        const scope = api.enter(s);
        defer scope.end();
        const w_arr = try api.newData(words_u32.ptr, &.{ @intCast(out_dim), @intCast(k_words) }, .int32);
        errdefer api.free(w_arr);
        const sc_arr = try api.newData(scales_f32.ptr, &.{ 1, @intCast(out_dim) }, .float32);
        owned.appendAssumeCapacity(w_arr);
        owned.appendAssumeCapacity(sc_arr);

        dst.weight = w_arr;
        dst.scales = sc_arr;
        dst.mode = .fast6_g1;
        dst.lora = null;
        bound_count.* += 1;
        merged_count.* += 1;
        return;
    }

    const out_u16 = try gpa.alloc(u16, out_dim * in_dim);
    defer gpa.free(out_u16);
    for (0..out_dim * in_dim) |i| out_u16[i] = la.f32ToBf16(merged_f32[i]);

    try owned.ensureUnusedCapacity(gpa, 1);
    const scope = api.enter(s);
    defer scope.end();
    const merged = try api.newData(out_u16.ptr, &.{ @intCast(out_dim), @intCast(in_dim) }, .bfloat16);
    owned.appendAssumeCapacity(merged);

    dst.weight = merged;
    dst.scales = api.none;
    dst.mode = .bf16;
    dst.lora = null;
    bound_count.* += 1;
    merged_count.* += 1;
}

fn bindDsa(
    gpa: std.mem.Allocator,
    s: api.Stream,
    src: *const m5_lora.CpuBlockLoras,
    dst: *W.DsaW,
    w_dt: api.Dtype,
    scale: f32,
    round: @import("../tensor/loop_ops.zig").Round,
    owned: *std.ArrayList(api.Arr),
    bound_count: *u32,
    merged_count: *u32,
    unmerged_count: *u32,
    is_mtp: bool,
    merge_mode: MtpMergeMode,
) !void {
    if (is_mtp) {
        if (dst.qkv_proj) |*qkv| {
            try mergeOrBindOneMtp(gpa, s, src.effectiveDsaQkvProj(), qkv, w_dt, scale, round, owned, bound_count, merged_count, unmerged_count, merge_mode);
        } else {
            try mergeOrBindOneMtp(gpa, s, src.get(.dsa_wq), &dst.wq, w_dt, scale, round, owned, bound_count, merged_count, unmerged_count, merge_mode);
            try mergeOrBindOneMtp(gpa, s, src.get(.dsa_wk), &dst.wk, w_dt, scale, round, owned, bound_count, merged_count, unmerged_count, merge_mode);
            try mergeOrBindOneMtp(gpa, s, src.get(.dsa_wv), &dst.wv, w_dt, scale, round, owned, bound_count, merged_count, unmerged_count, merge_mode);
        }
        try mergeOrBindOneMtp(gpa, s, src.get(.dsa_wo), &dst.wo, w_dt, scale, round, owned, bound_count, merged_count, unmerged_count, merge_mode);
        try mergeOrBindOneMtp(gpa, s, src.get(.idx_wq_b), &dst.indexer.wq_b, w_dt, scale, round, owned, bound_count, merged_count, unmerged_count, merge_mode);
        try mergeOrBindOneMtp(gpa, s, src.get(.idx_wk), &dst.indexer.wk, w_dt, scale, round, owned, bound_count, merged_count, unmerged_count, merge_mode);
        try mergeOrBindOneMtp(gpa, s, src.get(.idx_weights_proj), &dst.indexer.weights_proj, w_dt, scale, round, owned, bound_count, merged_count, unmerged_count, merge_mode);
        return;
    }
    const before = bound_count.*;
    if (dst.qkv_proj) |*qkv| {
        try bindOne(gpa, s, src.effectiveDsaQkvProj(), qkv, w_dt, scale, round, owned, bound_count);
    } else {
        try bindOne(gpa, s, src.get(.dsa_wq), &dst.wq, w_dt, scale, round, owned, bound_count);
        try bindOne(gpa, s, src.get(.dsa_wk), &dst.wk, w_dt, scale, round, owned, bound_count);
        try bindOne(gpa, s, src.get(.dsa_wv), &dst.wv, w_dt, scale, round, owned, bound_count);
    }
    try bindOne(gpa, s, src.get(.dsa_wo), &dst.wo, w_dt, scale, round, owned, bound_count);
    try bindOne(gpa, s, src.get(.idx_wq_b), &dst.indexer.wq_b, w_dt, scale, round, owned, bound_count);
    try bindOne(gpa, s, src.get(.idx_wk), &dst.indexer.wk, w_dt, scale, round, owned, bound_count);
    try bindOne(gpa, s, src.get(.idx_weights_proj), &dst.indexer.weights_proj, w_dt, scale, round, owned, bound_count);
    unmerged_count.* += bound_count.* - before;
}

fn bindMoe(
    gpa: std.mem.Allocator,
    s: api.Stream,
    src: *const m5_lora.CpuBlockLoras,
    dst: *W.LatentMoeW,
    w_dt: api.Dtype,
    scale: f32,
    round: @import("../tensor/loop_ops.zig").Round,
    owned: *std.ArrayList(api.Arr),
    bound_count: *u32,
    merged_count: *u32,
    unmerged_count: *u32,
    is_mtp: bool,
    merge_mode: MtpMergeMode,
) !void {
    if (is_mtp) {
        try mergeOrBindOneMtp(gpa, s, src.get(.moe_gate), &dst.gate, w_dt, scale, round, owned, bound_count, merged_count, unmerged_count, merge_mode);
        try mergeOrBindOneMtp(gpa, s, src.get(.moe_routed_down), &dst.routed_expert_down_proj, w_dt, scale, round, owned, bound_count, merged_count, unmerged_count, merge_mode);
        try mergeOrBindOneMtp(gpa, s, src.get(.moe_routed_up), &dst.routed_expert_up_proj, w_dt, scale, round, owned, bound_count, merged_count, unmerged_count, merge_mode);
        try mergeOrBindOneMtp(gpa, s, src.get(.moe_shared_w1), &dst.shared_experts.w1, w_dt, scale, round, owned, bound_count, merged_count, unmerged_count, merge_mode);
        try mergeOrBindOneMtp(gpa, s, src.get(.moe_shared_w2), &dst.shared_experts.w2, w_dt, scale, round, owned, bound_count, merged_count, unmerged_count, merge_mode);
        return;
    }
    const before = bound_count.*;
    try bindOne(gpa, s, src.get(.moe_gate), &dst.gate, w_dt, scale, round, owned, bound_count);
    try bindOne(gpa, s, src.get(.moe_routed_down), &dst.routed_expert_down_proj, w_dt, scale, round, owned, bound_count);
    try bindOne(gpa, s, src.get(.moe_routed_up), &dst.routed_expert_up_proj, w_dt, scale, round, owned, bound_count);
    try bindOne(gpa, s, src.get(.moe_shared_w1), &dst.shared_experts.w1, w_dt, scale, round, owned, bound_count);
    try bindOne(gpa, s, src.get(.moe_shared_w2), &dst.shared_experts.w2, w_dt, scale, round, owned, bound_count);
    unmerged_count.* += bound_count.* - before;
}

fn bindBlock(
    gpa: std.mem.Allocator,
    s: api.Stream,
    src: *const m5_lora.CpuBlockLoras,
    dst: *W.BlockW,
    w_dt: api.Dtype,
    scale: f32,
    round: @import("../tensor/loop_ops.zig").Round,
    owned: *std.ArrayList(api.Arr),
    bound_count: *u32,
    merged_count: *u32,
    unmerged_count: *u32,
) !void {
    switch (dst.attention) {
        .gdp => |*g| {
            const before = bound_count.*;
            if (g.in_proj) |*ip| {
                try bindOne(gpa, s, src.effectiveGdpInProj(), ip, w_dt, scale, round, owned, bound_count);
            } else {
                try bindOne(gpa, s, src.get(.gdp_wq), &g.wq, w_dt, scale, round, owned, bound_count);
                try bindOne(gpa, s, src.get(.gdp_wk), &g.wk, w_dt, scale, round, owned, bound_count);
                try bindOne(gpa, s, src.get(.gdp_wv), &g.wv, w_dt, scale, round, owned, bound_count);
                try bindOne(gpa, s, src.get(.gdp_wo_gate), &g.wo_gate, w_dt, scale, round, owned, bound_count);
                try bindOne(gpa, s, src.get(.gdp_w_decay), &g.w_decay, w_dt, scale, round, owned, bound_count);
                try bindOne(gpa, s, src.get(.gdp_w_beta), &g.w_beta, w_dt, scale, round, owned, bound_count);
            }
            try bindOne(gpa, s, src.get(.gdp_wo), &g.wo, w_dt, scale, round, owned, bound_count);
            unmerged_count.* += bound_count.* - before;
        },
        .dsa => |*d| try bindDsa(gpa, s, src, d, w_dt, scale, round, owned, bound_count, merged_count, unmerged_count, false, .none),
    }
    switch (dst.ffn) {
        .none => {},
        .dense => |*dn| {
            const before = bound_count.*;
            try bindOne(gpa, s, src.get(.dense_w1), &dn.w1, w_dt, scale, round, owned, bound_count);
            try bindOne(gpa, s, src.get(.dense_w2), &dn.w2, w_dt, scale, round, owned, bound_count);
            unmerged_count.* += bound_count.* - before;
        },
        .moe => |*m| try bindMoe(gpa, s, src, m, w_dt, scale, round, owned, bound_count, merged_count, unmerged_count, false, .none),
    }
}

/// Returns the optional MTP-only LoRA directory configured via `--mtp-lora <dir>`
/// (falling back to `SUSHI_M5_MTP_LORA_DIR` when the CLI flag is unset).
pub fn mtpLoraDirPath(cfg: *const model_mod.ModelConfig) ?[]const u8 {
    if (cfg.lora.mtp_spec.dir) |d| {
        if (d.len > 0) return d;
    }
    const raw = std.c.getenv("SUSHI_M5_MTP_LORA_DIR") orelse return null;
    const sv = std.mem.span(raw);
    return if (sv.len > 0) sv else null;
}

/// Deterministically combines two LoRA digests into a non-zero combined digest
/// so prefix-cache namespaces stay isolated per `(trunk_lora, mtp_lora)` pair.
pub fn mixLoraDigest(a: u64, b: u64) u64 {
    const mixed = a ^ (b *% 0x9e3779b97f4a7c15);
    return if (mixed != 0) mixed else (a | b | 1);
}

/// Rejects any non-MTP or empty adapter fail-closed for `SUSHI_M5_MTP_LORA_DIR`.
pub fn validateMtpOnlyAdapter(cpu: *const m5_lora.CpuMistral5Lora) Error!void {
    if (cpu.output.present() or cpu.active_blocks > 0) return error.LoraUnsupportedTarget;
    const mtp_pairs = @as(u32, if (cpu.mtp_linear.present()) 1 else 0) +
        cpu.mtp_block.activePairCount(cpu.uses_fused_proj);
    if (mtp_pairs == 0) return error.LoraEmptyAdapter;
    if (mtp_pairs != cpu.active_pairs) return error.LoraUnsupportedTarget;
}

/// Loads `<cfg.lora.spec.dir>` (when requested) and/or `--mtp-lora <dir>` (`SUSHI_M5_MTP_LORA_DIR` fallback),
/// uploads all active pairs onto `s`, binds them onto `bound`, and pre-warms Cooler LoRA PSOs.
/// MTP pairs merge into FAST6-G1 by default (`SUSHI_M5_MTP_LORA_MERGE=fast6|bf16|0`).
/// No-op returning `.{}` when neither `--lora` nor `--mtp-lora` is requested.
pub fn loadAndBind(
    gpa: std.mem.Allocator,
    io: std.Io,
    cfg: *const model_mod.ModelConfig,
    c: *const m5_cfg.Config,
    bound: *W.ModelWeights,
    s: api.Stream,
) !types.LoraRuntimeInfo {
    return loadAndBindWithMtpDir(gpa, io, cfg, c, bound, s, mtpLoraDirPath(cfg));
}

/// Like `loadAndBind`, taking an explicit optional MTP-only LoRA directory path.
pub fn loadAndBindWithMtpDir(
    gpa: std.mem.Allocator,
    io: std.Io,
    cfg: *const model_mod.ModelConfig,
    c: *const m5_cfg.Config,
    bound: *W.ModelWeights,
    s: api.Stream,
    mtp_dir_opt: ?[]const u8,
) !types.LoraRuntimeInfo {
    const has_primary = cfg.lora.spec.isRequested();
    if (!has_primary and mtp_dir_opt == null) return .{};

    var owned = std.ArrayList(api.Arr).empty;
    errdefer {
        for (owned.items) |arr| api.free(arr);
        owned.deinit(gpa);
    }

    var result: types.LoraRuntimeInfo = .{};
    var primary_has_mtp = false;
    var primary_unmerged: u32 = 0;
    var primary_w_dt: api.Dtype = .float32;
    var primary_round: @import("../tensor/loop_ops.zig").Round = .sushi;
    const merge_mode = mtpLoraMergeMode();

    if (has_primary) {
        const dir = cfg.lora.spec.dir orelse return error.FileNotFound;

        // Pass the full checkpoint config (with `mtp` preserved so `--no-mtp` validates and skips
        // adapter `mtp_*` tensors cleanly; `cfg.stream_mtp_head` governs whether MTP LoRA binds).
        var mc_copy = cfg.*;
        m5_cfg.Config.set(&mc_copy, c.*);

        var cpu = try m5_lora.loadCpu(gpa, io, &mc_copy, dir);
        defer cpu.deinit();

        const w_dt = lora_rt.toMlxDtype(cpu.w_dtype);
        const round = lora_rt.toLoopRound(cpu.round);
        const merge_t0_ms = std.Io.Clock.awake.now(io).toMilliseconds();

        var bound_pairs: u32 = 0;
        var merged_pairs: u32 = 0;
        var unmerged_pairs: u32 = 0;
        if (cpu.output.present()) {
            try bindOne(gpa, s, &cpu.output, &bound.output, w_dt, cpu.scale, round, &owned, &bound_pairs);
            unmerged_pairs += 1;
        }
        primary_has_mtp = cpu.mtp_linear.present() or cpu.mtp_block.activePairCount(cpu.uses_fused_proj) > 0;
        if (cpu.mtp_linear.present()) {
            if (bound.mtp) |*mt| {
                try mergeOrBindOneMtp(gpa, s, &cpu.mtp_linear, &mt.linear, w_dt, cpu.scale, round, &owned, &bound_pairs, &merged_pairs, &unmerged_pairs, merge_mode);
            } else {
                return error.LoraUnmatchedTarget;
            }
        }
        if (cpu.mtp_block.activePairCount(cpu.uses_fused_proj) > 0) {
            if (bound.mtp) |*mt| {
                try bindDsa(gpa, s, &cpu.mtp_block, &mt.attention, w_dt, cpu.scale, round, &owned, &bound_pairs, &merged_pairs, &unmerged_pairs, true, merge_mode);
                try bindMoe(gpa, s, &cpu.mtp_block, &mt.moe, w_dt, cpu.scale, round, &owned, &bound_pairs, &merged_pairs, &unmerged_pairs, true, merge_mode);
            } else {
                return error.LoraUnmatchedTarget;
            }
        }
        if (cpu.blocks.len != bound.blocks.len) return error.LoraLayerOutOfRange;
        for (cpu.blocks, bound.blocks) |*src_b, *dst_b| {
            if (src_b.activePairCount(cpu.uses_fused_proj) == 0) continue;
            try bindBlock(gpa, s, src_b, dst_b, w_dt, cpu.scale, round, &owned, &bound_pairs, &merged_pairs, &unmerged_pairs);
        }

        if (bound_pairs != cpu.active_pairs) return error.LoraUnmatchedTarget;

        if (merged_pairs > 0) {
            const merge_ms = std.Io.Clock.awake.now(io).toMilliseconds() - merge_t0_ms;
            const mode_label: []const u8 = if (merge_mode == .fast6) "FAST6-G1" else "BF16";
            @import("../log.zig").info("[mistral5-lora] merged {d} MTP LoRA pair(s) into {s} weights ({d} ms)\n", .{ merged_pairs, mode_label, merge_ms });
        }

        primary_unmerged = unmerged_pairs;
        primary_w_dt = w_dt;
        primary_round = round;
        result = .{
            .active = true,
            .rank = cpu.rank,
            .scale = cpu.scale,
            .resident_bytes = cpu.resident_bytes,
            .digest = cpu.digest,
            .active_blocks = cpu.active_blocks,
            .active_pairs = cpu.active_pairs,
            .w_dtype_tag = cpu.w_dtype.tag(),
            .round_tag = cpu.round.roundTag(),
        };
    }

    var mtp_unmerged: u32 = 0;
    var mtp_w_dt: api.Dtype = .float32;
    var mtp_round: @import("../tensor/loop_ops.zig").Round = .sushi;
    if (mtp_dir_opt) |mtp_dir| {
        if (bound.mtp == null) {
            @import("../log.zig").info("[mistral5-lora] SUSHI_M5_MTP_LORA_DIR skipped (MTP head inactive)\n", .{});
        } else {
            if (primary_has_mtp) return error.LoraDuplicateTensor;

            var mc_mtp = cfg.*;
            m5_cfg.Config.set(&mc_mtp, c.*);
            mc_mtp.stream_mtp_head = true;

            var cpu_mtp = try m5_lora.loadCpu(gpa, io, &mc_mtp, mtp_dir);
            defer cpu_mtp.deinit();
            try validateMtpOnlyAdapter(&cpu_mtp);

            const w_dt = lora_rt.toMlxDtype(cpu_mtp.w_dtype);
            const round = lora_rt.toLoopRound(cpu_mtp.round);
            const mtp_t0_ms = std.Io.Clock.awake.now(io).toMilliseconds();

            var mtp_bound: u32 = 0;
            var mtp_merged: u32 = 0;
            if (cpu_mtp.mtp_linear.present()) {
                try mergeOrBindOneMtp(gpa, s, &cpu_mtp.mtp_linear, &bound.mtp.?.linear, w_dt, cpu_mtp.scale, round, &owned, &mtp_bound, &mtp_merged, &mtp_unmerged, merge_mode);
            }
            if (cpu_mtp.mtp_block.activePairCount(cpu_mtp.uses_fused_proj) > 0) {
                try bindDsa(gpa, s, &cpu_mtp.mtp_block, &bound.mtp.?.attention, w_dt, cpu_mtp.scale, round, &owned, &mtp_bound, &mtp_merged, &mtp_unmerged, true, merge_mode);
                try bindMoe(gpa, s, &cpu_mtp.mtp_block, &bound.mtp.?.moe, w_dt, cpu_mtp.scale, round, &owned, &mtp_bound, &mtp_merged, &mtp_unmerged, true, merge_mode);
            }
            if (mtp_bound != cpu_mtp.active_pairs) return error.LoraUnmatchedTarget;

            if (mtp_merged > 0) {
                const merge_ms = std.Io.Clock.awake.now(io).toMilliseconds() - mtp_t0_ms;
                const mode_label: []const u8 = if (merge_mode == .fast6) "FAST6-G1" else "BF16";
                @import("../log.zig").info(
                    "[mistral5-lora] merged {d} MTP LoRA pair(s) from {s} into {s} weights (rank={d}, scale={d:.3}, {d} ms)\n",
                    .{ mtp_merged, mtp_dir, mode_label, cpu_mtp.rank, cpu_mtp.scale, merge_ms },
                );
            } else {
                @import("../log.zig").info(
                    "[mistral5-lora] bound {d} unmerged MTP LoRA pair(s) from {s} (rank={d}, scale={d:.3})\n",
                    .{ mtp_bound, mtp_dir, cpu_mtp.rank, cpu_mtp.scale },
                );
            }

            mtp_w_dt = w_dt;
            mtp_round = round;
            if (result.active) {
                result.active_pairs += cpu_mtp.active_pairs;
                result.resident_bytes +|= cpu_mtp.resident_bytes;
                result.digest = mixLoraDigest(result.digest, cpu_mtp.digest);
            } else {
                result = .{
                    .active = true,
                    .rank = cpu_mtp.rank,
                    .scale = cpu_mtp.scale,
                    .resident_bytes = cpu_mtp.resident_bytes,
                    .digest = cpu_mtp.digest,
                    .active_blocks = 0,
                    .active_pairs = cpu_mtp.active_pairs,
                    .w_dtype_tag = cpu_mtp.w_dtype.tag(),
                    .round_tag = cpu_mtp.round.roundTag(),
                };
            }
        }
    }

    if (owned.items.len > 0) {
        const scope = api.enter(s);
        defer scope.end();
        try api.evalAll(owned.items);
        try @import("../model_weights.zig").ownInPlaceBatch(gpa, owned.items);
    }

    if (primary_unmerged > 0 and api.streamIsGpu(s)) {
        try lora_rt.warmLoraPipelines(s, .bfloat16, primary_w_dt, primary_round, true, true);
    }
    if (mtp_unmerged > 0 and api.streamIsGpu(s) and
        (primary_unmerged == 0 or mtp_w_dt != primary_w_dt or mtp_round != primary_round))
    {
        try lora_rt.warmLoraPipelines(s, .bfloat16, mtp_w_dt, mtp_round, true, true);
    }

    bound.lora_owned = try owned.toOwnedSlice(gpa);
    return result;
}

test "mistral5_lora_rt mixLoraDigest and validateMtpOnlyAdapter" {
    const expectError = @import("../test_expect.zig").expectError;
    const t = std.testing;

    const a: u64 = 0x1234_5678_9abc_def0;
    const b: u64 = 0xfedc_ba98_7654_3210;
    const m1 = mixLoraDigest(a, b);
    const m2 = mixLoraDigest(a, b);
    try t.expectEqual(m1, m2);
    try t.expect(m1 != 0);
    try t.expect(m1 != a);
    try t.expect(m1 != b);
    try t.expect(mixLoraDigest(a, a) != 0);
    try t.expect(mixLoraDigest(0, 0) != 0);

    var cpu: m5_lora.CpuMistral5Lora = .{
        .gpa = t.allocator,
        .rank = 64,
        .scale = 2.0,
        .w_dtype = .bfloat16,
        .round = .sushi,
        .sha256 = @splat(0),
        .digest = 0x42,
        .resident_bytes = 0,
        .active_blocks = 0,
        .active_pairs = 0,
        .uses_fused_proj = true,
    };
    try expectError(error.LoraEmptyAdapter, validateMtpOnlyAdapter(&cpu));

    cpu.output.rank = 64;
    cpu.active_pairs = 1;
    try expectError(error.LoraUnsupportedTarget, validateMtpOnlyAdapter(&cpu));
    cpu.output.rank = 0;

    cpu.mtp_linear.rank = 64;
    cpu.active_blocks = 1;
    cpu.active_pairs = 2;
    try expectError(error.LoraUnsupportedTarget, validateMtpOnlyAdapter(&cpu));

    cpu.active_blocks = 0;
    cpu.active_pairs = 2;
    try expectError(error.LoraUnsupportedTarget, validateMtpOnlyAdapter(&cpu));

    cpu.active_pairs = 1;
    try validateMtpOnlyAdapter(&cpu);
}

test "fast6_g1_encode roundtrips via decodeBlock128 and dequantizeChunk" {
    const g1_tables = @import("../kernels/fast6_g1_tables.zig");
    const t = std.testing;
    const out_dim: usize = 4;
    const in_dim: usize = 256;
    const groups: usize = in_dim / 128;
    const k_words = comptime fast6_enc.wordsForK(in_dim);

    var rng = std.Random.DefaultPrng.init(12345);
    const r = rng.random();
    var weights: [out_dim * in_dim]f32 = undefined;
    for (&weights) |*v| v.* = (r.float(f32) - 0.5) * 0.4;

    var words: [out_dim * k_words]u32 = undefined;
    var scales: [out_dim]f32 = undefined;
    try fast6_enc.encodeRowsParallel(t.allocator, &weights, out_dim, in_dim, &words, &scales, 1);

    var cpu_decoded: [out_dim * in_dim]f32 = undefined;
    var sum_sq_err: f64 = 0.0;
    var sum_sq_ref: f64 = 0.0;
    var max_abs_err: f32 = 0.0;
    for (0..out_dim) |row| {
        const w_row = words[row * k_words ..][0..k_words];
        const meta: []const u16 = @ptrCast(w_row[24 * groups ..]);
        const sc = scales[row];
        for (0..groups) |g| {
            var q: [128]i8 = undefined;
            g1_tables.decodeBlock128(w_row[24 * g ..][0..24], meta[g], &q);
            var blk: fast6_enc.Block = undefined;
            for (0..128) |i| blk[i] = @as(f32, @floatFromInt(q[i])) * sc;
            fast6_enc.fwht(&blk);
            for (0..128) |i| {
                const val = blk[i] * 0.08838834764831845 * fast6_enc.sm64Sign(g * 128 + i);
                cpu_decoded[row * in_dim + g * 128 + i] = val;
                const ref = weights[row * in_dim + g * 128 + i];
                const d = val - ref;
                sum_sq_err += @as(f64, d) * d;
                sum_sq_ref += @as(f64, ref) * ref;
                if (@abs(d) > max_abs_err) max_abs_err = @abs(d);
            }
        }
    }
    try t.expect(@sqrt(sum_sq_err / sum_sq_ref) < 0.02);
    try t.expect(max_abs_err < 0.05);

    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const s = api.stream();
    const scope = api.enter(s);
    defer scope.end();
    const w_arr = try api.newData(&words, &.{ out_dim, k_words }, .int32);
    defer api.free(w_arr);
    const sc_arr = try api.newData(&scales, &.{ 1, out_dim }, .float32);
    defer api.free(sc_arr);
    const gpu_bf16 = try fast6.dequantizeChunk(s, w_arr, sc_arr, 0, out_dim);
    defer api.free(gpu_bf16);
    try api.evalAll(&.{gpu_bf16});
    const gpu_u16 = try api.data(u16, gpu_bf16);
    try t.expectEqual(out_dim * in_dim, gpu_u16.len);
    for (0..out_dim * in_dim) |i| {
        const g_val = la.bf16ToF32(gpu_u16[i]);
        try t.expectApproxEqAbs(cpu_decoded[i], g_val, 2e-3);
    }
}
