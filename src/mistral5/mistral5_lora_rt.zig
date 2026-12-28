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
) !void {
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
) !void {
    try bindOne(gpa, s, src.get(.moe_gate), &dst.gate, w_dt, scale, round, owned, bound_count);
    try bindOne(gpa, s, src.get(.moe_routed_down), &dst.routed_expert_down_proj, w_dt, scale, round, owned, bound_count);
    try bindOne(gpa, s, src.get(.moe_routed_up), &dst.routed_expert_up_proj, w_dt, scale, round, owned, bound_count);
    try bindOne(gpa, s, src.get(.moe_shared_w1), &dst.shared_experts.w1, w_dt, scale, round, owned, bound_count);
    try bindOne(gpa, s, src.get(.moe_shared_w2), &dst.shared_experts.w2, w_dt, scale, round, owned, bound_count);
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
) !void {
    switch (dst.attention) {
        .gdp => |*g| {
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
        },
        .dsa => |*d| try bindDsa(gpa, s, src, d, w_dt, scale, round, owned, bound_count),
    }
    switch (dst.ffn) {
        .none => {},
        .dense => |*dn| {
            try bindOne(gpa, s, src.get(.dense_w1), &dn.w1, w_dt, scale, round, owned, bound_count);
            try bindOne(gpa, s, src.get(.dense_w2), &dn.w2, w_dt, scale, round, owned, bound_count);
        },
        .moe => |*m| try bindMoe(gpa, s, src, m, w_dt, scale, round, owned, bound_count),
    }
}

/// Loads `<cfg.lora.spec.dir>`, uploads all active pairs onto `s`, binds them onto `bound`,
/// and pre-warms Cooler LoRA PSOs. No-op returning `.{}` when `--lora` is not requested.
pub fn loadAndBind(
    gpa: std.mem.Allocator,
    io: std.Io,
    cfg: *const model_mod.ModelConfig,
    c: *const m5_cfg.Config,
    bound: *W.ModelWeights,
    s: api.Stream,
) !types.LoraRuntimeInfo {
    if (!cfg.lora.spec.isRequested()) return .{};
    const dir = cfg.lora.spec.dir orelse return error.FileNotFound;

    // Pass the full checkpoint config (with `mtp` preserved so `--no-mtp` validates and skips
    // adapter `mtp_*` tensors cleanly; `cfg.stream_mtp_head` governs whether MTP LoRA binds).
    var mc_copy = cfg.*;
    m5_cfg.Config.set(&mc_copy, c.*);

    var cpu = try m5_lora.loadCpu(gpa, io, &mc_copy, dir);
    defer cpu.deinit();

    const w_dt = lora_rt.toMlxDtype(cpu.w_dtype);
    const round = lora_rt.toLoopRound(cpu.round);

    var owned = std.ArrayList(api.Arr).empty;
    errdefer {
        for (owned.items) |arr| api.free(arr);
        owned.deinit(gpa);
    }

    var bound_pairs: u32 = 0;
    if (cpu.output.present()) {
        try bindOne(gpa, s, &cpu.output, &bound.output, w_dt, cpu.scale, round, &owned, &bound_pairs);
    }
    if (cpu.mtp_linear.present()) {
        if (bound.mtp) |*mt| {
            try bindOne(gpa, s, &cpu.mtp_linear, &mt.linear, w_dt, cpu.scale, round, &owned, &bound_pairs);
        } else {
            return error.LoraUnmatchedTarget;
        }
    }
    if (cpu.mtp_block.activePairCount(cpu.uses_fused_proj) > 0) {
        if (bound.mtp) |*mt| {
            try bindDsa(gpa, s, &cpu.mtp_block, &mt.attention, w_dt, cpu.scale, round, &owned, &bound_pairs);
            try bindMoe(gpa, s, &cpu.mtp_block, &mt.moe, w_dt, cpu.scale, round, &owned, &bound_pairs);
        } else {
            return error.LoraUnmatchedTarget;
        }
    }
    if (cpu.blocks.len != bound.blocks.len) return error.LoraLayerOutOfRange;
    for (cpu.blocks, bound.blocks) |*src_b, *dst_b| {
        if (src_b.activePairCount(cpu.uses_fused_proj) == 0) continue;
        try bindBlock(gpa, s, src_b, dst_b, w_dt, cpu.scale, round, &owned, &bound_pairs);
    }

    if (bound_pairs != cpu.active_pairs) return error.LoraUnmatchedTarget;

    if (owned.items.len > 0) {
        const scope = api.enter(s);
        defer scope.end();
        try api.evalAll(owned.items);
        try @import("../model_weights.zig").ownInPlaceBatch(gpa, owned.items);
    }

    if (cpu.active_pairs > 0 and api.streamIsGpu(s)) {
        try lora_rt.warmLoraPipelines(s, .bfloat16, w_dt, round, true, true);
    }

    bound.lora_owned = try owned.toOwnedSlice(gpa);
    return .{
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
