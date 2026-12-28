//! Cooler-native regular (`T=1`, non-recurrent) LoRA adapter loader & header probe for Mistral 5
//! (`Nano-95B` 72-sublayer/40-block and `Flash-422B` 52-block) launched with `--lora <dir>`.
//!
//! Pure MLX-free host-tier leaf module (`zero` mutable globals, `zero` tensor/MLX imports) so
//! `mistral5_flags.probeLora` runs in `host_tier == true` (`test-host-bills-arch`, `units-check`)
//! and `mistral5_model.Model.init` uploads & binds GPU pairs in the forward core unit.
//!
//! Resolves:
//!   - Megatron sublayer keys (`blocks.<sub>.*`, `layers.<sub>.*`, `model.layers.<sub>.*`) across
//!     GDP (`wq, wk, wv, wo, wo_gate, w_beta, w_decay, in_proj`), DSA (`wq, wk, wv, wo, qkv_proj` +
//!     `indexer.{wq_b, wk, weights_proj}`), Dense FFN (`ffn.ffn.{w1, w2}`), and Shortcut MoE
//!     (`ffn.{gate, routed_expert_down_proj, routed_expert_up_proj, shared_experts.w1, shared_experts.w2}`,
//!     accepting either `layer.mixer_sublayer` or `layer.ffn_sublayer` per Megatron/LayerStream conventions).
//!   - Top-level `output` / `lm_head`, `mtp_linear`, and `mtp_layers.0.*` (when MTP is active; if MTP
//!     is disabled via `--no-mtp`, `mtp_*` tensors are validated for shape/finiteness and cleanly skipped).
//!   - Automatically assembles fused `GDP in_proj` (`[wq, wk, wv, wo_gate, w_decay, w_beta]`) and fused
//!     `DSA qkv_proj` (`[wq, wk, wv]`) whenever the pack uses fused `.fast6_g1` projections (`dim % 128 == 0`).
const std = @import("std");
const model = @import("../model.zig");
const bundle = @import("../loop_bundle.zig");
const la = @import("../lora_adapter.zig");
const m5_cfg = @import("mistral5_config.zig");

pub const Error = la.Error;
pub const WeightDtype = la.WeightDtype;
pub const RoundMode = la.RoundMode;
pub const ProbeSummary = la.ProbeSummary;
pub const CpuLoraPair = la.CpuLoraPair;

pub const BlockTarget = enum(u8) {
    // GDP linear-attention mixer (8)
    gdp_in_proj,
    gdp_wq,
    gdp_wk,
    gdp_wv,
    gdp_wo,
    gdp_wo_gate,
    gdp_w_beta,
    gdp_w_decay,
    // DSA sparse full-attention mixer + FP8 indexer (8)
    dsa_qkv_proj,
    dsa_wq,
    dsa_wk,
    dsa_wv,
    dsa_wo,
    idx_wq_b,
    idx_wk,
    idx_weights_proj,
    // Dense FFN (2)
    dense_w1,
    dense_w2,
    // Shortcut Latent MoE (5)
    moe_gate,
    moe_routed_down,
    moe_routed_up,
    moe_shared_w1,
    moe_shared_w2,

    pub const count = std.enums.values(BlockTarget).len;
};

pub const CpuBlockLoras = struct {
    targets: [BlockTarget.count]CpuLoraPair = @splat(.{}),
    /// Synthesized at load time when `packUsesFusedProj(c)` and component LoRAs (`wq/wk/...`) were supplied.
    fused_gdp_in_proj: CpuLoraPair = .{},
    fused_dsa_qkv_proj: CpuLoraPair = .{},

    pub fn get(self: *const CpuBlockLoras, t: BlockTarget) ?*const CpuLoraPair {
        const p = &self.targets[@backingInt(t)];
        return if (p.present()) p else null;
    }

    pub fn effectiveGdpInProj(self: *const CpuBlockLoras) ?*const CpuLoraPair {
        if (self.fused_gdp_in_proj.present()) return &self.fused_gdp_in_proj;
        return self.get(.gdp_in_proj);
    }

    pub fn effectiveDsaQkvProj(self: *const CpuBlockLoras) ?*const CpuLoraPair {
        if (self.fused_dsa_qkv_proj.present()) return &self.fused_dsa_qkv_proj;
        return self.get(.dsa_qkv_proj);
    }

    pub fn residentBytes(self: *const CpuBlockLoras, uses_fused: bool) u64 {
        var total: u64 = 0;
        for (std.enums.values(BlockTarget)) |t| {
            if (uses_fused) {
                switch (t) {
                    .gdp_wq, .gdp_wk, .gdp_wv, .gdp_wo_gate, .gdp_w_decay, .gdp_w_beta => continue,
                    .dsa_wq, .dsa_wk, .dsa_wv => continue,
                    else => {},
                }
            }
            total += self.targets[@backingInt(t)].residentBytes();
        }
        if (uses_fused) {
            total += self.fused_gdp_in_proj.residentBytes();
            total += self.fused_dsa_qkv_proj.residentBytes();
        }
        return total;
    }

    pub fn activePairCount(self: *const CpuBlockLoras, uses_fused: bool) u32 {
        var n: u32 = 0;
        for (std.enums.values(BlockTarget)) |t| {
            if (uses_fused) {
                switch (t) {
                    .gdp_wq, .gdp_wk, .gdp_wv, .gdp_wo_gate, .gdp_w_decay, .gdp_w_beta => continue,
                    .dsa_wq, .dsa_wk, .dsa_wv => continue,
                    else => {},
                }
            }
            if (self.targets[@backingInt(t)].present()) n += 1;
        }
        if (uses_fused) {
            if (self.fused_gdp_in_proj.present()) n += 1;
            if (self.fused_dsa_qkv_proj.present()) n += 1;
        }
        return n;
    }

    pub fn deinit(self: *CpuBlockLoras, gpa: std.mem.Allocator) void {
        for (&self.targets) |*p| p.deinit(gpa);
        self.fused_gdp_in_proj.deinit(gpa);
        self.fused_dsa_qkv_proj.deinit(gpa);
    }
};

pub const CpuMistral5Lora = struct {
    gpa: std.mem.Allocator,
    rank: u32,
    scale: f32,
    w_dtype: WeightDtype,
    round: RoundMode,
    sha256: [32]u8,
    digest: u64,
    resident_bytes: u64,
    active_blocks: u32,
    active_pairs: u32,
    uses_fused_proj: bool,
    output: CpuLoraPair = .{},
    mtp_linear: CpuLoraPair = .{},
    mtp_block: CpuBlockLoras = .{},
    blocks: []CpuBlockLoras = &.{},

    pub fn deinit(self: *CpuMistral5Lora) void {
        self.output.deinit(self.gpa);
        self.mtp_linear.deinit(self.gpa);
        self.mtp_block.deinit(self.gpa);
        for (self.blocks) |*b| b.deinit(self.gpa);
        if (self.blocks.len > 0) self.gpa.free(self.blocks);
        self.* = undefined;
    }
};

/// Matches `mistral5_weights.fuseSliced`: `pack != null and pack.?.trunk_codec == .fast6_g1 and dim % 128 == 0`.
pub fn packUsesFusedProj(c: *const m5_cfg.Config) bool {
    return c.pack != null and c.pack.?.trunk_codec == .fast6_g1 and (c.dim % 128 == 0);
}

const ResolvedSlot = union(enum) {
    output,
    mtp_linear,
    mtp_block: BlockTarget,
    block: struct { block_idx: u32, target: BlockTarget },
};

const SuffixKind = enum {
    attn_in_proj,
    attn_qkv_proj,
    attn_wq,
    attn_wk,
    attn_wv,
    attn_wo,
    attn_wo_gate,
    attn_w_beta,
    attn_w_decay,
    idx_wq_b,
    idx_wk,
    idx_weights_proj,
    dense_w1,
    dense_w2,
    moe_gate,
    moe_routed_down,
    moe_routed_up,
    moe_shared_w1,
    moe_shared_w2,
};

fn parseModuleSuffix(raw_s: []const u8) ?struct { kind: SuffixKind, hf_block_index_only: bool } {
    const s = if (std.mem.endsWith(u8, raw_s, ".weight")) raw_s[0 .. raw_s.len - ".weight".len] else raw_s;
    // Megatron / LayerStream suffixes
    if (std.mem.eql(u8, s, "attention.in_proj")) return .{ .kind = .attn_in_proj, .hf_block_index_only = false };
    if (std.mem.eql(u8, s, "attention.qkv_proj")) return .{ .kind = .attn_qkv_proj, .hf_block_index_only = false };
    if (std.mem.eql(u8, s, "attention.wq")) return .{ .kind = .attn_wq, .hf_block_index_only = false };
    if (std.mem.eql(u8, s, "attention.wk")) return .{ .kind = .attn_wk, .hf_block_index_only = false };
    if (std.mem.eql(u8, s, "attention.wv")) return .{ .kind = .attn_wv, .hf_block_index_only = false };
    if (std.mem.eql(u8, s, "attention.wo")) return .{ .kind = .attn_wo, .hf_block_index_only = false };
    if (std.mem.eql(u8, s, "attention.wo_gate")) return .{ .kind = .attn_wo_gate, .hf_block_index_only = false };
    if (std.mem.eql(u8, s, "attention.w_beta")) return .{ .kind = .attn_w_beta, .hf_block_index_only = false };
    if (std.mem.eql(u8, s, "attention.w_decay")) return .{ .kind = .attn_w_decay, .hf_block_index_only = false };
    if (std.mem.eql(u8, s, "attention.indexer.wq_b") or std.mem.eql(u8, s, "indexer.wq_b")) return .{ .kind = .idx_wq_b, .hf_block_index_only = false };
    if (std.mem.eql(u8, s, "attention.indexer.wk") or std.mem.eql(u8, s, "indexer.wk")) return .{ .kind = .idx_wk, .hf_block_index_only = false };
    if (std.mem.eql(u8, s, "attention.indexer.weights_proj") or std.mem.eql(u8, s, "indexer.weights_proj")) return .{ .kind = .idx_weights_proj, .hf_block_index_only = false };
    if (std.mem.eql(u8, s, "ffn.ffn.w1") or std.mem.eql(u8, s, "feed_forward.w1")) return .{ .kind = .dense_w1, .hf_block_index_only = false };
    if (std.mem.eql(u8, s, "ffn.ffn.w2") or std.mem.eql(u8, s, "feed_forward.w2")) return .{ .kind = .dense_w2, .hf_block_index_only = false };
    if (std.mem.eql(u8, s, "gate") or std.mem.eql(u8, s, "ffn.gate") or std.mem.eql(u8, s, "moe.gate")) return .{ .kind = .moe_gate, .hf_block_index_only = false };
    if (std.mem.eql(u8, s, "routed_expert_down_proj") or std.mem.eql(u8, s, "ffn.routed_expert_down_proj") or std.mem.eql(u8, s, "moe.routed_expert_down_proj")) return .{ .kind = .moe_routed_down, .hf_block_index_only = false };
    if (std.mem.eql(u8, s, "routed_expert_up_proj") or std.mem.eql(u8, s, "ffn.routed_expert_up_proj") or std.mem.eql(u8, s, "moe.routed_expert_up_proj")) return .{ .kind = .moe_routed_up, .hf_block_index_only = false };
    if (std.mem.eql(u8, s, "shared_experts.w1") or std.mem.eql(u8, s, "ffn.shared_experts.w1") or std.mem.eql(u8, s, "moe.shared_experts.w1") or std.mem.eql(u8, s, "feed_forward.shared_experts.w1")) return .{ .kind = .moe_shared_w1, .hf_block_index_only = false };
    if (std.mem.eql(u8, s, "shared_experts.w2") or std.mem.eql(u8, s, "ffn.shared_experts.w2") or std.mem.eql(u8, s, "moe.shared_experts.w2") or std.mem.eql(u8, s, "feed_forward.shared_experts.w2")) return .{ .kind = .moe_shared_w2, .hf_block_index_only = false };

    // HF 40-block aliases (`model.layers.<block_idx>.*`)
    if (std.mem.eql(u8, s, "self_attn.q_proj")) return .{ .kind = .attn_wq, .hf_block_index_only = true };
    if (std.mem.eql(u8, s, "self_attn.k_proj")) return .{ .kind = .attn_wk, .hf_block_index_only = true };
    if (std.mem.eql(u8, s, "self_attn.v_proj")) return .{ .kind = .attn_wv, .hf_block_index_only = true };
    if (std.mem.eql(u8, s, "self_attn.o_proj")) return .{ .kind = .attn_wo, .hf_block_index_only = true };
    if (std.mem.eql(u8, s, "mlp.gate")) return .{ .kind = .moe_gate, .hf_block_index_only = true };
    if (std.mem.eql(u8, s, "mlp.routed_expert_down_proj")) return .{ .kind = .moe_routed_down, .hf_block_index_only = true };
    if (std.mem.eql(u8, s, "mlp.routed_expert_up_proj")) return .{ .kind = .moe_routed_up, .hf_block_index_only = true };
    if (std.mem.eql(u8, s, "mlp.shared_experts.w1")) return .{ .kind = .moe_shared_w1, .hf_block_index_only = true };
    if (std.mem.eql(u8, s, "mlp.shared_experts.w2")) return .{ .kind = .moe_shared_w2, .hf_block_index_only = true };
    if (std.mem.eql(u8, s, "mlp.w1")) return .{ .kind = .dense_w1, .hf_block_index_only = true };
    if (std.mem.eql(u8, s, "mlp.w2")) return .{ .kind = .dense_w2, .hf_block_index_only = true };
    return null;
}

/// Validates that a `targets` manifest entry is a recognized Mistral 5 target suffix (or leaf suffix).
pub fn isSupportedTargetName(s: []const u8) bool {
    if (std.mem.eql(u8, s, "output") or std.mem.eql(u8, s, "lm_head") or std.mem.eql(u8, s, "mtp_linear")) return true;
    if (parseModuleSuffix(s) != null) return true;
    // Leaf names & wildcards from `--lora-targets` and HF PEFT `target_modules`
    for ([_][]const u8{
        "all",                   "*",
        "in_proj",               "qkv_proj",
        "wq",                    "wk",
        "wv",                    "wo",
        "wo_gate",               "w_beta",
        "w_decay",               "q_proj",
        "k_proj",                "v_proj",
        "o_proj",                "gate_proj",
        "up_proj",               "down_proj",
        "wq_b",                  "weights_proj",
        "w1",                    "w2",
        "gate",                  "routed_expert_down_proj",
        "routed_expert_up_proj",
    }) |leaf| {
        if (std.mem.eql(u8, s, leaf)) return true;
    }
    return false;
}

fn mapKindForLayer(mixer: m5_cfg.MixerType, ffn: m5_cfg.FfnType, has_indexer: bool, kind: SuffixKind) Error!BlockTarget {
    return switch (kind) {
        .attn_in_proj => if (mixer == .gdp) .gdp_in_proj else error.LoraUnsupportedTarget,
        .attn_wo_gate => if (mixer == .gdp) .gdp_wo_gate else error.LoraUnsupportedTarget,
        .attn_w_beta => if (mixer == .gdp) .gdp_w_beta else error.LoraUnsupportedTarget,
        .attn_w_decay => if (mixer == .gdp) .gdp_w_decay else error.LoraUnsupportedTarget,
        .attn_qkv_proj => if (mixer == .full_attention) .dsa_qkv_proj else error.LoraUnsupportedTarget,
        .idx_wq_b => if (mixer == .full_attention and has_indexer) .idx_wq_b else error.LoraUnsupportedTarget,
        .idx_wk => if (mixer == .full_attention and has_indexer) .idx_wk else error.LoraUnsupportedTarget,
        .idx_weights_proj => if (mixer == .full_attention and has_indexer) .idx_weights_proj else error.LoraUnsupportedTarget,
        .attn_wq => if (mixer == .gdp) .gdp_wq else .dsa_wq,
        .attn_wk => if (mixer == .gdp) .gdp_wk else .dsa_wk,
        .attn_wv => if (mixer == .gdp) .gdp_wv else .dsa_wv,
        .attn_wo => if (mixer == .gdp) .gdp_wo else .dsa_wo,
        .dense_w1 => if (ffn == .dense) .dense_w1 else error.LoraUnsupportedTarget,
        .dense_w2 => if (ffn == .dense) .dense_w2 else error.LoraUnsupportedTarget,
        .moe_gate => if (ffn == .moe) .moe_gate else error.LoraUnsupportedTarget,
        .moe_routed_down => if (ffn == .moe) .moe_routed_down else error.LoraUnsupportedTarget,
        .moe_routed_up => if (ffn == .moe) .moe_routed_up else error.LoraUnsupportedTarget,
        .moe_shared_w1 => if (ffn == .moe) .moe_shared_w1 else error.LoraUnsupportedTarget,
        .moe_shared_w2 => if (ffn == .moe) .moe_shared_w2 else error.LoraUnsupportedTarget,
    };
}

fn isAttentionKind(kind: SuffixKind) bool {
    return switch (kind) {
        .attn_in_proj, .attn_qkv_proj, .attn_wq, .attn_wk, .attn_wv, .attn_wo, .attn_wo_gate, .attn_w_beta, .attn_w_decay, .idx_wq_b, .idx_wk, .idx_weights_proj => true,
        else => false,
    };
}

fn stripWrapperPrefixes(raw_base: []const u8) []const u8 {
    var base = raw_base;
    while (true) {
        if (std.mem.startsWith(u8, base, "model.layers.") or
            std.mem.startsWith(u8, base, "model.language_model.layers.") or
            std.mem.startsWith(u8, base, "language_model.layers."))
        {
            break;
        }
        if (std.mem.startsWith(u8, base, "base_model.model.")) {
            base = base["base_model.model.".len..];
        } else if (std.mem.startsWith(u8, base, "model.language_model.")) {
            base = base["model.language_model.".len..];
        } else if (std.mem.startsWith(u8, base, "language_model.")) {
            base = base["language_model.".len..];
        } else if (std.mem.startsWith(u8, base, "model.")) {
            base = base["model.".len..];
        } else {
            break;
        }
    }
    return base;
}

fn isMtpKeyBase(raw_base: []const u8) bool {
    const base = stripWrapperPrefixes(raw_base);
    return std.mem.eql(u8, base, "mtp_linear") or
        std.mem.eql(u8, base, "mtp_linear.weight") or
        std.mem.startsWith(u8, base, "mtp_layers.0.");
}

fn resolveBaseKey(c: *const m5_cfg.Config, raw_base: []const u8) Error!ResolvedSlot {
    const base = stripWrapperPrefixes(raw_base);

    if (std.mem.eql(u8, base, "output") or std.mem.eql(u8, base, "lm_head") or
        std.mem.eql(u8, base, "output.weight") or std.mem.eql(u8, base, "lm_head.weight"))
    {
        return .output;
    }
    if (std.mem.eql(u8, base, "tok_embeddings") or std.mem.eql(u8, base, "embed_tokens") or
        std.mem.startsWith(u8, base, "tok_embeddings.") or std.mem.startsWith(u8, base, "embed_tokens.") or
        std.mem.startsWith(u8, base, "vision_encoder.") or std.mem.startsWith(u8, base, "patch_merger.") or
        std.mem.startsWith(u8, base, "vision_language_adapter."))
    {
        return error.LoraUnsupportedTarget;
    }
    if (std.mem.eql(u8, base, "mtp_linear") or std.mem.eql(u8, base, "mtp_linear.weight")) {
        if (c.mtp == null) return error.LoraUnsupportedTarget;
        return .mtp_linear;
    }
    if (std.mem.startsWith(u8, base, "mtp_layers.0.")) {
        if (c.mtp == null) return error.LoraUnsupportedTarget;
        const rest = base["mtp_layers.0.".len..];
        const parsed = parseModuleSuffix(rest) orelse return error.LoraUnsupportedTarget;
        const bt = try mapKindForLayer(.full_attention, if (c.mtp.?.is_moe) .moe else .dense, true, parsed.kind);
        return .{ .mtp_block = bt };
    }

    var rest: []const u8 = undefined;
    var prefix_is_model_layers = false;
    if (std.mem.startsWith(u8, base, "blocks.")) {
        rest = base["blocks.".len..];
    } else if (std.mem.startsWith(u8, base, "layers.")) {
        rest = base["layers.".len..];
    } else if (std.mem.startsWith(u8, base, "model.layers.")) {
        rest = base["model.layers.".len..];
        prefix_is_model_layers = true;
    } else if (std.mem.startsWith(u8, base, "model.language_model.layers.")) {
        rest = base["model.language_model.layers.".len..];
        prefix_is_model_layers = true;
    } else if (std.mem.startsWith(u8, base, "language_model.layers.")) {
        rest = base["language_model.layers.".len..];
        prefix_is_model_layers = true;
    } else {
        return error.LoraUnsupportedTarget;
    }

    const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return error.LoraUnsupportedTarget;
    const raw_idx = la.parseStrictIndex(rest[0..dot]) orelse return error.LoraUnsupportedTarget;
    const mod_str = rest[dot + 1 ..];
    const parsed = parseModuleSuffix(mod_str) orelse return error.LoraUnsupportedTarget;

    const layers = c.layerSlice();
    const sub_map = c.sublayerMap();

    var block_idx: u32 = undefined;
    if (parsed.hf_block_index_only) {
        if (!prefix_is_model_layers) return error.LoraUnsupportedTarget;
        if (raw_idx >= layers.len) return error.LoraLayerOutOfRange;
        block_idx = raw_idx;
    } else {
        // Megatron / LayerStream sublayer index (`0 .. c.n_sublayers - 1`), e.g. `57..71` on Nano!
        if (raw_idx >= sub_map.len) return error.LoraLayerOutOfRange;
        block_idx = sub_map[raw_idx];
        if (block_idx >= layers.len) return error.LoraLayerOutOfRange;
        const spec = layers[block_idx];
        if (isAttentionKind(parsed.kind)) {
            if (raw_idx != spec.mixer_sublayer) return error.LoraUnsupportedTarget;
        } else if (spec.ffn == .dense) {
            if (spec.ffn_sublayer == null or raw_idx != spec.ffn_sublayer.?) return error.LoraUnsupportedTarget;
        } else if (spec.ffn == .moe) {
            const ok_mix = (raw_idx == spec.mixer_sublayer);
            const ok_ffn = (spec.ffn_sublayer != null and raw_idx == spec.ffn_sublayer.?);
            if (!ok_mix and !ok_ffn) return error.LoraUnsupportedTarget;
        } else {
            return error.LoraUnsupportedTarget;
        }
    }

    const spec = layers[block_idx];
    const bt = try mapKindForLayer(spec.mixer, spec.ffn, spec.has_indexer, parsed.kind);
    return .{ .block = .{ .block_idx = block_idx, .target = bt } };
}

/// Returns `[in_dim, out_dim]` for a resolved Mistral 5 target on `c`.
pub fn slotDims(c: *const m5_cfg.Config, slot: ResolvedSlot) Error![2]usize {
    const d: usize = c.dim;
    if (d == 0) return error.LoraBadShape;

    switch (slot) {
        .output => {
            if (c.vocab_size == 0) return error.LoraBadShape;
            return .{ d, c.vocab_size };
        },
        .mtp_linear => return .{ std.math.mul(usize, 2, d) catch return error.LoraBadShape, d },
        .mtp_block => |bt| {
            const head = c.mtp orelse return error.LoraUnsupportedTarget;
            return blockTargetDims(c, head.dsa, bt);
        },
        .block => |b| return blockTargetDims(c, c.dsa, b.target),
    }
}

fn blockTargetDims(c: *const m5_cfg.Config, dsa_cfg: m5_cfg.DsaConfig, bt: BlockTarget) Error![2]usize {
    const d: usize = c.dim;
    const g = c.gdp;
    const qk_dim = std.math.mul(usize, g.n_qk_heads, g.qk_head_dim) catch return error.LoraBadShape;
    const v_dim = std.math.mul(usize, g.n_v_heads, g.v_head_dim) catch return error.LoraBadShape;
    const k_dim = std.math.mul(usize, qk_dim, g.num_householder) catch return error.LoraBadShape;
    const v_proj_dim = std.math.mul(usize, v_dim, g.num_householder) catch return error.LoraBadShape;
    const beta_dim = std.math.mul(usize, g.n_v_heads, g.num_householder) catch return error.LoraBadShape;
    const decay_dim: usize = g.n_v_heads;
    const gdp_in_total = qk_dim + k_dim + v_proj_dim + v_dim + decay_dim + beta_dim;

    const dsa_q = std.math.mul(usize, c.n_heads, c.head_dim) catch return error.LoraBadShape;
    const dsa_kv = std.math.mul(usize, c.n_kv_heads, c.head_dim) catch return error.LoraBadShape;
    const dsa_qkv = dsa_q + 2 * dsa_kv;
    const idx_q = std.math.mul(usize, dsa_cfg.n_heads, dsa_cfg.head_dim) catch return error.LoraBadShape;
    const idx_k: usize = dsa_cfg.head_dim;
    const idx_h: usize = dsa_cfg.n_heads;

    // Mistral 5 uses squared-ReLU (`relu^2`) FFNs (`mistral5_weights.zig:643-647`, `806-815`):
    // `w1` is `[n, dim]` (lora_a `[dim, r]`, lora_b `[r, n]`) and `w2` is `[dim, n]` (lora_a `[n, r]`, lora_b `[r, dim]`).
    const dense_n: usize = c.hidden_dim;
    const shared_n = std.math.mul(usize, c.moe.expert_hidden_dim, c.moe.num_shared_experts) catch return error.LoraBadShape;
    const lat: usize = c.moe.latent_dim;
    const n_exp: usize = c.moe.num_experts;

    const dims: [2]usize = switch (bt) {
        .gdp_in_proj => .{ d, gdp_in_total },
        .gdp_wq => .{ d, qk_dim },
        .gdp_wk => .{ d, k_dim },
        .gdp_wv => .{ d, v_proj_dim },
        .gdp_wo => .{ v_dim, d },
        .gdp_wo_gate => .{ d, v_dim },
        .gdp_w_beta => .{ d, beta_dim },
        .gdp_w_decay => .{ d, decay_dim },
        .dsa_qkv_proj => .{ d, dsa_qkv },
        .dsa_wq => .{ d, dsa_q },
        .dsa_wk => .{ d, dsa_kv },
        .dsa_wv => .{ d, dsa_kv },
        .dsa_wo => .{ dsa_q, d },
        .idx_wq_b => .{ d, idx_q },
        .idx_wk => .{ d, idx_k },
        .idx_weights_proj => .{ d, idx_h },
        .dense_w1 => .{ d, dense_n },
        .dense_w2 => .{ dense_n, d },
        .moe_gate => .{ d, n_exp },
        .moe_routed_down => .{ d, lat },
        .moe_routed_up => .{ lat, d },
        .moe_shared_w1 => .{ d, shared_n },
        .moe_shared_w2 => .{ shared_n, d },
    };
    if (dims[0] == 0 or dims[1] == 0) return error.LoraBadShape;
    return dims;
}

const BlockSpans = struct {
    pairs: [BlockTarget.count]la.PairSpan = @splat(.{}),
};

const ValidatedSpans = struct {
    output: la.PairSpan = .{},
    mtp_linear: la.PairSpan = .{},
    mtp_block: BlockSpans = .{},
    blocks: []BlockSpans,
    resident_bytes_upper: u64,
    block_count: u32,
    pair_count: u32,

    fn deinit(self: *ValidatedSpans, gpa: std.mem.Allocator) void {
        if (self.blocks.len > 0) gpa.free(self.blocks);
        self.* = undefined;
    }
};

fn validateConflictRules(bs: *const BlockSpans, uses_fused: bool) Error!void {
    if (!uses_fused) {
        if (bs.pairs[@backingInt(BlockTarget.gdp_in_proj)].a.present or
            bs.pairs[@backingInt(BlockTarget.dsa_qkv_proj)].a.present)
        {
            return error.LoraUnsupportedTarget;
        }
    }
    if (bs.pairs[@backingInt(BlockTarget.gdp_in_proj)].a.present) {
        for ([_]BlockTarget{ .gdp_wq, .gdp_wk, .gdp_wv, .gdp_wo_gate, .gdp_w_decay, .gdp_w_beta }) |t| {
            if (bs.pairs[@backingInt(t)].a.present) return error.LoraDuplicateTensor;
        }
    }
    if (bs.pairs[@backingInt(BlockTarget.dsa_qkv_proj)].a.present) {
        for ([_]BlockTarget{ .dsa_wq, .dsa_wk, .dsa_wv }) |t| {
            if (bs.pairs[@backingInt(t)].a.present) return error.LoraDuplicateTensor;
        }
    }
}

fn estimateBlockResidentUpper(c: *const m5_cfg.Config, dsa_cfg: m5_cfg.DsaConfig, bs: *const BlockSpans, rank: u64, elem_b: u64, uses_fused: bool) Error!u64 {
    var total: u64 = 0;
    for (std.enums.values(BlockTarget)) |t| {
        if (uses_fused) {
            switch (t) {
                .gdp_wq, .gdp_wk, .gdp_wv, .gdp_wo_gate, .gdp_w_decay, .gdp_w_beta => continue,
                .dsa_wq, .dsa_wk, .dsa_wv => continue,
                else => {},
            }
        }
        const ps = bs.pairs[@backingInt(t)];
        if (ps.a.present) {
            total +|= (@as(u64, ps.in_dim) + @as(u64, ps.out_dim)) * rank * elem_b;
        }
    }
    if (uses_fused) {
        var gdp_active: u64 = 0;
        for ([_]BlockTarget{ .gdp_wq, .gdp_wk, .gdp_wv, .gdp_wo_gate, .gdp_w_decay, .gdp_w_beta }) |t| {
            if (bs.pairs[@backingInt(t)].a.present) gdp_active += 1;
        }
        if (gdp_active > 0) {
            const dims = try blockTargetDims(c, dsa_cfg, .gdp_in_proj);
            const r_tot = gdp_active * rank;
            total +|= (@as(u64, dims[0]) + @as(u64, dims[1])) * r_tot * elem_b;
        }
        var dsa_active: u64 = 0;
        for ([_]BlockTarget{ .dsa_wq, .dsa_wk, .dsa_wv }) |t| {
            if (bs.pairs[@backingInt(t)].a.present) dsa_active += 1;
        }
        if (dsa_active > 0) {
            const dims = try blockTargetDims(c, dsa_cfg, .dsa_qkv_proj);
            const r_tot = dsa_active * rank;
            total +|= (@as(u64, dims[0]) + @as(u64, dims[1])) * r_tot * elem_b;
        }
    }
    return total;
}

fn validateHeaderForMistral5(
    gpa: std.mem.Allocator,
    c: *const m5_cfg.Config,
    mtp_active: bool,
    manifest: *const la.GenericManifest,
    hdr: *const bundle.SafetensorsHeader,
) Error!ValidatedSpans {
    if (c.n_blocks == 0) return error.LoraLayerOutOfRange;
    if (hdr.data_len > la.max_payload_bytes) return error.LoraHeaderMalformed;

    if (manifest.has_targets) {
        for (manifest.targets) |t_str| {
            if (!isSupportedTargetName(t_str)) return error.LoraUnsupportedTarget;
        }
    }
    if (manifest.has_adapter_layers) {
        for (manifest.adapter_layers) |li| {
            if (li >= c.n_sublayers) return error.LoraLayerOutOfRange;
        }
    }

    var c_eff = c.*;
    if (!mtp_active) c_eff.mtp = null;

    const blocks = try gpa.alloc(BlockSpans, c.n_blocks);
    errdefer gpa.free(blocks);
    @memset(blocks, .{});

    var out_span: la.PairSpan = .{};
    var mtp_lin_span: la.PairSpan = .{};
    var mtp_blk_span: BlockSpans = .{};

    const obj = hdr.object();
    const tensor_total = hdr.tensorCount();
    if (tensor_total == 0) return error.LoraEmptyAdapter;

    var intervals = try gpa.alloc(la.SpanInterval, tensor_total);
    defer gpa.free(intervals);
    var interval_idx: usize = 0;

    var it = obj.iterator();
    while (it.next()) |kv| {
        const key = kv.key_ptr.*;
        if (std.mem.eql(u8, key, "__metadata__")) {
            if (kv.value_ptr.* != .object) return error.LoraHeaderMalformed;
            continue;
        }
        const tv = kv.value_ptr.*;
        if (tv != .object) return error.LoraHeaderMalformed;

        const stripped = la.stripFactorSuffix(key) orelse return error.LoraUnsupportedTarget;
        // If MTP was disabled at CLI (`--no-mtp`) and adapter includes `mtp_*` tensors, validate against `c` (full MTP)
        // so malformed MTP shapes still fail closed, then skip binding them!
        const is_mtp_key = isMtpKeyBase(stripped.base);
        const cfg_for_key: *const m5_cfg.Config = if (is_mtp_key and !mtp_active and c.mtp != null) c else &c_eff;

        const slot = try resolveBaseKey(cfg_for_key, stripped.base);
        const dims = try slotDims(cfg_for_key, slot);

        // Always record into `mtp_lin_span` / `mtp_blk_span` even when `!mtp_active` so duplicate-tensor,
        // unpaired-factor, and fused-vs-unfused conflict checks always execute fail-closed.
        const pair_ptr: *la.PairSpan = switch (slot) {
            .output => &out_span,
            .mtp_linear => &mtp_lin_span,
            .mtp_block => |bt| &mtp_blk_span.pairs[@backingInt(bt)],
            .block => |b| &blocks[b.block_idx].pairs[@backingInt(b.target)],
        };

        intervals[interval_idx] = try la.recordValidatedFactorSpan(
            tv.object,
            hdr.data_len,
            dims[0],
            dims[1],
            manifest.rank,
            stripped.factor,
            stripped.peft,
            pair_ptr,
        );
        interval_idx += 1;
    }

    try la.verifyContiguousIntervals(intervals[0..interval_idx], hdr.data_len);

    if (out_span.a.present != out_span.b.present) return error.LoraUnpairedFactor;
    if (mtp_lin_span.a.present != mtp_lin_span.b.present) return error.LoraUnpairedFactor;
    for (mtp_blk_span.pairs) |ps| {
        if (ps.a.present != ps.b.present) return error.LoraUnpairedFactor;
    }
    const uses_fused = packUsesFusedProj(&c_eff);
    try validateConflictRules(&mtp_blk_span, uses_fused);
    const elem_b = manifest.w_dtype.elemBytes();
    const r_u64: u64 = manifest.rank;
    var resident_upper: u64 = 0;
    var pair_count: u32 = 0;
    var block_count: u32 = 0;

    if (out_span.a.present) {
        pair_count += 1;
        if (manifest.scale_f32 != 0.0) resident_upper +|= (@as(u64, out_span.in_dim) + @as(u64, out_span.out_dim)) * r_u64 * elem_b;
    }
    if (mtp_active and mtp_lin_span.a.present) {
        pair_count += 1;
        if (manifest.scale_f32 != 0.0) resident_upper +|= (@as(u64, mtp_lin_span.in_dim) + @as(u64, mtp_lin_span.out_dim)) * r_u64 * elem_b;
    }
    if (c_eff.mtp) |head| {
        for (mtp_blk_span.pairs) |ps| if (ps.a.present) {
            pair_count += 1;
        };
        if (manifest.scale_f32 != 0.0) {
            resident_upper +|= try estimateBlockResidentUpper(&c_eff, head.dsa, &mtp_blk_span, r_u64, elem_b, uses_fused);
        }
    }

    for (blocks) |*bs| {
        try validateConflictRules(bs, uses_fused);
        var blk_has = false;
        for (bs.pairs) |ps| {
            if (ps.a.present != ps.b.present) return error.LoraUnpairedFactor;
            if (ps.a.present) {
                blk_has = true;
                pair_count += 1;
            }
        }
        if (blk_has) {
            block_count += 1;
            if (manifest.scale_f32 != 0.0) {
                resident_upper +|= try estimateBlockResidentUpper(&c_eff, c_eff.dsa, bs, r_u64, elem_b, uses_fused);
            }
        }
    }

    if (pair_count == 0) return error.LoraEmptyAdapter;

    return .{
        .output = out_span,
        .mtp_linear = mtp_lin_span,
        .mtp_block = mtp_blk_span,
        .blocks = blocks,
        .resident_bytes_upper = resident_upper,
        .block_count = block_count,
        .pair_count = pair_count,
    };
}

pub fn probeHeader(
    gpa: std.mem.Allocator,
    io: std.Io,
    config: *const model.ModelConfig,
    dir_path: []const u8,
) Error!ProbeSummary {
    const c = m5_cfg.Config.ofPtr(config) orelse return error.LoraHeaderMalformed;
    var dir = std.Io.Dir.cwd().openDir(io, dir_path, .{}) catch return error.FileNotFound;
    defer dir.close(io);

    const raw_json = try la.readNoFollowFileAlloc(gpa, io, dir, la.manifest_filename, la.max_json_bytes);
    defer gpa.free(raw_json);
    var manifest = try la.parseGenericManifestJson(gpa, raw_json);
    defer manifest.deinit(gpa);

    const sf_file = try la.openWeightsSafetensorsFile(io, dir, manifest.layout);
    defer sf_file.close(io);
    var hdr = bundle.readSafetensorsHeaderFromOpenFile(gpa, io, sf_file, la.max_header_bytes) catch |e| return switch (e) {
        error.OutOfMemory => error.OutOfMemory,
        error.Missing => error.FileNotFound,
        error.Malformed => error.LoraHeaderMalformed,
    };
    defer hdr.deinit();

    manifest.resolveEffectiveWeightDtype(&hdr);
    // During `probeLora`, `config.stream_mtp_head` has not been finalized yet; upper-bound MTP LoRA bytes/pairs
    // whenever `c.mtp != null` and `--no-mtp` was not explicitly passed.
    const mtp_budget_active = c.mtp != null and (config.stream_mtp_head or (config.overrides.mtp orelse true));
    var vs = try validateHeaderForMistral5(gpa, c, mtp_budget_active, &manifest, &hdr);
    defer vs.deinit(gpa);

    const sha256: [32]u8 = if (manifest.sha256) |s| s else try la.streamSha256File(io, sf_file);
    const digest = la.computeLoraDigest(
        manifest.fmt_str,
        manifest.rank,
        manifest.scale_f32,
        manifest.w_dtype,
        manifest.round,
        &sha256,
        hdr.headerBytes(),
    );

    return .{
        .rank = manifest.rank,
        .scale = manifest.scale_f32,
        .w_dtype = manifest.w_dtype,
        .round = manifest.round,
        .sha256 = sha256,
        .digest = digest,
        .resident_bytes = vs.resident_bytes_upper,
        .layer_count = vs.block_count,
        .pair_count = vs.pair_count,
    };
}

fn decodeBlockLoras(
    gpa: std.mem.Allocator,
    c: *const m5_cfg.Config,
    dsa_cfg: m5_cfg.DsaConfig,
    payload: []const u8,
    bs: *const BlockSpans,
    rank: u32,
    scale_f32: f32,
    w_dtype: WeightDtype,
    uses_fused: bool,
) Error!CpuBlockLoras {
    var out: CpuBlockLoras = .{};
    errdefer out.deinit(gpa);

    for (std.enums.values(BlockTarget)) |t| {
        const ps = bs.pairs[@backingInt(t)];
        if (ps.a.present) {
            out.targets[@backingInt(t)] = try la.decodePairFromPayload(gpa, payload, ps, rank, scale_f32, w_dtype);
        }
    }

    if (uses_fused) {
        if (!out.targets[@backingInt(BlockTarget.gdp_in_proj)].present()) {
            const d: u32 = c.dim;
            const qk = (try blockTargetDims(c, dsa_cfg, .gdp_wq))[1];
            const kd = (try blockTargetDims(c, dsa_cfg, .gdp_wk))[1];
            const vd = (try blockTargetDims(c, dsa_cfg, .gdp_wv))[1];
            const og = (try blockTargetDims(c, dsa_cfg, .gdp_wo_gate))[1];
            const dc = (try blockTargetDims(c, dsa_cfg, .gdp_w_decay))[1];
            const bt = (try blockTargetDims(c, dsa_cfg, .gdp_w_beta))[1];
            out.fused_gdp_in_proj = try la.assembleFusedCpuPair(gpa, d, w_dtype, &.{
                .{ .out_dim = @intCast(qk), .pair = out.get(.gdp_wq) },
                .{ .out_dim = @intCast(kd), .pair = out.get(.gdp_wk) },
                .{ .out_dim = @intCast(vd), .pair = out.get(.gdp_wv) },
                .{ .out_dim = @intCast(og), .pair = out.get(.gdp_wo_gate) },
                .{ .out_dim = @intCast(dc), .pair = out.get(.gdp_w_decay) },
                .{ .out_dim = @intCast(bt), .pair = out.get(.gdp_w_beta) },
            });
        }
        if (!out.targets[@backingInt(BlockTarget.dsa_qkv_proj)].present()) {
            const d: u32 = c.dim;
            const qd = (try blockTargetDims(c, dsa_cfg, .dsa_wq))[1];
            const kv = (try blockTargetDims(c, dsa_cfg, .dsa_wk))[1];
            out.fused_dsa_qkv_proj = try la.assembleFusedCpuPair(gpa, d, w_dtype, &.{
                .{ .out_dim = @intCast(qd), .pair = out.get(.dsa_wq) },
                .{ .out_dim = @intCast(kv), .pair = out.get(.dsa_wk) },
                .{ .out_dim = @intCast(kv), .pair = out.get(.dsa_wv) },
            });
        }
    }
    return out;
}

pub fn loadCpu(
    gpa: std.mem.Allocator,
    io: std.Io,
    config: *const model.ModelConfig,
    dir_path: []const u8,
) Error!CpuMistral5Lora {
    const c = m5_cfg.Config.ofPtr(config) orelse return error.LoraHeaderMalformed;
    var dir = std.Io.Dir.cwd().openDir(io, dir_path, .{}) catch return error.FileNotFound;
    defer dir.close(io);

    const raw_json = try la.readNoFollowFileAlloc(gpa, io, dir, la.manifest_filename, la.max_json_bytes);
    defer gpa.free(raw_json);
    var manifest = try la.parseGenericManifestJson(gpa, raw_json);
    defer manifest.deinit(gpa);

    const sf_file = try la.openWeightsSafetensorsFile(io, dir, manifest.layout);
    defer sf_file.close(io);

    const computed_sha = try la.streamSha256File(io, sf_file);
    if (manifest.sha256) |expected_sha| {
        if (!std.mem.eql(u8, &computed_sha, &expected_sha)) return error.LoraChecksumMismatch;
    }

    var hdr = bundle.readSafetensorsHeaderFromOpenFile(gpa, io, sf_file, la.max_header_bytes) catch |e| return switch (e) {
        error.OutOfMemory => error.OutOfMemory,
        error.Missing => error.FileNotFound,
        error.Malformed => error.LoraHeaderMalformed,
    };
    defer hdr.deinit();

    manifest.resolveEffectiveWeightDtype(&hdr);
    const mtp_active = config.stream_mtp_head and c.mtp != null;
    var vs = try validateHeaderForMistral5(gpa, c, mtp_active, &manifest, &hdr);
    defer vs.deinit(gpa);

    const payload_len: usize = @intCast(hdr.data_len);
    const payload = try gpa.alloc(u8, payload_len);
    defer gpa.free(payload);
    if ((sf_file.readPositionalAll(io, payload, @intCast(hdr.data_start)) catch return error.LoraHeaderMalformed) != payload_len) {
        return error.LoraHeaderMalformed;
    }

    const uses_fused = packUsesFusedProj(c);
    var blocks_out = try gpa.alloc(CpuBlockLoras, c.n_blocks);
    var blocks_init: usize = 0;
    errdefer {
        for (blocks_out[0..blocks_init]) |*b| b.deinit(gpa);
        gpa.free(blocks_out);
    }

    var out_pair = try la.decodePairFromPayload(gpa, payload, vs.output, manifest.rank, manifest.scale_f32, manifest.w_dtype);
    errdefer out_pair.deinit(gpa);
    var mtp_lin_pair: CpuLoraPair = .{};
    errdefer mtp_lin_pair.deinit(gpa);
    var mtp_blk: CpuBlockLoras = .{};
    errdefer mtp_blk.deinit(gpa);
    if (mtp_active and c.mtp != null) {
        mtp_lin_pair = try la.decodePairFromPayload(gpa, payload, vs.mtp_linear, manifest.rank, manifest.scale_f32, manifest.w_dtype);
        mtp_blk = try decodeBlockLoras(gpa, c, c.mtp.?.dsa, payload, &vs.mtp_block, manifest.rank, manifest.scale_f32, manifest.w_dtype, uses_fused);
    } else {
        // Still validate payload finiteness fail-closed when MTP binding is skipped under `--no-mtp`.
        try la.validatePairFinite(payload, vs.mtp_linear, manifest.rank, manifest.w_dtype);
        for (vs.mtp_block.pairs) |ps| {
            try la.validatePairFinite(payload, ps, manifest.rank, manifest.w_dtype);
        }
    }

    var resident_bytes: u64 = out_pair.residentBytes() + mtp_lin_pair.residentBytes() + mtp_blk.residentBytes(uses_fused);
    var active_pairs: u32 = (if (out_pair.present()) @as(u32, 1) else 0) +
        (if (mtp_lin_pair.present()) @as(u32, 1) else 0) +
        mtp_blk.activePairCount(uses_fused);
    var active_blocks: u32 = 0;

    for (vs.blocks, 0..) |*bs, i| {
        blocks_out[i] = try decodeBlockLoras(gpa, c, c.dsa, payload, bs, manifest.rank, manifest.scale_f32, manifest.w_dtype, uses_fused);
        blocks_init += 1;
        const n_p = blocks_out[i].activePairCount(uses_fused);
        if (n_p > 0) {
            active_blocks += 1;
            active_pairs += n_p;
            resident_bytes += blocks_out[i].residentBytes(uses_fused);
        }
    }

    const digest = la.computeLoraDigest(
        manifest.fmt_str,
        manifest.rank,
        manifest.scale_f32,
        manifest.w_dtype,
        manifest.round,
        &computed_sha,
        hdr.headerBytes(),
    );

    return .{
        .gpa = gpa,
        .rank = manifest.rank,
        .scale = manifest.scale_f32,
        .w_dtype = manifest.w_dtype,
        .round = manifest.round,
        .sha256 = computed_sha,
        .digest = digest,
        .resident_bytes = resident_bytes,
        .active_blocks = active_blocks,
        .active_pairs = active_pairs,
        .uses_fused_proj = uses_fused,
        .output = out_pair,
        .mtp_linear = mtp_lin_pair,
        .mtp_block = mtp_blk,
        .blocks = blocks_out,
    };
}

test "mistral5_lora resolves Megatron 72-sublayer keys, bare Shortcut MoE targets, squared-ReLU shapes, and fused projections" {
    const t = std.testing;
    const fixtures = @import("mistral5_fixtures.zig");
    var mc: model.ModelConfig = .{ .model_type = "mistral5", .stream_mtp_head = true };
    var own = try m5_cfg.Config.parseParamsJson(t.allocator, fixtures.config);
    defer own.deinit(t.allocator);
    // Simulate STQ fast6_g1 pack so `packUsesFusedProj` synthesizes `fused_gdp_in_proj` and `fused_dsa_qkv_proj`.
    own.pack = .{ .trunk_codec = .fast6_g1 };
    m5_cfg.Config.set(&mc, own);
    const c = m5_cfg.Config.ofPtr(&mc).?;

    // Block 0: GDP sublayer 0 + Dense FFN sublayer 1 (`M-`)
    try t.expectEqual(@as(u32, 0), (try resolveBaseKey(c, "layers.0.attention.wq")).block.block_idx);
    try t.expectEqual(BlockTarget.gdp_wq, (try resolveBaseKey(c, "layers.0.attention.wq")).block.target);
    try t.expectEqual(@as(u32, 0), (try resolveBaseKey(c, "layers.1.ffn.ffn.w1")).block.block_idx);
    try t.expectEqual(BlockTarget.dense_w1, (try resolveBaseKey(c, "layers.1.ffn.ffn.w1")).block.target);
    // Squared-ReLU w1 is [dim, hidden_dim], NOT 2*hidden_dim.
    try t.expectEqual([2]usize{ c.dim, c.hidden_dim }, try slotDims(c, try resolveBaseKey(c, "layers.1.ffn.ffn.w1")));

    // Find first MoE GDP block and first DSA block dynamically from fixture layout.
    var moe_blk_idx: u32 = 0;
    var moe_mix_sub: u32 = 0;
    var dsa_blk_idx: u32 = 0;
    var dsa_mix_sub: u32 = 0;
    for (c.layerSlice(), 0..) |sp, bi| {
        if (sp.ffn == .moe and sp.mixer == .gdp and moe_mix_sub == 0) {
            moe_blk_idx = @intCast(bi);
            moe_mix_sub = sp.mixer_sublayer;
        }
        if (sp.mixer == .full_attention and sp.has_indexer and dsa_mix_sub == 0) {
            dsa_blk_idx = @intCast(bi);
            dsa_mix_sub = sp.mixer_sublayer;
        }
    }
    var key_buf: [128]u8 = undefined;
    // Bare `layers.<mix>.gate` and `layers.<mix>.shared_experts.w1` emitted by `mistral5_mlx.py`
    const gate_key = try std.fmt.bufPrint(&key_buf, "layers.{d}.gate", .{moe_mix_sub});
    const r_gate = try resolveBaseKey(c, gate_key);
    try t.expectEqual(moe_blk_idx, r_gate.block.block_idx);
    try t.expectEqual(BlockTarget.moe_gate, r_gate.block.target);
    try t.expectEqual([2]usize{ c.dim, c.moe.num_experts }, try slotDims(c, r_gate));

    const sh_key = try std.fmt.bufPrint(&key_buf, "blocks.{d}.shared_experts.w1", .{moe_mix_sub});
    const r_sh = try resolveBaseKey(c, sh_key);
    try t.expectEqual(moe_blk_idx, r_sh.block.block_idx);
    try t.expectEqual(BlockTarget.moe_shared_w1, r_sh.block.target);
    try t.expectEqual([2]usize{ c.dim, c.moe.expert_hidden_dim * c.moe.num_shared_experts }, try slotDims(c, r_sh));

    const idx_key = try std.fmt.bufPrint(&key_buf, "layers.{d}.attention.indexer.weights_proj", .{dsa_mix_sub});
    const r_idx = try resolveBaseKey(c, idx_key);
    try t.expectEqual(dsa_blk_idx, r_idx.block.block_idx);
    try t.expectEqual(BlockTarget.idx_weights_proj, r_idx.block.target);

    // VLM `model.language_model.layers.` wrapper and PEFT-wrapped MTP keys resolve cleanly.
    const vlm_gate = try std.fmt.bufPrint(&key_buf, "model.language_model.layers.{d}.gate", .{moe_mix_sub});
    const r_vlm = try resolveBaseKey(c, vlm_gate);
    try t.expectEqual(moe_blk_idx, r_vlm.block.block_idx);
    try t.expectEqual(BlockTarget.moe_gate, r_vlm.block.target);
    // HF block-indexed suffixes preserve VLM layer wrappers and reject bare `layers.` / `blocks.`.
    const hf_vlm_gdp = try std.fmt.bufPrint(&key_buf, "model.language_model.layers.{d}.self_attn.q_proj", .{moe_blk_idx});
    const r_hf_vlm_gdp = try resolveBaseKey(c, hf_vlm_gdp);
    try t.expectEqual(moe_blk_idx, r_hf_vlm_gdp.block.block_idx);
    try t.expectEqual(BlockTarget.gdp_wq, r_hf_vlm_gdp.block.target);
    const hf_peft_vlm_dsa = try std.fmt.bufPrint(&key_buf, "base_model.model.model.language_model.layers.{d}.self_attn.q_proj", .{dsa_blk_idx});
    const r_hf_peft_vlm_dsa = try resolveBaseKey(c, hf_peft_vlm_dsa);
    try t.expectEqual(dsa_blk_idx, r_hf_peft_vlm_dsa.block.block_idx);
    try t.expectEqual(BlockTarget.dsa_wq, r_hf_peft_vlm_dsa.block.target);
    const hf_peft_lm_dsa = try std.fmt.bufPrint(&key_buf, "base_model.model.language_model.layers.{d}.self_attn.q_proj", .{dsa_blk_idx});
    const r_hf_peft_lm_dsa = try resolveBaseKey(c, hf_peft_lm_dsa);
    try t.expectEqual(dsa_blk_idx, r_hf_peft_lm_dsa.block.block_idx);
    try t.expectEqual(BlockTarget.dsa_wq, r_hf_peft_lm_dsa.block.target);
    const bare_hf_layers = try std.fmt.bufPrint(&key_buf, "layers.{d}.self_attn.q_proj", .{moe_blk_idx});
    try @import("../test_expect.zig").expectError(error.LoraUnsupportedTarget, resolveBaseKey(c, bare_hf_layers));
    const bare_hf_blocks = try std.fmt.bufPrint(&key_buf, "blocks.{d}.self_attn.q_proj", .{moe_blk_idx});
    try @import("../test_expect.zig").expectError(error.LoraUnsupportedTarget, resolveBaseKey(c, bare_hf_blocks));
    try t.expect(isMtpKeyBase("base_model.model.mtp_linear"));
    try t.expect(isMtpKeyBase("model.language_model.mtp_layers.0.attention.wq"));

    // End-to-end `probeHeader` + `loadCpu` with fused GDP (`wq` + `wo_gate`) and bare `gate`.
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const r: usize = 2;
    const d: usize = c.dim;
    const qk_dim: usize = c.gdp.n_qk_heads * c.gdp.qk_head_dim;
    const n_exp: usize = c.moe.num_experts;

    const a1_len = d * r;
    const b1_len = r * qk_dim;
    const a2_len = d * r;
    const b2_len = r * n_exp;
    const total_f32 = a1_len + b1_len + a2_len + b2_len;
    const payload = try t.allocator.alloc(f32, total_f32);
    defer t.allocator.free(payload);
    for (payload, 0..) |*v, i| v.* = @as(f32, @floatFromInt((i % 17) + 1)) * 0.01;
    const pbytes = std.mem.sliceAsBytes(payload);

    const o1 = a1_len * 4;
    const o2 = o1 + b1_len * 4;
    const o3 = o2 + a2_len * 4;
    const o4 = o3 + b2_len * 4;

    const hdr_json = try std.fmt.allocPrint(
        t.allocator,
        "{{\"layers.{d}.attention.wq.lora_a\":{{\"dtype\":\"F32\",\"shape\":[{d},{d}],\"data_offsets\":[0,{d}]}}," ++
            "\"layers.{d}.attention.wq.lora_b\":{{\"dtype\":\"F32\",\"shape\":[{d},{d}],\"data_offsets\":[{d},{d}]}}," ++
            "\"layers.{d}.gate.lora_a\":{{\"dtype\":\"F32\",\"shape\":[{d},{d}],\"data_offsets\":[{d},{d}]}}," ++
            "\"layers.{d}.gate.lora_b\":{{\"dtype\":\"F32\",\"shape\":[{d},{d}],\"data_offsets\":[{d},{d}]}}}}",
        .{
            moe_mix_sub, d,           r,           o1,
            moe_mix_sub, r,           qk_dim,      o1,
            o2,          moe_mix_sub, d,           r,
            o2,          o3,          moe_mix_sub, r,
            n_exp,       o3,          o4,
        },
    );
    defer t.allocator.free(hdr_json);

    var sf_buf = std.ArrayList(u8).empty;
    defer sf_buf.deinit(t.allocator);
    var hlen_le: [8]u8 = undefined;
    std.mem.writeInt(u64, &hlen_le, hdr_json.len, .little);
    try sf_buf.appendSlice(t.allocator, &hlen_le);
    try sf_buf.appendSlice(t.allocator, hdr_json);
    try sf_buf.appendSlice(t.allocator, pbytes);

    var sha: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(sf_buf.items, &sha, .{});
    const sha_hex = std.fmt.bytesToHex(sha, .lower);

    const cfg_json = try std.fmt.allocPrint(
        t.allocator,
        "{{\"format\":\"layerstream-sushi-wide1\",\"rank\":2,\"alpha\":4.0,\"scale\":2.0,\"weight_dtype\":\"float32\",\"lora_round\":\"sushi\",\"adapter_sha256\":\"{s}\",\"targets\":[\"attention.wq\",\"gate\"]}}",
        .{&sha_hex},
    );
    defer t.allocator.free(cfg_json);

    try tmp.dir.writeFile(t.io, .{ .sub_path = "adapter_config.json", .data = cfg_json });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "adapter.safetensors", .data = sf_buf.items });

    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_path = dir_buf[0..try tmp.dir.realPath(t.io, &dir_buf)];

    const pr = try probeHeader(t.allocator, t.io, &mc, dir_path);
    try t.expectEqual(@as(u32, 2), pr.rank);
    try t.expectEqual(@as(u32, 1), pr.layer_count);
    try t.expectEqual(@as(u32, 2), pr.pair_count);
    try t.expect(pr.resident_bytes > 0);

    var loaded = try loadCpu(t.allocator, t.io, &mc, dir_path);
    defer loaded.deinit();
    try t.expect(loaded.uses_fused_proj);
    try t.expectEqual(@as(u32, 1), loaded.active_blocks);
    try t.expectEqual(@as(u32, 2), loaded.active_pairs);
    try t.expect(loaded.blocks[moe_blk_idx].effectiveGdpInProj() != null);
    try t.expect(loaded.blocks[moe_blk_idx].get(.moe_gate) != null);
}

test "mistral5_lora: --no-mtp skips wrapped mtp_linear cleanly and still rejects NaN payloads" {
    const t = std.testing;
    const fixtures = @import("mistral5_fixtures.zig");
    var mc: model.ModelConfig = .{ .model_type = "mistral5", .stream_mtp_head = false };
    mc.overrides.mtp = false;
    var own = try m5_cfg.Config.parseParamsJson(t.allocator, fixtures.config);
    defer own.deinit(t.allocator);
    m5_cfg.Config.set(&mc, own);

    const c = m5_cfg.Config.ofPtr(&mc).?;
    if (c.mtp == null) return;

    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();

    const r: usize = 2;
    const in_d: usize = c.dim * 2;
    const out_d: usize = c.dim;
    const out_vocab: usize = c.vocab_size;
    const mtp_a_len = r * in_d;
    const mtp_b_len = r * out_d;
    const lm_a_len = r * c.dim;
    const lm_b_len = r * out_vocab;
    const total_f32 = mtp_a_len + mtp_b_len + lm_a_len + lm_b_len;
    const payload = try t.allocator.alloc(f32, total_f32);
    defer t.allocator.free(payload);
    @memset(payload, 0.05);

    const o1 = mtp_a_len * 4;
    const o2 = o1 + mtp_b_len * 4;
    const o3 = o2 + lm_a_len * 4;
    const o4 = o3 + lm_b_len * 4;
    const hdr_json = try std.fmt.allocPrint(
        t.allocator,
        "{{\"base_model.model.mtp_linear.lora_A.weight\":{{\"dtype\":\"F32\",\"shape\":[{d},{d}],\"data_offsets\":[0,{d}]}}," ++
            "\"base_model.model.mtp_linear.lora_B.weight\":{{\"dtype\":\"F32\",\"shape\":[{d},{d}],\"data_offsets\":[{d},{d}]}}," ++
            "\"base_model.model.output.lora_A.weight\":{{\"dtype\":\"F32\",\"shape\":[{d},{d}],\"data_offsets\":[{d},{d}]}}," ++
            "\"base_model.model.output.lora_B.weight\":{{\"dtype\":\"F32\",\"shape\":[{d},{d}],\"data_offsets\":[{d},{d}]}}}}",
        .{ r, in_d, o1, out_d, r, o1, o2, r, c.dim, o2, o3, out_vocab, r, o3, o4 },
    );
    defer t.allocator.free(hdr_json);

    var sf_buf = std.ArrayList(u8).empty;
    defer sf_buf.deinit(t.allocator);
    var hlen_le: [8]u8 = undefined;
    std.mem.writeInt(u64, &hlen_le, hdr_json.len, .little);
    try sf_buf.appendSlice(t.allocator, &hlen_le);
    try sf_buf.appendSlice(t.allocator, hdr_json);
    try sf_buf.appendSlice(t.allocator, std.mem.sliceAsBytes(payload));

    try tmp.dir.writeFile(t.io, .{ .sub_path = "adapter_config.json", .data = "{\"peft_type\":\"LORA\",\"r\":2,\"lora_alpha\":4}" });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "adapter_model.safetensors", .data = sf_buf.items });

    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_path = dir_buf[0..try tmp.dir.realPath(t.io, &dir_buf)];

    const pr = try probeHeader(t.allocator, t.io, &mc, dir_path);
    try t.expectEqual(@as(u32, 1), pr.pair_count);
    try t.expectEqual(@as(u64, (c.dim + out_vocab) * r * 4), pr.resident_bytes);

    var loaded = try loadCpu(t.allocator, t.io, &mc, dir_path);
    defer loaded.deinit();
    try t.expectEqual(@as(u32, 1), loaded.active_pairs);
    try t.expect(loaded.output.present());
    try t.expect(!loaded.mtp_linear.present());

    // Inject NaN into skipped MTP payload -> must still fail closed.
    payload[0] = std.math.nan(f32);
    sf_buf.clearRetainingCapacity();
    try sf_buf.appendSlice(t.allocator, &hlen_le);
    try sf_buf.appendSlice(t.allocator, hdr_json);
    try sf_buf.appendSlice(t.allocator, std.mem.sliceAsBytes(payload));
    try tmp.dir.writeFile(t.io, .{ .sub_path = "adapter_model.safetensors", .data = sf_buf.items });
    try @import("../test_expect.zig").expectError(error.LoraNonFiniteWeight, loadCpu(t.allocator, t.io, &mc, dir_path));
}
