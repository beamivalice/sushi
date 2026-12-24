//! Muse-Glimmer-1.5 weight loader over `src/dense_linear.zig`:
//! auto-detects per-tensor format from safetensors (`*.weight` -> `.bf16`,
//! `*.weight_packed` + `*.weight_scale` + `*.weight_offset` -> `.qad_int4`)
//! so BF16 and Meta QAD INT4 checkpoints load zero-copy through the exact same code!
//!
//! `embed_tokens` stays RAW on disk/GPU (never folds `embed_norm` — DFlash-2 needs raw embeddings).
const std = @import("std");
const api = @import("../tensor/api.zig");
const dense_linear = @import("../dense_linear.zig");
const qad_int4 = @import("../qad_int4.zig");
const model_weights = @import("../model_weights.zig");
const cfg = @import("glimmer_config.zig");

pub const Arr = api.Arr;
pub const Linear = dense_linear.Linear;
pub const Config = cfg.Config;

pub const LayerWeights = struct {
    input_layernorm: Arr = api.none,
    post_attention_layernorm: Arr = api.none,
    pre_feedforward_layernorm: Arr = api.none,
    post_feedforward_layernorm: Arr = api.none,

    q_proj: Linear,
    gate_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,

    mlp_gate_proj: Linear,
    mlp_up_proj: Linear,
    mlp_down_proj: Linear,

    pub fn deinit(self: *LayerWeights) void {
        api.free(self.input_layernorm);
        api.free(self.post_attention_layernorm);
        api.free(self.pre_feedforward_layernorm);
        api.free(self.post_feedforward_layernorm);
        self.q_proj.deinit();
        self.gate_proj.deinit();
        self.k_proj.deinit();
        self.v_proj.deinit();
        self.o_proj.deinit();
        self.mlp_gate_proj.deinit();
        self.mlp_up_proj.deinit();
        self.mlp_down_proj.deinit();
    }

    pub fn byteSize(self: *const LayerWeights) u64 {
        var total: u64 = 0;
        for ([_]Arr{ self.input_layernorm, self.post_attention_layernorm, self.pre_feedforward_layernorm, self.post_feedforward_layernorm }) |a| {
            if (a.ctx != null) total += @as(u64, api.size(a)) * @as(u64, api.itemsize(a));
        }
        total += self.q_proj.byteSize();
        total += self.gate_proj.byteSize();
        total += self.k_proj.byteSize();
        total += self.v_proj.byteSize();
        total += self.o_proj.byteSize();
        total += self.mlp_gate_proj.byteSize();
        total += self.mlp_up_proj.byteSize();
        total += self.mlp_down_proj.byteSize();
        return total;
    }
};

pub const GlimmerWeights = struct {
    allocator: std.mem.Allocator,
    embed_tokens: Linear,
    norm: Arr,
    lm_head: Linear,
    layers: []LayerWeights,
    has_qad_int4: bool = false,

    pub fn init(allocator: std.mem.Allocator, c: *const Config, w: *model_weights.Weights) !GlimmerWeights {
        const prefix = detectPrefix(w, c.weightPrefix());
        var has_qad = false;

        var embed = try loadLinear(w, prefix, "embed_tokens", c.vocab_size, c.hidden_size, &has_qad);
        errdefer embed.deinit();

        const norm = try loadNorm(w, prefix, "norm", c.hidden_size);
        errdefer api.free(norm);

        var lm_head = loadLinearRoot(w, "lm_head", c.vocab_size, c.hidden_size, &has_qad) catch |err| blk: {
            if (err != error.GlimmerMissingWeight) return err;
            break :blk try loadLinear(w, prefix, "lm_head", c.vocab_size, c.hidden_size, &has_qad);
        };
        errdefer lm_head.deinit();

        const layers = try allocator.alloc(LayerWeights, c.num_hidden_layers);
        var loaded_layers: usize = 0;
        errdefer {
            for (layers[0..loaded_layers]) |*l| l.deinit();
            allocator.free(layers);
        }

        const q_dim = c.num_attention_heads * c.head_dim;
        const kv_dim = c.num_key_value_heads * c.head_dim;

        for (0..c.num_hidden_layers) |li| {
            var lp_buf: [128]u8 = undefined;
            const lp = try std.fmt.bufPrint(&lp_buf, "{s}.layers.{d}", .{ prefix, li });

            const in_ln = try loadNorm(w, lp, "input_layernorm", c.hidden_size);
            errdefer api.free(in_ln);
            const post_attn_ln = try loadNorm(w, lp, "post_attention_layernorm", c.hidden_size);
            errdefer api.free(post_attn_ln);
            const pre_ff_ln = try loadNorm(w, lp, "pre_feedforward_layernorm", c.hidden_size);
            errdefer api.free(pre_ff_ln);
            const post_ff_ln = try loadNorm(w, lp, "post_feedforward_layernorm", c.hidden_size);
            errdefer api.free(post_ff_ln);

            var q_proj = try loadLinear(w, lp, "self_attn.q_proj", q_dim, c.hidden_size, &has_qad);
            errdefer q_proj.deinit();
            var gate_proj = try loadLinear(w, lp, "self_attn.gate_proj", q_dim, c.hidden_size, &has_qad);
            errdefer gate_proj.deinit();
            var k_proj = try loadLinear(w, lp, "self_attn.k_proj", kv_dim, c.hidden_size, &has_qad);
            errdefer k_proj.deinit();
            var v_proj = try loadLinear(w, lp, "self_attn.v_proj", kv_dim, c.hidden_size, &has_qad);
            errdefer v_proj.deinit();
            var o_proj = try loadLinear(w, lp, "self_attn.o_proj", c.hidden_size, q_dim, &has_qad);
            errdefer o_proj.deinit();

            var mlp_gate = try loadLinear(w, lp, "mlp.gate_proj", c.intermediate_size, c.hidden_size, &has_qad);
            errdefer mlp_gate.deinit();
            var mlp_up = try loadLinear(w, lp, "mlp.up_proj", c.intermediate_size, c.hidden_size, &has_qad);
            errdefer mlp_up.deinit();
            var mlp_down = try loadLinear(w, lp, "mlp.down_proj", c.hidden_size, c.intermediate_size, &has_qad);
            errdefer mlp_down.deinit();

            layers[li] = .{
                .input_layernorm = in_ln,
                .post_attention_layernorm = post_attn_ln,
                .pre_feedforward_layernorm = pre_ff_ln,
                .post_feedforward_layernorm = post_ff_ln,
                .q_proj = q_proj,
                .gate_proj = gate_proj,
                .k_proj = k_proj,
                .v_proj = v_proj,
                .o_proj = o_proj,
                .mlp_gate_proj = mlp_gate,
                .mlp_up_proj = mlp_up,
                .mlp_down_proj = mlp_down,
            };
            loaded_layers += 1;
        }

        return .{
            .allocator = allocator,
            .embed_tokens = embed,
            .norm = norm,
            .lm_head = lm_head,
            .layers = layers,
            .has_qad_int4 = has_qad,
        };
    }

    pub fn deinit(self: *GlimmerWeights) void {
        self.embed_tokens.deinit();
        api.free(self.norm);
        self.lm_head.deinit();
        for (self.layers) |*l| l.deinit();
        self.allocator.free(self.layers);
        self.layers = &.{};
    }

    pub fn byteSize(self: *const GlimmerWeights) u64 {
        var total: u64 = self.embed_tokens.byteSize() + self.lm_head.byteSize();
        if (self.norm.ctx != null) total += @as(u64, api.size(self.norm)) * @as(u64, api.itemsize(self.norm));
        for (self.layers) |*l| total += l.byteSize();
        return total;
    }
};

fn detectPrefix(w: *const model_weights.Weights, preferred: []const u8) []const u8 {
    const candidates = [_][]const u8{ preferred, "model.language_model", "language_model.model", "model" };
    for (candidates) |p| {
        var buf: [192]u8 = undefined;
        const k_bf = std.fmt.bufPrint(&buf, "{s}.embed_tokens.weight", .{p}) catch continue;
        if (w.get(k_bf) != null) return p;
        const k_qad = std.fmt.bufPrint(&buf, "{s}.embed_tokens.weight_packed", .{p}) catch continue;
        if (w.get(k_qad) != null) return p;
    }
    return preferred;
}

fn loadNorm(w: *model_weights.Weights, prefix: []const u8, name: []const u8, expected_dim: u32) !Arr {
    var buf: [256]u8 = undefined;
    const key = try std.fmt.bufPrint(&buf, "{s}.{s}.weight", .{ prefix, name });
    const raw = w.get(key) orelse return error.GlimmerMissingWeight;
    const sh = api.getShape(raw);
    if (sh.len != 1 or @as(u32, @intCast(sh[0])) != expected_dim) return error.GlimmerWeightShapeMismatch;
    if (api.dtype(raw) == .bfloat16) return api.retain(raw);
    return api.astype(raw, .bfloat16);
}

fn loadLinearRoot(w: *model_weights.Weights, name: []const u8, expected_n: u32, expected_k: u32, has_qad: *bool) !Linear {
    return loadLinearByStem(w, name, expected_n, expected_k, has_qad);
}

fn loadLinear(w: *model_weights.Weights, prefix: []const u8, name: []const u8, expected_n: u32, expected_k: u32, has_qad: *bool) !Linear {
    var buf: [256]u8 = undefined;
    const stem = try std.fmt.bufPrint(&buf, "{s}.{s}", .{ prefix, name });
    return loadLinearByStem(w, stem, expected_n, expected_k, has_qad);
}

fn loadLinearByStem(w: *model_weights.Weights, stem: []const u8, expected_n: u32, expected_k: u32, has_qad: *bool) !Linear {
    var k_pk_buf: [288]u8 = undefined;
    var k_sc_buf: [288]u8 = undefined;
    var k_off_buf: [288]u8 = undefined;
    const k_pk = try std.fmt.bufPrint(&k_pk_buf, "{s}.weight_packed", .{stem});
    if (w.get(k_pk)) |pk_raw| {
        const k_sc = try std.fmt.bufPrint(&k_sc_buf, "{s}.weight_scale", .{stem});
        const k_off = try std.fmt.bufPrint(&k_off_buf, "{s}.weight_offset", .{stem});
        const sc_raw = w.get(k_sc) orelse return error.GlimmerMissingWeight;
        const off_raw = w.get(k_off) orelse return error.GlimmerMissingWeight;
        const pk = try api.retain(pk_raw);
        errdefer api.free(pk);
        const sc = if (api.dtype(sc_raw) == .float16) try api.retain(sc_raw) else try api.astype(sc_raw, .float16);
        errdefer api.free(sc);
        const off = if (api.dtype(off_raw) == .float16) try api.retain(off_raw) else try api.astype(off_raw, .float16);
        errdefer api.free(off);
        const qw = try qad_int4.Weight.init(pk, sc, off);
        if (qw.n != expected_n or qw.k != expected_k) {
            var tmp = qw;
            tmp.deinit();
            return error.GlimmerWeightShapeMismatch;
        }
        has_qad.* = true;
        return .{ .qad_int4 = qw };
    }

    const k_w = try std.fmt.bufPrint(&k_pk_buf, "{s}.weight", .{stem});
    const w_raw = w.get(k_w) orelse return error.GlimmerMissingWeight;
    const w_arr = if (api.dtype(w_raw) == .bfloat16) try api.retain(w_raw) else try api.astype(w_raw, .bfloat16);
    errdefer api.free(w_arr);
    const bw = try dense_linear.Bf16Weight.init(w_arr);
    if (bw.n != expected_n or bw.k != expected_k) {
        var tmp = bw;
        tmp.deinit();
        return error.GlimmerWeightShapeMismatch;
    }
    return .{ .bf16 = bw };
}
