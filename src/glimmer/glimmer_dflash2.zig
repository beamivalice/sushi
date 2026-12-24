//! Self-contained Sushi Cooler DFlash-2 speculative drafter for Muse-Glimmer-1.5
//! (BF16 `Muse-Glimmer-1.5-30B-assistant` and Meta QAD INT4 `Muse-Glimmer-1.5-30B-INT4-assistant`).
//!
//! Architecture:
//! - Target taps `[1, 13, 25, 37, 49]` concatenated -> `fc` (`dense_linear.Linear`) -> `hidden_norm` (RMSNorm).
//! - 5 bidirectional SWA-2048 decoder layers (`is_causal = false`, `H = 6656`, `inter = 19968`,
//!   `32 Q / 8 KV`, `D = 128`, per-head `q_norm`/`k_norm`, half-split RoPE `theta = 500k`), each with:
//!   - Dynamic grouped causal convolutions (`attention_conv`, `mlp_conv`; `k = 2`, `g = 16`),
//!   - Bidirectional SWA-2048 attention attending to `[kv_ring, block_kv]` (BF16 ring cache, zero KV pollution),
//!   - SwiGLU MLP via `dense_linear.projectShared([gate, up])` + `down.project(...)`.
//! - Shared target raw un-normed `embed_tokens` (`dense_linear.Linear.embedGather`, NO `embed_norm`!)
//!   over `[last_accepted_tok, MASK, ..., MASK]` (`block_size = 16`, `MASK = 201818`).
//! - Shared target `lm_head` scored with `output_multiplier = 1.0` and NO logit softcap, supporting BOTH:
//!   - Bigram `candidate_selector` (`rank = 256`, `top_k = 16`: GPU top-K + GPU bigram transition edges + path trace),
//!   - Full-head scoring (`use_selector = false` or when `candidate_selector` weights are absent).
//! - All 36 quantized matrices in `-INT4-assistant` run via `dense_linear.Linear` with `ActMode = .w4a16`.
//! - All 13 custom kernels live in `src/glimmer/glimmer_dflash2_msl.zig` (zero runtime MSL compilation).

const std = @import("std");
const api = @import("../tensor/api.zig");
const dense_linear = @import("../dense_linear.zig");
const glimmer_attn = @import("glimmer_attn.zig");
const types = @import("glimmer_types.zig");
const nax_gate = @import("../nax_gate.zig");
const qad_int4 = @import("../qad_int4.zig");
const safetensors = @import("../safetensors.zig");
const testing = std.testing;
const expectError = @import("../test_expect.zig").expectError;

const Allocator = std.mem.Allocator;

pub const Arr = api.Arr;
pub const Stream = api.Stream;
pub const Dtype = api.Dtype;
pub const Linear = dense_linear.Linear;

pub const DEFAULT_TARGET_LAYER_IDS = [_]u32{ 1, 13, 25, 37, 49 };
pub const MAX_TOPK: usize = 32;
pub const MAX_SELECTOR_RANK: usize = 512;

// ── Configuration ──

pub const DFlash2Config = struct {
    hidden_size: u32 = 6656,
    intermediate_size: u32 = 19968,
    num_hidden_layers: u32 = 5,
    num_attention_heads: u32 = 32,
    num_key_value_heads: u32 = 8,
    head_dim: u32 = 128,
    vocab_size: u32 = 202048,
    rms_norm_eps: f32 = 1e-5,
    rope_theta: f32 = 500000.0,
    sliding_window: u32 = 2048,
    block_size: u32 = 16,
    mask_token_id: u32 = 201818,
    conv_kernel_size: u32 = 2,
    conv_group_size: u32 = 16,
    selector_rank: u32 = 256,
    selector_top_k: u32 = 16,
    /// Owned ascending target layer indices (0-indexed).
    target_layer_ids: []u32,
    /// Owned per-layer sliding-attention flag (`true` = sliding_attention, `false` = full_attention).
    is_sliding: []bool,

    pub fn deinit(self: *DFlash2Config, allocator: Allocator) void {
        allocator.free(self.target_layer_ids);
        allocator.free(self.is_sliding);
        self.target_layer_ids = &.{};
        self.is_sliding = &.{};
    }

    pub fn hasDynConv(self: *const DFlash2Config) bool {
        return self.conv_kernel_size > 0 and self.conv_group_size > 0;
    }

    pub fn hasSelector(self: *const DFlash2Config) bool {
        return self.selector_rank > 0 and self.selector_top_k > 1;
    }

    pub fn allSliding(self: *const DFlash2Config) bool {
        if (self.is_sliding.len == 0 or self.sliding_window < 2) return false;
        for (self.is_sliding) |s| if (!s) return false;
        return true;
    }

    /// Ring capacity per layer: `sliding_window + block_size` so O(1) rollback up to `block_size`
    /// tokens never loses any position inside the active `[abs_pos - (sliding_window - 1), abs_pos)` window.
    pub fn ringCapacity(self: *const DFlash2Config) u32 {
        if (self.sliding_window >= 2) return self.sliding_window + self.block_size;
        return 4096;
    }

    /// Exact D97 static billing bytes for one request's drafter KV ring buffers.
    pub fn kvCacheBytes(self: *const DFlash2Config, cap_rows: u32, elem_bytes: usize) usize {
        return @as(usize, self.num_hidden_layers) * 2 * @as(usize, self.num_key_value_heads) *
            @as(usize, cap_rows) * @as(usize, self.head_dim) * elem_bytes;
    }

    pub fn validateTargetLayers(self: *const DFlash2Config, target_num_layers: u32) !void {
        for (self.target_layer_ids) |lid| {
            if (lid >= target_num_layers) return error.DFlash2TargetLayerOutOfRange;
        }
    }

    pub fn parseFromDir(io: std.Io, allocator: Allocator, model_dir: []const u8) !DFlash2Config {
        const content = try readConfigFile(io, allocator, model_dir);
        defer allocator.free(content);
        return parseFromJson(allocator, content);
    }

    pub fn probeDir(io: std.Io, allocator: Allocator, model_dir: []const u8) bool {
        const content = readConfigFile(io, allocator, model_dir) catch return false;
        defer allocator.free(content);
        var parsed = std.json.parseFromSlice(std.json.Value, allocator, content, .{}) catch return false;
        defer parsed.deinit();
        if (parsed.value != .object) return false;
        return dflashContract(parsed.value.object) != null;
    }

    pub fn parseFromJson(allocator: Allocator, content: []const u8) !DFlash2Config {
        var parsed = try std.json.parseFromSlice(std.json.Value, allocator, content, .{});
        defer parsed.deinit();
        if (parsed.value != .object) return error.NotDFlash2Config;
        const root = parsed.value.object;

        const contract = dflashContract(root) orelse return error.NotDFlash2Config;
        if (root.get("is_causal")) |ic| {
            if (ic == .bool and ic.bool) return error.DFlash2CausalBlockUnsupported;
        }

        const block_size = try jsonU32(contract.get("block_size").?);
        if (block_size < 2 or block_size > 64) return error.InvalidDFlash2Config;
        const mask_token_id = try jsonU32(contract.get("mask_token_id").?);

        const tl_val = contract.get("target_layer_ids").?;
        if (tl_val != .array or tl_val.array.items.len == 0 or tl_val.array.items.len > 16) return error.InvalidDFlash2Config;
        const target_layer_ids = try allocator.alloc(u32, tl_val.array.items.len);
        errdefer allocator.free(target_layer_ids);
        for (tl_val.array.items, 0..) |elem, i| {
            target_layer_ids[i] = try jsonU32(elem);
            if (i > 0 and target_layer_ids[i] <= target_layer_ids[i - 1]) return error.InvalidDFlash2Config;
        }

        const hidden_size = try jsonU32(root.get("hidden_size") orelse return error.IncompleteDFlash2Config);
        const intermediate_size = try jsonU32(root.get("intermediate_size") orelse return error.IncompleteDFlash2Config);
        const num_layers = try jsonU32(root.get("num_hidden_layers") orelse return error.IncompleteDFlash2Config);
        const num_heads = try jsonU32(root.get("num_attention_heads") orelse return error.IncompleteDFlash2Config);
        const num_kv = if (root.get("num_key_value_heads")) |v| try jsonU32(v) else num_heads;
        const head_dim = try jsonU32(root.get("head_dim") orelse return error.IncompleteDFlash2Config);
        const vocab_size = if (root.get("vocab_size")) |v| try jsonU32(v) else 202048;
        const eps = jsonFloat(root.get("rms_norm_eps") orelse return error.IncompleteDFlash2Config);
        const sliding_window = if (root.get("sliding_window")) |v| try jsonU32(v) else 0;

        if (hidden_size == 0 or intermediate_size == 0 or vocab_size == 0) return error.InvalidDFlash2Config;
        if (mask_token_id >= vocab_size) return error.InvalidDFlash2Config;
        if (!std.math.isFinite(eps) or eps <= 0.0) return error.InvalidDFlash2Config;
        if (sliding_window == 1) return error.InvalidDFlash2Config;
        if (sliding_window >= 2) {
            const ring_cap = std.math.add(u32, sliding_window, block_size) catch return error.InvalidDFlash2Config;
            if (ring_cap > @as(u32, @intCast(std.math.maxInt(c_int)))) return error.InvalidDFlash2Config;
        }
        if (num_layers == 0 or num_heads == 0 or num_kv == 0 or num_heads % num_kv != 0) return error.InvalidDFlash2Config;
        if (head_dim < 4 or head_dim > 128 or head_dim % 4 != 0) return error.InvalidDFlash2Config;

        var rope_theta: f32 = 10000.0;
        if (root.get("rope_theta")) |t| rope_theta = jsonFloat(t);
        if (root.get("rope_parameters")) |rp| if (rp == .object) {
            if (rp.object.get("rope_theta")) |t| rope_theta = jsonFloat(t);
        };
        if (!std.math.isFinite(rope_theta) or rope_theta <= 0.0) return error.InvalidDFlash2Config;

        const conv_k = if (contract.get("conv_kernel_size")) |v| try jsonU32(v) else 0;
        const conv_g = if (contract.get("conv_group_size")) |v| try jsonU32(v) else 0;
        if ((conv_k > 0) != (conv_g > 0)) return error.InvalidDFlash2Config;
        if (conv_g > 0 and (hidden_size % conv_g != 0 or conv_k > 8)) return error.InvalidDFlash2Config;

        const sel_rank = if (contract.get("selector_rank")) |v| try jsonU32(v) else 0;
        const sel_topk = if (contract.get("selector_top_k")) |v| try jsonU32(v) else 0;
        if ((sel_rank > 0) != (sel_topk > 1)) return error.InvalidDFlash2Config;
        if (sel_rank > MAX_SELECTOR_RANK or sel_topk > MAX_TOPK) return error.InvalidDFlash2Config;

        const is_sliding = try allocator.alloc(bool, num_layers);
        errdefer allocator.free(is_sliding);
        if (root.get("layer_types")) |lt_val| {
            if (lt_val != .array or lt_val.array.items.len != num_layers) return error.InvalidDFlash2Config;
            for (lt_val.array.items, 0..) |elem, i| {
                if (elem != .string) return error.InvalidDFlash2Config;
                if (std.mem.eql(u8, elem.string, "sliding_attention")) {
                    if (sliding_window < 2) return error.InvalidDFlash2Config;
                    is_sliding[i] = true;
                } else if (std.mem.eql(u8, elem.string, "full_attention")) {
                    is_sliding[i] = false;
                } else {
                    return error.InvalidDFlash2Config;
                }
            }
        } else {
            @memset(is_sliding, sliding_window >= 2);
        }

        return .{
            .hidden_size = hidden_size,
            .intermediate_size = intermediate_size,
            .num_hidden_layers = num_layers,
            .num_attention_heads = num_heads,
            .num_key_value_heads = num_kv,
            .head_dim = head_dim,
            .vocab_size = vocab_size,
            .rms_norm_eps = eps,
            .rope_theta = rope_theta,
            .sliding_window = sliding_window,
            .block_size = block_size,
            .mask_token_id = mask_token_id,
            .conv_kernel_size = conv_k,
            .conv_group_size = conv_g,
            .selector_rank = sel_rank,
            .selector_top_k = sel_topk,
            .target_layer_ids = target_layer_ids,
            .is_sliding = is_sliding,
        };
    }
};

const ContractView = struct {
    nested: ?std.json.ObjectMap,
    root: std.json.ObjectMap,

    fn get(self: ContractView, key: []const u8) ?std.json.Value {
        if (self.nested) |n| if (n.get(key)) |v| return v;
        return self.root.get(key);
    }
};

fn dflashContract(root: std.json.ObjectMap) ?ContractView {
    const nested: ?std.json.ObjectMap = if (root.get("dflash_config")) |dc|
        (if (dc == .object) dc.object else null)
    else
        null;
    const c = ContractView{ .nested = nested, .root = root };
    if (c.get("block_size") == null or c.get("mask_token_id") == null or c.get("target_layer_ids") == null) return null;
    return c;
}

fn jsonU32(v: std.json.Value) !u32 {
    return switch (v) {
        .integer => |i| std.math.cast(u32, i) orelse error.InvalidDFlash2Config,
        else => error.InvalidDFlash2Config,
    };
}

fn jsonFloat(v: std.json.Value) f32 {
    return switch (v) {
        .float => |f| @floatCast(f),
        .integer => |i| @floatFromInt(i),
        else => 0.0,
    };
}

fn readConfigFile(io: std.Io, allocator: Allocator, model_dir: []const u8) ![]u8 {
    const path = try std.fmt.allocPrint(allocator, "{s}/config.json", .{model_dir});
    defer allocator.free(path);
    const file = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer file.close(io);
    var read_buf: [4096]u8 = undefined;
    var r = file.reader(io, &read_buf);
    return r.interface.allocRemaining(allocator, .limited(1 << 20));
}

// ── Weights (Shared `dense_linear.Linear` for BF16 + Meta QAD INT4 W4A16) ──

pub const DynConvWeights = struct {
    /// `[2, conv_kernel_size, hidden_size]` BF16/F32.
    base_kernel: Arr,
    /// `[2 * conv_kernel_size * groups, hidden_size]` (`dense_linear.Linear`, BF16 or QAD INT4).
    kernel_projection: Linear,

    pub fn deinit(self: *DynConvWeights) void {
        api.free(self.base_kernel);
        self.base_kernel = api.none;
        self.kernel_projection.deinit();
    }

    pub fn byteSize(self: *const DynConvWeights) usize {
        return arrBytes(self.base_kernel) + self.kernel_projection.byteSize();
    }
};

pub const LayerWeights = struct {
    is_sliding: bool,
    input_layernorm: Arr,
    post_attention_layernorm: Arr,
    q_norm: Arr,
    k_norm: Arr,
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,
    gate_proj: Linear,
    up_proj: Linear,
    down_proj: Linear,
    attention_conv: ?DynConvWeights = null,
    mlp_conv: ?DynConvWeights = null,

    pub fn deinit(self: *LayerWeights) void {
        api.free(self.input_layernorm);
        api.free(self.post_attention_layernorm);
        api.free(self.q_norm);
        api.free(self.k_norm);
        self.q_proj.deinit();
        self.k_proj.deinit();
        self.v_proj.deinit();
        self.o_proj.deinit();
        self.gate_proj.deinit();
        self.up_proj.deinit();
        self.down_proj.deinit();
        if (self.attention_conv) |*c| c.deinit();
        if (self.mlp_conv) |*c| c.deinit();
    }

    pub fn byteSize(self: *const LayerWeights) usize {
        var total: usize = arrBytes(self.input_layernorm) +
            arrBytes(self.post_attention_layernorm) +
            arrBytes(self.q_norm) +
            arrBytes(self.k_norm) +
            self.q_proj.byteSize() +
            self.k_proj.byteSize() +
            self.v_proj.byteSize() +
            self.o_proj.byteSize() +
            self.gate_proj.byteSize() +
            self.up_proj.byteSize() +
            self.down_proj.byteSize();
        if (self.attention_conv) |*c| total += c.byteSize();
        if (self.mlp_conv) |*c| total += c.byteSize();
        return total;
    }
};

pub const SelectorWeights = struct {
    /// `[selector_rank, hidden_size]` (`dense_linear.Linear`).
    hidden_projection: Linear,
    /// `[vocab_size, selector_rank]` BF16/F32.
    predecessor_codebook: Arr,
    /// `[vocab_size, selector_rank]` BF16/F32.
    successor_codebook: Arr,

    pub fn deinit(self: *SelectorWeights) void {
        self.hidden_projection.deinit();
        api.free(self.predecessor_codebook);
        api.free(self.successor_codebook);
        self.predecessor_codebook = api.none;
        self.successor_codebook = api.none;
    }

    pub fn byteSize(self: *const SelectorWeights) usize {
        return self.hidden_projection.byteSize() +
            arrBytes(self.predecessor_codebook) +
            arrBytes(self.successor_codebook);
    }
};

pub const DFlash2Weights = struct {
    config: DFlash2Config,
    fc: Linear,
    hidden_norm: Arr,
    final_norm: Arr,
    layers: []LayerWeights,
    selector: ?SelectorWeights = null,
    /// Activation dtype matching stored norms/codebooks (`.bfloat16` on real checkpoints).
    act_dtype: Dtype = .bfloat16,

    pub fn deinit(self: *DFlash2Weights, allocator: Allocator) void {
        self.fc.deinit();
        api.free(self.hidden_norm);
        api.free(self.final_norm);
        for (self.layers) |*l| l.deinit();
        allocator.free(self.layers);
        if (self.selector) |*sel| sel.deinit();
        self.config.deinit(allocator);
    }

    /// Exact static D97 billing bytes of all drafter weight tensors.
    pub fn byteSize(self: *const DFlash2Weights) usize {
        var total: usize = self.fc.byteSize() + arrBytes(self.hidden_norm) + arrBytes(self.final_norm);
        for (self.layers) |*l| total += l.byteSize();
        if (self.selector) |*sel| total += sel.byteSize();
        return total;
    }

    /// Loads `Muse-Glimmer-1.5-30B-assistant` (BF16) or `-INT4-assistant` (`fractional_q4_gs256`)
    /// directly from `model_dir` into Sushi Cooler Metal buffers.
    pub fn loadFromDir(io: std.Io, allocator: Allocator, s: Stream, model_dir: []const u8) !DFlash2Weights {
        var cfg = try DFlash2Config.parseFromDir(io, allocator, model_dir);
        errdefer cfg.deinit(allocator);

        var loaded = try loadDirTensors(io, allocator, s, model_dir);
        defer loaded.deinit();

        return loadFromLoaded(allocator, cfg, &loaded);
    }

    /// Binds weights from an already-loaded `safetensors.Loaded` map (takes ownership of tensors).
    /// Takes ownership of `cfg` on success (caller retains ownership on error? No: freed by `errdefer` here
    /// only if caller does not own; to stay uniform with `loadFromDir`, caller owns `cfg` only on error).
    pub fn loadFromLoaded(allocator: Allocator, cfg: DFlash2Config, loaded: *safetensors.Loaded) !DFlash2Weights {
        const h: usize = cfg.hidden_size;
        const inter: usize = cfg.intermediate_size;
        const q_dim: usize = @as(usize, cfg.num_attention_heads) * cfg.head_dim;
        const kv_dim: usize = @as(usize, cfg.num_key_value_heads) * cfg.head_dim;
        const fc_in: usize = cfg.target_layer_ids.len * h;

        const has_root_fc = hasLinear(loaded, "fc");
        var fc = try takeLinear(loaded, if (has_root_fc) "fc" else "encoder.fc", h, fc_in);
        errdefer fc.deinit();

        const hidden_norm = try takeArrEither(loaded, "hidden_norm.weight", "encoder.output_norm_enc.weight");
        errdefer api.free(hidden_norm);
        try expectShape1D(hidden_norm, h);

        const act_dt = api.dtype(hidden_norm);
        if (act_dt != .bfloat16 and act_dt != .float32) return error.UnsupportedDFlash2Dtype;

        var final_norm = try takeArr(loaded, "norm.weight");
        errdefer api.free(final_norm);
        try expectShape1D(final_norm, h);
        try normalizeFloatArrInPlace(&final_norm, act_dt);

        const layers = try allocator.alloc(LayerWeights, cfg.num_hidden_layers);
        errdefer allocator.free(layers);
        var layers_done: usize = 0;
        errdefer for (layers[0..layers_done]) |*l| l.deinit();

        var kb: [256]u8 = undefined;
        for (0..cfg.num_hidden_layers) |li| {
            var in_norm = try takeArr(loaded, try std.fmt.bufPrint(&kb, "layers.{d}.input_layernorm.weight", .{li}));
            errdefer api.free(in_norm);
            try expectShape1D(in_norm, h);
            try normalizeFloatArrInPlace(&in_norm, act_dt);

            var post_norm = try takeArr(loaded, try std.fmt.bufPrint(&kb, "layers.{d}.post_attention_layernorm.weight", .{li}));
            errdefer api.free(post_norm);
            try expectShape1D(post_norm, h);
            try normalizeFloatArrInPlace(&post_norm, act_dt);

            var q_norm = try takeArr(loaded, try std.fmt.bufPrint(&kb, "layers.{d}.self_attn.q_norm.weight", .{li}));
            errdefer api.free(q_norm);
            try expectShape1D(q_norm, cfg.head_dim);
            try normalizeFloatArrInPlace(&q_norm, act_dt);

            var k_norm = try takeArr(loaded, try std.fmt.bufPrint(&kb, "layers.{d}.self_attn.k_norm.weight", .{li}));
            errdefer api.free(k_norm);
            try expectShape1D(k_norm, cfg.head_dim);
            try normalizeFloatArrInPlace(&k_norm, act_dt);

            var q_proj = try takeLinear(loaded, try std.fmt.bufPrint(&kb, "layers.{d}.self_attn.q_proj", .{li}), q_dim, h);
            errdefer q_proj.deinit();
            var k_proj = try takeLinear(loaded, try std.fmt.bufPrint(&kb, "layers.{d}.self_attn.k_proj", .{li}), kv_dim, h);
            errdefer k_proj.deinit();
            var v_proj = try takeLinear(loaded, try std.fmt.bufPrint(&kb, "layers.{d}.self_attn.v_proj", .{li}), kv_dim, h);
            errdefer v_proj.deinit();
            var o_proj = try takeLinear(loaded, try std.fmt.bufPrint(&kb, "layers.{d}.self_attn.o_proj", .{li}), h, q_dim);
            errdefer o_proj.deinit();

            var gate_proj = try takeLinear(loaded, try std.fmt.bufPrint(&kb, "layers.{d}.mlp.gate_proj", .{li}), inter, h);
            errdefer gate_proj.deinit();
            var up_proj = try takeLinear(loaded, try std.fmt.bufPrint(&kb, "layers.{d}.mlp.up_proj", .{li}), inter, h);
            errdefer up_proj.deinit();
            var down_proj = try takeLinear(loaded, try std.fmt.bufPrint(&kb, "layers.{d}.mlp.down_proj", .{li}), h, inter);
            errdefer down_proj.deinit();

            var attn_conv: ?DynConvWeights = null;
            errdefer if (attn_conv) |*c| c.deinit();
            var mlp_conv: ?DynConvWeights = null;
            errdefer if (mlp_conv) |*c| c.deinit();

            if (cfg.hasDynConv()) {
                attn_conv = try takeDynConv(loaded, li, "attention_conv", h, cfg.conv_kernel_size, cfg.conv_group_size, act_dt);
                mlp_conv = try takeDynConv(loaded, li, "mlp_conv", h, cfg.conv_kernel_size, cfg.conv_group_size, act_dt);
            }

            layers[li] = .{
                .is_sliding = cfg.is_sliding[li],
                .input_layernorm = in_norm,
                .post_attention_layernorm = post_norm,
                .q_norm = q_norm,
                .k_norm = k_norm,
                .q_proj = q_proj,
                .k_proj = k_proj,
                .v_proj = v_proj,
                .o_proj = o_proj,
                .gate_proj = gate_proj,
                .up_proj = up_proj,
                .down_proj = down_proj,
                .attention_conv = attn_conv,
                .mlp_conv = mlp_conv,
            };
            layers_done += 1;
        }

        var selector: ?SelectorWeights = null;
        errdefer if (selector) |*sel| sel.deinit();
        if (cfg.hasSelector()) {
            var hp = try takeLinear(loaded, "candidate_selector.hidden_projection", cfg.selector_rank, h);
            errdefer hp.deinit();
            var pred = try takeArrEither(loaded, "candidate_selector.predecessor_codebook", "candidate_selector.predecessor_codebook.weight");
            errdefer api.free(pred);
            try expectShape2D(pred, cfg.vocab_size, cfg.selector_rank);
            try normalizeFloatArrInPlace(&pred, act_dt);
            var succ = try takeArrEither(loaded, "candidate_selector.successor_codebook", "candidate_selector.successor_codebook.weight");
            errdefer api.free(succ);
            try expectShape2D(succ, cfg.vocab_size, cfg.selector_rank);
            try normalizeFloatArrInPlace(&succ, act_dt);
            selector = .{
                .hidden_projection = hp,
                .predecessor_codebook = pred,
                .successor_codebook = succ,
            };
        }

        return .{
            .config = cfg,
            .fc = fc,
            .hidden_norm = hidden_norm,
            .final_norm = final_norm,
            .layers = layers,
            .selector = selector,
            .act_dtype = act_dt,
        };
    }
};

fn arrBytes(a: Arr) usize {
    if (a.ctx == null) return 0;
    return api.size(a) * api.itemsize(a);
}

fn expectShape1D(a: Arr, d0: usize) !void {
    const sh = api.getShape(a);
    if (sh.len != 1 or @as(usize, @intCast(sh[0])) != d0) return error.InvalidDFlash2TensorShape;
}

fn expectShape2D(a: Arr, d0: usize, d1: usize) !void {
    const sh = api.getShape(a);
    if (sh.len != 2 or @as(usize, @intCast(sh[0])) != d0 or @as(usize, @intCast(sh[1])) != d1) return error.InvalidDFlash2TensorShape;
}

fn expectShape3D(a: Arr, d0: usize, d1: usize, d2: usize) !void {
    const sh = api.getShape(a);
    if (sh.len != 3 or @as(usize, @intCast(sh[0])) != d0 or @as(usize, @intCast(sh[1])) != d1 or @as(usize, @intCast(sh[2])) != d2) {
        return error.InvalidDFlash2TensorShape;
    }
}

fn takeArr(loaded: *safetensors.Loaded, key: []const u8) !Arr {
    return loaded.take(key) orelse error.MissingDFlash2Weight;
}

fn takeArrEither(loaded: *safetensors.Loaded, primary: []const u8, alt: []const u8) !Arr {
    if (loaded.take(primary)) |a| return a;
    return loaded.take(alt) orelse error.MissingDFlash2Weight;
}

fn hasLinear(loaded: *const safetensors.Loaded, prefix: []const u8) bool {
    var kb: [256]u8 = undefined;
    const pk_key = std.fmt.bufPrint(&kb, "{s}.weight_packed", .{prefix}) catch return false;
    if (loaded.get(pk_key) != null) return true;
    const w_key = std.fmt.bufPrint(&kb, "{s}.weight", .{prefix}) catch return false;
    return loaded.get(w_key) != null;
}

/// Auto-detects `.qad_int4` (`*.weight_packed` + `*.weight_scale` + `*.weight_offset`) vs `.bf16` (`*.weight`).
fn takeLinear(loaded: *safetensors.Loaded, prefix: []const u8, expect_n: usize, expect_k: usize) !Linear {
    var kb: [256]u8 = undefined;
    const pk_key = try std.fmt.bufPrint(&kb, "{s}.weight_packed", .{prefix});
    if (loaded.take(pk_key)) |pk| {
        var raw_owned = true;
        errdefer if (raw_owned) api.free(pk);
        const sc = try takeArr(loaded, try std.fmt.bufPrint(&kb, "{s}.weight_scale", .{prefix}));
        errdefer if (raw_owned) api.free(sc);
        const off = try takeArr(loaded, try std.fmt.bufPrint(&kb, "{s}.weight_offset", .{prefix}));
        errdefer if (raw_owned) api.free(off);
        var qw = try qad_int4.Weight.init(pk, sc, off);
        raw_owned = false;
        errdefer qw.deinit();
        if (qw.n != expect_n or qw.k != expect_k) return error.InvalidDFlash2TensorShape;
        return .{ .qad_int4 = qw };
    }
    const w = try takeArr(loaded, try std.fmt.bufPrint(&kb, "{s}.weight", .{prefix}));
    var w_owned = true;
    errdefer if (w_owned) api.free(w);
    var bw = try dense_linear.Bf16Weight.init(w);
    w_owned = false;
    errdefer bw.deinit();
    if (bw.n != expect_n or bw.k != expect_k) return error.InvalidDFlash2TensorShape;
    return .{ .bf16 = bw };
}

fn normalizeFloatArrInPlace(a: *Arr, target_dt: Dtype) !void {
    const dt = api.dtype(a.*);
    if (dt == target_dt) return;
    switch (dt) {
        .bfloat16, .float16, .float32 => {
            const cast = try api.astype(a.*, target_dt);
            api.free(a.*);
            a.* = cast;
        },
        else => return error.UnsupportedDFlash2Dtype,
    }
}

fn takeDynConv(
    loaded: *safetensors.Loaded,
    li: usize,
    comptime which: []const u8,
    h: usize,
    ksize: u32,
    gsize: u32,
    act_dt: Dtype,
) !DynConvWeights {
    var kb: [256]u8 = undefined;
    var base = try takeArr(loaded, try std.fmt.bufPrint(&kb, "layers.{d}." ++ which ++ ".base_kernel", .{li}));
    errdefer api.free(base);
    try expectShape3D(base, 2, ksize, h);
    try normalizeFloatArrInPlace(&base, act_dt);
    const groups = h / gsize;
    var proj = try takeLinear(loaded, try std.fmt.bufPrint(&kb, "layers.{d}." ++ which ++ ".kernel_projection", .{li}), 2 * @as(usize, ksize) * groups, h);
    errdefer proj.deinit();
    return .{ .base_kernel = base, .kernel_projection = proj };
}

fn isSafeShardName(name: []const u8) bool {
    if (name.len == 0 or !std.mem.endsWith(u8, name, ".safetensors")) return false;
    if (std.mem.indexOfAny(u8, name, "/\\") != null) return false;
    if (std.mem.indexOf(u8, name, "..") != null) return false;
    return true;
}

fn loadDirTensors(io: std.Io, allocator: Allocator, s: Stream, model_dir: []const u8) !safetensors.Loaded {
    const single_path = try std.fmt.allocPrint(allocator, "{s}/model.safetensors", .{model_dir});
    defer allocator.free(single_path);
    if (std.Io.Dir.cwd().openFile(io, single_path, .{})) |f| {
        f.close(io);
        return safetensors.loadFile(allocator, io, single_path, s);
    } else |_| {}

    const index_path = try std.fmt.allocPrint(allocator, "{s}/model.safetensors.index.json", .{model_dir});
    defer allocator.free(index_path);
    const idx_file = try std.Io.Dir.cwd().openFile(io, index_path, .{});
    defer idx_file.close(io);
    var rbuf: [4096]u8 = undefined;
    var r = idx_file.reader(io, &rbuf);
    const raw = try r.interface.allocRemaining(allocator, .limited(16 << 20));
    defer allocator.free(raw);

    var parsed = try std.json.parseFromSlice(std.json.Value, allocator, raw, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.InvalidDFlash2Index;
    const wm = parsed.value.object.get("weight_map") orelse return error.InvalidDFlash2Index;
    if (wm != .object) return error.InvalidDFlash2Index;

    var seen = std.StringHashMap(void).init(allocator);
    defer seen.deinit();
    var merged = safetensors.Loaded.init(allocator);
    errdefer merged.deinit();

    for (wm.object.values()) |val| {
        if (val != .string) return error.InvalidDFlash2Index;
        const fname = val.string;
        if (!isSafeShardName(fname)) return error.InvalidDFlash2Index;
        if (seen.contains(fname)) continue;
        try seen.put(fname, {});
        const shard_path = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ model_dir, fname });
        defer allocator.free(shard_path);
        var shard = try safetensors.loadFile(allocator, io, shard_path, s);
        defer shard.deinit();
        var sit = shard.tensors.iterator();
        while (sit.next()) |e| {
            if (e.value_ptr.ctx == null) continue;
            try merged.put(e.key_ptr.*, e.value_ptr.*);
            e.value_ptr.* = .{};
        }
    }
    return merged;
}

// ── Per-Request State (Fixed BF16 Ring Buffers, O(1) Rollback) ──

pub const LayerKvRing = struct {
    /// `[n_kv, ring_cap, head_dim]` persistent BF16/F32 ring buffer.
    k: Arr = api.none,
    /// `[n_kv, ring_cap, head_dim]` persistent BF16/F32 ring buffer.
    v: Arr = api.none,

    pub fn deinit(self: *LayerKvRing) void {
        api.free(self.k);
        api.free(self.v);
        self.k = api.none;
        self.v = api.none;
    }
};

pub const DFlash2State = struct {
    layers: []LayerKvRing,
    n_kv_heads: u32,
    head_dim: u32,
    ring_cap: u32,
    sliding_window: u32,
    /// Absolute trunk position of the earliest token ever retained (nonzero on hot-prefix start).
    start_pos: u32,
    /// Lowest contiguous actually-written position still valid in the ring (advances when `ingestTargetTaps` skips overflow).
    written_start_pos: u32,
    /// Next absolute context position to be written (matches committed target `cache.step`).
    abs_pos: u32,
    /// High-water mark of written positions so `rollback` knows the un-overwritten ring floor.
    max_written: u32,
    dtype: Dtype,

    pub fn init(allocator: Allocator, cfg: *const DFlash2Config, start_pos: u32, dtype: Dtype) !DFlash2State {
        if (dtype != .bfloat16 and dtype != .float32) return error.UnsupportedDFlash2Dtype;
        const cap = cfg.ringCapacity();
        const layers = try allocator.alloc(LayerKvRing, cfg.num_hidden_layers);
        errdefer allocator.free(layers);
        var made: usize = 0;
        errdefer for (layers[0..made]) |*l| l.deinit();

        const kv_shape = [_]c_int{ @intCast(cfg.num_key_value_heads), @intCast(cap), @intCast(cfg.head_dim) };
        for (layers) |*l| {
            const k = try api.zeros(&kv_shape, dtype);
            errdefer api.free(k);
            const v = try api.zeros(&kv_shape, dtype);
            l.* = .{ .k = k, .v = v };
            made += 1;
        }
        return .{
            .layers = layers,
            .n_kv_heads = cfg.num_key_value_heads,
            .head_dim = cfg.head_dim,
            .ring_cap = cap,
            .sliding_window = cfg.sliding_window,
            .start_pos = start_pos,
            .written_start_pos = start_pos,
            .abs_pos = start_pos,
            .max_written = start_pos,
            .dtype = dtype,
        };
    }

    pub fn deinit(self: *DFlash2State, allocator: Allocator) void {
        for (self.layers) |*l| l.deinit();
        allocator.free(self.layers);
        self.layers = &.{};
    }

    pub fn reset(self: *DFlash2State, start_pos: u32) void {
        self.start_pos = start_pos;
        self.written_start_pos = start_pos;
        self.abs_pos = start_pos;
        self.max_written = start_pos;
    }

    /// Lowest contiguous position actually written and not yet overwritten in the ring.
    fn writtenFloor(self: *const DFlash2State) u32 {
        const ring_floor = self.max_written -| self.ring_cap;
        return @max(@max(self.start_pos, self.written_start_pos), ring_floor);
    }

    /// Earliest absolute position guaranteed intact in the ring buffer (without sliding-window clipping).
    pub fn writtenStartPos(self: *const DFlash2State) u32 {
        return @min(self.writtenFloor(), self.abs_pos);
    }

    /// Earliest absolute position still guaranteed intact in the ring buffer and within the active window.
    pub fn validStartPos(self: *const DFlash2State) u32 {
        const base = self.writtenStartPos();
        if (self.sliding_window >= 2) {
            const win_floor = self.abs_pos -| (self.sliding_window - 1);
            return @max(base, win_floor);
        }
        return base;
    }

    pub fn cachedLen(self: *const DFlash2State) u32 {
        return self.abs_pos -| self.validStartPos();
    }

    /// Exact static D97 billing bytes of all drafter KV rings.
    pub fn byteSize(self: *const DFlash2State) usize {
        var total: usize = 0;
        for (self.layers) |*l| total += arrBytes(l.k) + arrBytes(l.v);
        return total;
    }

    /// O(1) rollback of `n_drop` most-recently ingested context tokens.
    /// Zero memory copies; never exposes unwritten or overwritten ring slots.
    pub fn rollback(self: *DFlash2State, n_drop: u32) !void {
        if (n_drop == 0) return;
        const available = self.abs_pos -| self.start_pos;
        if (n_drop > available) return error.DFlash2RollbackOutOfRange;
        const target = self.abs_pos - n_drop;
        const floor = self.writtenFloor();
        if (target < floor and target > self.start_pos) return error.DFlash2RollbackExceedsRing;
        self.abs_pos = target;
        if (target == self.start_pos) {
            self.max_written = self.start_pos;
            self.written_start_pos = self.start_pos;
        }
    }

    pub fn truncateTo(self: *DFlash2State, target_abs_pos: u32) !void {
        if (target_abs_pos > self.abs_pos) return error.DFlash2RollbackOutOfRange;
        return self.rollback(self.abs_pos - target_abs_pos);
    }
};

/// Convenience D97 total byte size (`weights` + optional per-request `state`).
pub fn byteSize(weights: *const DFlash2Weights, state: ?*const DFlash2State) usize {
    return weights.byteSize() + if (state) |st| st.byteSize() else 0;
}

// ── Precompiled Kernel Handles (resolved from `sushi.metallib`, zero runtime MSL compilation) ──

var k_dyn_conv: ?api.Kernel = null;
var k_qknorm_rope_pair: ?api.Kernel = null;
var k_kv_ring_write: ?api.Kernel = null;
var k_swa_attn: ?api.Kernel = null;
var k_swa_attn_nax: ?api.Kernel = null;
var k_swa_attn_simd16: ?api.Kernel = null;
var k_swa_attn_reduce: ?api.Kernel = null;
var k_swiglu: ?api.Kernel = null;
var k_topk_part: ?api.Kernel = null;
var k_topk_merge: ?api.Kernel = null;
var k_selector_edges: ?api.Kernel = null;
var k_bf16_skinny_mm_nax: ?api.Kernel = null;
var k_bf16_skinny_mm: ?api.Kernel = null;

fn getKernel(
    slot: *?api.Kernel,
    name: []const u8,
    ins: []const []const u8,
    outs: []const []const u8,
    shape_hint: []const u8,
) !api.Kernel {
    if (slot.*) |k| return k;
    const k = try api.createKernel(name, ins, outs, shape_hint, "", true, false);
    slot.* = k;
    return k;
}

// ── Kernel Launch Wrappers ──

fn rmsNorm(pass: Stream, x: Arr, w: Arr, eps: f32) !Arr {
    // Use single-rounded BF16 `glimmer_attn.rmsnorm(..., .standard)` (bfloat4(x * inv_rms * w),
    // 256-thread uint4) instead of `mlx_fast_rms_norm` which double-rounds BF16 (`w * bf16(x * inv_rms)`).
    if (api.dtype(x) == .bfloat16 and api.dtype(w) == .bfloat16) {
        const sh = api.getShape(x);
        if (sh.len == 2 and sh[0] > 0 and sh[1] > 0 and @mod(sh[1], 4) == 0) {
            return glimmer_attn.rmsnorm(x, w, eps, .standard);
        }
    }
    var out = api.none;
    errdefer api.free(out);
    try api.check(api.engine.mlx_fast_rms_norm(&out, x, w, eps, pass));
    return out;
}

pub fn launchDynConv(
    x: Arr,
    dyn_flat: Arr,
    base_kernel: Arr,
    residual: ?Arr,
    ksize: u32,
    gsize: u32,
    half: u32,
) !Arr {
    const sh = api.getShape(x);
    if (sh.len != 2 or sh[0] <= 0 or sh[1] <= 0) return error.InvalidDFlash2TensorShape;
    const dt = api.dtype(x);
    const l_c: c_int = sh[0];
    const h_vec: i64 = @divTrunc(@as(i64, sh[1]) + 3, 4);
    const gx: c_int = @intCast(@divTrunc(h_vec + 255, 256) * 256);

    var cfg: api.KernelConfig = .{
        .grid = .{ gx, l_c, 1 },
        .group = .{ 256, 1, 1 },
    };
    try cfg.addOutput(sh, dt);
    try cfg.addTemplate("T", .{ .dtype = dt });
    try cfg.addTemplate("KSIZE", .{ .int = @intCast(ksize) });
    try cfg.addTemplate("GSIZE", .{ .int = @intCast(gsize) });
    try cfg.addTemplate("HALF", .{ .int = @intCast(half) });
    try cfg.addTemplate("ADD_RESIDUAL", .{ .boolean = residual != null });

    const mk = try getKernel(
        &k_dyn_conv,
        "sushi_dflash2_dyn_conv",
        &.{ "x", "dyn", "base", "res" },
        &.{"y"},
        "x_shape",
    );
    const res_arg = residual orelse x;
    return api.launch1(mk, &.{ x, dyn_flat, base_kernel, res_arg }, &cfg);
}

pub fn launchQkNormRopePair(
    q: Arr,
    k: Arr,
    qw: Arr,
    kw: Arr,
    n_q: u32,
    n_kv: u32,
    head_dim: u32,
    eps: f32,
    theta: f32,
    start_pos: u32,
) ![2]Arr {
    const qsh = api.getShape(q);
    const ksh = api.getShape(k);
    if (qsh.len != 2 or ksh.len != 2 or qsh[0] <= 0 or qsh[0] != ksh[0]) return error.InvalidDFlash2TensorShape;
    const dt = api.dtype(q);
    if (api.dtype(k) != dt or api.dtype(qw) != dt or api.dtype(kw) != dt) return error.UnsupportedDFlash2Dtype;
    const l_c = qsh[0];

    const eps_arr = try api.newFloat(eps);
    defer api.free(eps_arr);
    const theta_arr = try api.newFloat(theta);
    defer api.free(theta_arr);
    const pos_arr = try api.newInt(@intCast(start_pos));
    defer api.free(pos_arr);

    var cfg: api.KernelConfig = .{
        .grid = .{ 32, @intCast(n_q + n_kv), l_c },
        .group = .{ 32, 1, 1 },
    };
    try cfg.addOutput(qsh, dt);
    try cfg.addOutput(ksh, dt);
    try cfg.addTemplate("T", .{ .dtype = dt });
    try cfg.addTemplate("N_Q", .{ .int = @intCast(n_q) });
    try cfg.addTemplate("N_KV", .{ .int = @intCast(n_kv) });
    try cfg.addTemplate("D", .{ .int = @intCast(head_dim) });

    const mk = try getKernel(
        &k_qknorm_rope_pair,
        "sushi_dflash2_qknorm_rope_pair",
        &.{ "q", "k", "qw", "kw", "eps", "theta", "start_pos" },
        &.{ "q_out", "k_out" },
        "",
    );
    return api.launch2(mk, &.{ q, k, qw, kw, eps_arr, theta_arr, pos_arr }, &cfg);
}

fn launchKvRingWrite(
    k_in: Arr,
    v_in: Arr,
    k_norm: Arr,
    k_ring: Arr,
    v_ring: Arr,
    n_kv: u32,
    head_dim: u32,
    ring_cap: u32,
    eps: f32,
    theta: f32,
    start_pos: u32,
) !void {
    const sh = api.getShape(k_in);
    if (sh.len != 2 or sh[0] <= 0) return error.InvalidDFlash2TensorShape;
    if (@as(u32, @intCast(sh[0])) > ring_cap) return error.DFlash2RingWriteExceedsCapacity;
    const dt = api.dtype(k_in);
    const t_c = sh[0];

    const eps_arr = try api.newFloat(eps);
    defer api.free(eps_arr);
    const theta_arr = try api.newFloat(theta);
    defer api.free(theta_arr);
    const pos_arr = try api.newInt(@intCast(start_pos));
    defer api.free(pos_arr);

    const ring_sh = [_]c_int{ @intCast(n_kv), @intCast(ring_cap), @intCast(head_dim) };
    var cfg: api.KernelConfig = .{
        .grid = .{ 32, @intCast(n_kv), t_c },
        .group = .{ 32, 1, 1 },
    };
    try cfg.addOutput(&ring_sh, dt);
    try cfg.addOutput(&ring_sh, dt);
    try cfg.addTemplate("T", .{ .dtype = dt });
    try cfg.addTemplate("N_KV", .{ .int = @intCast(n_kv) });
    try cfg.addTemplate("D", .{ .int = @intCast(head_dim) });
    try cfg.addTemplate("RING_CAP", .{ .int = @intCast(ring_cap) });

    const mk = try getKernel(
        &k_kv_ring_write,
        "sushi_dflash2_kv_ring_write",
        &.{ "k_in", "v_in", "k_norm", "eps", "theta", "start_pos" },
        &.{ "k_ring", "v_ring" },
        "",
    );
    try api.launchInPlace(mk, &.{ k_in, v_in, k_norm, eps_arr, theta_arr, pos_arr }, &cfg, &.{ k_ring, v_ring });
}

pub fn launchSwaAttn(
    q: Arr,
    k_ring: Arr,
    v_ring: Arr,
    k_blk: Arr,
    v_blk: Arr,
    n_q: u32,
    n_kv: u32,
    head_dim: u32,
    ring_cap: u32,
    window: u32,
    ctx_start: u32,
    ctx_end: u32,
    anchor_pos: u32,
    scale: f32,
) !Arr {
    const qsh = api.getShape(q);
    if (qsh.len != 2 or qsh[0] <= 0) return error.InvalidDFlash2TensorShape;
    const dt = api.dtype(q);
    const l_c = qsh[0];

    const cs_arr = try api.newInt(@intCast(ctx_start));
    defer api.free(cs_arr);
    const ce_arr = try api.newInt(@intCast(ctx_end));
    defer api.free(ce_arr);
    const ap_arr = try api.newInt(@intCast(anchor_pos));
    defer api.free(ap_arr);
    const sc_arr = try api.newFloat(scale);
    defer api.free(sc_arr);

    var cfg: api.KernelConfig = .{
        .grid = .{ 128, l_c, @intCast(n_q) },
        .group = .{ 128, 1, 1 },
    };
    try cfg.addOutput(qsh, dt);
    try cfg.addTemplate("T", .{ .dtype = dt });
    try cfg.addTemplate("N_Q", .{ .int = @intCast(n_q) });
    try cfg.addTemplate("N_KV", .{ .int = @intCast(n_kv) });
    try cfg.addTemplate("D", .{ .int = @intCast(head_dim) });
    try cfg.addTemplate("RING_CAP", .{ .int = @intCast(ring_cap) });
    try cfg.addTemplate("WINDOW", .{ .int = @intCast(window) });

    const mk = try getKernel(
        &k_swa_attn,
        "sushi_dflash2_swa_attn",
        &.{ "q", "k_ring", "v_ring", "k_blk", "v_blk", "ctx_start", "ctx_end", "anchor_pos", "scale" },
        &.{"out"},
        "q_shape",
    );
    return api.launch1(mk, &.{ q, k_ring, v_ring, k_blk, v_blk, cs_arr, ce_arr, ap_arr, sc_arr }, &cfg);
}

pub fn swaAttnNaxAvailable() bool {
    return nax_gate.verifyQmmNaxAvailable() and nax_gate.qsaNaxOsOk();
}

pub fn chooseSwaAttnNaxSplits(total_k: u32, n_kv: u32, n_qblk: u32) u32 {
    if (total_k < 128 or n_kv == 0 or n_qblk == 0) return 1;
    const base_tgs = n_kv * n_qblk;
    if (base_tgs >= 40) {
        if (total_k >= 2048) return 4;
        if (total_k >= 1024) return 2;
        return 1;
    }
    if (total_k >= 1024) return 8;
    if (total_k >= 256) return if (base_tgs <= 16) 4 else 2;
    return if (base_tgs < 32) 2 else 1;
}

pub fn launchSwaAttnNax(
    q: Arr,
    k_ring: Arr,
    v_ring: Arr,
    k_blk: Arr,
    v_blk: Arr,
    n_q: u32,
    n_kv: u32,
    ring_cap: u32,
    window: u32,
    ctx_start: u32,
    ctx_end: u32,
    anchor_pos: u32,
    scale: f32,
) !Arr {
    const qsh = api.getShape(q);
    if (qsh.len != 2 or qsh[0] <= 0 or n_kv == 0 or n_q % n_kv != 0) return error.InvalidDFlash2TensorShape;
    const gqa: u32 = n_q / n_kv;
    if (gqa == 0 or gqa > 16) return error.InvalidDFlash2Config;
    const dt = api.dtype(q);
    if (dt != .bfloat16 or qsh[1] != @as(c_int, @intCast(n_q * 128))) return error.InvalidDFlash2TensorShape;
    const l_u: u32 = @intCast(qsh[0]);
    const q_per_tg: u32 = 16 / gqa;
    const n_qblk: u32 = (l_u + q_per_tg - 1) / q_per_tg;
    const tg_win_lo: u32 = if (window > 0) (anchor_pos -| (window - 1)) else ctx_start;
    const tg_eff_start: u32 = @max(ctx_start, tg_win_lo);
    const ctx_cnt_tg: u32 = ctx_end -| tg_eff_start;
    const total_k_tg: u32 = ctx_cnt_tg + l_u;
    const splits: u32 = chooseSwaAttnNaxSplits(total_k_tg, n_kv, n_qblk);
    const split_k = splits > 1;

    const meta = [_]i32{
        @intCast(ctx_start),
        @intCast(ctx_end),
        @intCast(anchor_pos),
        @intCast(splits),
    };
    const meta_arr = try api.newData(&meta, &.{4}, .int32);
    defer api.free(meta_arr);
    const sc_arr = try api.newFloat(scale);
    defer api.free(sc_arr);

    const grid_x: c_int = @intCast(@as(u64, n_kv) * splits * n_qblk * 128);
    var cfg: api.KernelConfig = .{
        .grid = .{ grid_x, 1, 1 },
        .group = .{ 128, 1, 1 },
    };
    if (split_k) {
        try cfg.addOutput(&.{1}, .bfloat16);
        try cfg.addOutput(&.{ qsh[0], @intCast(n_q), @intCast(splits), 128 }, .float32);
        try cfg.addOutput(&.{ qsh[0], @intCast(n_q), @intCast(splits), 2 }, .float32);
    } else {
        try cfg.addOutput(qsh, .bfloat16);
        try cfg.addOutput(&.{1}, .float32);
        try cfg.addOutput(&.{1}, .float32);
    }
    try cfg.addTemplate("N_Q", .{ .int = @intCast(n_q) });
    try cfg.addTemplate("N_KV", .{ .int = @intCast(n_kv) });
    try cfg.addTemplate("RING_CAP", .{ .int = @intCast(ring_cap) });
    try cfg.addTemplate("WINDOW", .{ .int = @intCast(window) });
    try cfg.addTemplate("SPLIT_K", .{ .boolean = split_k });

    const mk = try getKernel(
        &k_swa_attn_nax,
        "sushi_dflash2_swa_attn_nax",
        &.{ "q", "k_ring", "v_ring", "k_blk", "v_blk", "meta", "scale" },
        &.{ "out_buf", "part_out", "part_ml" },
        "q_shape",
    );
    const outs = try api.launch3(mk, &.{ q, k_ring, v_ring, k_blk, v_blk, meta_arr, sc_arr }, &cfg);
    if (!split_k) {
        api.free(outs[1]);
        api.free(outs[2]);
        return outs[0];
    }
    defer {
        api.free(outs[0]);
        api.free(outs[1]);
        api.free(outs[2]);
    }

    var rcfg: api.KernelConfig = .{
        .grid = .{ @intCast(n_q * 128), qsh[0], 1 },
        .group = .{ 128, 1, 1 },
    };
    try rcfg.addOutput(qsh, .bfloat16);
    const rmk = try getKernel(
        &k_swa_attn_reduce,
        "sushi_dflash2_swa_attn_reduce",
        &.{ "part_out", "part_ml" },
        &.{"out_buf"},
        "part_out_shape",
    );
    return api.launch1(rmk, &.{ outs[1], outs[2] }, &rcfg);
}

pub fn chooseSwaAttnSimd16Splits(total_k: u32, n_kv: u32, n_qblk: u32) u32 {
    if (total_k < 128 or n_kv == 0 or n_qblk == 0) return 1;
    const base_tgs = n_kv * n_qblk;
    if (total_k >= 1024) {
        if (base_tgs <= 16) return 16;
        if (base_tgs <= 32) return 8;
        return 4;
    }
    if (total_k >= 512) {
        if (base_tgs <= 16) return 8;
        if (base_tgs <= 32) return 4;
        return 2;
    }
    if (total_k >= 256) return if (base_tgs <= 16) 4 else 2;
    return if (base_tgs < 32) 2 else 1;
}

pub fn launchSwaAttnSimd16(
    q: Arr,
    k_ring: Arr,
    v_ring: Arr,
    k_blk: Arr,
    v_blk: Arr,
    n_q: u32,
    n_kv: u32,
    ring_cap: u32,
    window: u32,
    ctx_start: u32,
    ctx_end: u32,
    anchor_pos: u32,
    scale: f32,
) !Arr {
    const qsh = api.getShape(q);
    if (qsh.len != 2 or qsh[0] <= 0 or n_kv == 0 or n_q % n_kv != 0) return error.InvalidDFlash2TensorShape;
    const gqa: u32 = n_q / n_kv;
    if (gqa == 0 or gqa > 8) return error.InvalidDFlash2Config;
    const dt = api.dtype(q);
    if (dt != .bfloat16 or qsh[1] != @as(c_int, @intCast(n_q * 128))) return error.InvalidDFlash2TensorShape;
    const l_u: u32 = @intCast(qsh[0]);
    const q_per_sg: u32 = 8 / gqa;
    const q_per_tg: u32 = 4 * q_per_sg;
    const n_qblk: u32 = (l_u + q_per_tg - 1) / q_per_tg;
    const tg_win_lo: u32 = if (window > 0) (anchor_pos -| (window - 1)) else ctx_start;
    const tg_eff_start: u32 = @max(ctx_start, tg_win_lo);
    const ctx_cnt_tg: u32 = ctx_end -| tg_eff_start;
    const total_k_tg: u32 = ctx_cnt_tg + l_u;
    const splits: u32 = chooseSwaAttnSimd16Splits(total_k_tg, n_kv, n_qblk);
    const split_k = splits > 1;

    const meta = [_]i32{
        @intCast(ctx_start),
        @intCast(ctx_end),
        @intCast(anchor_pos),
        @intCast(splits),
    };
    const meta_arr = try api.newData(&meta, &.{4}, .int32);
    defer api.free(meta_arr);
    const sc_arr = try api.newFloat(scale);
    defer api.free(sc_arr);

    const grid_x: c_int = @intCast(@as(u64, n_kv) * splits * n_qblk * 128);
    var cfg: api.KernelConfig = .{
        .grid = .{ grid_x, 1, 1 },
        .group = .{ 128, 1, 1 },
    };
    if (split_k) {
        try cfg.addOutput(&.{1}, .bfloat16);
        try cfg.addOutput(&.{ qsh[0], @intCast(n_q), @intCast(splits), 128 }, .float32);
        try cfg.addOutput(&.{ qsh[0], @intCast(n_q), @intCast(splits), 2 }, .float32);
    } else {
        try cfg.addOutput(qsh, .bfloat16);
        try cfg.addOutput(&.{1}, .float32);
        try cfg.addOutput(&.{1}, .float32);
    }
    try cfg.addTemplate("N_Q", .{ .int = @intCast(n_q) });
    try cfg.addTemplate("N_KV", .{ .int = @intCast(n_kv) });
    try cfg.addTemplate("RING_CAP", .{ .int = @intCast(ring_cap) });
    try cfg.addTemplate("WINDOW", .{ .int = @intCast(window) });
    try cfg.addTemplate("SPLIT_K", .{ .boolean = split_k });

    const mk = try getKernel(
        &k_swa_attn_simd16,
        "sushi_dflash2_swa_attn_simd16",
        &.{ "q", "k_ring", "v_ring", "k_blk", "v_blk", "meta", "scale" },
        &.{ "out_buf", "part_out", "part_ml" },
        "q_shape",
    );
    const outs = try api.launch3(mk, &.{ q, k_ring, v_ring, k_blk, v_blk, meta_arr, sc_arr }, &cfg);
    if (!split_k) {
        api.free(outs[1]);
        api.free(outs[2]);
        return outs[0];
    }
    defer {
        api.free(outs[0]);
        api.free(outs[1]);
        api.free(outs[2]);
    }

    var rcfg: api.KernelConfig = .{
        .grid = .{ @intCast(n_q * 128), qsh[0], 1 },
        .group = .{ 128, 1, 1 },
    };
    try rcfg.addOutput(qsh, .bfloat16);
    const rmk = try getKernel(
        &k_swa_attn_reduce,
        "sushi_dflash2_swa_attn_reduce",
        &.{ "part_out", "part_ml" },
        &.{"out_buf"},
        "part_out_shape",
    );
    return api.launch1(rmk, &.{ outs[1], outs[2] }, &rcfg);
}

pub fn launchBf16SkinnyMmNax(x: Arr, w: Arr) !Arr {
    const xsh = api.getShape(x);
    const wsh = api.getShape(w);
    if (xsh.len != 2 or wsh.len != 2 or xsh[0] <= 0 or xsh[1] <= 0 or wsh[0] <= 0 or xsh[1] != wsh[1]) {
        return error.InvalidDFlash2TensorShape;
    }
    if (api.dtype(x) != .bfloat16 or api.dtype(w) != .bfloat16) return error.UnsupportedDFlash2Dtype;
    const m: u32 = @intCast(xsh[0]);
    const k: u32 = @intCast(xsh[1]);
    const n: u32 = @intCast(wsh[0]);
    if (m > 32 or (k % 32) != 0) return error.InvalidDFlash2TensorShape;
    // Empirically tuned on M5 Max (cold DRAM):
    //   N=1664, K=6656 (KS=8, BK=32): 41.9 us (534.6 GB/s = 87.0% peak DRAM BW)
    //   N=256,  K=6656 (KS=16, BK=64): 12.0 us (302.3 GB/s, zero second pass)
    const ks: u32 = if (n <= 512 and (k % 64) == 0 and k >= 64) 16 else 8;
    const tiles_n: c_int = @intCast((n + 31) / 32);
    const tiles_m: c_int = @intCast((m + 15) / 16);
    const tg_x: c_int = @intCast(ks * 32);

    var cfg: api.KernelConfig = .{
        .grid = .{ tiles_n * tg_x, tiles_m, 1 },
        .group = .{ tg_x, 1, 1 },
    };
    try cfg.addOutput(&.{ xsh[0], wsh[0] }, .bfloat16);
    try cfg.addTemplate("KS", .{ .int = @intCast(ks) });

    const mk = try getKernel(
        &k_bf16_skinny_mm_nax,
        "sushi_dflash2_bf16_skinny_mm_nax",
        &.{ "x", "w" },
        &.{"y"},
        "x_shape w_shape",
    );
    return api.launch1(mk, &.{ x, w }, &cfg);
}

pub fn launchBf16SkinnyMmSimd(x: Arr, w: Arr) !Arr {
    const xsh = api.getShape(x);
    const wsh = api.getShape(w);
    if (xsh.len != 2 or wsh.len != 2 or xsh[0] <= 0 or xsh[1] <= 0 or wsh[0] <= 0 or xsh[1] != wsh[1]) {
        return error.InvalidDFlash2TensorShape;
    }
    const dt = api.dtype(x);
    if ((dt != .bfloat16 and dt != .float32) or api.dtype(w) != dt) return error.UnsupportedDFlash2Dtype;
    const m: u32 = @intCast(xsh[0]);
    const k: u32 = @intCast(xsh[1]);
    const n: u32 = @intCast(wsh[0]);
    if (m > 32) return error.InvalidDFlash2TensorShape;
    const use_smat = dt == .bfloat16 and m >= 2 and (k % 32) == 0;
    const ks: u32 = if (use_smat) 4 else if (k >= 256) 8 else 4;
    const tiles_n: c_int = @intCast(if (use_smat) (n + 7) / 8 else n);
    const tiles_m: c_int = @intCast((m + 15) / 16);
    const tg_x: c_int = @intCast(ks * 32);

    var cfg: api.KernelConfig = .{
        .grid = .{ tiles_n * tg_x, tiles_m, 1 },
        .group = .{ tg_x, 1, 1 },
    };
    try cfg.addOutput(&.{ xsh[0], wsh[0] }, dt);
    try cfg.addTemplate("T", .{ .dtype = dt });
    try cfg.addTemplate("KS", .{ .int = @intCast(ks) });

    const mk = try getKernel(
        &k_bf16_skinny_mm,
        "sushi_dflash2_bf16_skinny_mm",
        &.{ "x", "w" },
        &.{"y"},
        "x_shape w_shape",
    );
    return api.launch1(mk, &.{ x, w }, &cfg);
}

fn projectLinear(pass: Stream, lin: Linear, x: Arr, out: *Arr, scratch: ?*dense_linear.Scratch) !void {
    if (lin == .bf16) {
        const w = lin.bf16;
        const xsh = api.getShape(x);
        const x_dt = api.dtype(x);
        const w_dt = api.dtype(w.weight);
        const out_dt = if (scratch) |sc| (sc.out_dtype orelse x_dt) else x_dt;
        if (xsh.len == 2 and xsh[0] >= 1 and xsh[0] <= 32 and xsh[1] == @as(c_int, @intCast(w.k)) and x_dt == w_dt and out_dt == w_dt) {
            if (w_dt == .bfloat16 and swaAttnNaxAvailable() and (w.k % 32) == 0) {
                out.* = try launchBf16SkinnyMmNax(x, w.weight);
                return;
            }
            if (w_dt == .bfloat16 or w_dt == .float32) {
                out.* = try launchBf16SkinnyMmSimd(x, w.weight);
                return;
            }
        }
    }
    try lin.project(pass, x, out, scratch);
}

fn launchSwiglu(gate: Arr, up: Arr) !Arr {
    const sh = api.getShape(gate);
    if (sh.len != 2 or sh[0] <= 0 or sh[1] <= 0) return error.InvalidDFlash2TensorShape;
    const dt = api.dtype(gate);
    const total: i64 = @as(i64, sh[0]) * @as(i64, sh[1]);
    const gx: c_int = @intCast(@divTrunc(total + 255, 256) * 256);

    var cfg: api.KernelConfig = .{
        .grid = .{ gx, 1, 1 },
        .group = .{ 256, 1, 1 },
    };
    try cfg.addOutput(sh, dt);
    try cfg.addTemplate("T", .{ .dtype = dt });

    const mk = try getKernel(
        &k_swiglu,
        "sushi_dflash2_swiglu",
        &.{ "gate", "up" },
        &.{"y"},
        "gate_shape",
    );
    return api.launch1(mk, &.{ gate, up }, &cfg);
}

pub fn launchTopkLogits(logits: Arr, k_top: u32) ![2]Arr {
    const sh = api.getShape(logits);
    if (sh.len != 2 or sh[0] <= 0 or sh[1] <= 0) return error.InvalidDFlash2TensorShape;
    const dt = api.dtype(logits);
    const m: c_int = sh[0];
    const v: u32 = @intCast(sh[1]);
    const k_eff: u32 = @min(k_top, v);
    if (k_eff == 0 or k_eff > MAX_TOPK) return error.InvalidDFlash2Config;

    // Choose n_chunks so n_chunks * k_eff <= 512 and chunk_size stays well-balanced for V=202,048.
    const max_chunks: u32 = @min(@as(u32, 16), 512 / k_eff);
    const n_chunks: u32 = if (v <= 512) 1 else max_chunks;

    var cfg1: api.KernelConfig = .{
        .grid = .{ 256, @intCast(n_chunks), m },
        .group = .{ 256, 1, 1 },
    };
    try cfg1.addOutput(&.{ m, @intCast(n_chunks), @intCast(k_eff) }, .float32);
    try cfg1.addOutput(&.{ m, @intCast(n_chunks), @intCast(k_eff) }, .uint32);
    try cfg1.addTemplate("T", .{ .dtype = dt });
    try cfg1.addTemplate("K", .{ .int = @intCast(k_eff) });
    try cfg1.addTemplate("N_CHUNKS", .{ .int = @intCast(n_chunks) });

    const mk1 = try getKernel(
        &k_topk_part,
        "sushi_dflash2_topk_part",
        &.{"logits"},
        &.{ "part_v", "part_i" },
        "logits_shape",
    );
    const parts = try api.launch2(mk1, &.{logits}, &cfg1);
    defer {
        api.free(parts[0]);
        api.free(parts[1]);
    }
    if (n_chunks == 1) {
        const flat_v = try api.reshape(parts[0], &.{ m, @intCast(k_eff) });
        errdefer api.free(flat_v);
        const flat_i = try api.reshape(parts[1], &.{ m, @intCast(k_eff) });
        return .{ flat_v, flat_i };
    }

    var cfg2: api.KernelConfig = .{
        .grid = .{ 256, m, 1 },
        .group = .{ 256, 1, 1 },
    };
    try cfg2.addOutput(&.{ m, @intCast(k_eff) }, .float32);
    try cfg2.addOutput(&.{ m, @intCast(k_eff) }, .uint32);
    try cfg2.addTemplate("K", .{ .int = @intCast(k_eff) });
    try cfg2.addTemplate("N_CHUNKS", .{ .int = @intCast(n_chunks) });

    const mk2 = try getKernel(
        &k_topk_merge,
        "sushi_dflash2_topk_merge",
        &.{ "part_v", "part_i" },
        &.{ "cand_v", "cand_i" },
        "",
    );
    return api.launch2(mk2, &.{ parts[0], parts[1] }, &cfg2);
}

pub fn launchSelectorEdges(
    hp: Arr,
    pred_cb: Arr,
    succ_cb: Arr,
    cand_ids: Arr,
    anchor_id: u32,
) !Arr {
    const hsh = api.getShape(hp);
    const csh = api.getShape(cand_ids);
    const psh = api.getShape(pred_cb);
    const ssh = api.getShape(succ_cb);
    if (hsh.len != 2 or csh.len != 2 or psh.len != 2 or ssh.len != 2 or hsh[0] <= 0 or hsh[0] != csh[0]) {
        return error.InvalidDFlash2TensorShape;
    }
    const m: c_int = hsh[0];
    const rank: c_int = hsh[1];
    const k_top: c_int = csh[1];
    if (rank <= 0 or rank > @as(c_int, @intCast(MAX_SELECTOR_RANK)) or k_top <= 0 or k_top > 64) {
        return error.InvalidDFlash2Config;
    }
    if (psh[0] <= 0 or psh[0] != ssh[0] or psh[1] != rank or ssh[1] != rank) {
        return error.InvalidDFlash2TensorShape;
    }
    const dt = api.dtype(hp);
    if ((dt != .bfloat16 and dt != .float32) or api.dtype(pred_cb) != dt or api.dtype(succ_cb) != dt) {
        return error.UnsupportedDFlash2Dtype;
    }

    const anchor_arr = try api.newData(&anchor_id, &.{}, .uint32);
    defer api.free(anchor_arr);

    var cfg: api.KernelConfig = .{
        .grid = .{ 128, m, k_top },
        .group = .{ 128, 1, 1 },
    };
    try cfg.addOutput(&.{ m, k_top, k_top }, .float32);
    try cfg.addTemplate("T", .{ .dtype = dt });
    try cfg.addTemplate("K", .{ .int = k_top });
    try cfg.addTemplate("RANK", .{ .int = rank });

    const mk = try getKernel(
        &k_selector_edges,
        "sushi_dflash2_selector_edges",
        &.{ "hp", "pred_cb", "succ_cb", "cand_ids", "anchor_id" },
        &.{"edges"},
        "hp_shape pred_cb_shape",
    );
    return api.launch1(mk, &.{ hp, pred_cb, succ_cb, cand_ids, anchor_arr }, &cfg);
}

// ── Target Tap Ingestion & Bidirectional Block Forward ──

fn ensure2D(a: Arr, expected_h: u32) !Arr {
    const sh = api.getShape(a);
    if (sh.len == 2) {
        if (sh[1] != @as(c_int, @intCast(expected_h))) return error.InvalidDFlash2TensorShape;
        return api.retain(a);
    }
    if (sh.len == 3 and sh[0] == 1 and sh[2] == @as(c_int, @intCast(expected_h))) {
        return api.reshape(a, &.{ sh[1], sh[2] });
    }
    return error.InvalidDFlash2TensorShape;
}

/// Projects target hidden-state taps `[target_layer_ids]` (`[T, H]` or `[1, T, H]` each)
/// through `fc` -> `hidden_norm` -> per-layer `(k_proj + k_norm + RoPE, v_proj)` and scatters
/// them into `state`'s persistent BF16 KV ring buffers at `[state.abs_pos, state.abs_pos + T)`.
pub fn ingestTargetTaps(
    weights: *const DFlash2Weights,
    state: *DFlash2State,
    pass: Stream,
    captures: []const Arr,
) !void {
    const cfg = &weights.config;
    if (captures.len != cfg.target_layer_ids.len) return error.InvalidDFlash2TapCount;
    if (captures.len == 0) return;

    var flat_caps: [16]Arr = @splat(api.none);
    if (captures.len > flat_caps.len) return error.InvalidDFlash2TapCount;
    defer for (flat_caps[0..captures.len]) |a| api.free(a);

    var t_total: u32 = 0;
    for (captures, 0..) |cap, i| {
        flat_caps[i] = try ensure2D(cap, cfg.hidden_size);
        const rows: u32 = @intCast(api.getShape(flat_caps[i])[0]);
        if (i == 0) t_total = rows else if (rows != t_total) return error.InvalidDFlash2TensorShape;
    }
    if (t_total == 0) return;

    // Tokens older than `min(ring_cap, sliding_window - 1)` from the tail cannot survive in the ring.
    var skip: u32 = 0;
    const max_keep: u32 = if (cfg.allSliding()) @min(state.ring_cap, cfg.sliding_window - 1) else state.ring_cap;
    if (t_total > max_keep) skip = t_total - max_keep;
    const end_pos = std.math.add(u32, state.abs_pos, t_total) catch return error.DFlash2PositionOverflow;
    const start_pos = state.abs_pos + skip;

    var trimmed_caps: [16]Arr = @splat(api.none);
    defer for (trimmed_caps[0..captures.len]) |a| api.free(a);
    const h_c: c_int = @intCast(cfg.hidden_size);
    for (0..captures.len) |i| {
        trimmed_caps[i] = if (skip > 0)
            try api.slice(flat_caps[i], &.{ @intCast(skip), 0 }, &.{ @intCast(t_total), h_c }, &.{ 1, 1 })
        else
            try api.retain(flat_caps[i]);
    }

    const cat_raw = try api.concat(trimmed_caps[0..captures.len], 1);
    defer api.free(cat_raw);
    const cat = if (api.dtype(cat_raw) == weights.act_dtype)
        try api.retain(cat_raw)
    else
        try api.astype(cat_raw, weights.act_dtype);
    defer api.free(cat);

    // DFlash-2 INT4 assistant runs W4A16 (unquantized BF16 activations).
    var w4a16: dense_linear.Scratch = .{ .act_mode = .w4a16, .out_dtype = weights.act_dtype };
    var fc_out = api.none;
    defer api.free(fc_out);
    try projectLinear(pass, weights.fc, cat, &fc_out, &w4a16);

    const h_ctx = try rmsNorm(pass, fc_out, weights.hidden_norm, cfg.rms_norm_eps);
    defer api.free(h_ctx);

    var wrote_any = false;
    errdefer if (wrote_any) {
        // Any layer that already scattered into the ring may have overwritten older wrapped slots;
        // advance `max_written` so `writtenFloor()` never exposes overwritten ring entries.
        state.max_written = @max(state.max_written, end_pos);
    };
    for (weights.layers, state.layers) |*lw, *ring| {
        var kv_outs = [_]Arr{ api.none, api.none };
        defer for (kv_outs) |a| api.free(a);
        try dense_linear.projectShared(pass, h_ctx, &.{ lw.k_proj, lw.v_proj }, &kv_outs, &w4a16);
        wrote_any = true;
        try launchKvRingWrite(
            kv_outs[0],
            kv_outs[1],
            lw.k_norm,
            ring.k,
            ring.v,
            cfg.num_key_value_heads,
            cfg.head_dim,
            state.ring_cap,
            cfg.rms_norm_eps,
            cfg.rope_theta,
            start_pos,
        );
    }

    if (skip > 0) {
        state.written_start_pos = start_pos;
    }
    state.abs_pos = end_pos;
    state.max_written = @max(state.max_written, end_pos);
}

fn sliceRows2D(a: Arr, start: usize, end: usize) !Arr {
    const sh = api.getShape(a);
    if (sh.len != 2 or sh[0] <= 0 or start >= end or end > @as(usize, @intCast(sh[0]))) {
        return error.InvalidDFlash2TensorShape;
    }
    return api.slice(a, &.{ @intCast(start), 0 }, &.{ @intCast(end), sh[1] }, &.{ 1, 1 });
}

fn concatAxis0OrRetain(parts: []const Arr) !Arr {
    if (parts.len == 0) return error.InvalidDFlash2TensorShape;
    if (parts.len == 1) return api.retain(parts[0]);
    return api.concat(parts, 0);
}

const max_batch_chunk_rows: usize = 32;

pub const IngestBatchItem = struct {
    state: *DFlash2State,
    captures: []const Arr,
};

fn ingestTargetTapsChunk(
    weights: *const DFlash2Weights,
    pass: Stream,
    items: []const IngestBatchItem,
) !void {
    const cfg = &weights.config;
    const n_taps = cfg.target_layer_ids.len;
    if (items.len == 0 or n_taps == 0) return;
    if (items.len == 1) return ingestTargetTaps(weights, items[0].state, pass, items[0].captures);
    if (items.len > max_batch_chunk_rows) return error.InvalidDFlash2TensorShape;

    var item_cats: [max_batch_chunk_rows]Arr = @splat(api.none);
    var kept_lens: [max_batch_chunk_rows]u32 = undefined;
    var start_positions: [max_batch_chunk_rows]u32 = undefined;
    var end_positions: [max_batch_chunk_rows]u32 = undefined;
    var skips: [max_batch_chunk_rows]u32 = undefined;
    var active_idx: [max_batch_chunk_rows]usize = undefined;
    var n_active: usize = 0;
    defer for (item_cats[0..n_active]) |a| api.free(a);

    const h_c: c_int = @intCast(cfg.hidden_size);
    const max_keep_cfg: u32 = if (cfg.allSliding()) cfg.sliding_window - 1 else std.math.maxInt(u32);

    for (items, 0..) |item, i| {
        if (item.captures.len != n_taps) return error.InvalidDFlash2TapCount;
        var flat_caps: [16]Arr = @splat(api.none);
        if (n_taps > flat_caps.len) return error.InvalidDFlash2TapCount;
        defer for (flat_caps[0..n_taps]) |a| api.free(a);

        var t_total: u32 = 0;
        for (item.captures, 0..) |cap, ti| {
            flat_caps[ti] = try ensure2D(cap, cfg.hidden_size);
            const rows: u32 = @intCast(api.getShape(flat_caps[ti])[0]);
            if (ti == 0) t_total = rows else if (rows != t_total) return error.InvalidDFlash2TensorShape;
        }
        if (t_total == 0) continue;

        const max_keep: u32 = @min(item.state.ring_cap, max_keep_cfg);
        const skip: u32 = if (t_total > max_keep) t_total - max_keep else 0;
        const end_pos = std.math.add(u32, item.state.abs_pos, t_total) catch return error.DFlash2PositionOverflow;
        const start_pos = item.state.abs_pos + skip;

        var trimmed_caps: [16]Arr = @splat(api.none);
        defer for (trimmed_caps[0..n_taps]) |a| api.free(a);
        for (0..n_taps) |ti| {
            trimmed_caps[ti] = if (skip > 0)
                try api.slice(flat_caps[ti], &.{ @intCast(skip), 0 }, &.{ @intCast(t_total), h_c }, &.{ 1, 1 })
            else
                try api.retain(flat_caps[ti]);
        }

        const cat_raw = if (n_taps == 1) try api.retain(trimmed_caps[0]) else try api.concat(trimmed_caps[0..n_taps], 1);
        defer api.free(cat_raw);
        item_cats[n_active] = if (api.dtype(cat_raw) == weights.act_dtype)
            try api.retain(cat_raw)
        else
            try api.astype(cat_raw, weights.act_dtype);
        kept_lens[n_active] = t_total - skip;
        start_positions[n_active] = start_pos;
        end_positions[n_active] = end_pos;
        skips[n_active] = skip;
        active_idx[n_active] = i;
        n_active += 1;
    }

    if (n_active == 0) return;
    if (n_active == 1) {
        const idx = active_idx[0];
        return ingestTargetTaps(weights, items[idx].state, pass, items[idx].captures);
    }

    const cat = try concatAxis0OrRetain(item_cats[0..n_active]);
    defer api.free(cat);

    var w4a16: dense_linear.Scratch = .{ .act_mode = .w4a16, .out_dtype = weights.act_dtype };
    var fc_out = api.none;
    defer api.free(fc_out);
    try projectLinear(pass, weights.fc, cat, &fc_out, &w4a16);

    const h_ctx = try rmsNorm(pass, fc_out, weights.hidden_norm, cfg.rms_norm_eps);
    defer api.free(h_ctx);

    var wrote_any = false;
    errdefer if (wrote_any) {
        for (0..n_active) |ai| {
            const st = items[active_idx[ai]].state;
            st.max_written = @max(st.max_written, end_positions[ai]);
        }
    };

    for (weights.layers, 0..) |*lw, li| {
        var kv_outs = [_]Arr{ api.none, api.none };
        defer for (kv_outs) |a| api.free(a);
        try dense_linear.projectShared(pass, h_ctx, &.{ lw.k_proj, lw.v_proj }, &kv_outs, &w4a16);
        wrote_any = true;
        var off: usize = 0;
        for (0..n_active) |ai| {
            const end = off + kept_lens[ai];
            const k_i = try sliceRows2D(kv_outs[0], off, end);
            defer api.free(k_i);
            const v_i = try sliceRows2D(kv_outs[1], off, end);
            defer api.free(v_i);
            const st = items[active_idx[ai]].state;
            try launchKvRingWrite(
                k_i,
                v_i,
                lw.k_norm,
                st.layers[li].k,
                st.layers[li].v,
                cfg.num_key_value_heads,
                cfg.head_dim,
                st.ring_cap,
                cfg.rms_norm_eps,
                cfg.rope_theta,
                start_positions[ai],
            );
            off = end;
        }
    }

    for (0..n_active) |ai| {
        const st = items[active_idx[ai]].state;
        if (skips[ai] > 0) {
            st.written_start_pos = start_positions[ai];
        }
        st.abs_pos = end_positions[ai];
        st.max_written = @max(st.max_written, end_positions[ai]);
    }
}

/// Batched target-tap ingestion across multiple slots.
/// Concatenates kept taps across slots into chunks of `<= 32` rows so `fc` and `5×(k_proj, v_proj)`
/// weights are read ONCE per chunk instead of once per slot.
pub fn ingestTargetTapsBatch(
    weights: *const DFlash2Weights,
    pass: Stream,
    items: []const IngestBatchItem,
) !void {
    const cfg = &weights.config;
    const n_taps = cfg.target_layer_ids.len;
    if (items.len == 0 or n_taps == 0) return;
    if (items.len == 1) return ingestTargetTaps(weights, items[0].state, pass, items[0].captures);

    // Validate all items upfront (duplicates, tap counts, shapes, hidden dim, position overflow)
    // before executing any chunk so invalid inputs never leave earlier chunks partially mutated.
    for (items, 0..) |it, i| {
        for (items[i + 1 ..]) |other| {
            if (it.state == other.state) return error.InvalidDFlash2TensorShape;
        }
        if (it.captures.len != n_taps) return error.InvalidDFlash2TapCount;
        var t_total: u32 = 0;
        for (it.captures, 0..) |cap, ti| {
            const sh = api.getShape(cap);
            const rows_ti: u32 = if (sh.len == 2 and sh[0] >= 0 and sh[1] == @as(c_int, @intCast(cfg.hidden_size)))
                @intCast(sh[0])
            else if (sh.len == 3 and sh[0] == 1 and sh[1] >= 0 and sh[2] == @as(c_int, @intCast(cfg.hidden_size)))
                @intCast(sh[1])
            else
                return error.InvalidDFlash2TensorShape;
            if (ti == 0) t_total = rows_ti else if (rows_ti != t_total) return error.InvalidDFlash2TensorShape;
        }
        _ = std.math.add(u32, it.state.abs_pos, t_total) catch return error.DFlash2PositionOverflow;
    }

    const max_keep_cfg: u32 = if (cfg.allSliding()) cfg.sliding_window - 1 else std.math.maxInt(u32);
    var chunk_start: usize = 0;
    while (chunk_start < items.len) {
        var chunk_end: usize = chunk_start;
        var chunk_rows: usize = 0;
        while (chunk_end < items.len) {
            const it = items[chunk_end];
            const sh = api.getShape(it.captures[0]);
            const raw_rows: u32 = if (sh.len == 2) @intCast(sh[0]) else @intCast(sh[1]);
            const max_keep: u32 = @min(it.state.ring_cap, max_keep_cfg);
            const kept_i: usize = @min(raw_rows, max_keep);
            if (kept_i > max_batch_chunk_rows) {
                if (chunk_end > chunk_start) break;
                try ingestTargetTaps(weights, it.state, pass, it.captures);
                chunk_start += 1;
                chunk_end = chunk_start;
                chunk_rows = 0;
                continue;
            }
            if (chunk_end > chunk_start and (chunk_rows + kept_i > max_batch_chunk_rows or (chunk_end - chunk_start) >= max_batch_chunk_rows)) break;
            chunk_rows += kept_i;
            chunk_end += 1;
        }
        if (chunk_end > chunk_start) {
            try ingestTargetTapsChunk(weights, pass, items[chunk_start..chunk_end]);
            chunk_start = chunk_end;
        }
    }
}

/// Runs the 5 bidirectional SWA-2048 DFlash-2 layers + `final_norm` over raw `noise_embeds` (`[L, H]`).
/// Does NOT mutate `state`'s KV ring buffers (block KV stays transient).
pub fn forwardHidden(
    weights: *const DFlash2Weights,
    state: *const DFlash2State,
    pass: Stream,
    noise_embeds: Arr,
    anchor_pos: u32,
) !Arr {
    const cfg = &weights.config;
    const x0_2d = try ensure2D(noise_embeds, cfg.hidden_size);
    defer api.free(x0_2d);
    var x = if (api.dtype(x0_2d) == weights.act_dtype)
        try api.retain(x0_2d)
    else
        try api.astype(x0_2d, weights.act_dtype);
    errdefer api.free(x);

    var w4a16: dense_linear.Scratch = .{ .act_mode = .w4a16, .out_dtype = weights.act_dtype };
    const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(cfg.head_dim)));
    const swa_ctx_start = state.validStartPos();
    const full_ctx_start = state.writtenStartPos();
    const ctx_end = state.abs_pos;

    for (weights.layers, state.layers) |*lw, *ring| {
        // 1. Attention sublayer: input_layernorm -> [attention_conv.prepare] -> QKV -> SWA attn -> o_proj -> [attention_conv.finish + res]
        const normed = try rmsNorm(pass, x, lw.input_layernorm, cfg.rms_norm_eps);
        defer api.free(normed);

        var attn_dyn = api.none;
        defer api.free(attn_dyn);
        const attn_in = if (lw.attention_conv) |*cv| blk: {
            try projectLinear(pass, cv.kernel_projection, normed, &attn_dyn, &w4a16);
            break :blk try launchDynConv(normed, attn_dyn, cv.base_kernel, null, cfg.conv_kernel_size, cfg.conv_group_size, 0);
        } else try api.retain(normed);
        defer api.free(attn_in);

        var qkv = [_]Arr{ api.none, api.none, api.none };
        defer for (qkv) |a| api.free(a);
        try dense_linear.projectShared(pass, attn_in, &.{ lw.q_proj, lw.k_proj, lw.v_proj }, &qkv, &w4a16);

        const qk_rot = try launchQkNormRopePair(qkv[0], qkv[1], lw.q_norm, lw.k_norm, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, cfg.rms_norm_eps, cfg.rope_theta, anchor_pos);
        const q_rot = qk_rot[0];
        const k_rot = qk_rot[1];
        defer api.free(q_rot);
        defer api.free(k_rot);

        const win: u32 = if (lw.is_sliding) cfg.sliding_window else 0;
        const ctx_start: u32 = if (lw.is_sliding) swa_ctx_start else full_ctx_start;
        const use_nax_swa = swaAttnNaxAvailable() and
            weights.act_dtype == .bfloat16 and
            cfg.head_dim == 128 and
            cfg.num_key_value_heads >= 1 and
            cfg.num_attention_heads % cfg.num_key_value_heads == 0 and
            (cfg.num_attention_heads / cfg.num_key_value_heads) <= 16;
        const use_simd16_swa = !use_nax_swa and
            weights.act_dtype == .bfloat16 and
            cfg.head_dim == 128 and
            cfg.num_key_value_heads >= 1 and
            cfg.num_attention_heads % cfg.num_key_value_heads == 0 and
            (cfg.num_attention_heads / cfg.num_key_value_heads) <= 8;
        const attn_out = if (use_nax_swa)
            try launchSwaAttnNax(
                q_rot,
                ring.k,
                ring.v,
                k_rot,
                qkv[2],
                cfg.num_attention_heads,
                cfg.num_key_value_heads,
                state.ring_cap,
                win,
                ctx_start,
                ctx_end,
                anchor_pos,
                attn_scale,
            )
        else if (use_simd16_swa)
            try launchSwaAttnSimd16(
                q_rot,
                ring.k,
                ring.v,
                k_rot,
                qkv[2],
                cfg.num_attention_heads,
                cfg.num_key_value_heads,
                state.ring_cap,
                win,
                ctx_start,
                ctx_end,
                anchor_pos,
                attn_scale,
            )
        else
            try launchSwaAttn(
                q_rot,
                ring.k,
                ring.v,
                k_rot,
                qkv[2],
                cfg.num_attention_heads,
                cfg.num_key_value_heads,
                cfg.head_dim,
                state.ring_cap,
                win,
                ctx_start,
                ctx_end,
                anchor_pos,
                attn_scale,
            );
        defer api.free(attn_out);

        var o_out = api.none;
        defer api.free(o_out);
        try lw.o_proj.project(pass, attn_out, &o_out, &w4a16);

        const h_post_attn = if (lw.attention_conv) |*cv|
            try launchDynConv(o_out, attn_dyn, cv.base_kernel, x, cfg.conv_kernel_size, cfg.conv_group_size, 1)
        else
            try api.binary(.add, x, o_out);
        api.free(x);
        x = h_post_attn;

        // 2. MLP sublayer: post_attention_layernorm -> [mlp_conv.prepare] -> SwiGLU -> down_proj -> [mlp_conv.finish + res]
        const ff_normed = try rmsNorm(pass, x, lw.post_attention_layernorm, cfg.rms_norm_eps);
        defer api.free(ff_normed);

        var mlp_dyn = api.none;
        defer api.free(mlp_dyn);
        const mlp_in = if (lw.mlp_conv) |*cv| blk: {
            try projectLinear(pass, cv.kernel_projection, ff_normed, &mlp_dyn, &w4a16);
            break :blk try launchDynConv(ff_normed, mlp_dyn, cv.base_kernel, null, cfg.conv_kernel_size, cfg.conv_group_size, 0);
        } else try api.retain(ff_normed);
        defer api.free(mlp_in);

        const act = if (try dense_linear.tryProjectSwiglu(pass, mlp_in, lw.gate_proj, lw.up_proj, &w4a16)) |fused|
            fused
        else blk: {
            var gu = [_]Arr{ api.none, api.none };
            defer for (gu) |a| api.free(a);
            try dense_linear.projectShared(pass, mlp_in, &.{ lw.gate_proj, lw.up_proj }, &gu, &w4a16);
            break :blk try launchSwiglu(gu[0], gu[1]);
        };
        defer api.free(act);

        var down = api.none;
        defer api.free(down);
        try lw.down_proj.project(pass, act, &down, &w4a16);

        const h_next = if (lw.mlp_conv) |*cv|
            try launchDynConv(down, mlp_dyn, cv.base_kernel, x, cfg.conv_kernel_size, cfg.conv_group_size, 1)
        else
            try api.binary(.add, x, down);
        api.free(x);
        x = h_next;
    }

    const final_h = try rmsNorm(pass, x, weights.final_norm, cfg.rms_norm_eps);
    api.free(x);
    return final_h;
}

fn dynConvBatch(
    x_cat: Arr,
    dyn_cat: Arr,
    base_kernel: Arr,
    residual_cat: ?Arr,
    block_lens: []const u32,
    ksize: u32,
    gsize: u32,
    half: u32,
) !Arr {
    const n = block_lens.len;
    var parts: [max_batch_chunk_rows]Arr = @splat(api.none);
    defer for (parts[0..n]) |a| api.free(a);
    var off: usize = 0;
    for (block_lens, 0..) |bl, i| {
        const end = off + bl;
        const x_i = try sliceRows2D(x_cat, off, end);
        defer api.free(x_i);
        const dyn_i = try sliceRows2D(dyn_cat, off, end);
        defer api.free(dyn_i);
        const res_i: ?Arr = if (residual_cat) |rc| try sliceRows2D(rc, off, end) else null;
        defer if (res_i) |ri| api.free(ri);
        parts[i] = try launchDynConv(x_i, dyn_i, base_kernel, res_i, ksize, gsize, half);
        off = end;
    }
    return concatAxis0OrRetain(parts[0..n]);
}

/// Single `<= 32`-row chunk of batched 5-layer bidirectional SWA-2048 forward.
fn forwardHiddenBatchChunk(
    weights: *const DFlash2Weights,
    states: []const *const DFlash2State,
    anchor_positions: []const u32,
    block_lens: []const u32,
    pass: Stream,
    noise_embeds_cat: Arr,
) !Arr {
    const n = states.len;
    if (n == 0 or n != anchor_positions.len or n != block_lens.len or n > max_batch_chunk_rows) {
        return error.InvalidDFlash2TensorShape;
    }
    if (n == 1) return forwardHidden(weights, states[0], pass, noise_embeds_cat, anchor_positions[0]);

    const cfg = &weights.config;
    const x0_2d = try ensure2D(noise_embeds_cat, cfg.hidden_size);
    defer api.free(x0_2d);
    var total_l: usize = 0;
    for (block_lens) |bl| {
        if (bl == 0) return error.InvalidDFlash2BlockSize;
        total_l += bl;
    }
    if (@as(usize, @intCast(api.getShape(x0_2d)[0])) != total_l or total_l > max_batch_chunk_rows) {
        return error.InvalidDFlash2TensorShape;
    }

    var x = if (api.dtype(x0_2d) == weights.act_dtype)
        try api.retain(x0_2d)
    else
        try api.astype(x0_2d, weights.act_dtype);
    errdefer api.free(x);

    var swa_ctx_starts: [max_batch_chunk_rows]u32 = undefined;
    var full_ctx_starts: [max_batch_chunk_rows]u32 = undefined;
    var ctx_ends: [max_batch_chunk_rows]u32 = undefined;
    for (states, 0..) |st, i| {
        swa_ctx_starts[i] = st.validStartPos();
        full_ctx_starts[i] = st.writtenStartPos();
        ctx_ends[i] = st.abs_pos;
    }

    var w4a16: dense_linear.Scratch = .{ .act_mode = .w4a16, .out_dtype = weights.act_dtype };
    const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(cfg.head_dim)));
    const use_nax_swa = swaAttnNaxAvailable() and
        weights.act_dtype == .bfloat16 and
        cfg.head_dim == 128 and
        cfg.num_key_value_heads >= 1 and
        cfg.num_attention_heads % cfg.num_key_value_heads == 0 and
        (cfg.num_attention_heads / cfg.num_key_value_heads) <= 16;

    const use_simd16_swa = !use_nax_swa and
        weights.act_dtype == .bfloat16 and
        cfg.head_dim == 128 and
        cfg.num_key_value_heads >= 1 and
        cfg.num_attention_heads % cfg.num_key_value_heads == 0 and
        (cfg.num_attention_heads / cfg.num_key_value_heads) <= 8;

    for (weights.layers, 0..) |*lw, li| {
        // 1. Attention sublayer: weights run ONCE across full `[total_L, H]`; conv & SWA slice per slot.
        const normed = try rmsNorm(pass, x, lw.input_layernorm, cfg.rms_norm_eps);
        defer api.free(normed);

        var attn_dyn = api.none;
        defer api.free(attn_dyn);
        const attn_in = if (lw.attention_conv) |*cv| blk: {
            try projectLinear(pass, cv.kernel_projection, normed, &attn_dyn, &w4a16);
            break :blk try dynConvBatch(normed, attn_dyn, cv.base_kernel, null, block_lens, cfg.conv_kernel_size, cfg.conv_group_size, 0);
        } else try api.retain(normed);
        defer api.free(attn_in);

        var qkv = [_]Arr{ api.none, api.none, api.none };
        defer for (qkv) |a| api.free(a);
        try dense_linear.projectShared(pass, attn_in, &.{ lw.q_proj, lw.k_proj, lw.v_proj }, &qkv, &w4a16);

        const win: u32 = if (lw.is_sliding) cfg.sliding_window else 0;
        var attn_parts: [max_batch_chunk_rows]Arr = @splat(api.none);
        defer for (attn_parts[0..n]) |a| api.free(a);
        var off: usize = 0;
        for (states, anchor_positions, block_lens, 0..) |st, anchor_pos, bl, i| {
            const end = off + bl;
            const q_i = try sliceRows2D(qkv[0], off, end);
            defer api.free(q_i);
            const k_i = try sliceRows2D(qkv[1], off, end);
            defer api.free(k_i);
            const v_i = try sliceRows2D(qkv[2], off, end);
            defer api.free(v_i);

            const qk_rot = try launchQkNormRopePair(q_i, k_i, lw.q_norm, lw.k_norm, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, cfg.rms_norm_eps, cfg.rope_theta, anchor_pos);
            defer api.free(qk_rot[0]);
            defer api.free(qk_rot[1]);

            const ctx_start: u32 = if (lw.is_sliding) swa_ctx_starts[i] else full_ctx_starts[i];
            const ring = &st.layers[li];
            attn_parts[i] = if (use_nax_swa)
                try launchSwaAttnNax(
                    qk_rot[0],
                    ring.k,
                    ring.v,
                    qk_rot[1],
                    v_i,
                    cfg.num_attention_heads,
                    cfg.num_key_value_heads,
                    st.ring_cap,
                    win,
                    ctx_start,
                    ctx_ends[i],
                    anchor_pos,
                    attn_scale,
                )
            else if (use_simd16_swa)
                try launchSwaAttnSimd16(
                    qk_rot[0],
                    ring.k,
                    ring.v,
                    qk_rot[1],
                    v_i,
                    cfg.num_attention_heads,
                    cfg.num_key_value_heads,
                    st.ring_cap,
                    win,
                    ctx_start,
                    ctx_ends[i],
                    anchor_pos,
                    attn_scale,
                )
            else
                try launchSwaAttn(
                    qk_rot[0],
                    ring.k,
                    ring.v,
                    qk_rot[1],
                    v_i,
                    cfg.num_attention_heads,
                    cfg.num_key_value_heads,
                    cfg.head_dim,
                    st.ring_cap,
                    win,
                    ctx_start,
                    ctx_ends[i],
                    anchor_pos,
                    attn_scale,
                );
            off = end;
        }
        const attn_out = try concatAxis0OrRetain(attn_parts[0..n]);
        defer api.free(attn_out);

        var o_out = api.none;
        defer api.free(o_out);
        try lw.o_proj.project(pass, attn_out, &o_out, &w4a16);

        const h_post_attn = if (lw.attention_conv) |*cv|
            try dynConvBatch(o_out, attn_dyn, cv.base_kernel, x, block_lens, cfg.conv_kernel_size, cfg.conv_group_size, 1)
        else
            try api.binary(.add, x, o_out);
        api.free(x);
        x = h_post_attn;

        // 2. MLP sublayer: weights run ONCE across full `[total_L, H]`; conv slices per slot.
        const ff_normed = try rmsNorm(pass, x, lw.post_attention_layernorm, cfg.rms_norm_eps);
        defer api.free(ff_normed);

        var mlp_dyn = api.none;
        defer api.free(mlp_dyn);
        const mlp_in = if (lw.mlp_conv) |*cv| blk: {
            try projectLinear(pass, cv.kernel_projection, ff_normed, &mlp_dyn, &w4a16);
            break :blk try dynConvBatch(ff_normed, mlp_dyn, cv.base_kernel, null, block_lens, cfg.conv_kernel_size, cfg.conv_group_size, 0);
        } else try api.retain(ff_normed);
        defer api.free(mlp_in);

        const act = if (try dense_linear.tryProjectSwiglu(pass, mlp_in, lw.gate_proj, lw.up_proj, &w4a16)) |fused|
            fused
        else blk: {
            var gu = [_]Arr{ api.none, api.none };
            defer for (gu) |a| api.free(a);
            try dense_linear.projectShared(pass, mlp_in, &.{ lw.gate_proj, lw.up_proj }, &gu, &w4a16);
            break :blk try launchSwiglu(gu[0], gu[1]);
        };
        defer api.free(act);

        var down = api.none;
        defer api.free(down);
        try lw.down_proj.project(pass, act, &down, &w4a16);

        const h_next = if (lw.mlp_conv) |*cv|
            try dynConvBatch(down, mlp_dyn, cv.base_kernel, x, block_lens, cfg.conv_kernel_size, cfg.conv_group_size, 1)
        else
            try api.binary(.add, x, down);
        api.free(x);
        x = h_next;
    }

    const final_h = try rmsNorm(pass, x, weights.final_norm, cfg.rms_norm_eps);
    api.free(x);
    return final_h;
}

// ── Drafting (Full-Head + Bigram Candidate Selector) ──

pub const default_tree_temp: f32 = 1.4;

pub const DraftOptions = struct {
    /// Block size `L` (`1` anchor + `L - 1` draft tokens). Defaults to `weights.config.block_size`.
    block_size: ?u32 = null,
    /// Uses `candidate_selector` when true and selector weights are present; otherwise full-head scoring.
    use_selector: bool = true,
    /// `<= 0` greedy argmax; `> 0` stochastic softmax sampling.
    temperature: f32 = 0.0,
    /// Required when `temperature > 0`.
    random: ?std.Random = null,
    /// When true, retains `[m, V]` draft logits in `DraftResult.logits` (unscaled, no softcap).
    return_logits: bool = false,
    /// `qad_int4.ActMode` for target's borrowed `lm_head`.
    head_act_mode: qad_int4.ActMode = .w4a16,
    /// When true (with greedy + `use_selector`), builds an adaptive best-first speculative tree over
    /// DFlash-2's `[m, K]` unary + `[m, K, K]` bigram selector lattice instead of a single linear chain.
    build_tree: bool = false,
    /// Softmax temperature scaling raw unscaled `lm_head` + bigram scores during adaptive tree expansion.
    tree_temp: f32 = default_tree_temp,
};

pub const DraftResult = struct {
    /// `[n_drafts]` drafted token IDs (`n_drafts = tree.len - 1`, equals `block_size - 1` on linear).
    tokens: []u32,
    /// `[m * top_k]` candidate IDs when `candidate_selector` ran, else null.
    cand_ids: ?[]u32 = null,
    /// `[m * top_k]` proposal distribution `q` over `cand_ids` when sampled with selector, else null.
    cand_probs: ?[]f32 = null,
    /// `[n_drafts]` per-node conditional probability (softmax share given parent).
    conf: []f32,
    /// Optional `[m, V]` draft logits when `opts.return_logits == true`, else `api.none`.
    logits: Arr = api.none,
    /// Topological tree metadata (`len = 1 + tokens.len`; linear chain when `build_tree == false`).
    tree: types.TreeMeta = .{},

    pub fn deinit(self: *DraftResult, allocator: Allocator) void {
        allocator.free(self.tokens);
        if (self.cand_ids) |c| allocator.free(c);
        if (self.cand_probs) |p| allocator.free(p);
        allocator.free(self.conf);
        api.free(self.logits);
        self.logits = api.none;
    }
};

/// Drafts `block_size - 1` speculative tokens from `last_accepted_tok` using target's RAW un-normed
/// `embed_tokens` (NO `embed_norm`) and target's `lm_head` (`output_multiplier = 1.0`, NO softcap).
pub fn draftBlock(
    allocator: Allocator,
    weights: *const DFlash2Weights,
    state: *const DFlash2State,
    pass: Stream,
    embed_tokens: Linear,
    lm_head: Linear,
    last_accepted_tok: u32,
    opts: DraftOptions,
) !DraftResult {
    const cfg = &weights.config;
    const bs = opts.block_size orelse cfg.block_size;
    if (bs < 2 or bs > cfg.block_size) return error.InvalidDFlash2BlockSize;
    if (!std.math.isFinite(opts.temperature)) return error.InvalidDFlash2Config;
    if (opts.temperature > 0.0 and opts.random == null) return error.MissingRandomGenerator;
    const emb_vocab = embed_tokens.rows();
    if (@as(usize, last_accepted_tok) >= emb_vocab or @as(usize, cfg.mask_token_id) >= emb_vocab) {
        return error.DFlash2TokenOutOfRange;
    }
    if (opts.use_selector) {
        if (weights.selector) |*sel| {
            const cb_vocab: usize = @intCast(api.getShape(sel.predecessor_codebook)[0]);
            if (lm_head.rows() > cb_vocab) return error.DFlash2SelectorVocabMismatch;
            if (@as(usize, last_accepted_tok) >= cb_vocab) return error.DFlash2TokenOutOfRange;
        }
    }

    // 1. Build [last_accepted_tok, MASK, ..., MASK] and gather RAW un-normed embeddings.
    var block_ids_buf: [64]u32 = undefined;
    if (bs > block_ids_buf.len) return error.InvalidDFlash2BlockSize;
    block_ids_buf[0] = last_accepted_tok;
    for (1..bs) |i| block_ids_buf[i] = cfg.mask_token_id;
    const ids_arr = try api.newData(&block_ids_buf, &.{@intCast(bs)}, .uint32);
    defer api.free(ids_arr);

    var noise_embeds = api.none;
    defer api.free(noise_embeds);
    try embed_tokens.embedGather(pass, ids_arr, &noise_embeds);

    // 2. Run 5-layer bidirectional SWA-2048 drafter trunk + final_norm.
    const hidden = try forwardHidden(weights, state, pass, noise_embeds, state.abs_pos);
    defer api.free(hidden);

    // 3. Drop row 0 (anchor position) -> draft positions [1..bs) (`m = bs - 1`).
    const m: usize = bs - 1;
    const draft_hidden = try api.slice(hidden, &.{ 1, 0 }, &.{ @intCast(bs), @intCast(cfg.hidden_size) }, &.{ 1, 1 });
    defer api.free(draft_hidden);

    // 4. Score via target's `lm_head` with output_multiplier = 1.0 and NO softcap.
    var head_sc: dense_linear.Scratch = .{
        .act_mode = opts.head_act_mode,
        .out_dtype = if (weights.act_dtype == .float32) .float32 else .bfloat16,
    };
    var logits = api.none;
    errdefer api.free(logits);
    try lm_head.project(pass, draft_hidden, &logits, &head_sc);

    // 5a. Bigram candidate selector path.
    if (opts.use_selector) {
        if (weights.selector) |*sel| {
            var res = try runCandidateSelectorEx(
                allocator,
                sel,
                cfg.selector_top_k,
                pass,
                draft_hidden,
                logits,
                last_accepted_tok,
                opts.temperature,
                opts.random,
                opts.build_tree,
                opts.tree_temp,
            );
            if (opts.return_logits) {
                res.logits = logits;
            } else {
                api.free(logits);
            }
            return res;
        }
    }

    // 5b. Full-head scoring path (greedy or sampled).
    var res = try runFullHeadSelect(allocator, logits, m, opts.temperature, opts.random);
    res.tree = types.TreeMeta.linear(1 + res.tokens.len);
    if (opts.return_logits) {
        res.logits = logits;
    } else {
        api.free(logits);
    }
    return res;
}

pub const DraftBatchItem = struct {
    state: *const DFlash2State,
    anchor_token: u32,
    block_len: u32,
    draft_out: []u32,
    conf_out: []f32,
};

pub const DraftBatchOptions = struct {
    /// Uses `candidate_selector` when true and selector weights are present; otherwise full-head scoring.
    use_selector: bool = true,
    /// `<= 0` greedy argmax; `> 0` stochastic softmax sampling.
    temperature: f32 = 0.0,
    /// Required when `temperature > 0`.
    random: ?std.Random = null,
    /// `qad_int4.ActMode` for target's borrowed `lm_head`.
    head_act_mode: qad_int4.ActMode = .w4a16,
};

fn draftBlocksBatchChunk(
    allocator: Allocator,
    weights: *const DFlash2Weights,
    pass: Stream,
    embed_tokens: Linear,
    lm_head: Linear,
    items: []const DraftBatchItem,
    opts: DraftBatchOptions,
) !void {
    const n = items.len;
    if (n == 0 or n > max_batch_chunk_rows) return error.InvalidDFlash2TensorShape;
    const cfg = &weights.config;
    if (n == 1) {
        const it = items[0];
        var res = try draftBlock(allocator, weights, it.state, pass, embed_tokens, lm_head, it.anchor_token, .{
            .block_size = it.block_len,
            .use_selector = opts.use_selector,
            .temperature = opts.temperature,
            .random = opts.random,
            .return_logits = false,
            .head_act_mode = opts.head_act_mode,
        });
        defer res.deinit(allocator);
        const m: usize = it.block_len - 1;
        @memcpy(it.draft_out[0..m], res.tokens[0..m]);
        @memcpy(it.conf_out[0..m], res.conf[0..m]);
        return;
    }

    // 1. Build concatenated `[anchor_0, MASK, ..., anchor_1, MASK, ...]` and gather RAW embeddings ONCE.
    var ids_buf: [max_batch_chunk_rows]u32 = undefined;
    var states: [max_batch_chunk_rows]*const DFlash2State = undefined;
    var anchors: [max_batch_chunk_rows]u32 = undefined;
    var block_lens: [max_batch_chunk_rows]u32 = undefined;
    var total_l: usize = 0;
    for (items, 0..) |it, i| {
        const bl: usize = it.block_len;
        ids_buf[total_l] = it.anchor_token;
        for (1..bl) |j| ids_buf[total_l + j] = cfg.mask_token_id;
        states[i] = it.state;
        anchors[i] = it.state.abs_pos;
        block_lens[i] = it.block_len;
        total_l += bl;
    }
    const ids_arr = try api.newData(&ids_buf, &.{@intCast(total_l)}, .uint32);
    defer api.free(ids_arr);

    var noise_embeds = api.none;
    defer api.free(noise_embeds);
    try embed_tokens.embedGather(pass, ids_arr, &noise_embeds);

    // 2. ONE 5-layer bidirectional SWA-2048 drafter forward + final_norm across all slots.
    const hidden_cat = try forwardHiddenBatchChunk(weights, states[0..n], anchors[0..n], block_lens[0..n], pass, noise_embeds);
    defer api.free(hidden_cat);

    // 3. Drop row 0 (anchor) from every slot and concat into `[total_m, H]`.
    var draft_parts: [max_batch_chunk_rows]Arr = @splat(api.none);
    defer for (draft_parts[0..n]) |a| api.free(a);
    var off: usize = 0;
    for (items, 0..) |it, i| {
        const end = off + it.block_len;
        draft_parts[i] = try sliceRows2D(hidden_cat, off + 1, end);
        off = end;
    }
    const draft_hidden_cat = try concatAxis0OrRetain(draft_parts[0..n]);
    defer api.free(draft_hidden_cat);

    // 4. ONE target `lm_head` projection across all slots' draft rows (`output_multiplier = 1.0`, NO softcap).
    var head_sc: dense_linear.Scratch = .{
        .act_mode = opts.head_act_mode,
        .out_dtype = if (weights.act_dtype == .float32) .float32 else .bfloat16,
    };
    var logits_cat = api.none;
    defer api.free(logits_cat);
    try lm_head.project(pass, draft_hidden_cat, &logits_cat, &head_sc);

    // 5a. Bigram candidate selector: ONE top-K + ONE hidden_projection + per-slot edges + ONE evalAll!
    if (opts.use_selector) {
        if (weights.selector) |*sel| {
            const lsh = api.getShape(logits_cat);
            const vocab: usize = @intCast(lsh[1]);
            const k: usize = @min(@as(usize, cfg.selector_top_k), vocab);
            if (k == 0 or k > MAX_TOPK) return error.InvalidDFlash2Config;

            const topk = try launchTopkLogits(logits_cat, @intCast(k));
            defer {
                api.free(topk[0]);
                api.free(topk[1]);
            }

            var w4a16: dense_linear.Scratch = .{ .act_mode = .w4a16, .out_dtype = api.dtype(sel.predecessor_codebook) };
            var hp_cat = api.none;
            defer api.free(hp_cat);
            try projectLinear(pass, sel.hidden_projection, draft_hidden_cat, &hp_cat, &w4a16);

            var edge_arrs: [max_batch_chunk_rows]Arr = @splat(api.none);
            defer for (edge_arrs[0..n]) |a| api.free(a);
            var eval_list: [max_batch_chunk_rows + 2]Arr = undefined;
            eval_list[0] = topk[0];
            eval_list[1] = topk[1];

            var m_off: usize = 0;
            for (items, 0..) |it, i| {
                const m_i: usize = it.block_len - 1;
                const hp_i = try sliceRows2D(hp_cat, m_off, m_off + m_i);
                defer api.free(hp_i);
                const cand_i = try sliceRows2D(topk[1], m_off, m_off + m_i);
                defer api.free(cand_i);
                edge_arrs[i] = try launchSelectorEdges(hp_i, sel.predecessor_codebook, sel.successor_codebook, cand_i, it.anchor_token);
                eval_list[2 + i] = edge_arrs[i];
                m_off += m_i;
            }

            try api.evalAll(eval_list[0 .. 2 + n]);
            const unary_all = try api.data(f32, topk[0]);
            const cand_all = try api.data(u32, topk[1]);

            m_off = 0;
            for (items, 0..) |it, i| {
                const m_i: usize = it.block_len - 1;
                const elem_off = m_off * k;
                const elem_len = m_i * k;
                const edges_data = try api.data(f32, edge_arrs[i]);
                traceSelectorRows(
                    unary_all[elem_off .. elem_off + elem_len],
                    cand_all[elem_off .. elem_off + elem_len],
                    edges_data,
                    m_i,
                    k,
                    opts.temperature,
                    opts.random,
                    it.draft_out[0..m_i],
                    it.conf_out[0..m_i],
                    null,
                );
                m_off += m_i;
            }
            return;
        }
    }

    // 5b. Full-head scoring path.
    if (opts.temperature <= 0.0) {
        const top1 = try launchTopkLogits(logits_cat, 1);
        defer {
            api.free(top1[0]);
            api.free(top1[1]);
        }
        const logits_f32 = if (api.dtype(logits_cat) == .float32)
            try api.retain(logits_cat)
        else
            try api.astype(logits_cat, .float32);
        defer api.free(logits_f32);
        const shifted = try api.binary(.subtract, logits_f32, top1[0]);
        defer api.free(shifted);
        const exps = try api.unary(.exp, shifted);
        defer api.free(exps);
        const denom = try api.sumAxis(exps, 1, false);
        defer api.free(denom);
        try api.evalAll(&.{ top1[1], denom });
        const ids_all = try api.data(u32, top1[1]);
        const denom_all = try api.data(f32, denom);
        var m_off: usize = 0;
        for (items) |it| {
            const m_i: usize = it.block_len - 1;
            @memcpy(it.draft_out[0..m_i], ids_all[m_off .. m_off + m_i]);
            for (0..m_i) |t| {
                const dv = denom_all[m_off + t];
                it.conf_out[t] = if (std.math.isFinite(dv) and dv > 0.0) (1.0 / dv) else 0.0;
            }
            m_off += m_i;
        }
        return;
    }

    const logits_f32 = if (api.dtype(logits_cat) == .float32)
        try api.retain(logits_cat)
    else
        try api.astype(logits_cat, .float32);
    defer api.free(logits_f32);
    const data_all = try api.data(f32, logits_f32);
    const vocab: usize = @intCast(api.getShape(logits_cat)[1]);
    var m_off: usize = 0;
    for (items) |it| {
        const m_i: usize = it.block_len - 1;
        sampleFullHeadRows(data_all[m_off * vocab .. (m_off + m_i) * vocab], m_i, vocab, opts.temperature, opts.random.?, it.draft_out[0..m_i], it.conf_out[0..m_i]);
        m_off += m_i;
    }
}

/// Batched DFlash-2 speculative block drafting across multiple concurrent slots.
/// Reads DFlash-2 trunk, `embed_tokens`, `lm_head`, and `selector.hidden_projection` weights
/// ONCE per `<= 32`-row chunk instead of once per slot, and finishes with a single `api.evalAll` sync.
pub fn draftBlocksBatch(
    allocator: Allocator,
    weights: *const DFlash2Weights,
    pass: Stream,
    embed_tokens: Linear,
    lm_head: Linear,
    items: []const DraftBatchItem,
    opts: DraftBatchOptions,
) !void {
    if (items.len == 0) return;
    if (!std.math.isFinite(opts.temperature)) return error.InvalidDFlash2Config;
    if (opts.temperature > 0.0 and opts.random == null) return error.MissingRandomGenerator;

    const cfg = &weights.config;
    const emb_vocab = embed_tokens.rows();
    if (@as(usize, cfg.mask_token_id) >= emb_vocab) return error.DFlash2TokenOutOfRange;
    var sel_cb_vocab: ?usize = null;
    if (opts.use_selector) {
        if (weights.selector) |*sel| {
            const cb_vocab: usize = @intCast(api.getShape(sel.predecessor_codebook)[0]);
            if (lm_head.rows() > cb_vocab or @as(usize, @intCast(api.getShape(sel.successor_codebook)[0])) < lm_head.rows()) {
                return error.DFlash2SelectorVocabMismatch;
            }
            sel_cb_vocab = cb_vocab;
        }
    }

    for (items) |it| {
        if (it.block_len < 2 or it.block_len > cfg.block_size) return error.InvalidDFlash2BlockSize;
        const m: usize = it.block_len - 1;
        if (it.draft_out.len < m or it.conf_out.len < m) return error.InvalidDFlash2TensorShape;
        if (@as(usize, it.anchor_token) >= emb_vocab) return error.DFlash2TokenOutOfRange;
        if (sel_cb_vocab) |cb_v| {
            if (@as(usize, it.anchor_token) >= cb_v) return error.DFlash2TokenOutOfRange;
        }
    }

    if (items.len == 1) {
        return draftBlocksBatchChunk(allocator, weights, pass, embed_tokens, lm_head, items, opts);
    }

    var cs: usize = 0;
    while (cs < items.len) {
        var ce: usize = cs;
        var chunk_l: usize = 0;
        while (ce < items.len) {
            const bl: usize = items[ce].block_len;
            if (ce > cs and chunk_l + bl > max_batch_chunk_rows) break;
            chunk_l += bl;
            ce += 1;
            if (bl > max_batch_chunk_rows) break;
        }
        try draftBlocksBatchChunk(allocator, weights, pass, embed_tokens, lm_head, items[cs..ce], opts);
        cs = ce;
    }
}

fn traceSelectorRows(
    unary_data: []const f32,
    cand_data: []const u32,
    edges_data: []const f32,
    m: usize,
    k: usize,
    temperature: f32,
    random: ?std.Random,
    tokens_out: []u32,
    conf_out: []f32,
    cand_probs_out: ?[]f32,
) void {
    const stochastic = temperature > 0.0;
    var scores_buf: [MAX_TOPK]f32 = undefined;
    var prev_idx: usize = 0;
    for (0..m) |t| {
        const scores = scores_buf[0..k];
        const edge_row_off = (t * k + (if (t == 0) 0 else prev_idx)) * k;
        for (scores, 0..) |*sc, j| {
            const raw = unary_data[t * k + j] + edges_data[edge_row_off + j];
            sc.* = if (std.math.isNan(raw)) -std.math.inf(f32) else raw;
        }

        var choice: usize = 0;
        if (!stochastic) {
            for (scores, 0..) |sc, j| {
                if (sc > scores[choice] or (sc == scores[choice] and cand_data[t * k + j] < cand_data[t * k + choice])) {
                    choice = j;
                }
            }
            conf_out[t] = softmaxShare(scores, choice, 1.0);
        } else {
            var q_local: [MAX_TOPK]f32 = undefined;
            const q_row = if (cand_probs_out) |cp| cp[t * k .. (t + 1) * k] else q_local[0..k];
            var mx: f32 = -std.math.inf(f32);
            for (scores) |sc| mx = @max(mx, sc);
            var total: f32 = 0.0;
            if (std.math.isFinite(mx)) {
                for (scores, q_row) |sc, *qv| {
                    qv.* = @exp((sc - mx) / temperature);
                    total += qv.*;
                }
            }
            if (!std.math.isFinite(total) or total <= 0.0) {
                const u_prob: f32 = 1.0 / @as(f32, @floatFromInt(k));
                @memset(q_row, u_prob);
            } else {
                for (q_row) |*qv| qv.* /= total;
            }
            const u = random.?.float(f32);
            var acc: f32 = 0.0;
            choice = k - 1;
            for (q_row, 0..) |qv, j| {
                acc += qv;
                if (u < acc) {
                    choice = j;
                    break;
                }
            }
            conf_out[t] = q_row[choice];
        }

        tokens_out[t] = cand_data[t * k + choice];
        prev_idx = choice;
    }
}

fn sampleFullHeadRows(
    data: []const f32,
    m: usize,
    vocab: usize,
    temperature: f32,
    rnd: std.Random,
    tokens_out: []u32,
    conf_out: []f32,
) void {
    for (0..m) |t| {
        const row = data[t * vocab .. (t + 1) * vocab];
        var mx: f32 = -std.math.inf(f32);
        for (row) |v| {
            if (!std.math.isNan(v)) mx = @max(mx, v);
        }
        var sum: f64 = 0.0;
        if (std.math.isFinite(mx)) {
            for (row) |v| {
                if (!std.math.isNan(v)) sum += @exp(@as(f64, (v - mx) / temperature));
            }
        }
        if (!std.math.isFinite(sum) or sum <= 0.0) {
            const chosen = rnd.uintLessThan(usize, vocab);
            tokens_out[t] = @intCast(chosen);
            conf_out[t] = 1.0 / @as(f32, @floatFromInt(vocab));
            continue;
        }
        const target = @as(f64, rnd.float(f32)) * sum;
        var acc: f64 = 0.0;
        var chosen: usize = vocab - 1;
        for (row, 0..) |v, j| {
            if (std.math.isNan(v)) continue;
            acc += @exp(@as(f64, (v - mx) / temperature));
            if (target < acc) {
                chosen = j;
                break;
            }
        }
        tokens_out[t] = @intCast(chosen);
        const cv = row[chosen];
        conf_out[t] = if (std.math.isNan(cv)) 0.0 else @floatCast(@exp(@as(f64, (cv - mx) / temperature)) / sum);
    }
}

const TreeFrontierEntry = struct {
    parent: u8,
    cand_idx: u8,
    token: u32,
    cond_p: f32,
    cum_log_p: f64,
};

/// Greedy best-first optimal speculative tree construction over DFlash-2's `[m, k]` unary + `[m, k, k]`
/// bigram selector lattice. Since `E[accepted] = sum_{v != root} P(path to v)` and `P(child) <= P(parent)`,
/// repeatedly expanding the highest-cumulative-probability frontier node builds the globally optimal
/// `budget`-node tree (`budget <= dflash2_max_block = 16`):
/// - High-confidence verbatim copy automatically collapses to a depth-15 linear chain (`16 tok/round`).
/// - Uncertain reasoning automatically branches across top candidates at shallow depths (`0..4`).
/// Output nodes `1..tree.len-1` are in topological order (`parent[u] < u`) with sibling tokens deduplicated.
pub fn buildCandidateTree(
    unary_data: []const f32,
    cand_data: []const u32,
    edges_data: []const f32,
    m: usize,
    k: usize,
    budget: usize,
    tree_temp: f32,
    tokens_out: []u32,
    conf_out: []f32,
) types.TreeMeta {
    var tree: types.TreeMeta = .{ .len = 1 };
    tree.parent[0] = 0;
    tree.depth[0] = 0;
    tree.anc_mask[0] = 1;
    const eff_budget = @min(@min(budget, types.dflash2_max_block), @min(tokens_out.len, conf_out.len) + 1);
    if (eff_budget <= 1 or m == 0 or k == 0 or k > MAX_TOPK) return tree;
    const mk = std.math.mul(usize, m, k) catch return tree;
    const mkk = std.math.mul(usize, mk, k) catch return tree;
    if (unary_data.len < mk or cand_data.len < mk or edges_data.len < mkk) return tree;
    const t_eff: f64 = if (std.math.isFinite(tree_temp) and tree_temp > 0.0) @floatCast(tree_temp) else @floatCast(default_tree_temp);

    var frontier: [types.dflash2_max_block * MAX_TOPK]TreeFrontierEntry = undefined;
    var frontier_len: usize = 0;

    const expand = struct {
        fn run(
            p_node: u8,
            p_depth: u8,
            p_cand: u8,
            p_cum: f64,
            unary: []const f32,
            cand: []const u32,
            edges: []const f32,
            m_lim: usize,
            k_lim: usize,
            temp_f64: f64,
            front: []TreeFrontierEntry,
            f_len: *usize,
        ) void {
            const t: usize = p_depth;
            if (t >= m_lim) return;
            const pred_idx: usize = if (t == 0) 0 else p_cand;
            const edge_row_off = (t * k_lim + pred_idx) * k_lim;

            var scores: [MAX_TOPK]f64 = undefined;
            var mx: f64 = -std.math.inf(f64);
            for (0..k_lim) |j| {
                const raw: f32 = unary[t * k_lim + j] + edges[edge_row_off + j];
                const sc: f64 = if (std.math.isFinite(raw)) @floatCast(raw) else -std.math.inf(f64);
                scores[j] = sc;
                if (sc > mx) mx = sc;
            }

            var sum_exp: f64 = 0.0;
            const finite_mx = std.math.isFinite(mx);
            if (finite_mx) {
                for (0..k_lim) |j| {
                    if (std.math.isFinite(scores[j])) {
                        sum_exp += @exp((scores[j] - mx) / temp_f64);
                    }
                }
            }
            const uniform = !finite_mx or !std.math.isFinite(sum_exp) or sum_exp <= 0.0;
            const log_z: f64 = if (uniform) @log(@as(f64, @floatFromInt(k_lim))) else @log(sum_exp);
            const start_fi = f_len.*;

            for (0..k_lim) |j| {
                const tok = cand[t * k_lim + j];
                const cond_log_p_f64: f64 = if (uniform)
                    -log_z
                else if (std.math.isFinite(scores[j]))
                    (scores[j] - mx) / temp_f64 - log_z
                else
                    -std.math.inf(f64);
                if (!std.math.isFinite(cond_log_p_f64)) continue;
                const cond_p: f32 = @floatCast(std.math.clamp(@exp(cond_log_p_f64), 0.0, 1.0));
                const cum: f64 = p_cum + cond_log_p_f64;

                // Deduplicate sibling token IDs under `p_node` (keeps highest-scoring entry).
                var dup_idx: ?usize = null;
                for (start_fi..f_len.*) |fi| {
                    if (front[fi].token == tok) {
                        dup_idx = fi;
                        break;
                    }
                }
                if (dup_idx) |di| {
                    if (cum > front[di].cum_log_p) {
                        front[di] = .{
                            .parent = p_node,
                            .cand_idx = @intCast(j),
                            .token = tok,
                            .cond_p = cond_p,
                            .cum_log_p = cum,
                        };
                    }
                } else if (f_len.* < front.len) {
                    front[f_len.*] = .{
                        .parent = p_node,
                        .cand_idx = @intCast(j),
                        .token = tok,
                        .cond_p = cond_p,
                        .cum_log_p = cum,
                    };
                    f_len.* += 1;
                }
            }
        }
    }.run;

    expand(0, 0, 0, 0.0, unary_data, cand_data, edges_data, m, k, t_eff, &frontier, &frontier_len);

    while (tree.len < eff_budget and frontier_len > 0) {
        var best_fi: usize = 0;
        for (1..frontier_len) |fi| {
            const a = frontier[fi];
            const b = frontier[best_fi];
            if (a.cum_log_p > b.cum_log_p or
                (a.cum_log_p == b.cum_log_p and (a.parent < b.parent or (a.parent == b.parent and a.token < b.token))))
            {
                best_fi = fi;
            }
        }
        const best = frontier[best_fi];
        frontier_len -= 1;
        frontier[best_fi] = frontier[frontier_len];

        const u: u8 = tree.len;
        tokens_out[u - 1] = best.token;
        conf_out[u - 1] = best.cond_p;
        tree.parent[u] = best.parent;
        tree.depth[u] = tree.depth[best.parent] + 1;
        tree.anc_mask[u] = tree.anc_mask[best.parent] | (@as(u16, 1) << @intCast(u));
        tree.len += 1;

        if (tree.len < eff_budget and tree.depth[u] < m) {
            expand(u, tree.depth[u], best.cand_idx, best.cum_log_p, unary_data, cand_data, edges_data, m, k, t_eff, &frontier, &frontier_len);
        }
    }
    return tree;
}

/// Exact Meta DFlash-2 `CandidateSelector`:
/// 1. GPU exact 1-pass top-K `(cand_ids, unary)` over `[m, V]` logits.
/// 2. `hp = hidden_projection(draft_hidden)` (`[m, rank]`).
/// 3. GPU `sushi_dflash2_selector_edges`: `edges[t, a, b] = <pred(a) * hp[t], succ(b)>`.
/// 4. One `evalAll`, then exact left-to-right sequential path trace `S_t(a, b) = unary[t, b] + edges[t, a, b]`.
pub fn runCandidateSelector(
    allocator: Allocator,
    sel: *const SelectorWeights,
    top_k: u32,
    pass: Stream,
    draft_hidden: Arr,
    logits: Arr,
    anchor_id: u32,
    temperature: f32,
    random: ?std.Random,
) !DraftResult {
    return runCandidateSelectorEx(allocator, sel, top_k, pass, draft_hidden, logits, anchor_id, temperature, random, false, default_tree_temp);
}

fn runCandidateSelectorEx(
    allocator: Allocator,
    sel: *const SelectorWeights,
    top_k: u32,
    pass: Stream,
    draft_hidden: Arr,
    logits: Arr,
    anchor_id: u32,
    temperature: f32,
    random: ?std.Random,
    build_tree: bool,
    tree_temp: f32,
) !DraftResult {
    const lsh = api.getShape(logits);
    const m: usize = @intCast(lsh[0]);
    const vocab: usize = @intCast(lsh[1]);
    const cb_vocab: usize = @intCast(api.getShape(sel.predecessor_codebook)[0]);
    if (vocab > cb_vocab or @as(usize, @intCast(api.getShape(sel.successor_codebook)[0])) < vocab) {
        return error.DFlash2SelectorVocabMismatch;
    }
    if (@as(usize, anchor_id) >= cb_vocab) return error.DFlash2TokenOutOfRange;
    const k: usize = @min(@as(usize, top_k), vocab);

    const topk = try launchTopkLogits(logits, @intCast(k));
    defer {
        api.free(topk[0]);
        api.free(topk[1]);
    }

    var w4a16: dense_linear.Scratch = .{ .act_mode = .w4a16, .out_dtype = api.dtype(sel.predecessor_codebook) };
    var hp = api.none;
    defer api.free(hp);
    try projectLinear(pass, sel.hidden_projection, draft_hidden, &hp, &w4a16);

    const edges = try launchSelectorEdges(hp, sel.predecessor_codebook, sel.successor_codebook, topk[1], anchor_id);
    defer api.free(edges);

    try api.evalAll(&.{ topk[0], topk[1], edges });
    const unary_data = try api.data(f32, topk[0]);
    const cand_data = try api.data(u32, topk[1]);
    const edges_data = try api.data(f32, edges);

    const stochastic = temperature > 0.0;
    const use_tree = build_tree and !stochastic and m >= 2;
    const alloc_len: usize = if (use_tree) @min(m, types.dflash2_max_drafts) else m;
    var tokens = try allocator.alloc(u32, alloc_len);
    errdefer allocator.free(tokens);
    const cand_ids = try allocator.alloc(u32, m * k);
    errdefer allocator.free(cand_ids);
    @memcpy(cand_ids, cand_data[0 .. m * k]);
    var conf = try allocator.alloc(f32, alloc_len);
    errdefer allocator.free(conf);
    const cand_probs: ?[]f32 = if (stochastic) try allocator.alloc(f32, m * k) else null;
    errdefer if (cand_probs) |p| allocator.free(p);

    var tree: types.TreeMeta = types.TreeMeta.linear(1 + alloc_len);
    if (use_tree) {
        tree = buildCandidateTree(
            unary_data[0 .. m * k],
            cand_data[0 .. m * k],
            edges_data,
            m,
            k,
            1 + alloc_len,
            tree_temp,
            tokens,
            conf,
        );
        const n_drafts: usize = @as(usize, tree.len) -| 1;
        if (n_drafts < tokens.len) {
            tokens = try allocator.realloc(tokens, n_drafts);
            conf = try allocator.realloc(conf, n_drafts);
        }
    } else {
        traceSelectorRows(
            unary_data[0 .. m * k],
            cand_data[0 .. m * k],
            edges_data,
            m,
            k,
            temperature,
            random,
            tokens,
            conf,
            cand_probs,
        );
    }

    return .{
        .tokens = tokens,
        .cand_ids = cand_ids,
        .cand_probs = cand_probs,
        .conf = conf,
        .tree = tree,
    };
}

fn runFullHeadSelect(
    allocator: Allocator,
    logits: Arr,
    m: usize,
    temperature: f32,
    random: ?std.Random,
) !DraftResult {
    const tokens = try allocator.alloc(u32, m);
    errdefer allocator.free(tokens);
    const conf = try allocator.alloc(f32, m);
    errdefer allocator.free(conf);

    if (temperature <= 0.0) {
        // Fast GPU exact top-1 + exact max softmax probability `1 / sum_j exp(l_j - max_l)`.
        const top1 = try launchTopkLogits(logits, 1);
        defer {
            api.free(top1[0]);
            api.free(top1[1]);
        }
        const logits_f32 = if (api.dtype(logits) == .float32)
            try api.retain(logits)
        else
            try api.astype(logits, .float32);
        defer api.free(logits_f32);
        const shifted = try api.binary(.subtract, logits_f32, top1[0]);
        defer api.free(shifted);
        const exps = try api.unary(.exp, shifted);
        defer api.free(exps);
        const denom = try api.sumAxis(exps, 1, false);
        defer api.free(denom);
        try api.evalAll(&.{ top1[1], denom });
        const ids = try api.data(u32, top1[1]);
        const denom_data = try api.data(f32, denom);
        @memcpy(tokens, ids[0..m]);
        for (0..m) |t| conf[t] = if (std.math.isFinite(denom_data[t]) and denom_data[t] > 0.0) (1.0 / denom_data[t]) else 0.0;
        return .{ .tokens = tokens, .conf = conf };
    }

    const logits_f32 = if (api.dtype(logits) == .float32)
        try api.retain(logits)
    else
        try api.astype(logits, .float32);
    defer api.free(logits_f32);
    const data = try api.data(f32, logits_f32);
    const vocab: usize = @intCast(api.getShape(logits)[1]);
    sampleFullHeadRows(data[0 .. m * vocab], m, vocab, temperature, random.?, tokens, conf);
    return .{ .tokens = tokens, .conf = conf };
}

fn softmaxShare(scores: []const f32, choice: usize, temp: f32) f32 {
    var mx: f32 = -std.math.inf(f32);
    for (scores) |sc| {
        if (!std.math.isNan(sc)) mx = @max(mx, sc);
    }
    if (!std.math.isFinite(mx)) return if (scores.len > 0) 1.0 / @as(f32, @floatFromInt(scores.len)) else 0.0;
    var total: f32 = 0.0;
    for (scores) |sc| {
        if (!std.math.isNan(sc)) total += @exp((sc - mx) / temp);
    }
    if (!std.math.isFinite(total) or total <= 0.0) return 0.0;
    const c_val = scores[choice];
    if (std.math.isNan(c_val)) return 0.0;
    return @exp((c_val - mx) / temp) / total;
}

// ── Unit & GPU Parity Tests ──

fn roundBf16(x: f32) f32 {
    const bits: u32 = @bitCast(x);
    const bf: u16 = @truncate((bits +% 0x7fff +% ((bits >> 16) & 1)) >> 16);
    return @bitCast(@as(u32, bf) << 16);
}

fn checkRmse(got: []const f32, ref: []const f64, max_rmse: f64) !void {
    try testing.expectEqual(ref.len, got.len);
    var sq: f64 = 0.0;
    for (got, ref) |g, r| {
        const d = @as(f64, g) - r;
        sq += d * d;
    }
    const rmse = @sqrt(sq / @as(f64, @floatFromInt(ref.len)));
    if (rmse >= max_rmse) {
        std.debug.print("RMSE check failed: got {e:.6} >= limit {e:.6}\n", .{ rmse, max_rmse });
        return error.TestExpectedApproxEqAbs;
    }
}

fn makeBf16Array(al: Allocator, shape: []const c_int, seed: u64, scale: f32) !struct { arr: Arr, host: []f32 } {
    var total: usize = 1;
    for (shape) |d| total *= @intCast(d);
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    const host = try al.alloc(f32, total);
    errdefer al.free(host);
    for (host) |*v| v.* = roundBf16((rnd.float(f32) * 2.0 - 1.0) * scale);
    const f32_arr = try api.newData(host.ptr, shape, .float32);
    defer api.free(f32_arr);
    const bf_arr = try api.astype(f32_arr, .bfloat16);
    return .{ .arr = bf_arr, .host = host };
}

fn makeNormArray(al: Allocator, n: usize, seed: u64) !struct { arr: Arr, host: []f32 } {
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    const host = try al.alloc(f32, n);
    errdefer al.free(host);
    for (host) |*v| v.* = roundBf16(1.0 + (rnd.float(f32) * 2.0 - 1.0) * 0.1);
    const f32_arr = try api.newData(host.ptr, &.{@intCast(n)}, .float32);
    defer api.free(f32_arr);
    const bf_arr = try api.astype(f32_arr, .bfloat16);
    return .{ .arr = bf_arr, .host = host };
}

fn makeQadLinear(al: Allocator, n: usize, k: usize, seed: u64) !struct { lin: Linear, dense: []f64 } {
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    const k_half = k / 2;
    const kg = k / qad_int4.GROUP_SIZE;

    const w_pk = try al.alloc(u8, n * k_half);
    defer al.free(w_pk);
    for (w_pk) |*b| b.* = rnd.int(u8);
    const w_sc = try al.alloc(f16, n * kg);
    defer al.free(w_sc);
    for (w_sc) |*v| v.* = @floatCast(0.002 + rnd.float(f32) * 0.006);
    const w_off = try al.alloc(f16, n * kg);
    defer al.free(w_off);
    for (w_off) |*v| v.* = @floatCast(-7.5 + (rnd.float(f32) * 2.0 - 1.0) * 0.5);

    const dense = try al.alloc(f64, n * k);
    errdefer al.free(dense);
    for (0..n) |row| {
        for (0..kg) |g| {
            const s: f64 = @floatCast(w_sc[row * kg + g]);
            const o: f64 = @floatCast(w_off[row * kg + g]);
            for (0..qad_int4.GROUP_SIZE / 2) |bi| {
                const col = g * qad_int4.GROUP_SIZE + bi * 2;
                const byte = w_pk[row * k_half + (col / 2)];
                dense[row * k + col] = (@as(f64, @floatFromInt(byte & 0x0F)) + o) * s;
                dense[row * k + col + 1] = (@as(f64, @floatFromInt(byte >> 4)) + o) * s;
            }
        }
    }

    const pk = try api.newData(w_pk.ptr, &.{ @intCast(n), @intCast(k_half) }, .uint8);
    errdefer api.free(pk);
    const sc = try api.newData(w_sc.ptr, &.{ @intCast(n), @intCast(kg) }, .float16);
    errdefer api.free(sc);
    const off = try api.newData(w_off.ptr, &.{ @intCast(n), @intCast(kg) }, .float16);
    errdefer api.free(off);
    return .{ .lin = .{ .qad_int4 = try qad_int4.Weight.init(pk, sc, off) }, .dense = dense };
}

fn makeBf16Linear(al: Allocator, n: usize, k: usize, seed: u64, scale: f32) !struct { lin: Linear, dense: []f64 } {
    const made = try makeBf16Array(al, &.{ @intCast(n), @intCast(k) }, seed, scale);
    defer al.free(made.host);
    errdefer api.free(made.arr);
    const dense = try al.alloc(f64, n * k);
    errdefer al.free(dense);
    for (made.host, dense) |v, *d| d.* = @as(f64, v);
    return .{ .lin = .{ .bf16 = try dense_linear.Bf16Weight.init(made.arr) }, .dense = dense };
}

const GLIMMER_DFLASH2_CONFIG_JSON =
    \\{
    \\  "architectures": ["DFlash2DraftModel"],
    \\  "model_type": "qwen3",
    \\  "hidden_size": 6656,
    \\  "intermediate_size": 19968,
    \\  "num_hidden_layers": 5,
    \\  "num_attention_heads": 32,
    \\  "num_key_value_heads": 8,
    \\  "head_dim": 128,
    \\  "rms_norm_eps": 1e-05,
    \\  "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
    \\  "vocab_size": 202048,
    \\  "is_causal": false,
    \\  "sliding_window": 2048,
    \\  "layer_types": ["sliding_attention","sliding_attention","sliding_attention","sliding_attention","sliding_attention"],
    \\  "dflash_config": {
    \\    "block_size": 16,
    \\    "mask_token_id": 201818,
    \\    "target_layer_ids": [1, 13, 25, 37, 49],
    \\    "conv_kernel_size": 2,
    \\    "conv_group_size": 16,
    \\    "selector_rank": 256,
    \\    "selector_top_k": 16
    \\  }
    \\}
;

test "glimmer_dflash2: host config parsing, D97 kvCacheBytes, and rollback contracts" {
    const al = testing.allocator;
    var cfg = try DFlash2Config.parseFromJson(al, GLIMMER_DFLASH2_CONFIG_JSON);
    defer cfg.deinit(al);

    try testing.expectEqual(@as(u32, 6656), cfg.hidden_size);
    try testing.expectEqual(@as(u32, 19968), cfg.intermediate_size);
    try testing.expectEqual(@as(u32, 5), cfg.num_hidden_layers);
    try testing.expectEqual(@as(u32, 32), cfg.num_attention_heads);
    try testing.expectEqual(@as(u32, 8), cfg.num_key_value_heads);
    try testing.expectEqual(@as(u32, 128), cfg.head_dim);
    try testing.expectEqual(@as(u32, 202048), cfg.vocab_size);
    try testing.expectEqual(@as(u32, 16), cfg.block_size);
    try testing.expectEqual(@as(u32, 201818), cfg.mask_token_id);
    try testing.expectEqual(@as(u32, 2), cfg.conv_kernel_size);
    try testing.expectEqual(@as(u32, 16), cfg.conv_group_size);
    try testing.expectEqual(@as(u32, 256), cfg.selector_rank);
    try testing.expectEqual(@as(u32, 16), cfg.selector_top_k);
    try testing.expectEqualSlices(u32, &DEFAULT_TARGET_LAYER_IDS, cfg.target_layer_ids);
    try testing.expect(cfg.allSliding());
    try testing.expectEqual(@as(u32, 2064), cfg.ringCapacity());
    // 5 layers * 2 (KV) * 8 kv_heads * 2064 rows * 128 head_dim * 2 B = 42,270,720 B (~40.31 MiB)
    try testing.expectEqual(@as(usize, 5 * 2 * 8 * 2064 * 128 * 2), cfg.kvCacheBytes(cfg.ringCapacity(), 2));

    try cfg.validateTargetLayers(52);
    try expectError(error.DFlash2TargetLayerOutOfRange, cfg.validateTargetLayers(49));

    // Causal block must be refused by name.
    const causal_json =
        \\{"is_causal":true,"hidden_size":256,"intermediate_size":512,"num_hidden_layers":1,
        \\ "num_attention_heads":4,"num_key_value_heads":2,"head_dim":32,"rms_norm_eps":1e-5,
        \\ "layer_types":["full_attention"],
        \\ "dflash_config":{"block_size":4,"mask_token_id":1,"target_layer_ids":[0]}}
    ;
    try expectError(error.DFlash2CausalBlockUnsupported, DFlash2Config.parseFromJson(al, causal_json));
}

test "glimmer_dflash2: dynamic grouped conv (k=2, g=16) GPU parity vs CPU FP64" {
    try api.requireGpu();
    const al = testing.allocator;

    const l: usize = 16;
    const h: usize = 512;
    const ks: u32 = 2;
    const gs: u32 = 16;
    const groups: usize = h / gs;

    const x = try makeBf16Array(al, &.{ @intCast(l), @intCast(h) }, 0xD101, 0.4);
    defer {
        api.free(x.arr);
        al.free(x.host);
    }
    const dyn = try makeBf16Array(al, &.{ @intCast(l), @intCast(2 * ks * groups) }, 0xD102, 0.3);
    defer {
        api.free(dyn.arr);
        al.free(dyn.host);
    }
    const base = try makeBf16Array(al, &.{ 2, @intCast(ks), @intCast(h) }, 0xD103, 0.3);
    defer {
        api.free(base.arr);
        al.free(base.host);
    }
    const res = try makeBf16Array(al, &.{ @intCast(l), @intCast(h) }, 0xD104, 0.4);
    defer {
        api.free(res.arr);
        al.free(res.host);
    }

    const ref = try al.alloc(f64, l * h);
    defer al.free(ref);

    for ([_]struct { half: u32, with_res: bool }{
        .{ .half = 0, .with_res = false },
        .{ .half = 1, .with_res = true },
    }) |case| {
        const y = try launchDynConv(x.arr, dyn.arr, base.arr, if (case.with_res) res.arr else null, ks, gs, case.half);
        defer api.free(y);
        const y_f32 = try api.astype(y, .float32);
        defer api.free(y_f32);
        const got = try api.data(f32, y_f32);

        for (0..l) |row| {
            for (0..h) |col| {
                const grp = col / gs;
                var acc: f64 = 0.0;
                for (0..ks) |tap| {
                    const v: f64 = if (row >= tap) x.host[(row - tap) * h + col] else 0.0;
                    const bk: f64 = base.host[(case.half * ks + tap) * h + col];
                    const dk: f64 = dyn.host[(row * 2 + case.half) * (ks * groups) + tap * groups + grp];
                    acc += (bk + dk) * v;
                }
                if (case.with_res) acc += res.host[row * h + col];
                ref[row * h + col] = acc;
            }
        }
        try checkRmse(got, ref, 5.0e-4);
    }
}

test "glimmer_dflash2: bidirectional SWA-2048 + KV ring wrap + rollback GPU parity vs CPU FP64" {
    try api.requireGpu();
    const al = testing.allocator;

    const n_q: u32 = 8;
    const n_kv: u32 = 2;
    const gqa: u32 = n_q / n_kv;
    const d: u32 = 64;
    const window: u32 = 12;
    const l: u32 = 6;
    const ring_cap: u32 = window + l; // 18
    const eps: f32 = 1e-5;
    const theta: f32 = 500000.0;

    // Ingest 22 context tokens (wraps ring_cap=18 and exceeds window=12), then rollback 3 tokens to abs_pos=19!
    const total_ctx: usize = 22;
    const k_ctx_raw = try makeBf16Array(al, &.{ @intCast(total_ctx), @intCast(n_kv * d) }, 0xD201, 0.35);
    defer {
        api.free(k_ctx_raw.arr);
        al.free(k_ctx_raw.host);
    }
    const v_ctx_raw = try makeBf16Array(al, &.{ @intCast(total_ctx), @intCast(n_kv * d) }, 0xD202, 0.35);
    defer {
        api.free(v_ctx_raw.arr);
        al.free(v_ctx_raw.host);
    }
    const k_norm = try makeNormArray(al, d, 0xD203);
    defer {
        api.free(k_norm.arr);
        al.free(k_norm.host);
    }
    const q_norm = try makeNormArray(al, d, 0xD204);
    defer {
        api.free(q_norm.arr);
        al.free(q_norm.host);
    }

    const ring_sh = [_]c_int{ @intCast(n_kv), @intCast(ring_cap), @intCast(d) };
    const k_ring = try api.zeros(&ring_sh, .bfloat16);
    defer api.free(k_ring);
    const v_ring = try api.zeros(&ring_sh, .bfloat16);
    defer api.free(v_ring);

    // Two-chunk ingestion: [0..14) then [14..22), wrapping cleanly across ring_cap=18 without write-write race.
    const c1: c_int = 14;
    const c2: c_int = @intCast(total_ctx);
    const kv_cols: c_int = @intCast(n_kv * d);
    const k_c1 = try api.slice(k_ctx_raw.arr, &.{ 0, 0 }, &.{ c1, kv_cols }, &.{ 1, 1 });
    defer api.free(k_c1);
    const v_c1 = try api.slice(v_ctx_raw.arr, &.{ 0, 0 }, &.{ c1, kv_cols }, &.{ 1, 1 });
    defer api.free(v_c1);
    const k_c2 = try api.slice(k_ctx_raw.arr, &.{ c1, 0 }, &.{ c2, kv_cols }, &.{ 1, 1 });
    defer api.free(k_c2);
    const v_c2 = try api.slice(v_ctx_raw.arr, &.{ c1, 0 }, &.{ c2, kv_cols }, &.{ 1, 1 });
    defer api.free(v_c2);
    try launchKvRingWrite(k_c1, v_c1, k_norm.arr, k_ring, v_ring, n_kv, d, ring_cap, eps, theta, 0);
    try launchKvRingWrite(k_c2, v_c2, k_norm.arr, k_ring, v_ring, n_kv, d, ring_cap, eps, theta, @intCast(c1));

    // Roll back from 22 -> 19: ring_floor = 22 - 18 = 4, window floor = 19 - 11 = 8 -> ctx_start = 8, ctx_end = 19!
    const ctx_end: u32 = 19;
    const ctx_start: u32 = 8;
    const anchor_pos: u32 = ctx_end;

    const q_raw = try makeBf16Array(al, &.{ @intCast(l), @intCast(n_q * d) }, 0xD205, 0.35);
    defer {
        api.free(q_raw.arr);
        al.free(q_raw.host);
    }
    const kb_raw = try makeBf16Array(al, &.{ @intCast(l), @intCast(n_kv * d) }, 0xD206, 0.35);
    defer {
        api.free(kb_raw.arr);
        al.free(kb_raw.host);
    }
    const vb_raw = try makeBf16Array(al, &.{ @intCast(l), @intCast(n_kv * d) }, 0xD207, 0.35);
    defer {
        api.free(vb_raw.arr);
        al.free(vb_raw.host);
    }

    const qk_rot = try launchQkNormRopePair(q_raw.arr, kb_raw.arr, q_norm.arr, k_norm.arr, n_q, n_kv, d, eps, theta, anchor_pos);
    defer {
        api.free(qk_rot[0]);
        api.free(qk_rot[1]);
    }

    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(d)));
    const out = try launchSwaAttn(qk_rot[0], k_ring, v_ring, qk_rot[1], vb_raw.arr, n_q, n_kv, d, ring_cap, window, ctx_start, ctx_end, anchor_pos, scale);
    defer api.free(out);
    const out_f32 = try api.astype(out, .float32);
    defer api.free(out_f32);
    const got = try api.data(f32, out_f32);

    // Exact CPU FP64 reference (norm + half-split RoPE + bidirectional SWA attention).
    const cpuNormRope = struct {
        fn run(dst: []f64, src: []const f32, nw: []const f32, pos: usize, dim: usize, eps_v: f64, th: f64) void {
            var ss: f64 = 0.0;
            for (0..dim) |i| {
                const v: f64 = src[i];
                ss += v * v;
            }
            const inv = 1.0 / @sqrt(ss / @as(f64, @floatFromInt(dim)) + eps_v);
            const hd = dim / 2;
            const log_th = @log(th);
            for (0..hd) |i| {
                const lo = @as(f64, src[i]) * inv * @as(f64, nw[i]);
                const hi = @as(f64, src[i + hd]) * inv * @as(f64, nw[i + hd]);
                const ang = @as(f64, @floatFromInt(pos)) * @exp(-2.0 * @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(dim)) * log_th);
                const cs = @cos(ang);
                const sn = @sin(ang);
                dst[i] = lo * cs - hi * sn;
                dst[i + hd] = hi * cs + lo * sn;
            }
        }
    }.run;

    const k_ctx_ref = try al.alloc(f64, total_ctx * n_kv * d);
    defer al.free(k_ctx_ref);
    for (0..total_ctx) |t| {
        for (0..n_kv) |h_i| {
            const off = (t * n_kv + h_i) * d;
            cpuNormRope(k_ctx_ref[off..][0..d], k_ctx_raw.host[off..][0..d], k_norm.host, t, d, eps, theta);
        }
    }
    const q_ref = try al.alloc(f64, l * n_q * d);
    defer al.free(q_ref);
    for (0..l) |t| {
        for (0..n_q) |h_i| {
            const off = (t * n_q + h_i) * d;
            cpuNormRope(q_ref[off..][0..d], q_raw.host[off..][0..d], q_norm.host, anchor_pos + t, d, eps, theta);
        }
    }
    const kb_ref = try al.alloc(f64, l * n_kv * d);
    defer al.free(kb_ref);
    for (0..l) |t| {
        for (0..n_kv) |h_i| {
            const off = (t * n_kv + h_i) * d;
            cpuNormRope(kb_ref[off..][0..d], kb_raw.host[off..][0..d], k_norm.host, anchor_pos + t, d, eps, theta);
        }
    }

    const out_ref = try al.alloc(f64, l * n_q * d);
    defer al.free(out_ref);
    const scores = try al.alloc(f64, ctx_end + l);
    defer al.free(scores);

    for (0..l) |qi| {
        const q_pos = anchor_pos + qi;
        const win_lo: usize = if (q_pos + 1 > window) q_pos + 1 - window else 0;
        const eff_start: usize = @max(@as(usize, ctx_start), win_lo);
        const ctx_cnt: usize = ctx_end - eff_start;
        const tot_k = ctx_cnt + l;
        for (0..n_q) |qh| {
            const kvh = qh / gqa;
            const qv = q_ref[(qi * n_q + qh) * d ..][0..d];
            var max_s: f64 = -std.math.inf(f64);
            for (0..tot_k) |ki| {
                const kv = if (ki < ctx_cnt)
                    k_ctx_ref[((eff_start + ki) * n_kv + kvh) * d ..][0..d]
                else
                    kb_ref[((ki - ctx_cnt) * n_kv + kvh) * d ..][0..d];
                var dot_v: f64 = 0.0;
                for (0..d) |di| dot_v += qv[di] * kv[di];
                scores[ki] = dot_v * @as(f64, scale);
                max_s = @max(max_s, scores[ki]);
            }
            var lsum: f64 = 0.0;
            for (0..tot_k) |ki| {
                scores[ki] = @exp(scores[ki] - max_s);
                lsum += scores[ki];
            }
            const dst = out_ref[(qi * n_q + qh) * d ..][0..d];
            @memset(dst, 0.0);
            for (0..tot_k) |ki| {
                const p = scores[ki] / lsum;
                const vv = if (ki < ctx_cnt)
                    v_ctx_raw.host[((eff_start + ki) * n_kv + kvh) * d ..][0..d]
                else
                    vb_raw.host[((ki - ctx_cnt) * n_kv + kvh) * d ..][0..d];
                for (0..d) |di| dst[di] += p * @as(f64, vv[di]);
            }
        }
    }
    try checkRmse(got, out_ref, 5.0e-4);
}

test "glimmer_dflash2: bigram candidate_selector top-16 + edge scoring GPU parity vs CPU FP64" {
    try api.requireGpu();
    const s = api.stream();
    const al = testing.allocator;

    const m: usize = 15;
    const vocab: usize = 2048;
    const h: usize = 256;
    const rank: usize = 64;
    const top_k: usize = 16;
    const anchor_id: u32 = 37;

    var hp_lin = try makeBf16Linear(al, rank, h, 0xD301, 0.2);
    defer {
        hp_lin.lin.deinit();
        al.free(hp_lin.dense);
    }
    const pred_cb = try makeBf16Array(al, &.{ @intCast(vocab), @intCast(rank) }, 0xD302, 0.25);
    defer {
        api.free(pred_cb.arr);
        al.free(pred_cb.host);
    }
    const succ_cb = try makeBf16Array(al, &.{ @intCast(vocab), @intCast(rank) }, 0xD303, 0.25);
    defer {
        api.free(succ_cb.arr);
        al.free(succ_cb.host);
    }
    const hidden = try makeBf16Array(al, &.{ @intCast(m), @intCast(h) }, 0xD304, 0.3);
    defer {
        api.free(hidden.arr);
        al.free(hidden.host);
    }

    // Distinct well-separated logits per row so top-16 set and greedy path are unambiguous.
    var prng = std.Random.DefaultPrng.init(0xD305);
    const rnd = prng.random();
    const logits_host = try al.alloc(f32, m * vocab);
    defer al.free(logits_host);
    for (0..m) |t| {
        for (0..vocab) |v| logits_host[t * vocab + v] = -8.0 - @as(f32, @floatFromInt(v % 13)) * 0.05;
        // Inject 32 distinct high logits (including adjacent tokens to stress 1-pass top-K!).
        for (0..32) |j| {
            const idx = (t * 53 + j * 1) % vocab;
            logits_host[t * vocab + idx] = 1.0 + @as(f32, @floatFromInt(j)) * 0.3 + rnd.float(f32) * 0.05;
        }
    }
    const logits_arr = try api.newData(logits_host.ptr, &.{ @intCast(m), @intCast(vocab) }, .float32);
    defer api.free(logits_arr);

    const sel = SelectorWeights{
        .hidden_projection = hp_lin.lin,
        .predecessor_codebook = pred_cb.arr,
        .successor_codebook = succ_cb.arr,
    };

    var res = try runCandidateSelector(al, &sel, top_k, s, hidden.arr, logits_arr, anchor_id, 0.0, null);
    defer res.deinit(al);

    // Exact CPU FP64 reference trace.
    const hp_ref = try al.alloc(f64, m * rank);
    defer al.free(hp_ref);
    for (0..m) |t| {
        for (0..rank) |r| {
            var acc: f64 = 0.0;
            for (0..h) |c| acc += @as(f64, hidden.host[t * h + c]) * hp_lin.dense[r * h + c];
            hp_ref[t * rank + r] = acc;
        }
    }

    const Pair = struct { v: f32, id: u32 };
    const row_pairs = try al.alloc(Pair, vocab);
    defer al.free(row_pairs);
    var prev_tok: u32 = anchor_id;
    for (0..m) |t| {
        for (0..vocab) |v| row_pairs[v] = .{ .v = logits_host[t * vocab + v], .id = @intCast(v) };
        std.mem.sort(Pair, row_pairs, {}, struct {
            fn lt(_: void, a: Pair, b: Pair) bool {
                return a.v > b.v or (a.v == b.v and a.id < b.id);
            }
        }.lt);
        // Verify exact top-16 candidate IDs match GPU 1-pass top-K!
        for (0..top_k) |j| {
            try testing.expectEqual(row_pairs[j].id, res.cand_ids.?[t * top_k + j]);
        }
        var best_j: usize = 0;
        var best_sc: f64 = -std.math.inf(f64);
        for (0..top_k) |j| {
            const succ_tok = row_pairs[j].id;
            var edge: f64 = 0.0;
            for (0..rank) |r| {
                edge += @as(f64, pred_cb.host[@as(usize, prev_tok) * rank + r]) *
                    hp_ref[t * rank + r] *
                    @as(f64, succ_cb.host[@as(usize, succ_tok) * rank + r]);
            }
            const sc = @as(f64, row_pairs[j].v) + edge;
            if (sc > best_sc) {
                best_sc = sc;
                best_j = j;
            }
        }
        const want_tok = row_pairs[best_j].id;
        try testing.expectEqual(want_tok, res.tokens[t]);
        prev_tok = want_tok;
    }

    // Also test stochastic sampling path produces valid candidate IDs & normalized probabilities.
    var sample_rng = std.Random.DefaultPrng.init(0x5A11);
    var sres = try runCandidateSelector(al, &sel, top_k, s, hidden.arr, logits_arr, anchor_id, 0.8, sample_rng.random());
    defer sres.deinit(al);
    try testing.expect(sres.cand_probs != null);
    for (0..m) |t| {
        var sum_p: f32 = 0.0;
        var found = false;
        for (0..top_k) |j| {
            sum_p += sres.cand_probs.?[t * top_k + j];
            if (sres.cand_ids.?[t * top_k + j] == sres.tokens[t]) found = true;
        }
        try testing.expect(found);
        try testing.expect(@abs(sum_p - 1.0) < 1e-4);
    }
}

test "glimmer_dflash2: full 5-layer ingestTargetTaps + draftBlock in BF16 and QAD INT4 (W4A16)" {
    try api.requireGpu();
    const s = api.stream();
    const al = testing.allocator;

    // Synthetic 5-layer DFlash-2 matching exact Glimmer structure (K % 256 == 0 for QAD INT4!).
    const h: u32 = 256;
    const inter: u32 = 512;
    const n_layers: u32 = 5;
    const n_q: u32 = 8;
    const n_kv: u32 = 2;
    const d: u32 = 32; // n_q * d = 256 (% 256 == 0!)
    const vocab: u32 = 320; // N % 64 == 0, N % 128 != 0 (models vocab_size = 202,048!)
    const bs: u32 = 8;
    const n_taps: usize = 5;
    const sel_rank: u32 = 32;
    const sel_topk: u32 = 8;

    for ([_]bool{ false, true }) |use_qad| {
        var owned_by_weights = false;
        const tl = try al.dupe(u32, &DEFAULT_TARGET_LAYER_IDS);
        errdefer if (!owned_by_weights) al.free(tl);
        const sl = try al.alloc(bool, n_layers);
        errdefer if (!owned_by_weights) al.free(sl);
        @memset(sl, true);

        const cfg = DFlash2Config{
            .hidden_size = h,
            .intermediate_size = inter,
            .num_hidden_layers = n_layers,
            .num_attention_heads = n_q,
            .num_key_value_heads = n_kv,
            .head_dim = d,
            .vocab_size = vocab,
            .rms_norm_eps = 1e-5,
            .rope_theta = 500000.0,
            .sliding_window = 32,
            .block_size = bs,
            .mask_token_id = 319,
            .conv_kernel_size = 2,
            .conv_group_size = 16,
            .selector_rank = sel_rank,
            .selector_top_k = sel_topk,
            .target_layer_ids = tl,
            .is_sliding = sl,
        };

        const makeLin = struct {
            fn f(a: Allocator, qad: bool, n: usize, k: usize, seed: u64) !Linear {
                if (qad) {
                    const m = try makeQadLinear(a, n, k, seed);
                    a.free(m.dense);
                    return m.lin;
                } else {
                    const m = try makeBf16Linear(a, n, k, seed, 0.08);
                    a.free(m.dense);
                    return m.lin;
                }
            }
        }.f;

        var fc = try makeLin(al, use_qad, h, n_taps * h, 0xE001);
        errdefer if (!owned_by_weights) fc.deinit();
        const h_norm = try makeNormArray(al, h, 0xE002);
        al.free(h_norm.host);
        errdefer if (!owned_by_weights) api.free(h_norm.arr);
        const f_norm = try makeNormArray(al, h, 0xE003);
        al.free(f_norm.host);
        errdefer if (!owned_by_weights) api.free(f_norm.arr);

        const layers = try al.alloc(LayerWeights, n_layers);
        var built: usize = 0;
        errdefer if (!owned_by_weights) {
            for (layers[0..built]) |*lw| lw.deinit();
            al.free(layers);
        };
        for (0..n_layers) |li| {
            const sd: u64 = 0xE100 + li * 32;
            var layer_transferred = false;
            const in_n = try makeNormArray(al, h, sd + 1);
            al.free(in_n.host);
            errdefer if (!layer_transferred) api.free(in_n.arr);
            const post_n = try makeNormArray(al, h, sd + 2);
            al.free(post_n.host);
            errdefer if (!layer_transferred) api.free(post_n.arr);
            const q_n = try makeNormArray(al, d, sd + 3);
            al.free(q_n.host);
            errdefer if (!layer_transferred) api.free(q_n.arr);
            const k_n = try makeNormArray(al, d, sd + 4);
            al.free(k_n.host);
            errdefer if (!layer_transferred) api.free(k_n.arr);
            const ac_b = try makeBf16Array(al, &.{ 2, 2, @intCast(h) }, sd + 5, 0.15);
            al.free(ac_b.host);
            errdefer if (!layer_transferred) api.free(ac_b.arr);
            const mc_b = try makeBf16Array(al, &.{ 2, 2, @intCast(h) }, sd + 6, 0.15);
            al.free(mc_b.host);
            errdefer if (!layer_transferred) api.free(mc_b.arr);
            const groups = h / 16;

            var q_proj = try makeLin(al, use_qad, n_q * d, h, sd + 7);
            errdefer if (!layer_transferred) q_proj.deinit();
            var k_proj = try makeLin(al, use_qad, n_kv * d, h, sd + 8);
            errdefer if (!layer_transferred) k_proj.deinit();
            var v_proj = try makeLin(al, use_qad, n_kv * d, h, sd + 9);
            errdefer if (!layer_transferred) v_proj.deinit();
            var o_proj = try makeLin(al, use_qad, h, n_q * d, sd + 10);
            errdefer if (!layer_transferred) o_proj.deinit();
            var gate_proj = try makeLin(al, use_qad, inter, h, sd + 11);
            errdefer if (!layer_transferred) gate_proj.deinit();
            var up_proj = try makeLin(al, use_qad, inter, h, sd + 12);
            errdefer if (!layer_transferred) up_proj.deinit();
            var down_proj = try makeLin(al, use_qad, h, inter, sd + 13);
            errdefer if (!layer_transferred) down_proj.deinit();
            var ac_proj = try makeLin(al, false, 2 * 2 * groups, h, sd + 14);
            errdefer if (!layer_transferred) ac_proj.deinit();
            const mc_proj = try makeLin(al, false, 2 * 2 * groups, h, sd + 15);

            layers[li] = .{
                .is_sliding = true,
                .input_layernorm = in_n.arr,
                .post_attention_layernorm = post_n.arr,
                .q_norm = q_n.arr,
                .k_norm = k_n.arr,
                .q_proj = q_proj,
                .k_proj = k_proj,
                .v_proj = v_proj,
                .o_proj = o_proj,
                .gate_proj = gate_proj,
                .up_proj = up_proj,
                .down_proj = down_proj,
                .attention_conv = .{ .base_kernel = ac_b.arr, .kernel_projection = ac_proj },
                .mlp_conv = .{ .base_kernel = mc_b.arr, .kernel_projection = mc_proj },
            };
            layer_transferred = true;
            built += 1;
        }

        const pred_cb = try makeBf16Array(al, &.{ @intCast(vocab), @intCast(sel_rank) }, 0xE901, 0.15);
        al.free(pred_cb.host);
        errdefer if (!owned_by_weights) api.free(pred_cb.arr);
        const succ_cb = try makeBf16Array(al, &.{ @intCast(vocab), @intCast(sel_rank) }, 0xE902, 0.15);
        al.free(succ_cb.host);
        errdefer if (!owned_by_weights) api.free(succ_cb.arr);
        const sel_hp = try makeLin(al, false, sel_rank, h, 0xE900);

        var weights = DFlash2Weights{
            .config = cfg,
            .fc = fc,
            .hidden_norm = h_norm.arr,
            .final_norm = f_norm.arr,
            .layers = layers,
            .selector = .{
                .hidden_projection = sel_hp,
                .predecessor_codebook = pred_cb.arr,
                .successor_codebook = succ_cb.arr,
            },
            .act_dtype = .bfloat16,
        };
        owned_by_weights = true;
        defer weights.deinit(al);

        var state = try DFlash2State.init(al, &weights.config, 0, .bfloat16);
        defer state.deinit(al);
        try testing.expect(byteSize(&weights, &state) > weights.byteSize());

        // Borrowed target embed_tokens and lm_head (also matching mode: BF16 or QAD INT4!).
        var embed = try makeLin(al, use_qad, vocab, h, 0xEA01);
        defer embed.deinit();
        var lm_head = try makeLin(al, use_qad, vocab, h, 0xEA02);
        defer lm_head.deinit();

        // Ingest 6 target taps.
        var taps: [n_taps]Arr = @splat(api.none);
        defer for (taps) |t| api.free(t);
        for (0..n_taps) |ti| {
            const m = try makeBf16Array(al, &.{ 6, @intCast(h) }, 0xEB00 + ti, 0.3);
            al.free(m.host);
            taps[ti] = m.arr;
        }
        try ingestTargetTaps(&weights, &state, s, &taps);
        try testing.expectEqual(@as(u32, 6), state.abs_pos);

        // 1. Draft with bigram candidate selector + return_logits.
        var res_sel = try draftBlock(al, &weights, &state, s, embed, lm_head, 5, .{
            .use_selector = true,
            .return_logits = true,
            .head_act_mode = .w4a16,
        });
        defer res_sel.deinit(al);
        try testing.expectEqual(@as(usize, bs - 1), res_sel.tokens.len);
        try testing.expect(res_sel.cand_ids != null);
        try testing.expectEqualSlices(c_int, &.{ @intCast(bs - 1), @intCast(vocab) }, api.getShape(res_sel.logits));
        for (res_sel.tokens) |tok| try testing.expect(tok < vocab);

        // 2. Draft with full-head greedy (use_selector = false) — state must remain completely untouched!
        try testing.expectEqual(@as(u32, 6), state.abs_pos);
        var res_full = try draftBlock(al, &weights, &state, s, embed, lm_head, 5, .{
            .use_selector = false,
            .return_logits = true,
            .head_act_mode = .w4a16,
        });
        defer res_full.deinit(al);
        try testing.expectEqual(@as(usize, bs - 1), res_full.tokens.len);
        try testing.expect(res_full.cand_ids == null);
        // Logits from identical state must be bit-identical (proves draftBlock never polluted KV ring!).
        const l1_f32 = try api.astype(res_sel.logits, .float32);
        defer api.free(l1_f32);
        const l2_f32 = try api.astype(res_full.logits, .float32);
        defer api.free(l2_f32);
        const d1 = try api.data(f32, l1_f32);
        const d2 = try api.data(f32, l2_f32);
        try testing.expectEqualSlices(f32, d1, d2);
        // Verify all logits are finite and non-trivial (unscaled, no NaN/Inf).
        var max_abs: f32 = 0.0;
        for (d1) |v| {
            try testing.expect(std.math.isFinite(v));
            max_abs = @max(max_abs, @abs(v));
        }
        try testing.expect(max_abs > 1e-4);

        // 3. Rollback 2 tokens -> abs_pos == 4, then ingest 2 more -> abs_pos == 6.
        try state.rollback(2);
        try testing.expectEqual(@as(u32, 4), state.abs_pos);
        try state.truncateTo(3);
        try testing.expectEqual(@as(u32, 3), state.abs_pos);
    }
}

test "glimmer_dflash2: real Muse-Glimmer-1.5-30B-INT4-assistant load, byteSize, and forward smoke" {
    try api.requireGpu();
    const al = testing.allocator;
    const io = testing.io;
    const env_ptr = std.c.getenv("GLIMMER_DFLASH2_DIR") orelse return error.SkipZigTest;
    const model_dir = std.mem.span(env_ptr);
    if (model_dir.len == 0 or !DFlash2Config.probeDir(io, al, model_dir)) return error.SkipZigTest;

    const s = api.stream();
    var weights = try DFlash2Weights.loadFromDir(io, al, s, model_dir);
    defer weights.deinit(al);

    // Exact verified byte size of Meta's Muse-Glimmer-1.5-30B-INT4-assistant (`hdr_assistant.json` = 1,750,399,488 B).
    try testing.expectEqual(@as(usize, 1_750_399_488), weights.byteSize());
    try testing.expect(weights.fc == .qad_int4);
    try testing.expect(weights.layers[0].q_proj == .qad_int4);
    try testing.expect(weights.layers[0].attention_conv.?.kernel_projection == .bf16);
    try testing.expect(weights.selector != null);

    var state = try DFlash2State.init(al, &weights.config, 0, .bfloat16);
    defer state.deinit(al);
    try testing.expectEqual(@as(usize, 5 * 2 * 8 * 2064 * 128 * 2), state.byteSize());

    // Ingest 4 synthetic taps [4, 6656] + run forwardHidden [16, 6656] through all 5 real QAD INT4 layers!
    var taps: [5]Arr = @splat(api.none);
    defer for (taps) |t| api.free(t);
    for (0..5) |i| {
        const m = try makeBf16Array(al, &.{ 4, 6656 }, 0xF000 + i, 0.25);
        al.free(m.host);
        taps[i] = m.arr;
    }
    try ingestTargetTaps(&weights, &state, s, &taps);
    try testing.expectEqual(@as(u32, 4), state.abs_pos);

    const noise = try makeBf16Array(al, &.{ 16, 6656 }, 0xF100, 0.25);
    defer {
        api.free(noise.arr);
        al.free(noise.host);
    }
    const hidden = try forwardHidden(&weights, &state, s, noise.arr, state.abs_pos);
    defer api.free(hidden);
    try testing.expectEqualSlices(c_int, &.{ 16, 6656 }, api.getShape(hidden));
    const h_f32 = try api.astype(hidden, .float32);
    defer api.free(h_f32);
    const h_vals = try api.data(f32, h_f32);
    var sum_sq: f64 = 0.0;
    for (h_vals) |v| {
        try testing.expect(std.math.isFinite(v));
        sum_sq += @as(f64, v) * @as(f64, v);
    }
    try testing.expect(sum_sq > 1.0);
}

test "glimmer_dflash2: DeepReview regressions (ingest-2048+rollback, takeLinear shape mismatch, selector OOB, full-head conf)" {
    try api.requireGpu();
    const s = api.stream();
    const al = testing.allocator;

    // 1. takeLinear shape mismatch on BOTH .bf16 and .qad_int4 must return error cleanly with zero double-free.
    {
        var loaded = safetensors.Loaded.init(al);
        defer loaded.deinit();
        const bf = try makeBf16Array(al, &.{ 16, 256 }, 0xAA01, 0.1);
        al.free(bf.host);
        try loaded.put("bad_bf.weight", bf.arr);
        try expectError(error.InvalidDFlash2TensorShape, takeLinear(&loaded, "bad_bf", 32, 256));

        const qm = try makeQadLinear(al, 16, 256, 0xAA02);
        al.free(qm.dense);
        try loaded.put("bad_q.weight_packed", qm.lin.qad_int4.weight_packed);
        try loaded.put("bad_q.weight_scale", qm.lin.qad_int4.weight_scale);
        try loaded.put("bad_q.weight_offset", qm.lin.qad_int4.weight_offset);
        try expectError(error.InvalidDFlash2TensorShape, takeLinear(&loaded, "bad_q", 32, 256));
    }

    // 2. Full-head greedy DraftResult.conf matches true max softmax probability (not hardcoded 1.0).
    {
        const logits_vals = [_]f32{
            0.0, 1.0, 2.0, 0.5, // row 0: max=2.0 at idx 2
            -1.0, 0.0, 0.0, -1.0, // row 1: max=0.0 at idx 1 (tie broken to smaller idx)
        };
        const logits_arr = try api.newData(&logits_vals, &.{ 2, 4 }, .float32);
        defer api.free(logits_arr);
        var full_res = try runFullHeadSelect(al, logits_arr, 2, 0.0, null);
        defer full_res.deinit(al);
        try testing.expectEqualSlices(u32, &.{ 2, 1 }, full_res.tokens);
        for (0..2) |r| {
            const row = logits_vals[r * 4 .. (r + 1) * 4];
            const mx = row[full_res.tokens[r]];
            var sum_e: f64 = 0.0;
            for (row) |v| sum_e += @exp(@as(f64, v - mx));
            const want_conf: f32 = @floatCast(1.0 / sum_e);
            try testing.expect(@abs(full_res.conf[r] - want_conf) < 1e-4);
            try testing.expect(full_res.conf[r] < 0.99);
        }
    }

    // 3. Ingest sliding_window (=2048-style overflow: skip=1, pos 0 unwritten) + rollback(1)
    //    must keep validStartPos() == 1 (never expose unwritten pos 0!) and reject rollback into unwritten gap.
    {
        const h: u32 = 256;
        const inter: u32 = 256;
        const n_q: u32 = 4;
        const n_kv: u32 = 2;
        const d: u32 = 64;
        const vocab: u32 = 64;
        const win: u32 = 32;
        const bs: u32 = 4;

        var owned_w = false;
        const tl = try al.dupe(u32, &.{0});
        errdefer if (!owned_w) al.free(tl);
        const sl = try al.dupe(bool, &.{true});
        errdefer if (!owned_w) al.free(sl);

        const cfg = DFlash2Config{
            .hidden_size = h,
            .intermediate_size = inter,
            .num_hidden_layers = 1,
            .num_attention_heads = n_q,
            .num_key_value_heads = n_kv,
            .head_dim = d,
            .vocab_size = vocab,
            .rms_norm_eps = 1e-5,
            .rope_theta = 500000.0,
            .sliding_window = win,
            .block_size = bs,
            .mask_token_id = 63,
            .conv_kernel_size = 0,
            .conv_group_size = 0,
            .selector_rank = 16,
            .selector_top_k = 4,
            .target_layer_ids = tl,
            .is_sliding = sl,
        };

        const mkBf = struct {
            fn f(a: Allocator, n: usize, k: usize, seed: u64) !Linear {
                const m = try makeBf16Linear(a, n, k, seed, 0.05);
                a.free(m.dense);
                return m.lin;
            }
        }.f;

        var fc = try mkBf(al, h, h, 0xAB01);
        errdefer if (!owned_w) fc.deinit();
        const hn = try makeNormArray(al, h, 0xAB02);
        al.free(hn.host);
        errdefer if (!owned_w) api.free(hn.arr);
        const fn_w = try makeNormArray(al, h, 0xAB03);
        al.free(fn_w.host);
        errdefer if (!owned_w) api.free(fn_w.arr);

        const layers = try al.alloc(LayerWeights, 1);
        errdefer if (!owned_w) al.free(layers);
        const in_n = try makeNormArray(al, h, 0xAB04);
        al.free(in_n.host);
        const po_n = try makeNormArray(al, h, 0xAB05);
        al.free(po_n.host);
        const q_n = try makeNormArray(al, d, 0xAB06);
        al.free(q_n.host);
        const k_n = try makeNormArray(al, d, 0xAB07);
        al.free(k_n.host);
        layers[0] = .{
            .is_sliding = true,
            .input_layernorm = in_n.arr,
            .post_attention_layernorm = po_n.arr,
            .q_norm = q_n.arr,
            .k_norm = k_n.arr,
            .q_proj = try mkBf(al, n_q * d, h, 0xAB08),
            .k_proj = try mkBf(al, n_kv * d, h, 0xAB09),
            .v_proj = try mkBf(al, n_kv * d, h, 0xAB0A),
            .o_proj = try mkBf(al, h, n_q * d, 0xAB0B),
            .gate_proj = try mkBf(al, inter, h, 0xAB0C),
            .up_proj = try mkBf(al, inter, h, 0xAB0D),
            .down_proj = try mkBf(al, h, inter, 0xAB0E),
        };
        const pred_cb = try makeBf16Array(al, &.{ vocab, 16 }, 0xAB0F, 0.1);
        al.free(pred_cb.host);
        const succ_cb = try makeBf16Array(al, &.{ vocab, 16 }, 0xAB10, 0.1);
        al.free(succ_cb.host);

        var weights = DFlash2Weights{
            .config = cfg,
            .fc = fc,
            .hidden_norm = hn.arr,
            .final_norm = fn_w.arr,
            .layers = layers,
            .selector = .{
                .hidden_projection = try mkBf(al, 16, h, 0xAB11),
                .predecessor_codebook = pred_cb.arr,
                .successor_codebook = succ_cb.arr,
            },
            .act_dtype = .bfloat16,
        };
        owned_w = true;
        defer weights.deinit(al);

        var state = try DFlash2State.init(al, &weights.config, 0, .bfloat16);
        defer state.deinit(al);

        // Ingest `win` (=32) tokens in one call: skip=1 -> only [1..32) are written, pos 0 is unwritten!
        const tap = try makeBf16Array(al, &.{ @intCast(win), @intCast(h) }, 0xAB20, 0.2);
        defer {
            api.free(tap.arr);
            al.free(tap.host);
        }
        try ingestTargetTaps(&weights, &state, s, &.{tap.arr});
        try testing.expectEqual(@as(u32, win), state.abs_pos);
        try testing.expectEqual(@as(u32, 1), state.written_start_pos);
        try testing.expectEqual(@as(u32, 1), state.validStartPos());

        // Rollback 1 token -> abs_pos=31; validStartPos() MUST remain 1 (never expose unwritten pos 0!).
        try state.rollback(1);
        try testing.expectEqual(@as(u32, win - 1), state.abs_pos);
        try testing.expectEqual(@as(u32, 1), state.validStartPos());
        try testing.expectEqual(@as(u32, win - 2), state.cachedLen());

        // Now ingest win+4 tokens so written_start_pos advances past 1; rollback into unwritten gap must error.
        const tap2 = try makeBf16Array(al, &.{ @intCast(win + 4), @intCast(h) }, 0xAB21, 0.2);
        defer {
            api.free(tap2.arr);
            al.free(tap2.host);
        }
        try ingestTargetTaps(&weights, &state, s, &.{tap2.arr});
        // abs_pos = 31 + 36 = 67; skip = 36 - 31 = 5 -> written_start_pos = 31 + 5 = 36.
        try testing.expectEqual(@as(u32, 36), state.written_start_pos);
        try expectError(error.DFlash2RollbackExceedsRing, state.truncateTo(35));
        // Full rollback to start_pos=0 still succeeds cleanly.
        try state.truncateTo(0);
        try testing.expectEqual(@as(u32, 0), state.cachedLen());

        // 4. Selector OOB validation (host checks + GPU kernel bounds guard).
        var emb = try mkBf(al, vocab, h, 0xAB30);
        defer emb.deinit();
        var head_ok = try mkBf(al, vocab, h, 0xAB31);
        defer head_ok.deinit();
        var head_too_big = try mkBf(al, vocab + 16, h, 0xAB32);
        defer head_too_big.deinit();

        try expectError(error.DFlash2TokenOutOfRange, draftBlock(al, &weights, &state, s, emb, head_ok, vocab, .{ .use_selector = true }));
        try expectError(error.DFlash2SelectorVocabMismatch, draftBlock(al, &weights, &state, s, emb, head_too_big, 0, .{ .use_selector = true }));

        // Direct GPU kernel OOB guard check: OOB anchor_id & cand_ids produce exact 0.0f without fault.
        const hp_small = try makeBf16Array(al, &.{ 2, 16 }, 0xAB40, 0.3);
        defer {
            api.free(hp_small.arr);
            al.free(hp_small.host);
        }
        const bad_cands = [_]u32{ 0, vocab + 5, 1, 999999, vocab + 1, 2, 3, 4 };
        const cand_arr = try api.newData(&bad_cands, &.{ 2, 4 }, .uint32);
        defer api.free(cand_arr);
        const edges_oob = try launchSelectorEdges(hp_small.arr, pred_cb.arr, succ_cb.arr, cand_arr, vocab + 99);
        defer api.free(edges_oob);
        const e_data = try api.data(f32, edges_oob);
        // Row t=0, a=0 had OOB anchor_id -> all 4 edges must be 0.0f.
        for (0..4) |b| try testing.expectEqual(@as(f32, 0.0), e_data[b]);
        // Row t=1, a=1 had OOB pred_tok (vocab+5) -> all 4 edges must be 0.0f.
        for (0..4) |b| try testing.expectEqual(@as(f32, 0.0), e_data[(1 * 4 + 1) * 4 + b]);
        // Row t=1, a=0 had valid pred_tok=0, but b=0 has OOB succ_tok (vocab+1) -> must be 0.0f.
        try testing.expectEqual(@as(f32, 0.0), e_data[(1 * 4 + 0) * 4 + 0]);
        // Row t=0, a=1..3 must be deterministically zeroed (never uninitialized GPU memory).
        for (1..4) |a_idx| {
            for (0..4) |b| try testing.expectEqual(@as(f32, 0.0), e_data[(0 * 4 + a_idx) * 4 + b]);
        }

        // 5. Full-head (`use_selector = false`) OOB token & non-finite temperature checks.
        try expectError(error.DFlash2TokenOutOfRange, draftBlock(al, &weights, &state, s, emb, head_ok, vocab, .{ .use_selector = false }));
        try expectError(error.InvalidDFlash2Config, draftBlock(al, &weights, &state, s, emb, head_ok, 0, .{ .use_selector = false, .temperature = std.math.nan(f32) }));
        try expectError(error.InvalidDFlash2Config, draftBlock(al, &weights, &state, s, emb, head_ok, 0, .{ .use_selector = false, .temperature = std.math.inf(f32) }));

        // 6. launchSelectorEdges rejects mismatched pred_cb/succ_cb shape or dtype.
        const bad_succ = try makeBf16Array(al, &.{ vocab + 4, 16 }, 0xAB41, 0.1);
        defer {
            api.free(bad_succ.arr);
            al.free(bad_succ.host);
        }
        try expectError(error.InvalidDFlash2TensorShape, launchSelectorEdges(hp_small.arr, pred_cb.arr, bad_succ.arr, cand_arr, 0));
        const f32_succ = try api.astype(succ_cb.arr, .float32);
        defer api.free(f32_succ);
        try expectError(error.UnsupportedDFlash2Dtype, launchSelectorEdges(hp_small.arr, pred_cb.arr, f32_succ, cand_arr, 0));

        // 7. NaN and all-(-inf) logits in both candidate_selector and full-head stochastic paths must never produce NaN probs/conf.
        const nan_logits_host = [_]f32{
            std.math.nan(f32),  -std.math.inf(f32), 2.0,                0.5,
            -std.math.inf(f32), -std.math.inf(f32), -std.math.inf(f32), -std.math.inf(f32),
        };
        const nan_logits = try api.newData(&nan_logits_host, &.{ 2, 4 }, .float32);
        defer api.free(nan_logits);
        var rng_nan = std.Random.DefaultPrng.init(0xAB50);
        var full_nan = try runFullHeadSelect(al, nan_logits, 2, 0.8, rng_nan.random());
        defer full_nan.deinit(al);
        for (full_nan.tokens, full_nan.conf) |tok, cf| {
            try testing.expect(tok < 4);
            try testing.expect(std.math.isFinite(cf) and cf > 0.0);
        }
        // Row 0 has finite tokens only at 2 and 3; NaN/(-inf) must not be selected over them.
        try testing.expect(full_nan.tokens[0] == 2 or full_nan.tokens[0] == 3);
    }
}

test "glimmer_dflash2: host config validation, writtenStartPos vs validStartPos, and NaN-safe softmaxShare" {
    const al = testing.allocator;
    // Reject invalid eps, rope_theta, mask_token_id >= vocab_size, sliding_window == 1, block_size > 64.
    const bad_cases = [_][]const u8{
        \\{"hidden_size":256,"intermediate_size":512,"num_hidden_layers":1,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":32,"vocab_size":100,"rms_norm_eps":0,"dflash_config":{"block_size":4,"mask_token_id":1,"target_layer_ids":[0]}}
        ,
        \\{"hidden_size":256,"intermediate_size":512,"num_hidden_layers":1,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":32,"vocab_size":100,"rms_norm_eps":1e-5,"rope_theta":0,"dflash_config":{"block_size":4,"mask_token_id":1,"target_layer_ids":[0]}}
        ,
        \\{"hidden_size":256,"intermediate_size":512,"num_hidden_layers":1,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":32,"vocab_size":100,"rms_norm_eps":1e-5,"dflash_config":{"block_size":4,"mask_token_id":100,"target_layer_ids":[0]}}
        ,
        \\{"hidden_size":256,"intermediate_size":512,"num_hidden_layers":1,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":32,"vocab_size":100,"rms_norm_eps":1e-5,"sliding_window":1,"dflash_config":{"block_size":4,"mask_token_id":1,"target_layer_ids":[0]}}
        ,
        \\{"hidden_size":256,"intermediate_size":512,"num_hidden_layers":1,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":32,"vocab_size":100,"rms_norm_eps":1e-5,"dflash_config":{"block_size":65,"mask_token_id":1,"target_layer_ids":[0]}}
        ,
    };
    for (bad_cases) |j| {
        try expectError(error.InvalidDFlash2Config, DFlash2Config.parseFromJson(al, j));
    }

    // Mixed sliding/full state: writtenStartPos preserves full ring floor while validStartPos clamps to sliding_window - 1.
    const st = DFlash2State{
        .layers = &.{},
        .n_kv_heads = 2,
        .head_dim = 64,
        .ring_cap = 48,
        .sliding_window = 32,
        .start_pos = 0,
        .written_start_pos = 0,
        .abs_pos = 40,
        .max_written = 40,
        .dtype = .bfloat16,
    };
    try testing.expectEqual(@as(u32, 0), st.writtenStartPos());
    try testing.expectEqual(@as(u32, 9), st.validStartPos());

    // softmaxShare stays finite on NaN / all-(-inf) scores.
    const all_ninf = [_]f32{ -std.math.inf(f32), -std.math.inf(f32), -std.math.inf(f32), -std.math.inf(f32) };
    try testing.expectApproxEqAbs(@as(f32, 0.25), softmaxShare(&all_ninf, 0, 1.0), 1e-6);
    const with_nan = [_]f32{ std.math.nan(f32), 1.0, 1.0 };
    try testing.expectApproxEqAbs(@as(f32, 0.5), softmaxShare(&with_nan, 1, 1.0), 1e-6);
    try testing.expectEqual(@as(f32, 0.0), softmaxShare(&with_nan, 0, 1.0));

    // isSafeShardName rejects path traversal & non-safetensors filenames.
    try testing.expect(isSafeShardName("model-00001-of-00002.safetensors"));
    try testing.expect(!isSafeShardName("../evil.safetensors"));
    try testing.expect(!isSafeShardName("sub/model.safetensors"));
    try testing.expect(!isSafeShardName("model.bin"));
    try testing.expect(!isSafeShardName(""));

    // Split-K heuristic for native-BF16 NAX SWA attention saturates M5 Max cores without oversplitting.
    try testing.expectEqual(@as(u32, 1), chooseSwaAttnNaxSplits(64, 8, 4));
    try testing.expectEqual(@as(u32, 8), chooseSwaAttnNaxSplits(2064, 8, 4));
    try testing.expectEqual(@as(u32, 8), chooseSwaAttnNaxSplits(2058, 8, 3));
    try testing.expectEqual(@as(u32, 8), chooseSwaAttnNaxSplits(2056, 8, 2));
    try testing.expectEqual(@as(u32, 8), chooseSwaAttnNaxSplits(2052, 8, 1));
    try testing.expectEqual(@as(u32, 2), chooseSwaAttnNaxSplits(512, 8, 4));
    try testing.expectEqual(@as(u32, 4), chooseSwaAttnNaxSplits(512, 8, 2));
    try testing.expectEqual(@as(u32, 1), chooseSwaAttnNaxSplits(200, 8, 4));
    try testing.expectEqual(@as(u32, 2), chooseSwaAttnNaxSplits(200, 8, 2));
}

test "glimmer_dflash2: NAX matmul2d SWA attention GPU parity vs 1-pass SIMD across L=1..16 wrapped & unwrapped rings" {
    try api.requireGpu();
    if (!swaAttnNaxAvailable()) return error.SkipZigTest;
    const al = testing.allocator;

    const n_q: u32 = 32;
    const n_kv: u32 = 8;
    const d: u32 = 128;
    const window: u32 = 2048;
    const ring_cap: u32 = 2064;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(d)));

    const ring_sh = [_]c_int{ @intCast(n_kv), @intCast(ring_cap), @intCast(d) };
    const k_ring = try makeBf16Array(al, &ring_sh, 0xF501, 0.2);
    defer {
        api.free(k_ring.arr);
        al.free(k_ring.host);
    }
    const v_ring = try makeBf16Array(al, &ring_sh, 0xF502, 0.2);
    defer {
        api.free(v_ring.arr);
        al.free(v_ring.host);
    }

    const cases = [_]struct { ctx_start: u32, ctx_end: u32, anchor: u32, win: u32 }{
        .{ .ctx_start = 0, .ctx_end = 0, .anchor = 0, .win = window }, // empty ring
        .{ .ctx_start = 0, .ctx_end = 96, .anchor = 96, .win = window }, // short unwrapped (splits = 1)
        .{ .ctx_start = 0, .ctx_end = 600, .anchor = 600, .win = window }, // unwrapped split-K
        .{ .ctx_start = 152, .ctx_end = 2200, .anchor = 2200, .win = window }, // wrapped ring (ctx_end > RING_CAP)
        .{ .ctx_start = 1800, .ctx_end = 3848, .anchor = 3848, .win = window }, // wrapped past 1.8x RING_CAP
        .{ .ctx_start = 200, .ctx_end = 400, .anchor = 400, .win = 0 }, // full attention (WINDOW == 0)
        .{ .ctx_start = 0, .ctx_end = 200, .anchor = 200, .win = 8 }, // tiny window (WINDOW < L)
    };
    const ls = [_]u32{ 1, 4, 6, 8, 12, 16 };

    for (ls) |l| {
        const q = try makeBf16Array(al, &.{ @intCast(l), @intCast(n_q * d) }, 0xF600 + l, 0.25);
        defer {
            api.free(q.arr);
            al.free(q.host);
        }
        const kb = try makeBf16Array(al, &.{ @intCast(l), @intCast(n_kv * d) }, 0xF700 + l, 0.25);
        defer {
            api.free(kb.arr);
            al.free(kb.host);
        }
        const vb = try makeBf16Array(al, &.{ @intCast(l), @intCast(n_kv * d) }, 0xF800 + l, 0.25);
        defer {
            api.free(vb.arr);
            al.free(vb.host);
        }
        for (cases) |tc| {
            const ref_arr = try launchSwaAttn(q.arr, k_ring.arr, v_ring.arr, kb.arr, vb.arr, n_q, n_kv, d, ring_cap, tc.win, tc.ctx_start, tc.ctx_end, tc.anchor, scale);
            defer api.free(ref_arr);
            const nax_arr = try launchSwaAttnNax(q.arr, k_ring.arr, v_ring.arr, kb.arr, vb.arr, n_q, n_kv, ring_cap, tc.win, tc.ctx_start, tc.ctx_end, tc.anchor, scale);
            defer api.free(nax_arr);
            const ref_f32 = try api.astype(ref_arr, .float32);
            defer api.free(ref_f32);
            const nax_f32 = try api.astype(nax_arr, .float32);
            defer api.free(nax_f32);
            try api.evalAll(&.{ ref_f32, nax_f32 });
            const ref_data = try api.data(f32, ref_f32);
            const nax_data = try api.data(f32, nax_f32);
            var sq: f64 = 0.0;
            for (nax_data, ref_data) |g, r| {
                const diff = @as(f64, g) - @as(f64, r);
                sq += diff * diff;
            }
            const rmse = @sqrt(sq / @as(f64, @floatFromInt(ref_data.len)));
            if (rmse >= 2.0e-3) {
                std.debug.print("NAX SWA parity failed L={d} ctx=[{d},{d}) win={d}: rmse={e:.6}\n", .{ l, tc.ctx_start, tc.ctx_end, tc.win, rmse });
                return error.TestExpectedApproxEqAbs;
            }
        }
    }
}

test "glimmer_dflash2: Metal 3.2 FA2 split-Q SWA attention GPU parity vs 1-pass SIMD across L=1..16 wrapped & unwrapped rings" {
    try api.requireGpu();
    const al = testing.allocator;

    try testing.expectEqual(@as(u32, 16), chooseSwaAttnSimd16Splits(2064, 8, 2));
    try testing.expectEqual(@as(u32, 16), chooseSwaAttnSimd16Splits(2056, 8, 1));
    try testing.expectEqual(@as(u32, 8), chooseSwaAttnSimd16Splits(600, 8, 2));
    try testing.expectEqual(@as(u32, 4), chooseSwaAttnSimd16Splits(300, 8, 2));
    try testing.expectEqual(@as(u32, 1), chooseSwaAttnSimd16Splits(96, 8, 2));

    const n_q: u32 = 32;
    const n_kv: u32 = 8;
    const d: u32 = 128;
    const window: u32 = 2048;
    const ring_cap: u32 = 2064;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(d)));

    const ring_sh = [_]c_int{ @intCast(n_kv), @intCast(ring_cap), @intCast(d) };
    const k_ring = try makeBf16Array(al, &ring_sh, 0xE501, 0.2);
    defer {
        api.free(k_ring.arr);
        al.free(k_ring.host);
    }
    const v_ring = try makeBf16Array(al, &ring_sh, 0xE502, 0.2);
    defer {
        api.free(v_ring.arr);
        al.free(v_ring.host);
    }

    const cases = [_]struct { ctx_start: u32, ctx_end: u32, anchor: u32, win: u32 }{
        .{ .ctx_start = 0, .ctx_end = 0, .anchor = 0, .win = window }, // empty ring
        .{ .ctx_start = 0, .ctx_end = 96, .anchor = 96, .win = window }, // short unwrapped (splits = 1)
        .{ .ctx_start = 0, .ctx_end = 600, .anchor = 600, .win = window }, // unwrapped split-K
        .{ .ctx_start = 152, .ctx_end = 2200, .anchor = 2200, .win = window }, // wrapped ring (ctx_end > RING_CAP)
        .{ .ctx_start = 1800, .ctx_end = 3848, .anchor = 3848, .win = window }, // wrapped past 1.8x RING_CAP
        .{ .ctx_start = 200, .ctx_end = 400, .anchor = 400, .win = 0 }, // full attention (WINDOW == 0)
        .{ .ctx_start = 0, .ctx_end = 200, .anchor = 200, .win = 8 }, // tiny window (WINDOW < L)
    };
    const ls = [_]u32{ 1, 4, 6, 8, 12, 16 };

    for (ls) |l| {
        const q = try makeBf16Array(al, &.{ @intCast(l), @intCast(n_q * d) }, 0xE600 + l, 0.25);
        defer {
            api.free(q.arr);
            al.free(q.host);
        }
        const kb = try makeBf16Array(al, &.{ @intCast(l), @intCast(n_kv * d) }, 0xE700 + l, 0.25);
        defer {
            api.free(kb.arr);
            al.free(kb.host);
        }
        const vb = try makeBf16Array(al, &.{ @intCast(l), @intCast(n_kv * d) }, 0xE800 + l, 0.25);
        defer {
            api.free(vb.arr);
            al.free(vb.host);
        }
        for (cases) |tc| {
            const ref_arr = try launchSwaAttn(q.arr, k_ring.arr, v_ring.arr, kb.arr, vb.arr, n_q, n_kv, d, ring_cap, tc.win, tc.ctx_start, tc.ctx_end, tc.anchor, scale);
            defer api.free(ref_arr);
            const got_arr = try launchSwaAttnSimd16(q.arr, k_ring.arr, v_ring.arr, kb.arr, vb.arr, n_q, n_kv, ring_cap, tc.win, tc.ctx_start, tc.ctx_end, tc.anchor, scale);
            defer api.free(got_arr);
            const ref_f32 = try api.astype(ref_arr, .float32);
            defer api.free(ref_f32);
            const got_f32 = try api.astype(got_arr, .float32);
            defer api.free(got_f32);
            try api.evalAll(&.{ ref_f32, got_f32 });
            const ref_data = try api.data(f32, ref_f32);
            const got_data = try api.data(f32, got_f32);
            var sq: f64 = 0.0;
            for (got_data, ref_data) |g, r| {
                const diff = @as(f64, g) - @as(f64, r);
                sq += diff * diff;
            }
            const rmse = @sqrt(sq / @as(f64, @floatFromInt(ref_data.len)));
            if (rmse >= 2.0e-3) {
                std.debug.print("SIMD16 SWA parity failed L={d} ctx=[{d},{d}) win={d}: rmse={e:.6}\n", .{ l, tc.ctx_start, tc.ctx_end, tc.win, rmse });
                return error.TestExpectedApproxEqAbs;
            }
        }
    }

    // Extra GQA = {1, 2, 3, 8} + L = {9, 17, 32} + tiny RING_CAP = {8, 12, 64} + extreme BF16 clamping checks.
    const EdgeCase = struct { gqa: u32, cap: u32, l: u32, win: u32, cs: u32, ce: u32 };
    for ([_]EdgeCase{
        .{ .gqa = 1, .cap = 64, .l = 9, .win = 48, .cs = 40, .ce = 88 },
        .{ .gqa = 2, .cap = 64, .l = 17, .win = 48, .cs = 40, .ce = 88 },
        .{ .gqa = 3, .cap = 64, .l = 17, .win = 48, .cs = 40, .ce = 88 },
        .{ .gqa = 8, .cap = 64, .l = 32, .win = 48, .cs = 40, .ce = 88 },
        .{ .gqa = 4, .cap = 8, .l = 6, .win = 24, .cs = 10, .ce = 34 },
        .{ .gqa = 4, .cap = 12, .l = 10, .win = 32, .cs = 20, .ce = 52 },
    }) |ec| {
        const g_kv: u32 = 2;
        const g_q: u32 = g_kv * ec.gqa;
        const kr = try makeBf16Array(al, &.{ @intCast(g_kv), @intCast(ec.cap), @intCast(d) }, 0xE900 + ec.gqa * 13 + ec.cap, 0.2);
        defer {
            api.free(kr.arr);
            al.free(kr.host);
        }
        const vr = try makeBf16Array(al, &.{ @intCast(g_kv), @intCast(ec.cap), @intCast(d) }, 0xE910 + ec.gqa * 13 + ec.cap, 0.2);
        defer {
            api.free(vr.arr);
            al.free(vr.host);
        }
        const q = try makeBf16Array(al, &.{ @intCast(ec.l), @intCast(g_q * d) }, 0xE920 + ec.gqa * 13 + ec.l, 0.25);
        defer {
            api.free(q.arr);
            al.free(q.host);
        }
        const kb = try makeBf16Array(al, &.{ @intCast(ec.l), @intCast(g_kv * d) }, 0xE930 + ec.gqa * 13 + ec.l, 0.25);
        defer {
            api.free(kb.arr);
            al.free(kb.host);
        }
        const vb = try makeBf16Array(al, &.{ @intCast(ec.l), @intCast(g_kv * d) }, 0xE940 + ec.gqa * 13 + ec.l, 0.25);
        defer {
            api.free(vb.arr);
            al.free(vb.host);
        }
        const ref_arr = try launchSwaAttn(q.arr, kr.arr, vr.arr, kb.arr, vb.arr, g_q, g_kv, d, ec.cap, ec.win, ec.cs, ec.ce, ec.ce, scale);
        defer api.free(ref_arr);
        const got_arr = try launchSwaAttnSimd16(q.arr, kr.arr, vr.arr, kb.arr, vb.arr, g_q, g_kv, ec.cap, ec.win, ec.cs, ec.ce, ec.ce, scale);
        defer api.free(got_arr);
        const ref_f32 = try api.astype(ref_arr, .float32);
        defer api.free(ref_f32);
        const got_f32 = try api.astype(got_arr, .float32);
        defer api.free(got_f32);
        try api.evalAll(&.{ ref_f32, got_f32 });
        const ref_data = try api.data(f32, ref_f32);
        const got_data = try api.data(f32, got_f32);
        var sq: f64 = 0.0;
        for (got_data, ref_data) |g, r| {
            const diff = @as(f64, g) - @as(f64, r);
            sq += diff * diff;
        }
        const rmse = @sqrt(sq / @as(f64, @floatFromInt(ref_data.len)));
        if (rmse >= 2.0e-3) {
            std.debug.print("SIMD16 SWA edge gqa={d} cap={d} L={d} parity failed: rmse={e:.6}\n", .{ ec.gqa, ec.cap, ec.l, rmse });
            return error.TestExpectedApproxEqAbs;
        }
    }

    // Extreme BF16 outlier clamping in SWA_ATTN_SIMD16 (must stay finite, zero NaN/Inf).
    {
        const q_ext = try makeBf16Array(al, &.{ 4, @intCast(n_q * d) }, 0xEA01, 1.0e5);
        defer {
            api.free(q_ext.arr);
            al.free(q_ext.host);
        }
        const kr_ext = try makeBf16Array(al, &.{ @intCast(n_kv), 32, @intCast(d) }, 0xEA02, 1.0e5);
        defer {
            api.free(kr_ext.arr);
            al.free(kr_ext.host);
        }
        const vr_ext = try makeBf16Array(al, &.{ @intCast(n_kv), 32, @intCast(d) }, 0xEA03, 1.0e5);
        defer {
            api.free(vr_ext.arr);
            al.free(vr_ext.host);
        }
        const kb_ext = try makeBf16Array(al, &.{ 4, @intCast(n_kv * d) }, 0xEA04, 1.0e5);
        defer {
            api.free(kb_ext.arr);
            al.free(kb_ext.host);
        }
        const vb_ext = try makeBf16Array(al, &.{ 4, @intCast(n_kv * d) }, 0xEA05, 1.0e5);
        defer {
            api.free(vb_ext.arr);
            al.free(vb_ext.host);
        }
        const out_ext = try launchSwaAttnSimd16(q_ext.arr, kr_ext.arr, vr_ext.arr, kb_ext.arr, vb_ext.arr, n_q, n_kv, 32, 32, 0, 24, 24, scale);
        defer api.free(out_ext);
        const out_f32 = try api.astype(out_ext, .float32);
        defer api.free(out_f32);
        for (try api.data(f32, out_f32)) |v| try testing.expect(std.math.isFinite(v));
    }
}

test "glimmer_dflash2: skinny-M BF16 NAX & SIMD matmul + fused QK norm/RoPE pair GPU parity" {
    try api.requireGpu();
    const al = testing.allocator;

    // 1. Skinny-M matmul parity across M = {1, 5, 8, 16, 32} and N = {64, 100, 256} (+ real K=6656/5120 shapes).
    const cases = [_]struct { n: usize, k: usize }{
        .{ .n = 64, .k = 5120 },
        .{ .n = 256, .k = 5120 },
        .{ .n = 100, .k = 256 },
        .{ .n = 256, .k = 6656 },
    };
    const ms = [_]usize{ 1, 5, 8, 16, 32 };
    for (cases) |tc| {
        const w = try makeBf16Array(al, &.{ @intCast(tc.n), @intCast(tc.k) }, 0xC100 + tc.n * 17 + tc.k, 0.1);
        defer {
            api.free(w.arr);
            al.free(w.host);
        }
        for (ms) |m| {
            const x = try makeBf16Array(al, &.{ @intCast(m), @intCast(tc.k) }, 0xC200 + m * 31 + tc.n, 0.25);
            defer {
                api.free(x.arr);
                al.free(x.host);
            }
            const ref = try al.alloc(f64, m * tc.n);
            defer al.free(ref);
            for (0..m) |mi| {
                for (0..tc.n) |ni| {
                    var acc: f64 = 0.0;
                    for (0..tc.k) |ki| {
                        acc += @as(f64, x.host[mi * tc.k + ki]) * @as(f64, w.host[ni * tc.k + ki]);
                    }
                    ref[mi * tc.n + ni] = acc;
                }
            }

            // Non-NAX SIMD path (must pass on both M1 Max & M5 Max).
            {
                const y = try launchBf16SkinnyMmSimd(x.arr, w.arr);
                defer api.free(y);
                const yf = try api.astype(y, .float32);
                defer api.free(yf);
                const got = try api.data(f32, yf);
                try checkRmse(got, ref, 1.0e-2);
            }
            // NAX path (M5 Max / Apple10).
            if (swaAttnNaxAvailable()) {
                const y = try launchBf16SkinnyMmNax(x.arr, w.arr);
                defer api.free(y);
                const yf = try api.astype(y, .float32);
                defer api.free(yf);
                const got = try api.data(f32, yf);
                try checkRmse(got, ref, 1.0e-2);
            }
        }
    }

    // 1b. Non-NAX SIMD skinny-M edge cases: K=32/64/96/128/160 (pipelined preload with sg*32 >= K),
    // odd K=36 (scalar BF16 fallback), odd N=1/7/9, M=2/16/17 (second tile m_lim=1), and extreme BF16 clamping.
    {
        const edge_shapes = [_]struct { m: usize, n: usize, k: usize }{
            .{ .m = 16, .n = 8, .k = 32 },
            .{ .m = 16, .n = 8, .k = 64 },
            .{ .m = 16, .n = 8, .k = 96 },
            .{ .m = 16, .n = 8, .k = 128 },
            .{ .m = 16, .n = 8, .k = 160 },
            .{ .m = 17, .n = 9, .k = 32 },
            .{ .m = 2, .n = 1, .k = 64 },
            .{ .m = 17, .n = 7, .k = 160 },
            .{ .m = 5, .n = 9, .k = 36 },
        };
        for (edge_shapes, 0..) |ec, idx| {
            const w = try makeBf16Array(al, &.{ @intCast(ec.n), @intCast(ec.k) }, 0xC600 + idx * 11, 0.2);
            defer {
                api.free(w.arr);
                al.free(w.host);
            }
            const x = try makeBf16Array(al, &.{ @intCast(ec.m), @intCast(ec.k) }, 0xC700 + idx * 11, 0.25);
            defer {
                api.free(x.arr);
                al.free(x.host);
            }
            const ref = try al.alloc(f64, ec.m * ec.n);
            defer al.free(ref);
            for (0..ec.m) |mi| {
                for (0..ec.n) |ni| {
                    var acc: f64 = 0.0;
                    for (0..ec.k) |ki| acc += @as(f64, x.host[mi * ec.k + ki]) * @as(f64, w.host[ni * ec.k + ki]);
                    ref[mi * ec.n + ni] = acc;
                }
            }
            const y = try launchBf16SkinnyMmSimd(x.arr, w.arr);
            defer api.free(y);
            const yf = try api.astype(y, .float32);
            defer api.free(yf);
            try checkRmse(try api.data(f32, yf), ref, 1.0e-2);
        }

        // Extreme BF16 values (>65504) clamp cleanly without Inf/NaN.
        const x_ext = try makeBf16Array(al, &.{ 16, 64 }, 0xC801, 1.0e5);
        defer {
            api.free(x_ext.arr);
            al.free(x_ext.host);
        }
        const w_ext = try makeBf16Array(al, &.{ 8, 64 }, 0xC802, 1.0e-3);
        defer {
            api.free(w_ext.arr);
            al.free(w_ext.host);
        }
        const y_ext = try launchBf16SkinnyMmSimd(x_ext.arr, w_ext.arr);
        defer api.free(y_ext);
        const y_ext_f = try api.astype(y_ext, .float32);
        defer api.free(y_ext_f);
        for (try api.data(f32, y_ext_f)) |v| try testing.expect(std.math.isFinite(v));
    }

    // 2. Non-NAX SIMD FP32 parity (<= 1e-3).
    {
        const x = try makeBf16Array(al, &.{ 5, 130 }, 0xC301, 0.3);
        defer {
            api.free(x.arr);
            al.free(x.host);
        }
        const w = try makeBf16Array(al, &.{ 64, 130 }, 0xC302, 0.2);
        defer {
            api.free(w.arr);
            al.free(w.host);
        }
        const xf = try api.astype(x.arr, .float32);
        defer api.free(xf);
        const wf = try api.astype(w.arr, .float32);
        defer api.free(wf);
        const y = try launchBf16SkinnyMmSimd(xf, wf);
        defer api.free(y);
        const got = try api.data(f32, y);
        const ref = try al.alloc(f64, 5 * 64);
        defer al.free(ref);
        for (0..5) |mi| {
            for (0..64) |ni| {
                var acc: f64 = 0.0;
                for (0..130) |ki| acc += @as(f64, x.host[mi * 130 + ki]) * @as(f64, w.host[ni * 130 + ki]);
                ref[mi * 64 + ni] = acc;
            }
        }
        try checkRmse(got, ref, 1.0e-3);
    }

    // 3. Fused QK norm+RoPE pair matches CPU FP64 reference across all heads and positions.
    {
        const n_q: u32 = 32;
        const n_kv: u32 = 8;
        const d: u32 = 128;
        const l: u32 = 16;
        const eps: f32 = 1e-5;
        const theta: f32 = 500000.0;
        const start_pos: u32 = 1234;
        const q = try makeBf16Array(al, &.{ @intCast(l), @intCast(n_q * d) }, 0xC401, 0.3);
        defer {
            api.free(q.arr);
            al.free(q.host);
        }
        const k = try makeBf16Array(al, &.{ @intCast(l), @intCast(n_kv * d) }, 0xC402, 0.3);
        defer {
            api.free(k.arr);
            al.free(k.host);
        }
        const qw = try makeNormArray(al, d, 0xC403);
        defer {
            api.free(qw.arr);
            al.free(qw.host);
        }
        const kw = try makeNormArray(al, d, 0xC404);
        defer {
            api.free(kw.arr);
            al.free(kw.host);
        }

        const pair = try launchQkNormRopePair(q.arr, k.arr, qw.arr, kw.arr, n_q, n_kv, d, eps, theta, start_pos);
        defer {
            api.free(pair[0]);
            api.free(pair[1]);
        }

        const q_pf = try api.astype(pair[0], .float32);
        defer api.free(q_pf);
        const k_pf = try api.astype(pair[1], .float32);
        defer api.free(k_pf);
        try api.evalAll(&.{ q_pf, k_pf });

        const q_ref = try al.alloc(f64, @as(usize, l) * n_q * d);
        defer al.free(q_ref);
        const k_ref = try al.alloc(f64, @as(usize, l) * n_kv * d);
        defer al.free(k_ref);
        const hd: usize = d / 2;
        const log_th = @log(@as(f64, theta));
        const fillRef = struct {
            fn run(dst: []f64, src: []const f32, w: []const f32, nh: usize, len: usize, dim: usize, half_d: usize, sp: usize, eps_v: f64, lth: f64) void {
                for (0..len) |t| {
                    const pos_f: f64 = @floatFromInt(sp + t);
                    for (0..nh) |h| {
                        const base = (t * nh + h) * dim;
                        var ss: f64 = 0.0;
                        for (0..dim) |i| {
                            const v: f64 = src[base + i];
                            ss += v * v;
                        }
                        const inv = 1.0 / @sqrt(ss / @as(f64, @floatFromInt(dim)) + eps_v);
                        for (0..half_d) |i| {
                            const lo = @as(f64, src[base + i]) * inv * @as(f64, w[i]);
                            const hi = @as(f64, src[base + i + half_d]) * inv * @as(f64, w[i + half_d]);
                            const ang = pos_f * @exp(-2.0 * @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(dim)) * lth);
                            const cs = @cos(ang);
                            const sn = @sin(ang);
                            dst[base + i] = lo * cs - hi * sn;
                            dst[base + i + half_d] = hi * cs + lo * sn;
                        }
                    }
                }
            }
        };
        fillRef.run(q_ref, q.host, qw.host, n_q, l, d, hd, start_pos, eps, log_th);
        fillRef.run(k_ref, k.host, kw.host, n_kv, l, d, hd, start_pos, eps, log_th);
        try checkRmse(try api.data(f32, q_pf), q_ref, 3.0e-3);
        try checkRmse(try api.data(f32, k_pf), k_ref, 3.0e-3);
    }

    // 4. Native-BF16 NAX SWA attention handles extreme outliers (1e5) without FP16 overflow.
    if (swaAttnNaxAvailable()) {
        const n_q: u32 = 32;
        const n_kv: u32 = 8;
        const d: u32 = 128;
        const l: u32 = 4;
        const cap: u32 = 64;
        const win: u32 = 60;
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(d)));
        const q = try makeBf16Array(al, &.{ @intCast(l), @intCast(n_q * d) }, 0xC501, 1.0e5);
        defer {
            api.free(q.arr);
            al.free(q.host);
        }
        const kr = try makeBf16Array(al, &.{ @intCast(n_kv), @intCast(cap), @intCast(d) }, 0xC502, 1.0e5);
        defer {
            api.free(kr.arr);
            al.free(kr.host);
        }
        const vr = try makeBf16Array(al, &.{ @intCast(n_kv), @intCast(cap), @intCast(d) }, 0xC503, 1.0e3);
        defer {
            api.free(vr.arr);
            al.free(vr.host);
        }
        const kb = try makeBf16Array(al, &.{ @intCast(l), @intCast(n_kv * d) }, 0xC504, 1.0e5);
        defer {
            api.free(kb.arr);
            al.free(kb.host);
        }
        const vb = try makeBf16Array(al, &.{ @intCast(l), @intCast(n_kv * d) }, 0xC505, 1.0e3);
        defer {
            api.free(vb.arr);
            al.free(vb.host);
        }
        const out_nax = try launchSwaAttnNax(q.arr, kr.arr, vr.arr, kb.arr, vb.arr, n_q, n_kv, cap, win, 0, 48, 48, scale);
        defer api.free(out_nax);
        const out_f32 = try api.astype(out_nax, .float32);
        defer api.free(out_f32);
        const vals = try api.data(f32, out_f32);
        for (vals) |v| try testing.expect(std.math.isFinite(v));
    }
}

test "glimmer_dflash2: batched draftBlocksBatch + ingestTargetTapsBatch GPU parity across heterogeneous slots" {
    try api.requireGpu();
    const s = api.stream();
    const al = testing.allocator;

    const h: u32 = 256;
    const inter: u32 = 512;
    const n_layers: u32 = 5;
    const n_q: u32 = 8;
    const n_kv: u32 = 2;
    const d: u32 = 32;
    const vocab: u32 = 320;
    const bs: u32 = 16;
    const n_taps: usize = 5;
    const sel_rank: u32 = 32;
    const sel_topk: u32 = 8;

    const makeLin = struct {
        fn f(a: Allocator, qad: bool, n: usize, k: usize, seed: u64) !Linear {
            if (qad) {
                const m = try makeQadLinear(a, n, k, seed);
                a.free(m.dense);
                return m.lin;
            } else {
                const m = try makeBf16Linear(a, n, k, seed, 0.08);
                a.free(m.dense);
                return m.lin;
            }
        }
    }.f;

    for ([_]bool{ false, true }) |use_qad| {
        var owned_by_weights = false;
        const tl = try al.dupe(u32, &DEFAULT_TARGET_LAYER_IDS);
        errdefer if (!owned_by_weights) al.free(tl);
        const sl = try al.alloc(bool, n_layers);
        errdefer if (!owned_by_weights) al.free(sl);
        @memset(sl, true);

        const cfg = DFlash2Config{
            .hidden_size = h,
            .intermediate_size = inter,
            .num_hidden_layers = n_layers,
            .num_attention_heads = n_q,
            .num_key_value_heads = n_kv,
            .head_dim = d,
            .vocab_size = vocab,
            .rms_norm_eps = 1e-5,
            .rope_theta = 500000.0,
            .sliding_window = 32,
            .block_size = bs,
            .mask_token_id = 319,
            .conv_kernel_size = 2,
            .conv_group_size = 16,
            .selector_rank = sel_rank,
            .selector_top_k = sel_topk,
            .target_layer_ids = tl,
            .is_sliding = sl,
        };

        var fc = try makeLin(al, use_qad, h, n_taps * h, 0xB001);
        errdefer if (!owned_by_weights) fc.deinit();
        const h_norm = try makeNormArray(al, h, 0xB002);
        al.free(h_norm.host);
        errdefer if (!owned_by_weights) api.free(h_norm.arr);
        const f_norm = try makeNormArray(al, h, 0xB003);
        al.free(f_norm.host);
        errdefer if (!owned_by_weights) api.free(f_norm.arr);

        const layers = try al.alloc(LayerWeights, n_layers);
        var built: usize = 0;
        errdefer if (!owned_by_weights) {
            for (layers[0..built]) |*lw| lw.deinit();
            al.free(layers);
        };
        for (0..n_layers) |li| {
            const sd: u64 = 0xB100 + li * 32;
            var layer_transferred = false;
            const in_n = try makeNormArray(al, h, sd + 1);
            al.free(in_n.host);
            errdefer if (!layer_transferred) api.free(in_n.arr);
            const post_n = try makeNormArray(al, h, sd + 2);
            al.free(post_n.host);
            errdefer if (!layer_transferred) api.free(post_n.arr);
            const q_n = try makeNormArray(al, d, sd + 3);
            al.free(q_n.host);
            errdefer if (!layer_transferred) api.free(q_n.arr);
            const k_n = try makeNormArray(al, d, sd + 4);
            al.free(k_n.host);
            errdefer if (!layer_transferred) api.free(k_n.arr);
            const ac_b = try makeBf16Array(al, &.{ 2, 2, @intCast(h) }, sd + 5, 0.15);
            al.free(ac_b.host);
            errdefer if (!layer_transferred) api.free(ac_b.arr);
            const mc_b = try makeBf16Array(al, &.{ 2, 2, @intCast(h) }, sd + 6, 0.15);
            al.free(mc_b.host);
            errdefer if (!layer_transferred) api.free(mc_b.arr);
            const groups = h / 16;

            var q_proj = try makeLin(al, use_qad, n_q * d, h, sd + 7);
            errdefer if (!layer_transferred) q_proj.deinit();
            var k_proj = try makeLin(al, use_qad, n_kv * d, h, sd + 8);
            errdefer if (!layer_transferred) k_proj.deinit();
            var v_proj = try makeLin(al, use_qad, n_kv * d, h, sd + 9);
            errdefer if (!layer_transferred) v_proj.deinit();
            var o_proj = try makeLin(al, use_qad, h, n_q * d, sd + 10);
            errdefer if (!layer_transferred) o_proj.deinit();
            var gate_proj = try makeLin(al, use_qad, inter, h, sd + 11);
            errdefer if (!layer_transferred) gate_proj.deinit();
            var up_proj = try makeLin(al, use_qad, inter, h, sd + 12);
            errdefer if (!layer_transferred) up_proj.deinit();
            var down_proj = try makeLin(al, use_qad, h, inter, sd + 13);
            errdefer if (!layer_transferred) down_proj.deinit();
            var ac_proj = try makeLin(al, false, 2 * 2 * groups, h, sd + 14);
            errdefer if (!layer_transferred) ac_proj.deinit();
            const mc_proj = try makeLin(al, false, 2 * 2 * groups, h, sd + 15);

            layers[li] = .{
                .is_sliding = true,
                .input_layernorm = in_n.arr,
                .post_attention_layernorm = post_n.arr,
                .q_norm = q_n.arr,
                .k_norm = k_n.arr,
                .q_proj = q_proj,
                .k_proj = k_proj,
                .v_proj = v_proj,
                .o_proj = o_proj,
                .gate_proj = gate_proj,
                .up_proj = up_proj,
                .down_proj = down_proj,
                .attention_conv = .{ .base_kernel = ac_b.arr, .kernel_projection = ac_proj },
                .mlp_conv = .{ .base_kernel = mc_b.arr, .kernel_projection = mc_proj },
            };
            layer_transferred = true;
            built += 1;
        }

        const pred_cb = try makeBf16Array(al, &.{ @intCast(vocab), @intCast(sel_rank) }, 0xB901, 0.15);
        al.free(pred_cb.host);
        errdefer if (!owned_by_weights) api.free(pred_cb.arr);
        const succ_cb = try makeBf16Array(al, &.{ @intCast(vocab), @intCast(sel_rank) }, 0xB902, 0.15);
        al.free(succ_cb.host);
        errdefer if (!owned_by_weights) api.free(succ_cb.arr);
        const sel_hp = try makeLin(al, false, sel_rank, h, 0xB900);

        var weights = DFlash2Weights{
            .config = cfg,
            .fc = fc,
            .hidden_norm = h_norm.arr,
            .final_norm = f_norm.arr,
            .layers = layers,
            .selector = .{
                .hidden_projection = sel_hp,
                .predecessor_codebook = pred_cb.arr,
                .successor_codebook = succ_cb.arr,
            },
            .act_dtype = .bfloat16,
        };
        owned_by_weights = true;
        defer weights.deinit(al);

        var embed = try makeLin(al, use_qad, vocab, h, 0xBA01);
        defer embed.deinit();
        var lm_head = try makeLin(al, use_qad, vocab, h, 0xBA02);
        defer lm_head.deinit();

        // 3 slots with heterogeneous context lengths {3, 7, 11}, distinct KV contents, and distinct block lengths {4, 6, 5}.
        const ctx_lens = [_]u32{ 3, 7, 11 };
        const block_lens = [_]u32{ 4, 6, 5 };
        const anchors = [_]u32{ 11, 47, 123 };

        var seq_states: [3]DFlash2State = undefined;
        var bat_states: [3]DFlash2State = undefined;
        var taps_per_slot: [3][n_taps]Arr = undefined;
        for (0..3) |si| {
            seq_states[si] = try DFlash2State.init(al, &weights.config, 0, .bfloat16);
            bat_states[si] = try DFlash2State.init(al, &weights.config, 0, .bfloat16);
            for (0..n_taps) |ti| {
                const m = try makeBf16Array(al, &.{ @intCast(ctx_lens[si]), @intCast(h) }, 0xBB00 + si * 16 + ti, 0.3);
                al.free(m.host);
                taps_per_slot[si][ti] = m.arr;
            }
        }
        defer for (0..3) |si| {
            seq_states[si].deinit(al);
            bat_states[si].deinit(al);
            for (taps_per_slot[si]) |a| api.free(a);
        };

        // Sequential vs batched ingestTargetTapsBatch must match abs_pos & KV ring contents closely.
        for (0..3) |si| {
            try ingestTargetTaps(&weights, &seq_states[si], s, &taps_per_slot[si]);
        }
        const ingest_items = [_]IngestBatchItem{
            .{ .state = &bat_states[0], .captures = &taps_per_slot[0] },
            .{ .state = &bat_states[1], .captures = &taps_per_slot[1] },
            .{ .state = &bat_states[2], .captures = &taps_per_slot[2] },
        };
        try ingestTargetTapsBatch(&weights, s, &ingest_items);

        for (0..3) |si| {
            try testing.expectEqual(seq_states[si].abs_pos, bat_states[si].abs_pos);
            try testing.expectEqual(seq_states[si].validStartPos(), bat_states[si].validStartPos());
        }

        // Verify both candidate_selector (`true`) and full-head (`false`) match single-slot `draftBlock`!
        for ([_]bool{ true, false }) |use_sel| {
            var batch_toks: [3][15]u32 = undefined;
            var batch_conf: [3][15]f32 = undefined;
            var draft_items: [3]DraftBatchItem = undefined;
            for (0..3) |si| {
                const m: usize = block_lens[si] - 1;
                draft_items[si] = .{
                    .state = &bat_states[si],
                    .anchor_token = anchors[si],
                    .block_len = block_lens[si],
                    .draft_out = batch_toks[si][0..m],
                    .conf_out = batch_conf[si][0..m],
                };
            }
            try draftBlocksBatch(al, &weights, s, embed, lm_head, &draft_items, .{
                .use_selector = use_sel,
                .temperature = 0.0,
                .head_act_mode = .w4a16,
            });

            for (0..3) |si| {
                const m: usize = block_lens[si] - 1;
                var solo = try draftBlock(al, &weights, &seq_states[si], s, embed, lm_head, anchors[si], .{
                    .block_size = block_lens[si],
                    .use_selector = use_sel,
                    .temperature = 0.0,
                    .head_act_mode = .w4a16,
                });
                defer solo.deinit(al);
                try testing.expectEqualSlices(u32, solo.tokens[0..m], batch_toks[si][0..m]);
                for (solo.conf[0..m], batch_conf[si][0..m]) |ref_c, got_c| {
                    try testing.expectApproxEqAbs(ref_c, got_c, 1.0e-2);
                }
            }
        }

        // Verify multi-chunk path (`total_L = 12 + 12 + 12 = 36 > 32`) also matches solo!
        var mc_toks: [3][15]u32 = undefined;
        var mc_conf: [3][15]f32 = undefined;
        const mc_items = [_]DraftBatchItem{
            .{ .state = &bat_states[0], .anchor_token = anchors[0], .block_len = 12, .draft_out = mc_toks[0][0..11], .conf_out = mc_conf[0][0..11] },
            .{ .state = &bat_states[1], .anchor_token = anchors[1], .block_len = 12, .draft_out = mc_toks[1][0..11], .conf_out = mc_conf[1][0..11] },
            .{ .state = &bat_states[2], .anchor_token = anchors[2], .block_len = 12, .draft_out = mc_toks[2][0..11], .conf_out = mc_conf[2][0..11] },
        };
        try draftBlocksBatch(al, &weights, s, embed, lm_head, &mc_items, .{
            .use_selector = true,
            .temperature = 0.0,
            .head_act_mode = .w4a16,
        });
        for (0..3) |si| {
            var solo = try draftBlock(al, &weights, &seq_states[si], s, embed, lm_head, anchors[si], .{
                .block_size = 12,
                .use_selector = true,
                .temperature = 0.0,
                .head_act_mode = .w4a16,
            });
            defer solo.deinit(al);
            try testing.expectEqualSlices(u32, solo.tokens[0..11], mc_toks[si][0..11]);
            for (solo.conf[0..11], mc_conf[si][0..11]) |ref_c, got_c| {
                try testing.expectApproxEqAbs(ref_c, got_c, 1.0e-2);
            }
        }

        // Verify ingestTargetTapsBatch handles >32 zero-row items without chunk overflow AND
        // validates all items upfront so a late invalid item never mutates earlier chunks.
        if (!use_qad) {
            const zero_tap = try api.zerosOnGpu(&.{ 0, @intCast(h) }, .bfloat16);
            defer api.free(zero_tap);
            const zero_caps = [_]Arr{ zero_tap, zero_tap, zero_tap, zero_tap, zero_tap };
            var z_states: [36]DFlash2State = undefined;
            var z_built: usize = 0;
            defer for (0..z_built) |zi| z_states[zi].deinit(al);
            var z_items: [36]IngestBatchItem = undefined;
            for (0..36) |zi| {
                z_states[zi] = try DFlash2State.init(al, &weights.config, 0, .bfloat16);
                z_built = zi + 1;
                z_items[zi] = .{ .state = &z_states[zi], .captures = &zero_caps };
            }
            try ingestTargetTapsBatch(&weights, s, &z_items);

            // Late invalid item in chunk 2 must fail upfront without advancing chunk 1's state!
            const one_tap = try api.zerosOnGpu(&.{ 1, @intCast(h) }, .bfloat16);
            defer api.free(one_tap);
            const one_caps = [_]Arr{ one_tap, one_tap, one_tap, one_tap, one_tap };
            z_items[0].captures = &one_caps;
            z_items[35].captures = one_caps[0 .. n_taps - 1];
            try expectError(error.InvalidDFlash2TapCount, ingestTargetTapsBatch(&weights, s, &z_items));
            try testing.expectEqual(@as(u32, 0), z_states[0].abs_pos);
        }
    }
}

test "glimmer_dflash2: buildCandidateTree linear collapse, optimal branching, sibling dedup, and topological invariants" {
    const m: usize = 6;
    const k: usize = 4;
    var unary: [m * k]f32 = @splat(0.0);
    var cand: [m * k]u32 = undefined;
    var edges: [m * k * k]f32 = @splat(0.0);
    for (0..m) |t| {
        for (0..k) |j| cand[t * k + j] = @intCast(100 * (t + 1) + j);
    }

    // 1. High-confidence verbatim chain collapses to a pure linear chain (`depth[i] == i`, `isLinear() == true`).
    for (0..m) |t| {
        unary[t * k + 0] = 30.0;
        for (1..k) |j| unary[t * k + j] = 0.0;
    }
    var toks: [15]u32 = undefined;
    var conf: [15]f32 = undefined;
    const lin = buildCandidateTree(&unary, &cand, &edges, m, k, m + 1, 3.5, &toks, &conf);
    try lin.validate();
    try testing.expectEqual(@as(u8, m + 1), lin.len);
    try testing.expect(lin.isLinear());
    for (0..m) |t| {
        try testing.expectEqual(@as(u32, @intCast(100 * (t + 1))), toks[t]);
        try testing.expect(conf[t] > 0.99);
    }

    // 2. Uncertain depth 0 (top-2 close) with strong continuations under BOTH branches expands both!
    @memset(&unary, 0.0);
    @memset(&edges, 0.0);
    unary[0 * k + 0] = 10.0;
    unary[0 * k + 1] = 9.0;
    unary[0 * k + 2] = 2.0;
    unary[0 * k + 3] = 0.0;
    // Strong continuation at t=1 for prev=0 (-> cand 0) and prev=1 (-> cand 2)!
    edges[(1 * k + 0) * k + 0] = 25.0;
    edges[(1 * k + 1) * k + 2] = 25.0;
    const br = buildCandidateTree(&unary, &cand, &edges, m, k, 7, 3.5, &toks, &conf);
    try br.validate();
    try testing.expectEqual(@as(u8, 7), br.len);
    try testing.expect(!br.isLinear());
    // Node 1 is top-1 at depth 0 (tok=100, parent=0); second branch (tok=101, parent=0) and its bigram child (tok=202) must be present!
    try testing.expectEqual(@as(u32, 100), toks[0]);
    try testing.expectEqual(@as(u8, 0), br.parent[1]);
    var saw_b1 = false;
    var b1_node: u8 = 0;
    var saw_b1_child = false;
    for (1..br.len) |u| {
        if (br.parent[u] == 0 and toks[u - 1] == 101) {
            saw_b1 = true;
            b1_node = @intCast(u);
        }
    }
    try testing.expect(saw_b1);
    for (1..br.len) |u| {
        if (br.parent[u] == b1_node and toks[u - 1] == 202) saw_b1_child = true;
    }
    try testing.expect(saw_b1_child);

    // 3. Duplicate sibling token IDs + NaN resilience never produce duplicate siblings or non-finite conf.
    cand[0 * k + 1] = cand[0 * k + 0];
    unary[0 * k + 2] = std.math.nan(f32);
    const dedup = buildCandidateTree(&unary, &cand, &edges, m, k, 6, 3.5, &toks, &conf);
    try dedup.validate();
    try testing.expectEqual(@as(u8, 6), dedup.len);
    for (1..dedup.len) |u| {
        try testing.expect(std.math.isFinite(conf[u - 1]) and conf[u - 1] >= 0.0 and conf[u - 1] <= 1.0);
        for (u + 1..dedup.len) |v| {
            if (dedup.parent[u] == dedup.parent[v]) {
                try testing.expect(toks[u - 1] != toks[v - 1]);
            }
        }
    }

    // 4. Edge guards: m == 0, m == 1, truncated slices, and extreme score spread (+-3e38, f64 cum_log_p).
    const empty_t = buildCandidateTree(&unary, &cand, &edges, 0, k, 6, 1.4, &toks, &conf);
    try testing.expectEqual(@as(u8, 1), empty_t.len);
    const short_t = buildCandidateTree(unary[0..2], &cand, &edges, m, k, 6, 1.4, &toks, &conf);
    try testing.expectEqual(@as(u8, 1), short_t.len);
    const one_t = buildCandidateTree(&unary, &cand, &edges, 1, k, 6, 1.4, &toks, &conf);
    try one_t.validate();
    try testing.expectEqual(@as(u8, 3), one_t.len); // root + 2 distinct finite depth-1 siblings
    for (1..one_t.len) |u| try testing.expectEqual(@as(u8, 1), one_t.depth[u]);
    @memset(&unary, -3.0e38);
    @memset(&edges, 0.0);
    unary[0 * k + 0] = 3.0e38;
    unary[0 * k + 1] = 2.999999e38;
    cand[0 * k + 1] = 101;
    const extreme_t = buildCandidateTree(&unary, &cand, &edges, 2, k, 4, 1.4, &toks, &conf);
    try extreme_t.validate();
    try testing.expect(extreme_t.len >= 2);
}
