//! Inkling 2 (`inkling2`, Thinking Machines Inkling-2-Small): `config.json` parse and refusals. MLX-free.
const std = @import("std");
const log = @import("../log.zig");
const fixtures = @import("inkling2_fixtures.zig");

pub const max_layers = 128;
pub const LayerKind = enum(u1) { sliding, global };
pub const Error = error{UnsupportedInkling2Config};

/// Looped core geometry (`configs/inkling2.py` `Inkling2LoopConfig`:14-20).
pub const LoopConfig = struct {
    core_start: u32,
    core_end: u32,
    num_passes: u32,
    gate_rank: u32,
    is_varloop: bool,
};

pub const Config = struct {
    vocab_size: u32 = 0,
    unpadded_vocab_size: u32 = 0,
    hidden_size: u32 = 0,
    num_hidden_layers: u32 = 0,
    num_attention_heads: u32 = 0,
    num_key_value_heads: u32 = 0,
    head_dim: u32 = 0,
    d_rel: u32 = 0,
    rel_extent: u32 = 0,
    sliding_window_size: u32 = 0,
    sconv_kernel_size: u32 = 0,
    n_layers_per_attn_res_block: u32 = 0,
    n_routed_experts: u32 = 0,
    num_experts_per_tok: u32 = 0,
    intermediate_size: u32 = 0,
    model_max_length: u32 = 0,
    log_scaling_n_floor: u32 = 0,
    log_scaling_alpha: f32 = 0,
    rms_norm_eps: f32 = 0,
    qk_l2_clip_threshold: f32 = 0,
    rel_l2_clip_threshold: f32 = 0,
    final_logit_softcapping: f32 = 0,
    mlp_gate_softcap: f32 = 0,
    mlp_up_softcap: f32 = 0,
    route_scale: f32 = 0,
    eos_token_id: u32 = 0,
    has_vision: bool = false,
    has_mtp: bool = false,
    /// ViT blocks of the vision tower, and layers of the MTP head; zero without one.
    vision_layers: u32 = 0,
    mtp_layers: u32 = 0,
    /// The MTP drafter's geometry (`mtp_config`): the trunk visits it taps (execution order; `numVisits()` is the
    /// final-normed output), its local layers, its block and its local window.
    mtp_target_layer_ids: [8]u32 = @splat(0),
    mtp_n_targets: u32 = 0,
    mtp_local: [8]bool = @splat(false),
    mtp_block: u32 = 0,
    mtp_window: u32 = 0,
    pre_norm_pre_affine: bool = false,
    final_norm_pre_affine: bool = false,
    loop_config: ?LoopConfig = null,
    layer_kinds: [max_layers]LayerKind = @splat(.global),

    pub fn kind(c: *const Config, layer: u32) LayerKind {
        return c.layer_kinds[layer];
    }
    pub fn globalLayers(c: *const Config) u32 {
        var n: u32 = 0;
        for (c.layer_kinds[0..c.num_hidden_layers]) |k| n += @intFromBool(k == .global);
        return n;
    }
    /// Depth blocks one forward opens: a layer whose index divides by `n_layers_per_attn_res_block` opens one.
    pub fn depthBlocks(c: *const Config) u32 {
        return (c.num_hidden_layers + c.n_layers_per_attn_res_block - 1) / c.n_layers_per_attn_res_block;
    }
    /// Number of physical layers inside the looped core (`configs/inkling2.py`:183-185 `loop_core_layers`).
    pub fn loopCoreLen(c: *const Config) u32 {
        const lc = c.loop_config orelse return 0;
        return lc.core_end - lc.core_start;
    }
    /// Total layer visits in one forward (`configs/inkling2.py`:188-192 `num_layer_visits`).
    pub fn numLayerVisits(c: *const Config) u32 {
        const lc = c.loop_config orelse return c.num_hidden_layers;
        return c.num_hidden_layers + (lc.num_passes - 1) * (lc.core_end - lc.core_start);
    }
    /// Conv-state (and unshared KV-cache) layer index of a layer visit (`configs/inkling2.py`:200-208 `conv_layer_id`).
    pub fn convLayerId(c: *const Config, layer: u32, pass_idx: u32) u32 {
        if (pass_idx == 0) return layer;
        const lc = c.loop_config.?;
        return c.num_hidden_layers + (pass_idx - 1) * (lc.core_end - lc.core_start) + (layer - lc.core_start);
    }
};

/// Parses `text_config` (`text`) under the document `root`.
pub fn parse(text: std.json.ObjectMap, root: std.json.ObjectMap) Error!Config {
    var c: Config = .{};
    const model_type = try str(root, "model_type");
    const is_loop = std.mem.eql(u8, model_type, "inkling2_loop");
    if (!is_loop and !std.mem.eql(u8, model_type, "inkling2")) return refuse("unsupported model_type {s}", .{model_type});
    if (field(root, "loop_config") != null) return refuse("loop_config belongs in text_config", .{});
    const loop_val = field(text, "loop_config");
    // `configs/inkling2.py`:237-243: looped checkpoints use model_type inkling2_loop iff loop_config is set.
    if (is_loop != (loop_val != null)) return refuse("model_type {s} disagrees with loop_config presence", .{model_type});

    c.vocab_size = try uint(u32, text, "vocab_size");
    c.unpadded_vocab_size = try uint(u32, text, "unpadded_vocab_size");
    c.hidden_size = try uint(u32, text, "hidden_size");
    c.intermediate_size = try uint(u32, text, "intermediate_size");
    c.num_hidden_layers = try uint(u32, text, "num_hidden_layers");
    if (c.vocab_size == 0 or c.hidden_size == 0 or c.intermediate_size == 0 or c.num_hidden_layers == 0 or c.num_hidden_layers > max_layers)
        return refuse("core geometry (vocab {d}, hidden {d}, inter {d}, layers {d})", .{ c.vocab_size, c.hidden_size, c.intermediate_size, c.num_hidden_layers });
    if (c.unpadded_vocab_size == 0 or c.unpadded_vocab_size > c.vocab_size)
        return refuse("unpadded_vocab_size {d} of vocab_size {d}", .{ c.unpadded_vocab_size, c.vocab_size });
    c.model_max_length = try uint(u32, text, "model_max_length");
    if (c.model_max_length == 0) return refuse("model_max_length is 0", .{});

    // Attention: one geometry for sliding and global layers, no RoPE, relative states of `d_rel` over `rel_extent`.
    c.num_attention_heads = try uint(u32, text, "num_attention_heads");
    c.num_key_value_heads = try uint(u32, text, "num_key_value_heads");
    c.head_dim = try uint(u32, text, "head_dim");
    if (c.num_attention_heads == 0 or c.num_key_value_heads == 0 or c.head_dim == 0 or c.num_attention_heads % c.num_key_value_heads != 0)
        return refuse("attention geometry (heads {d}, kv heads {d}, head_dim {d})", .{ c.num_attention_heads, c.num_key_value_heads, c.head_dim });
    if ((try uint(u32, text, "swa_num_attention_heads")) != c.num_attention_heads or (try uint(u32, text, "swa_num_key_value_heads")) != c.num_key_value_heads or (try uint(u32, text, "swa_head_dim")) != c.head_dim)
        return refuse("a sliding geometry other than the global one", .{});
    c.d_rel = try uint(u32, text, "d_rel");
    c.rel_extent = try uint(u32, text, "rel_extent");
    c.sliding_window_size = try uint(u32, text, "sliding_window_size");
    if (c.d_rel == 0 or c.rel_extent == 0 or c.sliding_window_size == 0)
        return refuse("relative geometry (d_rel {d}, rel_extent {d}, window {d})", .{ c.d_rel, c.rel_extent, c.sliding_window_size });
    c.sconv_kernel_size = try uint(u32, text, "sconv_kernel_size");
    if (c.sconv_kernel_size < 2) return refuse("sconv_kernel_size {d}", .{c.sconv_kernel_size});
    c.n_layers_per_attn_res_block = try uint(u32, text, "n_layers_per_attn_res_block");
    if (c.n_layers_per_attn_res_block == 0) return refuse("n_layers_per_attn_res_block is 0", .{});
    c.log_scaling_n_floor = try uint(u32, text, "log_scaling_n_floor");
    c.log_scaling_alpha = try positive(text, "log_scaling_alpha");
    c.rms_norm_eps = try positive(text, "rms_norm_eps");
    c.qk_l2_clip_threshold = try positive(text, "qk_l2_clip_threshold");
    c.rel_l2_clip_threshold = try positive(text, "rel_l2_clip_threshold");
    c.final_logit_softcapping = try positive(text, "final_logit_softcapping");

    // The switches the release holds at one value; the other value is a forward this arch does not model.
    const switches = [_]struct { key: []const u8, want: bool }{
        .{ .key = "q_bias", .want = false },
        .{ .key = "o_bias", .want = false },
        .{ .key = "use_value_norm_no_gamma", .want = true },
        .{ .key = "attn_res_normalize_values", .want = true },
        .{ .key = "use_gate_bias", .want = true },
    };
    for (switches) |sw| if ((try optBool(text, sw.key, sw.want)) != sw.want) return refuse("{s} is not {}", .{ sw.key, sw.want });
    c.pre_norm_pre_affine = try optBool(text, "pre_norm_pre_affine", false);
    c.final_norm_pre_affine = try optBool(text, "final_norm_pre_affine", false);
    if (loop_val) |lv| c.loop_config = try parseLoopConfig(lv, c.num_hidden_layers, c.n_layers_per_attn_res_block);

    // MoE: sigmoid router, top-k of the routed experts, no shared expert.
    c.n_routed_experts = try uint(u32, text, "n_routed_experts");
    c.num_experts_per_tok = try uint(u32, text, "num_experts_per_tok");
    if (c.n_routed_experts == 0 or c.num_experts_per_tok == 0 or c.num_experts_per_tok > c.n_routed_experts)
        return refuse("MoE geometry (experts {d}, top-k {d})", .{ c.n_routed_experts, c.num_experts_per_tok });
    if (field(text, "n_shared_experts") != null and (try uint(u32, text, "n_shared_experts")) != 0) return refuse("shared experts", .{});
    c.mlp_gate_softcap = try positive(text, "mlp_gate_softcap");
    c.mlp_up_softcap = try positive(text, "mlp_up_softcap");
    c.route_scale = try positive(text, "route_scale");

    // `local_layer_ids` names the sliding layers, ascending; every other layer is global.
    var prev: ?u32 = null;
    for (try list(text, "local_layer_ids")) |v| {
        if (v != .integer) return refuse("local_layer_ids holds a non-integer", .{});
        const id = std.math.cast(u32, v.integer) orelse return refuse("local_layer_ids is out of range", .{});
        if (id >= c.num_hidden_layers) return refuse("local_layer_ids names layer {d} of {d}", .{ id, c.num_hidden_layers });
        if (prev) |p| if (id <= p) return refuse("local_layer_ids is not ascending at {d}", .{id});
        c.layer_kinds[id] = .sliding;
        prev = id;
    }

    c.eos_token_id = try uint(u32, root, "eos_token_id");
    if (c.eos_token_id >= c.vocab_size) return refuse("eos_token_id {d} of vocab_size {d}", .{ c.eos_token_id, c.vocab_size });
    if (field(root, "vision_config")) |v| {
        if (v != .object) return refuse("vision_config is not an object", .{});
        c.has_vision = true;
        c.vision_layers = try uint(u32, v.object, "num_hidden_layers");
    }
    if (field(root, "mtp_config")) |m| {
        if (m != .object) return refuse("mtp_config is not an object", .{});
        c.has_mtp = true;
        c.mtp_layers = try uint(u32, m.object, "num_hidden_layers");
        if (field(m.object, "target_layer_ids")) |t| if (t == .array and t.array.items.len <= 8) {
            for (t.array.items, 0..) |v, i| {
                if (v != .integer or v.integer < 0) return refuse("mtp_config.target_layer_ids holds a non-index", .{});
                c.mtp_target_layer_ids[i] = @intCast(v.integer);
            }
            c.mtp_n_targets = @intCast(t.array.items.len);
        };
        if (field(m.object, "local_layer_ids")) |t| if (t == .array) for (t.array.items) |v| {
            if (v == .integer and v.integer >= 0 and v.integer < 8) c.mtp_local[@intCast(v.integer)] = true;
        };
        if (field(m.object, "block_size")) |v| if (v == .integer and v.integer > 1 and v.integer <= 16) {
            c.mtp_block = @intCast(v.integer);
        };
        if (field(m.object, "sliding_window_size")) |v| if (v == .integer and v.integer > 1) {
            c.mtp_window = @intCast(v.integer);
        };
    }

    // The release's own block (NVIDIA modelopt, NVFP4 experts); a Sushi pack names its experts in `expert_quant`.
    if (field(root, "quantization_config")) |q| {
        if (q != .object) return refuse("quantization_config is not an object", .{});
        const method = try str(q.object, "quant_method");
        if (!std.mem.eql(u8, method, "modelopt")) return refuse("quant_method {s}", .{method});
    }
    return c;
}

/// Parses a complete `config.json` document.
pub fn parseSlice(allocator: std.mem.Allocator, json: []const u8) (Error || std.json.ParseError(std.json.Scanner) || error{OutOfMemory})!Config {
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, json, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return refuse("config.json is not an object", .{});
    const root = parsed.value.object;
    const tc = field(root, "text_config") orelse return refuse("missing text_config", .{});
    if (tc != .object) return refuse("text_config is not an object", .{});
    return parse(tc.object, root);
}

pub fn parseText(json: []const u8) !Config {
    return parseSlice(std.testing.allocator, json);
}

/// Validates `loop_config` (`configs/inkling2.py` `_validate_loop_config`:145-180).
fn parseLoopConfig(v: std.json.Value, n_layers: u32, block: u32) Error!LoopConfig {
    if (v != .object) return refuse("loop_config is not an object", .{});
    const o = v.object;
    const lc = LoopConfig{
        .core_start = try uint(u32, o, "core_start"),
        .core_end = try uint(u32, o, "core_end"),
        .num_passes = try uint(u32, o, "num_passes"),
        .gate_rank = try uint(u32, o, "gate_rank"),
        .is_varloop = blk: {
            const iv = field(o, "is_varloop") orelse return refuse("missing is_varloop", .{});
            if (iv != .bool) return refuse("is_varloop is not a bool", .{});
            break :blk iv.bool;
        },
    };
    if (!(lc.core_start < lc.core_end and lc.core_end <= n_layers))
        return refuse("loop core [{d}, {d}) outside {d} layers", .{ lc.core_start, lc.core_end, n_layers });
    if (lc.core_start % block != 0 or lc.core_end % block != 0)
        return refuse("loop core [{d}, {d}) not aligned to block {d}", .{ lc.core_start, lc.core_end, block });
    if (lc.gate_rank == 0) return refuse("loop gate_rank is 0", .{});
    const min_passes: u32 = if (lc.is_varloop) 1 else 2;
    if (lc.num_passes < min_passes) return refuse("loop num_passes {d} < {d}", .{ lc.num_passes, min_passes });
    return lc;
}

fn refuse(comptime fmt: []const u8, args: anytype) Error {
    if (!@import("builtin").is_test) log.err("inkling2: " ++ fmt ++ "\n", args);
    return error.UnsupportedInkling2Config;
}

fn field(o: std.json.ObjectMap, key: []const u8) ?std.json.Value {
    const v = o.get(key) orelse return null;
    return if (v == .null) null else v;
}

fn optBool(o: std.json.ObjectMap, key: []const u8, default: bool) Error!bool {
    const v = field(o, key) orelse return default;
    if (v != .bool) return refuse("{s} is not a bool", .{key});
    return v.bool;
}

fn uint(comptime T: type, o: std.json.ObjectMap, key: []const u8) Error!T {
    const v = field(o, key) orelse return refuse("missing {s}", .{key});
    if (v != .integer) return refuse("{s} is not an integer", .{key});
    return std.math.cast(T, v.integer) orelse refuse("{s} is out of range", .{key});
}

/// A finite number above zero, as f32.
fn positive(o: std.json.ObjectMap, key: []const u8) Error!f32 {
    const v = field(o, key) orelse return refuse("missing {s}", .{key});
    const x: f64 = switch (v) {
        .integer => |i| @floatFromInt(i),
        .float => |f| f,
        else => return refuse("{s} is not a number", .{key}),
    };
    if (!std.math.isFinite(x) or !(x > 0)) return refuse("{s} {d}", .{ key, x });
    return @floatCast(x);
}

fn str(o: std.json.ObjectMap, key: []const u8) Error![]const u8 {
    const v = field(o, key) orelse return refuse("missing {s}", .{key});
    if (v != .string) return refuse("{s} is not a string", .{key});
    return v.string;
}

fn list(o: std.json.ObjectMap, key: []const u8) Error![]const std.json.Value {
    const v = field(o, key) orelse return refuse("missing {s}", .{key});
    if (v != .array) return refuse("{s} is not a list", .{key});
    return v.array.items;
}

const testing = std.testing;

test "inkling2 config: the 48-layer Small release parses to its exact geometry" {
    const c = try parseText(fixtures.config);
    try testing.expectEqual(@as(u32, 201024), c.vocab_size);
    try testing.expectEqual(@as(u32, 200058), c.unpadded_vocab_size);
    try testing.expectEqual(@as(u32, 4608), c.hidden_size);
    try testing.expectEqual(@as(u32, 48), c.num_hidden_layers);
    try testing.expectEqual(@as(u32, 48), c.num_attention_heads);
    try testing.expectEqual(@as(u32, 8), c.num_key_value_heads);
    try testing.expectEqual(@as(u32, 128), c.head_dim);
    try testing.expectEqual(@as(u32, 16), c.d_rel);
    try testing.expectEqual(@as(u32, 1024), c.rel_extent);
    try testing.expectEqual(@as(u32, 1024), c.sliding_window_size);
    try testing.expectEqual(@as(u32, 4), c.sconv_kernel_size);
    try testing.expectEqual(@as(u32, 6), c.n_layers_per_attn_res_block);
    try testing.expectEqual(@as(u32, 384), c.n_routed_experts);
    try testing.expectEqual(@as(u32, 8), c.num_experts_per_tok);
    try testing.expectEqual(@as(u32, 2304), c.intermediate_size);
    try testing.expectEqual(@as(u32, 1048576), c.model_max_length);
    try testing.expectEqual(@as(u32, 8192), c.log_scaling_n_floor);
    try testing.expectEqual(@as(f32, 0.1), c.log_scaling_alpha);
    try testing.expectEqual(@as(f32, 1e-6), c.rms_norm_eps);
    try testing.expectEqual(@as(f32, 22.627416997969522), c.qk_l2_clip_threshold);
    try testing.expectEqual(@as(f32, 8.0), c.rel_l2_clip_threshold);
    try testing.expectEqual(@as(f32, 30.0), c.final_logit_softcapping);
    try testing.expectEqual(@as(f32, 4.0), c.mlp_gate_softcap);
    try testing.expectEqual(@as(f32, 25.0), c.mlp_up_softcap);
    try testing.expectEqual(@as(f32, 8.0), c.route_scale);
    try testing.expectEqual(@as(u32, 200006), c.eos_token_id);
    try testing.expect(c.has_vision and c.has_mtp);
    try testing.expectEqual(@as(u32, 23), c.vision_layers);
    try testing.expectEqual(@as(u32, 5), c.mtp_layers);
    // 40 sliding layers and 8 global ones, the last of every six.
    try testing.expectEqual(@as(u32, 8), c.globalLayers());
    for (0..48) |l| try testing.expectEqual(if (l % 6 == 5) LayerKind.global else LayerKind.sliding, c.kind(@intCast(l)));
    try testing.expectEqual(@as(u32, 8), c.depthBlocks());
}

test "inkling2 config: the 24-layer Mini loop release parses to its exact geometry" {
    const c = try parseText(fixtures.config_mini);
    try testing.expectEqual(@as(u32, 201024), c.vocab_size);
    try testing.expectEqual(@as(u32, 200058), c.unpadded_vocab_size);
    try testing.expectEqual(@as(u32, 2304), c.hidden_size);
    try testing.expectEqual(@as(u32, 24), c.num_hidden_layers);
    try testing.expectEqual(@as(u32, 24), c.num_attention_heads);
    try testing.expectEqual(@as(u32, 8), c.num_key_value_heads);
    try testing.expectEqual(@as(u32, 128), c.head_dim);
    try testing.expectEqual(@as(u32, 128), c.n_routed_experts);
    try testing.expectEqual(@as(u32, 8), c.num_experts_per_tok);
    try testing.expectEqual(@as(u32, 1152), c.intermediate_size);
    try testing.expectEqual(@as(u32, 4), c.globalLayers());
    try testing.expect(!c.pre_norm_pre_affine and !c.final_norm_pre_affine);
    const lc = c.loop_config orelse return error.TestUnexpectedResult;
    try testing.expectEqual(LoopConfig{ .core_start = 6, .core_end = 18, .num_passes = 3, .gate_rank = 64, .is_varloop = false }, lc);
    try testing.expectEqual(@as(u32, 12), c.loopCoreLen());
    try testing.expectEqual(@as(u32, 48), c.numLayerVisits());
    try testing.expectEqual(@as(u32, 6), c.convLayerId(6, 0));
    try testing.expectEqual(@as(u32, 24), c.convLayerId(6, 1));
    try testing.expectEqual(@as(u32, 36), c.convLayerId(6, 2));
    try testing.expectEqual(@as(u32, 47), c.convLayerId(17, 2));
}

test "inkling2 config: pre_norm_pre_affine and final_norm_pre_affine parse when true" {
    const d1 = try edited("\"pre_norm_pre_affine\": false", "\"pre_norm_pre_affine\": true");
    defer testing.allocator.free(d1);
    const c1 = try parseText(d1);
    try testing.expect(c1.pre_norm_pre_affine and !c1.final_norm_pre_affine);
    const d2 = try edited("\"final_norm_pre_affine\": false", "\"final_norm_pre_affine\": true");
    defer testing.allocator.free(d2);
    const c2 = try parseText(d2);
    try testing.expect(!c2.pre_norm_pre_affine and c2.final_norm_pre_affine);
}

test "inkling2 config: invalid loop_config fields are refused" {
    const bad = [_][2][]const u8{
        .{ "\"core_start\": 6,", "\"core_start\": 5," },
        .{ "\"core_end\": 18,", "\"core_end\": 19," },
        .{ "\"core_end\": 18,", "\"core_end\": 6," },
        .{ "\"num_passes\": 3,", "\"num_passes\": 1," },
        .{ "\"gate_rank\": 64,", "\"gate_rank\": 0," },
    };
    for (bad) |e| {
        const doc = try std.mem.replaceOwned(u8, testing.allocator, fixtures.config_mini, e[0], e[1]);
        defer testing.allocator.free(doc);
        try testing.expectError(error.UnsupportedInkling2Config, parseText(doc));
    }
}

/// `fixtures.config` with `from` replaced by `to` once; the caller frees.
fn edited(from: []const u8, to: []const u8) ![]u8 {
    try testing.expect(std.mem.indexOf(u8, fixtures.config, from) != null);
    return std.mem.replaceOwned(u8, testing.allocator, fixtures.config, from, to);
}

test "inkling2 config: a mismatched loop, shared experts, an unmodelled switch and another quant method are refused by name" {
    const edits = [_][2][]const u8{
        .{ "\"model_type\": \"inkling2\"", "\"model_type\": \"inkling2_loop\"" },
        .{ "\"n_shared_experts\": 0", "\"n_shared_experts\": 1" },
        .{ "\"q_bias\": false,\n    \"o_bias\": false,\n    \"log_scaling_n_floor\"", "\"q_bias\": true,\n    \"o_bias\": false,\n    \"log_scaling_n_floor\"" },
        .{ "\"use_value_norm_no_gamma\": true", "\"use_value_norm_no_gamma\": false" },
        .{ "\"attn_res_normalize_values\": true", "\"attn_res_normalize_values\": false" },
        .{ "\"use_gate_bias\": true", "\"use_gate_bias\": false" },
        .{ "\"swa_head_dim\": 128", "\"swa_head_dim\": 64" },
        .{ "\"swa_num_key_value_heads\": 8", "\"swa_num_key_value_heads\": 4" },
        .{ "\"num_experts_per_tok\": 8", "\"num_experts_per_tok\": 385" },
        .{ "\"num_key_value_heads\": 8,\n    \"head_dim\": 128,\n    \"d_rel\"", "\"num_key_value_heads\": 7,\n    \"head_dim\": 128,\n    \"d_rel\"" },
        .{ "\"n_layers_per_attn_res_block\": 6", "\"n_layers_per_attn_res_block\": 0" },
        .{ "\"sconv_kernel_size\": 4", "\"sconv_kernel_size\": 1" },
        .{ "\"unpadded_vocab_size\": 200058", "\"unpadded_vocab_size\": 201025" },
        .{ "\"quant_method\": \"modelopt\"", "\"quant_method\": \"other\"" },
        .{ "      0,\n      1,\n      2,", "      1,\n      0,\n      2," },
        .{ "      45,\n      46\n", "      45,\n      48\n" },
        .{ "\"model_type\": \"inkling2\",", "\"model_type\": \"inkling2\", \"loop_config\": {\"num_passes\": 3}," },
    };
    for (edits) |e| {
        const doc = try edited(e[0], e[1]);
        defer testing.allocator.free(doc);
        try testing.expectError(error.UnsupportedInkling2Config, parseText(doc));
    }
    try testing.expectError(error.UnsupportedInkling2Config, parseText("[]"));
}
