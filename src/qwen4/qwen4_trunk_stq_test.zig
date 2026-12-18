//! Trunk projections stored as STQ trellis banks, through the Flash-Next layers that read them: loading beside affine and
//! dense tensors, stacking, the head, and each layer against its dense twin (the bank decoded on the host).
const std = @import("std");
const qwen4_gdn = @import("qwen4_gdn.zig");
const qwen4_state = @import("qwen4_state.zig");
const mlx = @import("../mlx.zig");
const trunk_mod = @import("../trunk.zig");
const trunk_stq = @import("../trunk_stq.zig");
const mtp_mod = @import("../mtp.zig");
const model_mod = @import("../model.zig");
const model_weights = @import("../model_weights.zig");
const sushi_exl3 = @import("sushi_exl3");
const qwen4_attn = @import("qwen4_attn.zig");
const test_support = @import("../test_support.zig");
const qwen4_test_support = @import("qwen4_test_support.zig");
const testing = std.testing;
const expert_exl3 = sushi_exl3.format;
const attn256RandBf16Scaled = test_support.attn256RandBf16Scaled;
const qwen4ReadF32 = test_support.qwen4ReadF32;
const FullAttnWeights = trunk_mod.FullAttnWeights;
const KVCache = trunk_mod.KVCache;
const ModelConfig = model_mod.ModelConfig;
const Qwen4TestSlot = qwen4_test_support.Qwen4TestSlot;
const Trunk = trunk_mod.Trunk;
const Weights = model_weights.Weights;
const Linear = @import("../linear.zig").Linear;
const layer_weights = @import("../layer_weights.zig");
const bindLinears = layer_weights.bindLinears;
const mlx_util = @import("../mlx_util.zig");
const mtp_policy = @import("../mtp_policy.zig");
const expectError = @import("../test_expect.zig").expectError;

/// A trellis projection through the kernels against its host-decoded dense twin in bf16: the kernels' bar plus the
/// twin's own weight rounding (a GDN layer on it measures 3.6e-3 and 4.7e-3).
pub const STQ_PROJECTION_BAR: f64 = 1e-2;
/// Prefill-width INT8 NAX bar (`rows > PROJECT_ROWS_MAX`): ~1.1% single linear, ~1.5% across a stacked/chained layer.
const STQ_PROJECTION_PREFILL_BAR: f64 = 2.2e-2;

fn barForRows(rows: c_int) f64 {
    return if (rows > sushi_exl3.project_rows.PROJECT_ROWS_MAX and sushi_exl3.kernels.int8PrefillActive())
        STQ_PROJECTION_PREFILL_BAR
    else
        STQ_PROJECTION_BAR;
}

/// Relative RMS error of `got` against `want`, both read as f32.
pub fn relRms(s: mlx.mlx_stream, got: mlx.mlx_array, want: mlx.mlx_array) !f64 {
    const g = try qwen4ReadF32(testing.allocator, got, s);
    defer testing.allocator.free(g);
    const w = try qwen4ReadF32(testing.allocator, want, s);
    defer testing.allocator.free(w);
    try testing.expectEqual(g.len, w.len);
    var ss: f64 = 0;
    var ref: f64 = 0;
    for (g, w) |a, b| {
        try testing.expect(std.math.isFinite(a));
        ss += (@as(f64, a) - b) * (@as(f64, a) - b);
        ref += @as(f64, b) * b;
    }
    return @sqrt(ss / @max(ref, 1e-30));
}

fn rand(rnd: std.Random, shape: []const c_int, scale: f32, s: mlx.mlx_stream) !mlx.mlx_array {
    return attn256RandBf16Scaled(rnd, shape, scale, s);
}

fn free(t: trunk_stq.Triple) void {
    inline for (.{ t.w, t.s, t.b }) |a| _ = mlx.mlx_array_free(a);
}

fn bareTransformer(s: mlx.mlx_stream, cache: KVCache) Trunk {
    return std.mem.zeroInit(Trunk, .{ .s = s, .allocator = testing.allocator, .cache = cache });
}

test "trunk STQ: qmatmul serves a trellis triple as its decoded dense twin and refuses one without trunk_quant" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    var cache = try KVCache.init(testing.allocator, 0);
    defer cache.deinit();
    var xfm = bareTransformer(s, cache);
    const dec = expert_exl3.Decode.tabled(.spec1, .w15);
    xfm.config.trunk_quant = dec;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var prng = std.Random.DefaultPrng.init(0x7a11);
    const bank = try trunk_stq.TestBank.init(arena.allocator(), prng.random(), 256, 384, 64);
    const stq = try bank.triple(s);
    defer free(stq);
    const twin = try bank.twin(arena.allocator(), dec, s);
    defer free(twin);
    const stq_lin = try Linear.bind(&xfm.config, stq.w, stq.s, stq.b);
    const twin_lin = try Linear.bind(&xfm.config, twin.w, twin.s, twin.b);
    for ([_]c_int{ 1, 3, 40 }) |rows| {
        const x = try rand(prng.random(), &.{ 1, rows, 256 }, 4.0, s);
        defer _ = mlx.mlx_array_free(x);
        const got = try xfm.qmatmul(x, &stq_lin);
        defer _ = mlx.mlx_array_free(got);
        const want = try xfm.qmatmul(x, &twin_lin);
        defer _ = mlx.mlx_array_free(want);
        try testing.expectEqualSlices(c_int, &.{ 1, rows, 384 }, mlx.getShape(got));
        const rms = try relRms(s, got, want);
        errdefer std.debug.print("qmatmul rows={d}: relRms={d:.6}\n", .{ rows, rms });
        try testing.expect(rms < barForRows(rows));
    }
    xfm.config.trunk_quant = null;
    try expectError(error.TrunkQuantMissing, Linear.bind(&xfm.config, stq.w, stq.s, stq.b));
}

test "trunk STQ: the joined decode and verify projections decline a trellis triple and leave it to the per-slot path" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var prng = std.Random.DefaultPrng.init(0x7a12);
    const bank = try trunk_stq.TestBank.init(arena.allocator(), prng.random(), 2560, 640, 48);
    const stq = try bank.triple(s);
    defer free(stq);
    const x = try rand(prng.random(), &.{ 1, 2, 2560 }, 4.0, s);
    defer _ = mlx.mlx_array_free(x);
    try testing.expectEqual(@as(?mlx.mlx_array, null), try trunk_mod.decodeRowsProjection(s, x, stq.w, stq.s, stq.b, &.{ 1, 1 }));
    try testing.expectEqual(@as(?mlx.mlx_array, null), try trunk_mod.verifyJoinedProjection(s, x, stq.w, stq.s, stq.b, &.{ 1, 1 }, .shared));
}

/// A named-tensor map entry of `shape` zeros in `dt`, standing in for a stored tensor the loader only binds.
fn putZeros(weights: *Weights, name: []const u8, shape: []const c_int, dt: mlx.mlx_dtype, s: mlx.mlx_stream) !void {
    var z = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(z);
    try mlx.check(mlx.mlx_zeros(&z, shape.ptr, shape.len, dt, s));
    const key = try weights.allocator.dupe(u8, name);
    errdefer weights.allocator.free(key);
    try weights.map.put(key, z);
}

fn putBank(weights: *Weights, base: []const u8, bank: *const trunk_stq.TestBank) !void {
    const t = try bank.tensors();
    inline for (.{ "trellis", "suh", "svh" }, 0..) |suffix, i| {
        const key = try std.fmt.allocPrint(weights.allocator, "{s}." ++ suffix, .{base});
        try weights.map.put(key, t[i]);
    }
}

/// A one-shard safetensors file of the bank's stored tensors beside a 1-D F16 norm, as the encoder writes them.
fn writeBankShard(dir: std.Io.Dir, bank: *const trunk_stq.TestBank) !void {
    const a = testing.allocator;
    const norm = [4]u16{ 0x3c00, 0x3c00, 0x3c00, 0x3c00 };
    const parts = [_]struct { name: []const u8, dtype: []const u8, shape: []const usize, bytes: []const u8 }{
        .{ .name = "model.layers.0.self_attn.q_proj.trellis", .dtype = "U16", .shape = &.{ bank.in / 16, bank.out / 16, bank.n }, .bytes = std.mem.sliceAsBytes(bank.words) },
        .{ .name = "model.layers.0.self_attn.q_proj.suh", .dtype = "F16", .shape = &.{bank.in}, .bytes = std.mem.sliceAsBytes(bank.suh) },
        .{ .name = "model.layers.0.self_attn.q_proj.svh", .dtype = "F16", .shape = &.{bank.out}, .bytes = std.mem.sliceAsBytes(bank.svh) },
        .{ .name = "model.layers.0.input_layernorm.weight", .dtype = "F16", .shape = &.{norm.len}, .bytes = std.mem.sliceAsBytes(&norm) },
    };
    var header = std.ArrayList(u8).empty;
    defer header.deinit(a);
    var data = std.ArrayList(u8).empty;
    defer data.deinit(a);
    try header.appendSlice(a, "{\"__metadata__\":{\"format\":\"mlx\"}");
    for (parts) |p| {
        try header.print(a, ",\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[", .{ p.name, p.dtype });
        for (p.shape, 0..) |d, i| try header.print(a, "{s}{d}", .{ if (i == 0) "" else ",", d });
        try header.print(a, "],\"data_offsets\":[{d},{d}]}}", .{ data.items.len, data.items.len + p.bytes.len });
        try data.appendSlice(a, p.bytes);
    }
    try header.append(a, '}');
    var file = std.ArrayList(u8).empty;
    defer file.deinit(a);
    var len_bytes: [8]u8 = undefined;
    std.mem.writeInt(u64, &len_bytes, header.items.len, .little);
    try file.appendSlice(a, &len_bytes);
    try file.appendSlice(a, header.items);
    try file.appendSlice(a, data.items);
    try dir.writeFile(testing.io, .{ .sub_path = "model.safetensors", .data = file.items });
}

test "trunk STQ: the 1-D F16 scales of a bank survive the safetensors loader as F16 while a norm still narrows" {
    const cpu = mlx.engine.stream();
    defer _ = mlx.mlx_stream_free(cpu);
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var prng = std.Random.DefaultPrng.init(0x7a15);
    const bank = try trunk_stq.TestBank.init(arena.allocator(), prng.random(), 128, 256, 48);
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try writeBankShard(tmp.dir, &bank);
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(testing.io, &path_buf);
    const path = try std.fmt.allocPrintSentinel(testing.allocator, "{s}/model.safetensors", .{path_buf[0..dir_len]}, 0);
    defer testing.allocator.free(path);

    var weights = Weights.init(testing.allocator);
    defer weights.deinit();
    try model_weights.loadSafetensorsFile(testing.allocator, &weights, path, cpu, false);
    try testing.expectEqual(mlx.mlx_dtype.bfloat16, mlx.mlx_array_dtype(weights.get("model.layers.0.input_layernorm.weight").?));

    var owned = std.ArrayList(mlx.mlx_array).empty;
    defer {
        for (owned.items) |a| _ = mlx.mlx_array_free(a);
        owned.deinit(testing.allocator);
    }
    const dec = expert_exl3.Decode.tabled(.spec1, .w15);
    const t = (try trunk_stq.load(&weights, "model.layers.0.self_attn.q_proj", dec, &owned, testing.allocator, cpu)).?;
    try testing.expectEqualSlices(c_int, &.{ 1, 8, 16, 48 }, mlx.getShape(t.w));
    try testing.expectEqual(mlx.mlx_dtype.float16, mlx.mlx_array_dtype(t.s));
    try testing.expectEqual(mlx.mlx_dtype.float16, mlx.mlx_array_dtype(t.b));
}

/// A one-layer weight map with the norms every attention layer reads.
fn layerWeights(s: mlx.mlx_stream) !Weights {
    var weights = Weights.init(testing.allocator);
    errdefer weights.deinit();
    for ([_][]const u8{ "input_layernorm.weight", "post_attention_layernorm.weight" }) |n| {
        var key: [96]u8 = undefined;
        try putZeros(&weights, try std.fmt.bufPrint(&key, "model.layers.0.{s}", .{n}), &.{128}, .bfloat16, s);
    }
    for ([_][]const u8{ "q_norm", "k_norm" }) |n| {
        var key: [96]u8 = undefined;
        try putZeros(&weights, try std.fmt.bufPrint(&key, "model.layers.0.self_attn.{s}.weight", .{n}), &.{64}, .bfloat16, s);
    }
    return weights;
}

fn freeLoaded(loaded: anytype) void {
    testing.allocator.free(loaded.moe_layers);
    for (loaded.ssm_entries) |*e| {
        _ = mlx.mlx_array_free(e.conv_state);
        _ = mlx.mlx_array_free(e.ssm_state);
    }
    testing.allocator.free(loaded.ssm_entries);
    for (loaded.owned_bf16) |a| _ = mlx.mlx_array_free(a);
    testing.allocator.free(loaded.owned_bf16);
}

test "trunk STQ: a layer loads each projection as the pack stores it, trellis beside affine beside dense" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var prng = std.Random.DefaultPrng.init(0x7a13);
    const rnd = prng.random();
    const dec = expert_exl3.Decode.tabled(.spec1, .w15);
    var weights = try layerWeights(s);
    defer weights.deinit();
    // q and the gate are trellis banks, v and up stay affine, down is a plain bf16 weight; k and o are trellis too.
    const q = try trunk_stq.TestBank.init(arena.allocator(), rnd, 128, 256, 48);
    const k = try trunk_stq.TestBank.init(arena.allocator(), rnd, 128, 128, 32);
    const o = try trunk_stq.TestBank.init(arena.allocator(), rnd, 256, 128, 64);
    const gate = try trunk_stq.TestBank.init(arena.allocator(), rnd, 128, 256, 48);
    try putBank(&weights, "model.layers.0.self_attn.q_proj", &q);
    try putBank(&weights, "model.layers.0.self_attn.k_proj", &k);
    try putBank(&weights, "model.layers.0.self_attn.o_proj", &o);
    try putBank(&weights, "model.layers.0.mlp.gate_proj", &gate);
    for ([_][]const u8{ "self_attn.v_proj", "mlp.up_proj" }) |base| {
        inline for (.{ .{ "weight", .uint32, 16 }, .{ "scales", .bfloat16, 2 }, .{ "biases", .bfloat16, 2 } }) |part| {
            var key: [96]u8 = undefined;
            try putZeros(&weights, try std.fmt.bufPrint(&key, "model.layers.0.{s}.{s}", .{ base, part[0] }), &.{ 128, part[2] }, part[1], s);
        }
    }
    try putZeros(&weights, "model.layers.0.mlp.down_proj.weight", &.{ 128, 256 }, .bfloat16, s);

    var config = ModelConfig{ .model_type = "llama", .weight_prefix = "model", .num_hidden_layers = 1, .quant_bits = 4, .quant_group_size = 64, .trunk_quant = dec };
    var name_buf: [256]u8 = undefined;
    const loaded = try trunk_mod.initMoeLayers(testing.allocator, config, &weights, &name_buf, s);
    defer freeLoaded(loaded);
    const fa = loaded.moe_layers[0].attn.full;
    for ([_]mlx.mlx_array{ fa.q_w, fa.k_w, fa.o_w }) |w| try testing.expect(trunk_stq.isStq(w));
    try testing.expectEqualSlices(c_int, &.{ 1, 8, 16, 48 }, mlx.getShape(fa.q_w));
    try testing.expectEqualSlices(c_int, &.{ 1, 8, 8, 32 }, mlx.getShape(fa.k_w));
    try testing.expectEqualSlices(c_int, &.{ 1, 16, 8, 64 }, mlx.getShape(fa.o_w));
    try testing.expectEqual(mlx.mlx_dtype.uint32, mlx.mlx_array_dtype(fa.v_w));
    try testing.expectEqual(weights.get("model.layers.0.self_attn.v_proj.scales").?.ctx, fa.v_s.ctx);
    const dense = loaded.moe_layers[0].mlp.dense;
    try testing.expect(trunk_stq.isStq(dense.gate.weight()));
    try testing.expectEqualSlices(c_int, &.{ 1, 8, 16, 48 }, mlx.getShape(dense.gate.weight()));
    try testing.expectEqual(mlx.mlx_dtype.uint32, mlx.mlx_array_dtype(dense.up.weight()));
    try testing.expectEqualSlices(c_int, &.{ 256, 128 }, mlx.getShape(dense.down.weight()));
    try testing.expect(dense.down.scales().ctx == null);

    // A trellis bank with no trunk_quant block is a named refusal.
    config.trunk_quant = null;
    try expectError(error.TrunkQuantMissing, trunk_mod.initMoeLayers(testing.allocator, config, &weights, &name_buf, s));
}

test "trunk STQ: a trellis lm_head reads through the full head and keeps no coarse rerank copy" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    var cache = try KVCache.init(testing.allocator, 0);
    defer cache.deinit();
    var xfm = bareTransformer(s, cache);
    const dec = expert_exl3.Decode.tabled(.spec1, .w15);
    xfm.config.trunk_quant = dec;
    xfm.config.hidden_size = 128;
    xfm.config.vocab_size = 1024;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var prng = std.Random.DefaultPrng.init(0x7a14);
    const rnd = prng.random();
    const bank = try trunk_stq.TestBank.init(arena.allocator(), rnd, 128, 1024, 96);
    const head = try bank.triple(s);
    defer free(head);
    const twin = try bank.twin(arena.allocator(), dec, s);
    defer free(twin);
    xfm.head = .{
        .w = head.w,
        .s = head.s,
        .b = head.b,
        .linear = try Linear.bind(&xfm.config, head.w, head.s, head.b),
    };
    const twin_lin = try Linear.bind(&xfm.config, twin.w, twin.s, twin.b);
    try testing.expectEqual(@as(c_int, 1024), xfm.lmHeadRows());

    const x = try rand(rnd, &.{ 3, 1, 128 }, 4.0, s);
    defer _ = mlx.mlx_array_free(x);
    const want = try xfm.qmatmul(x, &twin_lin);
    defer _ = mlx.mlx_array_free(want);
    const logits = try xfm.lmHeadProject(x, false);
    defer _ = mlx.mlx_array_free(logits);
    try testing.expectEqualSlices(c_int, &.{ 3, 1, 1024 }, mlx.getShape(logits));
    try testing.expect(try relRms(s, logits, want) < STQ_PROJECTION_BAR);
    // The per-row head the MTP block reads, one row at a time through the same bank.
    const rows = try xfm.mtpProjectionRows(x, &xfm.head.linear, true);
    defer _ = mlx.mlx_array_free(rows);
    try testing.expect(try relRms(s, rows, want) < STQ_PROJECTION_BAR);

    // No rows to gather: the coarse head declines, and the draft reads the head whole.
    try testing.expect((try mtp_mod.buildRerankCoarse(s, &xfm, 3)) == null);
    const x1 = try rand(rnd, &.{ 1, 1, 128 }, 4.0, s);
    defer _ = mlx.mlx_array_free(x1);
    const picked = try mtp_mod.fullReadoutArgmax(s, &xfm, x1, null);
    defer _ = mlx.mlx_array_free(picked);
    const truth = try xfm.qmatmul(x1, &twin_lin);
    defer _ = mlx.mlx_array_free(truth);
    const truth_host = try qwen4ReadF32(testing.allocator, truth, s);
    defer testing.allocator.free(truth_host);
    const id = try qwen4ReadF32(testing.allocator, picked, s);
    defer testing.allocator.free(id);
    var top: f32 = -std.math.inf(f32);
    var ss: f64 = 0;
    for (truth_host) |v| {
        top = @max(top, v);
        ss += @as(f64, v) * v;
    }
    const rms: f32 = @floatCast(@sqrt(ss / @as(f64, @floatFromInt(truth_host.len))));
    // The pick may differ from the twin's only where the twin's own top two sit inside the bf16 weight rounding.
    try testing.expect(truth_host[@intFromFloat(id[0])] >= top - 0.05 * rms);
}

test "trunk STQ: a layer stacks the projections that share an input and drops the stored banks" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var prng = std.Random.DefaultPrng.init(0x7a15);
    const rnd = prng.random();
    const dec = expert_exl3.Decode.tabled(.spec1, .w15);
    var weights = try layerWeights(s);
    defer weights.deinit();
    const bases = [_][]const u8{ "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "mlp.gate_proj", "mlp.up_proj" };
    const outs = [_]usize{ 256, 128, 128, 256, 256 };
    var twins: [5][]f32 = undefined;
    for (bases, outs, &twins) |base, out, *twin| {
        const bank = try trunk_stq.TestBank.init(arena.allocator(), rnd, 128, out, 48);
        twin.* = try bank.dense(arena.allocator(), dec);
        var key: [96]u8 = undefined;
        try putBank(&weights, try std.fmt.bufPrint(&key, "model.layers.0.{s}", .{base}), &bank);
    }
    inline for (.{ .{ "weight", .uint32, 16 }, .{ "scales", .bfloat16, 2 }, .{ "biases", .bfloat16, 2 } }) |part| {
        var key: [96]u8 = undefined;
        try putZeros(&weights, try std.fmt.bufPrint(&key, "model.layers.0.self_attn.o_proj.{s}", .{part[0]}), &.{ 128, part[2] }, part[1], s);
    }
    try putZeros(&weights, "model.layers.0.mlp.down_proj.weight", &.{ 128, 256 }, .bfloat16, s);

    const config = ModelConfig{ .model_type = "llama", .weight_prefix = "model", .num_hidden_layers = 1, .quant_bits = 4, .quant_group_size = 64, .trunk_quant = dec };
    var name_buf: [256]u8 = undefined;
    const loaded = try trunk_mod.initMoeLayers(testing.allocator, config, &weights, &name_buf, s);
    defer freeLoaded(loaded);
    const fa = loaded.moe_layers[0].attn.full;
    const dense = loaded.moe_layers[0].mlp.dense;
    try testing.expectEqual(@as(usize, 3), fa.qkv_stack.?.count);
    try testing.expectEqual(@as(usize, 2), dense.gate_up_stack.?.count);
    const counts = @import("../layer_weights.zig").TrunkCounts.of(loaded.moe_layers);
    try testing.expectEqual(@as(usize, 5), counts.banks);
    try testing.expectEqual(@as(usize, 2), counts.stacks);
    for (bases) |base| {
        var key: [96]u8 = undefined;
        try testing.expectEqual(@as(?mlx.mlx_array, null), weights.get(try std.fmt.bufPrint(&key, "model.layers.0.{s}.trellis", .{base})));
    }
    // The parts are views of the stack: the layer still serves a chunk wider than a stacked launch.
    try testing.expect(trunk_stq.isStq(fa.v_w));
    try testing.expectEqualSlices(c_int, &.{ 1, 8, 8, 48 }, mlx.getShape(fa.v_w));

    var cache = try KVCache.init(testing.allocator, 0);
    defer cache.deinit();
    var xfm = bareTransformer(s, cache);
    xfm.config.trunk_quant = dec;
    const x = try rand(rnd, &.{ 1, 3, 128 }, 4.0, s);
    defer _ = mlx.mlx_array_free(x);
    var qkv = (try qwen4_attn.stackedAttnProjections(&xfm, x, &fa)).?;
    defer qkv.deinit();
    const pair = (try xfm.stackedPair(x, dense.gate_up_stack)).?;
    defer for (pair) |a| {
        _ = mlx.mlx_array_free(a);
    };
    const xs = try qwen4ReadF32(testing.allocator, x, s);
    defer testing.allocator.free(xs);
    for ([_]mlx.mlx_array{ qkv.q, qkv.k, qkv.v, pair[0], pair[1] }, outs, twins) |got, out, twin| {
        const want = try arena.allocator().alloc(f32, 3 * out);
        @memset(want, 0);
        for (0..3) |r| for (0..128) |k| for (0..out) |j| {
            want[r * out + j] += xs[r * 128 + k] * twin[k * out + j];
        };
        const w = mlx.mlx_array_new_data(want.ptr, &[_]c_int{ 1, 3, @intCast(out) }, 3, .float32);
        defer _ = mlx.mlx_array_free(w);
        try testing.expect(try relRms(s, got, w) < STQ_PROJECTION_BAR);
    }
    // Wider than a stacked launch: nothing is made, and the caller projects each alone.
    const wide = try rand(rnd, &.{ 1, 20, 128 }, 4.0, s);
    defer _ = mlx.mlx_array_free(wide);
    try testing.expect((try qwen4_attn.stackedAttnProjections(&xfm, wide, &fa)) == null);
}

test "trunk STQ: a full-attention layer on trellis projections tracks its dense twin at prefill, decode and verify widths" {
    try attnTwinCase(false);
    try attnTwinCase(true);
}

fn attnTwinCase(stacked: bool) !void {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    var cache = try KVCache.init(testing.allocator, 0);
    defer cache.deinit();
    cache.bound(test_request_end);
    var xfm = bareTransformer(s, cache);
    const dec = expert_exl3.Decode.tabled(.spec1, .w15);
    const hidden: usize = 128;
    xfm.config.trunk_quant = dec;
    xfm.config.hidden_size = hidden;
    xfm.config.num_attention_heads = 2;
    xfm.config.num_key_value_heads = 1;
    xfm.config.head_dim = 128;
    xfm.config.query_pre_attn_scalar = 128;
    xfm.config.partial_rotary_factor = 0.25;
    xfm.config.attn_output_gate = true;
    xfm.config.rms_norm_eps = 1e-6;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var prng = std.Random.DefaultPrng.init(0x7a16);
    const rnd = prng.random();
    // q carries the output gate: 2 heads x 128 x 2.
    const dims = [4][2]usize{ .{ hidden, 512 }, .{ hidden, 128 }, .{ hidden, 128 }, .{ 256, hidden } };
    var stq: [4]trunk_stq.Triple = undefined;
    var twin: [4]trunk_stq.Triple = undefined;
    var held: std.ArrayList(mlx.mlx_array) = .empty;
    defer {
        for (held.items) |a| _ = mlx.mlx_array_free(a);
        held.deinit(testing.allocator);
    }
    for (dims, &stq, &twin) |d, *q, *w| {
        const bank = try trunk_stq.TestBank.init(arena.allocator(), rnd, d[0], d[1], 48);
        q.* = try bank.triple(s);
        try held.appendSlice(testing.allocator, &.{ q.w, q.s, q.b });
        w.* = try bank.twin(arena.allocator(), dec, s);
    }
    defer for (twin) |t| free(t);
    const stack = if (stacked) (try trunk_stq.fuse(&.{ &stq[0], &stq[1], &stq[2] }, &held, testing.allocator, s)).? else null;
    const q_norm = try rand(rnd, &.{128}, 2.0, s);
    defer _ = mlx.mlx_array_free(q_norm);
    const k_norm = try rand(rnd, &.{128}, 2.0, s);
    defer _ = mlx.mlx_array_free(k_norm);
    const none: mlx.mlx_array = .{ .ctx = null };
    var fa_stq = FullAttnWeights{
        .q_w = stq[0].w, .q_s = stq[0].s, .q_b = stq[0].b,
        .k_w = stq[1].w, .k_s = stq[1].s, .k_b = stq[1].b,
        .v_w = stq[2].w, .v_s = stq[2].s, .v_b = stq[2].b,
        .o_w = stq[3].w, .o_s = stq[3].s, .o_b = stq[3].b,
        .q_norm = q_norm, .k_norm = k_norm, .qkv_stack = stack,
    };
    var fa_twin = FullAttnWeights{
        .q_w = twin[0].w, .q_s = none, .q_b = none,
        .k_w = twin[1].w, .k_s = none, .k_b = none,
        .v_w = twin[2].w, .v_s = none, .v_b = none,
        .o_w = twin[3].w, .o_s = none, .o_b = none,
        .q_norm = q_norm, .k_norm = k_norm,
    };
    try bindLinears(&fa_stq, &xfm.config);
    try bindLinears(&fa_twin, &xfm.config);
    const slots = [2]*Qwen4TestSlot{ try Qwen4TestSlot.init(testing.allocator, 1), try Qwen4TestSlot.init(testing.allocator, 1) };
    defer for (slots) |sl| sl.deinit(testing.allocator);
    // A prefill chunk past the stacked launch (which seeds the KV cache under INT8 NAX), a verify block, then single decode ticks.
    var offset: c_int = 0;
    const prefill_bar = if (sushi_exl3.kernels.int8PrefillActive()) STQ_PROJECTION_PREFILL_BAR else STQ_PROJECTION_BAR;
    for ([_]c_int{ 12, 4, 1, 1 }) |seq| {
        const x = try rand(rnd, &.{ 1, seq, @intCast(hidden) }, 2.0, s);
        defer _ = mlx.mlx_array_free(x);
        var outs: [2]mlx.mlx_array = undefined;
        for (slots) |sl| sl.bindPass(@intCast(seq));
        for ([_]*const FullAttnWeights{ &fa_stq, &fa_twin }, slots, &outs) |fa, sl, *o| {
            o.* = try qwen4_attn.qwen4AttnWith(&xfm, &sl.ctx, x, fa, &sl.entries[0], 0, offset, 0, 1, seq, seq > 1);
        }
        defer for (outs) |o| {
            _ = mlx.mlx_array_free(o);
        };
        const rms = try relRms(s, outs[0], outs[1]);
        errdefer std.debug.print("attnTwin stacked={} seq={d}: relRms={d:.6}\n", .{ stacked, seq, rms });
        try testing.expect(rms < prefill_bar);
        offset += seq;
        for (slots) |sl| sl.cache.step = @intCast(offset);
    }
}

/// `a` widened to f32, which keeps every bf16 bit.
fn asF32(a: mlx.mlx_array, s: mlx.mlx_stream) !mlx.mlx_array {
    var out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_astype(&out, a, .float32, s));
    return out;
}

fn withGdnProjections(base: *const trunk_mod.LinearAttnWeights, qkv: trunk_stq.Triple, z: trunk_stq.Triple, out: trunk_stq.Triple) trunk_mod.LinearAttnWeights {
    var la = base.*;
    la.qkv_w = qkv.w;
    la.qkv_s = qkv.s;
    la.qkv_b = qkv.b;
    la.z_w = z.w;
    la.z_s = z.s;
    la.z_b = z.b;
    la.out_w = out.w;
    la.out_s = out.s;
    la.out_b = out.b;
    return la;
}

test "trunk STQ: a GDN layer on trellis qkv, z and out projections tracks its dense twin at decode, verify and prefill widths" {
    try gdnTwinCase(false);
    try gdnTwinCase(true);
}

fn gdnTwinCase(stacked: bool) !void {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    var cache = try KVCache.init(testing.allocator, 0);
    defer cache.deinit();
    cache.bound(test_request_end);
    var xfm = bareTransformer(s, cache);
    defer inline for (.{ &qwen4_state.of(&xfm).gdn_q_scale, &qwen4_state.of(&xfm).gdn_k_scale, &qwen4_state.of(&xfm).gdn_eps }) |p| {
        if (p.*) |arr| _ = mlx.mlx_array_free(arr);
    };
    const dec = expert_exl3.Decode.tabled(.spec1, .w15);
    const hk: c_int = 16;
    const hv: c_int = 48;
    const hidden: c_int = 128;
    const c_dim: c_int = 2 * hk * 128 + hv * 128;
    xfm.config.trunk_quant = dec;
    xfm.config.linear_num_key_heads = @intCast(hk);
    xfm.config.linear_num_value_heads = @intCast(hv);
    xfm.config.linear_key_head_dim = 128;
    xfm.config.linear_value_head_dim = 128;
    xfm.config.linear_conv_kernel_dim = 4;
    xfm.config.rms_norm_eps = 1e-6;
    xfm.config.kda_sigmoid_out_gate = true;
    xfm.config.gdn_state_f32 = true;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var prng = std.Random.DefaultPrng.init(0x6d5e2);
    const rnd = prng.random();
    const banks = [3]trunk_stq.TestBank{
        try trunk_stq.TestBank.init(arena.allocator(), rnd, @intCast(hidden), @intCast(c_dim), 48),
        try trunk_stq.TestBank.init(arena.allocator(), rnd, @intCast(hidden), @intCast(hv * 128), 48),
        try trunk_stq.TestBank.init(arena.allocator(), rnd, @intCast(hv * 128), @intCast(hidden), 48),
    };
    var stq: [3]trunk_stq.Triple = undefined;
    var twin: [3]trunk_stq.Triple = undefined;
    var held: std.ArrayList(mlx.mlx_array) = .empty;
    defer {
        for (held.items) |a| _ = mlx.mlx_array_free(a);
        held.deinit(testing.allocator);
    }
    for (banks, &stq, &twin) |b, *q, *w| {
        q.* = try b.triple(s);
        try held.appendSlice(testing.allocator, &.{ q.w, q.s, q.b });
        w.* = try b.twin(arena.allocator(), dec, s);
    }
    defer for (twin) |t| free(t);
    const stack = if (stacked) (try trunk_stq.fuse(&.{ &stq[0], &stq[1] }, &held, testing.allocator, s)).? else null;
    const none: mlx.mlx_array = .{ .ctx = null };
    const base = trunk_mod.LinearAttnWeights{
        .qkv_w = none, .qkv_s = none, .qkv_b = none,
        .z_w = none, .z_s = none, .z_b = none,
        .a_w = try rand(rnd, &.{ hidden, hv }, 2.0, s),
        .a_s = none,
        .a_b = none,
        .b_w = try rand(rnd, &.{ hidden, hv }, 2.0, s),
        .b_s = none,
        .b_b = none,
        .conv1d_w = try rand(rnd, &.{ c_dim, 4, 1 }, 1.0, s),
        .A_log = try rand(rnd, &.{hv}, 2.0, s),
        .dt_bias = try rand(rnd, &.{hv}, 2.0, s),
        .norm_w = try rand(rnd, &.{128}, 2.0, s),
        .out_w = none, .out_s = none, .out_b = none,
    };
    defer inline for (.{ base.a_w, base.b_w, base.conv1d_w, base.A_log, base.dt_bias, base.norm_w }) |arr| {
        _ = mlx.mlx_array_free(arr);
    };
    var la_stq = withGdnProjections(&base, stq[0], stq[1], stq[2]);
    la_stq.qkvz_stack = stack;
    var la_twin = withGdnProjections(&base, twin[0], twin[1], twin[2]);
    try bindLinears(&la_stq, &xfm.config);
    try bindLinears(&la_twin, &xfm.config);
    const conv0 = try rand(rnd, &.{ 1, 3, c_dim }, 4.0, s);
    defer _ = mlx.mlx_array_free(conv0);
    const state_bf = try rand(rnd, &.{ 1, hv, 128, 128 }, 1.0, s);
    defer _ = mlx.mlx_array_free(state_bf);
    const state0 = try asF32(state_bf, s);
    defer _ = mlx.mlx_array_free(state0);
    for ([_]c_int{ 1, 5, 20 }) |seq| {
        var entries: [2]trunk_mod.SSMCacheEntry = undefined;
        for (&entries) |*e| {
            e.* = .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = true };
            try mlx.check(mlx.mlx_array_set(&e.conv_state, conv0));
            try mlx.check(mlx.mlx_array_set(&e.ssm_state, state0));
        }
        defer for (&entries) |*e| {
            _ = mlx.mlx_array_free(e.conv_state);
            _ = mlx.mlx_array_free(e.ssm_state);
        };
        const x = try rand(rnd, &.{ 1, seq, hidden }, 2.0, s);
        defer _ = mlx.mlx_array_free(x);
        const got = try qwen4_gdn.gatedDeltaNetProjected(&xfm, x, &la_stq, &entries[0], 0, 1, seq, seq > 1, null, false);
        defer _ = mlx.mlx_array_free(got);
        const want = try qwen4_gdn.gatedDeltaNetProjected(&xfm, x, &la_twin, &entries[1], 0, 1, seq, seq > 1, null, false);
        defer _ = mlx.mlx_array_free(want);
        const rms = try relRms(s, got, want);
        errdefer std.debug.print("gdnTwin stacked={} seq={d}: relRms={d:.6}\n", .{ stacked, seq, rms });
        try testing.expect(rms < barForRows(seq));
    }
}

test "trunk: a scales key resolved with an input-width hint keeps those parameters for an unhinted ask" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    var cache = try KVCache.init(testing.allocator, 0);
    defer cache.deinit();
    var xfm = bareTransformer(s, cache);
    xfm.config.quant_bits = 4;
    xfm.config.quant_group_size = 64;
    xfm.config.quant_mode = .affine;
    const cell = try testing.allocator.create(layer_weights.BitsCache);
    defer testing.allocator.destroy(cell);
    cell.* = .{};
    xfm.cells.bits_cache = cell;
    var prng = std.Random.DefaultPrng.init(0x7a21);
    const dense = try rand(prng.random(), &.{ 64, 256 }, 1.0, s);
    defer _ = mlx.mlx_array_free(dense);
    var parts = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(parts);
    // 8-bit, group 32 beside a 4-bit, group 64 model.
    try mlx.check(mlx.mlx_quantize(&parts, dense, .{ .value = 32, .has_value = true }, .{ .value = 8, .has_value = true }, "affine", .{ .ctx = null }, s));
    var q: [3]mlx.mlx_array = undefined;
    for (&q, 0..) |*a, i| {
        a.* = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(a, parts, i));
    }
    defer for (q) |a| {
        _ = mlx.mlx_array_free(a);
    };
    const view: *const Trunk = &xfm;
    const hinted = try view.quantParamsHinted(q[0], q[1], 256);
    try testing.expectEqual(@as(u32, 8), hinted.bits);
    try testing.expectEqual(@as(u32, 32), hinted.group_size);
    // Without the cached entry the unhinted solve is another pair, which is wrong output on this tensor.
    const bare = try layer_weights.computeQuantParams(&xfm.config, q[0], q[1], null);
    try testing.expect(bare.bits != hinted.bits or bare.group_size != hinted.group_size);
    const again = try view.quantParamsFor(q[0], q[1]);
    try testing.expectEqual(hinted.bits, again.bits);
    try testing.expectEqual(hinted.group_size, again.group_size);
}

test "trunk: a dense head projects through the loaded view and a trunk without one leaves its fields alone" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    var cache = try KVCache.init(testing.allocator, 0);
    defer cache.deinit();
    var xfm = bareTransformer(s, cache);
    var prng = std.Random.DefaultPrng.init(0x7a22);
    const rnd = prng.random();
    const head = try rand(rnd, &.{ 96, 64 }, 1.0, s);
    defer _ = mlx.mlx_array_free(head);
    xfm.head.w = head;
    xfm.head.s = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(xfm.head.s);
    const x = try rand(rnd, &.{ 2, 1, 64 }, 1.0, s);
    defer _ = mlx.mlx_array_free(x);
    const alone = try xfm.lmHeadProject(x, false);
    defer _ = mlx.mlx_array_free(alone);
    try testing.expect(xfm.head.wt.ctx == null);
    xfm.head.wt = try mlx_util.transposeBf16Weight(head, s);
    defer _ = mlx.mlx_array_free(xfm.head.wt);
    const view = xfm.head.wt;
    const viewed = try xfm.lmHeadProject(x, false);
    defer _ = mlx.mlx_array_free(viewed);
    try testing.expectEqual(view.ctx, xfm.head.wt.ctx);
    try testing.expect(try relRms(s, viewed, alone) < 1e-6);
}

test "trunk: loading and unloading a second trunk leaves the first's cached constants usable" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    var cache_a = try KVCache.init(testing.allocator, 0);
    defer cache_a.deinit();
    var cache_b = try KVCache.init(testing.allocator, 0);
    defer cache_b.deinit();
    var a = bareTransformer(s, cache_a);
    var b = bareTransformer(s, cache_b);
    a.scalars = .{ .one = try mlx_util.bf16Scalar(1.0, s) };
    defer _ = mlx.mlx_array_free(a.scalars.one);
    b.scalars = .{ .one = try mlx_util.bf16Scalar(1.0, s) };
    defer _ = mlx.mlx_array_free(b.scalars.one);
    try a.attachCells();
    defer a.releaseCells();
    try b.attachCells();

    const before = try a.createSlidingWindowMask(6, 6, 3);
    defer _ = mlx.mlx_array_free(before);
    try testing.expect(a.cells.consts.?.mask_zero != null);
    const theirs = try b.createSlidingWindowMask(6, 6, 3);
    _ = mlx.mlx_array_free(theirs);
    b.releaseCells();

    const after = try a.createSlidingWindowMask(6, 6, 3);
    defer _ = mlx.mlx_array_free(after);
    var same = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(same);
    try mlx.check(mlx.mlx_array_equal(&same, before, after, false, s));
    var ok = false;
    try mlx.check(mlx.mlx_array_item_bool(&ok, same));
    try testing.expect(ok);
    // The scalar the first trunk cached is still a live array.
    var zero = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(zero);
    try mlx.check(mlx.mlx_astype(&zero, a.cells.consts.?.mask_zero.?, .float32, s));
    try mlx.check(mlx.mlx_array_eval(zero));
    try testing.expectEqual(@as(f32, 0), (mlx.mlx_array_data_float32(zero) orelse return error.Unreadable)[0]);
}

test "trunk STQ: a Qwen verify plans no more rows than the trellis trunk keeps at each row's decode bits; an affine trunk plans the full depth" {
    try mlx.requireGpu();
    const stq = ModelConfig{ .model_type = "qwen4_exp", .trunk_quant = expert_exl3.Decode.tabled(.spec1, .w15) };
    const exact_rows: u32 = @intCast(sushi_exl3.project_rows.exactRowsMax());
    const drafts = mtp_policy.mtpVerifyDraftsMax(&stq);
    try testing.expect(drafts + 1 <= exact_rows);
    try testing.expectEqual(@min(mtp_mod.MAX_DEPTH, exact_rows - 1), drafts);
    const affine = ModelConfig{ .model_type = "qwen4_exp" };
    try testing.expectEqual(@as(u32, mtp_mod.MAX_DEPTH), mtp_policy.mtpVerifyDraftsMax(&affine));
}

test "trunk STQ: Linear.applyJoinedTrellis routes Cooler 17..32 rows via projectRowsI8 while keeping <=16 exact and legacy MLX untouched" {
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(was);

    const dec = expert_exl3.Decode.tabled(.spec1, .w15);
    var cfg = ModelConfig{ .model_type = "qwen4_exp", .trunk_quant = dec };
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var prng = std.Random.DefaultPrng.init(0x9432_0108);
    const rnd = prng.random();
    const in_dim: usize = 256;
    const out_dim: usize = 384;
    const bank = try trunk_stq.TestBank.init(arena.allocator(), rnd, in_dim, out_dim, 64);

    // 1. Sushi Cooler stream: 16 stays bit-identical to apply(); 17/24/32 route through projectRowsI8 inside GemmScope.
    {
        const s = mlx.engine.stream();
        const scope = mlx.engine.enter(s);
        defer scope.end();
        const gs = try sushi_exl3.linear.GemmScope.begin();
        defer gs.end();
        const tr = try bank.triple(s);
        defer free(tr);
        const twin = try bank.twin(arena.allocator(), dec, s);
        defer free(twin);
        const lin = try Linear.bind(&cfg, tr.w, tr.s, tr.b);
        const lin_twin = try Linear.bind(&cfg, twin.w, twin.s, twin.b);
        const ctx: @import("../linear.zig").Ctx = .{ .s = s, .config = &cfg, .wide = true };

        for ([_]c_int{ 16, 17, 24, 32 }) |rows| {
            const x = try rand(rnd, &.{ 1, rows, @intCast(in_dim) }, 2.0, s);
            defer _ = mlx.mlx_array_free(x);
            const joined_was = sushi_exl3.trunk.joinedRows(true);
            defer _ = sushi_exl3.trunk.joinedRows(joined_was);
            const got = try lin.applyJoinedTrellis(ctx, x);
            defer _ = mlx.mlx_array_free(got);
            try testing.expectEqualSlices(c_int, &.{ 1, rows, @intCast(out_dim) }, mlx.getShape(got));

            const want = try lin_twin.apply(ctx, x);
            defer _ = mlx.mlx_array_free(want);
            const rms = try relRms(s, got, want);
            if (rows <= sushi_exl3.project_rows.ROWS_NAX_BF16_MAX) {
                const exact = try lin.apply(ctx, x);
                defer _ = mlx.mlx_array_free(exact);
                try testing.expect(try relRms(s, got, exact) == 0.0);
                try testing.expect(rms < STQ_PROJECTION_BAR);
            } else {
                try testing.expect(rms < STQ_PROJECTION_PREFILL_BAR);
                var x2 = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(x2);
                try mlx.check(mlx.mlx_reshape(&x2, x, &.{ rows, @intCast(in_dim) }, 2, s));
                const prev_dyn = sushi_exl3.trunk.joinedRows(false);
                defer _ = sushi_exl3.trunk.joinedRows(prev_dyn);
                try dec.requireTable();
                sushi_exl3.kernels.setDecodeParams(dec);
                const mode: sushi_exl3.project_rows.Mode = .{ .exact = true, .wide = true, .i8_row32 = true };
                if (sushi_exl3.project_rows.projectRowsI8Serves(x2, tr.w, tr.s, tr.b, mode)) {
                    const direct2 = try sushi_exl3.project_rows.projectRowsI8(s, x2, tr.w, tr.s, tr.b, null);
                    defer _ = mlx.mlx_array_free(direct2);
                    var direct = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(direct);
                    try mlx.check(mlx.mlx_reshape(&direct, direct2, &.{ 1, rows, @intCast(out_dim) }, 3, s));
                    try testing.expect(try relRms(s, got, direct) == 0.0);
                }
            }
        }
    }

    // 2. Legacy MLX stream: applyJoinedTrellis stays on exact apply() (never switches to Cooler INT8 path).
    {
        const s = mlx.gpuStream();
        const tr = try bank.triple(s);
        defer free(tr);
        const lin = try Linear.bind(&cfg, tr.w, tr.s, tr.b);
        const ctx: @import("../linear.zig").Ctx = .{ .s = s, .config = &cfg, .wide = true };
        const x = try rand(rnd, &.{ 1, 24, @intCast(in_dim) }, 2.0, s);
        defer _ = mlx.mlx_array_free(x);
        const got = try lin.applyJoinedTrellis(ctx, x);
        defer _ = mlx.mlx_array_free(got);
        const want = try lin.apply(ctx, x);
        defer _ = mlx.mlx_array_free(want);
        try testing.expect(try relRms(s, got, want) == 0.0);
    }
}

test "verify_moe: Cooler affine joined projections scale to 32 rows while legacy MLX stays capped at 16" {
    try mlx.requireGpu();
    const verify_moe = @import("../verify_moe.zig");
    verify_moe.shared().group_rows = 8;
    defer verify_moe.shared().group_rows = 1;
    if (!verify_moe.verifySharedHardware()) return error.SkipZigTest;
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(was);

    var prng = std.Random.DefaultPrng.init(0xAF32_0001);
    const rnd = prng.random();
    const k: c_int = 2560;
    const n: c_int = 640;

    // 1. Cooler stream: 24-row and 32-row decodeRowsProjection + 8x4=32 verifyJoinedProjection match solo qmatmulBits.
    {
        const s = mlx.engine.stream();
        const scope = mlx.engine.enter(s);
        defer scope.end();
        const w_bf = try rand(rnd, &.{ n, k }, 0.25, s);
        defer _ = mlx.mlx_array_free(w_bf);
        var triple = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(triple);
        try mlx.check(mlx.mlx_quantize(&triple, w_bf, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(8), "affine", .{}, s));
        var w = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(w);
        var sc = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sc);
        var bi = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(bi);
        try mlx.check(mlx.mlx_vector_array_get(&w, triple, 0));
        try mlx.check(mlx.mlx_vector_array_get(&sc, triple, 1));
        try mlx.check(mlx.mlx_vector_array_get(&bi, triple, 2));

        const widths32: [32]c_int = @splat(1);
        const x32 = try rand(rnd, &.{ 1, 32, k }, 1.0, s);
        defer _ = mlx.mlx_array_free(x32);
        const dec32 = (try verify_moe.decodeRowsProjection(s, x32, w, sc, bi, &widths32)) orelse return error.DecodeRows32Declined;
        defer _ = mlx.mlx_array_free(dec32);
        try testing.expectEqualSlices(c_int, &.{ 1, 32, n }, mlx.getShape(dec32));
        for ([_]c_int{ 0, 17, 31 }) |r| {
            var x_r = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(x_r);
            try mlx.check(mlx.mlx_slice(&x_r, x32, &.{ 0, r, 0 }, 3, &.{ 1, r + 1, k }, 3, &.{ 1, 1, 1 }, 3, s));
            const solo = try verify_moe.qmatmulBits(x_r, w, sc, bi, 8, 64, .affine, s);
            defer _ = mlx.mlx_array_free(solo);
            var got_r = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(got_r);
            try mlx.check(mlx.mlx_slice(&got_r, dec32, &.{ 0, r, 0 }, 3, &.{ 1, r + 1, n }, 3, &.{ 1, 1, 1 }, 3, s));
            try testing.expect(try test_support.qsaArraysAllEqual(solo, got_r, s));
        }

        const v_widths = [_]c_int{ 4, 4, 4, 4, 4, 4, 4, 4 };
        const ver32 = (try verify_moe.verifyJoinedProjection(s, x32, w, sc, bi, &v_widths, .shared)) orelse return error.VerifyJoined32Declined;
        defer _ = mlx.mlx_array_free(ver32);
        try testing.expect(try test_support.qsaArraysAllEqual(dec32, ver32, s));
    }

    // 2. Legacy MLX stream: >16 decode rows and >24 shared verify rows stay declined.
    {
        const s = mlx.gpuStream();
        const w_bf = try rand(rnd, &.{ n, k }, 0.25, s);
        defer _ = mlx.mlx_array_free(w_bf);
        var triple = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(triple);
        try mlx.check(mlx.mlx_quantize(&triple, w_bf, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(8), "affine", .{}, s));
        var w = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(w);
        var sc = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sc);
        var bi = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(bi);
        try mlx.check(mlx.mlx_vector_array_get(&w, triple, 0));
        try mlx.check(mlx.mlx_vector_array_get(&sc, triple, 1));
        try mlx.check(mlx.mlx_vector_array_get(&bi, triple, 2));

        const widths24: [24]c_int = @splat(1);
        const x24 = try rand(rnd, &.{ 1, 24, k }, 1.0, s);
        defer _ = mlx.mlx_array_free(x24);
        try testing.expect((try verify_moe.decodeRowsProjection(s, x24, w, sc, bi, &widths24)) == null);
        const x32 = try rand(rnd, &.{ 1, 32, k }, 1.0, s);
        defer _ = mlx.mlx_array_free(x32);
        const v_widths = [_]c_int{ 4, 4, 4, 4, 4, 4, 4, 4 };
        try testing.expect((try verify_moe.verifyJoinedProjection(s, x32, w, sc, bi, &v_widths, .shared)) == null);
    }
}

/// A unit test's cache stands for one request whose end lies past every row the test writes: the +25% policy alone
/// sizes its grows (`KVCache.heldRows`).
const test_request_end: usize = 1 << 20;

test "Qwen fused QK256 and indexer Q retain 40 and 64 row configs across width changes" {
    const attn = @import("qwen4_attn_kernels.zig");
    const select = @import("qwen4_qsa_select.zig");
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(was);
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();
    var prng = std.Random.DefaultPrng.init(0x4064);
    const norm = try rand(prng.random(), &.{256}, 1, s);
    defer _ = mlx.mlx_array_free(norm);
    const eps = try mlx.newFloat(1e-6);
    defer _ = mlx.mlx_array_free(eps);
    const zeros: [65 * 64]f32 = @splat(0);
    for ([_]c_int{ 40, 64, 33, 48, 56, 32, 65 }) |seq| {
        const angles = try mlx.newData(&zeros, &.{seq * 64}, .float32);
        defer _ = mlx.mlx_array_free(angles);
        const q = try rand(prng.random(), &.{ 1, seq, 1, 256 }, 1, s);
        defer _ = mlx.mlx_array_free(q);
        const pair = (try attn.fusedQkNormRope256(s, q, q, norm, norm, angles, eps, 1, 1, seq, 64)) orelse return error.QkDeclined;
        defer _ = mlx.mlx_array_free(pair[0]);
        defer _ = mlx.mlx_array_free(pair[1]);
        try mlx.check(mlx.mlx_array_eval(pair[0]));
        try mlx.check(mlx.mlx_array_eval(pair[1]));
        var flat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(flat);
        try mlx.check(mlx.mlx_reshape(&flat, q, &.{ 1, seq, 256 }, 3, s));
        const idx = (try select.fusedIdxQNormRope(s, flat, norm, angles, eps, 1, seq, 256, 64)) orelse return error.IdxDeclined;
        defer _ = mlx.mlx_array_free(idx);
        try mlx.check(mlx.mlx_array_eval(idx));
    }
    for ([_]c_int{ 40, 64 }) |seq| {
        try testing.expect(attn.cachedQk256Config(.{ .hq = 1, .hk = 1, .seq = seq, .rd = 64, .dtype = .bfloat16 }));
        try testing.expect(select.cachedIdxQConfig(.{ .nh = 1, .seq = seq, .hd = 256, .rd = 64, .dtype = .bfloat16 }));
    }
    try testing.expect(!attn.cachedQk256Config(.{ .hq = 1, .hk = 1, .seq = 65, .rd = 64, .dtype = .bfloat16 }));
    try testing.expect(!select.cachedIdxQConfig(.{ .nh = 1, .seq = 65, .hd = 256, .rd = 64, .dtype = .bfloat16 }));
}
