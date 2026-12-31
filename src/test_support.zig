const trunk = @import("trunk.zig");
const std = @import("std");
const sushi_trellis = @import("sushi_trellis");
const expert_trellis = sushi_trellis.format;
const mlx = @import("tensor.zig");
const testing = std.testing;
const KVCacheSnapshot = trunk.KVCacheSnapshot;
const MoeMlpWeights = trunk.MoeMlpWeights;
const Trunk = trunk.Trunk;
const bindLinears = @import("layer_weights.zig").bindLinears;


/// Shallow handle clone of a `Weights` map (increments MLX array refcounts without copying buffers).
/// Used by tests that construct multiple `Trunk` / MTP loads from one loaded checkpoint while each load
/// drops its own consumed transformed sources. Caller must keep the returned `Weights` alive as long as
/// any `Trunk` or head borrowing handles from it.
pub fn cloneWeightHandles(allocator: std.mem.Allocator, src: *const @import("model_weights.zig").Weights) !@import("model_weights.zig").Weights {
    var out = @import("model_weights.zig").Weights.init(allocator);
    errdefer out.deinit();
    var it = src.map.iterator();
    while (it.next()) |entry| {
        var ref = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(ref);
        try mlx.check(mlx.mlx_array_set(&ref, entry.value_ptr.*));
        const key = try allocator.dupe(u8, entry.key_ptr.*);
        errdefer allocator.free(key);
        try out.map.put(key, ref);
    }
    return out;
}

/// The turn of a test that makes its own raw ops past a load's seal (a kernel, an input, forwards off the served path): the
/// pool stays open, so an ask is counted, not refused as it is a served request's (D64).
pub fn openTurn(h: ?@import("arch/handle.zig").Handle, config: *const @import("model.zig").ModelConfig) mlx.engine.Turn {
    const turn = @import("arch/handle.zig").turnFor(h, config);
    mlx.engine.gatePool(.open);
    return turn;
}

/// A test gives the engine back: `enabled` returns to `was`, and with it off the arrays the EXL3 module cached go: the
/// engine's side as a served process drops them at its last Cooler unload, MLX's so the next test finds MLX holding
/// nothing of this one's.
const tensor_helpers = @import("tensor_helpers_test.zig");
pub const restoreEngine = tensor_helpers.restoreEngine;

pub const TrellisMoeHarness = struct {
    xfm: Trunk,
    x: mlx.mlx_array,
    mw: MoeMlpWeights,
    owned: [10]mlx.mlx_array,

    pub const E: usize = 4;
    pub const dim: usize = 128;

    pub fn init(alloc: std.mem.Allocator, s: mlx.mlx_stream, rows: usize, seed: u64) !TrellisMoeHarness {
        return initDtype(alloc, s, rows, seed, .float16);
    }

    /// `act_dtype` is the dtype of x and of every dense weight; the EXL3 scale vectors stay f16.
    pub fn initDtype(alloc: std.mem.Allocator, s: mlx.mlx_stream, rows: usize, seed: u64, act_dtype: mlx.mlx_dtype) !TrellisMoeHarness {
        const exl3 = expert_trellis;
        const fixture = exl3.fixtures.k4;
        const header_len = std.mem.readInt(u64, fixture[0..8], .little);
        const header = fixture[8 .. 8 + header_len];
        const data = fixture[8 + header_len ..];
        const parsed = try std.json.parseFromSlice(std.json.Value, alloc, header, .{});
        defer parsed.deinit();
        const trellis_meta = parsed.value.object.get("trellis").?.object;
        const suh_meta = parsed.value.object.get("suh").?.object;
        const svh_meta = parsed.value.object.get("svh").?.object;
        const t0: usize = @intCast(trellis_meta.get("data_offsets").?.array.items[0].integer);
        const t1: usize = @intCast(trellis_meta.get("data_offsets").?.array.items[1].integer);
        const s0: usize = @intCast(suh_meta.get("data_offsets").?.array.items[0].integer);
        const s1: usize = @intCast(suh_meta.get("data_offsets").?.array.items[1].integer);
        const v0: usize = @intCast(svh_meta.get("data_offsets").?.array.items[0].integer);
        const v1: usize = @intCast(svh_meta.get("data_offsets").?.array.items[1].integer);
        const trellis_bits = std.mem.bytesAsSlice(u16, data[t0..t1]);
        const suh_bits = std.mem.bytesAsSlice(u16, data[s0..s1]);
        const svh_bits = std.mem.bytesAsSlice(u16, data[v0..v1]);
        const tile_n = 8 * 8 * 64;
        const stacked_t = try alloc.alloc(u16, E * tile_n);
        const stacked_suh = try alloc.alloc(u16, E * dim);
        const stacked_svh = try alloc.alloc(u16, E * dim);
        for (0..E) |e| {
            @memcpy(stacked_t[e * tile_n ..][0..tile_n], trellis_bits);
            @memcpy(stacked_suh[e * dim ..][0..dim], suh_bits);
            @memcpy(stacked_svh[e * dim ..][0..dim], svh_bits);
        }
        var prng = std.Random.DefaultPrng.init(seed);
        const rnd = prng.random();
        const xh = try alloc.alloc(u16, rows * dim);
        for (xh) |*v| v.* = exl3.f32ToF16Bits(rnd.float(f32) * 2 - 1);
        const rw = try alloc.alloc(u16, dim * E);
        for (rw) |*v| v.* = exl3.f32ToF16Bits(rnd.float(f32) * 0.05);
        const ident = try alloc.alloc(u16, dim * dim);
        @memset(ident, 0);
        for (0..dim) |i| ident[i * dim + i] = exl3.f32ToF16Bits(1.0);
        const gbits = try alloc.alloc(u16, dim);
        @memset(gbits, 0);
        const tr = mlx.mlx_array_new_data(stacked_t.ptr, &[_]c_int{ @intCast(E), 8, 8, 64 }, 4, .uint16);
        const suh = mlx.mlx_array_new_data(stacked_suh.ptr, &[_]c_int{ @intCast(E), @intCast(dim) }, 2, .float16);
        const svh = mlx.mlx_array_new_data(stacked_svh.ptr, &[_]c_int{ @intCast(E), @intCast(dim) }, 2, .float16);
        const router = mlx.mlx_array_new_data(rw.ptr, &[_]c_int{ @intCast(dim), @intCast(E) }, 2, .float16);
        const sh_gate = mlx.mlx_array_new_data(ident.ptr, &[_]c_int{ @intCast(dim), @intCast(dim) }, 2, .float16);
        const sh_up = mlx.mlx_array_new_data(ident.ptr, &[_]c_int{ @intCast(dim), @intCast(dim) }, 2, .float16);
        const sh_down = mlx.mlx_array_new_data(ident.ptr, &[_]c_int{ @intCast(dim), @intCast(dim) }, 2, .float16);
        const sh_eg = mlx.mlx_array_new_data(gbits.ptr, &[_]c_int{ @intCast(dim), 1 }, 2, .float16);
        const x = mlx.mlx_array_new_data(xh.ptr, &[_]c_int{ 1, @intCast(rows), @intCast(dim) }, 3, .float16);
        const one = mlx.mlx_array_new_float(1.0);
        const none = mlx.mlx_array{ .ctx = null };
        var h: TrellisMoeHarness = .{
            .xfm = undefined,
            .x = x,
            .owned = .{ tr, suh, svh, router, sh_gate, sh_up, sh_down, sh_eg, x, one },
            .mw = .{
                .router = .{ .dense = router },
                .switch_gate_w = tr,
                .switch_gate_s = suh,
                .switch_gate_b = svh,
                .switch_up_w = tr,
                .switch_up_s = suh,
                .switch_up_b = svh,
                .switch_down_w = tr,
                .switch_down_s = suh,
                .switch_down_b = svh,
                .shared_gate_w = sh_gate,
                .shared_gate_s = none,
                .shared_gate_b = none,
                .shared_up_w = sh_up,
                .shared_up_s = none,
                .shared_up_b = none,
                .shared_down_w = sh_down,
                .shared_down_s = none,
                .shared_down_b = none,
                .shared_expert_gate = .{ .dense = sh_eg },
            },
        };
        h.xfm.s = s;
        h.xfm.config = .{
            .expert_layout = .trellis_k4,
            .num_experts = @intCast(E),
            .num_experts_per_tok = @intCast(E),
            .hidden_size = @intCast(dim),
            .moe_intermediate_size = @intCast(dim),
            .quant_bits = 0,
            .quant_group_size = 64,
            .quant_mode = .affine,
            .hidden_act = .silu,
        };
        h.xfm.scalars = .{ .one = one };
        h.xfm.cells = .{};
        h.xfm.spec = .{};
        if (act_dtype != .float16) {
            const dense = [_]*mlx.mlx_array{ &h.owned[3], &h.owned[4], &h.owned[5], &h.owned[6], &h.owned[7], &h.owned[8] };
            for (dense) |slot| {
                var cast = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_astype(&cast, slot.*, act_dtype, s));
                _ = mlx.mlx_array_free(slot.*);
                slot.* = cast;
            }
            h.x = h.owned[8];
            h.mw.router = .{ .dense = h.owned[3] };
            h.mw.shared_gate_w = h.owned[4];
            h.mw.shared_up_w = h.owned[5];
            h.mw.shared_down_w = h.owned[6];
            h.mw.shared_expert_gate = .{ .dense = h.owned[7] };
        }
        try bindLinears(&h.mw, &h.xfm.config);
        for (h.owned) |a| try mlx.check(mlx.mlx_array_eval(a));
        return h;
    }

    pub fn deinit(self: *TrellisMoeHarness) void {
        for (self.owned) |a| _ = mlx.mlx_array_free(a);
    }
};

/// A hand-built Trunk with its config and arch state defined, which every arch dispatch reads; every other field is
/// undefined, so a test sets what its code path reads. `arch_handle.fixtureHandle` stamps the arch.
pub fn testTrunk(model_type: []const u8) Trunk {
    const arch_meta = @import("arch/meta.zig");
    var xfm: Trunk = undefined;
    xfm.arch = arch_meta.ofModelType(model_type) orelse std.meta.tags(arch_meta.Tag)[0];
    xfm.config = .{ .model_type = model_type };
    xfm.arch_state = .{};
    xfm.expert_stream = null;
    return xfm;
}

/// A streaming engine that holds nothing but its cache bias.
pub fn testBiasedEngine(delta: f32) @import("expert_stream_types.zig").Engine {
    return .{
        .allocator = std.testing.allocator,
        .geometry = .{ .layers = 1, .experts = 8, .hidden = 64, .intermediate = 64 },
        .plan = .{ .resident = false, .cache_bytes = 1, .expert_bytes = 1, .slots_per_layer = 1, .workspace_bytes = 0, .bounce_bytes = 0, .layer_bytes = 0, .prefill_peak_bytes = 0 },
        .store = undefined,
        .layers = &.{},
        .s = .{ .ctx = null },
        .forward_clock = undefined,
        .cache_bias = delta,
    };
}

pub const testKVWide = tensor_helpers.testKVWide;
pub const qkvIdentityArray = tensor_helpers.qkvIdentityArray;
pub const qkvExpectBitsEqual = tensor_helpers.qkvExpectBitsEqual;
pub const testReadF32 = tensor_helpers.testReadF32;
pub const routerRefRow = tensor_helpers.routerRefRow;

pub fn snapshotsBitEqual(a: *const KVCacheSnapshot, b: *const KVCacheSnapshot, s: mlx.mlx_stream) !bool {
    if (a.step != b.step or a.entries.len != b.entries.len) return false;
    for (a.entries, b.entries) |*x, *y| {
        if (x.initialized != y.initialized or x.ringed != y.ringed) return false;
        if (!x.initialized) continue;
        if (x.base != y.base or x.offset != y.offset) return false;
        const pairs = [_][2]mlx.mlx_array{
            .{ x.keys.array, y.keys.array },                   .{ x.values.array, y.values.array },
            .{ x.keys_scales.array, y.keys_scales.array },     .{ x.keys_biases.array, y.keys_biases.array },
            .{ x.values_scales.array, y.values_scales.array }, .{ x.values_biases.array, y.values_biases.array },
        };
        for (pairs) |p| {
            if ((p[0].ctx == null) != (p[1].ctx == null)) return false;
            if (p[0].ctx == null) continue;
            var eq = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(eq);
            try mlx.check(mlx.mlx_array_equal(&eq, p[0], p[1], false, s));
            try mlx.check(mlx.mlx_array_eval(eq));
            var same = false;
            try mlx.check(mlx.mlx_array_item_bool(&same, eq));
            if (!same) return false;
        }
    }
    return true;
}

pub const bf16Trunc = tensor_helpers.bf16Trunc;
pub const evalToF32 = tensor_helpers.evalToF32;
pub const attn256Reference = tensor_helpers.attn256Reference;
pub const attn256RandBf16 = tensor_helpers.attn256RandBf16;
pub const testRandUniformBf16 = tensor_helpers.testRandUniformBf16;
pub const testRandWeightBf16 = tensor_helpers.testRandWeightBf16;
pub const attn256RandBf16Scaled = tensor_helpers.attn256RandBf16Scaled;
pub const attn256MaxAbs = tensor_helpers.attn256MaxAbs;
pub const attn256MaxDiff = tensor_helpers.attn256MaxDiff;
pub const qwen4ReadF32 = tensor_helpers.qwen4ReadF32;
pub const mlxSettledActiveBytes = tensor_helpers.mlxSettledActiveBytes;
pub const mlxPeakOver = tensor_helpers.mlxPeakOver;
pub const qsaArraysAllEqual = tensor_helpers.qsaArraysAllEqual;

/// Every entry of `fixture` linked into `tmp`: a scratch pack a test can add a file to.
pub fn linkPack(tmp: *testing.TmpDir, fixture: []const u8) !void {
    return linkInto(tmp.dir, fixture, &.{});
}

/// Every entry of `fixture` but those named in `skip` linked into `dir`.
pub fn linkInto(dir: std.Io.Dir, fixture: []const u8, skip: []const []const u8) !void {
    const io = std.Io.Threaded.global_single_threaded.io();
    var src = try std.Io.Dir.openDirAbsolute(io, fixture, .{ .iterate = true });
    defer src.close(io);
    var it = src.iterate();
    next: while (try it.next(io)) |entry| {
        for (skip) |name| if (std.mem.eql(u8, name, entry.name)) continue :next;
        var target: [1024]u8 = undefined;
        try dir.symLink(io, try std.fmt.bufPrint(&target, "{s}/{s}", .{ fixture, entry.name }), entry.name, .{});
    }
}

/// A scratch pack: `fixture` linked in, plus an `expert_usage.json` of `layers` rows that counts every fourth expert
/// most used, so a drop of up to three quarters keeps experts spread over every rate group. The caller frees the path.
pub fn usagePack(tmp: *testing.TmpDir, fixture: []const u8, layers: usize, experts: usize, top_k: usize) ![:0]u8 {
    const io = std.Io.Threaded.global_single_threaded.io();
    try linkPack(tmp, fixture);
    var json: std.ArrayList(u8) = .empty;
    defer json.deinit(testing.allocator);
    var buf: [96]u8 = undefined;
    try json.appendSlice(testing.allocator, try std.fmt.bufPrint(&buf, "{{\"version\":1,\"source\":\"unit\",\"tokens\":1,\"top_k\":{d},\"layers\":[", .{top_k}));
    for (0..layers) |li| {
        try json.appendSlice(testing.allocator, if (li == 0) "[" else ",[");
        for (0..experts) |e| {
            try json.appendSlice(testing.allocator, try std.fmt.bufPrint(&buf, "{s}{d}", .{ if (e == 0) "" else ",", if (e % 4 == 0) 100 + e else 1 }));
        }
        try json.appendSlice(testing.allocator, "]");
    }
    try json.appendSlice(testing.allocator, "]}");
    try tmp.dir.writeFile(io, .{ .sub_path = @import("expert_usage.zig").file_name, .data = json.items });
    return tmp.dir.realPathFileAlloc(io, ".", testing.allocator);
}

pub const seedMlxPool = tensor_helpers.seedMlxPool;
