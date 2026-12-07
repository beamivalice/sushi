const trunk = @import("trunk.zig");
const std = @import("std");
const sushi_exl3 = @import("sushi_exl3");
const expert_exl3 = sushi_exl3.format;
const mlx = @import("mlx.zig");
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
pub fn restoreEngine(was: bool) void {
    mlx.engine.enabled = was;
    if (!was) {
        sushi_exl3.dropHostArrays(0);
        if (!mlx.engine.holding()) sushi_exl3.dropHostArrays(1);
    }
}

pub const Exl3MoeHarness = struct {
    xfm: Trunk,
    x: mlx.mlx_array,
    mw: MoeMlpWeights,
    owned: [10]mlx.mlx_array,

    pub const E: usize = 4;
    pub const dim: usize = 128;

    pub fn init(alloc: std.mem.Allocator, s: mlx.mlx_stream, rows: usize, seed: u64) !Exl3MoeHarness {
        return initDtype(alloc, s, rows, seed, .float16);
    }

    /// `act_dtype` is the dtype of x and of every dense weight; the EXL3 scale vectors stay f16.
    pub fn initDtype(alloc: std.mem.Allocator, s: mlx.mlx_stream, rows: usize, seed: u64, act_dtype: mlx.mlx_dtype) !Exl3MoeHarness {
        const exl3 = expert_exl3;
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
        var h: Exl3MoeHarness = .{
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
            .expert_layout = .exl3_k4,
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
        h.xfm.closures = .{};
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

    pub fn deinit(self: *Exl3MoeHarness) void {
        for (self.owned) |a| _ = mlx.mlx_array_free(a);
    }
};

/// A hand-built Trunk with its config and arch state defined, which every arch dispatch reads; every other field is
/// undefined, so a test sets what its code path reads. `arch_handle.fixtureHandle` stamps the arch.
pub fn testTrunk(model_type: []const u8) Trunk {
    const arch_registry = @import("arch/registry.zig");
    var xfm: Trunk = undefined;
    xfm.arch = arch_registry.ofModelType(model_type) orelse arch_registry.default orelse std.meta.tags(arch_registry.Tag)[0];
    xfm.config = .{ .model_type = model_type };
    xfm.arch_state = .{};
    return xfm;
}

pub fn testKVWide(seq_len: usize, head_dim: c_int, s: mlx.mlx_stream) mlx.mlx_array {
    const sl: c_int = @intCast(seq_len);
    const shape = [_]c_int{ 1, 2, sl, head_dim };
    var arr = mlx.mlx_array_new();
    _ = mlx.mlx_zeros(&arr, &shape, 4, .float32, s);
    return arr;
}

pub fn qkvIdentityArray(s: mlx.mlx_stream, heads: c_int, rows: c_int, dim: c_int, seed: f32, dtype: mlx.mlx_dtype) !mlx.mlx_array {
    const buf = try testing.allocator.alloc(f32, @intCast(heads * rows * dim));
    defer testing.allocator.free(buf);
    for (buf, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i)) * 0.173 + seed) * 1.7;
    const raw = mlx.mlx_array_new_data(buf.ptr, &[_]c_int{ 1, heads, rows, dim }, 4, .float32);
    defer _ = mlx.mlx_array_free(raw);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_astype(&out, raw, dtype, s));
    return out;
}

pub fn qkvExpectBitsEqual(s: mlx.mlx_stream, a: mlx.mlx_array, b: mlx.mlx_array) !void {
    try testing.expectEqual(mlx.mlx_array_dtype(a), mlx.mlx_array_dtype(b));
    try testing.expectEqualSlices(c_int, mlx.getShape(a), mlx.getShape(b));
    var ac = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ac);
    var bc = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(bc);
    try mlx.check(mlx.mlx_contiguous(&ac, a, false, s));
    try mlx.check(mlx.mlx_contiguous(&bc, b, false, s));
    const ah = try qwen4ReadF32(testing.allocator, ac, s);
    defer testing.allocator.free(ah);
    const bh = try qwen4ReadF32(testing.allocator, bc, s);
    defer testing.allocator.free(bh);
    try testing.expectEqual(ah.len, bh.len);
    for (ah, bh, 0..) |x, y, i| {
        try testing.expect(std.math.isFinite(x) and std.math.isFinite(y));
        if (@as(u32, @bitCast(x)) != @as(u32, @bitCast(y))) {
            std.debug.print("kv8 row differs at {d}: {d} vs {d}\n", .{ i, x, y });
            return error.RowNotBitIdentical;
        }
    }
}

/// Test helper: eval `arr`, flatten, and copy the first `out.len` f32 values to host.
pub fn testReadF32(arr: mlx.mlx_array, out: []f32, s: mlx.mlx_stream) !void {
    var f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(f);
    try mlx.check(mlx.mlx_astype(&f, arr, .float32, s));
    var flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(flat);
    const sh = [_]c_int{@intCast(out.len)};
    try mlx.check(mlx.mlx_reshape(&flat, f, &sh, 1, s));
    const ev = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ev);
    _ = mlx.mlx_vector_array_append_value(ev, flat);
    try mlx.check(mlx.mlx_eval(ev));
    const data = mlx.mlx_array_data_float32(flat) orelse return error.TestUnexpectedNullData;
    @memcpy(out, data[0..out.len]);
}

/// Host-side reference for one router row: exact top-K by key with the
/// LOWEST-INDEX tie-break, weights in f64. Returns the selected ids in
/// descending-key order, matching the kernel's emission order.
pub fn routerRefRow(keys: []const f64, k: usize, out_ids: []usize) void {
    var taken = std.testing.allocator.alloc(bool, keys.len) catch unreachable;
    defer std.testing.allocator.free(taken);
    @memset(taken, false);
    for (0..k) |r| {
        var best: f64 = -std.math.inf(f64);
        var bidx: usize = 0;
        var found = false;
        for (keys, 0..) |v, i| {
            if (taken[i]) continue;
            if (!found or v > best) {
                best = v;
                bidx = i;
                found = true;
            }
        }
        taken[bidx] = true;
        out_ids[r] = bidx;
    }
}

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

/// Truncate an f32 to a bf16-representable value (top 16 bits). Test inputs
/// pass through this so the f64 host reference and the bf16 kernels consume
/// IDENTICAL values — the only error left is kernel accumulation/rounding.
pub fn bf16Trunc(x: f32) f32 {
    const bits: u32 = @bitCast(x);
    return @bitCast(bits & 0xFFFF_0000);
}

/// Eval an mlx array as f32 and copy its data into a fresh slice.
pub fn evalToF32(al: std.mem.Allocator, arr: mlx.mlx_array, n: usize, s: mlx.mlx_stream) ![]f32 {
    var f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(f);
    try mlx.check(mlx.mlx_astype(&f, arr, .float32, s));
    try mlx.check(mlx.mlx_array_eval(f));
    const d = mlx.mlx_array_data_float32(f) orelse return error.InvalidDtype;
    const out = try al.alloc(f32, n);
    @memcpy(out, d[0..n]);
    return out;
}

/// Composed reference for the fused kernel tests: MLX's own SDPA (which takes
/// the composed matmul→softmax→matmul path at head_dim 256).
pub fn attn256Reference(
    q: mlx.mlx_array,
    k: mlx.mlx_array,
    v: mlx.mlx_array,
    scale: f32,
    mode: [*:0]const u8,
    mask: mlx.mlx_array,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    var ref = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(ref);
    const none = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&ref, q, k, v, scale, mode, if (mask.ctx != null) mask else none, .{ .ctx = null }, false, s));
    return ref;
}

pub fn attn256RandBf16(rnd: std.Random, shape: []const c_int, s: mlx.mlx_stream) !mlx.mlx_array {
    _ = s;
    var n: usize = 1;
    for (shape) |d| n *= @intCast(d);
    const bf_data = try std.testing.allocator.alloc(u16, n);
    defer std.testing.allocator.free(bf_data);
    if (n < 65536) {
        for (bf_data) |*v| {
            const f: f32 = rnd.float(f32) - 0.5;
            const bits: u32 = @bitCast(f);
            v.* = @truncate((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
        }
    } else {
        const Ctx = struct {
            seed: u64,
            out: []u16,
            fn run(self: *const @This()) void {
                var prng = std.Random.DefaultPrng.init(self.seed);
                const w_rnd = prng.random();
                for (self.out) |*v| {
                    const f: f32 = w_rnd.float(f32) - 0.5;
                    const bits: u32 = @bitCast(f);
                    v.* = @truncate((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
                }
            }
        };
        const max_workers: usize = @max(@min(std.Thread.getCpuCount() catch 8, 8), 1);
        const n_workers: usize = @min(max_workers, n);
        var ctxs: [8]Ctx = undefined;
        var threads: [8]std.Thread = undefined;
        var spawned: usize = 0;
        const chunk = n / n_workers;
        const rem = n % n_workers;
        var off: usize = 0;
        for (0..n_workers) |i| {
            const len = chunk + (if (i < rem) @as(usize, 1) else @as(usize, 0));
            ctxs[i] = .{ .seed = rnd.int(u64), .out = bf_data[off..off + len] };
            off += len;
            if (i + 1 == n_workers) {
                Ctx.run(&ctxs[i]);
                break;
            }
            threads[spawned] = std.Thread.spawn(.{}, Ctx.run, .{&ctxs[i]}) catch {
                Ctx.run(&ctxs[i]);
                continue;
            };
            spawned += 1;
        }
        for (threads[0..spawned]) |t| t.join();
    }
    return try mlx.newData(bf_data.ptr, shape, .bfloat16);
}

/// Uniform [lo, hi) drawn by MLX: a host fill of a vocab-sized weight in a
/// Debug test build dominated the whole suite's runtime.
pub fn testRandUniformBf16(rnd: std.Random, shape: []const c_int, lo: f32, hi: f32, s: mlx.mlx_stream) !mlx.mlx_array {
    var key = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(key);
    try mlx.check(mlx.mlx_random_key(&key, rnd.int(u64)));
    const lo_a = mlx.mlx_array_new_float(lo);
    defer _ = mlx.mlx_array_free(lo_a);
    const hi_a = mlx.mlx_array_new_float(hi);
    defer _ = mlx.mlx_array_free(hi_a);
    var u = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(u);
    try mlx.check(mlx.mlx_random_uniform(&u, lo_a, hi_a, shape.ptr, shape.len, .float32, key, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_astype(&out, u, .bfloat16, s));
    return out;
}

pub fn testRandWeightBf16(rnd: std.Random, shape: []const c_int, s: mlx.mlx_stream) !mlx.mlx_array {
    return testRandUniformBf16(rnd, shape, -0.5, 0.5, s);
}

pub fn attn256RandBf16Scaled(rnd: std.Random, shape: []const c_int, scale: f32, s: mlx.mlx_stream) !mlx.mlx_array {
    const unit = try attn256RandBf16(rnd, shape, s);
    defer _ = mlx.mlx_array_free(unit);
    const k = mlx.mlx_array_new_float(scale);
    defer _ = mlx.mlx_array_free(k);
    var wide = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wide);
    try mlx.check(mlx.mlx_multiply(&wide, unit, k, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_astype(&out, wide, .bfloat16, s));
    return out;
}

/// Largest |element| of an array: the scale a bf16 rounding bar is relative to.
pub fn attn256MaxAbs(a: mlx.mlx_array, s: mlx.mlx_stream) !f32 {
    var a_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(a_c);
    try mlx.check(mlx.mlx_contiguous(&a_c, a, false, s));
    var a32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(a32);
    try mlx.check(mlx.mlx_astype(&a32, a_c, .float32, s));
    try mlx.check(mlx.mlx_array_eval(a32));
    const ad = mlx.mlx_array_data_float32(a32) orelse return error.InvalidDtype;
    const n = mlx.mlx_array_size(a32);
    var m: f32 = 0;
    for (0..n) |i| m = @max(m, @abs(ad[i]));
    return m;
}

pub fn attn256MaxDiff(a: mlx.mlx_array, b: mlx.mlx_array, s: mlx.mlx_stream) !f32 {
    // Raw data-pointer reads below: force row-major first. The fused sdpa
    // kernels hand back a [B,L,H,D]-strided VIEW and astype keeps the strides.
    var a_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(a_c);
    var b_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(b_c);
    try mlx.check(mlx.mlx_contiguous(&a_c, a, false, s));
    try mlx.check(mlx.mlx_contiguous(&b_c, b, false, s));
    var a32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(a32);
    var b32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(b32);
    try mlx.check(mlx.mlx_astype(&a32, a_c, .float32, s));
    try mlx.check(mlx.mlx_astype(&b32, b_c, .float32, s));
    try mlx.check(mlx.mlx_array_eval(a32));
    try mlx.check(mlx.mlx_array_eval(b32));
    const ad = mlx.mlx_array_data_float32(a32) orelse return error.InvalidDtype;
    const bd = mlx.mlx_array_data_float32(b32) orelse return error.InvalidDtype;
    const n = mlx.mlx_array_size(a32);
    if (n != mlx.mlx_array_size(b32)) return error.ShapeMismatch;
    const V = @Vector(8, f32);
    var vmax: V = @splat(0);
    var i: usize = 0;
    while (i + 8 <= n) : (i += 8) {
        const va: V = ad[i..][0..8].*;
        const vb: V = bd[i..][0..8].*;
        vmax = @max(vmax, @abs(va - vb));
    }
    var max_diff: f32 = @reduce(.Max, vmax);
    while (i < n) : (i += 1) max_diff = @max(max_diff, @abs(ad[i] - bd[i]));
    return max_diff;
}

pub fn qwen4ReadF32(alloc: std.mem.Allocator, arr: mlx.mlx_array, s: mlx.mlx_stream) ![]f32 {
    const wide = if (mlx.engine.isStream(s)) mlx.engine.widePhase() else null;
    defer if (wide) |w| w.end();
    var f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(f);
    try mlx.check(mlx.mlx_astype(&f, arr, .float32, s));
    try mlx.check(mlx.mlx_array_eval(f));
    const n = mlx.mlx_array_size(f);
    const out = try alloc.alloc(f32, n);
    const src = mlx.mlx_array_data_float32(f) orelse return error.Unreadable;
    @memcpy(out, src[0..n]);
    return out;
}

/// Metal bytes held by LIVE arrays, with the allocator's free list flushed so
/// the number is a function of ownership alone.
pub fn mlxSettledActiveBytes(s: mlx.mlx_stream) usize {
    _ = mlx.mlx_synchronize(s);
    _ = mlx.mlx_clear_cache();
    var active: usize = 0;
    _ = mlx.mlx_get_active_memory(&active);
    return active;
}

/// MLX's active bytes at the peak of `work` past what it leaves live, with MLX's pool emptied before and after.
pub fn mlxPeakOver(s: mlx.mlx_stream, comptime Work: type, work: Work) !u64 {
    try mlx.check(mlx.mlx_synchronize(s));
    _ = mlx.mlx_clear_cache();
    _ = mlx.mlx_reset_peak_memory();
    try work.run();
    try mlx.check(mlx.mlx_synchronize(s));
    var peak: usize = 0;
    _ = mlx.mlx_get_peak_memory(&peak);
    _ = mlx.mlx_clear_cache();
    var live: usize = 0;
    _ = mlx.mlx_get_active_memory(&live);
    return peak -| live;
}

pub fn qsaArraysAllEqual(a: mlx.mlx_array, b: mlx.mlx_array, s: mlx.mlx_stream) !bool {
    var eq = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(eq);
    try mlx.check(mlx.mlx_equal(&eq, a, b, s));
    var all = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(all);
    try mlx.check(mlx.mlx_all(&all, eq, false, s));
    try mlx.check(mlx.mlx_array_eval(all));
    var out: bool = false;
    try mlx.check(mlx.mlx_array_item_bool(&out, all));
    return out;
}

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

/// Empties MLX's pool, then leaves `count` (at most 64) free buffers of `bytes` in it: the pool a long-running process
/// can hand an allocation (`mlx_pages`).
pub fn seedMlxPool(s: mlx.mlx_stream, bytes: c_int, count: usize) !void {
    _ = mlx.mlx_clear_cache();
    var held: [64]mlx.mlx_array = undefined;
    for (held[0..count]) |*h| {
        h.* = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_zeros(h, &[_]c_int{bytes}, 1, .uint8, s));
        try mlx.check(mlx.mlx_array_eval(h.*));
    }
    try mlx.check(mlx.mlx_synchronize(s));
    for (held[0..count]) |h| _ = mlx.mlx_array_free(h);
}
