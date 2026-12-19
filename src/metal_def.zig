//! A custom Metal kernel's definition, built into its MLX kernel on first use, and its launch on a stream. Shared by
//! every arch's fused kernels, so it is named by capability. The launch's outputs belong to the caller.
const std = @import("std");
const mlx = @import("mlx.zig");

pub const A = mlx.mlx_array;
pub const Tmpl = struct { name: [*:0]const u8, v: c_int };
pub const TDtype = struct { name: [*:0]const u8, dt: mlx.mlx_dtype };
/// `into`: an array the first output is written over in place (`mlx.kernelApplyInto`, the engine's stream only).
pub const OutSpec = struct { shape: []const c_int, dt: mlx.mlx_dtype, into: ?A = null };
pub const Grid = [3]usize;

pub const CFG_CACHE_CAP: usize = 8;

/// Compact inline LRU cache of `mlx_fast_metal_kernel_config` handles keyed by `(engine_enabled, grid, tg, outs, ints, dts)`
/// so `Config.last` stays warm across repeated launches instead of recreating/freeing a config on every dispatch.
pub const CfgCache = struct {
    const MAX_OUTS: usize = 12;
    const MAX_DIMS: usize = 32;
    pub const MAX_INTS: usize = 24;
    const MAX_DTS: usize = 8;
    const MAX_NAMES: usize = 256;

    const Slot = struct {
        cfg: mlx.mlx_fast_metal_kernel_config,
        engine_enabled: bool,
        grid: [3]c_int,
        tg: [3]c_int,
        n_out: u8,
        n_dims: u8,
        n_int: u8,
        n_dt: u8,
        names_len: u16,
        out_ndims: [MAX_OUTS]u8,
        out_dtypes: [MAX_OUTS]mlx.mlx_dtype,
        dims: [MAX_DIMS]c_int,
        int_vals: [MAX_INTS]c_int,
        dt_vals: [MAX_DTS]mlx.mlx_dtype,
        name_lens: [MAX_INTS + MAX_DTS]u8,
        names: [MAX_NAMES]u8,

        fn matches(self: *const Slot, engine_enabled: bool, outs: []const OutSpec, grid: [3]c_int, tg: [3]c_int, ints: []const Tmpl, dts: []const TDtype) bool {
            if (self.engine_enabled != engine_enabled) return false;
            if (!std.mem.eql(c_int, &self.grid, &grid) or !std.mem.eql(c_int, &self.tg, &tg)) return false;
            if (self.n_out != outs.len or self.n_int != ints.len or self.n_dt != dts.len) return false;

            var dim_off: usize = 0;
            for (outs, 0..) |o, i| {
                if (self.out_dtypes[i] != o.dt or self.out_ndims[i] != o.shape.len) return false;
                const next_off = dim_off + o.shape.len;
                if (!std.mem.eql(c_int, self.dims[dim_off..next_off], o.shape)) return false;
                dim_off = next_off;
            }
            if (dim_off != self.n_dims) return false;

            var name_off: usize = 0;
            for (ints, 0..) |t, i| {
                if (self.int_vals[i] != t.v) return false;
                const nm = std.mem.span(t.name);
                if (self.name_lens[i] != nm.len) return false;
                const next_off = name_off + nm.len;
                if (!std.mem.eql(u8, self.names[name_off..next_off], nm)) return false;
                name_off = next_off;
            }
            for (dts, 0..) |t, i| {
                if (self.dt_vals[i] != t.dt) return false;
                const nm = std.mem.span(t.name);
                if (self.name_lens[ints.len + i] != nm.len) return false;
                const next_off = name_off + nm.len;
                if (!std.mem.eql(u8, self.names[name_off..next_off], nm)) return false;
                name_off = next_off;
            }
            return name_off == self.names_len;
        }

        fn fill(self: *Slot, cfg: mlx.mlx_fast_metal_kernel_config, engine_enabled: bool, outs: []const OutSpec, grid: [3]c_int, tg: [3]c_int, ints: []const Tmpl, dts: []const TDtype) void {
            self.cfg = cfg;
            self.engine_enabled = engine_enabled;
            self.grid = grid;
            self.tg = tg;
            self.n_out = @intCast(outs.len);
            self.n_int = @intCast(ints.len);
            self.n_dt = @intCast(dts.len);

            var dim_off: usize = 0;
            for (outs, 0..) |o, i| {
                self.out_ndims[i] = @intCast(o.shape.len);
                self.out_dtypes[i] = o.dt;
                @memcpy(self.dims[dim_off .. dim_off + o.shape.len], o.shape);
                dim_off += o.shape.len;
            }
            self.n_dims = @intCast(dim_off);

            var name_off: usize = 0;
            for (ints, 0..) |t, i| {
                self.int_vals[i] = t.v;
                const nm = std.mem.span(t.name);
                self.name_lens[i] = @intCast(nm.len);
                @memcpy(self.names[name_off .. name_off + nm.len], nm);
                name_off += nm.len;
            }
            for (dts, 0..) |t, i| {
                self.dt_vals[i] = t.dt;
                const nm = std.mem.span(t.name);
                self.name_lens[ints.len + i] = @intCast(nm.len);
                @memcpy(self.names[name_off .. name_off + nm.len], nm);
                name_off += nm.len;
            }
            self.names_len = @intCast(name_off);
        }
    };

    pub const Acquired = struct {
        cfg: mlx.mlx_fast_metal_kernel_config,
        cached: bool,

        pub fn release(self: Acquired) void {
            if (!self.cached) _ = mlx.mlx_fast_metal_kernel_config_free(self.cfg);
        }
    };

    hashes: [CFG_CACHE_CAP]u64 = @splat(0),
    used: [CFG_CACHE_CAP]u64 = @splat(0),
    slots: [CFG_CACHE_CAP]Slot = undefined,
    len: u8 = 0,
    last: u8 = 0,
    tick: u64 = 0,
    builds: usize = 0,
    evictions: usize = 0,

    fn canCache(outs: []const OutSpec, ints: []const Tmpl, dts: []const TDtype) bool {
        if (outs.len > MAX_OUTS or ints.len > MAX_INTS or dts.len > MAX_DTS) return false;
        var dims: usize = 0;
        for (outs) |o| {
            if (o.shape.len > std.math.maxInt(u8)) return false;
            dims += o.shape.len;
            if (dims > MAX_DIMS) return false;
        }
        var names: usize = 0;
        for (ints) |t| {
            const l = std.mem.span(t.name).len;
            if (l > std.math.maxInt(u8)) return false;
            names += l;
            if (names > MAX_NAMES) return false;
        }
        for (dts) |t| {
            const l = std.mem.span(t.name).len;
            if (l > std.math.maxInt(u8)) return false;
            names += l;
            if (names > MAX_NAMES) return false;
        }
        return true;
    }

    fn hashKey(engine_enabled: bool, outs: []const OutSpec, grid: [3]c_int, tg: [3]c_int, ints: []const Tmpl, dts: []const TDtype) u64 {
        var h = std.hash.Wyhash.init(0x9e3779b97f4a7c15);
        const hdr = [_]u8{
            @intFromBool(engine_enabled),
            @intCast(outs.len),
            @intCast(ints.len),
            @intCast(dts.len),
        };
        h.update(&hdr);
        h.update(std.mem.asBytes(&grid));
        h.update(std.mem.asBytes(&tg));
        for (outs) |o| {
            const dt_int: c_int = @backingInt(o.dt);
            const nd: u8 = @intCast(o.shape.len);
            h.update(&.{nd});
            h.update(std.mem.asBytes(&dt_int));
            h.update(std.mem.sliceAsBytes(o.shape));
        }
        for (ints) |t| {
            const nm = std.mem.span(t.name);
            const nl: u8 = @intCast(nm.len);
            h.update(&.{nl});
            h.update(nm);
            h.update(std.mem.asBytes(&t.v));
        }
        for (dts) |t| {
            const nm = std.mem.span(t.name);
            const nl: u8 = @intCast(nm.len);
            const dt_int: c_int = @backingInt(t.dt);
            h.update(&.{nl});
            h.update(nm);
            h.update(std.mem.asBytes(&dt_int));
        }
        return h.final();
    }

    pub fn acquire(self: *CfgCache, outs: []const OutSpec, grid: Grid, tg: Grid, ints: []const Tmpl, dts: []const TDtype) !Acquired {
        const grid_i = [3]c_int{ ci(grid[0]), ci(grid[1]), ci(grid[2]) };
        const tg_i = [3]c_int{ ci(tg[0]), ci(tg[1]), ci(tg[2]) };
        if (!canCache(outs, ints, dts)) {
            return .{ .cfg = try buildConfig(outs, grid_i, tg_i, ints, dts), .cached = false };
        }
        const eng = mlx.engine.enabled;
        if (self.len > 0 and self.slots[self.last].matches(eng, outs, grid_i, tg_i, ints, dts)) {
            self.tick +%= 1;
            self.used[self.last] = self.tick;
            return .{ .cfg = self.slots[self.last].cfg, .cached = true };
        }
        const h = hashKey(eng, outs, grid_i, tg_i, ints, dts);
        for (self.hashes[0..self.len], 0..) |sh, i| {
            if (sh == h and self.slots[i].matches(eng, outs, grid_i, tg_i, ints, dts)) {
                self.last = @intCast(i);
                self.tick +%= 1;
                self.used[i] = self.tick;
                return .{ .cfg = self.slots[i].cfg, .cached = true };
            }
        }
        const cfg = try buildConfig(outs, grid_i, tg_i, ints, dts);
        const idx: usize = if (self.len < CFG_CACHE_CAP) blk: {
            const pos = self.len;
            self.len += 1;
            break :blk pos;
        } else blk: {
            var victim: usize = 0;
            for (1..CFG_CACHE_CAP) |i| {
                if (self.used[i] < self.used[victim]) victim = i;
            }
            _ = mlx.mlx_fast_metal_kernel_config_free(self.slots[victim].cfg);
            self.evictions += 1;
            break :blk victim;
        };
        self.slots[idx].fill(cfg, eng, outs, grid_i, tg_i, ints, dts);
        self.hashes[idx] = h;
        self.last = @intCast(idx);
        self.tick +%= 1;
        self.used[idx] = self.tick;
        self.builds += 1;
        return .{ .cfg = cfg, .cached = true };
    }

    pub fn deinit(self: *CfgCache) void {
        for (self.slots[0..self.len]) |s| _ = mlx.mlx_fast_metal_kernel_config_free(s.cfg);
        self.len = 0;
        self.last = 0;
        self.tick = 0;
        self.hashes = @splat(0);
        self.used = @splat(0);
    }
};

/// A kernel's source and signature; the pipeline is built on first use.
pub const Def = struct {
    name: [*:0]const u8,
    ins: []const [*:0]const u8,
    outs: []const [*:0]const u8,
    source: [:0]const u8,
    header: [:0]const u8 = "",
    built: ?mlx.mlx_fast_metal_kernel = null,
    cfgs: CfgCache = .{},

    /// Frees every cached config and the compiled kernel handle, if built.
    pub fn deinit(self: *Def) void {
        self.cfgs.deinit();
        if (self.built) |k| {
            _ = mlx.mlx_fast_metal_kernel_free(k);
            self.built = null;
        }
    }
};

fn ci(v: usize) c_int {
    return @intCast(v);
}

fn buildConfig(outs: []const OutSpec, grid: [3]c_int, tg: [3]c_int, ints: []const Tmpl, dts: []const TDtype) !mlx.mlx_fast_metal_kernel_config {
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    for (outs) |o| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, o.shape.ptr, o.shape.len, o.dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, grid[0], grid[1], grid[2]));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, tg[0], tg[1], tg[2]));
    for (ints) |t| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, t.name, t.v));
    for (dts) |t| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, t.name, t.dt));
    return cfg;
}

pub fn kernelNew(slot: *?mlx.mlx_fast_metal_kernel, name: [*:0]const u8, inputs: []const [*:0]const u8, outputs: []const [*:0]const u8, source: [:0]const u8, header: [:0]const u8) !mlx.mlx_fast_metal_kernel {
    if (slot.*) |k| return k;
    const iv = mlx.mlx_vector_string_new_data(inputs.ptr, inputs.len);
    defer _ = mlx.mlx_vector_string_free(iv);
    const ov = mlx.mlx_vector_string_new_data(outputs.ptr, outputs.len);
    defer _ = mlx.mlx_vector_string_free(ov);
    const k = mlx.mlx_fast_metal_kernel_new(name, iv, ov, source, header, true, false);
    if (k.ctx == null) return error.MetalKernelCompileFailed;
    slot.* = k;
    return k;
}

/// Applies `k` on `s`, or on the GPU stream when `s` is the CPU's (a Metal kernel runs on the GPU even inside an exact
/// CPU-stream test), and fills `outs` with arrays the caller frees; with `into`, the first output is written over it.
pub fn applyKernel(s: mlx.mlx_stream, k: mlx.mlx_fast_metal_kernel, inputs: []const A, cfg: mlx.mlx_fast_metal_kernel_config, outs: []A, into: ?A) !void {
    const iv = mlx.mlx_vector_array_new_data(inputs.ptr, inputs.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    if (into) |dst| {
        try mlx.check(mlx.kernelApplyInto(&ov, k, iv, cfg, s, dst) orelse {
            mlx.engine.setRefusal("metal_def.applyKernel: an `into` destination the kernel refused");
            return error.TensorUnsupported;
        });
    } else if (mlx.streamIsGpu(s)) {
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, k, iv, cfg, s));
    } else {
        const gpu = mlx.mlx_default_gpu_stream_new();
        defer _ = mlx.mlx_stream_free(gpu);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, k, iv, cfg, gpu));
    }
    for (outs, 0..) |*o, i| {
        var made = mlx.mlx_array_new();
        mlx.check(mlx.mlx_vector_array_get(&made, ov, i)) catch |e| {
            _ = mlx.mlx_array_free(made);
            for (outs[0..i]) |prev| _ = mlx.mlx_array_free(prev);
            return e;
        };
        o.* = made;
    }
}

/// Launches `def` on `s` with `outs`' shapes, the grid and threadgroup, and the template args; `result` gets arrays the
/// caller frees.
pub fn launch(s: mlx.mlx_stream, def: *Def, inputs: []const A, outs: []const OutSpec, grid: Grid, tg: Grid, ints: []const Tmpl, dts: []const TDtype, result: []A) !void {
    const k = try kernelNew(&def.built, def.name, def.ins, def.outs, def.source, def.header);
    const acq = try def.cfgs.acquire(outs, grid, tg, ints, dts);
    defer acq.release();
    try applyKernel(s, k, inputs, acq.cfg, result, outs[0].into);
}

/// Launches `def` on `s` writing its outputs directly into `dsts` (`mlx.kernelApplyInPlace`, the engine's stream only).
/// Returns false when `s` is not the engine's stream or any destination is not an engine tensor, so the caller can fall
/// back to fresh outputs.
pub fn launchInPlace(s: mlx.mlx_stream, def: *Def, inputs: []const A, outs: []const OutSpec, grid: Grid, tg: Grid, ints: []const Tmpl, dts: []const TDtype, dsts: []const A) !bool {
    if (!mlx.engine.isStream(s)) return false;
    for (dsts) |d| if (!mlx.engine.isOurs(d)) return false;
    const k = try kernelNew(&def.built, def.name, def.ins, def.outs, def.source, def.header);
    const acq = try def.cfgs.acquire(outs, grid, tg, ints, dts);
    defer acq.release();
    const iv = mlx.mlx_vector_array_new_data(inputs.ptr, inputs.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    try mlx.check(mlx.kernelApplyInPlace(k, iv, acq.cfg, s, dsts) orelse return false);
    return true;
}

/// Launches `def` on `s` whose last output is the engine's counter page (`mlx.kernelApplyCounted`, engine stream only).
pub fn launchCounted(s: mlx.mlx_stream, def: *Def, inputs: []const A, outs: []const OutSpec, grid: Grid, tg: Grid, ints: []const Tmpl, dts: []const TDtype, result: []A) !void {
    if (!mlx.engine.isStream(s)) {
        mlx.engine.setRefusal("metal_def.launchCounted: a counted launch on a stream that is not the engine's");
        return error.TensorUnsupported;
    }
    const k = try kernelNew(&def.built, def.name, def.ins, def.outs, def.source, def.header);
    const acq = try def.cfgs.acquire(outs, grid, tg, ints, dts);
    defer acq.release();
    const iv = mlx.mlx_vector_array_new_data(inputs.ptr, inputs.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.kernelApplyCounted(&ov, k, iv, acq.cfg, s) orelse {
        mlx.engine.setRefusal("metal_def.launchCounted: the counted kernel refused its counter page");
        return error.TensorUnsupported;
    });
    for (result, 0..) |*o, i| {
        var made = mlx.mlx_array_new();
        mlx.check(mlx.mlx_vector_array_get(&made, ov, i)) catch |e| {
            _ = mlx.mlx_array_free(made);
            for (result[0..i]) |prev| _ = mlx.mlx_array_free(prev);
            return e;
        };
        o.* = made;
    }
}

/// The fragment layout and the 16-row matrix-unit product the NAX kernels share.
pub const NAX_HEADER =
    \\#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
    \\inline short sushi_nax_r(ushort lane, int i) { const short qid = short(lane) >> 2; return ((qid & 4) | ((short(lane) >> 1) & 3)) + (i >> 2) * 8; }
    \\inline short sushi_nax_c(ushort lane, int i) { const short qid = short(lane) >> 2; return ((qid & 2) | (short(lane) & 1)) * 4 + (i & 3); }
    \\template <int N, int KK, typename AT, typename BT>
    \\inline void sushi_nax_mma(thread float* c, thread const AT* a, thread const BT* b) {
    \\  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(16, N, KK, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    \\  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    \\  auto ca = op.template get_left_input_cooperative_tensor<AT, BT, float>();
    \\  auto cb = op.template get_right_input_cooperative_tensor<AT, BT, float>();
    \\  auto cc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ca)>, metal::remove_addrspace_t<decltype(cb)>, float>();
    \\  #pragma clang loop unroll(full)
    \\  for (int i = 0; i < KK / 2; ++i) ca[i] = a[i];
    \\  #pragma clang loop unroll(full)
    \\  for (int i = 0; i < KK * N / 32; ++i) cb[i] = b[i];
    \\  #pragma clang loop unroll(full)
    \\  for (int i = 0; i < N / 2; ++i) cc[i] = c[i];
    \\  op.run(ca, cb, cc);
    \\  #pragma clang loop unroll(full)
    \\  for (int i = 0; i < N / 2; ++i) c[i] = cc[i];
    \\}
    \\
;

test "metal_def CfgCache: MRU hit, non-MRU promotion, and deinit resets last before re-acquire" {
    const t = std.testing;
    var cache: CfgCache = .{};
    defer cache.deinit();

    const s0 = [_]c_int{ 16, 64 };
    const s1 = [_]c_int{ 32, 64 };
    const s2 = [_]c_int{ 64, 64 };
    const o0 = [_]OutSpec{.{ .shape = &s0, .dt = .float32 }};
    const o1 = [_]OutSpec{.{ .shape = &s1, .dt = .float32 }};
    const o2 = [_]OutSpec{.{ .shape = &s2, .dt = .float32 }};
    const ints0 = [_]Tmpl{.{ .name = "K", .v = 1 }};
    const ints1 = [_]Tmpl{.{ .name = "K", .v = 2 }};
    const dts = [_]TDtype{.{ .name = "T", .dt = .bfloat16 }};

    // Populate two entries: last points at slot 1.
    const a0 = try cache.acquire(&o0, .{ 64, 1, 1 }, .{ 32, 1, 1 }, &ints0, &dts);
    try t.expect(a0.cached);
    try t.expectEqual(@as(u8, 0), cache.last);
    try t.expectEqual(@as(usize, 1), cache.builds);

    const a1 = try cache.acquire(&o1, .{ 64, 1, 1 }, .{ 32, 1, 1 }, &ints1, &dts);
    try t.expect(a1.cached);
    try t.expectEqual(@as(u8, 1), cache.last);
    try t.expectEqual(@as(usize, 2), cache.builds);

    // Repeat slot 1: MRU fast-path hit without rebuilding.
    const a1_hit = try cache.acquire(&o1, .{ 64, 1, 1 }, .{ 32, 1, 1 }, &ints1, &dts);
    try t.expectEqual(a1.cfg.ctx, a1_hit.cfg.ctx);
    try t.expectEqual(@as(u8, 1), cache.last);
    try t.expectEqual(@as(usize, 2), cache.builds);

    // Non-MRU hit on slot 0 promotes last back to 0 without rebuilding.
    const a0_hit = try cache.acquire(&o0, .{ 64, 1, 1 }, .{ 32, 1, 1 }, &ints0, &dts);
    try t.expectEqual(a0.cfg.ctx, a0_hit.cfg.ctx);
    try t.expectEqual(@as(u8, 0), cache.last);
    try t.expectEqual(@as(usize, 2), cache.builds);

    // Advance last to slot 2, then deinit: last must reset to 0 so re-acquire never reads an out-of-bounds slot.
    const a2 = try cache.acquire(&o2, .{ 64, 1, 1 }, .{ 32, 1, 1 }, &ints0, &dts);
    try t.expect(a2.cached);
    try t.expectEqual(@as(u8, 2), cache.last);

    cache.deinit();
    try t.expectEqual(@as(u8, 0), cache.len);
    try t.expectEqual(@as(u8, 0), cache.last);
    try t.expectEqual(@as(u64, 0), cache.tick);

    const after = try cache.acquire(&o0, .{ 64, 1, 1 }, .{ 32, 1, 1 }, &ints0, &dts);
    try t.expect(after.cached);
    try t.expectEqual(@as(u8, 1), cache.len);
    try t.expectEqual(@as(u8, 0), cache.last);
    try t.expectEqual(@as(usize, 4), cache.builds);
}
