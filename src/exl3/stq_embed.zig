//! Shared STQ embedding gather on GPU (`sushi_exl3`), unified across STQ architectures.
//!
//! Decodes only the 128-id blocks touched by `ids` (`trunk_gemm.decodeDense` over each block's 8 output tiles),
//! applies the 128-point Hadamard transform down every 128-row chunk and along each token's column, and scales by
//! `suh` and `svh` into FP32 `[ids.len, dim]` — matching `stq_bank.EmbedGather.rows` bit-for-bit on `Gather.rows`,
//! plus a fused single-token in-register Hadamard kernel (`Gather.rowFromId`, 64× less work and zero 64 KiB
//! `had_table` upload). Uses ONE shared set of metallib PSOs (`sushi_exl3_stq_embed_*`) for all archs.
const std = @import("std");
const mlx = @import("mlx_host").mlx;
const host_side = @import("host_side.zig");
const format = @import("expert_exl3.zig");
const kernels = @import("expert_exl3_kernels.zig");
const trunk_gemm = @import("trunk_gemm.zig");
const stq_bank = @import("stq_bank.zig");
const Arr = mlx.mlx_array;

const block = format.HAD_DIM;

/// The blocks one column launch transforms: a group holds `group_blocks · dim · 128` f16 decoded and f32 transformed.
pub const group_blocks: usize = 32;

/// Canonical shared metallib kernel names (single set across all archs, eliminating per-arch duplicate PSOs).
pub const COLS_KERNEL_NAME: [:0]const u8 = "sushi_exl3_stq_embed_cols";
pub const ROWS_KERNEL_NAME: [:0]const u8 = "sushi_exl3_stq_embed_rows";
pub const ROW_FROM_ID_KERNEL_NAME: [:0]const u8 = "sushi_exl3_stq_embed_row_from_id";

/// The blocks a group of `n` launches at: a power of two, so the decode's width (a kernel template) takes one of six
/// values, each warmed at load (`warmKernels`). Rows past `n` repeat its last block and are read by no token.
pub fn launchBlocks(n: usize) usize {
    return std.math.ceilPowerOfTwoAssert(usize, @max(n, 1));
}

/// `hadamard128` down a column: each output `c` the sum over `k` ascending of `had[k][c] · v[k]`, one product then
/// one add a term. Thread (c, o, ch) writes block `o / 128`'s row `ch · 128 + c` at column `o % 128`.
pub const COLS_SOURCE: [:0]const u8 =
    \\#pragma clang fp contract(off)
    \\const uint c = thread_position_in_grid.x, o = thread_position_in_grid.y, ch = thread_position_in_grid.z;
    \\const device half *col = d + (size_t)o * uint(DIM) + ch * 128u;
    \\float acc = 0.0f;
    \\for (uint k = 0; k < 128u; ++k) acc = acc + had[k * 128u + c] * float(col[k]);
    \\x[((size_t)(o / 128u) * uint(DIM) + ch * 128u + c) * 128u + o % 128u] = acc;
;

/// `hadamard128` along a row at the token's column, then the row's `suh` times the column's `svh`.
pub const ROWS_SOURCE: [:0]const u8 =
    \\#pragma clang fp contract(off)
    \\const uint i = thread_position_in_grid.x, t = thread_position_in_grid.y;
    \\if (i >= uint(DIM)) return;
    \\const uint slot = uint(sel[2u * t]), id = uint(sel[2u * t + 1u]), col = id % 128u;
    \\const device float *row = x + ((size_t)slot * uint(DIM) + i) * 128u;
    \\float acc = 0.0f;
    \\for (uint k = 0; k < 128u; ++k) acc = acc + had[k * 128u + col] * row[k];
    \\e[(size_t)t * uint(DIM) + i] = acc * (float(suh[i]) * float(svh[id]));
;

/// Fused single-token Hadamard-128 (`rowFromId`): computes the row Hadamard along `o = 0..127` for the single column
/// `col = id % 128` first, then the column Hadamard down `k = 0..127`, using `popcount` signs in registers (64× less
/// work than `COLS_SOURCE` + `ROWS_SOURCE` and zero 64 KiB `had_table` host upload).
pub const ROW_FROM_ID_SOURCE: [:0]const u8 =
    \\#pragma clang fp contract(off)
    \\const uint tid = thread_index_in_threadgroup;
    \\const uint ch = threadgroup_position_in_grid.x;
    \\const uint id = uint(id_arr[0]);
    \\const uint col = id % 128u;
    \\constexpr float HSCALE = 0.08838834764831845f;
    \\threadgroup float tmp[128];
    \\{
    \\  const uint k = tid;
    \\  float acc = 0.0f;
    \\  const device half *col_ptr = d + ch * 128u + k;
    \\  for (uint o = 0u; o < 128u; ++o) {
    \\    const float h = ((metal::popcount(o & col) & 1u) ? -HSCALE : HSCALE);
    \\    acc = acc + h * float(col_ptr[size_t(o) * uint(DIM)]);
    \\  }
    \\  tmp[k] = acc;
    \\}
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\{
    \\  const uint c = tid;
    \\  float acc = 0.0f;
    \\  for (uint k = 0u; k < 128u; ++k) {
    \\    const float h = ((metal::popcount(k & c) & 1u) ? -HSCALE : HSCALE);
    \\    acc = acc + h * tmp[k];
    \\  }
    \\  const uint i = ch * 128u + c;
    \\  e[i] = acc * (float(suh[i]) * float(svh[id]));
    \\}
;

const KernelDef = struct {
    name: [*:0]const u8,
    ins: []const [*:0]const u8,
    outs: []const [*:0]const u8,
    source: [:0]const u8,
    built: ?mlx.mlx_fast_metal_kernel = null,
};

var cols_def: KernelDef = .{ .name = COLS_KERNEL_NAME, .ins = &.{ "d", "had" }, .outs = &.{"x"}, .source = COLS_SOURCE };
var rows_def: KernelDef = .{ .name = ROWS_KERNEL_NAME, .ins = &.{ "x", "had", "suh", "svh", "sel" }, .outs = &.{"e"}, .source = ROWS_SOURCE };
var row_from_id_def: KernelDef = .{ .name = ROW_FROM_ID_KERNEL_NAME, .ins = &.{ "d", "suh", "svh", "id_arr" }, .outs = &.{"e"}, .source = ROW_FROM_ID_SOURCE };

/// The signed Hadamard matrix `hadamard128` multiplies by, `had[k][c]` at `k · 128 + c`.
const had_table: [block * block]f32 = blk: {
    @setEvalBranchQuota(100_000);
    var t: [block * block]f32 = undefined;
    for (0..block) |k| for (0..block) |c| {
        t[k * block + c] = (if (@popCount(k & c) % 2 == 0) @as(f32, 1) else -1) * format.HAD_SCALE;
    };
    break :blk t;
};

fn ci(v: usize) c_int {
    return @intCast(v);
}

fn isEngineStream(s: mlx.mlx_stream) bool {
    return if (comptime @hasDecl(mlx, "engine")) mlx.engine.isStream(s) else false;
}

fn planBound(real: usize, max: usize) usize {
    return if (host_side.dry()) max else real;
}

fn launchOne(
    s: mlx.mlx_stream,
    def: *KernelDef,
    inputs: []const Arr,
    out_shape: []const c_int,
    out_dt: mlx.mlx_dtype,
    grid: [3]usize,
    tg: [3]usize,
    dim: c_int,
) !Arr {
    const k = def.built orelse blk: {
        const iv = mlx.mlx_vector_string_new_data(def.ins.ptr, def.ins.len);
        defer _ = mlx.mlx_vector_string_free(iv);
        const ov = mlx.mlx_vector_string_new_data(def.outs.ptr, def.outs.len);
        defer _ = mlx.mlx_vector_string_free(ov);
        const built = mlx.mlx_fast_metal_kernel_new(def.name, iv, ov, def.source, "", true, false);
        if (built.ctx == null) return error.MetalKernelCompileFailed;
        def.built = built;
        break :blk built;
    };
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, out_shape.ptr, out_shape.len, out_dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, ci(grid[0]), ci(grid[1]), ci(grid[2])));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, ci(tg[0]), ci(tg[1]), ci(tg[2])));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "DIM", dim));

    const iv = mlx.mlx_vector_array_new_data(inputs.ptr, inputs.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    if (mlx.streamIsGpu(s)) {
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, k, iv, cfg, s));
    } else {
        const gpu = mlx.mlx_default_gpu_stream_new();
        defer _ = mlx.mlx_stream_free(gpu);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, k, iv, cfg, gpu));
    }
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, ov, 0));
    return out;
}

/// Writes one group's rows `[0, tn)` into the fixed-shape engine destination `whole` at `[t0, t0 + tn)` and settles
/// immediately so pending group scratch does not accumulate across groups. Only called on engine streams.
fn landEngineSlice(whole: *Arr, part: Arr, t0: usize, tn: usize, dim: usize) !void {
    if (comptime !@hasDecl(mlx, "engine")) unreachable;
    const start = [_]c_int{ ci(t0), 0 };
    const stop = [_]c_int{ ci(t0 + tn), ci(dim) };
    try mlx.engine.writeSlice(whole, part, &start, &stop);
}

/// Minimal scoped temporary owner for MLX arrays inside `Gather` (mirrors `src/mlx_ops.zig:Ops` without leaving `src/exl3/`).
const Scope = struct {
    s: mlx.mlx_stream,
    list: [64]Arr = undefined,
    n: usize = 0,

    fn deinit(self: *Scope) void {
        var i = self.n;
        while (i > 0) {
            i -= 1;
            _ = mlx.mlx_array_free(self.list[i]);
        }
        self.n = 0;
    }

    fn slot(self: *Scope) !*Arr {
        if (self.n >= self.list.len) return error.OutOfMemory;
        self.list[self.n] = mlx.mlx_array_new();
        self.n += 1;
        return &self.list[self.n - 1];
    }

    fn own(self: *Scope, a: Arr) !Arr {
        if (self.n >= self.list.len) {
            _ = mlx.mlx_array_free(a);
            return error.OutOfMemory;
        }
        self.list[self.n] = a;
        self.n += 1;
        return a;
    }

    fn result(_: *Scope, a: Arr) !Arr {
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_array_set(&out, a));
        return out;
    }

    fn take(self: *Scope, a: Arr, idx: Arr, axis: c_int) !Arr {
        const out = try self.slot();
        try mlx.check(mlx.mlx_take_axis(out, a, idx, axis, self.s));
        return out.*;
    }

    fn contiguous(self: *Scope, a: Arr) !Arr {
        const out = try self.slot();
        try mlx.check(mlx.mlx_contiguous(out, a, false, self.s));
        return out.*;
    }

    fn slice(self: *Scope, a: Arr, axis: usize, lo: c_int, hi: c_int) !Arr {
        const sh = mlx.getShape(a);
        if (sh.len > 8 or axis >= sh.len or lo < 0 or hi < lo or hi > sh[axis]) return error.BadExl3Shape;
        var start: [8]c_int = @splat(0);
        var stop: [8]c_int = @splat(0);
        const strides: [8]c_int = @splat(1);
        for (sh, 0..) |d, i| stop[i] = d;
        start[axis] = lo;
        stop[axis] = hi;
        const out = try self.slot();
        try mlx.check(mlx.mlx_slice(out, a, &start, sh.len, &stop, sh.len, &strides, sh.len, self.s));
        return out.*;
    }

    fn concat(self: *Scope, items: []const Arr, axis: c_int) !Arr {
        const vec = mlx.mlx_vector_array_new_data(items.ptr, items.len);
        defer _ = mlx.mlx_vector_array_free(vec);
        const out = try self.slot();
        try mlx.check(mlx.mlx_concatenate_axis(out, vec, axis, self.s));
        return out.*;
    }

    fn cast(self: *Scope, a: Arr, dt: mlx.mlx_dtype) !Arr {
        if (mlx.mlx_array_dtype(a) == dt) return a;
        const out = try self.slot();
        try mlx.check(mlx.mlx_astype(out, a, dt, self.s));
        return out.*;
    }

    fn reshape(self: *Scope, a: Arr, shape: []const c_int) !Arr {
        const out = try self.slot();
        try mlx.check(mlx.mlx_reshape(out, a, shape.ptr, shape.len, self.s));
        return out.*;
    }

    fn floorDiv(self: *Scope, a: Arr, b: Arr) !Arr {
        const out = try self.slot();
        try mlx.check(mlx.mlx_floor_divide(out, a, b, self.s));
        return out.*;
    }

    fn mul(self: *Scope, a: Arr, b: Arr) !Arr {
        const out = try self.slot();
        try mlx.check(mlx.mlx_multiply(out, a, b, self.s));
        return out.*;
    }

    fn add(self: *Scope, a: Arr, b: Arr) !Arr {
        const out = try self.slot();
        try mlx.check(mlx.mlx_add(out, a, b, self.s));
        return out.*;
    }
};

fn validateBankShape(b: stq_bank.Bank) !struct { dim: usize, vocab: usize } {
    const sh = mlx.getShape(b.w);
    if (sh.len != 4 or sh[0] != 1 or sh[1] <= 0 or sh[2] <= 0 or sh[3] <= 0) return error.BadExl3Shape;
    const in_tiles: usize = @intCast(sh[1]);
    const out_tiles: usize = @intCast(sh[2]);
    const dim = std.math.mul(usize, in_tiles, 16) catch return error.BadExl3Shape;
    const vocab = std.math.mul(usize, out_tiles, 16) catch return error.BadExl3Shape;
    if (dim > std.math.maxInt(c_int) or vocab > std.math.maxInt(c_int)) return error.BadExl3Shape;
    if (dim % block != 0 or vocab % block != 0) return error.BadExl3Shape;
    if (format.kFromPackedDim(@intCast(sh[3])) == null) return error.BadExl3Shape;
    if (mlx.mlx_array_dtype(b.w) != .uint16 or
        mlx.mlx_array_dtype(b.suh) != .float16 or
        mlx.mlx_array_dtype(b.svh) != .float16) return error.BadExl3Shape;
    if (mlx.mlx_array_size(b.suh) < dim or mlx.mlx_array_size(b.svh) < vocab) return error.BadExl3Shape;
    try b.dec.requireTable();
    return .{ .dim = dim, .vocab = vocab };
}

/// The device side of an STQ embedding: its bank's views.
pub const Gather = struct {
    bank: stq_bank.Bank,

    /// Each id's row, f32 `[ids.len, dim]`, owned by the caller. An id past the vocabulary or malformed bank is refused.
    pub fn rows(self: Gather, gpa: std.mem.Allocator, s: mlx.mlx_stream, ids: []const u32) !Arr {
        const b = self.bank;
        const geom = try validateBankShape(b);
        const dim = geom.dim;
        const vocab = geom.vocab;
        if (ids.len > @as(usize, std.math.maxInt(c_int)) / 2) return error.BadExl3Shape;
        for (ids) |id| if (id >= vocab) return error.TokenOutOfRange;
        if (ids.len == 0) {
            var none = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(none);
            try mlx.check(mlx.mlx_zeros(&none, &[_]c_int{ 0, @intCast(dim) }, 2, .float32, s));
            return none;
        }
        // The distinct blocks, ascending.
        const blocks = try gpa.alloc(u32, ids.len);
        defer gpa.free(blocks);
        for (ids, blocks) |id, *k| k.* = id / @as(u32, block);
        std.mem.sort(u32, blocks, {}, std.sort.asc(u32));
        var nb_all: usize = 0;
        for (blocks) |k| {
            if (nb_all > 0 and blocks[nb_all - 1] == k) continue;
            blocks[nb_all] = k;
            nb_all += 1;
        }
        // The ids decide how many blocks: a dry recording plans the most they can name (`planBound`), its ids' own
        // blocks and the lowest others beside them, ascending, so each id finds its block.
        const most_blocks = @min(ids.len, (vocab + block - 1) / block);
        const planned = planBound(nb_all, most_blocks);
        if (planned != nb_all) {
            var other: u32 = 0;
            var k = nb_all;
            while (k < planned) : (other += 1) {
                if (std.mem.indexOfScalar(u32, blocks[0..nb_all], other) != null) continue;
                blocks[k] = other;
                k += 1;
            }
            std.mem.sort(u32, blocks[0..planned], {}, std.sort.asc(u32));
            nb_all = planned;
        }
        // What a forward asks follows its rows alone, never how its ids fall in the blocks (a dry recording's ids are
        // zeros): every group's (slot, id) pairs go up in one array, each group's rows land in one block of the ids'
        // rows in the groups' order, and the result is that block's permutation back to the ids' order.
        const n_groups = (nb_all + group_blocks - 1) / group_blocks;
        const launch = launchBlocks(@min(group_blocks, most_blocks));
        const starts = try gpa.alloc(usize, n_groups + 1);
        defer gpa.free(starts);
        @memset(starts, 0);
        const home = try gpa.alloc(u32, ids.len);
        defer gpa.free(home);
        for (ids, home) |id, *h| {
            const k = std.sort.binarySearch(u32, blocks[0..nb_all], id / @as(u32, block), struct {
                fn cmp(want: u32, have: u32) std.math.Order {
                    return std.math.order(want, have);
                }
            }.cmp).?;
            h.* = @intCast(k);
            starts[k / group_blocks + 1] += 1;
        }
        for (1..starts.len) |g| starts[g] += starts[g - 1];
        const sel = try gpa.alloc(i32, 2 * ids.len);
        defer gpa.free(sel);
        // Row `inv[ti]` of the groups' rows is id `ti`'s.
        const inv = try gpa.alloc(i32, ids.len);
        defer gpa.free(inv);
        const next = try gpa.dupe(usize, starts[0..n_groups]);
        defer gpa.free(next);
        for (ids, home, 0..) |id, k, ti| {
            const g = k / group_blocks;
            const at = next[g];
            next[g] += 1;
            sel[2 * at] = @intCast(k % group_blocks);
            sel[2 * at + 1] = @intCast(id);
            inv[ti] = @intCast(at);
        }
        const host = host_side.enter(s);
        defer host.end();
        var outer: Scope = .{ .s = s };
        defer outer.deinit();
        const had = try outer.own(try host_side.made(mlx.mlx_array_new_data(&had_table, &[_]c_int{block * block}, 1, .float32)));
        const pairs_all = try outer.own(try host_side.made(mlx.mlx_array_new_data(sel.ptr, &[_]c_int{ci(2 * ids.len)}, 1, .int32)));
        // On the engine every group's rows land in one block; MLX's stream joins them, where a write copies the block.
        var landed: ?Arr = null;
        defer if (landed) |l| {
            _ = mlx.mlx_array_free(l);
        };
        var parts: std.ArrayList(Arr) = .empty;
        defer {
            for (parts.items) |p| _ = mlx.mlx_array_free(p);
            parts.deinit(gpa);
        }
        if (comptime @hasDecl(mlx, "engine")) {
            if (most_blocks > group_blocks and mlx.engine.isStream(s)) {
                var whole = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(whole);
                try mlx.check(mlx.engine.freshArray(&whole, &.{ ci(ids.len), ci(dim) }, .float32));
                landed = whole;
            }
        }
        const tiles = try gpa.alloc(i32, group_blocks * 8);
        defer gpa.free(tiles);
        for (0..n_groups) |gi| {
            const g0 = gi * group_blocks;
            const group = blocks[g0..@min(g0 + group_blocks, nb_all)];
            const nb = launch;
            var o: Scope = .{ .s = s };
            defer o.deinit();
            // Each block's 8 output tiles over every input tile, decoded to f16 `[nb · 128, dim]`.
            for (0..nb) |q| for (0..8) |r| {
                tiles[q * 8 + r] = @intCast(group[@min(q, group.len - 1)] * 8 + r);
            };
            const idx = try o.own(try host_side.made(mlx.mlx_array_new_data(tiles.ptr, &[_]c_int{ci(nb * 8)}, 1, .int32)));
            const sub = try o.contiguous(try o.take(b.w, idx, 2));
            const dense = blk: {
                const previous = kernels.active_decode;
                defer kernels.active_decode = previous;
                kernels.active_decode = b.dec;
                break :blk try o.own(try trunk_gemm.decodeDense(s, sub));
            };
            const x = try o.own(try launchOne(
                s,
                &cols_def,
                &.{ dense, had },
                &.{ ci(nb), ci(dim), ci(block) },
                .float32,
                .{ block, nb * block, dim / block },
                .{ block, 1, 1 },
                ci(dim),
            ));
            const t0 = starts[gi];
            const tn = starts[gi + 1] - t0;
            // How many of the ids fall in the group follows the ids: a dry recording plans every id there.
            const launched = planBound(tn, ids.len);
            // A landing group asks every id's row, as its recording does, and computes its own.
            const out_rows = if (landed != null) ids.len else launched;
            const pairs = try o.contiguous(try o.slice(pairs_all, 0, ci(2 * t0), ci(2 * (t0 + tn))));
            const eo = try launchOne(
                s,
                &rows_def,
                &.{ x, had, b.suh, b.svh, pairs },
                &.{ ci(out_rows), ci(dim) },
                .float32,
                .{ dim, launched, 1 },
                .{ @min(dim, 256), 1, 1 },
                ci(dim),
            );
            if (landed) |*whole| {
                const part = try o.slice(try o.own(eo), 0, 0, ci(tn));
                try landEngineSlice(whole, part, t0, tn, dim);
                continue;
            }
            // Evaluated in its scope: the group's decode and transform go with it, and `tiles` is host data.
            // `parts` owns each group's slice directly so `outer` never overflows even for huge vocabularies.
            {
                errdefer _ = mlx.mlx_array_free(eo);
                if (!isEngineStream(s) or gi + 1 < n_groups) try mlx.check(mlx.mlx_array_eval(eo));
                try parts.append(gpa, eo);
            }
        }
        const all = if (landed) |l| l else if (parts.items.len == 1) parts.items[0] else try outer.concat(parts.items, 0);
        // One row's order is its own whatever its id: a decode step takes no permutation.
        if (ids.len == 1) return outer.result(all);
        const perm = try outer.own(try host_side.made(mlx.mlx_array_new_data(inv.ptr, &[_]c_int{ci(ids.len)}, 1, .int32)));
        const out = try outer.take(all, perm, 0);
        if (!isEngineStream(s)) try mlx.check(mlx.mlx_array_eval(out));
        return outer.result(out);
    }

    /// Single-token fused in-register Hadamard-128 gather (`sushi_exl3_stq_embed_row_from_id`):
    /// takes a device scalar/1-element token id array and returns FP32 `[1, dim]` (64× less work than `rows`,
    /// zero 64 KiB `had_table` upload). Caller owns the returned array.
    pub fn rowFromId(self: Gather, s: mlx.mlx_stream, id: Arr) !Arr {
        const b = self.bank;
        const geom = try validateBankShape(b);
        const dim = geom.dim;
        const host = host_side.enter(s);
        defer host.end();
        var o: Scope = .{ .s = s };
        defer o.deinit();
        const id_i32 = try o.reshape(try o.cast(id, .int32), &.{1});
        const c128 = try o.own(try host_side.made(mlx.mlx_array_new_data(&[_]i32{block}, &[_]c_int{1}, 1, .int32)));
        const c8 = try o.own(try host_side.made(mlx.mlx_array_new_data(&[_]i32{8}, &[_]c_int{1}, 1, .int32)));
        const off = try o.own(try host_side.made(mlx.mlx_array_new_data(&[_]i32{ 0, 1, 2, 3, 4, 5, 6, 7 }, &[_]c_int{8}, 1, .int32)));
        const base = try o.mul(try o.floorDiv(id_i32, c128), c8);
        const idx = try o.add(base, off);
        const sub = try o.contiguous(try o.take(b.w, idx, 2));
        const dense = blk: {
            const previous = kernels.active_decode;
            defer kernels.active_decode = previous;
            kernels.active_decode = b.dec;
            break :blk try o.own(try trunk_gemm.decodeDense(s, sub));
        };
        const part = try o.own(try launchOne(
            s,
            &row_from_id_def,
            &.{ dense, b.suh, b.svh, id_i32 },
            &.{ 1, ci(dim) },
            .float32,
            .{ dim, 1, 1 },
            .{ block, 1, 1 },
            ci(dim),
        ));
        if (!isEngineStream(s)) try mlx.check(mlx.mlx_array_eval(part));
        return o.result(part);
    }
};
