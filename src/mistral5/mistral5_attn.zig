//! NoPE MQA on a contiguous byte cache: [capacity,528] FP8+scales (trunk) or
//! [capacity,1024] BF16 (MTP when fp8_kv_cache=false). Long decode merges FP32 split numerators
//! before the single BF16 output rounding.
const std = @import("std");
const api = @import("../tensor/api.zig");
const A = api.Arr;
const mlp = @import("mistral5_mlp.zig");
const idx = @import("mistral5_index.zig");
pub const fp8_row_bytes: c_int = 528;
pub const bf16_row_bytes: c_int = 1024;
const msl = @import("msl.zig").attn;
pub const store_source = msl.store_source;
pub const attention_source = msl.attention_source;
pub const mma_source = msl.mma_source;
pub const store_slab_source = msl.store_slab_source;
pub const attention_slab_source = msl.attention_slab_source;
pub const mma_slab_source = msl.mma_slab_source;
pub const specs = msl.specs;

/// Auto-detects head count (16 Nano / 32 Flash) from `q` and FP8 (528 B) vs BF16 (1024 B) from `cache`.
pub fn attention(q: A, k: A, v: A, cache: A, p0: c_int, picks: ?A) !A {
    return attentionImpl(q, k, v, cache, p0, picks, api.none);
}

/// Each slot owns disjoint rows of a fresh, row-contiguous joined output.
pub fn attentionInto(q: A, k: A, v: A, cache: A, p0: c_int, picks: ?A, out: A, row_off: c_int) !void {
    const dims = api.getShape(out);
    const shape = api.getShape(q);
    if (dims.len != 2 or shape.len != 2 or shape[0] <= 0 or dims[1] != shape[1] or
        api.dtype(out) != .bfloat16 or row_off < 0 or row_off > dims[0] - shape[0]) return error.TensorShape;
    const dst = try @import("mistral5_model.zig").rows(out, @intCast(row_off), @intCast(row_off + shape[0]));
    defer api.free(dst);
    api.free(try attentionImpl(q, k, v, cache, p0, picks, dst));
}

pub fn writeKv(k: A, v: A, cache: A, p0: c_int) !void {
    const dims = api.getShape(k);
    if (dims.len != 2) return error.TensorShape;
    api.free(try writeKvStart(k, v, cache, p0, dims[0]));
}

fn writeKvStart(k: A, v: A, cache: A, p0: c_int, t: c_int) !A {
    try mlp.check(k, .bfloat16, &.{ t, 256 });
    try mlp.check(v, .bfloat16, &.{ t, 256 });
    const c_dims = api.getShape(cache);
    if (c_dims.len != 2 or (c_dims[1] != fp8_row_bytes and c_dims[1] != bf16_row_bytes)) return error.TensorShape;
    const fp8 = c_dims[1] == fp8_row_bytes;
    try idx.capacity(cache, c_dims[1], p0, t);
    const start = try api.newData(&p0, &.{1}, .int32);
    errdefer api.free(start);
    var cfg: api.KernelConfig = .{ .grid = .{ 128, t, 1 }, .group = .{ 32, 1, 1 } };
    try cfg.addOutput(c_dims, .uint8);
    try cfg.addTemplate("FP8", .{ .boolean = fp8 });
    try api.launchInPlace(try mlp.kernel(specs[0]), &.{ k, v, start }, &cfg, &.{cache});
    return start;
}

fn attentionImpl(q: A, k: A, v: A, cache: A, p0: c_int, picks: ?A, dst: A) !A {
    const q_dims = api.getShape(q);
    if (q_dims.len != 2 or q_dims[0] <= 0 or q_dims[1] <= 0 or @rem(q_dims[1], 256) != 0 or api.dtype(q) != .bfloat16) return error.TensorShape;
    const t = q_dims[0];
    const q_width = q_dims[1];
    const n_heads = @divExact(q_width, 256);
    if (n_heads > 128) return error.TensorShape;
    if (picks) |ids| try mlp.check(ids, .int32, &.{ t, idx.topk }) else if (p0 > idx.topk - t) return error.MissingIndices;
    const start = try writeKvStart(k, v, cache, p0, t);
    defer api.free(start);
    const fp8 = api.getShape(cache)[1] == fp8_row_bytes;
    var cfg: api.KernelConfig = .{};
    const inputs = [_]A{ q, cache, picks orelse start, start };
    switch (try attentionConfig(&cfg, t, n_heads, fp8, p0, @import("sushi_device").current().has(.matrix_g17))) {
        inline 1, 2 => |i| return api.launchInto(try mlp.kernel(specs[i]), &inputs, &cfg, dst),
        3 => {
            const parts = try api.launch2(try mlp.kernel(specs[3]), &inputs, &cfg);
            defer for (parts) |part| api.free(part);
            try reduceConfig(&cfg, t, n_heads);
            return api.launchInto(try mlp.kernel(specs[4]), &parts, &cfg, dst);
        },
        else => unreachable,
    }
}

fn reduceConfig(cfg: *api.KernelConfig, t: c_int, n_heads: c_int) !void {
    cfg.* = .{ .grid = .{ n_heads * 256, t, 1 }, .group = .{ 256, 1, 1 } };
    try cfg.addOutput(&.{ t, n_heads * 256 }, .bfloat16);
    try cfg.addTemplate("N_HEADS", .{ .int = n_heads });
}

fn attentionConfig(cfg: *api.KernelConfig, t: c_int, n_heads: c_int, fp8: bool, p0: c_int, nax: bool) !usize {
    const mma = nax and @rem(n_heads, 16) == 0 and t >= 16;
    const split = @rem(n_heads, 16) == 0 and t < 16 and p0 + t >= 256;
    if (split) {
        const splits: c_int = 16;
        // Keep max 2 heads per threadgroup so register pressure stays low for high occupancy.
        const group_heads: c_int = if (!fp8) 1 else 2;
        cfg.* = .{ .grid = .{ @divExact(n_heads, group_heads) * splits * 128, t, 1 }, .group = .{ 128, 1, 1 } };
        try cfg.addOutput(&.{ t, n_heads, splits, 256 }, .float32);
        try cfg.addOutput(&.{ t, n_heads, splits, 2 }, .float32);
        try cfg.addTemplate("N_HEADS", .{ .int = n_heads });
    } else {
        try reduceConfig(cfg, t, n_heads);
        if (mma) {
            cfg.grid[0] = @divExact(n_heads, 16) * 256;
        } else if (fp8 and @rem(n_heads, 16) == 0) {
            cfg.grid[0] = @divExact(n_heads, 16) * 256;
        } else if (fp8 and @rem(n_heads, 2) == 0) {
            cfg.grid[0] = @divExact(n_heads, 2) * 256;
        }
    }
    try cfg.addTemplate("FP8", .{ .boolean = fp8 });
    return if (mma) 2 else if (split) 3 else 1;
}

pub fn writeKvSlab(k: A, v: A, slab_pool: A, phys_pages: []const i32, start_row: c_int, rps: c_int, n_slabs: c_int, fp8: bool) !void {
    const k_dims = api.getShape(k);
    if (k_dims.len != 2 or k_dims[0] <= 0) return error.TensorShape;
    const t = k_dims[0];
    try mlp.check(k, .bfloat16, &.{ t, 256 });
    try mlp.check(v, .bfloat16, &.{ t, 256 });
    const pool_dims = api.getShape(slab_pool);
    if (pool_dims.len != 2 or pool_dims[1] != 16384) return error.TensorShape;
    const phys_arr = try api.newData(phys_pages.ptr, &.{@intCast(phys_pages.len)}, .int32);
    defer api.free(phys_arr);
    const meta_v = [_]i32{ start_row, rps, n_slabs };
    const meta_arr = try api.newData(&meta_v, &.{meta_v.len}, .int32);
    defer api.free(meta_arr);
    var cfg: api.KernelConfig = .{ .grid = .{ 128, t, 1 }, .group = .{ 32, 1, 1 } };
    try cfg.addOutput(pool_dims, .uint8);
    try cfg.addTemplate("FP8", .{ .boolean = fp8 });
    try api.launchInPlace(try mlp.kernel(specs[5]), &.{ k, v, phys_arr, meta_arr }, &cfg, &.{slab_pool});
}

/// Paged sparse MQA attention over a 16 KiB `slab_pool` (Direct-LUT `mode == 0` or Split-CB packed-phys `mode == 1`).
/// `k`/`v` must already have been written via `writeKvSlab`.
pub fn attentionSlab(q: A, slab_pool: A, page_lut: A, ids: ?A, p0: c_int, mode: i32, lut_off: i32, max_pages: i32, n_slabs: i32, fp8: bool, dst: A) !A {
    const q_dims = api.getShape(q);
    if (q_dims.len != 2 or q_dims[0] <= 0 or q_dims[1] <= 0 or @rem(q_dims[1], 256) != 0 or api.dtype(q) != .bfloat16) return error.TensorShape;
    const t = q_dims[0];
    const n_heads = @divExact(q_dims[1], 256);
    if (n_heads > 128) return error.TensorShape;
    if (ids) |id_arr| try mlp.check(id_arr, .int32, &.{ t, idx.topk }) else if (mode != 0 or p0 > idx.topk - t) return error.MissingIndices;
    const meta_v = [_]i32{ p0, mode, lut_off, max_pages, n_slabs };
    const meta_arr = try api.newData(&meta_v, &.{meta_v.len}, .int32);
    defer api.free(meta_arr);
    var cfg: api.KernelConfig = .{};
    const inputs = [_]A{ q, slab_pool, page_lut, ids orelse meta_arr, meta_arr };
    switch (try attentionConfig(&cfg, t, n_heads, fp8, p0, @import("sushi_device").current().has(.matrix_g17))) {
        1 => return api.launchInto(try mlp.kernel(specs[6]), &inputs, &cfg, dst),
        2 => return api.launchInto(try mlp.kernel(specs[7]), &inputs, &cfg, dst),
        3 => {
            const parts = try api.launch2(try mlp.kernel(specs[8]), &inputs, &cfg);
            defer for (parts) |part| api.free(part);
            try reduceConfig(&cfg, t, n_heads);
            return api.launchInto(try mlp.kernel(specs[4]), &parts, &cfg, dst);
        },
        else => unreachable,
    }
}

/// Pre-compiles and warms every paged KV-offload Metal pipeline for `n_heads` and active KV precisions
/// so first decode, verify, and prefill chunks incur `LATE_COMPILES = 0` on both NAX and non-NAX.
pub fn warmSlabPipelines(s: api.Stream, n_heads: u32, has_fp8: bool, has_bf16: bool) !void {
    if (n_heads == 0 or n_heads > 128) return;
    const scope = api.enter(s);
    defer scope.end();
    const h: c_int = @intCast(n_heads);
    const slab_pool = try api.zeros(&.{ 1, 16384 }, .uint8);
    defer api.free(slab_pool);
    const page_lut = try api.zeros(&.{1}, .int32);
    defer api.free(page_lut);
    const k1 = try api.zeros(&.{ 1, 256 }, .bfloat16);
    defer api.free(k1);
    const q1 = try api.zeros(&.{ 1, h * 256 }, .bfloat16);
    defer api.free(q1);
    const phys0 = [_]i32{0};

    for ([_]bool{ true, false }) |fp8| {
        if ((fp8 and !has_fp8) or (!fp8 and !has_bf16)) continue;
        // 1. Write kernel.
        try writeKvSlab(k1, k1, slab_pool, &phys0, 0, if (fp8) 31 else 16, 1, fp8);
        // 2. Single-pass MQA (`t=1, p0=0`).
        const y_single = try attentionSlab(q1, slab_pool, page_lut, null, 0, 0, 0, 1, 1, fp8, api.none);
        defer api.free(y_single);
        try api.evalAll(&.{y_single});
        // 3. Split MQA + reduce (`t=1, p0=256`, plus `t=3` and `t=6` head-grouping variants for FP8).
        if (@rem(h, 16) == 0) {
            const y_split = try attentionSlab(q1, slab_pool, page_lut, null, 256, 0, 0, 1, 1, fp8, api.none);
            defer api.free(y_split);
            try api.evalAll(&.{y_split});
            const q16 = try api.zeros(&.{ 16, h * 256 }, .bfloat16);
            defer api.free(q16);
            const y_mma = try attentionSlab(q16, slab_pool, page_lut, null, 0, 0, 0, 1, 1, fp8, api.none);
            defer api.free(y_mma);
            try api.evalAll(&.{y_mma});
        }
    }
}

pub const Weights = struct { wq: A, wk: A, wv: A, wo: A };

pub fn forward(x: A, w: Weights, cache: A, p0: c_int, picks: ?A) !A {
    const q = try mlp.linear(x, w.wq);
    defer api.free(q);
    const k = try mlp.linear(x, w.wk);
    defer api.free(k);
    const v = try mlp.linear(x, w.wv);
    defer api.free(v);
    const y = try attention(q, k, v, cache, p0, picks);
    defer api.free(y);
    return mlp.linear(y, w.wo);
}

pub const Row = extern struct { data: [512]u8, scales: [4]f32 };
pub const Bf16Row = struct { k: [256]f32, v: [256]f32 };

pub fn packRef(k: *const [256]f32, v: *const [256]f32) Row {
    var row: Row = undefined;
    for (0..4) |g| {
        const x = if (g < 2) k else v;
        const block = idx.quantRef(x[(g % 2) * 128 ..][0..128], 0);
        @memcpy(row.data[g * 128 ..][0..128], &block.data);
        row.scales[g] = block.scale;
    }
    return row;
}

pub fn packBf16Ref(k: *const [256]f32, v: *const [256]f32) Bf16Row {
    var row: Bf16Row = undefined;
    for (&row.k, k) |*d, s| d.* = mlp.bf(s);
    for (&row.v, v) |*d, s| d.* = mlp.bf(s);
    return row;
}

/// Single head FP8 KV, explicit subset when picks are supplied.
pub fn attendRef(q: *const [256]f32, cache: []const Row, visible: usize, picks: ?[]const i32) [256]f32 {
    return partialRef(q, cache, visible, picks, 0, 1).finish();
}

const Partial = struct {
    y: [256]f32 = @splat(0),
    m: f32 = -std.math.inf(f32),
    z: f32 = 0,

    fn finish(self: *const Partial) [256]f32 {
        var y = self.y;
        if (self.z > 0) for (&y) |*r| {
            r.* = mlp.bf(r.* / self.z);
        };
        return y;
    }
};

fn mergeRef(parts: []const Partial) Partial {
    var result: Partial = .{};
    for (parts) |*part| result.m = @max(result.m, part.m);
    for (parts) |*part| {
        if (part.z == 0) continue;
        const w = @exp(part.m - result.m);
        result.z += w * part.z;
        for (&result.y, part.y) |*r, x| r.* += w * x;
    }
    return result;
}

fn partialRef(q: *const [256]f32, cache: []const Row, visible: usize, picks: ?[]const i32, first: usize, stride: usize) Partial {
    var y: [256]f32 = @splat(0);
    var m = -std.math.inf(f32);
    var z: f32 = 0;
    const n = if (picks) |ids| ids.len else visible;
    var p = first;
    while (p < n) : (p += stride) {
        const j = if (picks) |ids| std.math.cast(usize, ids[p]) orelse continue else p;
        if (j >= visible) continue;
        const row = &cache[j];
        var s: f32 = 0;
        for (q, 0..) |a, i| s += mlp.bf(a) * idx.decode(row.data[i]) * row.scales[i / 128];
        s /= 16;
        const next = @max(m, s);
        const a = if (z > 0) @exp(m - next) else 0;
        const b = @exp(s - next);
        for (&y, 0..) |*r, i| r.* = r.* * a + b * idx.decode(row.data[256 + i]) * row.scales[2 + i / 128];
        z = z * a + b;
        m = next;
    }
    return .{ .y = y, .m = m, .z = z };
}

/// Single head BF16 KV (MTP when fp8_kv_cache=false), explicit subset when picks are supplied.
pub fn attendBf16Ref(q: *const [256]f32, cache: []const Bf16Row, visible: usize, picks: ?[]const i32) [256]f32 {
    var y: [256]f32 = @splat(0);
    var m = -std.math.inf(f32);
    var z: f32 = 0;
    for (0..if (picks) |ids| ids.len else visible) |p| {
        const j = if (picks) |ids| std.math.cast(usize, ids[p]) orelse continue else p;
        if (j >= visible) continue;
        const row = &cache[j];
        var s: f32 = 0;
        for (q, 0..) |a, i| s += mlp.bf(a) * row.k[i];
        s /= 16;
        const next = @max(m, s);
        const a = if (z > 0) @exp(m - next) else 0;
        const b = @exp(s - next);
        for (&y, 0..) |*r, i| r.* = r.* * a + b * row.v[i];
        z = z * a + b;
        m = next;
    }
    if (z > 0) for (&y) |*r| {
        r.* = mlp.bf(r.* / z);
    };
    return y;
}

test "mistral5 NoPE FP8 and BF16 row scales, causal mask and sparse gather" {
    var k: [256]f32 = @splat(0);
    var v: [256]f32 = @splat(0);
    k[128] = 448;
    v[0] = 2;
    const a = packRef(&k, &v);
    const a_bf = packBf16Ref(&k, &v);
    try std.testing.expectEqual(528, @sizeOf(Row));
    try std.testing.expectEqualSlices(f32, &.{ 0, 1, 1.0 / 128.0, 0 }, &a.scales);
    k[0] = 16;
    v[0] = 6;
    const rows = [_]Row{ a, packRef(&k, &v) };
    const bf_rows = [_]Bf16Row{ a_bf, packBf16Ref(&k, &v) };
    var q: [256]f32 = @splat(0);
    q[0] = 1;
    try std.testing.expectEqual(@as(f32, 2), attendRef(&q, &rows, 1, null)[0]);
    try std.testing.expectEqual(@as(f32, 4.9375), attendRef(&q, &rows, 2, null)[0]);
    try std.testing.expectEqual(@as(f32, 6), attendRef(&q, &rows, 2, &.{ 1, -1 })[0]);
    try std.testing.expectEqual(@as(f32, 2), attendBf16Ref(&q, &bf_rows, 1, null)[0]);
    try std.testing.expectEqual(@as(f32, 4.9375), attendBf16Ref(&q, &bf_rows, 2, null)[0]);
    try std.testing.expectEqual(@as(f32, 6), attendBf16Ref(&q, &bf_rows, 2, &.{ 1, -1 })[0]);
}

test "mistral5 sparse MQA Nano and Flash launch geometry and cache modes" {
    try std.testing.expect(specs[2].nax);
    var scalar: api.KernelConfig = .{};
    try std.testing.expectEqual(1, try attentionConfig(&scalar, 16, 32, true, 4096, false));
    try std.testing.expectEqual([3]c_int{ 2 * 256, 16, 1 }, scalar.grid);
    for ([_]c_int{ 1, 2, 4, 8, 16, 32, 17 }) |heads| {
        for ([_]bool{ true, false }) |fp8| {
            for ([_]c_int{ 1, 2, 3, 5, 6, 7, 15, 16, 19 }) |t| {
                var cfg: api.KernelConfig = .{};
                const spec = specs[try attentionConfig(&cfg, t, heads, fp8, 255 - t, true)];
                const fallback = heads < 16 or heads == 17 or t < 16;
                const expected_tgs = if (!fallback) @divExact(heads, 16) else if (fp8 and @rem(heads, 16) == 0) @divExact(heads, 16) else if (fp8 and @rem(heads, 2) == 0) @divExact(heads, 2) else heads;
                try std.testing.expectEqualStrings(if (fallback) "sushi_m5_sparse_mqa" else "sushi_m5_sparse_mqa_mma", spec.name);
                try std.testing.expectEqual([3]c_int{ expected_tgs * 256, t, 1 }, cfg.grid);
                try std.testing.expectEqual([3]c_int{ 256, 1, 1 }, cfg.group);
                try std.testing.expectEqual(1, cfg.n_out);
                try std.testing.expectEqual(2, cfg.out_ndims[0]);
                try std.testing.expectEqualSlices(c_int, &.{ t, heads * 256 }, cfg.out_shapes[0][0..2]);
                try std.testing.expectEqual(.bfloat16, cfg.out_dtypes[0]);
                try std.testing.expectEqual(heads, cfg.targs[0].value.int);
                try std.testing.expectEqual(fp8, cfg.targs[1].value.boolean);
                for ([_]c_int{ 256, 9216 }) |end| {
                    var long: api.KernelConfig = .{};
                    const selected = specs[try attentionConfig(&long, t, heads, fp8, end - t, true)];
                    if (@rem(heads, 16) != 0 or t >= 16) {
                        try std.testing.expectEqualStrings(spec.name, selected.name);
                        continue;
                    }
                    try std.testing.expectEqualStrings("sushi_m5_sparse_mqa_split", selected.name);
                    const groups = if (!fp8) heads else @divExact(heads, 2);
                    try std.testing.expectEqual([3]c_int{ groups * 16 * 128, t, 1 }, long.grid);
                    try std.testing.expectEqual([3]c_int{ 128, 1, 1 }, long.group);
                    try std.testing.expectEqual(fp8, long.targs[1].value.boolean);
                    try std.testing.expectEqual(2, long.n_out);
                    for ([_]c_int{ 256, 2 }, 0..) |width, i| {
                        try std.testing.expectEqualSlices(c_int, &.{ t, heads, 16, width }, long.out_shapes[i][0..long.out_ndims[i]]);
                        try std.testing.expectEqual(.float32, long.out_dtypes[i]);
                    }
                    try reduceConfig(&long, t, heads);
                    try std.testing.expectEqual([3]c_int{ heads * 256, t, 1 }, long.grid);
                    try std.testing.expectEqual(cfg.group, long.group);
                    try std.testing.expectEqualSlices(c_int, &.{ t, heads * 256 }, long.out_shapes[0][0..2]);
                    try std.testing.expectEqual(.bfloat16, long.out_dtypes[0]);
                }
            }
        }
    }
}

test "mistral5 split MQA matches attendRef after BF16 rounding" {
    var q: [256]f32 = @splat(0);
    q[0] = 1;
    var rows: [9]Row = undefined;
    for (&rows, 0..) |*row, i| {
        var k: [256]f32 = @splat(0);
        k[0] = @floatFromInt(i * 8);
        var v: [256]f32 = undefined;
        for (&v, 0..) |*x, d| x.* = @floatFromInt(1 + i + d % 4);
        row.* = packRef(&k, &v);
    }
    var ids: [257]i32 = undefined;
    for (&ids, 0..) |*id, i| id.* = if (i < 33) -1 else @intCast(i / 33 + i % 2);
    for (0..2) |_| {
        const expected = attendRef(&q, &rows, rows.len, &ids);
        var parts: [16]Partial = undefined;
        const chunk = (ids.len + 15) / 16;
        for (&parts, 0..) |*part, sp| {
            const range = ids[sp * chunk .. @min(ids.len, (sp + 1) * chunk)];
            var groups: [4]Partial = undefined;
            for (&groups, 0..) |*group, sg| group.* = partialRef(&q, &rows, rows.len, range, sg, 4);
            part.* = mergeRef(&groups);
        }
        try std.testing.expectEqualSlices(f32, &expected, &mergeRef(&parts).finish());
        @memset(&ids, -1);
    }
}

test "mistral5_attn direct row writes match concatenated FP8 and BF16 attention" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();
    const width = 16 * 256;
    const shape = &[_]c_int{ 19, width };
    const q = try api.zeros(shape, .bfloat16);
    defer api.free(q);
    var values: [19 * 256]u16 = undefined;
    for (&values, 0..) |*v, i| v.* = @intCast(0x3e00 + i % 521);
    const kv = try api.newData(&values, &.{ 19, 256 }, .bfloat16);
    defer api.free(kv);
    const rows = @import("mistral5_model.zig").rows;
    for ([_]c_int{ fp8_row_bytes, bf16_row_bytes }) |bytes| {
        const out = try api.zeros(shape, .bfloat16);
        defer api.free(out);
        var parts: [3]A = undefined;
        var count: usize = 0;
        defer for (parts[0..count]) |part| api.free(part);
        var off: usize = 0;
        for ([_]usize{ 2, 1, 16 }, [_]c_int{ 0, 255, 0 }) |t, pos| {
            const cache = try api.zeros(&.{ 256, bytes }, .uint8);
            defer api.free(cache);
            const query = try rows(q, off, off + t);
            defer api.free(query);
            const pair = try rows(kv, off, off + t);
            defer api.free(pair);
            parts[count] = try attention(query, pair, pair, cache, pos, null);
            count += 1;
            try attentionInto(query, pair, pair, cache, pos, null, out, @intCast(off));
            off += t;
        }
        const expected = try api.concat(&parts, 0);
        defer api.free(expected);
        try std.testing.expectEqualSlices(u16, try api.data(u16, expected), try api.data(u16, out));
    }
}

test "mistral5_attn smat16 matches attendRef for 16/32 heads dense and sparse" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();

    for ([_]c_int{ 16, 32 }) |n_heads| {
        for ([_]struct { visible: usize, sparse: bool }{
            .{ .visible = 37, .sparse = false },
            .{ .visible = 2100, .sparse = true },
        }) |case| {
            const t: usize = 2;
            const visible = case.visible;
            const p0: c_int = @intCast(visible - t);
            var prng = std.Random.DefaultPrng.init(0x51a716 ^ @as(u64, @intCast(n_heads)) ^ visible);
            const rng = prng.random();

            const q_len = t * @as(usize, @intCast(n_heads)) * 256;
            const q_f32 = try std.testing.allocator.alloc(f32, q_len);
            defer std.testing.allocator.free(q_f32);
            const q_bf16 = try std.testing.allocator.alloc(u16, q_len);
            defer std.testing.allocator.free(q_bf16);
            for (q_f32, q_bf16) |*qf, *qb| {
                const v = (rng.float(f32) - 0.5) * 1.5;
                qf.* = mlp.bf(v);
                qb.* = @truncate(@as(u32, @bitCast(qf.*)) >> 16);
            }

            const cache_rows = try std.testing.allocator.alloc(Row, visible);
            defer std.testing.allocator.free(cache_rows);
            for (cache_rows) |*r| {
                var k: [256]f32 = undefined;
                var v: [256]f32 = undefined;
                for (&k, &v) |*ke, *ve| {
                    ke.* = (rng.float(f32) - 0.5) * 1.5;
                    ve.* = (rng.float(f32) - 0.5) * 1.5;
                }
                r.* = packRef(&k, &v);
            }

            const ids_len = t * idx.topk;
            const ids_buf = try std.testing.allocator.alloc(i32, ids_len);
            defer std.testing.allocator.free(ids_buf);
            for (0..t) |ti| {
                const row_ids = ids_buf[ti * idx.topk ..][0..idx.topk];
                for (row_ids, 0..) |*id, i| {
                    // Include an all-masked block (i in 8..16) and sparse picks across visible rows.
                    if (case.sparse and i >= 8 and i < 16) {
                        id.* = -1;
                    } else if (i < 64) {
                        id.* = @intCast(rng.uintLessThan(usize, visible - (t - 1 - ti)));
                    } else {
                        id.* = -1;
                    }
                }
            }

            const q_t = try api.newData(q_bf16.ptr, &.{ @intCast(t), n_heads * 256 }, .bfloat16);
            defer api.free(q_t);
            const cache_bytes = std.mem.sliceAsBytes(cache_rows);
            const cache_t = try api.newData(cache_bytes.ptr, &.{ @intCast(visible), fp8_row_bytes }, .uint8);
            defer api.free(cache_t);
            const ids_t = try api.newData(ids_buf.ptr, &.{ @intCast(t), idx.topk }, .int32);
            defer api.free(ids_t);
            const start_t = try api.newData(&p0, &.{1}, .int32);
            defer api.free(start_t);

            var cfg: api.KernelConfig = .{
                .grid = .{ @divExact(n_heads, 16) * 256, @intCast(t), 1 },
                .group = .{ 256, 1, 1 },
            };
            try cfg.addOutput(&.{ @intCast(t), n_heads * 256 }, .bfloat16);
            try cfg.addTemplate("N_HEADS", .{ .int = n_heads });
            try cfg.addTemplate("FP8", .{ .boolean = true });
            const out_t = try api.launchInto(try mlp.kernel(specs[1]), &.{ q_t, cache_t, ids_t, start_t }, &cfg, api.none);
            defer api.free(out_t);
            const got_bf16 = try api.data(u16, out_t);

            var max_diff: f32 = 0;
            for (0..t) |ti| {
                const vis_ti = @as(usize, @intCast(p0)) + ti + 1;
                const picks: ?[]const i32 = if (case.sparse) ids_buf[ti * idx.topk ..][0..idx.topk] else null;
                for (0..@intCast(n_heads)) |hi| {
                    const q_slice = q_f32[(ti * @as(usize, @intCast(n_heads)) + hi) * 256 ..][0..256];
                    const exp = attendRef(q_slice, cache_rows, vis_ti, picks);
                    const got_slice = got_bf16[(ti * @as(usize, @intCast(n_heads)) + hi) * 256 ..][0..256];
                    for (exp, got_slice) |e, gb| {
                        const g: f32 = @bitCast(@as(u32, gb) << 16);
                        const d = @abs(e - g);
                        if (d > max_diff) max_diff = d;
                    }
                }
            }
            try std.testing.expect(max_diff <= 0.025);
        }
    }
}

test "mistral5_attn split and split_slab match attendRef for R=1,2,4,6,8 dense and sparse" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();

    const n_heads: c_int = 16;
    const alloc = std.testing.allocator;
    const rps: usize = 31;

    for ([_]struct { visible: usize, sparse: bool }{
        .{ .visible = 300, .sparse = false },
        .{ .visible = 2100, .sparse = true },
    }) |case| {
        const visible = case.visible;
        const n_slabs: usize = (visible + rps - 1) / rps;
        const cache_rows = try alloc.alloc(Row, visible);
        defer alloc.free(cache_rows);
        const slab_bytes = try alloc.alloc(u8, n_slabs * 16384);
        defer alloc.free(slab_bytes);
        @memset(slab_bytes, 0);
        const page_lut = try alloc.alloc(i32, n_slabs);
        defer alloc.free(page_lut);

        var prng = std.Random.DefaultPrng.init(0x59117 ^ visible);
        const rng = prng.random();
        for (cache_rows, 0..) |*r, row_i| {
            var k: [256]f32 = undefined;
            var v: [256]f32 = undefined;
            for (&k, &v) |*ke, *ve| {
                ke.* = (rng.float(f32) - 0.5) * 1.5;
                ve.* = (rng.float(f32) - 0.5) * 1.5;
            }
            r.* = packRef(&k, &v);
            const pg = row_i / rps;
            const sub = row_i % rps;
            const slab_id = n_slabs - 1 - pg; // reverse-order slabs to verify page LUT resolution
            page_lut[pg] = @intCast(slab_id);
            const dst_off = slab_id * 16384 + sub * 528;
            @memcpy(slab_bytes[dst_off .. dst_off + 528], std.mem.asBytes(r));
        }

        const cache_t = try api.newData(std.mem.sliceAsBytes(cache_rows).ptr, &.{ @intCast(visible), fp8_row_bytes }, .uint8);
        defer api.free(cache_t);
        const slab_t = try api.newData(slab_bytes.ptr, &.{ @intCast(n_slabs), 16384 }, .uint8);
        defer api.free(slab_t);
        const lut_t = try api.newData(page_lut.ptr, &.{@intCast(n_slabs)}, .int32);
        defer api.free(lut_t);

        for ([_]usize{ 1, 2, 4, 6, 8 }) |t| {
            const p0: c_int = @intCast(visible - t);
            const q_len = t * @as(usize, @intCast(n_heads)) * 256;
            const q_f32 = try alloc.alloc(f32, q_len);
            defer alloc.free(q_f32);
            const q_bf16 = try alloc.alloc(u16, q_len);
            defer alloc.free(q_bf16);
            for (q_f32, q_bf16) |*qf, *qb| {
                qf.* = mlp.bf((rng.float(f32) - 0.5) * 1.5);
                qb.* = @truncate(@as(u32, @bitCast(qf.*)) >> 16);
            }
            const ids_buf = try alloc.alloc(i32, t * idx.topk);
            defer alloc.free(ids_buf);
            for (0..t) |ti| {
                const row_ids = ids_buf[ti * idx.topk ..][0..idx.topk];
                const vis_ti = visible - (t - 1 - ti);
                for (row_ids, 0..) |*id, i| {
                    if (case.sparse) {
                        if (i >= 128 and i < 192) {
                            id.* = -1;
                        } else {
                            id.* = @intCast(rng.uintLessThan(usize, vis_ti));
                        }
                    } else {
                        id.* = if (i < vis_ti) @intCast(i) else -1;
                    }
                }
            }

            const q_t = try api.newData(q_bf16.ptr, &.{ @intCast(t), n_heads * 256 }, .bfloat16);
            defer api.free(q_t);
            const ids_t = try api.newData(ids_buf.ptr, &.{ @intCast(t), idx.topk }, .int32);
            defer api.free(ids_t);
            const start_t = try api.newData(&p0, &.{1}, .int32);
            defer api.free(start_t);
            const meta_v = [_]i32{ p0, 0, 0, @intCast(n_slabs), @intCast(n_slabs) };
            const meta_t = try api.newData(&meta_v, &.{meta_v.len}, .int32);
            defer api.free(meta_t);

            // Regular split + reduce
            var cfg: api.KernelConfig = .{};
            const kind = try attentionConfig(&cfg, @intCast(t), n_heads, true, p0, false);
            try std.testing.expectEqual(@as(usize, 3), kind);
            const parts = try api.launch2(try mlp.kernel(specs[3]), &.{ q_t, cache_t, ids_t, start_t }, &cfg);
            defer for (parts) |part| api.free(part);
            try reduceConfig(&cfg, @intCast(t), n_heads);
            const out_reg = try api.launchInto(try mlp.kernel(specs[4]), &parts, &cfg, api.none);
            defer api.free(out_reg);

            // Slab split + reduce
            const kind_slab = try attentionConfig(&cfg, @intCast(t), n_heads, true, p0, false);
            try std.testing.expectEqual(@as(usize, 3), kind_slab);
            const parts_slab = try api.launch2(try mlp.kernel(specs[8]), &.{ q_t, slab_t, lut_t, ids_t, meta_t }, &cfg);
            defer for (parts_slab) |part| api.free(part);
            try reduceConfig(&cfg, @intCast(t), n_heads);
            const out_slab = try api.launchInto(try mlp.kernel(specs[4]), &parts_slab, &cfg, api.none);
            defer api.free(out_slab);

            const got_reg = try api.data(u16, out_reg);
            const got_slab = try api.data(u16, out_slab);
            try std.testing.expectEqualSlices(u16, got_reg, got_slab);

            var max_diff: f32 = 0;
            for (0..t) |ti| {
                const vis_ti = @as(usize, @intCast(p0)) + ti + 1;
                const picks: ?[]const i32 = if (case.sparse) ids_buf[ti * idx.topk ..][0..idx.topk] else null;
                for (0..@intCast(n_heads)) |hi| {
                    const q_slice = q_f32[(ti * @as(usize, @intCast(n_heads)) + hi) * 256 ..][0..256];
                    const exp = attendRef(q_slice, cache_rows, vis_ti, picks);
                    const got_slice = got_reg[(ti * @as(usize, @intCast(n_heads)) + hi) * 256 ..][0..256];
                    for (exp, got_slice) |e, gb| {
                        const g: f32 = @bitCast(@as(u32, gb) << 16);
                        const d = @abs(e - g);
                        if (d > max_diff) max_diff = d;
                    }
                }
            }
            try std.testing.expect(max_diff <= 0.02);
        }
    }
}
