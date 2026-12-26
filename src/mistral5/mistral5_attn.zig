//! NoPE MQA on a contiguous byte cache: [capacity,576] sym_i8_gs16+f16 scales (trunk) or
//! [capacity,1024] BF16 (MTP when fp8_kv_cache=false). Long decode merges FP32 split numerators
//! before the single BF16 output rounding.
const std = @import("std");
const api = @import("../tensor/api.zig");
const A = api.Arr;
const mlp = @import("mistral5_mlp.zig");
const rep_stage = @import("../rep_stage.zig");

const idx = @import("mistral5_index.zig");
pub const fp8_row_bytes: c_int = layout.SlabLayout.fp8_row_bytes;
pub const bf16_row_bytes: c_int = layout.SlabLayout.bf16_row_bytes;

const msl = @import("msl.zig").attn;
pub const store_source = msl.store_source;
pub const attention_source = msl.attention_source;
pub const mma_source = msl.mma_source;
pub const store_slab_source = msl.store_slab_source;
pub const attention_slab_source = msl.attention_slab_source;
pub const mma_slab_source = msl.mma_slab_source;
pub const batch_wave = msl.batch_wave;
pub const store_batch_source = msl.store_batch_source;
pub const attention_batch_source = msl.attention_batch_source;
pub const specs = msl.specs;

/// Auto-detects head count (16 Nano / 32 Flash) from `q` and sym_i8_gs16 (576 B) vs BF16 (1024 B) from `cache`.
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

pub fn writeKvBatch(k: A, v: A, caches: []const A, kv_meta: A, fp8: bool) !void {
    if (caches.len < 2 or caches.len > batch_wave) return error.TensorShape;
    const k_dims = api.getShape(k);
    if (k_dims.len != 2 or k_dims[0] <= 0) return error.TensorShape;
    const t = k_dims[0];
    try mlp.check(k, .bfloat16, &.{ t, 256 });
    try mlp.check(v, .bfloat16, &.{ t, 256 });
    var dsts: [batch_wave]A = undefined;
    var cfg: api.KernelConfig = .{ .grid = .{ 128, t, 1 }, .group = .{ 32, 1, 1 } };
    for (0..batch_wave) |i| {
        const c = caches[@min(i, caches.len - 1)];
        dsts[i] = c;
        try cfg.addOutput(api.getShape(c), .uint8);
    }
    try cfg.addTemplate("FP8", .{ .boolean = fp8 });
    try api.launchInPlace(try mlp.kernel(specs[9]), &.{ k, v, kv_meta }, &cfg, &dsts);
}

/// Write K/V for a wave of 1..8 resident requests in one dispatch, then batch contiguous
/// attention runs (`split_batch` + shared `reduce`, or `single_batch`) directly into `out`.
pub fn attentionWave(
    q: A,
    k: A,
    v: A,
    caches: []const A,
    positions: []const c_int,
    row_counts: []const c_int,
    picks: []const ?A,
    kv_meta: A,
    out: A,
    row_off: c_int,
) !void {
    if (caches.len == 0 or caches.len > batch_wave or positions.len != caches.len or row_counts.len != caches.len or picks.len != caches.len) return error.TensorShape;
    const qv = try validateQuery(q);
    const out_dims = api.getShape(out);
    if (out_dims.len != 2 or out_dims[1] != qv.n_heads * 256 or api.dtype(out) != .bfloat16 or row_off < 0 or row_off > out_dims[0] - qv.t) return error.TensorShape;
    const c0_dims = api.getShape(caches[0]);
    if (c0_dims.len != 2) return error.TensorShape;
    const row_bytes = c0_dims[1];
    if (row_bytes != fp8_row_bytes and row_bytes != bf16_row_bytes) return error.TensorShape;
    const fp8 = row_bytes == fp8_row_bytes;
    var req_offs: [batch_wave]c_int = undefined;
    var total_rows: c_int = 0;
    for (0..caches.len) |i| {
        const c_dims = api.getShape(caches[i]);
        if (c_dims.len != 2 or c_dims[1] != row_bytes) return error.TensorShape;
        try idx.capacity(caches[i], row_bytes, positions[i], row_counts[i]);
        if (picks[i]) |ids| try mlp.check(ids, .int32, &.{ row_counts[i], idx.topk }) else if (positions[i] > idx.topk - row_counts[i]) return error.MissingIndices;
        req_offs[i] = total_rows;
        total_rows += row_counts[i];
    }
    if (total_rows != qv.t) return error.TensorShape;
    try mlp.check(k, .bfloat16, &.{ qv.t, 256 });
    try mlp.check(v, .bfloat16, &.{ qv.t, 256 });
    try mlp.check(kv_meta, .int32, &.{qv.t * 2});
    if (caches.len == 1) return attentionInto(q, k, v, caches[0], positions[0], picks[0], out, row_off);
    try writeKvBatch(k, v, caches, kv_meta, fp8);

    const view = @import("mistral5_model.zig").rows;
    const nax = @import("sushi_device").current().has(.matrix_g17);
    const Mode = enum { single, isolated, split };
    var modes: [batch_wave]Mode = undefined;
    for (0..caches.len) |i| {
        const t_i = row_counts[i];
        const p0 = positions[i];
        modes[i] = if (nax and @rem(qv.n_heads, 16) == 0 and t_i >= 16)
            .isolated
        else if (usesSplit(t_i, qv.n_heads, p0))
            (if (p0 < 255) .isolated else .split)
        else
            .single;
    }

    var i: usize = 0;
    while (i < caches.len) {
        const mode = modes[i];
        var j = i + 1;
        if (mode != .isolated) {
            while (j < caches.len and modes[j] == mode) : (j += 1) {}
        }
        const run_len = j - i;
        const r_start: usize = @intCast(req_offs[i]);
        const r_end: usize = if (j < caches.len) @intCast(req_offs[j]) else @intCast(qv.t);
        const run_rows: c_int = @intCast(r_end - r_start);
        const q_run = try view(q, r_start, r_end);
        defer api.free(q_run);
        const dst_run = try view(out, @intCast(@as(usize, @intCast(row_off)) + r_start), @intCast(@as(usize, @intCast(row_off)) + r_end));
        defer api.free(dst_run);

        if (run_len == 1) {
            const p0 = positions[i];
            const start = try api.newData(&p0, &.{1}, .int32);
            defer api.free(start);
            api.free(try dispatchCausal(false, q_run, caches[i], api.none, picks[i], start, .{p0}, run_rows, qv.n_heads, fp8, dst_run));
        } else {
            const meta_len = @as(usize, @intCast(run_rows)) * 4;
            var meta_stack: [batch_wave * 8 * 4]i32 = undefined;
            const heap_meta = if (meta_len > meta_stack.len) try std.heap.c_allocator.alloc(i32, meta_len) else null;
            defer if (heap_meta) |hm| std.heap.c_allocator.free(hm);
            const meta_buf = heap_meta orelse meta_stack[0..meta_len];
            var mr: usize = 0;
            for (0..run_len) |s| {
                const p0 = positions[i + s];
                const t_s: usize = @intCast(row_counts[i + s]);
                for (0..t_s) |lt| {
                    meta_buf[mr * 4 + 0] = @intCast(s);
                    meta_buf[mr * 4 + 1] = p0 + @as(c_int, @intCast(lt)) + 1;
                    meta_buf[mr * 4 + 2] = @intCast(lt);
                    meta_buf[mr * 4 + 3] = 0;
                    mr += 1;
                }
            }
            const meta_arr = try api.newData(meta_buf.ptr, &.{@intCast(meta_len)}, .int32);
            defer api.free(meta_arr);
            var inputs: [18]A = undefined;
            inputs[0] = q_run;
            for (0..batch_wave) |s| {
                const idx_s = i + @min(s, run_len - 1);
                inputs[1 + s] = caches[idx_s];
                inputs[9 + s] = picks[idx_s] orelse meta_arr;
            }
            inputs[17] = meta_arr;
            var cfg: api.KernelConfig = .{};
            if (mode == .split) {
                const splits: c_int = 16;
                const group_heads: c_int = if (!fp8) 1 else 2;
                cfg = .{ .grid = .{ @divExact(qv.n_heads, group_heads) * splits * 128, run_rows, 1 }, .group = .{ 128, 1, 1 } };
                try cfg.addOutput(&.{ run_rows, qv.n_heads, splits, 256 }, .float32);
                try cfg.addOutput(&.{ run_rows, qv.n_heads, splits, 2 }, .float32);
                try cfg.addTemplate("N_HEADS", .{ .int = qv.n_heads });
                try cfg.addTemplate("FP8", .{ .boolean = fp8 });
                const parts = try api.launch2(try mlp.kernel(specs[11]), &inputs, &cfg);
                defer for (parts) |part| api.free(part);
                try reduceConfig(&cfg, run_rows, qv.n_heads);
                api.free(try api.launchInto(try mlp.kernel(specs[4]), &parts, &cfg, dst_run));
            } else {
                try reduceConfig(&cfg, run_rows, qv.n_heads);
                if (fp8 and @rem(qv.n_heads, 16) == 0) {
                    cfg.grid[0] = @divExact(qv.n_heads, 16) * 256;
                } else if (fp8 and @rem(qv.n_heads, 2) == 0) {
                    cfg.grid[0] = @divExact(qv.n_heads, 2) * 256;
                }
                try cfg.addTemplate("FP8", .{ .boolean = fp8 });
                api.free(try api.launchInto(try mlp.kernel(specs[10]), &inputs, &cfg, dst_run));
            }
        }
        i = j;
    }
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

fn validateQuery(q: A) !struct { t: c_int, n_heads: c_int } {
    const q_dims = api.getShape(q);
    if (q_dims.len != 2 or q_dims[0] <= 0 or q_dims[1] <= 0 or @rem(q_dims[1], 256) != 0 or api.dtype(q) != .bfloat16) return error.TensorShape;
    const n_heads = @divExact(q_dims[1], 256);
    if (n_heads > 128) return error.TensorShape;
    return .{ .t = q_dims[0], .n_heads = n_heads };
}

fn dispatchAttention(comptime spec_base: usize, inputs: []const A, t: c_int, n_heads: c_int, fp8: bool, p0: c_int, dst: A) !A {
    var cfg: api.KernelConfig = .{};
    switch (try attentionConfig(&cfg, t, n_heads, fp8, p0, @import("sushi_device").current().has(.matrix_g17))) {
        inline 1, 2 => |i| return api.launchInto(try mlp.kernel(specs[spec_base + i - 1]), inputs, &cfg, dst),
        3 => {
            const parts = try api.launch2(try mlp.kernel(specs[spec_base + 2]), inputs, &cfg);
            defer for (parts) |part| api.free(part);
            try reduceConfig(&cfg, t, n_heads);
            return api.launchInto(try mlp.kernel(specs[4]), &parts, &cfg, dst);
        },
        else => unreachable,
    }
}

// Match single-token precision on each side of the first split row. KV and the
// page LUT stay absolute, while queries, explicit IDs and destinations are row-local.
fn dispatchCausal(
    comptime slab: bool,
    q: A,
    cache: A,
    page_lut: A,
    ids: ?A,
    meta: A,
    meta_v: [if (slab) 5 else 1]i32,
    t: c_int,
    n_heads: c_int,
    fp8: bool,
    dst: A,
) !A {
    const p0 = meta_v[0];
    const spec_base = if (slab) 6 else 1;
    if (p0 >= 255 or !usesSplit(t, n_heads, p0)) {
        const inputs = if (slab) [_]A{ q, cache, page_lut, ids orelse meta, meta } else [_]A{ q, cache, ids orelse meta, meta };
        const rep = rep_stage.enter(.dsa_attend);
        defer rep.end();
        return dispatchAttention(spec_base, &inputs, t, n_heads, fp8, p0, dst);
    }

    if (dst.ctx != null) try mlp.check(dst, .bfloat16, &.{ t, n_heads * 256 });
    const t_lo: c_int = 255 - p0;
    const t_hi: c_int = t - t_lo;
    var hi = meta_v;
    hi[0] = 255;
    const meta_hi = try api.newData(&hi, &.{hi.len}, .int32);
    defer api.free(meta_hi);

    const rows = @import("mistral5_model.zig").rows;
    var parts = [_]A{ api.none, api.none };
    defer for (parts) |part| api.free(part);
    for ([_]c_int{ t_lo, t_hi }, [_]A{ meta, meta_hi }, 0..) |count, start, i| {
        const off: usize = if (i == 0) 0 else @intCast(t_lo);
        const end = off + @as(usize, @intCast(count));
        const query = try rows(q, off, end);
        defer api.free(query);
        const picks = if (ids) |a| try rows(a, off, end) else api.none;
        defer api.free(picks);
        const out = if (dst.ctx != null) try rows(dst, off, end) else api.none;
        defer api.free(out);
        const indices = if (ids != null) picks else start;
        const inputs = if (slab) [_]A{ query, cache, page_lut, indices, start } else [_]A{ query, cache, indices, start };
        parts[i] = try dispatchAttention(spec_base, &inputs, count, n_heads, fp8, if (i == 0) p0 else hi[0], out);
    }
    return if (dst.ctx != null) api.retain(dst) else api.concat(&parts, 0);
}

fn attentionImpl(q: A, k: A, v: A, cache: A, p0: c_int, picks: ?A, dst: A) !A {
    const qv = try validateQuery(q);
    if (picks) |ids| try mlp.check(ids, .int32, &.{ qv.t, idx.topk }) else if (p0 > idx.topk - qv.t) return error.MissingIndices;
    const start = try writeKvStart(k, v, cache, p0, qv.t);
    defer api.free(start);
    const fp8 = api.getShape(cache)[1] == fp8_row_bytes;
    return dispatchCausal(false, q, cache, api.none, picks, start, .{p0}, qv.t, qv.n_heads, fp8, dst);
}

fn reduceConfig(cfg: *api.KernelConfig, t: c_int, n_heads: c_int) !void {
    cfg.* = .{ .grid = .{ n_heads * 256, t, 1 }, .group = .{ 256, 1, 1 } };
    try cfg.addOutput(&.{ t, n_heads * 256 }, .bfloat16);
    try cfg.addTemplate("N_HEADS", .{ .int = n_heads });
}

fn usesSplit(t: c_int, n_heads: c_int, p0: c_int) bool {
    return @rem(n_heads, 16) == 0 and t < 16 and p0 + t >= 256;
}

fn attentionConfig(cfg: *api.KernelConfig, t: c_int, n_heads: c_int, fp8: bool, p0: c_int, nax: bool) !usize {
    const mma = nax and @rem(n_heads, 16) == 0 and t >= 16;
    const split = usesSplit(t, n_heads, p0);
    if (split) {
        const splits: c_int = 16;
        // Keep max 2 heads per threadgroup so register pressure stays low for high occupancy.
        const group_heads: c_int = if (!fp8 or (!nax and t == 1 and n_heads <= 16)) 1 else 2;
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
    const qv = try validateQuery(q);
    if (ids) |id_arr| try mlp.check(id_arr, .int32, &.{ qv.t, idx.topk }) else if (mode != 0 or p0 > idx.topk - qv.t) return error.MissingIndices;
    const meta_v = [_]i32{ p0, mode, lut_off, max_pages, n_slabs };
    const meta_arr = try api.newData(&meta_v, &.{meta_v.len}, .int32);
    defer api.free(meta_arr);
    return dispatchCausal(true, q, slab_pool, page_lut, ids, meta_arr, meta_v, qv.t, qv.n_heads, fp8, dst);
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
        try writeKvSlab(k1, k1, slab_pool, &phys0, 0, @intCast(layout.SlabLayout.init(fp8).rows_per_slab), 1, fp8);
        // 2. Single-pass MQA (`t=1, p0=0`).
        const y_single = try attentionSlab(q1, slab_pool, page_lut, null, 0, 0, 0, 1, 1, fp8, api.none);
        defer api.free(y_single);
        try api.evalAll(&.{y_single});
        // 3. Split MQA + reduce (`t=1, p0=256`, plus `t=3` and `t=6` head-grouping variants for INT8).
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

const layout = @import("mistral5_slab_layout.zig");
pub const Row = layout.Row;
pub const packRef = layout.packRef;
pub const Bf16Row = struct { k: [256]f32, v: [256]f32 };

pub fn packBf16Ref(k: *const [256]f32, v: *const [256]f32) Bf16Row {
    var row: Bf16Row = undefined;
    for (&row.k, k) |*d, s| d.* = mlp.bf(s);
    for (&row.v, v) |*d, s| d.* = mlp.bf(s);
    return row;
}

/// Single head INT8 KV, explicit subset when picks are supplied.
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

fn partialRefImpl(comptime RowT: type, q: *const [256]f32, cache: []const RowT, visible: usize, picks: ?[]const i32, first: usize, stride: usize) Partial {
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
        for (q, 0..) |a, i| {
            const kv = if (RowT == Row) @as(f32, @floatFromInt(row.k[i])) * @as(f32, row.k_scales[i / 16]) else row.k[i];
            s += mlp.bf(a) * kv;
        }
        s /= 16;
        const next = @max(m, s);
        const a = if (z > 0) @exp(m - next) else 0;
        const b = @exp(s - next);
        for (&y, 0..) |*r, i| {
            const vv = if (RowT == Row) @as(f32, @floatFromInt(row.v[i])) * @as(f32, row.v_scales[i / 16]) else row.v[i];
            r.* = r.* * a + b * vv;
        }
        z = z * a + b;
        m = next;
    }
    return .{ .y = y, .m = m, .z = z };
}

fn partialRef(q: *const [256]f32, cache: []const Row, visible: usize, picks: ?[]const i32, first: usize, stride: usize) Partial {
    return partialRefImpl(Row, q, cache, visible, picks, first, stride);
}

/// Single head BF16 KV (MTP when fp8_kv_cache=false), explicit subset when picks are supplied.
pub fn attendBf16Ref(q: *const [256]f32, cache: []const Bf16Row, visible: usize, picks: ?[]const i32) [256]f32 {
    return partialRefImpl(Bf16Row, q, cache, visible, picks, 0, 1).finish();
}

test "mistral5 NoPE sym_i8_gs16 and BF16 row scales, causal mask and sparse gather" {
    var k: [256]f32 = @splat(0);
    var v: [256]f32 = @splat(0);
    k[128] = 127;
    k[16] = 1e-6; // underflows f16(peak / 127) to 0 -> must emit zero scale and zero codes (no NaN/Inf).
    v[0] = 2;
    const a = packRef(&k, &v);
    const a_bf = packBf16Ref(&k, &v);
    try std.testing.expectEqual(576, @sizeOf(Row));
    try std.testing.expectEqual(@as(f16, 0), a.k_scales[0]);
    try std.testing.expectEqual(@as(f16, 0), a.k_scales[1]);
    for (a.k[16..32]) |q| try std.testing.expectEqual(@as(i8, 0), q);
    try std.testing.expectEqual(@as(f16, 1), a.k_scales[8]);
    try std.testing.expectEqual(@as(i8, 127), a.k[128]);
    try std.testing.expectEqual(@as(f16, 0), a.v_scales[1]);
    try std.testing.expectEqual(@as(f16, @floatCast(@as(f32, 2.0 / 127.0))), a.v_scales[0]);
    k[16] = 0;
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
    // Non-NAX split-MQA launch geometry: n_heads=16, t=1, fp8=true uses group_heads=1 (16*16*128),
    // while n_heads=32, t=1 and n_heads=16, t=2 keep group_heads=2.
    const non_nax_cases = [_]struct { t: c_int, heads: c_int, p0: c_int, expected_grid_x: c_int }{
        .{ .t = 1, .heads = 16, .p0 = 255, .expected_grid_x = 16 * 16 * 128 },
        .{ .t = 1, .heads = 32, .p0 = 255, .expected_grid_x = 16 * 16 * 128 },
        .{ .t = 2, .heads = 16, .p0 = 254, .expected_grid_x = 8 * 16 * 128 },
    };
    for (non_nax_cases) |c| {
        var cfg: api.KernelConfig = .{};
        const selected = specs[try attentionConfig(&cfg, c.t, c.heads, true, c.p0, false)];
        try std.testing.expectEqualStrings("sushi_m5_sparse_mqa_split", selected.name);
        try std.testing.expectEqual([3]c_int{ c.expected_grid_x, c.t, 1 }, cfg.grid);
        try std.testing.expectEqual([3]c_int{ 128, 1, 1 }, cfg.group);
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

test "mistral5_attn direct row writes match concatenated INT8 and BF16 attention" {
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
    const rps: usize = layout.SlabLayout.fp8_rows_per_slab;

    for ([_]struct { visible: usize, sparse: bool }{
        .{ .visible = 300, .sparse = false },
        .{ .visible = 2100, .sparse = true },
    }) |case| {
        const visible = case.visible;
        const n_slabs: usize = (visible + rps - 1) / rps;
        const cache_rows = try alloc.alloc(Row, visible);
        defer alloc.free(cache_rows);
        const decoded_rows = try alloc.alloc(Bf16Row, visible);
        defer alloc.free(decoded_rows);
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
            var dr = &decoded_rows[row_i];
            for (0..256) |i| {
                dr.k[i] = @as(f32, @floatFromInt(r.k[i])) * @as(f32, r.k_scales[i / 16]);
                dr.v[i] = @as(f32, @floatFromInt(r.v[i])) * @as(f32, r.v_scales[i / 16]);
            }
            const pg = row_i / rps;
            const sub = row_i % rps;
            const slab_id = n_slabs - 1 - pg; // reverse-order slabs to verify page LUT resolution
            page_lut[pg] = @intCast(slab_id);
            const dst_off = slab_id * 16384 + sub * 576;
            @memcpy(slab_bytes[dst_off .. dst_off + 576], std.mem.asBytes(r));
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
                    const exp = attendBf16Ref(q_slice, decoded_rows, vis_ti, picks);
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

test "mistral5_attn attentionWave matches serial attention across mixed single, split, and sparse slots" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();

    const alloc = std.testing.allocator;
    const n_heads: c_int = 16;
    // Partial wave (4 < 8): slot 0 single dense (p0=12), slot 1..2 contiguous split (p0=260, p0=310), slot 3 sparse split (p0=2060).
    const positions = [_]c_int{ 12, 260, 310, 2060 };
    const row_counts = [_]c_int{ 2, 1, 3, 2 };
    const total_rows: usize = 8;
    const max_cap: usize = 2070;

    var rng_s = std.Random.DefaultPrng.init(0x57a1_2026);
    const rng = rng_s.random();

    var caches_ser: [4]A = undefined;
    var caches_wave: [4]A = undefined;
    var n_init: usize = 0;
    defer for (0..n_init) |i| {
        api.free(caches_ser[i]);
        api.free(caches_wave[i]);
    };
    const cache_bytes = try alloc.alloc(u8, max_cap * fp8_row_bytes);
    defer alloc.free(cache_bytes);
    for (0..4) |s_idx| {
        @memset(cache_bytes, 0);
        const cap_rows: usize = @intCast(positions[s_idx] + row_counts[s_idx] + 2);
        const k_init = try alloc.alloc(u16, @as(usize, @intCast(positions[s_idx])) * 256);
        defer alloc.free(k_init);
        const v_init = try alloc.alloc(u16, @as(usize, @intCast(positions[s_idx])) * 256);
        defer alloc.free(v_init);
        for (k_init, v_init) |*kb, *vb| {
            kb.* = @truncate(@as(u32, @bitCast(mlp.bf((rng.float(f32) - 0.5) * 1.2))) >> 16);
            vb.* = @truncate(@as(u32, @bitCast(mlp.bf((rng.float(f32) - 0.5) * 1.2))) >> 16);
        }
        caches_ser[s_idx] = try api.zeros(&.{ @intCast(cap_rows), fp8_row_bytes }, .uint8);
        caches_wave[s_idx] = try api.zeros(&.{ @intCast(cap_rows), fp8_row_bytes }, .uint8);
        n_init += 1;
        const kt = try api.newData(k_init.ptr, &.{ positions[s_idx], 256 }, .bfloat16);
        defer api.free(kt);
        const vt = try api.newData(v_init.ptr, &.{ positions[s_idx], 256 }, .bfloat16);
        defer api.free(vt);
        try writeKv(kt, vt, caches_ser[s_idx], 0);
        try writeKv(kt, vt, caches_wave[s_idx], 0);
    }

    const q_buf = try alloc.alloc(u16, total_rows * @as(usize, @intCast(n_heads)) * 256);
    defer alloc.free(q_buf);
    const k_buf = try alloc.alloc(u16, total_rows * 256);
    defer alloc.free(k_buf);
    const v_buf = try alloc.alloc(u16, total_rows * 256);
    defer alloc.free(v_buf);
    for (q_buf) |*b| b.* = @truncate(@as(u32, @bitCast(mlp.bf((rng.float(f32) - 0.5) * 1.5))) >> 16);
    for (k_buf, v_buf) |*kb, *vb| {
        kb.* = @truncate(@as(u32, @bitCast(mlp.bf((rng.float(f32) - 0.5) * 1.2))) >> 16);
        vb.* = @truncate(@as(u32, @bitCast(mlp.bf((rng.float(f32) - 0.5) * 1.2))) >> 16);
    }
    const q_all = try api.newData(q_buf.ptr, &.{ @intCast(total_rows), n_heads * 256 }, .bfloat16);
    defer api.free(q_all);
    const k_all = try api.newData(k_buf.ptr, &.{ @intCast(total_rows), 256 }, .bfloat16);
    defer api.free(k_all);
    const v_all = try api.newData(v_buf.ptr, &.{ @intCast(total_rows), 256 }, .bfloat16);
    defer api.free(v_all);

    var picks: [4]?A = .{ null, null, null, null };
    defer for (picks) |p| if (p) |a| api.free(a);
    const ids_buf = try alloc.alloc(i32, @as(usize, @intCast(row_counts[3])) * idx.topk);
    defer alloc.free(ids_buf);
    for (0..@intCast(row_counts[3])) |r| {
        const vis: usize = @intCast(positions[3] + @as(c_int, @intCast(r)) + 1);
        for (0..idx.topk) |j| ids_buf[r * idx.topk + j] = @intCast((j * 7 + r * 13) % vis);
    }
    picks[3] = try api.newData(ids_buf.ptr, &.{ row_counts[3], idx.topk }, .int32);

    var kv_meta_buf: [total_rows * 2]i32 = undefined;
    var row_off: usize = 0;
    for (0..4) |s_idx| {
        for (0..@intCast(row_counts[s_idx])) |r| {
            kv_meta_buf[row_off * 2 + 0] = @intCast(s_idx);
            kv_meta_buf[row_off * 2 + 1] = positions[s_idx] + @as(c_int, @intCast(r));
            row_off += 1;
        }
    }
    const kv_meta = try api.newData(&kv_meta_buf, &.{@intCast(kv_meta_buf.len)}, .int32);
    defer api.free(kv_meta);

    const out_wave = try api.zeros(&.{ @intCast(total_rows), n_heads * 256 }, .bfloat16);
    defer api.free(out_wave);
    try attentionWave(q_all, k_all, v_all, &caches_wave, &positions, &row_counts, &picks, kv_meta, out_wave, 0);

    const out_ser = try api.zeros(&.{ @intCast(total_rows), n_heads * 256 }, .bfloat16);
    defer api.free(out_ser);
    const view = @import("mistral5_model.zig").rows;
    row_off = 0;
    for (0..4) |s_idx| {
        const rc: usize = @intCast(row_counts[s_idx]);
        const qs = try view(q_all, row_off, row_off + rc);
        defer api.free(qs);
        const ks = try view(k_all, row_off, row_off + rc);
        defer api.free(ks);
        const vs = try view(v_all, row_off, row_off + rc);
        defer api.free(vs);
        try attentionInto(qs, ks, vs, caches_ser[s_idx], positions[s_idx], picks[s_idx], out_ser, @intCast(row_off));
        row_off += rc;
    }

    try std.testing.expectEqualSlices(u16, try api.data(u16, out_ser), try api.data(u16, out_wave));
    for (0..4) |s_idx| {
        try std.testing.expectEqualSlices(u8, try api.data(u8, caches_ser[s_idx]), try api.data(u8, caches_wave[s_idx]));
    }
}

test "mistral5_attn: bit-identical causal rows across p0=254 t=1..4 boundary (dense, slab and wave)" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();

    const width = 16 * 256;
    const rows = @import("mistral5_model.zig").rows;
    // exp(-18) rounds to zero in the half softmax weights but survives the split reduction.
    var queries: [4 * width]u16 = @splat(0);
    queries[0] = 0x4180; // BF16 16
    const q = try api.newData(&queries, &.{ 4, width }, .bfloat16);
    defer api.free(q);
    const kv = try api.zeros(&.{ 4, 256 }, .bfloat16);
    defer api.free(kv);
    var k: [256]f32 = @splat(0);
    var v: [256]f32 = @splat(0);
    k[0] = -18;
    v[0] = 1;
    const first = packRef(&k, &v);
    var cache_bytes: [258 * fp8_row_bytes]u8 = @splat(0);
    @memcpy(cache_bytes[0..fp8_row_bytes], std.mem.asBytes(&first));
    const cache = try api.newData(&cache_bytes, &.{ 258, fp8_row_bytes }, .uint8);
    defer api.free(cache);
    var pages: [layout.SlabLayout.init(true).pagesForRows(258)]i32 = undefined;
    for (&pages, 0..) |*page, i| page.* = @intCast(i);
    var pool_bytes: [pages.len * 16384]u8 = @splat(0);
    @memcpy(pool_bytes[0..fp8_row_bytes], std.mem.asBytes(&first));
    const pool = try api.newData(&pool_bytes, &.{ pages.len, 16384 }, .uint8);
    defer api.free(pool);
    const lut = try api.newData(&pages, &.{pages.len}, .int32);
    defer api.free(lut);

    var expected: [4 * width]u16 = undefined;
    for (0..4) |i| {
        const query = try rows(q, i, i + 1);
        defer api.free(query);
        const pair = try rows(kv, i, i + 1);
        defer api.free(pair);
        const pos: c_int = @intCast(254 + i);
        const dense = try attention(query, pair, pair, cache, pos, null);
        defer api.free(dense);
        const slab = try attentionSlab(query, pool, lut, null, pos, 0, 0, pages.len, pages.len, true, api.none);
        defer api.free(slab);
        const row = expected[i * width ..][0..width];
        @memcpy(row, try api.data(u16, dense));
        try std.testing.expectEqualSlices(u16, row, try api.data(u16, slab));
    }
    // Two split slots precede the boundary slot, forcing a nonzero query and output offset.
    const left = try api.newData(&cache_bytes, &.{ 258, fp8_row_bytes }, .uint8);
    defer api.free(left);
    const right = try api.newData(&cache_bytes, &.{ 258, fp8_row_bytes }, .uint8);
    defer api.free(right);
    const prefix = try rows(q, 1, 3);
    defer api.free(prefix);
    const wave_q = try api.concat(&.{ prefix, q }, 0);
    defer api.free(wave_q);
    const wave_kv = try api.zeros(&.{ 6, 256 }, .bfloat16);
    defer api.free(wave_kv);
    const meta = [_]i32{ 0, 255, 1, 256, 2, 254, 2, 255, 2, 256, 2, 257 };
    for (1..5) |t| {
        const query = try rows(q, 0, t);
        defer api.free(query);
        const pair = try rows(kv, 0, t);
        defer api.free(pair);
        const count: c_int = @intCast(t);
        const single = try api.zeros(&.{ count, width }, .bfloat16);
        defer api.free(single);
        const single_rows = [_]i32{ 0, 254, 0, 255, 0, 256, 0, 257 };
        const single_meta = try api.newData(&single_rows, &.{count * 2}, .int32);
        defer api.free(single_meta);
        try attentionWave(query, pair, pair, &.{cache}, &.{254}, &.{count}, &.{null}, single_meta, single, 0);
        try std.testing.expectEqualSlices(u16, expected[0 .. t * width], try api.data(u16, single));

        const qs = try rows(wave_q, 0, t + 2);
        defer api.free(qs);
        const pairs = try rows(wave_kv, 0, t + 2);
        defer api.free(pairs);
        const kv_meta = try api.newData(&meta, &.{(count + 2) * 2}, .int32);
        defer api.free(kv_meta);
        const mixed = try api.zeros(&.{ count + 3, width }, .bfloat16);
        defer api.free(mixed);
        const picks = try api.zeros(&.{ count, idx.topk }, .int32);
        defer api.free(picks);
        try attentionWave(qs, pairs, pairs, &.{ left, right, cache }, &.{ 255, 256, 254 }, &.{ 1, 1, count }, &.{ null, null, picks }, kv_meta, mixed, 1);
        const result = try api.data(u16, mixed);
        try std.testing.expectEqualSlices(u16, expected[width .. 3 * width], result[width .. 3 * width]);
        try std.testing.expectEqualSlices(u16, expected[0 .. t * width], result[3 * width ..]);

        if (t != 2 and t != 4) continue;
        const dense = try attention(query, pair, pair, cache, 254, null);
        defer api.free(dense);
        const slab = try attentionSlab(query, pool, lut, null, 254, 0, 0, pages.len, pages.len, true, api.none);
        defer api.free(slab);
        try std.testing.expectEqualSlices(u16, expected[0 .. t * width], try api.data(u16, dense));
        try std.testing.expectEqualSlices(u16, expected[0 .. t * width], try api.data(u16, slab));
    }

    // Reverse each causal list so reusing the prefix IDs drops the suffix's last pick.
    var packed_ids: [4][idx.topk]i32 = @splat(@splat(-1));
    for (&packed_ids, 0..) |*list, i| {
        for (0..255 + i) |j| {
            const logical = 254 + i - j;
            const addr = layout.SlabLayout.init(true).logicalToPageSub(@intCast(logical));
            list[j] = layout.SlabLayout.packPhysRow(addr.page_id, addr.sub_row);
        }
    }
    const ids = try api.newData(&packed_ids, &.{ 4, idx.topk }, .int32);
    defer api.free(ids);
    const dst = try api.zeros(&.{ 4, width }, .bfloat16);
    defer api.free(dst);
    const joined = try attentionSlab(q, pool, lut, ids, 254, 1, 0, pages.len, pages.len, true, dst);
    defer api.free(joined);
    try std.testing.expectEqualSlices(u16, &expected, try api.data(u16, dst));
}
