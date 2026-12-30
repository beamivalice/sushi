//! Hy4.1-flash's vision tower and merger (docs/hy4-flash-arch.md#vision-tower-and-merger):
//! 16x16 patch embedding with learned position table bilinearly resampled to the grid,
//! 27 pre-norm ViT blocks (LayerNorm with bias, full MHA with biases and no RoPE, tanh-GELU MLP),
//! then RMSNorm, 2x2 stride-2 conv as linear, tanh GELU, 1x1 conv, and row-closing image newline.
//! Zero-MLX Cooler implementation supporting both BF16/F32 and `FAST8` (`I8 [N, K_pad]` + `F16 [K_pad/128, N]`)
//! per-layer vision linears (`vision_quant` MLX-affine path removed).
const std = @import("std");
const api = @import("../tensor/api.zig");
const Ops = @import("../tensor_ops.zig").Ops;
const fast8_dense = @import("../fast8_dense.zig");
const model_weights = @import("../model_weights.zig");
const hy4_config = @import("hy4_config.zig");
const fwd = @import("hy4_forward.zig");
const types = @import("hy4_forward_types.zig");
const log = @import("../log.zig");
const io_util = @import("../io_util.zig");
const matmul = @import("../tensor/matmul.zig");
const pool_class = @import("../tensor/pool_class.zig");
const Arr = api.Arr;

const eps: f32 = 1e-5;
pub const attn_query_rows: u32 = hy4_config.vision_attn_query_rows;
pub const mlp_chunk_rows: u32 = hy4_config.vision_mlp_rows;

fn mulU64(a: u64, b: u64) !u64 {
    return std.math.mul(u64, a, b);
}

fn addU64(a: u64, b: u64) !u64 {
    return std.math.add(u64, a, b);
}

fn mul3(a: u64, b: u64, c: u64) !u64 {
    return mulU64(try mulU64(a, b), c);
}

fn mul4(a: u64, b: u64, c: u64, d: u64) !u64 {
    return mulU64(try mul3(a, b, c), d);
}

/// Engine pool bytes an encode of a `grid_h` x `grid_w` image holds beyond the resident tower,
/// attention by `attn_rows` query rows (BF16/F32 path only; affine `vision_quant` removed).
pub fn encodeHeldBytes(v: hy4_config.Vision, attn_rows: u64, grid_h: u64, grid_w: u64) !u64 {
    const n = try mulU64(grid_h, grid_w);
    if (n == 0) return 0;
    if (v.heads == 0 or v.merge == 0 or attn_rows == 0) return error.Overflow;
    const d: u64 = v.hidden;
    const i: u64 = v.inter;
    const h: u64 = v.heads;
    const hd = d / h;
    const feat: u64 = try mul3(3, v.patch, v.patch);
    const merge2 = try mulU64(v.merge, v.merge);
    const cells = n / merge2;
    const dm = try mulU64(d, merge2);
    const out: u64 = v.out_hidden;
    const nd = try mulU64(n, d);
    const nd4 = try mulU64(4, nd);
    const pos_rows = @min(@as(u64, mlp_chunk_rows), n);
    const mlp_rows = @min(@as(u64, mlp_chunk_rows), n);
    const merger_rows = @max(@as(u64, 1), @min(@as(u64, mlp_chunk_rows), cells));
    var r: Replay = .{};
    // Embedding: scoped patch linear, chunked position taps, their sum; stream x stays.
    var e = r.mark();
    try r.affineScoped(n, feat, d);
    {
        var p = r.mark();
        const pfull = n / pos_rows;
        const prem = n % pos_rows;
        const pchunks = pfull + @intFromBool(prem > 0);
        if (pfull > 0) {
            const pfull_u32 = std.math.cast(u32, pfull) orelse return error.Overflow;
            try r.repeatPosChunk(pos_rows, d, pfull_u32);
        }
        if (prem > 0) try r.repeatPosChunk(prem, d, 1);
        if (pchunks > 1) try r.make(nd4, 1);
        r.release(&p);
    }
    try r.make(nd4, 1);
    r.release(&e);
    // Block attention phase: norm1 dropped right after q/k/v; q/k/v/outs dropped before o_proj;
    // attention scope dropped completely before MLP.
    var ba = r.mark();
    {
        var qkv = r.mark();
        try r.make(try mulU64(4, d), 2);
        try r.make(nd4, 1);
        for (0..3) |_| try r.affineScoped(n, d, d);
        r.releaseLastN(&qkv, 3);
        try r.make(4, 1);
        const rows = @min(attn_rows, n);
        const full = n / rows;
        const rem = n % rows;
        const chunks = full + @intFromBool(rem > 0);
        if (full > 0) {
            const full_u32 = std.math.cast(u32, full) orelse return error.Overflow;
            try r.repeatScratchAndKeep(try mul4(4, h, rows, n), 2, try mul4(4, h, rows, hd), full_u32);
        }
        if (rem > 0) try r.repeatScratchAndKeep(try mul4(4, h, rem, n), 2, try mul4(4, h, rem, hd), 1);
        if (chunks > 1) try r.make(nd4, 1);
        try r.make(nd4, 1);
        r.release(&qkv);
    }
    try r.affineScoped(n, d, d);
    try r.make(nd4, 1);
    r.release(&ba);
    try r.drop(nd4);
    // Block MLP phase: row-chunked over mlp_rows, token-independent.
    var bm = r.mark();
    const mfull = n / mlp_rows;
    const mrem = n % mlp_rows;
    const mchunks = mfull + @intFromBool(mrem > 0);
    if (mfull > 0) {
        const mfull_u32 = std.math.cast(u32, mfull) orelse return error.Overflow;
        try r.repeatMlpChunk(mlp_rows, d, i, mfull_u32);
    }
    if (mrem > 0) try r.repeatMlpChunk(mrem, d, i, 1);
    if (mchunks > 1) try r.make(nd4, 1);
    r.release(&bm);
    try r.drop(nd4);
    // Merger, in the forward's scope beside x, row-chunked over merger_rows.
    try r.make(try mulU64(4, d), 1);
    try r.make(nd4, 2);
    if (cells > 0) {
        var mo = r.mark();
        const cfull = cells / merger_rows;
        const crem = cells % merger_rows;
        const cchunks = cfull + @intFromBool(crem > 0);
        if (cfull > 0) {
            const cfull_u32 = std.math.cast(u32, cfull) orelse return error.Overflow;
            try r.repeatMergerChunk(merger_rows, dm, out, cfull_u32);
        }
        if (crem > 0) try r.repeatMergerChunk(crem, dm, out, 1);
        if (cchunks > 1) try r.make(try mul3(4, cells, out), 1);
        r.release(&mo);
    }
    try r.make(try mulU64(4, out), 1);
    const merged_cols = try addU64(grid_w / v.merge, 1);
    try r.make(try mul4(4, grid_h / v.merge, merged_cols, out), 1);
    return try r.held();
}

/// Pool buffer high-water mark replay by size class across an encode.
const Replay = struct {
    const Made = struct { bytes: u64, k: u32 };
    now: [pool_class.classes]u32 = @splat(0),
    most: [pool_class.classes]u32 = @splat(0),
    made: [64]Made = undefined,
    count: usize = 0,

    fn classOfChecked(bytes: u64) !usize {
        const len = std.math.cast(usize, bytes) orelse return error.Overflow;
        const c = pool_class.classOf(len);
        if (c >= pool_class.classes) return error.Overflow;
        return c;
    }

    fn make(r: *Replay, bytes: u64, k: u32) !void {
        std.debug.assert(r.count < r.made.len);
        const c = try classOfChecked(bytes);
        r.now[c] = try std.math.add(u32, r.now[c], k);
        r.most[c] = @max(r.most[c], r.now[c]);
        r.made[r.count] = .{ .bytes = bytes, .k = k };
        r.count += 1;
    }

    fn repeatScratchAndKeep(r: *Replay, scratch_bytes: u64, scratch_k: u32, keep_bytes: u64, count: u32) !void {
        if (count == 0) return;
        const cs = try classOfChecked(scratch_bytes);
        const ck = try classOfChecked(keep_bytes);
        const extra: u32 = if (cs == ck) count - 1 else 0;
        const peak = try std.math.add(u32, try std.math.add(u32, r.now[cs], scratch_k), extra);
        r.most[cs] = @max(r.most[cs], peak);
        try r.make(keep_bytes, count);
    }

    fn free(r: *Replay, bytes: u64, k: u32) void {
        const c = pool_class.classOf(@intCast(bytes));
        std.debug.assert(c < pool_class.classes);
        r.now[c] -= k;
        r.count -= 1;
    }

    fn drop(r: *Replay, bytes: u64) !void {
        const c = try classOfChecked(bytes);
        std.debug.assert(r.now[c] >= 1);
        r.now[c] -= 1;
    }

    fn mark(r: *const Replay) usize {
        return r.count;
    }

    fn release(r: *Replay, at: *usize) void {
        const last = r.made[r.count - 1];
        while (r.count > at.*) {
            const m = r.made[r.count - 1];
            r.free(m.bytes, m.k);
        }
        const c = pool_class.classOf(@intCast(last.bytes));
        std.debug.assert(c < pool_class.classes);
        r.now[c] += last.k;
        r.made[r.count] = last;
        r.count += 1;
    }

    fn releaseLastN(r: *Replay, at: *usize, keep_n: usize) void {
        var kept: [4]Made = undefined;
        std.debug.assert(keep_n <= kept.len and r.count >= at.* + keep_n);
        for (0..keep_n) |ki| kept[ki] = r.made[r.count - keep_n + ki];
        while (r.count > at.*) {
            const m = r.made[r.count - 1];
            r.free(m.bytes, m.k);
        }
        for (kept[0..keep_n]) |m| {
            const c = pool_class.classOf(@intCast(m.bytes));
            std.debug.assert(c < pool_class.classes);
            r.now[c] += m.k;
            r.made[r.count] = m;
            r.count += 1;
        }
    }

    fn affineScoped(r: *Replay, rows: u64, in: u64, out: u64) !void {
        var m = r.mark();
        try r.affine(rows, in, out);
        r.release(&m);
    }

    fn geluScoped(r: *Replay, len: u64) !void {
        var m = r.mark();
        try r.gelu(len);
        r.release(&m);
    }

    fn repeatPosChunk(r: *Replay, rows: u64, d: u64, count: u32) !void {
        if (count == 0) return;
        const keep = try mul3(4, rows, d);
        if (count > 1) try r.make(keep, count - 1);
        var m = r.mark();
        try r.make(try mulU64(16, rows), 2);
        try r.make(try mul3(8, rows, d), 1);
        try r.make(try mul3(16, rows, d), 2);
        try r.make(keep, 1);
        r.release(&m);
    }

    fn repeatMlpChunk(r: *Replay, rows: u64, d: u64, inter: u64, count: u32) !void {
        if (count == 0) return;
        const keep = try mul3(4, rows, d);
        if (count > 1) try r.make(keep, count - 1);
        var m = r.mark();
        try r.make(try mulU64(4, d), 2);
        try r.make(keep, 1);
        try r.affineScoped(rows, d, inter);
        try r.geluScoped(try mulU64(rows, inter));
        try r.affineScoped(rows, inter, d);
        try r.make(keep, 1);
        r.release(&m);
    }

    fn repeatMergerChunk(r: *Replay, rows: u64, dm: u64, out: u64, count: u32) !void {
        if (count == 0) return;
        const keep = try mul3(4, rows, out);
        if (count > 1) try r.make(keep, count - 1);
        var m = r.mark();
        try r.affineScoped(rows, dm, dm);
        try r.geluScoped(try mulU64(rows, dm));
        try r.affineScoped(rows, dm, out);
        r.release(&m);
    }

    fn affine(r: *Replay, rows: u64, in: u64, out: u64) !void {
        try r.make(try mul3(2, rows, in), 1);
        try r.make(try mul3(2, rows, out), 1);
        const rows_u = std.math.cast(usize, rows) orelse return error.Overflow;
        const out_u = std.math.cast(usize, out) orelse return error.Overflow;
        const in_u = std.math.cast(usize, in) orelse return error.Overflow;
        if (rows_u >= 4 and out_u > 0 and in_u > 0) {
            if (out_u > std.math.maxInt(usize) - 63 or in_u > std.math.maxInt(usize) - 1024) return error.Overflow;
            _ = try mulU64(@max(in_u, 3), try mul3(4, rows, out));
        }
        const parts = matmul.splitKNaxPartialsBytesMost(rows_u, out_u, in_u);
        if (parts > 0) try r.make(parts, 1);
        try r.make(try mul3(4, rows, out), 1);
        try r.make(try mulU64(4, out), 1);
        try r.make(try mul3(4, rows, out), 1);
    }

    fn gelu(r: *Replay, len: u64) !void {
        try r.make(try mulU64(4, len), 7);
        try r.make(4, 2);
    }

    fn held(r: *const Replay) !u64 {
        var sum: u64 = 0;
        for (r.most, 0..) |k, c| {
            const term = try std.math.mul(u64, k, pool_class.classBytes(c));
            sum = try std.math.add(u64, sum, term);
        }
        return sum;
    }
};

const Proj = types.VisionProj;
const Block = types.VisionBlock;

/// Leak-safe optional stage capture (mirrors #1446 `VisionStages` error hygiene: clears handles on error
/// and frees only populated slots on `deinit`).
pub const Stages = types.VisionStages;
pub const Tower = types.VisionTower;

pub fn towerInit(gpa: std.mem.Allocator, v: hy4_config.Vision, w: *const model_weights.Weights) !Tower {
    const blocks = try gpa.alloc(Block, v.layers);
    errdefer gpa.free(blocks);
    const l = "vit.layers.{d}.";
    for (blocks, 0..) |*b, i| b.* = .{
        .norm1_w = try get(w, l ++ "input_layernorm.weight", .{i}),
        .norm1_b = try get(w, l ++ "input_layernorm.bias", .{i}),
        .q = try getProj(w, l ++ "self_attn.q_proj", .{i}),
        .q_b = try get(w, l ++ "self_attn.q_proj.bias", .{i}),
        .k = try getProj(w, l ++ "self_attn.k_proj", .{i}),
        .k_b = try get(w, l ++ "self_attn.k_proj.bias", .{i}),
        .v = try getProj(w, l ++ "self_attn.v_proj", .{i}),
        .v_b = try get(w, l ++ "self_attn.v_proj.bias", .{i}),
        .o = try getProj(w, l ++ "self_attn.o_proj", .{i}),
        .o_b = try get(w, l ++ "self_attn.o_proj.bias", .{i}),
        .norm2_w = try get(w, l ++ "post_attention_layernorm.weight", .{i}),
        .norm2_b = try get(w, l ++ "post_attention_layernorm.bias", .{i}),
        .fc1 = try getProj(w, l ++ "mlp.dense_h_to_4h", .{i}),
        .fc1_b = try get(w, l ++ "mlp.dense_h_to_4h.bias", .{i}),
        .fc2 = try getProj(w, l ++ "mlp.dense_4h_to_h", .{i}),
        .fc2_b = try get(w, l ++ "mlp.dense_4h_to_h.bias", .{i}),
    };
    const pos = try get(w, "vit.embeddings.position_embedding.weight", .{});
    const rows: u64 = @intCast(api.getShape(pos)[0]);
    const edge = positionEdge(rows) orelse return error.Hy4VisionPositionTable;
    return .{
        .gpa = gpa,
        .v = v,
        .edge = edge,
        .patch = try getFloat(w, "vit.embeddings.patch_embedding.weight", .{}),
        .patch_b = try get(w, "vit.embeddings.patch_embedding.bias", .{}),
        .pos = pos,
        .blocks = blocks,
        .merge_norm = try get(w, "vit.perceive.norm.weight", .{}),
        .merge = try getFloat(w, "vit.perceive.proj.0.weight", .{}),
        .merge_b = try get(w, "vit.perceive.proj.0.bias", .{}),
        .out = try getFloat(w, "vit.perceive.proj.2.weight", .{}),
        .out_b = try get(w, "vit.perceive.proj.2.bias", .{}),
        .newline = try get(w, "vit.perceive.image_newline", .{}),
    };
}

/// Encodes patches `[N, 3·P·P]` into `[rowsOf, out_hidden]` f32.
/// On entry and on error, any populated `stages` slots are released so callers never double-free, leak on reuse, or dangle (#1446).
pub fn towerForward(self: *const Tower, o: *Ops, patches: Arr, grid_h: u32, grid_w: u32, stages: ?*Stages) !Arr {
    if (stages) |st| st.deinit();
    errdefer if (stages) |st| st.deinit();
    const host = api.enter(o.s);
    defer host.end();
    const v = self.v;
    if (v.merge == 0 or grid_h == 0 or grid_w == 0 or grid_h % v.merge != 0 or grid_w % v.merge != 0) return error.Hy4VisionGrid;
    const patches_u64 = std.math.mul(u64, grid_h, grid_w) catch return error.Hy4VisionGrid;
    const n = std.math.cast(c_int, patches_u64) orelse return error.Hy4VisionGrid;

    var x = blk: {
        var eo: Ops = .{ .s = o.s };
        defer eo.deinit();
        const e = try affineScoped(&eo, patches, .{ .w = self.patch }, self.patch_b);
        const pos = try towerPositions(self, &eo, grid_h, grid_w);
        break :blk try eo.result(try eo.binary(.add, e, pos));
    };
    var x_owned = true;
    errdefer if (x_owned) api.free(x);
    try api.eval(x);
    try handOver();
    if (stages) |st| st.embed = try api.retain(x);
    for (self.blocks, 0..) |*b, i| {
        // Phase 1: attention + residual add. Scope-drops norm1 and q/k/v/outs before MLP.
        const y = blk_attn: {
            var ao: Ops = .{ .s = o.s };
            defer ao.deinit();
            const attn_out = try towerAttention(self, &ao, x, b, n);
            const out = try ao.result(try ao.binary(.add, x, attn_out));
            errdefer api.free(out);
            try api.eval(out);
            break :blk_attn out;
        };
        api.free(x);
        x = y;
        try handOver();
        // Phase 2: row-chunked ViT block MLP (token-independent, bit-exact).
        const next = try towerBlockMlp(self, o.s, x, b, n);
        api.free(x);
        x = next;
        try handOver();
        if (stages) |st| if (i < st.blocks.len) {
            st.blocks[i] = try api.retain(x);
        };
    }
    x_owned = false;
    return towerMerger(self, o, try o.own(x), grid_h, grid_w);
}

fn towerBlockMlp(self: *const Tower, s: api.Stream, x: Arr, b: *const Block, n: c_int) !Arr {
    const chunk_rows: c_int = @intCast(@min(mlp_chunk_rows, @as(u32, @intCast(n))));
    const chunks: usize = @intCast(@divFloor(n + chunk_rows - 1, chunk_rows));
    if (chunks == 1) {
        var mo: Ops = .{ .s = s };
        defer mo.deinit();
        const m = try mo.layerNorm(x, try mo.cast(b.norm2_w, .float32), try mo.cast(b.norm2_b, .float32), eps);
        const h = try geluTanhScoped(&mo, try affineScoped(&mo, m, b.fc1, b.fc1_b));
        const out = try mo.result(try mo.binary(.add, x, try affineScoped(&mo, h, b.fc2, b.fc2_b)));
        errdefer api.free(out);
        try api.eval(out);
        return out;
    }
    const outs = try self.gpa.alloc(Arr, chunks);
    defer self.gpa.free(outs);
    var made: usize = 0;
    errdefer for (outs[0..made]) |a_out| api.free(a_out);
    for (outs, 0..) |*out, ci| {
        const r0: c_int = @as(c_int, @intCast(ci)) * chunk_rows;
        const r1: c_int = @min(n, r0 + chunk_rows);
        var co: Ops = .{ .s = s };
        defer co.deinit();
        const xc = try co.slice(x, 0, r0, r1);
        const m = try co.layerNorm(xc, try co.cast(b.norm2_w, .float32), try co.cast(b.norm2_b, .float32), eps);
        const h = try geluTanhScoped(&co, try affineScoped(&co, m, b.fc1, b.fc1_b));
        out.* = try co.result(try co.binary(.add, xc, try affineScoped(&co, h, b.fc2, b.fc2_b)));
        made += 1;
        try api.eval(out.*);
        try handOver();
    }
    var jo: Ops = .{ .s = s };
    defer jo.deinit();
    const out = try jo.result(try jo.concat(outs, 0));
    errdefer api.free(out);
    try api.eval(out);
    for (outs) |a_out| api.free(a_out);
    made = 0;
    return out;
}

pub fn towerEncodeHost(self: *const Tower, o: *Ops, pixels: []const u8, grid_h: u32, grid_w: u32) !Arr {
    const n = std.math.mul(usize, grid_h, grid_w) catch return error.Hy4VisionPatches;
    const p2 = std.math.mul(usize, self.v.patch, self.v.patch) catch return error.Hy4VisionPatches;
    const feat = std.math.mul(usize, 3, p2) catch return error.Hy4VisionPatches;
    const floats = std.math.mul(usize, n, feat) catch return error.Hy4VisionPatches;
    const need_bytes = std.math.mul(usize, floats, @sizeOf(f32)) catch return error.Hy4VisionPatches;
    if (pixels.len != need_bytes) return error.Hy4VisionPatches;
    const n_ci = std.math.cast(c_int, n) orelse return error.Hy4VisionGrid;
    const feat_ci = std.math.cast(c_int, feat) orelse return error.Hy4VisionPatches;
    const patches = blk: {
        const scope = api.enter(o.s);
        defer scope.end();
        break :blk try api.newData(pixels.ptr, &.{ n_ci, feat_ci }, .float32);
    };
    defer api.free(patches);
    return towerForward(self, o, patches, grid_h, grid_w, null);
}

fn towerAttention(self: *const Tower, o: *Ops, x: Arr, b: *const Block, n: c_int) !Arr {
    const heads: c_int = @intCast(self.v.heads);
    const hd: c_int = @intCast(self.v.hidden / self.v.heads);
    const flat = blk: {
        var ao: Ops = .{ .s = o.s };
        defer ao.deinit();
        const q_arr, const k_arr, const v_arr = blk_qkv: {
            var qo: Ops = .{ .s = o.s };
            defer qo.deinit();
            const a = try qo.layerNorm(x, try qo.cast(b.norm1_w, .float32), try qo.cast(b.norm1_b, .float32), eps);
            const q_res = try qo.result(try splitHeads(&qo, try affineScoped(&qo, a, b.q, b.q_b), n, heads, hd));
            errdefer api.free(q_res);
            const k_res = try qo.result(try splitHeads(&qo, try affineScoped(&qo, a, b.k, b.k_b), n, heads, hd));
            errdefer api.free(k_res);
            const v_res = try qo.result(try splitHeads(&qo, try affineScoped(&qo, a, b.v, b.v_b), n, heads, hd));
            break :blk_qkv .{ q_res, k_res, v_res };
        };
        const q = ao.own(q_arr) catch |e| {
            api.free(k_arr);
            api.free(v_arr);
            return e;
        };
        const k = ao.own(k_arr) catch |e| {
            api.free(v_arr);
            return e;
        };
        const vv = try ao.own(v_arr);
        const scale = try ao.scalar(1.0 / @sqrt(@as(f32, @floatFromInt(hd))), .float32);
        const kt = try ao.transpose(k, &.{ 0, 2, 1 });
        const rows: c_int = @intCast(@min(self.attn_rows, @as(u32, @intCast(n))));
        const chunks: usize = @intCast(@divFloor(n + rows - 1, rows));
        const outs = try self.gpa.alloc(Arr, chunks);
        defer self.gpa.free(outs);
        for (outs, 0..) |*out, ci| {
            const r0: c_int = @as(c_int, @intCast(ci)) * rows;
            var co: Ops = .{ .s = o.s };
            defer co.deinit();
            out.* = try ao.own(try co.result(try chunkContext(&co, q, kt, vv, scale, r0, @min(n, r0 + rows))));
            try api.eval(out.*);
            try handOver();
        }
        const ctx = if (chunks == 1) outs[0] else try ao.concat(outs, 1);
        break :blk try o.own(try ao.result(try ao.reshape(try ao.transpose(ctx, &.{ 1, 0, 2 }), &.{ n, heads * hd })));
    };
    return affineScoped(o, flat, b.o, b.o_b);
}

const warm_patches = [_]u32{ 4, 16, 60, 64, 256, 1020, 1024, mlp_chunk_rows + 4 };
const context_keys: u32 = 8192;

pub fn towerCodecTag(self: *const Tower) []const u8 {
    var fast8_n: usize = 0;
    var total_n: usize = 0;
    for (self.blocks) |b| {
        inline for (.{ b.q, b.k, b.v, b.o, b.fc1, b.fc2 }) |p| {
            total_n += 1;
            if (fast8_dense.isFast8(p.w)) fast8_n += 1;
        }
    }
    if (fast8_n == 0) return "bf16";
    if (fast8_n == total_n) return "fast8";
    return "mixed";
}

pub fn towerWarmEngine(self: *const Tower) !void {
    return towerWarmEngineImpl(self, false, true);
}

/// Runtime dynamic-attach fallback warm: skips immediately if `warmed_vision_keys` already covers
/// this tower, and on a miss records only into the process-wide set (never contaminating another
/// model's published manifest).
pub fn towerWarmEngineDynamic(self: *const Tower) !void {
    return towerWarmEngineImpl(self, false, false);
}

/// Cold-boot dry PSO warmup over a zero-byte phantom tower (`initDryTowerForPlan`): compiles all
/// vision Metal PSOs inside `DryStage` (`DryMakesGuard` + `.dry` recording) with zero GPU/pool
/// allocation so the first dynamic image after `core.seal(true)` compiles 0 late PSOs.
pub fn towerWarmEngineDry(self: *const Tower) !void {
    return towerWarmEngineImpl(self, true, true);
}

pub const WarmPatchShape = struct { n: u32, cells: u32 };

pub fn warmPatchShape(i: usize, gemv_cells: u32, merge: u32) WarmPatchShape {
    const cell = merge * merge;
    if (i < gemv_cells) {
        const cells: u32 = @intCast(i + 1);
        return .{ .n = cells * cell, .cells = cells };
    }
    const raw_n = warm_patches[i - gemv_cells];
    const cells = std.math.divCeil(u32, raw_n, cell) catch 1;
    return .{ .n = cells * cell, .cells = cells };
}

pub fn selectWarmBlock(seen_bf16: *u6, seen_fast8: *u6, fast8_mask: u6) bool {
    const new_f8 = fast8_mask & ~seen_fast8.*;
    const new_bf = (~fast8_mask) & ~seen_bf16.*;
    if (new_f8 == 0 and new_bf == 0) return false;
    seen_fast8.* |= new_f8;
    seen_bf16.* |= new_bf;
    return true;
}

fn towerWarmEngineImpl(self: *const Tower, dry: bool, record_in_manifest: bool) !void {
    if (self.blocks.len == 0) return;
    const v = self.v;
    var key_buf: [128]u8 = undefined;
    const key = std.fmt.bufPrint(&key_buf, "hy4/{s}/{d}.{d}.{d}.{d}.{d}.{d}.{d}/w4", .{
        towerCodecTag(self), v.hidden, v.heads, v.inter, v.merge, v.out_hidden, self.attn_rows, mlp_chunk_rows,
    }) catch return error.Hy4VisionKey;
    const cooler_pipelines = @import("../arch/cooler_pipelines.zig");
    if (cooler_pipelines.takeVisionWarmMarker(key)) return;
    const making = @import("../arch/handle.zig").making(true).?;
    defer making.end();
    var clock = io_util.Stopwatch.init(std.Io.Threaded.global_single_threaded.io());
    const made_before = api.engine.pipelinesMade().count;
    var rep_blocks: [12]Block = undefined;
    var rep_n: usize = 0;
    var seen_bf16: u6 = 0;
    var seen_fast8: u6 = 0;
    for (self.blocks) |b| {
        var mask: u6 = 0;
        inline for (.{ b.q, b.k, b.v, b.o, b.fc1, b.fc2 }, 0..) |p, slot| {
            if (fast8_dense.isFast8(p.w)) mask |= @as(u6, 1) << slot;
        }
        if (selectWarmBlock(&seen_bf16, &seen_fast8, mask)) {
            rep_blocks[rep_n] = b;
            rep_n += 1;
        }
        if (seen_bf16 == std.math.maxInt(u6) and seen_fast8 == std.math.maxInt(u6)) break;
    }
    var one = self.*;
    one.blocks = if (rep_n > 0) rep_blocks[0..rep_n] else self.blocks[0..1];
    const es = api.stream();
    const feat: usize = 3 * @as(usize, v.patch) * v.patch;
    const gemv_cells: u32 = @intCast(fwd.joinedRowsMax());
    if (dry) {
        const plan = @import("../tensor/plan/plan_api.zig");
        const mlx = @import("../tensor.zig");
        var stage = plan.DryStage.init(self.gpa);
        defer stage.deinit();
        const PatchCtx = struct {
            one: *const Tower,
            es: api.Stream,
            v: hy4_config.Vision,
            n: u32,
            cells: u32,
            feat: usize,
        };
        for (0..gemv_cells + warm_patches.len) |i| {
            const shape = warmPatchShape(i, gemv_cells, v.merge);
            _ = try stage.run(PatchCtx{
                .one = &one,
                .es = es,
                .v = v,
                .n = shape.n,
                .cells = shape.cells,
                .feat = feat,
            }, struct {
                fn run(c: PatchCtx) !void {
                    var patches = api.empty();
                    try mlx.check(mlx.engine.freshArray(&patches, &.{ @intCast(c.n), @intCast(c.feat) }, .float32));
                    defer api.free(patches);
                    var o: Ops = .{ .s = c.es };
                    defer o.deinit();
                    const rows = try towerForward(c.one, &o, patches, c.cells * c.v.merge, c.v.merge, null);
                    try api.eval(rows);
                }
            }.run);
        }
        _ = try stage.run(self, struct {
            fn run(t: *const Tower) !void {
                try towerWarmContextImpl(t, context_keys, true);
            }
        }.run);
    } else {
        for (0..gemv_cells + warm_patches.len) |i| {
            const shape = warmPatchShape(i, gemv_cells, v.merge);
            const zeros = try self.gpa.alloc(f32, shape.n * feat);
            defer self.gpa.free(zeros);
            @memset(zeros, 0);
            api.engine.room(&.{zeros.len * @sizeOf(f32)});
            const patches = blk: {
                const scope = api.enter(es);
                defer scope.end();
                break :blk try api.newData(zeros.ptr, &.{ @intCast(shape.n), @intCast(feat) }, .float32);
            };
            defer api.free(patches);
            var o: Ops = .{ .s = es };
            defer o.deinit();
            const rows = try towerForward(&one, &o, patches, shape.cells * v.merge, v.merge, null);
            try api.eval(rows);
        }
        try towerWarmContextImpl(self, context_keys, false);
        api.engine.trim();
    }
    log.info("[vision] engine tower warmed{s}: {d} pipelines, {d} ms\n", .{
        if (dry) " (dry)" else "",
        api.engine.pipelinesMade().count - made_before,
        clock.read() / std.time.ns_per_ms,
    });
    if (record_in_manifest) {
        cooler_pipelines.recordVisionWarmMarker(key);
    } else {
        cooler_pipelines.markWarmedVisionKey(key);
    }
}

fn towerWarmContextImpl(self: *const Tower, keys: u32, dry: bool) !void {
    const heads: c_int = @intCast(self.v.heads);
    const hd: c_int = @intCast(self.v.hidden / self.v.heads);
    const n: c_int = @intCast(keys);
    const es = api.stream();
    const width: usize = self.v.hidden;
    if (!dry) {
        api.engine.room(&.{ 4 * @as(usize, keys) * width, 4 * @as(usize, keys) * width, 4 * @as(usize, keys) * width, 4 * @as(usize, @intCast(heads)) * 4 * keys });
    }
    const scope = api.enter(es);
    defer scope.end();
    var o: Ops = .{ .s = es };
    defer o.deinit();
    var parts: [3]Arr = undefined;
    for (&parts) |*part| {
        const zeros = try o.own(try api.zeros(&.{ n, @intCast(width) }, .float32));
        part.* = try splitHeads(&o, zeros, n, heads, hd);
    }
    const kt = try o.transpose(parts[1], &.{ 0, 2, 1 });
    const scale = try o.scalar(1.0 / @sqrt(@as(f32, @floatFromInt(hd))), .float32);
    const ctx = try chunkContext(&o, parts[0], kt, parts[2], scale, 0, 4);
    try api.eval(ctx);
}

fn towerPositions(self: *const Tower, o: *Ops, grid_h: u32, grid_w: u32) !Arr {
    const a = self.gpa;
    const n: usize = @as(usize, grid_h) * grid_w;
    const idx = try a.alloc(u32, 4 * n);
    defer a.free(idx);
    const wts = try a.alloc(f32, 4 * n);
    defer a.free(wts);
    const ys = try axis(a, grid_h, self.edge);
    defer a.free(ys);
    const xs = try axis(a, grid_w, self.edge);
    defer a.free(xs);
    try fillPositionsGrid(a, self.edge, ys, xs, idx, wts);
    const chunk_rows: usize = @min(@as(usize, mlp_chunk_rows), n);
    const chunks: usize = (n + chunk_rows - 1) / chunk_rows;
    if (chunks == 1) {
        const ni: c_int = @intCast(n);
        var po: Ops = .{ .s = o.s };
        defer po.deinit();
        const ids = try po.own(try api.newData(idx.ptr, &.{4 * ni}, .uint32));
        const ws = try po.own(try api.newData(wts.ptr, &.{ 4, ni, 1 }, .float32));
        const rows = try po.reshape(try po.cast(try po.take(self.pos, ids, 0), .float32), &.{ 4, ni, @intCast(self.v.hidden) });
        return o.own(try po.result(try po.reduce(try po.binary(.mul, rows, ws), 0, false, false)));
    }
    const outs = try a.alloc(Arr, chunks);
    defer a.free(outs);
    const chunk_idx = try a.alloc(u32, 4 * chunk_rows);
    defer a.free(chunk_idx);
    const chunk_wts = try a.alloc(f32, 4 * chunk_rows);
    defer a.free(chunk_wts);
    var po: Ops = .{ .s = o.s };
    defer po.deinit();
    for (outs, 0..) |*out, ci| {
        const r0 = ci * chunk_rows;
        const r1 = @min(n, r0 + chunk_rows);
        const len = r1 - r0;
        for (0..4) |k| {
            @memcpy(chunk_idx[k * len ..][0..len], idx[k * n + r0 ..][0..len]);
            @memcpy(chunk_wts[k * len ..][0..len], wts[k * n + r0 ..][0..len]);
        }
        const ni: c_int = @intCast(len);
        // Close `co` before `api.eval` so host-ring `ids`/`ws` asks are dead at the wait and reclaimed per chunk.
        out.* = blk_pos: {
            var co: Ops = .{ .s = o.s };
            defer co.deinit();
            const ids = try co.own(try api.newData(chunk_idx.ptr, &.{4 * ni}, .uint32));
            const ws = try co.own(try api.newData(chunk_wts.ptr, &.{ 4, ni, 1 }, .float32));
            const rows = try co.reshape(try co.cast(try co.take(self.pos, ids, 0), .float32), &.{ 4, ni, @intCast(self.v.hidden) });
            break :blk_pos try po.own(try co.result(try co.reduce(try co.binary(.mul, rows, ws), 0, false, false)));
        };
        try api.eval(out.*);
        try handOver();
    }
    return o.own(try po.result(try po.concat(outs, 0)));
}

fn towerMerger(self: *const Tower, o: *Ops, x: Arr, grid_h: u32, grid_w: u32) !Arr {
    const m: c_int = @intCast(self.v.merge);
    const c: c_int = @intCast(self.v.hidden);
    const hb: c_int = @intCast(grid_h / self.v.merge);
    const wb: c_int = @intCast(grid_w / self.v.merge);
    const out: c_int = @intCast(self.v.out_hidden);
    const total_cells: c_int = hb * wb;
    const normed = try o.rms(x, try o.cast(self.merge_norm, .float32), eps);
    const grid = try o.reshape(normed, &.{ hb, m, wb, m, c });
    const cells = try o.reshape(try o.transpose(grid, &.{ 0, 2, 4, 1, 3 }), &.{ total_cells, c * m * m });
    const chunk_rows: c_int = @intCast(@min(mlp_chunk_rows, @as(u32, @intCast(total_cells))));
    const chunks: usize = @intCast(@divFloor(total_cells + chunk_rows - 1, chunk_rows));
    const proj = if (chunks == 1) blk: {
        var co: Ops = .{ .s = o.s };
        defer co.deinit();
        const conv = try affineScoped(&co, cells, .{ .w = self.merge }, self.merge_b);
        break :blk try o.own(try co.result(try affineScoped(&co, try geluTanhScoped(&co, conv), .{ .w = self.out }, self.out_b)));
    } else blk: {
        const outs = try self.gpa.alloc(Arr, chunks);
        defer self.gpa.free(outs);
        var mo: Ops = .{ .s = o.s };
        defer mo.deinit();
        for (outs, 0..) |*part, ci| {
            const r0: c_int = @as(c_int, @intCast(ci)) * chunk_rows;
            const r1: c_int = @min(total_cells, r0 + chunk_rows);
            var co: Ops = .{ .s = o.s };
            defer co.deinit();
            const cc = try co.slice(cells, 0, r0, r1);
            const conv = try affineScoped(&co, cc, .{ .w = self.merge }, self.merge_b);
            part.* = try mo.own(try co.result(try affineScoped(&co, try geluTanhScoped(&co, conv), .{ .w = self.out }, self.out_b)));
            try api.eval(part.*);
            try handOver();
        }
        break :blk try o.own(try mo.result(try mo.concat(outs, 0)));
    };
    const nl = try o.broadcast(try o.reshape(try o.cast(self.newline, .float32), &.{ 1, 1, out }), &.{ hb, 1, out });
    const rows = try o.concat(&.{ try o.reshape(proj, &.{ hb, wb, out }), nl }, 1);
    return o.reshape(rows, &.{ hb * (wb + 1), out });
}

fn splitHeads(o: *Ops, t: Arr, n: c_int, heads: c_int, hd: c_int) !Arr {
    return o.transpose(try o.reshape(t, &.{ n, heads, hd }), &.{ 1, 0, 2 });
}

fn chunkContext(o: *Ops, q: Arr, kt: Arr, vv: Arr, scale: Arr, r0: c_int, r1: c_int) !Arr {
    const qc = try o.slice(q, 1, r0, r1);
    // Drop the unscaled matmul buffer before softmax allocates its output (bit-exact, 2x vs 3x sheet).
    const scores = blk: {
        var so: Ops = .{ .s = o.s };
        defer so.deinit();
        break :blk try o.own(try so.result(try so.binary(.mul, try so.binary(.mm, qc, kt), scale)));
    };
    return o.binary(.mm, try o.softmax(scores, 2), vv);
}

fn handOver() !void {
    try api.engine.submit();
}

pub const Tap = struct { lo: u32, hi: u32, t: f32 };

pub fn fillPositionsGrid(
    a: std.mem.Allocator,
    edge: u32,
    ys: []const Tap,
    xs: []const Tap,
    idx: []u32,
    wts: []f32,
) !void {
    const gh = ys.len;
    const gw = xs.len;
    const n = gh * gw;
    if (n == 0) return;

    const x_lo = try a.alloc(u32, gw);
    defer a.free(x_lo);
    const x_hi = try a.alloc(u32, gw);
    defer a.free(x_hi);
    const x_t = try a.alloc(f32, gw);
    defer a.free(x_t);
    const x_1mt = try a.alloc(f32, gw);
    defer a.free(x_1mt);
    for (xs, 0..) |x, j| {
        x_lo[j] = x.lo;
        x_hi[j] = x.hi;
        x_t[j] = x.t;
        x_1mt[j] = 1 - x.t;
    }

    const idx0 = idx[0..n];
    const idx1 = idx[n .. 2 * n];
    const idx2 = idx[2 * n .. 3 * n];
    const idx3 = idx[3 * n .. 4 * n];
    const w0 = wts[0..n];
    const w1 = wts[n .. 2 * n];
    const w2 = wts[2 * n .. 3 * n];
    const w3 = wts[3 * n .. 4 * n];
    const V8u = @Vector(8, u32);
    const V8f = @Vector(8, f32);

    for (ys, 0..) |y, i| {
        const b0 = 1 + y.lo * edge;
        const b1 = 1 + y.hi * edge;
        const y1mt = 1 - y.t;
        const b0v: V8u = @splat(b0);
        const b1v: V8u = @splat(b1);
        const ytv: V8f = @splat(y.t);
        const y1mtv: V8f = @splat(y1mt);
        const row = i * gw;
        var j: usize = 0;
        while (j + 8 <= gw) : (j += 8) {
            const xlov: V8u = x_lo[j..][0..8].*;
            const xhiv: V8u = x_hi[j..][0..8].*;
            const xtv: V8f = x_t[j..][0..8].*;
            const x1mtv: V8f = x_1mt[j..][0..8].*;
            idx0[row + j ..][0..8].* = b0v + xlov;
            idx1[row + j ..][0..8].* = b0v + xhiv;
            idx2[row + j ..][0..8].* = b1v + xlov;
            idx3[row + j ..][0..8].* = b1v + xhiv;
            w0[row + j ..][0..8].* = y1mtv * x1mtv;
            w1[row + j ..][0..8].* = y1mtv * xtv;
            w2[row + j ..][0..8].* = ytv * x1mtv;
            w3[row + j ..][0..8].* = ytv * xtv;
        }
        while (j < gw) : (j += 1) {
            const p = row + j;
            idx0[p] = b0 + x_lo[j];
            idx1[p] = b0 + x_hi[j];
            idx2[p] = b1 + x_lo[j];
            idx3[p] = b1 + x_hi[j];
            w0[p] = y1mt * x_1mt[j];
            w1[p] = y1mt * x_t[j];
            w2[p] = y.t * x_1mt[j];
            w3[p] = y.t * x_t[j];
        }
    }
}

pub fn positionEdge(rows: u64) ?u32 {
    if (rows < 2) return null;
    const edge = std.math.sqrt(rows - 1);
    if (@as(u64, edge) * @as(u64, edge) + 1 != rows) return null;
    return @intCast(edge);
}

pub fn axis(a: std.mem.Allocator, len: u32, edge: u32) ![]Tap {
    if (edge == 0) return error.Hy4VisionPositionTable;
    const taps = try a.alloc(Tap, len);
    const scale: f64 = (@as(f64, @floatFromInt(len)) + 0.1) / @as(f64, @floatFromInt(edge));
    for (taps, 0..) |*t, i| {
        const src = @max(0.0, (@as(f64, @floatFromInt(i)) + 0.5) / scale - 0.5);
        const lo: u32 = @min(@as(u32, @intFromFloat(@floor(src))), edge - 1);
        t.* = .{ .lo = lo, .hi = @min(lo + 1, edge - 1), .t = @floatCast(src - @as(f64, @floatFromInt(lo))) };
    }
    return taps;
}

/// Dispatches a vision linear (`q/k/v/o_proj`, `dense_h_to_4h`, `dense_4h_to_h`) through
/// `fast8_dense.linearF32Out` when `fast8_dense.isFast8(w)` (right-zero-padding `x` along the
/// last axis when `w.shape[1] > x.shape[ndim-1]`, e.g. `4304 -> 4352` on `dense_4h_to_h`),
/// or falls back to the BF16/F32 path unchanged.
pub fn linearProj(o: *Ops, x: Arr, w_raw: Arr, sc: Arr) !Arr {
    if (fast8_dense.isFast8(w_raw)) {
        if (sc.ctx == null) return error.Hy4VisionTensorFormat;
        const x_sh = api.getShape(x);
        const w_sh = api.getShape(w_raw);
        if (x_sh.len < 2 or x_sh.len > 4 or w_sh.len != 2) return error.Hy4VisionShapeMismatch;
        const last = x_sh.len - 1;
        const x_k = x_sh[last];
        const w_k = w_sh[1];
        if (w_k < x_k or @mod(w_k, 128) != 0) return error.Hy4VisionShapeMismatch;
        const x_in = if (w_k > x_k) blk: {
            var pad_sh: [4]c_int = undefined;
            @memcpy(pad_sh[0..x_sh.len], x_sh);
            pad_sh[last] = w_k - x_k;
            const pad = try o.zeros(pad_sh[0..x_sh.len], api.dtype(x));
            break :blk try o.concat(&.{ x, pad }, @intCast(last));
        } else x;
        return o.own(try fast8_dense.linearF32Out(o.s, x_in, w_raw, sc));
    }
    const w = if (api.getShape(w_raw).len == 2) w_raw else try o.reshape(w_raw, &.{ api.getShape(w_raw)[0], -1 });
    return fwd.linear(o, x, .{ .w = w });
}

fn linear(o: *Ops, x: Arr, proj: Proj) !Arr {
    return linearProj(o, x, proj.w, proj.sc);
}

fn affine(o: *Ops, x: Arr, proj: Proj, b: Arr) !Arr {
    return o.binary(.add, try linear(o, x, proj), try o.cast(b, .float32));
}

fn affineScoped(o: *Ops, x: Arr, proj: Proj, b: Arr) !Arr {
    var po: Ops = .{ .s = o.s };
    defer po.deinit();
    return o.own(try po.result(try affine(&po, x, proj, b)));
}

fn geluTanh(o: *Ops, x: Arr) !Arr {
    const x3 = try o.binary(.mul, try o.binary(.mul, x, x), x);
    const inner = try o.binary(.add, x, try o.binary(.mul, x3, try o.scalar(0.044715, .float32)));
    const z = try o.binary(.mul, inner, try o.scalar(2.0 * @sqrt(2.0 / std.math.pi), .float32));
    return o.binary(.mul, x, try o.unary(.sigmoid, z));
}

fn geluTanhScoped(o: *Ops, x: Arr) !Arr {
    var go: Ops = .{ .s = o.s };
    defer go.deinit();
    return o.own(try go.result(try geluTanh(&go, x)));
}

fn getProj(w: *const model_weights.Weights, comptime prefix: []const u8, args: anytype) !Proj {
    const wt = try get(w, prefix ++ ".weight", args);
    if (fast8_dense.isFast8(wt)) {
        const sc = try get(w, prefix ++ ".scales", args);
        const wsh = api.getShape(wt);
        const ssh = api.getShape(sc);
        if (wsh.len != 2 or wsh[0] <= 0 or wsh[1] <= 0 or @mod(wsh[1], 128) != 0) {
            if (!@import("builtin").is_test) std.log.err("hy_v4_flash: invalid FAST8 vision weight shape for {s}.weight", .{prefix});
            return error.Hy4VisionTensorFormat;
        }
        if (api.dtype(sc) != .float16 or ssh.len != 2 or ssh[1] != wsh[0] or ssh[0] * 128 != wsh[1]) {
            if (!@import("builtin").is_test) std.log.err("hy_v4_flash: invalid FAST8 vision scale tensor for {s}.scales", .{prefix});
            return error.Hy4VisionTensorFormat;
        }
        return .{ .w = wt, .sc = sc };
    }
    const dt = api.dtype(wt);
    if (dt != .bfloat16 and dt != .float32) {
        if (!@import("builtin").is_test) std.log.err("hy_v4_flash: vision tensor must be BF16, F32, or FAST8 I8", .{});
        return error.Hy4VisionTensorFormat;
    }
    return .{ .w = wt };
}

fn getFloat(w: *const model_weights.Weights, comptime fmt: []const u8, args: anytype) !Arr {
    const weight = try get(w, fmt, args);
    const dt = api.dtype(weight);
    if (dt != .bfloat16 and dt != .float32) {
        if (!@import("builtin").is_test) std.log.err("hy_v4_flash: vision tensor must be BF16 or F32", .{});
        return error.Hy4VisionTensorFormat;
    }
    return weight;
}

fn get(w: *const model_weights.Weights, comptime fmt: []const u8, args: anytype) !Arr {
    var buf: [160]u8 = undefined;
    const name = try std.fmt.bufPrint(&buf, fmt, args);
    return w.get(name) orelse {
        std.log.err("hy_v4_flash: the pack has no vision tensor {s}", .{name});
        return error.Hy4TensorMissing;
    };
}
