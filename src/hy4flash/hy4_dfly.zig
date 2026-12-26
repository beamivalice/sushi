//! DFly2.1, Hy4.1-flash's speculative drafter (docs/hy4-flash-arch.md#drafter-dfly2):
//! a causal draft block `[t_bonus, mask × (draft - 1)]` (with `dfly_sample_from_anchor = true`,
//! `query_width = draft = 7`, `slot_offset = 0`, `verify_width = 8`) run over the target's shared
//! `sym_i8_gs16` sparse KV rows and compressed-indexer picks at `[25, 29, 33, 37, 41]`, followed by
//! one batched `lm_head(H_draft)` and a sequential rank-128 `logit_correction` + `confidence_head_with_lc`
//! chain (`[1, 3200]`). Zero legacy `hidden_correction` paths; zero MLX imports.
const std = @import("std");
const trellis = @import("sushi_trellis");
const api = @import("../tensor/api.zig");
const Ops = @import("../tensor_ops.zig").Ops;
const metal_def = @import("../metal_def.zig");
const model_weights = @import("../model_weights.zig");
const fwd = @import("hy4_forward_call.zig").fwd;
const hy4_weights = @import("hy4_forward_call.zig").weights;
const hy4_kv = @import("hy4_kv.zig");
const latent = @import("hy4_forward_call.zig").latent;
const hy4_model = @import("hy4_model.zig");
const hy4_chain = @import("hy4_forward_call.zig").chain;
const Arr = api.Arr;
const Model = hy4_model.Model;

/// Maximum speculative draft slots handled by probe tally and batched buffers.
pub const max_probe_slots: usize = 16;
/// Number of partial-argmax threadgroups in `hy4_dfly21_lc_add_argmax` (2 KiB/row L2-resident).
pub const argmax_parts: usize = 256;
/// Matches `trellis.project_rows_dispatch.COUNTED_ROWS_MAX`: above 3 rows, `matmulThruBf16Stored` casts to BF16.
const counted_rows_max: usize = 3;

// ── Cached Metal kernel defs (resolved from precompiled `sushi.metallib` via `hy4_dfly_msl`) ──

const key_inputs = [_][*:0]const u8{
    "c0",    "s0",  "r0",   "c1",    "s1", "r1", "c2", "s2", "r2", "c3", "s3", "r3",
    "c4",    "s4",  "r4",   "c5",    "s5", "r5", "c6", "s6", "r6", "c7", "s7", "r7",
    "fresh", "rot", "meta", "picks",
};
var short_keys_def: metal_def.Def = .{
    .name = "hy4_dfly21_short_keys",
    .ins = &key_inputs,
    .outs = &.{ "kc", "kr" },
    .source = "",
};
var short_probs_def: metal_def.Def = .{
    .name = "hy4_dfly21_short_probs",
    .ins = &.{ "parts", "rope", "sinks", "meta", "keep" },
    .outs = &.{"prob"},
    .source = "",
};
var value_sum_def: metal_def.Def = .{
    .name = "hy4_dfly21_value_sum",
    .ins = &.{ "partial", "tail", "meta" },
    .outs = &.{"out"},
    .source = "",
};
var embed_tiles_def: metal_def.Def = .{
    .name = "hy4_dfly21_embed_tiles",
    .ins = &.{"ids"},
    .outs = &.{"tiles"},
    .source = "",
};
var embed_rows_def: metal_def.Def = .{
    .name = "hy4_dfly21_embed_rows",
    .ins = &.{ "dense", "suh", "svh", "ids" },
    .outs = &.{"e"},
    .source = "",
};
var fuse012_def: metal_def.Def = .{
    .name = "hy4_dfly21_fuse012",
    .ins = &.{ "e", "f", "gate", "gate1", "gate2" },
    .outs = &.{"out"},
    .source = "",
    .header = "",
};
var lc_prep_def: metal_def.Def = .{
    .name = "hy4_dfly21_lc_prep",
    .ins = &.{ "h", "e", "h_norm", "e_norm" },
    .outs = &.{"out"},
    .source = "",
    .header = "",
};
var add_rms_def: metal_def.Def = .{
    .name = "hy4_dfly21_add_rms",
    .ins = &.{ "x", "y", "w" },
    .outs = &.{ "sum_out", "norm_out" },
    .source = "",
    .header = "",
};
var lc_swiglu_scale_def: metal_def.Def = .{
    .name = "hy4_dfly21_lc_swiglu_scale",
    .ins = &.{ "a", "b", "slot_scale" },
    .outs = &.{"out"},
    .source = "",
    .header = "",
};
var lc_add_logits_def: metal_def.Def = .{
    .name = "hy4_dfly21_lc_add_logits",
    .ins = &.{ "base", "out_proj", "lc_low" },
    .outs = &.{"out"},
    .source = "",
    .header = "",
};
var lc_add_argmax_def: metal_def.Def = .{
    .name = "hy4_dfly21_lc_add_argmax",
    .ins = &.{ "base", "out_proj", "lc_low" },
    .outs = &.{ "part_val", "part_idx" },
    .source = "",
    .header = "",
};
var add_argmax_def: metal_def.Def = .{
    .name = "hy4_dfly21_add_argmax",
    .ins = &.{ "base", "delta" },
    .outs = &.{ "part_val", "part_idx" },
    .source = "",
};
var lc_argmax_reduce_def: metal_def.Def = .{
    .name = "hy4_dfly21_lc_argmax_reduce",
    .ins = &.{ "part_val", "part_idx" },
    .outs = &.{"best_id"},
    .source = "",
    .header = "",
};
var confidence_def: metal_def.Def = .{
    .name = "hy4_dfly21_confidence",
    .ins = &.{ "h", "lc_low", "w_conf", "b_conf" },
    .outs = &.{"out"},
    .source = "",
    .header = "",
};

// ── Direct Metal kernel launchers (shared by `Drafter`, `hy4_dfly21_test`, and `ubench`) ──

fn ci(v: usize) c_int {
    return @intCast(v);
}

fn checkDt(dt: api.Dtype) bool {
    return dt == .float32 or dt == .bfloat16;
}

/// Fused `mtp_fusion` injection into slots 0, 1, 2 across `[B * Q, D]`.
/// `f` has shape `[B, D]`; `gate`, `gate1`, `gate2` have shape `[D]`.
/// Caller owns the returned array.
pub noinline fn fuse012Launch(s: api.Stream, e: Arr, f: Arr, gate: Arr, gate1: Arr, gate2: Arr, q: usize, out_dt: api.Dtype) !Arr {
    return fuseRows(s, e, f, gate, gate1, gate2, q, out_dt, false);
}

noinline fn fuseRows(s: api.Stream, e: Arr, f: Arr, gate: Arr, gate1: Arr, gate2: Arr, q: usize, out_dt: api.Dtype, compact: bool) !Arr {
    const sh = api.getShape(e);
    const fsh = api.getShape(f);
    if (sh.len != 2 or fsh.len != 2 or q == 0 or fsh[0] <= 0 or sh[1] <= 0 or fsh[1] != sh[1]) return error.Hy4DflyShape;
    const bs: usize = @intCast(fsh[0]);
    const dim: usize = @intCast(sh[1]);
    const total_rows = std.math.mul(usize, bs, q) catch return error.Hy4DflyShape;
    const input_rows = if (compact) bs + @as(usize, @intFromBool(q > 1)) else total_rows;
    if (total_rows > std.math.maxInt(c_int) or sh[0] != input_rows) return error.Hy4DflyShape;
    if (api.size(gate) != dim or api.size(gate1) != dim or api.size(gate2) != dim) return error.Hy4DflyShape;
    if (api.dtype(gate1) != api.dtype(gate) or api.dtype(gate2) != api.dtype(gate)) return error.Hy4DflyShape;
    const vec_cols = (dim + 3) / 4;
    var outs = [1]Arr{api.empty()};
    try metal_def.launch(
        s,
        &fuse012_def,
        &.{ e, f, gate, gate1, gate2 },
        &.{.{ .shape = &.{ ci(total_rows), ci(dim) }, .dt = out_dt }},
        .{ vec_cols, total_rows, 1 },
        .{ @min(vec_cols, 256), 1, 1 },
        &.{ .{ .name = "Q", .v = ci(q) }, .{ .name = "MASK_ROW", .v = if (compact) ci(bs) else 0 }, .{ .name = "D", .v = ci(dim) } },
        &.{
            .{ .name = "T", .dt = api.dtype(e) },
            .{ .name = "TF", .dt = api.dtype(f) },
            .{ .name = "TG", .dt = api.dtype(gate) },
            .{ .name = "OT", .dt = out_dt },
        },
        &outs,
    );
    return outs[0];
}

/// Fused `RMSNorm(h, h_norm) || RMSNorm(e, e_norm)` -> `[B, 2 * D]` (hidden FIRST, embed SECOND).
/// Caller owns the returned array.
pub noinline fn lcPrepLaunch(s: api.Stream, h: Arr, e: Arr, h_norm: Arr, e_norm: Arr, eps: f32, out_dt: api.Dtype) !Arr {
    const sh = api.getShape(h);
    const esh = api.getShape(e);
    if (sh.len != 2 or esh.len != 2 or sh[0] != esh[0] or sh[1] != esh[1]) return error.Hy4DflyShape;
    const bs: usize = @intCast(sh[0]);
    const dim: usize = @intCast(sh[1]);
    if (bs == 0 or dim == 0) return error.Hy4DflyShape;
    if (api.size(h_norm) != dim or api.size(e_norm) != dim or api.dtype(h_norm) != api.dtype(e_norm)) return error.Hy4DflyShape;
    const eps_bits: i32 = @bitCast(eps);
    var outs = [1]Arr{api.empty()};
    try metal_def.launch(
        s,
        &lc_prep_def,
        &.{ h, e, h_norm, e_norm },
        &.{.{ .shape = &.{ ci(bs), ci(dim * 2) }, .dt = out_dt }},
        .{ 512, bs, 1 },
        .{ 256, 1, 1 },
        &.{ .{ .name = "D", .v = ci(dim) }, .{ .name = "EPS_BITS", .v = eps_bits } },
        &.{
            .{ .name = "TH", .dt = api.dtype(h) },
            .{ .name = "TE", .dt = api.dtype(e) },
            .{ .name = "TW", .dt = api.dtype(h_norm) },
            .{ .name = "OT", .dt = out_dt },
        },
        &outs,
    );
    return outs[0];
}

/// Fused residual add + RMSNorm over `[M, D]`. When `write_sum` is false, `sum_out` is a 1-element dummy.
/// When `transpose_n > 0`, `norm_out` is written in `[transpose_t, transpose_n, D]` flattened order.
/// Caller owns both returned arrays.
pub noinline fn addRmsLaunch(
    s: api.Stream,
    x: Arr,
    y: Arr,
    w: Arr,
    eps: f32,
    write_sum: bool,
    transpose_n: usize,
    transpose_t: usize,
) ![2]Arr {
    return addRmsLaunchAs(s, x, y, w, eps, write_sum, transpose_n, transpose_t, .float32);
}

noinline fn addRmsLaunchAs(
    s: api.Stream,
    x: Arr,
    y: Arr,
    w: Arr,
    eps: f32,
    write_sum: bool,
    transpose_n: usize,
    transpose_t: usize,
    norm_dt: api.Dtype,
) ![2]Arr {
    const sh = api.getShape(x);
    const ysh = api.getShape(y);
    if (sh.len != 2 or ysh.len != 2 or sh[0] != ysh[0] or sh[1] != ysh[1] or sh[0] <= 0 or sh[1] <= 0) return error.Hy4DflyShape;
    if (!checkDt(norm_dt)) return error.Hy4DflyShape;
    const rows: usize = @intCast(sh[0]);
    const dim: usize = @intCast(sh[1]);
    if (api.size(w) != dim) return error.Hy4DflyShape;
    if (transpose_n > 0 and transpose_n * transpose_t != rows) return error.Hy4DflyShape;
    const eps_bits: i32 = @bitCast(eps);
    var outs = [2]Arr{ api.empty(), api.empty() };
    const sum_shape: []const c_int = if (write_sum) &.{ ci(rows), ci(dim) } else &.{1};
    try metal_def.launch(
        s,
        &add_rms_def,
        &.{ x, y, w },
        &.{
            .{ .shape = sum_shape, .dt = .float32 },
            .{ .shape = &.{ ci(rows), ci(dim) }, .dt = norm_dt },
        },
        .{ 256, rows, 1 },
        .{ 256, 1, 1 },
        &.{
            .{ .name = "D", .v = ci(dim) },
            .{ .name = "EPS_BITS", .v = eps_bits },
            .{ .name = "WRITE_SUM", .v = @intFromBool(write_sum) },
            .{ .name = "TRANSPOSE_N", .v = ci(transpose_n) },
            .{ .name = "TRANSPOSE_T", .v = ci(transpose_t) },
        },
        &.{
            .{ .name = "T", .dt = api.dtype(x) },
            .{ .name = "TY", .dt = api.dtype(y) },
            .{ .name = "TW", .dt = api.dtype(w) },
            .{ .name = "OT", .dt = norm_dt },
        },
        &outs,
    );
    return outs;
}

/// Fused SwiGLU + `slot_scale[slot]` kernel: `out = silu(a) * b * slot_scale[slot]`.
/// Caller owns the returned array.
pub noinline fn lcSwigluScaleLaunch(s: api.Stream, a: Arr, b: Arr, slot_scale: Arr, slot: usize, out_dt: api.Dtype) !Arr {
    const sh = api.getShape(a);
    var n: usize = 1;
    for (sh) |d| n *= @intCast(d);
    if (n == 0 or api.size(b) != n or slot >= api.size(slot_scale)) return error.Hy4DflyShape;
    const vec_n = (n + 3) / 4;
    var outs = [1]Arr{api.empty()};
    try metal_def.launch(
        s,
        &lc_swiglu_scale_def,
        &.{ a, b, slot_scale },
        &.{.{ .shape = sh, .dt = out_dt }},
        .{ vec_n, 1, 1 },
        .{ @min(vec_n, 256), 1, 1 },
        &.{
            .{ .name = "N", .v = ci(n) },
            .{ .name = "SLOT", .v = ci(slot) },
        },
        &.{
            .{ .name = "TA", .dt = api.dtype(a) },
            .{ .name = "TB", .dt = api.dtype(b) },
            .{ .name = "TS", .dt = api.dtype(slot_scale) },
            .{ .name = "OT", .dt = out_dt },
        },
        &outs,
    );
    return outs[0];
}

/// Rank-R vocab correction: `out[b, v] = base[b, v] + dot(out_proj[v, 0..R], lc_low[b, 0..R])`.
/// Caller owns the returned array.
pub noinline fn lcAddLogitsLaunch(s: api.Stream, base: Arr, out_proj: Arr, lc_low: Arr, out_dt: api.Dtype) !Arr {
    const bsh = api.getShape(base);
    const wsh = api.getShape(out_proj);
    const xsh = api.getShape(lc_low);
    if (bsh.len != 2 or wsh.len != 2 or xsh.len != 2) return error.Hy4DflyShape;
    if (bsh[0] <= 0 or bsh[1] <= 0 or wsh[1] <= 0 or wsh[0] != bsh[1] or xsh[0] != bsh[0] or xsh[1] != wsh[1]) return error.Hy4DflyShape;
    const bs: usize = @intCast(bsh[0]);
    const vocab: usize = @intCast(bsh[1]);
    const rank: usize = @intCast(wsh[1]);
    const tgs = (vocab + 7) / 8;
    var outs = [1]Arr{api.empty()};
    try metal_def.launch(
        s,
        &lc_add_logits_def,
        &.{ base, out_proj, lc_low },
        &.{.{ .shape = &.{ ci(bs), ci(vocab) }, .dt = out_dt }},
        .{ tgs * 256, 1, 1 },
        .{ 256, 1, 1 },
        &.{
            .{ .name = "B", .v = ci(bs) },
            .{ .name = "V", .v = ci(vocab) },
            .{ .name = "R", .v = ci(rank) },
        },
        &.{
            .{ .name = "TL", .dt = api.dtype(base) },
            .{ .name = "TW", .dt = api.dtype(out_proj) },
            .{ .name = "TX", .dt = api.dtype(lc_low) },
            .{ .name = "OT", .dt = out_dt },
        },
        &outs,
    );
    return outs[0];
}

fn draftHeadNax(rows: usize, available: bool) bool {
    return rows > trellis.project_rows.PROJECT_ROWS_MAX and available;
}

/// Two-stage fused rank-R vocab correction + argmax (`[B]` `uint32`), avoiding writing/re-reading
/// full `[B, V]` corrected logits during greedy drafting. Lowest-index tie breaking.
/// Caller owns the returned array.
pub noinline fn lcAddArgmaxLaunch(s: api.Stream, base: Arr, out_proj: Arr, lc_low: ?Arr, parts_override: ?usize) !Arr {
    const x = lc_low orelse return addArgmaxLaunch(s, base, out_proj);
    const bsh = api.getShape(base);
    const wsh = api.getShape(out_proj);
    if (bsh.len != 2 or wsh.len != 2 or bsh[0] <= 0 or bsh[1] <= 0) return error.Hy4DflyShape;
    if (!checkDt(api.dtype(base)) or !checkDt(api.dtype(out_proj)) or !checkDt(api.dtype(x))) return error.Hy4DflyShape;
    const xsh = api.getShape(x);
    if (xsh.len != 2 or wsh[1] <= 0 or wsh[0] != bsh[1] or xsh[0] != bsh[0] or xsh[1] != wsh[1]) return error.Hy4DflyShape;
    const bs: usize = @intCast(bsh[0]);
    const vocab: usize = @intCast(bsh[1]);
    const rank: usize = @intCast(wsh[1]);
    const parts: usize = parts_override orelse @min(argmax_parts, (vocab + 7) / 8);
    if (parts == 0) return error.Hy4DflyShape;
    var stage1 = [2]Arr{ api.empty(), api.empty() };
    try metal_def.launch(
        s,
        &lc_add_argmax_def,
        &.{ base, out_proj, x },
        &.{
            .{ .shape = &.{ ci(bs), ci(parts) }, .dt = .float32 },
            .{ .shape = &.{ ci(bs), ci(parts) }, .dt = .uint32 },
        },
        .{ parts * 256, bs, 1 },
        .{ 256, 1, 1 },
        &.{
            .{ .name = "V", .v = ci(vocab) },
            .{ .name = "R", .v = ci(rank) },
            .{ .name = "PARTS", .v = ci(parts) },
        },
        &.{
            .{ .name = "TL", .dt = api.dtype(base) },
            .{ .name = "TW", .dt = api.dtype(out_proj) },
            .{ .name = "TX", .dt = api.dtype(x) },
        },
        &stage1,
    );
    return reduceArgmax(s, stage1, bs, parts);
}

fn reduceArgmax(s: api.Stream, stage1: [2]Arr, bs: usize, parts: usize) !Arr {
    defer {
        api.free(stage1[0]);
        api.free(stage1[1]);
    }
    var stage2 = [1]Arr{api.empty()};
    try metal_def.launch(
        s,
        &lc_argmax_reduce_def,
        &.{ stage1[0], stage1[1] },
        &.{.{ .shape = &.{ci(bs)}, .dt = .uint32 }},
        .{ 256, bs, 1 },
        .{ 256, 1, 1 },
        &.{.{ .name = "PARTS", .v = ci(parts) }},
        &.{},
        &stage2,
    );
    return stage2[0];
}

/// Spread even a single STQ row across the GPU, then reuse the dense correction reducer.
noinline fn addArgmaxLaunch(s: api.Stream, base: Arr, delta: Arr) !Arr {
    const sh = api.getShape(base);
    if (sh.len != 2 or sh[0] <= 0 or sh[1] <= 0 or !std.mem.eql(c_int, sh, api.getShape(delta)) or
        !checkDt(api.dtype(base)) or !checkDt(api.dtype(delta))) return error.Hy4DflyShape;
    const bs: usize = @intCast(sh[0]);
    const parts: usize = @min(argmax_parts, (@as(usize, @intCast(sh[1])) + 127) / 128);
    var out = [2]Arr{ api.empty(), api.empty() };
    try metal_def.launch(
        s,
        &add_argmax_def,
        &.{ base, delta },
        &.{
            .{ .shape = &.{ sh[0], ci(parts) }, .dt = .float32 },
            .{ .shape = &.{ sh[0], ci(parts) }, .dt = .uint32 },
        },
        .{ parts * 128, bs, 1 },
        .{ 128, 1, 1 },
        &.{.{ .name = "V", .v = sh[1] }},
        &.{
            .{ .name = "TL", .dt = api.dtype(base) },
            .{ .name = "TW", .dt = api.dtype(delta) },
        },
        &out,
    );
    return reduceArgmax(s, out, bs, parts);
}

/// Fused raw confidence logit `dot(w_conf[0..D], h) + dot(w_conf[D..D+R], lc_low) + b_conf` -> `[B]` `float32`.
/// Caller owns the returned array.
pub noinline fn confidenceLaunch(s: api.Stream, h: Arr, lc_low: Arr, w_conf: Arr, b_conf: Arr) !Arr {
    const hsh = api.getShape(h);
    const xsh = api.getShape(lc_low);
    if (hsh.len != 2 or xsh.len != 2 or hsh[0] != xsh[0] or hsh[0] <= 0 or hsh[1] <= 0 or xsh[1] <= 0) return error.Hy4DflyShape;
    const bs: usize = @intCast(hsh[0]);
    const dim: usize = @intCast(hsh[1]);
    const rank: usize = @intCast(xsh[1]);
    if (api.size(w_conf) != dim + rank or api.size(b_conf) < 1) return error.Hy4DflyShape;
    var outs = [1]Arr{api.empty()};
    try metal_def.launch(
        s,
        &confidence_def,
        &.{ h, lc_low, w_conf, b_conf },
        &.{.{ .shape = &.{ci(bs)}, .dt = .float32 }},
        .{ 256, bs, 1 },
        .{ 256, 1, 1 },
        &.{ .{ .name = "D", .v = ci(dim) }, .{ .name = "R", .v = ci(rank) } },
        &.{
            .{ .name = "TH", .dt = api.dtype(h) },
            .{ .name = "TX", .dt = api.dtype(lc_low) },
            .{ .name = "TW", .dt = api.dtype(w_conf) },
            .{ .name = "TB", .dt = api.dtype(b_conf) },
        },
        &outs,
    );
    return outs[0];
}

// ── Drafter ──

const Layer = struct {
    attn: fwd.Attn,
    geometry: fwd.AttnGeometry,
    input_norm: Arr,
    post_norm: Arr,
    mlp: fwd.Swiglu,
    mlp_shared: ?trellis.trunk.Shared = null,
    /// Target sparse layer whose cached `sym_i8_gs16` KV rows and indexer picks this layer reads.
    target: usize,
};

fn row32Bf16Input(gpu: bool, rows: usize) bool {
    return gpu and rows > @as(usize, @intCast(trellis.project_rows.ROWS_NAX_BF16_MAX));
}

fn lcInputDtype(gpu: bool, rows: usize, has_shared: bool, gate_stq: bool, up_stq: bool) api.Dtype {
    return if (gpu and (has_shared or (rows > counted_rows_max and gate_stq and up_stq))) .bfloat16 else .float32;
}

fn lcActDtype(gpu: bool, rows: usize, down_stq: bool) api.Dtype {
    return if (gpu and rows > counted_rows_max and down_stq) .bfloat16 else .float32;
}

fn mlpInputDtype(gpu: bool, rows: usize, has_shared: bool, gate_stq: bool, up_stq: bool) api.Dtype {
    return if (gpu and (has_shared or (row32Bf16Input(gpu, rows) and gate_stq and up_stq))) .bfloat16 else .float32;
}

fn attnInputDtype(gpu: bool, rows: usize, qa_stq: bool, gate_stq: bool, kv_a_bf16: bool) api.Dtype {
    return if (row32Bf16Input(gpu, rows) and qa_stq and gate_stq and kv_a_bf16) .bfloat16 else .float32;
}

fn linInputDtype(lin: fwd.Lin) api.Dtype {
    return if (lin.stq != null or (lin.w.ctx != null and api.dtype(lin.w) == .bfloat16)) .bfloat16 else .float32;
}

fn fusePair(
    m: *Model,
    w: *model_weights.Weights,
    a: *fwd.Lin,
    b: *fwd.Lin,
    base_a: []const u8,
    base_b: []const u8,
    min_rows_cap: c_int,
) !?trellis.trunk.Shared {
    return hy4_weights.fuseStqPair(m.gpa, m.s, &m.stq_owned, w, a, b, base_a, base_b, min_rows_cap);
}

fn sharedPair(o: *Ops, x: Arr, sh: trellis.trunk.Shared, dec: trellis.format.Decode) !?[2]Arr {
    const xsh = api.getShape(x);
    if (xsh.len != 2 or xsh[0] <= 0) return null;
    const rows = xsh[0];
    const opts: trellis.linear.Opts = .{
        .rows = .{ .exact = true, .wide = true, .i8_row32 = true },
        .decoded_billed = true,
    };
    if (rows > trellis.project_rows.rowsMax(opts.rows)) return null;
    const xb = if (api.dtype(x) == .bfloat16) x else try o.cast(x, .bfloat16);
    var outs = [2]Arr{ api.empty(), api.empty() };
    if (!try trellis.linear.linearSharedGeo(o.s, xb, rows, sh, dec, &outs, opts)) {
        try trellis.linear.linearSharedWith(o.s, xb, sh, dec, &outs, opts);
    }
    const g = o.own(outs[0]) catch |err| {
        if (outs[1].ctx != null) api.free(outs[1]);
        return err;
    };
    const u = try o.own(outs[1]);
    return .{ g, u };
}

pub const Drafter = struct {
    gpa: std.mem.Allocator,
    layers: []Layer,
    // mtp_fusion (fuse012)
    enorm: Arr,
    hnorm: Arr,
    eh_proj: fwd.Lin,
    fusion_gate: Arr,
    fusion_gate1: Arr,
    fusion_gate2: Arr,
    // logit_correction (DFly2.1 rank-128)
    lc_embed_norm: Arr,
    lc_hidden_norm: Arr,
    lc_gate: fwd.Lin,
    lc_up: fwd.Lin,
    lc_down: fwd.Lin,
    lc_out: fwd.Lin,
    lc_slot_scale: Arr,
    lc_rank: usize,
    lc_shared: ?trellis.trunk.Shared = null,
    // confidence_head_with_lc ([1, dim + lc_rank] = [1, 3200])
    conf_w: Arr,
    conf_b: Arr,
    final_norm: Arr,
    // block geometry (Hy4.1-flash: sample_from_anchor = true -> query_width = 7, slot_offset = 0)
    sample_from_anchor: bool,
    // Unit scale `[1.0f]` for reusing `hy4_dfly21_lc_swiglu_scale` on fused draft MLP gate/up pairs.
    swiglu_one: Arr = api.empty(),

    /// Loads DFly2.1 tensors (`model.dfly_layers.*`) from `w` (BF16 or STQ trellis banks).
    /// Marks the target model to retain its pre-norm final hidden state (`keep_hidden = true`).
    pub fn init(gpa: std.mem.Allocator, m: *Model, w: *model_weights.Weights) !Drafter {
        const c = m.config;
        const d = c.dfly;
        if (d.layers == 0 or d.n_targets != d.layers or d.layers > d.targets.len) return error.Hy4DflyConfig;
        if (d.draft == 0 or d.draft > max_probe_slots) return error.Hy4DflyConfig;
        if (!d.use_mtp_fuse012 or d.mtp_fusion != .fuse012 or
            !d.enable_confidence_head or !d.confidence_head_with_lc or
            !d.enable_logit_correction or !d.attn_causal or !d.attn_post_proj_norm or
            d.enable_hidden_correction or d.enable_ihc or d.has_own_lm_head)
        {
            return error.Hy4DflyConfig;
        }
        defer m.freeDecodeEye();

        const layers = try gpa.alloc(Layer, d.layers);
        errdefer gpa.free(layers);
        const p = "model.dfly_layers.";
        var any_mlp_shared = false;
        for (layers, 0..) |*ly, i| {
            const a = p ++ "{d}.self_attn.";
            const target: usize = d.targets[i];
            if (target >= c.layers or c.kinds[target] != .sparse) return error.Hy4DflyTargetNotSparse;
            ly.* = .{
                .attn = .{
                    .q_a = try m.lin(w, a ++ "q_a_proj", .{i}),
                    .q_a_norm = try get(w, a ++ "q_a_layernorm.weight", .{i}),
                    .q_b = try m.lin(w, a ++ "q_b_proj", .{i}),
                    .kv_a = try m.lin(w, a ++ "kv_a_proj_with_mqa", .{i}),
                    .kv_a_norm = try get(w, a ++ "kv_a_layernorm.weight", .{i}),
                    .kv_b = try m.denseOf(w, a ++ "kv_b_proj", .{i}),
                    .gate = try m.lin(w, a ++ "linear_gate", .{i}),
                    .o = try m.lin(w, a ++ "o_proj", .{i}),
                    .post_norm = try get(w, a ++ "post_proj_norm.weight", .{i}),
                    .sinks = try get(w, a ++ "learnable_sink_param", .{i}),
                },
                .geometry = .{
                    .heads = @intCast(c.sparse_heads),
                    .nope = @intCast(c.nope_dim),
                    .rope = @intCast(c.rope_dim),
                    .v = @intCast(c.v_dim),
                    .latent = @intCast(c.kv_lora),
                    .theta = @floatCast(c.sparse_rope.theta),
                    .eps = d.rms_norm_eps,
                },
                .input_norm = try get(w, p ++ "{d}.input_layernorm.weight", .{i}),
                .post_norm = try get(w, p ++ "{d}.post_attention_layernorm.weight", .{i}),
                .mlp = .{
                    .gate = try m.lin(w, p ++ "{d}.mlp.gate_proj", .{i}),
                    .up = try m.lin(w, p ++ "{d}.mlp.up_proj", .{i}),
                    .down = try m.lin(w, p ++ "{d}.mlp.down_proj", .{i}),
                },
                .target = target,
            };
            var g_buf: [160]u8 = undefined;
            var u_buf: [160]u8 = undefined;
            const g_base = try std.fmt.bufPrint(&g_buf, p ++ "{d}.mlp.gate_proj", .{i});
            const u_base = try std.fmt.bufPrint(&u_buf, p ++ "{d}.mlp.up_proj", .{i});
            ly.mlp_shared = try fusePair(m, w, &ly.mlp.gate, &ly.mlp.up, g_base, u_base, 64);
            if (ly.mlp_shared != null) any_mlp_shared = true;
        }

        const lc = p ++ "logit_correction.";
        const lc_out = try m.lin(w, lc ++ "out_proj", .{});
        const lc_rank: usize = if (d.logit_correction_rank > 0)
            @intCast(d.logit_correction_rank)
        else if (lc_out.stq) |b|
            @intCast(b.inDim())
        else blk: {
            const lc_out_sh = api.getShape(lc_out.w);
            if (lc_out_sh.len == 2) break :blk @intCast(lc_out_sh[1]);
            return error.Hy4DflyConfig;
        };

        const slot_scale = try get(w, lc ++ "slot_scale", .{});
        const ss_sh = api.getShape(slot_scale);
        const ss_len: usize = if (ss_sh.len >= 1) @intCast(ss_sh[0]) else 0;
        if (ss_len < d.draft) return error.Hy4DflyConfig;

        const conf_w = try get(w, p ++ "confidence_head.proj.weight", .{});
        const cw_sh = api.getShape(conf_w);
        const cw_last: usize = if (cw_sh.len >= 1) @intCast(cw_sh[cw_sh.len - 1]) else 0;
        const expect_conf_in: usize = @as(usize, c.dim) + lc_rank;
        if (cw_last != expect_conf_in or api.size(conf_w) != expect_conf_in) return error.Hy4DflyConfig;
        const conf_b = try get(w, p ++ "confidence_head.proj.bias", .{});
        if (api.size(conf_b) < 1) return error.Hy4DflyConfig;

        var lc_gate = try m.lin(w, lc ++ "gate_proj", .{});
        var lc_up = try m.lin(w, lc ++ "up_proj", .{});
        const lc_shared = try fusePair(m, w, &lc_gate, &lc_up, lc ++ "gate_proj", lc ++ "up_proj", @intCast(max_batch_slots));

        var swiglu_one: Arr = api.empty();
        errdefer if (swiglu_one.ctx != null) api.free(swiglu_one);
        if (any_mlp_shared) {
            const wide = api.engine.widePhase();
            defer wide.end();
            swiglu_one = try api.newData(&[_]f32{1.0}, &.{1}, .float32);
            try api.eval(swiglu_one);
        }

        const out: Drafter = .{
            .gpa = gpa,
            .layers = layers,
            .enorm = try get(w, p ++ "mtp_fusion.enorm.weight", .{}),
            .hnorm = try get(w, p ++ "mtp_fusion.hnorm.weight", .{}),
            .eh_proj = try m.lin(w, p ++ "mtp_fusion.eh_proj", .{}),
            .fusion_gate = try get(w, p ++ "mtp_fusion.gate", .{}),
            .fusion_gate1 = try get(w, p ++ "mtp_fusion.gate1", .{}),
            .fusion_gate2 = try get(w, p ++ "mtp_fusion.gate2", .{}),
            .lc_embed_norm = try get(w, lc ++ "embed_norm.weight", .{}),
            .lc_hidden_norm = try get(w, lc ++ "hidden_norm.weight", .{}),
            .lc_gate = lc_gate,
            .lc_up = lc_up,
            .lc_down = try m.lin(w, lc ++ "down_proj", .{}),
            .lc_out = lc_out,
            .lc_slot_scale = slot_scale,
            .lc_rank = lc_rank,
            .lc_shared = lc_shared,
            .conf_w = conf_w,
            .conf_b = conf_b,
            .final_norm = try get(w, p ++ "final_norm.weight", .{}),
            .sample_from_anchor = d.sample_from_anchor,
            .swiglu_one = swiglu_one,
        };
        m.keep_hidden = true;
        return out;
    }

    pub fn deinit(self: *Drafter) void {
        if (self.swiglu_one.ctx != null) api.free(self.swiglu_one);
        self.gpa.free(self.layers);
    }

    /// Query width passed through the 5 draft decoder layers:
    /// `draft` (7) when `sample_from_anchor = true`, else `draft + 1` (8).
    pub fn queryWidth(self: *const Drafter, n_draft: usize) usize {
        return if (self.sample_from_anchor) n_draft else n_draft + 1;
    }

    /// First draft slot index inside the decoder output:
    /// `0` when `sample_from_anchor = true`, else `1`.
    pub fn slotOffset(self: *const Drafter) usize {
        return if (self.sample_from_anchor) 0 else 1;
    }

    /// A drafted block: `ids` is `[t_bonus, d_0, ..., d_{n_draft-1}]` (length `verify_width`),
    /// `conf` is each draft's raw confidence logit `f32` (length `n_draft`).
    pub const Draft = struct {
        gpa: std.mem.Allocator,
        ids: []u32,
        conf: []f32,

        pub fn deinit(self: *Draft) void {
            self.gpa.free(self.ids);
            self.gpa.free(self.conf);
        }
    };

    pub fn draft(self: *const Drafter, m: *Model, t1: u32) !Draft {
        return self.draftLimit(m, t1, null);
    }

    /// `draft` capped to `max_drafts` slots, skipping corrected-logits materialization on GPU
    /// via fused `hy4_dfly21_lc_add_argmax` + `hy4_dfly21_lc_argmax_reduce`.
    pub fn draftLimit(self: *const Drafter, m: *Model, t1: u32, max_drafts: ?usize) !Draft {
        const cap: usize = m.config.dfly.draft;
        const n_draft: usize = @min(max_drafts orelse cap, cap);
        if (n_draft == 0) return error.Hy4RowsWidth;
        var o: Ops = .{ .s = m.s };
        defer o.deinit();
        const previous = Model.beginPass(.mtp_draft, 1, self.queryWidth(n_draft));
        defer _ = api.engine.setPassPhase(previous);
        const out = try self.forwardBlockFor(&o, m, t1, n_draft);
        const best = out.best;
        const conf = out.conf;
        try api.evalAll(&.{ best, conf });
        const ids = try self.gpa.alloc(u32, n_draft + 1);
        errdefer self.gpa.free(ids);
        ids[0] = t1;
        return hostDraft(
            self.gpa,
            ids,
            (try api.hostResult(u32, best, @intCast(m.config.vocab))).ptr,
            (try api.hostResult(f32, conf, null)).ptr,
        );
    }

    /// One block's outputs in `o`: `conf [n_draft] f32` (raw confidence logits) and greedy `best [n_draft] u32`.
    pub const Block = struct { conf: Arr, best: Arr };

    fn applyFuse012(self: *const Drafter, o: *Ops, e: Arr, f: Arr, q: usize, dim: c_int) !Arr {
        if (api.streamIsGpu(o.s) and checkDt(api.dtype(e)) and checkDt(api.dtype(f)) and checkDt(api.dtype(self.fusion_gate)) and
            api.dtype(self.fusion_gate1) == api.dtype(self.fusion_gate) and api.dtype(self.fusion_gate2) == api.dtype(self.fusion_gate))
        {
            return o.own(try fuseRows(o.s, e, f, self.fusion_gate, self.fusion_gate1, self.fusion_gate2, q, .float32, true));
        }
        // CPU fallback (bit-exact equation for non-GPU host tests).
        const bs: usize = @intCast(api.getShape(f)[0]);
        const total = bs * q;
        const gates = [_]Arr{ self.fusion_gate, self.fusion_gate1, self.fusion_gate2 };
        var rows = try self.gpa.alloc(Arr, total);
        defer self.gpa.free(rows);
        for (0..bs) |b| {
            const fb = try o.slice(f, 0, @intCast(b), @intCast(b + 1));
            for (0..q) |s| {
                const ri: c_int = ci(if (s == 0) b else bs);
                const es = try o.slice(e, 0, ri, ri + 1);
                rows[b * q + s] = if (s < 3)
                    try o.binary(.add, es, try o.binary(.mul, fb, try o.reshape(try o.cast(gates[s], .float32), &.{ 1, dim })))
                else
                    es;
            }
        }
        return o.concat(rows, 0);
    }

    fn pairNormConcatAs(o: *Ops, a: Arr, b: Arr, wa: Arr, wb: Arr, eps: f32, out_dt: api.Dtype) !Arr {
        if (api.streamIsGpu(o.s) and checkDt(api.dtype(a)) and checkDt(api.dtype(b)) and
            checkDt(api.dtype(wa)) and api.dtype(wb) == api.dtype(wa))
        {
            return o.own(try lcPrepLaunch(o.s, a, b, wa, wb, eps, out_dt));
        }
        const cat = try o.concat(&.{
            try fwd.norm(o, a, wa, eps),
            try fwd.norm(o, b, wb, eps),
        }, 1);
        return if (out_dt == .float32) cat else o.cast(cat, out_dt);
    }

    fn addRms(o: *Ops, x: Arr, y: Arr, w: Arr, eps: f32, write_sum: bool, transpose_n: usize, transpose_t: usize, norm_dt: api.Dtype) !struct { sum: Arr, norm: Arr } {
        if (api.streamIsGpu(o.s) and checkDt(api.dtype(x)) and checkDt(api.dtype(y)) and checkDt(api.dtype(w))) {
            const pair = try addRmsLaunchAs(o.s, x, y, w, eps, write_sum, transpose_n, transpose_t, norm_dt);
            const sum_arr = o.own(pair[0]) catch |err| {
                api.free(pair[1]);
                return err;
            };
            return .{ .sum = sum_arr, .norm = try o.own(pair[1]) };
        }
        const sum_arr = try o.binary(.add, if (api.dtype(x) == .float32) x else try o.cast(x, .float32), if (api.dtype(y) == .float32) y else try o.cast(y, .float32));
        const norm_in = if (transpose_n > 0) blk: {
            const dim = api.getShape(x)[1];
            const s3 = try o.reshape(sum_arr, &.{ ci(transpose_n), ci(transpose_t), dim });
            const st = try o.contiguous(try o.transpose(s3, &.{ 1, 0, 2 }));
            break :blk try o.reshape(st, &.{ ci(transpose_n * transpose_t), dim });
        } else sum_arr;
        const n_out = try fwd.norm(o, norm_in, w, eps);
        return .{ .sum = sum_arr, .norm = if (norm_dt == .float32) n_out else try o.cast(n_out, norm_dt) };
    }

    // Fused `mlp_shared` covers all 1..64 rows: its sliced `views` stay non-contiguous on axis 2, and on
    // 1..3 rows `tryPinnedCountedBf16` + `lcSwigluScaleLaunch` (~23 us) also beats `linearPairCounted` (~40 us).
    fn applyMlp(self: *const Drafter, o: *Ops, ly: *const Layer, x: Arr, allow_stored_out: bool) !Arr {
        if (api.streamIsGpu(o.s) and self.swiglu_one.ctx != null) {
            if (ly.mlp_shared) |sh| if (ly.mlp.gate.stq) |gb| {
                if (try sharedPair(o, x, sh, gb.dec)) |pair| {
                    const rows: usize = @intCast(api.getShape(x)[0]);
                    const act_dt: api.Dtype = if (rows <= counted_rows_max and ly.mlp.down.stq != null) .float32 else linInputDtype(ly.mlp.down);
                    const act = try o.own(try lcSwigluScaleLaunch(o.s, pair[0], pair[1], self.swiglu_one, 0, act_dt));
                    return if (allow_stored_out) fwd.linearStored(o, act, ly.mlp.down) else fwd.linear(o, act, ly.mlp.down);
                }
            };
        }
        return fwd.swiglu(o, x, ly.mlp, null);
    }

    fn lcPrep(self: *const Drafter, o: *Ops, h: Arr, prev_e: Arr, eps: f32, n: usize) !Arr {
        // Exact SGLang PR #61121 order: hidden_norm FIRST, embed_norm SECOND.
        const use_shared = self.lc_shared != null and self.lc_gate.stq != null and checkDt(api.dtype(self.lc_slot_scale));
        const out_dt = lcInputDtype(api.streamIsGpu(o.s), n, use_shared, self.lc_gate.stq != null, self.lc_up.stq != null);
        return pairNormConcatAs(o, h, prev_e, self.lc_hidden_norm, self.lc_embed_norm, eps, out_dt);
    }

    fn lcLow(self: *const Drafter, o: *Ops, c_s: Arr, slot: usize, n: usize) !Arr {
        const gpu = api.streamIsGpu(o.s);
        const scale_ok = checkDt(api.dtype(self.lc_slot_scale));
        const project = if (gpu and scale_ok) &fwd.linearStored else &fwd.linear;
        const pair: [2]Arr = blk: {
            if (gpu and scale_ok) {
                if (self.lc_shared) |sh| if (self.lc_gate.stq) |gb| {
                    if (try sharedPair(o, c_s, sh, gb.dec)) |gu| break :blk gu;
                };
            }
            break :blk .{ try project(o, c_s, self.lc_gate), try project(o, c_s, self.lc_up) };
        };
        const g = pair[0];
        const u = pair[1];
        if (gpu and scale_ok and checkDt(api.dtype(g)) and checkDt(api.dtype(u))) {
            const act_dt = lcActDtype(gpu, n, self.lc_down.stq != null);
            const act = try o.own(try lcSwigluScaleLaunch(o.s, g, u, self.lc_slot_scale, slot, act_dt));
            return project(o, act, self.lc_down);
        }
        const g_f32 = if (api.dtype(g) == .float32) g else try o.cast(g, .float32);
        const u_f32 = if (api.dtype(u) == .float32) u else try o.cast(u, .float32);
        const act = try o.binary(.mul, try o.silu(g_f32), u_f32);
        const down = try project(o, act, self.lc_down);
        const sc = try o.slice(try o.cast(self.lc_slot_scale, .float32), 0, @intCast(slot), @intCast(slot + 1));
        return o.binary(.mul, down, sc);
    }

    fn lcCorrectAndPick(self: *const Drafter, o: *Ops, base_s: Arr, lc_low_s: Arr) !Arr {
        if (api.streamIsGpu(o.s) and self.lc_out.stq != null) {
            const delta = try fwd.linearStored(o, lc_low_s, self.lc_out);
            return o.own(try addArgmaxLaunch(o.s, base_s, delta));
        }
        if (api.streamIsGpu(o.s) and self.lc_out.stq == null and
            checkDt(api.dtype(base_s)) and checkDt(api.dtype(self.lc_out.w)) and checkDt(api.dtype(lc_low_s)))
        {
            return o.own(try lcAddArgmaxLaunch(o.s, base_s, self.lc_out.w, lc_low_s, null));
        }
        const delta = try fwd.linear(o, lc_low_s, self.lc_out);
        const corrected = try o.binary(.add, base_s, delta);
        const am = try o.own(try api.argmaxAxis(corrected, 1, false));
        return o.contiguous(try o.cast(am, .uint32));
    }

    fn lcConf(self: *const Drafter, o: *Ops, h: Arr, lc_low_s: Arr) !Arr {
        if (api.streamIsGpu(o.s) and checkDt(api.dtype(h)) and checkDt(api.dtype(lc_low_s)) and checkDt(api.dtype(self.conf_w)) and checkDt(api.dtype(self.conf_b))) {
            return o.own(try confidenceLaunch(o.s, h, lc_low_s, self.conf_w, self.conf_b));
        }
        const z = try o.concat(&.{ h, lc_low_s }, 1);
        const raw = try o.binary(.add, try fwd.linearF32(o, z, self.conf_w), try o.cast(self.conf_b, .float32));
        return o.reshape(raw, &.{api.getShape(h)[0]});
    }

    fn forwardBlockFor(self: *const Drafter, o: *Ops, m: *Model, t1: u32, n_draft: usize) !Block {
        const c = m.config;
        const q_len = self.queryWidth(n_draft);
        const t: c_int = @intCast(q_len);
        const req_ = m.reqConst();
        const h = req_.last_hidden orelse return error.Hy4DflyNoHandover;
        const p0: c_int = req_.ropePosition(req_.pos);
        const ids = [_]u32{ t1, c.dfly.mask_id };
        const dim: c_int = @intCast(c.dim);

        var x: Arr = api.empty();
        defer if (x.ctx != null) api.free(x);
        var prev_e: Arr = api.empty();
        defer if (prev_e.ctx != null) api.free(prev_e);
        {
            var init_o: Ops = .{ .s = o.s };
            defer init_o.deinit();
            const e = try embedRows(&init_o, m, ids[0..@min(q_len, 2)]);
            const e0 = try init_o.slice(e, 0, 0, 1);
            const dfly_eps = c.dfly.rms_norm_eps;
            const h_final = try fwd.norm(&init_o, try init_o.reshape(h, &.{ 1, dim }), m.final_norm, c.eps);
            const eh_in = try pairNormConcatAs(&init_o, e0, h_final, self.enorm, self.hnorm, dfly_eps, .float32);
            const f = try fwd.linear(&init_o, eh_in, self.eh_proj);
            x = try init_o.result(try self.applyFuse012(&init_o, e, f, q_len, dim));
            prev_e = try init_o.result(e0);
        }

        // 5 draft decoder layers: single-stream pre-norm + causal GatedMLA (shared target sym_i8_gs16 KV)
        // + post_proj_norm (wired via ly.attn.post_norm) + dense SwiGLU FFN.
        const gpu = api.streamIsGpu(o.s);
        const dfly_eps = c.dfly.rms_norm_eps;
        var masks: BlockMasks = .{};
        var layer_in: Arr = api.empty();
        defer if (layer_in.ctx != null) api.free(layer_in);
        for (self.layers, 0..) |*ly, li| {
            var ol: Ops = .{ .s = o.s };
            defer ol.deinit();
            const a = if (layer_in.ctx != null) blk: {
                const owned = try ol.own(layer_in);
                layer_in = api.empty();
                break :blk owned;
            } else try fwd.norm(&ol, x, ly.input_norm, dfly_eps);
            const pr = try fwd.project(&ol, a, ly.attn, ly.geometry, p0);
            const packed_keys = if (BatchKeys.serves(o.s, ly.geometry, t))
                try BatchKeys.pack(&ol, &.{try PackedKeys.prefix(m, ly.target, req_)}, pr.c, pr.k_pe, 0, t)
            else
                null;
            const shared = if (packed_keys == null) try m.sharedRows(&ol, ly.target) else null;
            const keys_c = if (packed_keys) |k| k.c else try ol.concat(&.{ shared.?.c, pr.c }, 0);
            const keys_pe = if (packed_keys) |k| k.pe else try ol.concat(&.{ shared.?.k_pe, pr.k_pe }, 0);
            const keep = if (req_.last_picks[ly.target]) |pk| pk.keep else null;
            const mask = try masks.get(&ol, o, t, api.getShape(keys_c)[0] - t, keep);
            const attn_y = try fwd.attendDrafter(&ol, .{ .gate = try fwd.linearStored(&ol, a, ly.attn.gate), .whole = true }, pr.q, keys_c, keys_pe, ly.attn, ly.geometry, mask);
            const mlp_dt = mlpInputDtype(gpu, q_len, ly.mlp_shared != null and self.swiglu_one.ctx != null, ly.mlp.gate.stq != null, ly.mlp.up.stq != null);
            const post = try addRms(&ol, x, attn_y, ly.post_norm, dfly_eps, true, 0, 0, mlp_dt);
            const fuse_post = li + 1 < self.layers.len or (self.slotOffset() == 0 and n_draft == q_len);
            const ffn = try self.applyMlp(&ol, ly, post.norm, fuse_post);
            if (li + 1 < self.layers.len) {
                const next = try addRms(&ol, post.sum, ffn, self.layers[li + 1].input_norm, dfly_eps, true, 0, 0, .float32);
                const next_x = try ol.result(next.sum);
                errdefer api.free(next_x);
                const next_a = try ol.result(next.norm);
                api.free(x);
                x = next_x;
                layer_in = next_a;
            } else if (self.slotOffset() == 0 and n_draft == q_len) {
                const fin = try addRms(&ol, post.sum, ffn, self.final_norm, dfly_eps, false, 0, 0, .float32);
                layer_in = try ol.result(fin.norm);
                api.free(x);
                x = api.empty();
            } else {
                const next_x = try ol.result(try ol.binary(.add, post.sum, ffn));
                api.free(x);
                x = next_x;
            }
        }

        const hf = if (layer_in.ctx != null) blk: {
            const h_out = try o.own(layer_in);
            layer_in = api.empty();
            break :blk h_out;
        } else blk: {
            const off: c_int = @intCast(self.slotOffset());
            const h_out = try fwd.norm(o, try o.slice(x, 0, off, off + @as(c_int, @intCast(n_draft))), self.final_norm, dfly_eps);
            api.free(x);
            x = api.empty();
            break :blk h_out;
        };

        return self.correctBlock(o, m, hf, &prev_e, 1, n_draft);
    }

    // Position-major rows keep each correction step contiguous. Only the next embedding
    // depends on the pick, so confidence can run once over the entire block.
    fn correctBlock(self: *const Drafter, o: *Ops, m: *Model, hf_all: Arr, prev_e: *Arr, n: usize, n_use: usize) !Block {
        const base_all = blk: {
            const nax = draftHeadNax(n * n_use, trellis.kernels.gemmNaxOn());
            // Match stq_bank.apply's joined-row projection, leaving its BF16 result
            // stored until the greedy correction adds it in FP32.
            if (self.lc_out.stq != null and api.streamIsGpu(o.s) and
                trellis.stq_bank.joinedRow32(hf_all, fwd.joinedRowsMax()))
            {
                if (m.lm_head_stq) |b| {
                    const phase = Model.beginPass(.mtp_draft, 0, n * n_use);
                    defer _ = api.engine.setPassPhase(phase);
                    const xb = try o.cast(hf_all, .bfloat16);
                    break :blk try o.own(try trellis.linear.linearWith(o.s, xb, .{ .trellis = b.w, .suh = b.suh, .svh = b.svh }, b.dec, .{
                        .rows = .{ .exact = true, .wide = true, .lm_head_nax = nax, .i8_row32 = true },
                        .decoded_billed = true,
                    }));
                }
            }
            const scope = m.pushRowsLmHeadNax(nax);
            defer scope.end();
            break :blk try m.lmHead(o, hf_all);
        };

        var best_steps: [max_probe_slots]Arr = undefined;
        var low_steps: [max_probe_slots]Arr = undefined;
        for (0..n_use) |s| {
            var os: Ops = .{ .s = o.s };
            defer os.deinit();
            const r0: c_int = @intCast(s * n);
            const r1: c_int = @intCast((s + 1) * n);
            const hs = try os.slice(hf_all, 0, r0, r1);
            const base_s = try os.slice(base_all, 0, r0, r1);
            const c_s = try self.lcPrep(&os, hs, prev_e.*, m.config.dfly.rms_norm_eps, n);
            const lc_low_s = try self.lcLow(&os, c_s, s, n);
            const best_s = try self.lcCorrectAndPick(&os, base_s, lc_low_s);
            best_steps[s] = try o.own(try os.result(best_s));
            low_steps[s] = try o.own(try os.result(lc_low_s));
            if (s + 1 < n_use) {
                const next_e = try os.result(try embedRowIds(&os, m, best_s, n));
                api.free(prev_e.*);
                prev_e.* = next_e;
            } else {
                api.free(prev_e.*);
                prev_e.* = api.empty();
            }
        }

        const all_best = if (n_use == 1) best_steps[0] else try o.concat(best_steps[0..n_use], 0);
        const low_all = if (n_use == 1) low_steps[0] else try o.concat(low_steps[0..n_use], 0);
        const all_conf = try self.lcConf(o, hf_all, low_all);
        return .{
            .conf = all_conf,
            .best = all_best,
        };
    }

    pub const max_batch_slots: usize = @import("hy4_config.zig").max_concurrent_slots;

    /// Batched DFly2.1 draft across `reqs.len` concurrent requests in ONE joined pass through
    /// all 5 draft layers, ONE batched `lm_head`, and `n_use` sequential rank-128 `logit_correction`
    /// steps, with ONE GPU wait.
    pub fn draftBatch(
        self: *const Drafter,
        m: *Model,
        reqs: []const *hy4_model.Request,
        t1s: []const u32,
        max_drafts: usize,
        out_drafts: []Draft,
    ) !void {
        const n = reqs.len;
        if (n == 0 or n > max_batch_slots or t1s.len != n or out_drafts.len != n) return error.Hy4RowsWidth;
        const c = m.config;
        const n_draft: usize = c.dfly.draft;
        const n_use: usize = @min(max_drafts, n_draft);
        if (n_use == 0) return error.Hy4RowsWidth;
        if (n == 1) {
            const lent = m.lend(reqs[0]);
            defer lent.end();
            out_drafts[0] = try self.draftLimit(m, t1s[0], n_use);
            return;
        }
        const q_len = self.queryWidth(n_use);
        const t: c_int = @intCast(q_len);
        const total: usize = n * q_len;
        if (total > 64) return error.Hy4RowsWidth;
        const previous = Model.beginPass(.mtp_draft, n, total);
        defer _ = api.engine.setPassPhase(previous);
        const dim: c_int = @intCast(c.dim);
        var o: Ops = .{ .s = m.s };
        defer o.deinit();

        var flat_pos: [64]c_int = undefined;
        for (reqs, 0..) |req_i, i| {
            const p0: c_int = req_i.ropePosition(req_i.pos);
            for (0..q_len) |k| flat_pos[i * q_len + k] = p0 + @as(c_int, @intCast(k));
        }

        var x: Arr = api.empty();
        defer if (x.ctx != null) api.free(x);
        var prev_e: Arr = api.empty();
        defer if (prev_e.ctx != null) api.free(prev_e);
        {
            var init_o: Ops = .{ .s = o.s };
            defer init_o.deinit();
            var embed_ids: [max_batch_slots + 1]u32 = undefined;
            @memcpy(embed_ids[0..n], t1s);
            embed_ids[n] = c.dfly.mask_id;
            const e_in = try embedRows(&init_o, m, embed_ids[0 .. n + @as(usize, @intFromBool(q_len > 1))]);
            const e0_all = try init_o.slice(e_in, 0, 0, @intCast(n));
            var h_parts: [max_batch_slots]Arr = undefined;
            for (reqs, 0..) |req_i, i| {
                const h = req_i.last_hidden orelse return error.Hy4DflyNoHandover;
                h_parts[i] = try init_o.reshape(h, &.{ 1, dim });
            }
            const dfly_eps = c.dfly.rms_norm_eps;
            const h_all = try init_o.own(try api.concat(h_parts[0..n], 0));
            const h_final = try fwd.norm(&init_o, h_all, m.final_norm, c.eps);
            const eh_bf16 = api.streamIsGpu(o.s) and n > counted_rows_max and self.eh_proj.stq != null;
            const eh_in = try pairNormConcatAs(&init_o, e0_all, h_final, self.enorm, self.hnorm, dfly_eps, if (eh_bf16) .bfloat16 else .float32);
            const f_all = if (eh_bf16) try fwd.linearStored(&init_o, eh_in, self.eh_proj) else try fwd.linear(&init_o, eh_in, self.eh_proj);

            x = try init_o.result(try self.applyFuse012(&init_o, e_in, f_all, q_len, dim));
            prev_e = try init_o.result(e0_all);
        }

        const gpu = api.streamIsGpu(o.s);
        const row32_in = row32Bf16Input(gpu, total);
        const dfly_eps = c.dfly.rms_norm_eps;
        var masks: BlockMasks = .{};
        var layer_in: Arr = api.empty();
        defer if (layer_in.ctx != null) api.free(layer_in);
        for (self.layers, 0..) |*ly, li| {
            var ol: Ops = .{ .s = o.s };
            defer ol.deinit();
            var a = if (layer_in.ctx != null) blk: {
                const owned = try ol.own(layer_in);
                layer_in = api.empty();
                break :blk owned;
            } else try fwd.norm(&ol, x, ly.input_norm, dfly_eps);
            if (attnInputDtype(gpu, total, ly.attn.q_a.stq != null, ly.attn.gate.stq != null, linInputDtype(ly.attn.kv_a) == .bfloat16) == .bfloat16 and api.dtype(a) != .bfloat16) {
                a = try ol.cast(a, .bfloat16);
            }
            const q_dt: api.Dtype = if (row32_in and ly.attn.q_b.stq != null) .bfloat16 else .float32;
            const pr = try fwd.projectRowsJoined(&ol, a, ly.attn, ly.geometry, flat_pos[0..total], .float32, q_dt);
            const gate_all = try fwd.linearStored(&ol, a, ly.attn.gate);
            // Tail-only RoPE signals that both joined absorb kernels serve all rows.
            const q_lat = if (pr.q_pe_rows != null) try fwd.absorbQueryRows(&ol, pr.q_raw.?, ly.attn, ly.geometry) else null;
            const u_rows = if (q_lat != null) blk: {
                const buf = try ol.slot();
                try api.check(api.engine.freshArray(buf, &.{ ci(total), ly.geometry.heads, ly.geometry.latent }, .float32));
                break :blk buf.*;
            } else null;
            const kv_b32 = if (q_lat != null or fwd.absorbServes(ol.s, ly.attn.kv_b, ly.geometry, t)) null else try ol.cast(ly.attn.kv_b, .float32);
            var gated_parts: [max_batch_slots]Arr = undefined;
            var first: usize = 0;
            while (first < n) {
                var chunk: Ops = .{ .s = ol.s };
                defer chunk.deinit();
                const group = q_lat != null and BatchKeys.serves(ol.s, ly.geometry, t);
                const batch = group and ly.geometry.nope == 192 and api.size(ly.attn.sinks) == 32 and checkDt(api.dtype(ly.attn.sinks));
                var prefixes: [PackedKeys.capacity]PackedKeys.Prefix = undefined;
                var count: usize = 0;
                for (reqs[first..][0..@min(n - first, prefixes.len)]) |req| {
                    const share = try PackedKeys.prefix(m, ly.target, req);
                    if (batch and count > 0 and share.partition(t) != prefixes[0].partition(t)) break;
                    prefixes[count] = share;
                    count += 1;
                }
                defer first += count;
                const shares = prefixes[0..count];
                if (batch) {
                    if (try BatchKeys.pack(&chunk, shares, pr.c, pr.k_pe, first, t)) |keys_batch| {
                        try keys_batch.attend(&chunk, q_lat.?, pr.q_pe_rows.?, ly.attn.sinks, u_rows.?, ci(first) * t);
                        continue;
                    }
                }
                const keys = try PackedKeys.pack(&chunk, shares, pr.c, pr.k_pe, first, t);
                var j: usize = 0;
                while (j < count) {
                    const run = if (group) draftRun(keys.starts[0 .. count + 1], j) else 1;
                    defer j += run;
                    const i = first + j;
                    var sl: Ops = .{ .s = ol.s };
                    defer sl.deinit();
                    const r0: c_int = @intCast(i * q_len);
                    const r1 = r0 + ci(run) * t;
                    const width = keys.starts[j + 1] - keys.starts[j];
                    const cs = try sl.slice(keys.c, 0, keys.starts[j], keys.starts[j + run]);
                    const pes = try sl.slice(keys.pe, 0, keys.starts[j], keys.starts[j + run]);
                    const keys_c = if (run == 1) cs else try sl.reshape(cs, &.{ ci(run), width, ly.geometry.latent });
                    const keys_pe = if (run == 1) pes else try sl.reshape(pes, &.{ ci(run), width, ly.geometry.rope });
                    var blocks: [PackedKeys.capacity]Arr = undefined;
                    for (blocks[0..run], 0..) |*block, k|
                        block.* = try masks.get(&sl, &o, t, width - t, keys.keep[j + k]);
                    const mask = if (run == 1) blocks[0] else try sl.own(try api.concat(blocks[0..run], 0));
                    if (q_lat) |ql| {
                        const pe = try sl.slice(pr.q_pe_rows.?, 0, r0, r1);
                        _ = try fwd.attendDrafter(&sl, .{
                            .gate = gate_all,
                            .q_raw = try sl.slice(ql, 0, r0, r1),
                            .dst = .{ .block = u_rows.?, .row = r0 },
                        }, pe, keys_c, keys_pe, ly.attn, ly.geometry, mask);
                        continue;
                    }
                    const q_i = try sl.slice(pr.q_full.?, 1, r0, r1);
                    const q_raw_i = if (pr.q_raw) |qr| try sl.slice(qr, 1, r0, r1) else null;
                    const gate_i = try sl.slice(gate_all, 0, r0, r1);
                    const g_i = try fwd.attendDrafter(&sl, .{ .gate = gate_i, .kv_b32 = kv_b32, .whole = false, .q_raw = q_raw_i }, q_i, keys_c, keys_pe, ly.attn, ly.geometry, mask);
                    gated_parts[i] = try ol.own(try sl.result(g_i));
                }
            }
            const gated = if (u_rows) |u|
                try fwd.absorbValueGatedRows(&ol, u, gate_all, ly.attn, ly.geometry)
            else
                try ol.concat(gated_parts[0..n], 0);
            const attn_out = if (row32_in and ly.attn.o.stq != null) blk: {
                const o_raw = try fwd.linearStored(&ol, gated, ly.attn.o);
                break :blk try fwd.norm(&ol, o_raw, ly.attn.post_norm, ly.geometry.eps);
            } else try fwd.outputLocal(&ol, gated, ly.attn, ly.geometry, null);
            const mlp_dt = mlpInputDtype(gpu, total, ly.mlp_shared != null and self.swiglu_one.ctx != null, ly.mlp.gate.stq != null, ly.mlp.up.stq != null);
            const post = try addRms(&ol, x, attn_out, ly.post_norm, dfly_eps, true, 0, 0, mlp_dt);
            const fuse_post = li + 1 < self.layers.len or (self.slotOffset() == 0 and n_use == q_len);
            const ffn = try self.applyMlp(&ol, ly, post.norm, fuse_post);
            if (li + 1 < self.layers.len) {
                const next_ly = &self.layers[li + 1];
                const next_dt = attnInputDtype(gpu, total, next_ly.attn.q_a.stq != null, next_ly.attn.gate.stq != null, linInputDtype(next_ly.attn.kv_a) == .bfloat16);
                const next = try addRms(&ol, post.sum, ffn, next_ly.input_norm, dfly_eps, true, 0, 0, next_dt);
                const next_x = try ol.result(next.sum);
                errdefer api.free(next_x);
                const next_a = try ol.result(next.norm);
                api.free(x);
                x = next_x;
                layer_in = next_a;
            } else if (self.slotOffset() == 0 and n_use == q_len) {
                const fin = try addRms(&ol, post.sum, ffn, self.final_norm, dfly_eps, false, n, q_len, .float32);
                layer_in = try ol.result(fin.norm);
                api.free(x);
                x = api.empty();
            } else {
                const next_x = try ol.result(try ol.binary(.add, post.sum, ffn));
                api.free(x);
                x = next_x;
            }
        }

        const hf_all = if (layer_in.ctx != null) blk: {
            const h_out = try o.own(layer_in);
            layer_in = api.empty();
            break :blk h_out;
        } else blk: {
            const off: c_int = @intCast(self.slotOffset());
            var mo: Ops = .{ .s = o.s };
            defer mo.deinit();
            const x3 = try mo.reshape(x, &.{ @intCast(n), t, dim });
            const slots = try mo.slice(x3, 1, off, off + @as(c_int, @intCast(n_use)));
            const slots_t = try mo.contiguous(try mo.transpose(slots, &.{ 1, 0, 2 }));
            const h_out = try o.own(try mo.result(try fwd.norm(&mo, try mo.reshape(slots_t, &.{ @intCast(n_use * n), dim }), self.final_norm, dfly_eps)));
            api.free(x);
            x = api.empty();
            break :blk h_out;
        };

        const block = try self.correctBlock(&o, m, hf_all, &prev_e, n, n_use);
        const all_best = block.best;
        const all_conf = block.conf;
        try api.evalAll(&.{ all_best, all_conf });
        const best_host = try api.hostResult(u32, all_best, @intCast(c.vocab));
        const conf_host = try api.hostResult(f32, all_conf, null);

        var made: usize = 0;
        errdefer for (out_drafts[0..made]) |*d| d.deinit();
        for (0..n) |i| {
            const ids = try self.gpa.alloc(u32, n_use + 1);
            errdefer self.gpa.free(ids);
            const conf = try self.gpa.alloc(f32, n_use);
            ids[0] = t1s[i];
            for (0..n_use) |s| {
                ids[1 + s] = best_host[s * n + i];
                conf[s] = conf_host[s * n + i];
            }
            out_drafts[i] = .{ .gpa = self.gpa, .ids = ids, .conf = conf };
            made = i + 1;
        }
    }
};

/// Copies `best_rows` into `ids[1..]` and duplicates `conf_rows`; null pointers return `error.HostRead`.
pub fn hostDraft(gpa: std.mem.Allocator, ids: []u32, best: ?[*]const u32, conf: ?[*]const f32) !Drafter.Draft {
    const n_draft = ids.len - 1;
    const best_rows = (best orelse return error.HostRead)[0..n_draft];
    const conf_rows = (conf orelse return error.HostRead)[0..n_draft];
    const conf_out = try gpa.dupe(f32, conf_rows);
    @memcpy(ids[1..], best_rows);
    return .{ .gpa = gpa, .ids = ids, .conf = conf_out };
}

/// Converts a raw DFly2.1 confidence logit (`f32`) to a finite probability in `[0, 1]`.
/// Maps `NaN` to `0.0`, `-inf` / large negative logits to `0.0`, and `+inf` / large positive logits to `1.0`.
pub fn confidenceProb(logit: f32) f32 {
    const p = 1.0 / (1.0 + @exp(-logit));
    return if (std.math.isFinite(p)) std.math.clamp(p, 0.0, 1.0) else 0.0;
}

/// Acceptance probe tally over drafted blocks.
pub const Tally = struct {
    blocks: usize = 0,
    reached: [max_probe_slots]usize = @splat(0),
    accepted: [max_probe_slots]usize = @splat(0),
    alone: [max_probe_slots]usize = @splat(0),
    conf: [max_probe_slots]f64 = @splat(0),

    pub fn score(self: *Tally, drafts: []const u32, conf: []const f32, want: []const u32) void {
        self.blocks += 1;
        var run = true;
        for (drafts, conf, want, 0..) |id, cf, w, k| {
            if (run) self.reached[k] += 1;
            run = run and id == w;
            if (run) self.accepted[k] += 1;
            if (id == w) self.alone[k] += 1;
            if (std.math.isFinite(cf)) self.conf[k] += cf;
        }
    }

    pub fn add(self: *Tally, other: *const Tally) void {
        self.blocks += other.blocks;
        inline for (.{ "reached", "accepted", "alone", "conf" }) |f| {
            for (&@field(self, f), @field(other, f)) |*a, b| a.* += b;
        }
    }

    pub fn log(self: *const Tally, label: []const u8, slots: usize) void {
        const sushi_log = @import("../log.zig");
        var sum: usize = 0;
        for (self.accepted[0..slots]) |n| sum += n;
        const blocks: f64 = @floatFromInt(@max(self.blocks, 1));
        sushi_log.info("[dfly-probe] {s}: {d} blocks, {d:.3} accepted a block (of {d})\n", .{ label, self.blocks, @as(f64, @floatFromInt(sum)) / blocks, slots });
        for (0..slots) |k| {
            const reached: f64 = @floatFromInt(@max(self.reached[k], 1));
            sushi_log.info("[dfly-probe] {s} slot {d}: accepted {d:.3} given the slots before ({d}/{d}), matched alone {d:.3}, confidence {d:.3}\n", .{
                label,                                               k + 1,
                @as(f64, @floatFromInt(self.accepted[k])) / reached, self.accepted[k],
                self.reached[k],                                     @as(f64, @floatFromInt(self.alone[k])) / blocks,
                self.conf[k] / blocks,
            });
        }
    }
};

/// The probe's built-in prompts, chat-formatted with thinking off: a code reply and a prose reply.
pub const probe_prompts = [_][]const u8{
    probeTurn("Write a Python function that parses an ISO 8601 date string into a datetime, with a docstring and three unit tests."),
    probeTurn("Explain in three paragraphs why the sky is blue and why sunsets are red."),
};

fn probeTurn(comptime user: []const u8) []const u8 {
    return "<\u{ff5c}hy_start:opensource\u{ff5c}>system<\u{ff5c}hy_middle:opensource\u{ff5c}><\u{ff5c}reasoning_mode:opensource\u{ff5c}>reasoning_effort:no_think<\u{ff5c}hy_end:opensource\u{ff5c}>" ++
        "<\u{ff5c}hy_start:opensource\u{ff5c}>user<\u{ff5c}hy_middle:opensource\u{ff5c}>" ++ user ++ "<\u{ff5c}hy_end:opensource\u{ff5c}>" ++
        "<\u{ff5c}hy_start:opensource\u{ff5c}>assistant<\u{ff5c}hy_middle:opensource\u{ff5c}><think:opensource></think:opensource>";
}

/// Scores drafted blocks against greedy continuation every `every` tokens, then resets `m`.
pub fn probe(d: *const Drafter, m: *Model, prompt: []const u32, tokens: usize, every: usize, tally: *Tally) !void {
    const gpa = d.gpa;
    const slots: usize = m.config.dfly.draft;
    if (slots > max_probe_slots or every == 0) return error.Hy4DflyProbe;
    m.reset();
    defer m.reset();
    const out = try gpa.alloc(u32, tokens);
    defer gpa.free(out);
    const at = try gpa.alloc(?Drafter.Draft, tokens);
    defer {
        for (at) |*b| if (b.*) |*v| v.deinit();
        gpa.free(at);
    }
    @memset(at, null);
    var next = try greedy(m, prompt);
    var n: usize = 0;
    while (n < tokens) {
        if (n % every == 0) at[n] = try d.draft(m, next);
        out[n] = next;
        n += 1;
        if (next == m.config.eos) break;
        next = try greedy(m, &.{next});
    }
    var probs: [max_probe_slots]f32 = undefined;
    for (at[0..n], 0..) |b, i| {
        const blk = b orelse continue;
        if (i + slots >= n) break;
        const n_conf = @min(blk.conf.len, @min(blk.ids.len -| 1, slots));
        for (blk.conf[0..n_conf], probs[0..n_conf]) |logit, *p| {
            p.* = confidenceProb(logit);
        }
        tally.score(blk.ids[1..][0..n_conf], probs[0..n_conf], out[i + 1 ..][0..n_conf]);
    }
}

fn greedy(m: *Model, ids: []const u32) !u32 {
    var o: Ops = .{ .s = m.s };
    defer o.deinit();
    if (m.experts) |e| e.beginForward();
    defer if (m.experts) |e| e.finishForward(ids.len);
    const logits = try o.own(try m.forwardReadout(ids, .last));
    const am = try o.own(try api.argmaxAxis(logits, 1, false));
    const best = try o.contiguous(try o.cast(am, .uint32));
    try api.eval(best);
    return (try api.hostResult(u32, best, @intCast(m.config.vocab)))[0];
}

fn embedRows(o: *Ops, m: *Model, ids: []const u32) !Arr {
    if (m.embed_gpu) |g| return o.own(try g.rows(m.gpa, o.s, ids));
    if (m.embed_gather == null) {
        return embedRowIds(o, m, try o.own(try api.newData(ids.ptr, &.{ci(ids.len)}, .uint32)), ids.len);
    }
    const streams = try o.own(try m.embedStreams(ids));
    return o.reshape(try o.slice(streams, 1, 0, 1), &.{ @intCast(ids.len), @intCast(m.config.dim) });
}

fn embedRowIds(o: *Ops, m: *Model, ids: Arr, n: usize) !Arr {
    if (m.embed_gpu) |g| return embedPredictions(o, g, ids, n, m.config.dim, m.config.vocab);
    if (m.embed_gather) |_| {
        try api.eval(ids);
        const host_ptr = try api.hostResult(u32, ids, @intCast(m.config.vocab));
        return embedRows(o, m, host_ptr[0..n]);
    }
    return o.cast(try o.take(m.embed, ids, 0), .float32);
}

fn embedPredictions(o: *Ops, g: trellis.stq_embed.Gather, ids: Arr, n: usize, dim: usize, vocab: usize) !Arr {
    const b = g.bank;
    const sh = api.getShape(b.w);
    if (sh.len != 4 or sh[0] != 1 or sh[1] != dim / 16 or sh[2] <= 0 or sh[3] <= 0 or
        trellis.format.kFromPackedDim(@intCast(sh[3])) == null or
        dim == 0 or dim % 128 != 0 or @rem(sh[2], 8) != 0 or @as(usize, @intCast(sh[2])) * 16 < vocab or
        api.dtype(b.w) != .uint16 or api.dtype(b.suh) != .float16 or api.dtype(b.svh) != .float16 or
        api.size(b.suh) < dim or api.size(b.svh) < @as(usize, @intCast(sh[2])) * 16 or api.size(ids) != n or api.dtype(ids) != .uint32)
        return error.BadTrellisShape;
    try b.dec.requireTable();

    // Gather eight adjacent output tiles per id, keeping each Hadamard block intact.
    var out = [1]Arr{api.empty()};
    try metal_def.launch(o.s, &embed_tiles_def, &.{ids}, &.{.{ .shape = &.{ci(n * 8)}, .dt = .int32 }}, .{ n * 8, 1, 1 }, .{ @min(256, n * 8), 1, 1 }, &.{}, &.{}, &out);
    const tiles = try o.own(out[0]);
    const sub = try o.contiguous(try o.take(b.w, tiles, 2));
    const dense = try o.own(try trellis.trunk_gemm.decodeDenseFor(o.s, sub, b.dec));
    try metal_def.launch(o.s, &embed_rows_def, &.{ dense, b.suh, b.svh, ids }, &.{.{ .shape = &.{ ci(n), ci(dim) }, .dt = .float32 }}, .{ dim, n, 1 }, .{ 128, 1, 1 }, &.{.{ .name = "DIM", .v = ci(dim) }}, &.{}, &out);
    return o.own(out[0]);
}

// Below 256 keys the 512-wide latent score splits exactly in half on NAX
// for up to seven 32-head queries. Keep ragged prefixes unpadded.
fn draftRun(starts: []const c_int, first: usize) usize {
    const width = starts[first + 1] - starts[first];
    if (width >= 256) return 1;
    var end = first + 1;
    while (end + 1 < starts.len and starts[end + 1] - starts[end] == width) end += 1;
    return end - first;
}

// Cooler joins at most 16 contiguous inputs per dispatch. Alternate each request's
// prefix with its own causal block so attention can consume contiguous row views.
const PackedKeys = struct {
    const capacity = 8;
    c: Arr,
    pe: Arr,
    starts: [capacity + 1]c_int,
    keep: [capacity]?Arr,

    const Prefix = struct {
        kv: @import("../kv_quant.zig").KVQuantConfig,
        keys: hy4_kv.SlidingRing,
        pos: usize,
        picks: ?hy4_kv.Picks,

        fn length(self: *const Prefix) c_int {
            return if (self.picks) |pk| ci(api.size(pk.rows)) else ci(self.pos);
        }

        // Match steelPath and splitKNaxTileFor for [32*t, keys] x [keys, 512].
        // A negative tag distinguishes the two-half score path from unsplit scores.
        fn partition(self: *const Prefix, t: c_int) c_int {
            const k = self.length() + t;
            if (k < 256) return -1;
            if (!api.engine.tf32Units()) return 0;
            if (k >= 1024 and t <= 2 and trellis.device.current().class == .d) {
                const parts = @min(16, @divTrunc(k, 256));
                return @divTrunc(@divTrunc(k + parts - 1, parts) + 31, 32) * 32;
            }
            return if (k <= 1024) 0 else if (k <= 2048) 1024 else 2048;
        }
    };

    fn prefix(m: *Model, target: usize, req: *const hy4_model.Request) !Prefix {
        if (m.layers[target].indexer == null) return error.Hy4DflyTargetNotSparse;
        const st = &req.state[target];
        const sp = st.asSparseConst() orelse return error.Hy4DflyNoContext;
        if (req.pos == 0 or sp.rows == null) return error.Hy4DflyNoContext;
        return .{ .kv = req.kv, .keys = hy4_kv.sparseKeys(req.kv, st), .pos = req.pos, .picks = req.last_picks[target] };
    }

    // Joining two stored planes and decoding once saves launches from four full prefixes on.
    // Picks index separate stores, so never copy an entire long context to gather a few rows.
    fn decodePrefixes(o: *Ops, shares: []const Prefix) !?Arr {
        if (shares.len < 4) return null;
        for (shares) |share| if (share.picks != null or share.keys.c_scales == null) return null;
        var tmp: Ops = .{ .s = o.s };
        defer tmp.deinit();
        var codes: [capacity]Arr = undefined;
        var scales: [capacity]Arr = undefined;
        for (shares, 0..) |share, j| {
            codes[j] = try tmp.slice(share.keys.c.?, 0, 0, ci(share.pos));
            scales[j] = try tmp.slice(share.keys.c_scales.?, 0, 0, ci(share.pos));
        }
        const c = try tmp.own(try api.concat(codes[0..shares.len], 0));
        const sc = try tmp.own(try api.concat(scales[0..shares.len], 0));
        return try o.own(try latent.range(o.s, c, sc, latent.group_size));
    }

    fn pack(owner: *Ops, shares: []const Prefix, fresh: Arr, fresh_pe: Arr, first: usize, t: c_int) !PackedKeys {
        var local: Ops = .{ .s = owner.s };
        defer local.deinit();
        const decoded = try decodePrefixes(&local, shares);
        var cs: [2 * capacity]Arr = undefined;
        var pes: [2 * capacity]Arr = undefined;
        var keys: PackedKeys = undefined;
        keys.starts[0] = 0;
        for (shares, 0..) |share, j| {
            const r = ci(first + j) * t;
            var planes = share.keys;
            const pe = planes.k_pe.?;
            const end = ci(share.pos);
            if (share.picks) |pk| {
                cs[2 * j] = try hy4_kv.latentAt(share.kv, &local, &planes, pk.rows);
                pes[2 * j] = try local.take(pe, pk.rows, 0);
                keys.keep[j] = pk.keep;
            } else {
                const start = keys.starts[j] - ci(j) * t;
                cs[2 * j] = if (decoded) |all|
                    try local.slice(all, 0, start, start + end)
                else
                    try hy4_kv.latentRange(share.kv, &local, &planes, 0, end);
                pes[2 * j] = try local.slice(pe, 0, 0, end);
                keys.keep[j] = null;
            }
            cs[2 * j + 1] = try local.slice(fresh, 0, r, r + t);
            pes[2 * j + 1] = try local.slice(fresh_pe, 0, r, r + t);
            keys.starts[j + 1] = keys.starts[j] + api.getShape(cs[2 * j])[0] + t;
        }
        keys.c = try owner.own(try api.concat(cs[0 .. 2 * shares.len], 0));
        // Both RoPE sources are BF16. Mixed-width concat would issue one copy per input.
        const rope = try local.own(try api.concat(pes[0 .. 2 * shares.len], 0));
        keys.pe = try owner.own(try local.result(try local.cast(rope, .float32)));
        return keys;
    }
};

// Pad only within runs sharing the solo NAX reduction order. Sparse indices
// stay local to each cache, and the learned sink stays at the true row end.
const BatchKeys = struct {
    keep: Arr,
    split: c_int,
    c: Arr,
    pe: Arr,
    meta: Arr,
    groups: c_int,
    t: c_int,
    width: c_int,

    fn serves(s: api.Stream, g: fwd.AttnGeometry, t: c_int) bool {
        return g.latent == 512 and g.rope == 64 and g.heads == 32 and t <= 7 and api.streamIsGpu(s);
    }

    fn pack(o: *Ops, shares: []const PackedKeys.Prefix, fresh: Arr, rot: Arr, first: usize, t: c_int) !?BatchKeys {
        var args: [key_inputs.len]Arr = undefined;
        var meta: [4 + 2 * PackedKeys.capacity]c_int = @splat(0);
        var ids: [PackedKeys.capacity]Arr = undefined;
        var keeps: [PackedKeys.capacity]Arr = undefined;
        var selected: usize = 0;
        var offset: c_int = 0;
        meta[0] = t;
        for (shares, 0..) |share, j| {
            const len = share.length();
            if (share.keys.c_scales == null or len > 2048) return null;
            meta[1] = @max(meta[1], len + t);
            meta[4 + j] = len;
            if (share.picks) |pk| {
                ids[selected] = pk.rows;
                keeps[selected] = pk.keep;
                selected += 1;
                meta[12 + j] = offset + 1;
                offset += len;
            }
            args[3 * j] = share.keys.c.?;
            args[3 * j + 1] = share.keys.c_scales.?;
            args[3 * j + 2] = share.keys.k_pe.?;
        }
        const groups = ci(shares.len);
        const partition = shares[0].partition(t);
        const split = if (groups > 1 and partition > 0) partition else meta[1];
        const parts = @divTrunc(meta[1] + split - 1, split);
        // A two-way split can have a tail as small as one key. Keep both
        // views strided rather than padding the tail to another full prefix.
        // On non-NAX multi-request batches (width >= 256), round up to 4 cols
        // so short_probs and steel_gemm_fused get 16B-aligned float4 rows.
        const raw_width = if (parts == 2) meta[1] else parts * split;
        const align_nonnax = !api.engine.tf32Units() and groups > 1 and parts == 1 and raw_width >= 256;
        const width = if (align_nonnax) (raw_width + 3) & ~@as(c_int, 3) else raw_width;
        const out_split = if (parts == 1) width else split;
        meta[1] = width;
        meta[2] = parts;
        meta[3] = if (parts == 2) width else out_split;
        args[27] = switch (selected) {
            0 => try o.own(try api.newData(&[_]u32{0}, &.{1}, .uint32)),
            1 => ids[0],
            else => try o.concat(ids[0..selected], 0),
        };
        const keep = switch (selected) {
            0 => try o.own(try api.newData(&[_]bool{true}, &.{1}, .bool_)),
            1 => keeps[0],
            else => try o.concat(keeps[0..selected], 1),
        };
        const start = ci(first) * t;
        for (shares.len * 3..24) |i| args[i] = args[i % 3];
        args[24] = try o.slice(fresh, 0, start, start + groups * t);
        args[25] = try o.slice(rot, 0, start, start + groups * t);
        args[26] = try o.own(try api.newData(&meta, &.{meta.len}, .int32));
        var outs: [2]Arr = undefined;
        try metal_def.launch(o.s, &short_keys_def, &args, &.{
            .{ .shape = &.{ groups * width, 512 }, .dt = .float32 },
            .{ .shape = &.{ groups * width, 64 }, .dt = .float32 },
        }, .{ 128, (@as(usize, @intCast(width)) + 3) / 4, shares.len }, .{ 128, 1, 1 }, &.{}, &.{}, &outs);
        const c = o.own(outs[0]) catch |err| {
            api.free(outs[1]);
            return err;
        };
        return .{ .keep = keep, .split = out_split, .c = c, .pe = try o.own(outs[1]), .meta = args[26], .groups = groups, .t = t, .width = width };
    }

    fn attend(self: BatchKeys, o: *Ops, q: Arr, pe: Arr, sinks: Arr, dst: Arr, start: c_int) !void {
        const n = self.groups;
        const m = self.t * 32;
        const end = start + n * self.t;
        const qs = try o.slice(q, 0, start, end);
        const b = try o.reshape(self.c, &.{ n, self.width, 512 });
        const parts = if (self.width < 256) blk: {
            const a = try o.reshape(qs, &.{ n, m, 2, 256 });
            const k = try o.reshape(self.c, &.{ n, self.width, 2, 256 });
            break :blk try o.binary(.mm, try o.transpose(a, &.{ 0, 2, 1, 3 }), try o.transpose(k, &.{ 0, 2, 3, 1 }));
        } else try o.binary(.mm, try o.reshape(qs, &.{ n, m, 512 }), try o.transpose(b, &.{ 0, 2, 1 }));
        const qp = try o.reshape(try o.slice(pe, 0, start, end), &.{ n, m, 64 });
        const kp = try o.reshape(self.pe, &.{ n, self.width, 64 });
        const rope = try o.binary(.mm, qp, try o.transpose(kp, &.{ 0, 2, 1 }));
        var out: [1]Arr = undefined;
        const threads: usize = @intCast(32 * (@divTrunc(self.width, 128) + 1));
        try metal_def.launch(o.s, &short_probs_def, &.{ parts, rope, sinks, self.meta, self.keep }, &.{
            .{ .shape = &.{ n, m, self.width }, .dt = .float32 },
        }, .{ @as(usize, @intCast(n * m)) * threads, 1, 1 }, .{ threads, 1, 1 }, &.{}, &.{}, &out);
        const prob = try o.own(out[0]);
        const u = try o.reshape(try o.slice(dst, 0, start, end), &.{ n, m, 512 });
        // Dry probes may miss the split boundary by a few draft rows. Discover
        // the same reduction pipeline with one partition in that case.
        if (self.split == self.width and !api.engine.dryOn()) return api.check(api.engine.matmulInto(prob, b, u));

        const two = self.split < self.width and self.width <= 2 * self.split;
        const partial = if (two)
            try o.binary(.mm, try o.slice(prob, 2, 0, self.split), try o.slice(b, 1, 0, self.split))
        else blk: {
            // Softmax writes [request, partition, query, key] directly.
            const batches = n * @divExact(self.width, self.split);
            break :blk try o.binary(.mm, try o.reshape(prob, &.{ batches, m, self.split }), try o.reshape(b, &.{ batches, self.split, 512 }));
        };
        const tail = if (two)
            try o.binary(.mm, try o.slice(prob, 2, self.split, self.width), try o.slice(b, 1, self.split, self.width))
        else
            partial;
        try metal_def.launch(o.s, &value_sum_def, &.{ partial, tail, self.meta }, &.{
            .{ .shape = &.{ n, m, 512 }, .dt = .float32, .into = u },
        }, .{ 128, @intCast(m), @intCast(n) }, .{ 128, 1, 1 }, &.{}, &.{}, &out);
        api.free(out[0]);
    }
};

// Within a draft, query width is fixed and each unfiltered prefix spans its request's
// full context. Sparse keep bits can differ even at equal lengths.
const BlockMasks = struct {
    lengths: [Drafter.max_batch_slots]c_int = undefined,
    values: [Drafter.max_batch_slots]Arr = undefined,
    len: usize = 0,

    fn get(self: *BlockMasks, local: *Ops, owner: *Ops, t: c_int, rows: c_int, keep: ?Arr) !Arr {
        if (keep != null) return blockMask(local, t, rows, keep);
        for (self.lengths[0..self.len], 0..) |length, i| {
            if (length == rows) return self.values[i];
        }
        const mask = try blockMask(owner, t, rows, null);
        self.lengths[self.len] = rows;
        self.values[self.len] = mask;
        self.len += 1;
        return mask;
    }
};

/// Causal block mask `[T, p0 + T]` over the `p0` shared target sparse rows (`keep`) and the draft block.
pub fn blockMask(o: *Ops, t: c_int, p0: c_int, keep: ?Arr) !Arr {
    if (api.streamIsGpu(o.s) and t > 0 and p0 >= 0 and (keep == null or api.dtype(keep.?) == .bool_)) {
        const k_cont = if (keep) |k| try o.contiguous(k) else null;
        return o.own(try hy4_chain.blockMask(o.s, t, p0, k_cont));
    }
    const target = if (keep) |k| try o.broadcast(try fwd.additive(o, k), &.{ t, p0 }) else try o.zeros(&.{ t, p0 }, .float32);
    return o.concat(&.{ target, try fwd.causalMask(o, t, t, 0, 0) }, 1);
}

noinline fn getByName(w: *const model_weights.Weights, name: []const u8) !Arr {
    return w.get(name) orelse {
        std.log.err("hy_v4_flash: the pack has no DFly2.1 tensor {s}", .{name});
        return error.Hy4TensorMissing;
    };
}

fn get(w: *const model_weights.Weights, comptime fmt: []const u8, args: anytype) !Arr {
    if (args.len == 0) {
        return getByName(w, fmt);
    }
    var buf: [160]u8 = undefined;
    const name = try std.fmt.bufPrint(&buf, fmt, args);
    return getByName(w, name);
}

test "hy4 dfly21 probe: tally counts accepted prefix, per-slot match, and confidence" {
    var t: Tally = .{};
    t.score(&.{ 7, 8, 1, 9, 9 }, &.{ 0.5, 0.25, 0.5, 1, 1 }, &.{ 7, 8, 3, 9, 4 });
    t.score(&.{ 2, 8, 3, 9, 4 }, &.{ 0.5, 0.25, 0.5, 0, 0 }, &.{ 7, 8, 3, 9, 4 });
    try std.testing.expectEqual(@as(usize, 2), t.blocks);
    try std.testing.expectEqualSlices(usize, &.{ 2, 1, 1, 0, 0 }, t.reached[0..5]);
    try std.testing.expectEqualSlices(usize, &.{ 1, 1, 0, 0, 0 }, t.accepted[0..5]);
    try std.testing.expectEqualSlices(usize, &.{ 1, 2, 1, 2, 1 }, t.alone[0..5]);
    try std.testing.expectEqualSlices(f64, &.{ 1, 0.5, 1, 1, 1 }, t.conf[0..5]);
}

test "hy4 dfly21 gpu: draft masks reuse full prefixes and isolate sparse keeps" {
    const stream = api.stream();
    if (!api.isStream(stream) or !api.streamIsGpu(stream)) return error.SkipZigTest;
    var owner: Ops = .{ .s = stream };
    defer owner.deinit();
    var local: Ops = .{ .s = stream };
    defer local.deinit();
    var masks: BlockMasks = .{};
    const full = try masks.get(&local, &owner, 1, 2, null);
    const shorter = try masks.get(&local, &owner, 1, 1, null);
    try std.testing.expectEqual(@as(c_int, 2), api.getShape(shorter)[1]);
    try std.testing.expect(full.ctx == (try masks.get(&local, &owner, 1, 2, null)).ctx);
    const keep = try local.own(try api.newData(&[_]bool{ false, true }, &.{2}, .bool_));
    const sparse = try masks.get(&local, &owner, 1, 2, keep);
    try api.eval(sparse);
    try std.testing.expectEqualSlices(f32, &.{ -std.math.inf(f32), 0, 0 }, try api.hostResult(f32, sparse, null));
}

test "hy4 dfly21 gpu: projected deltas pick independently across rows and break ties by id" {
    const s = api.stream();
    if (!api.isStream(s) or !api.streamIsGpu(s)) return error.SkipZigTest;
    var o: Ops = .{ .s = s };
    defer o.deinit();
    const vocab = 32771;
    var scores: [2 * vocab]f32 = @splat(0);
    var offsets: [2 * vocab]f32 = @splat(0);
    scores[137] = 1;
    offsets[137] = 2;
    scores[32768] = 3;
    scores[vocab] = 3;
    offsets[vocab] = -2;
    offsets[2 * vocab - 1] = 2;
    const base = try o.own(try api.newData(&scores, &.{ 2, vocab }, .float32));
    const delta = try o.cast(try o.own(try api.newData(&offsets, &.{ 2, vocab }, .float32)), .bfloat16);
    for ([_]Arr{ base, try o.cast(base, .bfloat16) }) |logits| {
        const before = api.engine.stats().dispatches;
        const best = try o.own(try lcAddArgmaxLaunch(s, logits, delta, null, null));
        try std.testing.expectEqual(@as(u64, 2), api.engine.stats().dispatches - before);
        try api.eval(best);
        try std.testing.expectEqualSlices(u32, &.{ 137, vocab - 1 }, try api.hostResult(u32, best, vocab));
    }
}

test "hy4 dfly21 gpu: compact fusion repeats only the mask across requests" {
    const s = api.stream();
    if (!api.isStream(s) or !api.streamIsGpu(s)) return error.SkipZigTest;
    var o: Ops = .{ .s = s };
    defer o.deinit();
    const e = try o.own(try api.newData(&[_]f32{ 1, 2, 7 }, &.{ 3, 1 }, .float32));
    const f = try o.own(try api.newData(&[_]f32{ 1, 3 }, &.{ 2, 1 }, .float32));
    const gate = try o.own(try api.newData(&[_]f32{2}, &.{1}, .float32));
    const x = try o.own(try fuseRows(s, e, f, gate, gate, gate, 4, .float32, true));
    try api.eval(x);
    try std.testing.expectEqualSlices(f32, &.{ 3, 9, 9, 7, 8, 13, 13, 7 }, try api.hostResult(f32, x, null));
}

test "hy4 dfly21 gpu: device embeddings preserve scalar gather order across repeated blocks" {
    const s = api.stream();
    if (!api.isStream(s) or !api.streamIsGpu(s)) return error.SkipZigTest;
    var o: Ops = .{ .s = s };
    defer o.deinit();
    var words: [8 * 16 * 64]u16 = undefined;
    for (&words, 0..) |*w, i| w.* = @truncate(i * 7919 + i / 3);
    const scales: [256]f16 = @splat(1);
    const g: trellis.stq_embed.Gather = .{ .bank = .{
        .w = try o.own(try api.newData(&words, &.{ 1, 8, 16, 64 }, .uint16)),
        .suh = try o.own(try api.newData(&scales, &.{128}, .float16)),
        .svh = try o.own(try api.newData(&scales, &.{256}, .float16)),
        .dec = .mul1,
    } };
    const ids = try o.own(try api.newData(&[_]u32{ 128, 127, 255 }, &.{3}, .uint32));
    const batch = try embedPredictions(&o, g, ids, 3, 128, 256);
    var rows: [3]Arr = undefined;
    for (&rows, 0..) |*row, i| row.* = try o.own(try g.rowFromId(s, try o.slice(ids, 0, ci(i), ci(i + 1))));
    const scalar = try o.concat(&rows, 0);
    try api.evalAll(&.{ batch, scalar });
    try std.testing.expectEqualSlices(f32, try api.hostResult(f32, scalar, null), try api.hostResult(f32, batch, null));
}

test "hy4 dfly21 draft head selects NAX only above the row limit on supported devices" {
    const limit: usize = trellis.project_rows.PROJECT_ROWS_MAX;
    try std.testing.expect(!draftHeadNax(limit, true));
    try std.testing.expect(draftHeadNax(limit + 1, true));
    try std.testing.expect(!draftHeadNax(limit + 1, false));
}

test "hy4 dfly21 groups only adjacent equal short key spans including the draft" {
    const starts = [_]c_int{ 0, 127, 254, 382, 510, 638, 894, 1150 };
    try std.testing.expectEqual(@as(usize, 2), draftRun(&starts, 0));
    try std.testing.expectEqual(@as(usize, 1), draftRun(&starts, 1));
    try std.testing.expectEqual(@as(usize, 3), draftRun(&starts, 2));
    try std.testing.expectEqual(@as(usize, 1), draftRun(&starts, 5));
    try std.testing.expectEqual(@as(usize, 1), draftRun(&starts, 6));
}

test "hy4 dfly21 gpu: grouped NAX attention matches independent requests with different masks" {
    const s = api.stream();
    if (!api.isStream(s) or !api.streamIsGpu(s) or !api.engine.tf32Units()) return error.SkipZigTest;
    var o: Ops = .{ .s = s };
    defer o.deinit();
    const g: fwd.AttnGeometry = .{ .heads = 32, .nope = 192, .rope = 64, .latent = 512, .v = 256, .theta = 10000, .eps = 1e-5 };
    var w: fwd.Attn = undefined;
    w.sinks = try o.zeros(&.{32}, .float32);
    var data: [4 * 32 * 512]f32 = undefined;
    var rng = std.Random.DefaultPrng.init(73);
    for (&data) |*x| x.* = rng.random().float(f32) - 0.5;
    const q = try o.own(try api.newData(&data, &.{ 4, 32, 512 }, .float32));
    const pe = try o.own(try api.newData(&data[11], &.{ 4, 32, 64 }, .float32));
    const c = try o.own(try api.newData(&data[23], &.{ 2, 37, 512 }, .float32));
    const kp = try o.own(try api.newData(&data[31], &.{ 2, 37, 64 }, .float32));
    const keep = try o.zeros(&.{35}, .bool_);
    const masks = [_]Arr{ try blockMask(&o, 2, 35, null), try blockMask(&o, 2, 35, keep) };
    const solo = try o.zeros(&.{ 4, 32, 512 }, .float32);
    const joined = try o.zeros(&.{ 4, 32, 512 }, .float32);
    for (masks, 0..) |mask, i| {
        const r = ci(i * 2);
        const ck = try o.reshape(try o.slice(c, 0, ci(i), ci(i + 1)), &.{ 37, 512 });
        const pk = try o.reshape(try o.slice(kp, 0, ci(i), ci(i + 1)), &.{ 37, 64 });
        _ = try fwd.attendDrafter(&o, .{
            .gate = api.none,
            .q_raw = try o.slice(q, 0, r, r + 2),
            .dst = .{ .block = solo, .row = r },
        }, try o.slice(pe, 0, r, r + 2), ck, pk, w, g, mask);
    }
    _ = try fwd.attendDrafter(&o, .{
        .gate = api.none,
        .q_raw = q,
        .dst = .{ .block = joined, .row = 0 },
    }, pe, c, kp, w, g, try o.concat(&masks, 0));
    try api.evalAll(&.{ solo, joined });
    try std.testing.expectEqualSlices(f32, try api.hostResult(f32, solo, null), try api.hostResult(f32, joined, null));
}

test "hy4 dfly21 bounded marks preserve the open prefix through exact closure" {
    try std.testing.expect(!hy4_kv.saveOpen(2, 2, 4));
    try std.testing.expect(hy4_kv.saveOpen(2, 3, 4));
}

test "hy4 dfly21 verify journals only keys a partial acceptance can restore" {
    for (1..10) |group| for (0..group) |open| for (2..9) |t| {
        var needed = false;
        for (1..t) |keep| {
            const end = open + keep;
            if (end % group != 0 and end / group < (open + t) / group) needed = true;
        }
        try std.testing.expectEqual(needed, hy4_kv.needsKeyJournal(open, t, group));
    };
}

test "hy4 dfly21 gpu: ragged KV8 prefixes interleave with fresh rows in six dispatches" {
    const s = api.stream();
    if (!api.isStream(s) or !api.streamIsGpu(s)) return error.SkipZigTest;
    var o: Ops = .{ .s = s };
    defer o.deinit();
    var data: [16 * 128]f32 = undefined;
    for (&data, 0..) |*x, i| x.* = @as(f32, @floatFromInt(i % 317)) - 143.25;
    const fresh = try o.own(try api.newData(&data, &.{ 16, 128 }, .float32));
    const pe = try o.cast(try o.own(try api.newData(&data, &.{ 16, 16 }, .float32)), .bfloat16);
    var packed_kv = try latent.packSymI8(s, fresh, latent.group_size);
    defer packed_kv.deinit();
    const decoded = try o.own(try latent.range(s, packed_kv.codes, packed_kv.scales, latent.group_size));
    var shares: [4]PackedKeys.Prefix = undefined;
    var cs: [8]Arr = undefined;
    var pes: [8]Arr = undefined;
    for (&shares, 0..) |*share, i| {
        const start = ci(4 * i);
        const end = start + ci(i + 1);
        share.* = .{ .kv = .engine_default, .pos = i + 1, .picks = null, .keys = .{
            .c = try o.slice(packed_kv.codes, 0, start, start + 4),
            .c_scales = try o.slice(packed_kv.scales, 0, start, start + 4),
            .k_pe = try o.slice(pe, 0, start, start + 4),
        } };
        cs[2 * i] = try o.slice(decoded, 0, start, end);
        pes[2 * i] = try o.cast(try o.slice(pe, 0, start, end), .float32);
        cs[2 * i + 1] = try o.slice(fresh, 0, ci(i + 1), ci(i + 2));
        pes[2 * i + 1] = try o.slice(pe, 0, ci(i + 1), ci(i + 2));
    }
    const want_c = try o.concat(&cs, 0);
    const want_pe = try o.concat(&pes, 0);
    const before = api.engine.stats().dispatches;
    const got = try PackedKeys.pack(&o, &shares, fresh, pe, 1, 1);
    try api.evalAll(&.{ got.c, got.pe, want_c, want_pe });
    try std.testing.expectEqual(@as(u64, 6), api.engine.stats().dispatches - before);
    try std.testing.expectEqualSlices(c_int, &.{ 0, 2, 5, 9, 14 }, got.starts[0..5]);
    for ([_]Arr{ want_c, want_pe }, [_]Arr{ got.c, got.pe }) |want, actual|
        try std.testing.expectEqualSlices(f32, try api.hostResult(f32, want, null), try api.hostResult(f32, actual, null));

    // A picked suffix uses local row numbers and must keep its mask with that request.
    const rows = try o.own(try api.newData(&[_]u32{ 3, 0 }, &.{2}, .uint32));
    const keep = try o.own(try api.newData(&[_]bool{ true, false }, &.{ 1, 2 }, .bool_));
    shares[3].picks = .{ .rows = rows, .keep = keep };
    const mixed = try PackedKeys.pack(&o, &shares, fresh, pe, 1, 1);
    try std.testing.expectEqualSlices(c_int, &.{ 0, 2, 5, 9, 12 }, mixed.starts[0..5]);
    try std.testing.expect(mixed.keep[2] == null and mixed.keep[3].?.ctx == keep.ctx);
    try api.evalAll(&.{ mixed.c, mixed.pe });
    for ([_]Arr{ want_c, want_pe }, [_]Arr{ mixed.c, mixed.pe }, [_]usize{ 128, 16 }) |want, actual, width| {
        const full = try api.hostResult(f32, want, null);
        const selected = try api.hostResult(f32, actual, null);
        for ([_]usize{ 12, 9, 13 }, 9..) |src, dst|
            try std.testing.expectEqualSlices(f32, full[src * width ..][0..width], selected[dst * width ..][0..width]);
    }
}

test "hy4 dfly21 gpu: ragged short KV8 attention preserves independent NAX bytes in five dispatches" {
    try expectRaggedAttention(&.{ 1, 2, 3, 4, 47, 125, 126, 253 }, 2, false);
}

test "hy4 dfly21 gpu: grouped full and picked KV8 spans match independent NAX across split boundaries" {
    try expectRaggedAttention(&.{ 254, 255, 1021 }, 2, true);
    try expectRaggedAttention(&.{ 1022, 1022 }, 2, true);
    try expectRaggedAttention(&.{ 2047, 2048 }, 2, true);
    try expectRaggedAttention(&.{ 1022, 2045 }, 3, true);
    try expectRaggedAttention(&.{ 2046, 2048 }, 3, true);
}

fn expectRaggedAttention(lengths: []const usize, t: c_int, picked: bool) !void {
    const s = api.stream();
    if (!api.isStream(s) or !api.streamIsGpu(s) or !api.engine.tf32Units()) return error.SkipZigTest;
    var o: Ops = .{ .s = s };
    defer o.deinit();
    const g: fwd.AttnGeometry = .{ .heads = 32, .nope = 192, .rope = 64, .latent = 512, .v = 256, .theta = 10000, .eps = 1e-5 };
    const row_count = if (picked) 16 + lengths[lengths.len - 1] else 577;
    const data = try std.testing.allocator.alloc(f32, row_count * 512);
    defer std.testing.allocator.free(data);
    var rng = std.Random.DefaultPrng.init(817);
    for (data) |*x| x.* = rng.random().float(f32) - 0.5;
    const rows = try o.own(try api.newData(data.ptr, &.{ ci(row_count), 512 }, .float32));
    const wide = try o.own(try api.newData(&data[7], &.{ ci(row_count), 64 }, .float32));
    const rope = try o.cast(wide, .bfloat16);
    const q = try o.own(try api.newData(&data[9], &.{ 16, 32, 512 }, .float32));
    const pe = try o.own(try api.newData(&data[11], &.{ 16, 32, 64 }, .float32));
    var w: fwd.Attn = undefined;
    w.sinks = try o.own(try api.newData(data.ptr, &.{32}, .float32));
    var kv = try latent.packSymI8(s, rows, latent.group_size);
    defer kv.deinit();
    var storage: [8]PackedKeys.Prefix = undefined;
    const shares = storage[0..lengths.len];
    const total = ci(lengths.len) * t;
    var start: c_int = 16;
    for (shares, lengths) |*share, pos| {
        const end = start + ci(pos);
        share.* = .{ .kv = .engine_default, .pos = pos, .picks = null, .keys = .{
            .c = try o.slice(kv.codes, 0, start, end),
            .c_scales = try o.slice(kv.scales, 0, start, end),
            .k_pe = try o.slice(rope, 0, start, end),
        } };
        if (!picked) start = end;
    }
    const selections: usize = if (!picked) 0 else if (t == 3) 2 else 1;
    for (shares[shares.len - selections ..], 0..) |*last, slot| {
        const len = last.pos;
        var ids: [2048]u32 = undefined;
        var keep: [2048]bool = undefined;
        for (0..len) |i| {
            ids[i] = @intCast(len - 1 - i);
            keep[i] = i % 5 != slot;
        }
        last.pos += 100;
        last.picks = .{
            .rows = try o.own(try api.newData(&ids, &.{ci(len)}, .uint32)),
            .keep = try o.own(try api.newData(&keep, &.{ 1, ci(len) }, .bool_)),
        };
    }
    const solo = try o.zeros(&.{ total, 32, 512 }, .float32);
    const joined = try o.zeros(&.{ total, 32, 512 }, .float32);
    const before = api.engine.stats().dispatches;
    const keys = try PackedKeys.pack(&o, shares, rows, rope, 0, t);
    for (shares, 0..) |_, i| {
        const r = ci(i) * t;
        const c = try o.slice(keys.c, 0, keys.starts[i], keys.starts[i + 1]);
        const kp = try o.slice(keys.pe, 0, keys.starts[i], keys.starts[i + 1]);
        const mask = try blockMask(&o, t, ci(lengths[i]), keys.keep[i]);
        _ = try fwd.attendDrafter(&o, .{
            .gate = api.none,
            .q_raw = try o.slice(q, 0, r, r + t),
            .dst = .{ .block = solo, .row = r },
        }, try o.slice(pe, 0, r, r + t), c, kp, w, g, mask);
    }
    const middle = api.engine.stats().dispatches;
    const fast = (try BatchKeys.pack(&o, shares, rows, rope, 0, t)).?;
    try fast.attend(&o, q, pe, w.sinks, joined, 0);
    const count = api.engine.stats().dispatches - middle;
    const value_extra: u64 = if (fast.split == fast.width) 0 else if (fast.width <= 2 * fast.split) 2 else 1;
    const expected: u64 = 5 + value_extra + @as(u64, if (selections > 1) 2 else 0);
    try std.testing.expectEqual(expected, count);
    try std.testing.expect(count < middle - before);
    try api.evalAll(&.{ solo, joined });
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(try api.hostResult(f32, solo, null)), std.mem.sliceAsBytes(try api.hostResult(f32, joined, null)));
    if (picked) return;
    // Solo projections retain fresh FP32 RoPE. Only cached rows are widened.
    const one = (try BatchKeys.pack(&o, shares[0..1], rows, wide, 0, 2)).?;
    const want = try o.concat(&.{ try o.slice(keys.pe, 0, 0, 1), try o.slice(wide, 0, 0, 2) }, 0);
    try api.evalAll(&.{ one.pe, want });
    try std.testing.expectEqualSlices(f32, try api.hostResult(f32, want, null), try api.hostResult(f32, one.pe, null));
}

test "hy4 dfly21: native BF16 dataflow thresholds preserve counted-thru arms and skip casts on wide/fused paths" {
    const r32_min: usize = @intCast(trellis.project_rows.ROWS_NAX_BF16_MAX + 1);
    try std.testing.expect(!row32Bf16Input(false, r32_min));
    try std.testing.expect(!row32Bf16Input(true, r32_min - 1));
    try std.testing.expect(row32Bf16Input(true, r32_min));

    // LC input: BF16 whenever fused (including n=1 counted BF16) or n > 3 STQ; FP32 for unfused n <= 3 or CPU.
    try std.testing.expectEqual(api.Dtype.float32, lcInputDtype(false, 4, true, true, true));
    try std.testing.expectEqual(api.Dtype.bfloat16, lcInputDtype(true, 1, true, true, true));
    try std.testing.expectEqual(api.Dtype.float32, lcInputDtype(true, 3, false, true, true));
    try std.testing.expectEqual(api.Dtype.bfloat16, lcInputDtype(true, 4, false, true, true));
    try std.testing.expectEqual(api.Dtype.float32, lcInputDtype(true, 4, false, true, false));

    // LC SwiGLU activation: keep FP32 for n <= 3 so lc_down hits counted thru; BF16 for n >= 4.
    try std.testing.expectEqual(api.Dtype.float32, lcActDtype(true, 1, true));
    try std.testing.expectEqual(api.Dtype.float32, lcActDtype(true, 3, true));
    try std.testing.expectEqual(api.Dtype.bfloat16, lcActDtype(true, 4, true));
    try std.testing.expectEqual(api.Dtype.float32, lcActDtype(true, 4, false));

    // MLP input: BF16 when fused (any row count) or row32 STQ; FP32 for unfused <= 16 rows.
    try std.testing.expectEqual(api.Dtype.bfloat16, mlpInputDtype(true, 7, true, true, true));
    try std.testing.expectEqual(api.Dtype.float32, mlpInputDtype(true, 7, false, true, true));
    try std.testing.expectEqual(api.Dtype.bfloat16, mlpInputDtype(true, r32_min, false, true, true));

    // Attention input: FP32 for <= 16 rows (preserves fused rows_finish_rms_thru_f32 + gemv_thru), BF16 for row32.
    try std.testing.expectEqual(api.Dtype.float32, attnInputDtype(true, 7, true, true, true));
    try std.testing.expectEqual(api.Dtype.float32, attnInputDtype(true, 16, true, true, true));
    try std.testing.expectEqual(api.Dtype.bfloat16, attnInputDtype(true, r32_min, true, true, true));
    try std.testing.expectEqual(api.Dtype.float32, attnInputDtype(true, r32_min, true, false, true));
    try std.testing.expectEqual(api.Dtype.float32, attnInputDtype(true, r32_min, true, true, false));
}

test "hy4 dfly21 gpu: native BF16 add_rms and unit-scale SwiGLU match FP32 + cast bit-for-bit" {
    const s = api.stream();
    if (!api.isStream(s) or !api.streamIsGpu(s)) return error.SkipZigTest;
    var o: Ops = .{ .s = s };
    defer o.deinit();
    var rng = std.Random.DefaultPrng.init(0xdf21bf16);
    var x_data: [4 * 256]f32 = undefined;
    var y_data: [4 * 256]f32 = undefined;
    var w_data: [256]f32 = undefined;
    for (&x_data) |*v| v.* = (rng.random().float(f32) * 2.0 - 1.0) * 1.5;
    for (&y_data) |*v| v.* = (rng.random().float(f32) * 2.0 - 1.0) * 1.5;
    for (&w_data) |*v| v.* = 0.5 + rng.random().float(f32);

    const x = try o.own(try api.newData(&x_data, &.{ 4, 256 }, .float32));
    const y_f32 = try o.own(try api.newData(&y_data, &.{ 4, 256 }, .float32));
    const y_bf16 = try o.cast(y_f32, .bfloat16);
    const y_round = try o.cast(y_bf16, .float32);
    const w = try o.cast(try o.own(try api.newData(&w_data, &.{256}, .float32)), .bfloat16);

    const ref_pair = try Drafter.addRms(&o, x, y_round, w, 1e-6, true, 0, 0, .float32);
    const ref_norm_bf16 = try o.cast(ref_pair.norm, .bfloat16);
    const got_pair = try Drafter.addRms(&o, x, y_bf16, w, 1e-6, true, 0, 0, .bfloat16);

    const one = try o.own(try api.newData(&[_]f32{1.0}, &.{1}, .float32));
    const sw_got = try o.own(try lcSwigluScaleLaunch(s, got_pair.norm, y_bf16, one, 0, .bfloat16));
    const sw_ref = try o.cast(try o.own(try lcSwigluScaleLaunch(s, ref_norm_bf16, y_bf16, one, 0, .float32)), .bfloat16);

    try api.evalAll(&.{ ref_pair.sum, got_pair.sum, ref_norm_bf16, got_pair.norm, sw_ref, sw_got });
    try std.testing.expectEqualSlices(f32, try api.hostResult(f32, ref_pair.sum, null), try api.hostResult(f32, got_pair.sum, null));
    try std.testing.expectEqualSlices(u16, try api.hostResult(u16, ref_norm_bf16, null), try api.hostResult(u16, got_pair.norm, null));
    try std.testing.expectEqualSlices(u16, try api.hostResult(u16, sw_ref, null), try api.hostResult(u16, sw_got, null));
}
