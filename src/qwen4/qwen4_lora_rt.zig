//! Cooler-native GPU runtime for Qwen4 regular (`T=1`, non-recurrent) LoRA (`--lora <dir>`):
//! - Load-time upload and shared-input `a_t` stacking across GDN (`qkv + z + a + b`),
//!   QSA (`q + k + v`), and MoE (`mlp.gate + shared_expert_gate + shared_gate + shared_up`),
//!   plus standalone `gdn_out`, `attn_o`, and `shared_down`.
//! - Pre-seal pipeline warming (`warmPipelines`) across decode/verify (`L <= joined_rows_cap`),
//!   split-K (`K >= 1024`), wide prefill (`L > joined_rows_cap`), `.float32` router/gate bases,
//!   and fused `loraUpPairSwiglu*` so `0` late pipelines ever fire after `core.seal()`.
//!
//! Zero mutable module-level globals (`scripts/unit_globals.py` multi-unit invariant).
const std = @import("std");
const mlx = @import("../tensor.zig");
const loop_ops = @import("../tensor/loop_ops.zig");
const model_mod = @import("../model.zig");
const qwen4_lora = @import("qwen4_lora.zig");
const qwen4_common = @import("qwen4_common.zig");

const A = mlx.mlx_array;
const S = mlx.mlx_stream;
const LayerLoraGpu = qwen4_common.LayerLoraGpu;
const LoraGpuPair = qwen4_common.LoraGpuPair;

pub const Qwen4LoraRuntime = qwen4_common.Qwen4LoraRuntime;

/// Pre-warms every Cooler Metal PSO reachable by Qwen4 regular LoRA across `L = 1` (`TILE_M=1`),
/// `K >= 1024` (`sushi_loop_lora_down_splitk`), `L = joined_rows_cap + 4` (`68`, `TILE_M=4` / `opMatmul`),
/// `act_dtype` + `.float32` base activations (router/shared_expert_gate), and fused `loraUpPairSwiglu*`.
pub fn warmPipelines(self: *const Qwen4LoraRuntime, s: S, act_dtype: mlx.mlx_dtype) !void {
    const l_pf: c_int = @intCast(loop_ops.joined_rows_cap + 4);
    const d: c_int = 16;
    const r: c_int = 4;

    var buf_x: [(loop_ops.joined_rows_cap + 4) * 16]f32 = @splat(0.125);
    var buf_a: [4 * 16]f32 = @splat(0.05);
    var buf_b: [4 * 16]f32 = @splat(0.05);

    const mk = struct {
        fn f(st: S, data: []const f32, shape: []const c_int, dt: mlx.mlx_dtype) !A {
            const raw = blk: {
                const host = mlx.engine.enter(st);
                defer host.end();
                break :blk try mlx.newData(data.ptr, shape, .float32);
            };
            if (dt == .float32) return raw;
            defer _ = mlx.mlx_array_free(raw);
            var cast = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(cast);
            try mlx.check(mlx.mlx_astype(&cast, raw, dt, st));
            return cast;
        }
    }.f;

    const x1_act = try mk(s, buf_x[0..16], &.{ 1, d }, act_dtype);
    defer _ = mlx.mlx_array_free(x1_act);
    const xp_act = try mk(s, &buf_x, &.{ l_pf, d }, act_dtype);
    defer _ = mlx.mlx_array_free(xp_act);

    const x1_f32 = try mk(s, buf_x[0..16], &.{ 1, d }, .float32);
    defer _ = mlx.mlx_array_free(x1_f32);
    const xp_f32 = try mk(s, &buf_x, &.{ l_pf, d }, .float32);
    defer _ = mlx.mlx_array_free(xp_f32);

    const la = try mk(s, &buf_a, &.{ r, d }, self.w_dtype);
    defer _ = mlx.mlx_array_free(la);
    const lb = try mk(s, &buf_b, &.{ r, d }, self.w_dtype);
    defer _ = mlx.mlx_array_free(lb);

    // 1. Standard 2D `loraDown` + `loraUpAdd` across `L = 1` (`TILE_M=1`) and `L = l_pf` (`TILE_M=4`).
    for ([_]A{ x1_act, xp_act }) |x_act| {
        const mid = try loop_ops.loraDown(s, x_act, la);
        defer _ = mlx.mlx_array_free(mid);
        const y_act = try loop_ops.loraUpAdd(s, x_act, mid, lb, 0.5, self.round, act_dtype);
        defer _ = mlx.mlx_array_free(y_act);

        const sw = try loop_ops.loraUpPairSwiglu(s, x_act, x_act, mid, mid, lb, lb, 0.5, 0.5, self.round, self.round, 0.0, act_dtype);
        defer _ = mlx.mlx_array_free(sw);
        try mlx.check(mlx.mlx_array_eval(y_act));
        try mlx.check(mlx.mlx_array_eval(sw));
    }

    // 2. `.float32` base `loraUpAdd` (`mlp.gate` router logits / `shared_expert_gate` f32 logits) at `L = 1` and `L = l_pf`.
    for ([_]A{ x1_f32, xp_f32 }) |xf| {
        const l_cur = mlx.getShape(xf)[0];
        var mid_f = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(mid_f);
        try mlx.check(mlx.mlx_zeros(&mid_f, &[_]c_int{ l_cur, r }, 2, .float32, s));

        const y_f32 = try loop_ops.loraUpAdd(s, xf, mid_f, lb, 0.5, self.round, .float32);
        defer _ = mlx.mlx_array_free(y_f32);
        try mlx.check(mlx.mlx_array_eval(y_f32));
        if (act_dtype != .float32) {
            const y_cast = try loop_ops.loraUpAdd(s, xf, mid_f, lb, 0.5, self.round, act_dtype);
            defer _ = mlx.mlx_array_free(y_cast);
            const sw_f32 = try loop_ops.loraUpPairSwiglu(s, xf, xf, mid_f, mid_f, lb, lb, 0.5, 0.5, self.round, self.round, 0.0, act_dtype);
            defer _ = mlx.mlx_array_free(sw_f32);
            try mlx.check(mlx.mlx_array_eval(y_cast));
            try mlx.check(mlx.mlx_array_eval(sw_f32));
        }
    }

    // 3. Counted split-K `loraDown` (`K >= 1024`, `L <= joined_rows_cap`) for `(act_dtype, w_dtype)` and `(.float32, w_dtype)`.
    {
        var x_act_1k = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x_act_1k);
        try mlx.check(mlx.mlx_zeros(&x_act_1k, &[_]c_int{ 1, 1024 }, 2, act_dtype, s));
        var a_1k = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(a_1k);
        try mlx.check(mlx.mlx_zeros(&a_1k, &[_]c_int{ r, 1024 }, 2, self.w_dtype, s));
        const d_act = try loop_ops.loraDown(s, x_act_1k, a_1k);
        defer _ = mlx.mlx_array_free(d_act);
        try mlx.check(mlx.mlx_array_eval(d_act));
        if (act_dtype != .float32) {
            var x_f32_1k = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(x_f32_1k);
            try mlx.check(mlx.mlx_zeros(&x_f32_1k, &[_]c_int{ 1, 1024 }, 2, .float32, s));
            const d_f32 = try loop_ops.loraDown(s, x_f32_1k, a_1k);
            defer _ = mlx.mlx_array_free(d_f32);
            try mlx.check(mlx.mlx_array_eval(d_f32));
        }
    }

    // 4. Wide prefill (`L > joined_rows_cap`) `opMatmul` regimes when `w_dtype == act_dtype` (or `.float32`):
    //    - `rank == 1` dispatches `gemv` (`n = 1`) across `K in {16, 128, 2048}`.
    //    - `rank == 4, K = 2048` warms `steel_gemm_splitk_nax` on wide trunks.
    if (self.w_dtype == act_dtype or self.w_dtype == .float32) {
        for ([_]c_int{ 16, 128, 2048 }) |k_gemv| {
            var x_g = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(x_g);
            try mlx.check(mlx.mlx_zeros(&x_g, &[_]c_int{ l_pf, k_gemv }, 2, self.w_dtype, s));
            var a_r1 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(a_r1);
            try mlx.check(mlx.mlx_zeros(&a_r1, &[_]c_int{ 1, k_gemv }, 2, self.w_dtype, s));
            const d_r1 = try loop_ops.loraDown(s, x_g, a_r1);
            defer _ = mlx.mlx_array_free(d_r1);
            try mlx.check(mlx.mlx_array_eval(d_r1));
        }
        var x_2k = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x_2k);
        try mlx.check(mlx.mlx_zeros(&x_2k, &[_]c_int{ l_pf, 2048 }, 2, self.w_dtype, s));
        var a_2k = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(a_2k);
        try mlx.check(mlx.mlx_zeros(&a_2k, &[_]c_int{ r, 2048 }, 2, self.w_dtype, s));
        const d_2k = try loop_ops.loraDown(s, x_2k, a_2k);
        defer _ = mlx.mlx_array_free(d_2k);
        try mlx.check(mlx.mlx_array_eval(d_2k));
    }
}

fn uploadF32(s: S, data: []const f32, shape: []const c_int, eval_list: *std.ArrayList(A), gpa: std.mem.Allocator) !A {
    const arr = blk: {
        const host = mlx.engine.enter(s);
        defer host.end();
        break :blk try mlx.newData(data.ptr, shape, .float32);
    };
    errdefer _ = mlx.mlx_array_free(arr);
    try eval_list.append(gpa, arr);
    return arr;
}

fn uploadWords(s: S, data: []const u16, shape: []const c_int, dt: mlx.mlx_dtype, eval_list: *std.ArrayList(A), gpa: std.mem.Allocator) !A {
    const arr = blk: {
        const host = mlx.engine.enter(s);
        defer host.end();
        break :blk try mlx.newData(data.ptr, shape, dt);
    };
    errdefer _ = mlx.mlx_array_free(arr);
    try eval_list.append(gpa, arr);
    return arr;
}

fn uploadPairMatrixA(s: S, p: *const qwen4_lora.CpuLoraPair, dt: mlx.mlx_dtype, eval_list: *std.ArrayList(A), gpa: std.mem.Allocator) !A {
    const shape = [_]c_int{ @intCast(p.rank), @intCast(p.in_dim) };
    if (dt == .float32) {
        return uploadF32(s, p.a_t_f32, &shape, eval_list, gpa);
    }
    return uploadWords(s, p.a_t_u16, &shape, dt, eval_list, gpa);
}

fn uploadPairMatrixB(s: S, p: *const qwen4_lora.CpuLoraPair, dt: mlx.mlx_dtype, eval_list: *std.ArrayList(A), gpa: std.mem.Allocator) !A {
    const shape = [_]c_int{ @intCast(p.rank), @intCast(p.out_dim) };
    if (dt == .float32) {
        return uploadF32(s, p.b_f32, &shape, eval_list, gpa);
    }
    return uploadWords(s, p.b_u16, &shape, dt, eval_list, gpa);
}

fn uploadStackedGroup(
    gpa: std.mem.Allocator,
    s: S,
    src_layer: *const qwen4_lora.CpuLayerLoras,
    targets: []const qwen4_lora.Target,
    dst_pairs: []const *LoraGpuPair,
    dst_a_t: *A,
    dt: mlx.mlx_dtype,
    scale: f32,
    round: loop_ops.Round,
    eval_list: *std.ArrayList(A),
) !void {
    var total_rank: usize = 0;
    var in_dim: usize = 0;
    for (targets) |tgt| {
        if (src_layer.get(tgt)) |p| {
            total_rank += p.rank;
            in_dim = p.in_dim;
        }
    }
    if (total_rank == 0) return;

    if (dt == .float32) {
        const stacked = try gpa.alloc(f32, total_rank * in_dim);
        defer gpa.free(stacked);
        var r_off: usize = 0;
        for (targets, dst_pairs) |tgt, dst_p| {
            const p = src_layer.get(tgt) orelse continue;
            const r: usize = p.rank;
            @memcpy(stacked[r_off * in_dim .. (r_off + r) * in_dim], p.a_t_f32);
            dst_p.b = try uploadPairMatrixB(s, p, dt, eval_list, gpa);
            dst_p.rank = @intCast(p.rank);
            dst_p.r_off = @intCast(r_off);
            dst_p.scale = scale;
            dst_p.round = round;
            r_off += r;
        }
        dst_a_t.* = try uploadF32(s, stacked, &.{ @intCast(total_rank), @intCast(in_dim) }, eval_list, gpa);
    } else {
        const stacked = try gpa.alloc(u16, total_rank * in_dim);
        defer gpa.free(stacked);
        var r_off: usize = 0;
        for (targets, dst_pairs) |tgt, dst_p| {
            const p = src_layer.get(tgt) orelse continue;
            const r: usize = p.rank;
            @memcpy(stacked[r_off * in_dim .. (r_off + r) * in_dim], p.a_t_u16);
            dst_p.b = try uploadPairMatrixB(s, p, dt, eval_list, gpa);
            dst_p.rank = @intCast(p.rank);
            dst_p.r_off = @intCast(r_off);
            dst_p.scale = scale;
            dst_p.round = round;
            r_off += r;
        }
        dst_a_t.* = try uploadWords(s, stacked, &.{ @intCast(total_rank), @intCast(in_dim) }, dt, eval_list, gpa);
    }
}

fn uploadStandalonePair(
    gpa: std.mem.Allocator,
    s: S,
    p: *const qwen4_lora.CpuLoraPair,
    dst: *LoraGpuPair,
    dt: mlx.mlx_dtype,
    scale: f32,
    round: loop_ops.Round,
    eval_list: *std.ArrayList(A),
) !void {
    dst.a_t = try uploadPairMatrixA(s, p, dt, eval_list, gpa);
    dst.b = try uploadPairMatrixB(s, p, dt, eval_list, gpa);
    dst.rank = @intCast(p.rank);
    dst.r_off = 0;
    dst.scale = scale;
    dst.round = round;
}

fn uploadLayerLoras(
    gpa: std.mem.Allocator,
    s: S,
    src: *const qwen4_lora.CpuLayerLoras,
    dt: mlx.mlx_dtype,
    scale: f32,
    round: loop_ops.Round,
    eval_list: *std.ArrayList(A),
) !LayerLoraGpu {
    var out: LayerLoraGpu = .{};
    errdefer out.deinit();
    if (!src.hasAny()) return out;

    // 1. GDN shared-input stacked A_t (`qkv + z + a + b`) + standalone `gdn_out`.
    try uploadStackedGroup(
        gpa,
        s,
        src,
        &.{ .gdn_qkv, .gdn_z, .gdn_a, .gdn_b },
        &.{ &out.gdn_qkv, &out.gdn_z, &out.gdn_a, &out.gdn_b },
        &out.gdn_in_a_t,
        dt,
        scale,
        round,
        eval_list,
    );
    if (src.get(.gdn_out)) |p| {
        try uploadStandalonePair(gpa, s, p, &out.gdn_out, dt, scale, round, eval_list);
    }

    // 2. QSA shared-input stacked A_t (`q + k + v`) + standalone `attn_o`.
    try uploadStackedGroup(
        gpa,
        s,
        src,
        &.{ .attn_q, .attn_k, .attn_v },
        &.{ &out.attn_q, &out.attn_k, &out.attn_v },
        &out.attn_in_a_t,
        dt,
        scale,
        round,
        eval_list,
    );
    if (src.get(.attn_o)) |p| {
        try uploadStandalonePair(gpa, s, p, &out.attn_o, dt, scale, round, eval_list);
    }

    // 3. MoE shared-input stacked A_t (`mlp.gate + shared_expert_gate + shared_gate + shared_up`) + standalone `shared_down`.
    try uploadStackedGroup(
        gpa,
        s,
        src,
        &.{ .moe_gate, .shared_expert_gate, .shared_gate, .shared_up },
        &.{ &out.moe_gate, &out.shared_expert_gate, &out.shared_gate, &out.shared_up },
        &out.moe_in_a_t,
        dt,
        scale,
        round,
        eval_list,
    );
    if (src.get(.shared_down)) |p| {
        try uploadStandalonePair(gpa, s, p, &out.shared_down, dt, scale, round, eval_list);
    }

    return out;
}

/// Uploads a validated host `qwen4_lora.CpuLoraAdapter` onto stream `s`, performing shared-input
/// stacking once at load time and materializing all buffers before `ownBuiltWeights` / `core.seal()`.
pub fn initFromCpu(
    gpa: std.mem.Allocator,
    cpu: *const qwen4_lora.CpuLoraAdapter,
    s: S,
) !*Qwen4LoraRuntime {
    const owned_wide = mlx.engine.widePhase();
    defer owned_wide.end();

    const w_dt: mlx.mlx_dtype = switch (cpu.w_dtype) {
        .bfloat16 => .bfloat16,
        .float16 => .float16,
        .float32 => .float32,
    };
    const round: loop_ops.Round = switch (cpu.round) {
        .sushi => .sushi,
        .trainer => .trainer,
    };

    const rt = try gpa.create(Qwen4LoraRuntime);
    errdefer gpa.destroy(rt);
    rt.* = .{
        .gpa = gpa,
        .rank = cpu.rank,
        .scale = cpu.scale,
        .w_dtype = w_dt,
        .w_dtype_tag = cpu.w_dtype.tag(),
        .round = round,
        .round_tag = cpu.round.roundTag(),
        .digest = cpu.digest,
        .resident_bytes = cpu.resident_bytes,
        .active_layers = cpu.active_layers,
        .active_pairs = cpu.active_pairs,
    };
    errdefer rt.deinit();

    var eval_list = std.ArrayList(A).empty;
    defer eval_list.deinit(gpa);

    if (cpu.layers.len > 0) {
        rt.layers = try gpa.alloc(LayerLoraGpu, cpu.layers.len);
        @memset(rt.layers, .{});
        for (cpu.layers, rt.layers) |*src_l, *dst_l| {
            dst_l.* = try uploadLayerLoras(gpa, s, src_l, w_dt, cpu.scale, round, &eval_list);
        }
    }

    if (eval_list.items.len > 0) {
        const vec = mlx.mlx_vector_array_new_data(eval_list.items.ptr, eval_list.items.len);
        defer _ = mlx.mlx_vector_array_free(vec);
        try mlx.check(mlx.mlx_eval(vec));
    }

    return rt;
}

/// Loads `<config.lora.spec.dir>` onto stream `s` and stamps `config.lora` runtime metadata.
pub fn loadForConfig(
    io: std.Io,
    allocator: std.mem.Allocator,
    config: *model_mod.ModelConfig,
    s: S,
) !?*Qwen4LoraRuntime {
    if (!config.lora.spec.isRequested()) return null;
    const dir = config.lora.spec.dir orelse return error.FileNotFound;
    var cpu = try qwen4_lora.loadCpu(allocator, io, config, dir);
    defer cpu.deinit();
    const rt = try initFromCpu(allocator, &cpu, s);
    config.lora.active = true;
    config.lora.planned_active = true;
    config.lora.probed = true;
    config.lora.rank = rt.rank;
    config.lora.scale = rt.scale;
    config.lora.resident_bytes = rt.resident_bytes;
    config.lora.digest = rt.digest;
    config.lora.w_dtype_tag = rt.w_dtype_tag;
    config.lora.round_tag = rt.round_tag;
    return rt;
}
