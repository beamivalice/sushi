//! Arch-neutral Sushi Cooler GPU runtime helpers for regular (`T=1`, non-recurrent) `--lora <dir>`:
//! - `uploadCpuPair`: uploads a host `lora_adapter.CpuLoraPair` (`[rank, in_dim]` `a_t` + `[rank, out_dim]` `b`)
//!   onto stream `s` and appends both owned handles to `owned`.
//! - `warmLoraPipelines`: pre-warms every Cooler Metal PSO reachable by 2D/3D `loop_ops.loraAddInto`
//!   (`TILE_M=1` decode/verify, `TILE_M=4` / `opMatmul` wide prefill, `.float32` router/LM-head bases,
//!   and `K >= 1024` counted split-K `loraDown`) before `core.seal()`.
//! - `applyLoraConsumeBase`: applies `loop_ops.loraAddInto` in-place over `base` when `pair_opt != null`
//!   and unconditionally consumes `base` (`defer api.free(base)`) so callers have leak-free ownership.
//!
//! Zero mutable module-level globals (`scripts/unit_globals.py` multi-unit invariant).
const std = @import("std");
const api = @import("tensor/api.zig");
const loop_ops = @import("tensor/loop_ops.zig");
const la = @import("lora_adapter.zig");

pub const Arr = api.Arr;
pub const Stream = api.Stream;
pub const Dtype = api.Dtype;

pub fn toMlxDtype(w: la.WeightDtype) Dtype {
    return switch (w) {
        .bfloat16 => .bfloat16,
        .float16 => .float16,
        .float32 => .float32,
    };
}

pub fn toLoopRound(r: la.RoundMode) loop_ops.Round {
    return switch (r) {
        .sushi => .sushi,
        .trainer => .trainer,
    };
}

/// Uploads a non-empty `CpuLoraPair` onto `s`, appending `a_t` and `b` to `owned` so the caller
/// frees them at model teardown. Caller should invoke `api.evalAll(owned.items)` once after batch upload.
pub fn uploadCpuPair(
    gpa: std.mem.Allocator,
    s: Stream,
    p: *const la.CpuLoraPair,
    w_dt: Dtype,
    scale: f32,
    round: loop_ops.Round,
    owned: *std.ArrayList(Arr),
) !loop_ops.LoraPair {
    std.debug.assert(p.present());
    const scope = api.enter(s);
    defer scope.end();

    const a_shape = [_]c_int{ @intCast(p.rank), @intCast(p.in_dim) };
    const b_shape = [_]c_int{ @intCast(p.rank), @intCast(p.out_dim) };

    try owned.ensureUnusedCapacity(gpa, 2);
    const a_arr: Arr = if (w_dt == .float32)
        try api.newData(p.a_t_f32.ptr, &a_shape, .float32)
    else
        try api.newData(p.a_t_u16.ptr, &a_shape, w_dt);
    errdefer api.free(a_arr);

    const b_arr: Arr = if (w_dt == .float32)
        try api.newData(p.b_f32.ptr, &b_shape, .float32)
    else
        try api.newData(p.b_u16.ptr, &b_shape, w_dt);
    owned.appendAssumeCapacity(a_arr);
    owned.appendAssumeCapacity(b_arr);

    return .{
        .a_t = a_arr,
        .b = b_arr,
        .scale = scale,
        .round = round,
    };
}

/// Applies `pair_opt` in-place over `base` when non-null, consuming `base` on both success and error.
/// Handles arbitrary `>= 2D` activations (`[T, K]` or `[B, T, K]`) by flattening leading dimensions
/// when `ndim > 3` and reshaping back.
pub fn applyLoraConsumeBase(
    s: Stream,
    base: Arr,
    x: Arr,
    pair_opt: ?loop_ops.LoraPair,
) !Arr {
    var pair = pair_opt orelse return base;
    var base_owned: ?Arr = base;
    defer if (base_owned) |bo| api.free(bo);
    if (pair.zero or pair.scale == 0.0) {
        const want_dt = pair.out_dtype orelse api.dtype(base);
        if (api.dtype(base) == want_dt) return api.retain(base);
        return api.astype(base, want_dt);
    }
    const xsh = api.getShape(x);
    const bsh = api.getShape(base);
    if (xsh.len == 2 and bsh.len == 2) {
        return loop_ops.loraAddInto(s, base, x, pair);
    }
    if (xsh.len >= 3 and xsh.len == bsh.len) {
        if (bsh.len > 8) return error.TensorShape;
        var b_dims: [8]c_int = undefined;
        const nd = bsh.len;
        @memcpy(b_dims[0..nd], bsh);
        var rows: c_int = 1;
        for (xsh[0 .. xsh.len - 1], b_dims[0 .. nd - 1]) |xd, bd| {
            if (xd != bd or xd <= 0) return error.TensorShape;
            rows = std.math.mul(c_int, rows, xd) catch return error.TensorShape;
        }
        pair.out_dtype = pair.out_dtype orelse api.dtype(base);
        const x2 = try api.reshape(x, &.{ rows, xsh[xsh.len - 1] });
        defer api.free(x2);
        const b2 = try api.reshape(base, &.{ rows, b_dims[nd - 1] });
        defer api.free(b2);
        // Release `base` before `loraAddInto` so `b2` holds sole refcount (`core.sole == true`) for 0-alloc in-place write.
        api.free(base);
        base_owned = null;
        const y2 = try loop_ops.loraAddInto(s, b2, x2, pair);
        defer api.free(y2);
        return api.reshape(y2, b_dims[0..nd]);
    }
    return error.TensorShape;
}

/// Pre-warms Cooler Metal PSOs for `loraDown` + `loraUpAdd` across narrow decode/verify (`L = 1`),
/// wide prefill (`L = joined_rows_cap + 4`), `.float32` <-> `act_dtype` bases/outputs, `K >= 1024`
/// counted split-K `loraDown`, and `rank == 1` wide-prefill `gemv` tiles, ensuring `0` late pipeline
/// compilations after `core.seal()`.
pub fn warmLoraPipelines(
    s: Stream,
    act_dtype: Dtype,
    w_dt: Dtype,
    round: loop_ops.Round,
    warm_f32_base: bool,
    warm_splitk: bool,
) !void {
    if (!api.streamIsGpu(s)) return;
    const scope = api.enter(s);
    defer scope.end();

    const l_pf: c_int = @intCast(loop_ops.joined_rows_cap + 4);
    const d: c_int = 16;
    const r: c_int = 4;

    const x1_act = try api.zeros(&.{ 1, d }, act_dtype);
    defer api.free(x1_act);
    const xp_act = try api.zeros(&.{ l_pf, d }, act_dtype);
    defer api.free(xp_act);

    const la_arr = try api.zeros(&.{ r, d }, w_dt);
    defer api.free(la_arr);
    const lb_arr = try api.zeros(&.{ r, d }, w_dt);
    defer api.free(lb_arr);

    for ([_]Arr{ x1_act, xp_act }) |x_act| {
        const mid = try loop_ops.loraDown(s, x_act, la_arr);
        defer api.free(mid);
        const y_act = try loop_ops.loraUpAdd(s, x_act, mid, lb_arr, 0.5, round, act_dtype);
        defer api.free(y_act);
        try api.evalAll(&.{y_act});
        if (act_dtype != .float32) {
            const y_to_f32 = try loop_ops.loraUpAdd(s, x_act, mid, lb_arr, 0.5, round, .float32);
            defer api.free(y_to_f32);
            try api.evalAll(&.{y_to_f32});
        }
    }

    if (warm_f32_base or act_dtype != .float32) {
        const x1_f32 = try api.zeros(&.{ 1, d }, .float32);
        defer api.free(x1_f32);
        const xp_f32 = try api.zeros(&.{ l_pf, d }, .float32);
        defer api.free(xp_f32);
        for ([_]Arr{ x1_f32, xp_f32 }) |xf| {
            const mid_f = try loop_ops.loraDown(s, xf, la_arr);
            defer api.free(mid_f);
            const y_f32 = try loop_ops.loraUpAdd(s, xf, mid_f, lb_arr, 0.5, round, .float32);
            defer api.free(y_f32);
            try api.evalAll(&.{y_f32});
            if (act_dtype != .float32) {
                const y_cast = try loop_ops.loraUpAdd(s, xf, mid_f, lb_arr, 0.5, round, act_dtype);
                defer api.free(y_cast);
                try api.evalAll(&.{y_cast});
            }
        }
    }

    if (warm_splitk and api.engine.isEnabled() and api.isStream(s)) {
        const a_1k = try api.zeros(&.{ r, 1024 }, w_dt);
        defer api.free(a_1k);
        const x_1k = try api.zeros(&.{ 1, 1024 }, act_dtype);
        defer api.free(x_1k);
        const d_act = try loop_ops.loraDown(s, x_1k, a_1k);
        defer api.free(d_act);
        try api.evalAll(&.{d_act});
        if (act_dtype != .float32) {
            const xf_1k = try api.zeros(&.{ 1, 1024 }, .float32);
            defer api.free(xf_1k);
            const d_f32 = try loop_ops.loraDown(s, xf_1k, a_1k);
            defer api.free(d_f32);
            try api.evalAll(&.{d_f32});
        }
    }

    // Wide prefill (`L > joined_rows_cap`) `opMatmul` regimes when `w_dt == act_dtype` (or `.float32`):
    //   - `rank == 1` dispatches `gemv` (`n = 1`) across `K in {16, 128, 2048}`.
    //   - `rank == 4, K = 2048` warms `steel_gemm_splitk_nax` on wide trunks.
    if (w_dt == act_dtype or w_dt == .float32) {
        for ([_]c_int{ 16, 128, 2048 }) |k_gemv| {
            const x_g = try api.zeros(&.{ l_pf, k_gemv }, w_dt);
            defer api.free(x_g);
            const a_r1 = try api.zeros(&.{ 1, k_gemv }, w_dt);
            defer api.free(a_r1);
            const d_r1 = try loop_ops.loraDown(s, x_g, a_r1);
            defer api.free(d_r1);
            try api.evalAll(&.{d_r1});
        }
        const x_2k = try api.zeros(&.{ l_pf, 2048 }, w_dt);
        defer api.free(x_2k);
        const a_2k = try api.zeros(&.{ r, 2048 }, w_dt);
        defer api.free(a_2k);
        const d_2k = try loop_ops.loraDown(s, x_2k, a_2k);
        defer api.free(d_2k);
        try api.evalAll(&.{d_2k});
    }
}
