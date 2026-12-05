//! Cooler-native GPU runtime for Flash-Next (`qwen4_exp`) looped reasoning:
//! - Load-time upload and one-time host pre-transformation (`entry_a_t` interleaved + transposed to
//!   `[r, 2*hc*D]`, `entry_b_t`/`mix_b_t` split to `[hc, r, D]`, shared-input LoRAs stacked into one
//!   transposed `a_t` per input group so `attn_in` and `ffn_in` each run ONE `loop_ops.loraDown`).
//! - Zero-new-kernel (`+0 B` `sushi.metallib`) runtime `applyEntry`, `applyCrossMixInto`, and `applyLoopCd`
//!   operating directly on Qwen4's `[B, L, hc * D]` hyper-connection stream.
//! - Pipeline pre-warming (`warmPipelines`) for `0` late pipelines after `core.seal()`.
const std = @import("std");
const mlx = @import("../mlx.zig");
const loop_ops = @import("../tensor/loop_ops.zig");
const model_mod = @import("../model.zig");
const qwen4_loop = @import("qwen4_loop.zig");
const qwen4_common = @import("qwen4_common.zig");

const A = mlx.mlx_array;
const S = mlx.mlx_stream;
const LayerLoraGpu = qwen4_common.LayerLoraGpu;
const LoraGpuPair = qwen4_common.LoraGpuPair;

pub const WorkspaceEntryGpu = struct {
    norm_s_w: A = .{ .ctx = null }, // F32 [hc, D]
    norm_a_w: A = .{ .ctx = null }, // F32 [hc, D]
    a_flat_t: A = .{ .ctx = null }, // W_DT [r_entry, 2 * hc * D] (interleaved per stream: [ns_0, na_0, ...])
    b_per_hc: A = .{ .ctx = null }, // W_DT [hc, r_entry, D] (v3) or [r_entry, hc * D] (v4 delta_rms_match)
    rank: c_int = 0,
    gs_tanh: []A = &.{}, // [pass_slots] F32 [hc, D]
    gm: []A = &.{}, // [pass_slots] F32 [hc, D]

    pub fn deinit(self: *WorkspaceEntryGpu, gpa: std.mem.Allocator) void {
        inline for (.{ &self.norm_s_w, &self.norm_a_w, &self.a_flat_t, &self.b_per_hc }) |p| {
            if (p.ctx != null) _ = mlx.mlx_array_free(p.*);
            p.* = .{ .ctx = null };
        }
        for (self.gs_tanh) |a| if (a.ctx != null) {
            _ = mlx.mlx_array_free(a);
        };
        if (self.gs_tanh.len > 0) gpa.free(self.gs_tanh);
        for (self.gm) |a| if (a.ctx != null) {
            _ = mlx.mlx_array_free(a);
        };
        if (self.gm.len > 0) gpa.free(self.gm);
        self.* = .{};
    }
};

pub const CrossMixerGpu = struct {
    layer_id: u32 = 0,
    norm_w: A = .{ .ctx = null }, // F32 [hc, D]
    a_flat_t: A = .{ .ctx = null }, // W_DT [r_mix, hc * D]
    b_per_hc: A = .{ .ctx = null }, // W_DT [hc, r_mix, D] (v3) or [r_mix, hc * D] (v4 delta_rms_match)
    rank: c_int = 0,
    one_plus_dkappa: []A = &.{}, // [pass_slots] F32 [hc, D]
    gamma: []A = &.{}, // [pass_slots] F32 [hc, D]

    pub fn deinit(self: *CrossMixerGpu, gpa: std.mem.Allocator) void {
        inline for (.{ &self.norm_w, &self.a_flat_t, &self.b_per_hc }) |p| {
            if (p.ctx != null) _ = mlx.mlx_array_free(p.*);
            p.* = .{ .ctx = null };
        }
        for (self.one_plus_dkappa) |a| if (a.ctx != null) {
            _ = mlx.mlx_array_free(a);
        };
        if (self.one_plus_dkappa.len > 0) gpa.free(self.one_plus_dkappa);
        for (self.gamma) |a| if (a.ctx != null) {
            _ = mlx.mlx_array_free(a);
        };
        if (self.gamma.len > 0) gpa.free(self.gamma);
        self.* = .{};
    }
};

pub const LoopRuntime = struct {
    gpa: std.mem.Allocator,
    meta: qwen4_loop.Meta,
    depth: u32,
    cd_omega: f32,
    cd_ref: qwen4_loop.CdRef,
    cd_rms_mode: loop_ops.CdRmsMode,
    s_hat_mode: loop_ops.SHatMode,
    w_dtype: mlx.mlx_dtype,
    digest: u64,
    resident_bytes: u64,
    /// Pre-uploaded `.float32` scalars for `delta_rms_match` (`1e-6`, `1.0`), avoiding host-ring writes in plans.
    eps_f32: A = .{ .ctx = null },
    one_f32: A = .{ .ctx = null },
    entry: WorkspaceEntryGpu = .{},
    mixers: []CrossMixerGpu = &.{},
    /// Flat `[pass_slots * core_len]` core LoRAs.
    core_loras: []LayerLoraGpu = &.{},
    /// Flat `[coda_lora_layers]` coda LoRAs.
    coda_loras: []LayerLoraGpu = &.{},

    pub fn deinit(self: *LoopRuntime) void {
        inline for (.{ &self.eps_f32, &self.one_f32 }) |p| {
            if (p.ctx != null) _ = mlx.mlx_array_free(p.*);
            p.* = .{ .ctx = null };
        }
        self.entry.deinit(self.gpa);
        for (self.mixers) |*m| m.deinit(self.gpa);
        if (self.mixers.len > 0) self.gpa.free(self.mixers);
        for (self.core_loras) |*l| l.deinit();
        if (self.core_loras.len > 0) self.gpa.free(self.core_loras);
        for (self.coda_loras) |*l| l.deinit();
        if (self.coda_loras.len > 0) self.gpa.free(self.coda_loras);
        self.* = undefined;
    }

    /// True iff `depth >= 2` (loop passes actually run). `T = 1` bypasses all loop code.
    pub fn isActive(self: *const LoopRuntime) bool {
        return self.depth >= 2;
    }

    pub fn extraPassCount(self: *const LoopRuntime) usize {
        return if (self.depth >= 2) @intCast(self.depth - 1) else 0;
    }

    pub fn coreLoraAt(self: *const LoopRuntime, pass: usize, lid: usize) ?*const LayerLoraGpu {
        if (pass == 0 or lid < self.meta.core_start or lid >= self.meta.core_end) return null;
        const slot = self.meta.passSlot(pass);
        const cl: usize = self.meta.coreLen();
        return &self.core_loras[slot * cl + (lid - self.meta.core_start)];
    }

    pub fn codaLoraAt(self: *const LoopRuntime, lid: usize) ?*const LayerLoraGpu {
        if (lid < self.meta.core_end) return null;
        const off = lid - self.meta.core_end;
        if (off >= self.coda_loras.len) return null;
        return &self.coda_loras[off];
    }

    pub fn mixerAt(self: *const LoopRuntime, lid: usize) ?*const CrossMixerGpu {
        const idx = self.meta.mixerIndexOf(@intCast(lid)) orelse return null;
        return &self.mixers[idx];
    }

    /// Fused `FourStreamWorkspaceEntry` on Qwen4 `[B, L, hc * D]` streams (`pass >= 1`).
    /// Zero `delta` DRAM buffer, zero RMS recomputation, `+0 B` `sushi.metallib`.
    pub fn applyEntry(self: *const LoopRuntime, s: S, anchor_bhc: A, prev_bhc: A, pass: usize) !A {
        const sh = mlx.getShape(anchor_bhc);
        if (sh.len != 3) return error.TensorShape;
        const b_dim = sh[0];
        const l_dim = sh[1];
        const hc: c_int = @intCast(self.meta.hc_count);
        const d: c_int = @intCast(self.meta.hidden_size);
        const rows = b_dim * l_dim;
        const p_slot = self.meta.passSlot(pass);

        var anchor3 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(anchor3);
        try mlx.check(mlx.mlx_reshape(&anchor3, anchor_bhc, &[_]c_int{ rows, hc, d }, 3, s));
        var prev3 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(prev3);
        try mlx.check(mlx.mlx_reshape(&prev3, prev_bhc, &[_]c_int{ rows, hc, d }, 3, s));

        const nc = try loop_ops.entryNormConcat(
            s,
            anchor3,
            prev3,
            self.entry.norm_s_w,
            self.entry.norm_a_w,
            self.w_dtype,
            self.s_hat_mode,
            1e-6,
            self.entry.gs_tanh[p_slot],
        );
        defer nc.deinit();

        var cat2 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cat2);
        try mlx.check(mlx.mlx_reshape(&cat2, nc.cat, &[_]c_int{ rows, hc * 2 * d }, 2, s));

        const mid2 = try loop_ops.loraDown(s, cat2, self.entry.a_flat_t);
        defer _ = mlx.mlx_array_free(mid2);

        const out3 = if (self.meta.delta_rms_match)
            try self.applyEntryDeltaRmsMatch(s, anchor3, prev3, nc.stats, mid2, p_slot, rows, hc, d, mlx.mlx_array_dtype(anchor_bhc))
        else blk_v3: {
            var mid1 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(mid1);
            try mlx.check(mlx.mlx_reshape(&mid1, mid2, &[_]c_int{ rows, 1, self.entry.rank }, 3, s));
            var mid3 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(mid3);
            try mlx.check(mlx.mlx_tile(&mid3, mid1, &[_]c_int{ 1, hc, 1 }, 3, s));

            break :blk_v3 try loop_ops.entryUpMix(s, anchor3, prev3, nc.stats, mid3, .{
                .gs = self.entry.gs_tanh[p_slot],
                .gm = self.entry.gm[p_slot],
                .a_t = self.entry.a_flat_t,
                .b = self.entry.b_per_hc,
                .norm_s_w = self.entry.norm_s_w,
                .norm_a_w = self.entry.norm_a_w,
                .s_hat_mode = self.s_hat_mode,
                .gs_is_tanh = true,
                .eps = 1e-6,
            });
        };
        defer _ = mlx.mlx_array_free(out3);

        var out_bhc = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out_bhc);
        try mlx.check(mlx.mlx_reshape(&out_bhc, out3, &[_]c_int{ b_dim, l_dim, hc * d }, 3, s));
        return out_bhc;
    }

    /// Open-Channel `v4` (`delta_rms_match == true`) `HCWorkspaceEntry`:
    /// `acc = mid @ b` (f32 `[rows, hc, D]`), `acc_hat = acc * (rms_a / sqrt(mean_d(acc^2) + eps))`,
    /// `mixed = anchor + gs_tanh * (s_hat - anchor)` (f32), `out = cast(mixed + gm_tanh * acc_hat, act_dtype)`.
    fn applyEntryDeltaRmsMatch(
        self: *const LoopRuntime,
        s: S,
        anchor3: A,
        prev3: A,
        stats: A,
        mid2: A,
        p_slot: usize,
        rows: c_int,
        hc: c_int,
        d: c_int,
        act_dtype: mlx.mlx_dtype,
    ) !A {
        const acc = try projectUpF32(s, mid2, self.entry.b_per_hc, rows, hc, d);
        defer _ = mlx.mlx_array_free(acc);

        const rms_s = try sliceStatsCol(s, stats, rows, hc, 0);
        defer _ = mlx.mlx_array_free(rms_s);
        const rms_a = try sliceStatsCol(s, stats, rows, hc, 1);
        defer _ = mlx.mlx_array_free(rms_a);
        const s_scale = try sliceStatsCol(s, stats, rows, hc, 2);
        defer _ = mlx.mlx_array_free(s_scale);

        const rms_acc = try perStreamRmsF32(s, acc, self.eps_f32);
        defer _ = mlx.mlx_array_free(rms_acc);
        var acc_scale = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(acc_scale);
        try mlx.check(mlx.mlx_divide(&acc_scale, rms_a, rms_acc, s));
        var acc_hat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(acc_hat);
        try mlx.check(mlx.mlx_multiply(&acc_hat, acc, acc_scale, s));

        const af = try astypeOwned(s, anchor3, .float32);
        defer _ = mlx.mlx_array_free(af);
        const pf = try astypeOwned(s, prev3, .float32);
        defer _ = mlx.mlx_array_free(pf);

        var one_plus_nw = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(one_plus_nw);
        try mlx.check(mlx.mlx_add(&one_plus_nw, self.one_f32, self.entry.norm_s_w, s));
        var one_plus_nw3 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(one_plus_nw3);
        try mlx.check(mlx.mlx_reshape(&one_plus_nw3, one_plus_nw, &[_]c_int{ 1, hc, d }, 3, s));

        var pf_norm = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(pf_norm);
        try mlx.check(mlx.mlx_divide(&pf_norm, pf, rms_s, s));
        var ns = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ns);
        try mlx.check(mlx.mlx_multiply(&ns, pf_norm, one_plus_nw3, s));
        var s_hat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(s_hat);
        try mlx.check(mlx.mlx_multiply(&s_hat, ns, s_scale, s));

        var diff = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(diff);
        try mlx.check(mlx.mlx_subtract(&diff, s_hat, af, s));
        var gs3 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(gs3);
        try mlx.check(mlx.mlx_reshape(&gs3, self.entry.gs_tanh[p_slot], &[_]c_int{ 1, hc, d }, 3, s));
        var gs_diff = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(gs_diff);
        try mlx.check(mlx.mlx_multiply(&gs_diff, gs3, diff, s));
        var mixed = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(mixed);
        try mlx.check(mlx.mlx_add(&mixed, af, gs_diff, s));

        var gm3 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(gm3);
        try mlx.check(mlx.mlx_reshape(&gm3, self.entry.gm[p_slot], &[_]c_int{ 1, hc, d }, 3, s));
        var gm_acc = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(gm_acc);
        try mlx.check(mlx.mlx_multiply(&gm_acc, gm3, acc_hat, s));
        var out_f32 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(out_f32);
        try mlx.check(mlx.mlx_add(&out_f32, mixed, gm_acc, s));
        return astypeOwned(s, out_f32, act_dtype);
    }

    /// Fused `GroupedCrossPassMixer` in-place on `h_cur_bhc.*` (`[B, L, hc * D]`) if `lid` is in `mixer_layers`.
    pub fn applyCrossMixInto(self: *const LoopRuntime, s: S, h_cur_bhc: *A, m_src_bhc: A, lid: usize, pass: usize) !void {
        const mixer = self.mixerAt(lid) orelse return;
        const sh = mlx.getShape(h_cur_bhc.*);
        if (sh.len != 3) return error.TensorShape;
        const b_dim = sh[0];
        const l_dim = sh[1];
        const hc: c_int = @intCast(self.meta.hc_count);
        const d: c_int = @intCast(self.meta.hidden_size);
        const rows = b_dim * l_dim;
        const p_slot = self.meta.passSlot(pass);

        var m3 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(m3);
        try mlx.check(mlx.mlx_reshape(&m3, m_src_bhc, &[_]c_int{ rows, hc, d }, 3, s));

        const u = try loop_ops.rmsNormOnePlus(s, m3, mixer.norm_w, self.w_dtype, 1e-6, mixer.one_plus_dkappa[p_slot]);
        defer _ = mlx.mlx_array_free(u);

        var u_2d = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(u_2d);
        try mlx.check(mlx.mlx_reshape(&u_2d, u, &[_]c_int{ rows, hc * d }, 2, s));

        const mid2 = try loop_ops.loraDown(s, u_2d, mixer.a_flat_t);
        defer _ = mlx.mlx_array_free(mid2);

        // Transfer sole ownership into 3D view so `crossUpMixInto` can write in-place (0 B allocation).
        var h3 = mlx.mlx_array_new();
        var h_live = h_cur_bhc.*;
        h_cur_bhc.* = .{ .ctx = null };
        errdefer if (h_live.ctx != null) {
            _ = mlx.mlx_array_free(h_live);
        };
        const act_dtype = mlx.mlx_array_dtype(h_live);
        try mlx.check(mlx.mlx_reshape(&h3, h_live, &[_]c_int{ rows, hc, d }, 3, s));
        _ = mlx.mlx_array_free(h_live);
        h_live = .{ .ctx = null };
        defer _ = mlx.mlx_array_free(h3);

        const out3 = if (self.meta.delta_rms_match)
            try self.applyCrossMixDeltaRmsMatch(s, h3, mid2, mixer, p_slot, rows, hc, d, act_dtype)
        else blk_v3: {
            var mid1 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(mid1);
            try mlx.check(mlx.mlx_reshape(&mid1, mid2, &[_]c_int{ rows, 1, mixer.rank }, 3, s));
            var mid3 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(mid3);
            try mlx.check(mlx.mlx_tile(&mid3, mid1, &[_]c_int{ 1, hc, 1 }, 3, s));

            break :blk_v3 try loop_ops.crossUpMixInto(
                s,
                h3,
                mid3,
                mixer.b_per_hc,
                mixer.one_plus_dkappa[p_slot],
                mixer.gamma[p_slot],
            );
        };
        defer _ = mlx.mlx_array_free(out3);

        var out_bhc = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out_bhc);
        try mlx.check(mlx.mlx_reshape(&out_bhc, out3, &[_]c_int{ b_dim, l_dim, hc * d }, 3, s));
        h_cur_bhc.* = out_bhc;
    }

    /// Open-Channel `v4` (`delta_rms_match == true`) `HCCrossPassMixer`:
    /// `acc = mid @ b` (f32 `[rows, hc, D]`), `acc_hat = acc * (rms_x / rms_acc)`,
    /// `out = cast(one_plus_dkappa_tanh * x + gamma_tanh * acc_hat, act_dtype)`.
    fn applyCrossMixDeltaRmsMatch(
        self: *const LoopRuntime,
        s: S,
        h3: A,
        mid2: A,
        mixer: *const CrossMixerGpu,
        p_slot: usize,
        rows: c_int,
        hc: c_int,
        d: c_int,
        act_dtype: mlx.mlx_dtype,
    ) !A {
        const acc = try projectUpF32(s, mid2, mixer.b_per_hc, rows, hc, d);
        defer _ = mlx.mlx_array_free(acc);

        const xf = try astypeOwned(s, h3, .float32);
        defer _ = mlx.mlx_array_free(xf);

        const rms_x = try perStreamRmsF32(s, xf, self.eps_f32);
        defer _ = mlx.mlx_array_free(rms_x);
        const rms_acc = try perStreamRmsF32(s, acc, self.eps_f32);
        defer _ = mlx.mlx_array_free(rms_acc);
        var acc_scale = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(acc_scale);
        try mlx.check(mlx.mlx_divide(&acc_scale, rms_x, rms_acc, s));
        var acc_hat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(acc_hat);
        try mlx.check(mlx.mlx_multiply(&acc_hat, acc, acc_scale, s));

        var dk3 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(dk3);
        try mlx.check(mlx.mlx_reshape(&dk3, mixer.one_plus_dkappa[p_slot], &[_]c_int{ 1, hc, d }, 3, s));
        var gm3 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(gm3);
        try mlx.check(mlx.mlx_reshape(&gm3, mixer.gamma[p_slot], &[_]c_int{ 1, hc, d }, 3, s));

        var dk_x = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(dk_x);
        try mlx.check(mlx.mlx_multiply(&dk_x, dk3, xf, s));
        var gm_acc = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(gm_acc);
        try mlx.check(mlx.mlx_multiply(&gm_acc, gm3, acc_hat, s));
        var out_f32 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(out_f32);
        try mlx.check(mlx.mlx_add(&out_f32, dk_x, gm_acc, s));
        return astypeOwned(s, out_f32, act_dtype);
    }

    /// LoopCD-Hidden on `[B, L, hc * D]` streams honoring `cd_rms_mode` (`.global` / `.per_stream`) and
    /// per-row `thinking_mask`. Short-circuits with 0 dispatches when `cd_omega == 0` or `thinking_mask == 0`.
    pub fn applyLoopCd(self: *const LoopRuntime, s: S, final_bhc: A, ref_bhc: A, thinking_mask: u32) !A {
        if (self.cd_omega == 0.0 or thinking_mask == 0) {
            var shared = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(shared);
            try mlx.check(mlx.mlx_array_set(&shared, final_bhc));
            return shared;
        }
        const sh = mlx.getShape(final_bhc);
        if (sh.len != 3) return error.TensorShape;
        const b_dim = sh[0];
        const l_dim = sh[1];
        const hc: c_int = @intCast(self.meta.hc_count);
        const d: c_int = @intCast(self.meta.hidden_size);
        const rows = b_dim * l_dim;

        var f3 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(f3);
        try mlx.check(mlx.mlx_reshape(&f3, final_bhc, &[_]c_int{ rows, hc, d }, 3, s));
        var r3 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(r3);
        try mlx.check(mlx.mlx_reshape(&r3, ref_bhc, &[_]c_int{ rows, hc, d }, 3, s));

        const out3 = try loop_ops.loopCdHiddenMode(s, f3, r3, self.cd_omega, thinking_mask, self.cd_rms_mode, 1e-6);
        defer _ = mlx.mlx_array_free(out3);

        var out_bhc = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out_bhc);
        try mlx.check(mlx.mlx_reshape(&out_bhc, out3, &[_]c_int{ b_dim, l_dim, hc * d }, 3, s));
        return out_bhc;
    }

    /// Pre-warms every loop PSO (decode, wide prefill, entry, cross-mix, LoRA, LoopCD, plus adapter `w_dtype`
    /// when `w_dtype != act_dtype`, e.g. F16 adapter on BF16 model) for `0` late pipelines after `core.seal()`.
    pub fn warmPipelines(self: *const LoopRuntime, s: S, act_dtype: mlx.mlx_dtype) !void {
        try loop_ops.warmLoopPipelines(s, act_dtype);
        if (self.w_dtype != act_dtype and self.w_dtype != .float32) {
            try warmCrossDtypeLoopPsos(s, act_dtype, self.w_dtype);
        }
        // Also warm f32 base + w_dtype B -> f32 out (for f32 router logits when `mlp.gate.lora_proj` is active).
        if (act_dtype != .float32) {
            try warmF32BaseLoraUp(s, self.w_dtype);
        }
        // When Open-Channel `v4` (`delta_rms_match`) is active, warm its exact real-shape entry & mixer
        // paths across solo (`L=1`), joined decode (`L=2`), and wide prefill (`L=36`) so 0 late PSOs compile.
        if (self.meta.delta_rms_match) {
            try self.warmDeltaRmsMatchPsos(s, act_dtype);
        }
    }

    fn warmDeltaRmsMatchPsos(self: *const LoopRuntime, s: S, act_dtype: mlx.mlx_dtype) !void {
        const hc: c_int = @intCast(self.meta.hc_count);
        const d: c_int = @intCast(self.meta.hidden_size);
        const width = hc * d;
        for ([_]c_int{ 1, 2, 36 }) |l_cur| {
            var x = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(x);
            if (mlx.engine.isStream(s)) {
                try mlx.check(mlx.engine.zerosOnGpu(&x, &.{ 1, l_cur, width }, act_dtype));
            } else {
                try mlx.check(mlx.mlx_zeros(&x, &[_]c_int{ 1, l_cur, width }, 3, act_dtype, s));
            }
            const e_out = try self.applyEntry(s, x, x, 1);
            defer _ = mlx.mlx_array_free(e_out);
            try mlx.check(mlx.mlx_array_eval(e_out));

            if (self.mixers.len > 0) {
                var h_mix = mlx.mlx_array_new();
                defer if (h_mix.ctx != null) {
                    _ = mlx.mlx_array_free(h_mix);
                };
                if (mlx.engine.isStream(s)) {
                    try mlx.check(mlx.engine.zerosOnGpu(&h_mix, &.{ 1, l_cur, width }, act_dtype));
                } else {
                    try mlx.check(mlx.mlx_zeros(&h_mix, &[_]c_int{ 1, l_cur, width }, 3, act_dtype, s));
                }
                try self.applyCrossMixInto(s, &h_mix, x, self.mixers[0].layer_id, 1);
                try mlx.check(mlx.mlx_array_eval(h_mix));
            }
        }
    }
};

fn astypeOwned(s: S, x: A, dt: mlx.mlx_dtype) !A {
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    if (mlx.mlx_array_dtype(x) == dt) {
        try mlx.check(mlx.mlx_array_set(&out, x));
        return out;
    }
    try mlx.check(mlx.mlx_astype(&out, x, dt, s));
    return out;
}

fn sliceStatsCol(s: S, stats: A, rows: c_int, hc: c_int, col: c_int) !A {
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    const start = [_]c_int{ 0, 0, col };
    const stop = [_]c_int{ rows, hc, col + 1 };
    const step = [_]c_int{ 1, 1, 1 };
    try mlx.check(mlx.mlx_slice(&out, stats, &start, 3, &stop, 3, &step, 3, s));
    return out;
}

/// Per-`(row, stream)` RMS in `.float32`: `sqrt(mean_d(x^2) + eps)` -> `[rows, hc, 1]`.
fn perStreamRmsF32(s: S, x_f32: A, eps_f32: A) !A {
    var sq = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sq);
    try mlx.check(mlx.mlx_square(&sq, x_f32, s));
    var mean = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(mean);
    try mlx.check(mlx.mlx_mean_axis(&mean, sq, 2, true, s));
    var var_eps = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(var_eps);
    try mlx.check(mlx.mlx_add(&var_eps, mean, eps_f32, s));
    var rms = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(rms);
    try mlx.check(mlx.mlx_sqrt(&rms, var_eps, s));
    return rms;
}

/// Projects `mid2: [rows, R]` (`.float32`) through `b` (`[R, hc * D]`, `[hc, R, D]`, or `[R, D]`)
/// into `.float32` `[rows, hc, D]`. Uses `loop_ops.loraUpAdd` on `rows <= joined_rows_cap` for
/// bit-exact `L = 1..32` parity and full f32 accumulation, and Cooler `mlx_matmul` on wide prefill.
fn projectUpF32(s: S, mid2: A, b: A, rows: c_int, hc: c_int, d: c_int) !A {
    const bsh = mlx.getShape(b);
    const hc_d = hc * d;

    var b2_owned: ?A = null;
    defer if (b2_owned) |a| {
        _ = mlx.mlx_array_free(a);
    };
    var shared_streams = false;
    var b2: A = undefined;

    if (bsh.len == 2 and bsh[1] == hc_d) {
        b2 = b;
    } else if (bsh.len == 2 and bsh[1] == d) {
        b2 = b;
        shared_streams = hc > 1;
    } else if (bsh.len == 3 and bsh[0] == hc and bsh[2] == d) {
        var bt = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(bt);
        try mlx.check(mlx.mlx_transpose_axes(&bt, b, &[_]c_int{ 1, 0, 2 }, 3, s));
        var bc = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(bc);
        try mlx.check(mlx.mlx_contiguous(&bc, bt, false, s));
        var flat = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(flat);
        try mlx.check(mlx.mlx_reshape(&flat, bc, &[_]c_int{ bsh[1], hc_d }, 2, s));
        b2_owned = flat;
        b2 = flat;
    } else {
        return error.TensorShape;
    }

    const out_cols: c_int = if (shared_streams) d else hc_d;
    const acc2 = if (@as(usize, @intCast(rows)) <= loop_ops.joined_rows_cap) blk_dec: {
        var zeros = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(zeros);
        if (mlx.engine.isStream(s)) {
            try mlx.check(mlx.engine.zerosOnGpu(&zeros, &.{ rows, out_cols }, .bfloat16));
        } else {
            try mlx.check(mlx.mlx_zeros(&zeros, &[_]c_int{ rows, out_cols }, 2, .bfloat16, s));
        }
        break :blk_dec try loop_ops.loraUpAdd(s, zeros, mid2, b2, 1.0, .trainer, .float32);
    } else blk_pf: {
        const b_f32 = try astypeOwned(s, b2, .float32);
        defer _ = mlx.mlx_array_free(b_f32);
        var mm = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(mm);
        try mlx.check(mlx.mlx_matmul(&mm, mid2, b_f32, s));
        break :blk_pf mm;
    };
    defer _ = mlx.mlx_array_free(acc2);

    if (!shared_streams) {
        var acc3 = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(acc3);
        try mlx.check(mlx.mlx_reshape(&acc3, acc2, &[_]c_int{ rows, hc, d }, 3, s));
        return acc3;
    }
    var acc1 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(acc1);
    try mlx.check(mlx.mlx_reshape(&acc1, acc2, &[_]c_int{ rows, 1, d }, 3, s));
    var acc3 = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(acc3);
    try mlx.check(mlx.mlx_tile(&acc3, acc1, &[_]c_int{ 1, hc, 1 }, 3, s));
    return acc3;
}

fn warmCrossDtypeLoopPsos(s: S, act_dt: mlx.mlx_dtype, w_dt: mlx.mlx_dtype) !void {
    const l_dec: c_int = 2;
    const l_pf: c_int = 36;
    const hc: c_int = 2;
    const d: c_int = 16;
    const r: c_int = 4;
    var buf_x: [36 * 2 * 16]f32 = @splat(0.25);
    var buf_g: [2 * 16]f32 = @splat(0.1);
    var buf_w: [16]f32 = @splat(0.0);
    var buf_ea: [4 * 2 * 2 * 16]f32 = @splat(0.05);
    var buf_eb: [2 * 4 * 16]f32 = @splat(0.05);
    var buf_la: [4 * 16]f32 = @splat(0.05);
    var buf_lb: [4 * 16]f32 = @splat(0.05);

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

    const xd = try mk(s, buf_x[0 .. 2 * 2 * 16], &.{ l_dec, hc, d }, act_dt);
    defer _ = mlx.mlx_array_free(xd);
    const xp = try mk(s, &buf_x, &.{ l_pf, hc, d }, act_dt);
    defer _ = mlx.mlx_array_free(xp);
    const xd2 = try mk(s, buf_x[0 .. 2 * 2 * 16], &.{ l_dec * hc, d }, act_dt);
    defer _ = mlx.mlx_array_free(xd2);
    const xp2 = try mk(s, &buf_x, &.{ l_pf * hc, d }, act_dt);
    defer _ = mlx.mlx_array_free(xp2);
    const g_f32 = try mk(s, &buf_g, &.{ hc, d }, .float32);
    defer _ = mlx.mlx_array_free(g_f32);
    const w_f32 = try mk(s, &buf_w, &.{d}, .float32);
    defer _ = mlx.mlx_array_free(w_f32);
    const ea = try mk(s, &buf_ea, &.{ r, hc * 2 * d }, w_dt);
    defer _ = mlx.mlx_array_free(ea);
    const eb = try mk(s, &buf_eb, &.{ hc, r, d }, w_dt);
    defer _ = mlx.mlx_array_free(eb);
    const la = try mk(s, &buf_la, &.{ r, d }, w_dt);
    defer _ = mlx.mlx_array_free(la);
    const lb = try mk(s, &buf_lb, &.{ r, d }, w_dt);
    defer _ = mlx.mlx_array_free(lb);

    for ([_]A{ xd, xp }) |xs| {
        const l_cur = mlx.getShape(xs)[0];
        const nc = try loop_ops.entryNormConcat(s, xs, xs, w_f32, w_f32, w_dt, .mul_ref_rms, 1e-6, g_f32);
        defer nc.deinit();
        var cat2 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cat2);
        try mlx.check(mlx.mlx_reshape(&cat2, nc.cat, &.{ l_cur, hc * 2 * d }, 2, s));
        const mid2 = try loop_ops.loraDown(s, cat2, ea);
        defer _ = mlx.mlx_array_free(mid2);
        var mid1 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(mid1);
        try mlx.check(mlx.mlx_reshape(&mid1, mid2, &.{ l_cur, 1, r }, 3, s));
        var mid3 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(mid3);
        try mlx.check(mlx.mlx_tile(&mid3, mid1, &.{ 1, hc, 1 }, 3, s));
        const e_out = try loop_ops.entryUpMix(s, xs, xs, nc.stats, mid3, .{
            .gs = g_f32,
            .gm = g_f32,
            .a_t = ea,
            .b = eb,
            .norm_s_w = w_f32,
            .norm_a_w = w_f32,
            .s_hat_mode = .mul_ref_rms,
            .gs_is_tanh = true,
        });
        _ = mlx.mlx_array_free(e_out);

        const u = try loop_ops.rmsNormOnePlus(s, xs, w_f32, w_dt, 1e-6, g_f32);
        defer _ = mlx.mlx_array_free(u);
        const c_out = try loop_ops.crossUpMix(s, xs, mid3, eb, g_f32, g_f32);
        _ = mlx.mlx_array_free(c_out);
    }
    for ([_]A{ xd2, xp2 }) |x2| {
        const y = try loop_ops.loraAdd(s, x2, x2, .{ .a_t = la, .b = lb, .scale = 1.0, .round = .sushi });
        _ = mlx.mlx_array_free(y);
    }
}

fn warmF32BaseLoraUp(s: S, w_dt: mlx.mlx_dtype) !void {
    var buf_base: [2 * 16]f32 = @splat(0.1);
    var buf_mid: [2 * 4]f32 = @splat(0.1);
    var buf_b: [4 * 16]f32 = @splat(0.05);
    const host = mlx.engine.enter(s);
    const base = try mlx.newData(&buf_base, &.{ 2, 16 }, .float32);
    const mid = try mlx.newData(&buf_mid, &.{ 2, 4 }, .float32);
    const b_f32 = try mlx.newData(&buf_b, &.{ 4, 16 }, .float32);
    host.end();
    defer _ = mlx.mlx_array_free(base);
    defer _ = mlx.mlx_array_free(mid);
    defer _ = mlx.mlx_array_free(b_f32);
    var b = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(b);
    try mlx.check(mlx.mlx_astype(&b, b_f32, w_dt, s));
    const y = try loop_ops.loraUpAdd(s, base, mid, b, 1.0, .sushi, .float32);
    _ = mlx.mlx_array_free(y);
}

pub fn geometryFromConfig(config: *const model_mod.ModelConfig) qwen4_loop.Geometry {
    return .{
        .layers = config.num_hidden_layers,
        .hidden_size = config.hidden_size,
        .hc_count = config.hc_count,
        .full_attention_interval = config.full_attention_interval,
        .num_attention_heads = config.num_attention_heads,
        .num_key_value_heads = config.num_key_value_heads,
        .head_dim = config.head_dim,
        .attn_output_gate = config.attn_output_gate,
        .linear_num_key_heads = config.linear_num_key_heads,
        .linear_key_head_dim = config.linear_key_head_dim,
        .linear_num_value_heads = config.linear_num_value_heads,
        .linear_value_head_dim = config.linear_value_head_dim,
        .num_experts = config.num_experts,
        .shared_expert_intermediate_size = config.shared_expert_intermediate_size,
    };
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

fn uploadTransposedA(gpa: std.mem.Allocator, s: S, a_t: []const u16, in_dim: usize, rank: usize, dt: mlx.mlx_dtype, eval_list: *std.ArrayList(A)) !A {
    // Source `a_t` is `[in_dim, rank]`; output is contiguous `[rank, in_dim]`.
    const buf = try gpa.alloc(u16, rank * in_dim);
    defer gpa.free(buf);
    for (0..in_dim) |k| {
        for (0..rank) |r| {
            buf[r * in_dim + k] = a_t[k * rank + r];
        }
    }
    return uploadWords(s, buf, &.{ @intCast(rank), @intCast(in_dim) }, dt, eval_list, gpa);
}

fn uploadStackedGroup(
    gpa: std.mem.Allocator,
    s: S,
    src_layer: *const qwen4_loop.LayerLoras,
    targets: []const qwen4_loop.Target,
    dst_pairs: []const *LoraGpuPair,
    dst_a_t: *A,
    dt: mlx.mlx_dtype,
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

    const stacked = try gpa.alloc(u16, total_rank * in_dim);
    defer gpa.free(stacked);
    var r_off: usize = 0;
    for (targets, dst_pairs) |tgt, dst_p| {
        const p = src_layer.get(tgt) orelse continue;
        const r: usize = p.rank;
        for (0..in_dim) |k| {
            for (0..r) |ri| {
                stacked[(r_off + ri) * in_dim + k] = p.a_t[k * r + ri];
            }
        }
        dst_p.b = try uploadWords(s, p.b_eff_t, &.{ @intCast(p.rank), @intCast(p.out_dim) }, dt, eval_list, gpa);
        dst_p.rank = @intCast(p.rank);
        dst_p.r_off = @intCast(r_off);
        r_off += r;
    }
    dst_a_t.* = try uploadWords(s, stacked, &.{ @intCast(total_rank), @intCast(in_dim) }, dt, eval_list, gpa);
}

fn uploadLayerLoras(gpa: std.mem.Allocator, s: S, src: *const qwen4_loop.LayerLoras, dt: mlx.mlx_dtype, eval_list: *std.ArrayList(A)) !LayerLoraGpu {
    var out: LayerLoraGpu = .{};
    errdefer out.deinit();

    // 1. GDN shared-input stacked A_t (`qkv + z + a + b`) + standalone `gdn_out`.
    try uploadStackedGroup(
        gpa,
        s,
        src,
        &.{ .gdn_qkv, .gdn_z, .gdn_a, .gdn_b },
        &.{ &out.gdn_qkv, &out.gdn_z, &out.gdn_a, &out.gdn_b },
        &out.gdn_in_a_t,
        dt,
        eval_list,
    );
    if (src.get(.gdn_out)) |p| {
        out.gdn_out.a_t = try uploadTransposedA(gpa, s, p.a_t, p.in_dim, p.rank, dt, eval_list);
        out.gdn_out.b = try uploadWords(s, p.b_eff_t, &.{ @intCast(p.rank), @intCast(p.out_dim) }, dt, eval_list, gpa);
        out.gdn_out.rank = @intCast(p.rank);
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
        eval_list,
    );
    if (src.get(.attn_o)) |p| {
        out.attn_o.a_t = try uploadTransposedA(gpa, s, p.a_t, p.in_dim, p.rank, dt, eval_list);
        out.attn_o.b = try uploadWords(s, p.b_eff_t, &.{ @intCast(p.rank), @intCast(p.out_dim) }, dt, eval_list, gpa);
        out.attn_o.rank = @intCast(p.rank);
    }

    // 3. MoE shared-input stacked A_t (`mlp.gate + shared_expert.gate_proj + up_proj`) + standalone `shared_down`.
    try uploadStackedGroup(
        gpa,
        s,
        src,
        &.{ .moe_gate, .shared_gate, .shared_up },
        &.{ &out.moe_gate, &out.shared_gate, &out.shared_up },
        &out.moe_in_a_t,
        dt,
        eval_list,
    );
    if (src.get(.shared_down)) |p| {
        out.shared_down.a_t = try uploadTransposedA(gpa, s, p.a_t, p.in_dim, p.rank, dt, eval_list);
        out.shared_down.b = try uploadWords(s, p.b_eff_t, &.{ @intCast(p.rank), @intCast(p.out_dim) }, dt, eval_list, gpa);
        out.shared_down.rank = @intCast(p.rank);
    }

    return out;
}

/// Uploads a validated host `qwen4_loop.Loaded` onto stream `s` (Cooler Metal tensors when `s` is the engine stream),
/// performing all entry/mixer/LoRA interleaving, splitting, transposing, and shared-input stacking ONCE at load time.
pub fn initFromLoaded(
    gpa: std.mem.Allocator,
    loaded: *const qwen4_loop.Loaded,
    spec: qwen4_loop.LoopSpec,
    s: S,
) !*LoopRuntime {
    const owned_wide = if (mlx.engine.isStream(s)) mlx.engine.widePhase() else null;
    defer if (owned_wide) |w| w.end();

    const mt = loaded.meta;
    const eff_depth: u32 = spec.effectiveDepth(mt.num_passes, false);
    const eff_omega: f32 = mt.effectiveCdOmega(spec, eff_depth);
    const eff_ref: qwen4_loop.CdRef = mt.effectiveCdRef(spec);
    const w_dt: mlx.mlx_dtype = switch (mt.dtype) {
        .bfloat16 => .bfloat16,
        .float16 => .float16,
    };

    const rt = try gpa.create(LoopRuntime);
    errdefer gpa.destroy(rt);
    rt.* = .{
        .gpa = gpa,
        .meta = mt,
        .depth = eff_depth,
        .cd_omega = eff_omega,
        .cd_ref = eff_ref,
        .cd_rms_mode = switch (mt.loop_cd_rms_mode) {
            .global => .global,
            .per_stream => .per_stream,
        },
        .s_hat_mode = switch (mt.s_hat_mode) {
            .mul_ref_rms => .mul_ref_rms,
            .rms_match => .rms_match,
        },
        .w_dtype = w_dt,
        .digest = blk_dig: {
            const canon_omega: f32 = if (eff_omega == 0.0) 0.0 else eff_omega;
            var h = std.hash.Wyhash.init(loaded.digestAt(eff_depth));
            h.update(std.mem.asBytes(&@as(u32, @bitCast(canon_omega))));
            const rb: u8 = @backingInt(eff_ref);
            const rms_b: u8 = @backingInt(mt.loop_cd_rms_mode);
            h.update(&.{ rb, rms_b });
            break :blk_dig h.final() | 1;
        },
        .resident_bytes = loaded.residentBytes(),
    };
    errdefer rt.deinit();

    var eval_list = std.ArrayList(A).empty;
    defer eval_list.deinit(gpa);

    const hc: usize = mt.hc_count;
    const d: usize = mt.hidden_size;
    const pass_slots: usize = mt.num_passes - 1;

    if (mt.delta_rms_match) {
        const eps_val = [_]f32{1e-6};
        const one_val = [_]f32{1.0};
        rt.eps_f32 = try uploadF32(s, &eps_val, &.{}, &eval_list, gpa);
        rt.one_f32 = try uploadF32(s, &one_val, &.{}, &eval_list, gpa);
    }

    // 1. Workspace entry: reorder entry_a_t [2*hc*D, r] -> interleaved transposed [r, 2*hc*D];
    //    keep entry_b_t as [r, hc*D] for v4 `delta_rms_match`, or split to [hc, r, D] for v3 `entryUpMix`.
    rt.entry.rank = @intCast(loaded.entry.rank);
    rt.entry.norm_s_w = try uploadF32(s, loaded.entry.norm_s, &.{ @intCast(hc), @intCast(d) }, &eval_list, gpa);
    rt.entry.norm_a_w = try uploadF32(s, loaded.entry.norm_a, &.{ @intCast(hc), @intCast(d) }, &eval_list, gpa);
    {
        const r: usize = loaded.entry.rank;
        const a_buf = try gpa.alloc(u16, r * 2 * hc * d);
        defer gpa.free(a_buf);
        for (0..hc) |h| {
            for (0..d) |di| {
                const src_s_row = h * d + di;
                const src_a_row = hc * d + h * d + di;
                const dst_s_col = h * 2 * d + di;
                const dst_a_col = h * 2 * d + d + di;
                for (0..r) |ri| {
                    a_buf[ri * (2 * hc * d) + dst_s_col] = loaded.entry.entry_a_t[src_s_row * r + ri];
                    a_buf[ri * (2 * hc * d) + dst_a_col] = loaded.entry.entry_a_t[src_a_row * r + ri];
                }
            }
        }
        rt.entry.a_flat_t = try uploadWords(s, a_buf, &.{ @intCast(r), @intCast(2 * hc * d) }, w_dt, &eval_list, gpa);

        if (mt.delta_rms_match) {
            rt.entry.b_per_hc = try uploadWords(s, loaded.entry.entry_b_t, &.{ @intCast(r), @intCast(hc * d) }, w_dt, &eval_list, gpa);
        } else {
            const b_buf = try gpa.alloc(u16, hc * r * d);
            defer gpa.free(b_buf);
            for (0..hc) |h| {
                for (0..r) |ri| {
                    for (0..d) |di| {
                        b_buf[(h * r + ri) * d + di] = loaded.entry.entry_b_t[ri * (hc * d) + h * d + di];
                    }
                }
            }
            rt.entry.b_per_hc = try uploadWords(s, b_buf, &.{ @intCast(hc), @intCast(r), @intCast(d) }, w_dt, &eval_list, gpa);
        }
    }
    rt.entry.gs_tanh = try gpa.alloc(A, pass_slots);
    @memset(rt.entry.gs_tanh, .{ .ctx = null });
    rt.entry.gm = try gpa.alloc(A, pass_slots);
    @memset(rt.entry.gm, .{ .ctx = null });
    for (0..pass_slots) |ps| {
        rt.entry.gs_tanh[ps] = try uploadF32(s, loaded.entry.gs_tanh[ps], &.{ @intCast(hc), @intCast(d) }, &eval_list, gpa);
        rt.entry.gm[ps] = try uploadF32(s, loaded.entry.gm[ps], &.{ @intCast(hc), @intCast(d) }, &eval_list, gpa);
    }

    // 2. Cross-pass mixers: transpose mix_a_t [hc*D, r] -> [r, hc*D];
    //    keep mix_b_t as [r, hc*D] for v4 `delta_rms_match`, or split to [hc, r, D] for v3 `crossUpMixInto`.
    if (loaded.mixers.len > 0) {
        rt.mixers = try gpa.alloc(CrossMixerGpu, loaded.mixers.len);
        @memset(rt.mixers, .{});
        for (loaded.mixers, rt.mixers) |*src_m, *dst_m| {
            dst_m.layer_id = src_m.layer_id;
            dst_m.rank = @intCast(src_m.rank);
            dst_m.norm_w = try uploadF32(s, src_m.norm, &.{ @intCast(hc), @intCast(d) }, &eval_list, gpa);
            const r: usize = src_m.rank;
            dst_m.a_flat_t = try uploadTransposedA(gpa, s, src_m.mix_a_t, hc * d, r, w_dt, &eval_list);
            if (mt.delta_rms_match) {
                dst_m.b_per_hc = try uploadWords(s, src_m.mix_b_t, &.{ @intCast(r), @intCast(hc * d) }, w_dt, &eval_list, gpa);
            } else {
                const b_buf = try gpa.alloc(u16, hc * r * d);
                defer gpa.free(b_buf);
                for (0..hc) |h| {
                    for (0..r) |ri| {
                        for (0..d) |di| {
                            b_buf[(h * r + ri) * d + di] = src_m.mix_b_t[ri * (hc * d) + h * d + di];
                        }
                    }
                }
                dst_m.b_per_hc = try uploadWords(s, b_buf, &.{ @intCast(hc), @intCast(r), @intCast(d) }, w_dt, &eval_list, gpa);
            }
            dst_m.one_plus_dkappa = try gpa.alloc(A, pass_slots);
            @memset(dst_m.one_plus_dkappa, .{ .ctx = null });
            dst_m.gamma = try gpa.alloc(A, pass_slots);
            @memset(dst_m.gamma, .{ .ctx = null });
            for (0..pass_slots) |ps| {
                dst_m.one_plus_dkappa[ps] = try uploadF32(s, src_m.one_plus_dkappa[ps], &.{ @intCast(hc), @intCast(d) }, &eval_list, gpa);
                dst_m.gamma[ps] = try uploadF32(s, src_m.gamma[ps], &.{ @intCast(hc), @intCast(d) }, &eval_list, gpa);
            }
        }
    }

    // 3. Core + Coda LoRAs.
    if (loaded.core_loras.len > 0) {
        rt.core_loras = try gpa.alloc(LayerLoraGpu, loaded.core_loras.len);
        @memset(rt.core_loras, .{});
        for (loaded.core_loras, rt.core_loras) |*src_l, *dst_l| {
            dst_l.* = try uploadLayerLoras(gpa, s, src_l, w_dt, &eval_list);
        }
    }
    if (loaded.coda_loras.len > 0) {
        rt.coda_loras = try gpa.alloc(LayerLoraGpu, loaded.coda_loras.len);
        @memset(rt.coda_loras, .{});
        for (loaded.coda_loras, rt.coda_loras) |*src_l, *dst_l| {
            dst_l.* = try uploadLayerLoras(gpa, s, src_l, w_dt, &eval_list);
        }
    }

    // Materialize every uploaded tensor in one batch so all buffers are resident before `core.seal()`.
    if (eval_list.items.len > 0) {
        const vec = mlx.mlx_vector_array_new_data(eval_list.items.ptr, eval_list.items.len);
        defer _ = mlx.mlx_vector_array_free(vec);
        try mlx.check(mlx.mlx_eval(vec));
    }

    return rt;
}

/// Resolves and loads the loop adapter for `config`, returning `null` when loop is off (`!spec.isRequested()`
/// or `--loop-depth 1` with no baked override). Refuses invalid adapters or unsupported non-Cooler/TP loads.
pub fn loadForConfig(
    io: std.Io,
    gpa: std.mem.Allocator,
    config: *model_mod.ModelConfig,
    model_dir: []const u8,
    s: S,
) !?*LoopRuntime {
    const spec = config.loop.spec;
    if (!spec.isRequested()) return null;
    if (!mlx.engine.isStream(s)) return error.Qwen4LoopRequiresCooler;
    if ((config.tp.size orelse 1) > 1) return error.Qwen4LoopTpUnsupported;

    const dir_opt = try qwen4_loop.resolveDirForSpec(gpa, io, model_dir, spec);
    const dir = dir_opt orelse return error.LoopMissing;
    defer gpa.free(dir);

    const geom = geometryFromConfig(config);
    var loaded = try qwen4_loop.load(gpa, io, dir, geom);
    defer loaded.deinit();

    if (qwen4_loop.refusal(spec, loaded.meta, config.num_hidden_layers) != null) {
        return error.LoopMalformed;
    }

    const rt = try initFromLoaded(gpa, &loaded, spec, s);
    errdefer {
        rt.deinit();
        gpa.destroy(rt);
    }

    config.loop.active = rt.isActive();
    config.loop.depth = rt.depth;
    config.loop.trained_passes = rt.meta.num_passes;
    config.loop.cd_omega = rt.cd_omega;
    config.loop.cd_ref = rt.cd_ref;
    return rt;
}
