//! Cooler-native GPU runtime for Flash-Next (`qwen4_exp`) looped reasoning:
//! - Load-time upload and one-time host pre-transformation (`entry_a_t` interleaved + transposed to
//!   `[r, 2*hc*D]`, `entry_b_t`/`mix_b_t` split to `[hc, r, D]`, shared-input LoRAs stacked into one
//!   transposed `a_t` per input group so `attn_in` and `ffn_in` each run ONE `loop_ops.loraDown`).
//! - Fused Cooler-native runtime `applyEntry`, `applyCrossMixInto`, and `applyLoopCd`
//!   operating directly on Qwen4's `[B, L, hc * D]` hyper-connection stream (v3 single-pass, v4 2-stage `delta_rms_match`).
//! - Pipeline pre-warming (`warmPipelines`) for `0` late pipelines after `core.seal()`.
const std = @import("std");
const log = @import("../log.zig");
const mlx = @import("../tensor.zig");
const loop_ops = @import("../tensor/loop_ops.zig");
const model_mod = @import("../model.zig");
const qwen4_loop = @import("qwen4_loop.zig");
const qwen4_common = @import("qwen4_common.zig");
const model_weights = @import("../model_weights.zig");
const layer_weights = @import("../layer_weights.zig");
const trunk_mod = @import("../trunk.zig");
const trunk_stq = @import("../trunk_stq.zig");
const linear_mod = @import("../linear.zig");

const A = mlx.mlx_array;
const S = mlx.mlx_stream;
const LayerLoraGpu = qwen4_common.LayerLoraGpu;
const LoraGpuPair = qwen4_common.LoraGpuPair;

pub const WorkspaceEntryGpu = struct {
    norm_s_w: A = .{ .ctx = null }, // F32 [hc, D]
    norm_a_w: A = .{ .ctx = null }, // F32 [hc, D]
    a_flat_t: A = .{ .ctx = null }, // W_DT [r_entry, 2 * hc * D] (interleaved per stream: [ns_0, na_0, ...])
    b_per_hc: A = .{ .ctx = null }, // W_DT [hc, r_entry, D] (grouped per stream for fused v3 & v4 entryUpMix)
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
    b_per_hc: A = .{ .ctx = null }, // W_DT [hc, r_mix, D] (grouped per stream for fused v3 & v4 crossUpMixIntoWith)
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
    entry: WorkspaceEntryGpu = .{},
    mixers: []CrossMixerGpu = &.{},
    /// Flat `[pass_slots * core_len]` core LoRAs.
    core_loras: []LayerLoraGpu = &.{},
    /// Flat `[coda_lora_layers]` coda LoRAs.
    coda_loras: []LayerLoraGpu = &.{},
    /// Verified calibrated folded trunk (`folded_trunk.safetensors`): when non-null, adapted
    /// visits swap the folded slice into the layer and run with `LayerLoraGpu == null`
    /// (zero `loraDown`/`loraUp` dispatches on every adapted projection). Arrays are owned
    /// by the trunk's weight vec; the slices only borrow them.
    folded_active: bool = false,
    folded_rate_n: u32 = 0,
    folded_digest: u64 = 0,
    folded_resident_bytes: u64 = 0,
    /// Flat `[pass_slots * core_len]` core folded slots; null entries run live LoRA.
    core_folded: []?qwen4_common.FoldedSlot = &.{},
    /// Flat `[coda_lora_layers]` coda folded slots; null entries run live LoRA.
    coda_folded: []?qwen4_common.FoldedSlot = &.{},

    pub fn deinit(self: *LoopRuntime) void {
        self.entry.deinit(self.gpa);
        for (self.mixers) |*m| m.deinit(self.gpa);
        if (self.mixers.len > 0) self.gpa.free(self.mixers);
        for (self.core_loras) |*l| l.deinit();
        if (self.core_loras.len > 0) self.gpa.free(self.core_loras);
        for (self.coda_loras) |*l| l.deinit();
        if (self.coda_loras.len > 0) self.gpa.free(self.coda_loras);
        if (self.core_folded.len > 0) self.gpa.free(self.core_folded);
        if (self.coda_folded.len > 0) self.gpa.free(self.coda_folded);
        self.* = undefined;
    }

    fn appendLayerLora(vec: mlx.mlx_vector_array, l: *const LayerLoraGpu) void {
        inline for (.{ l.gdn_in_a_t, l.attn_in_a_t, l.moe_in_a_t }) |arr| {
            if (arr.ctx != null) _ = mlx.mlx_vector_array_append_value(vec, arr);
        }
        inline for (.{
            l.gdn_qkv,     l.gdn_z,     l.gdn_a,       l.gdn_b,  l.gdn_out,
            l.attn_q,      l.attn_k,    l.attn_v,      l.attn_o, l.moe_gate,
            l.shared_gate, l.shared_up, l.shared_down,
        }) |pair| {
            if (pair.a_t.ctx != null) _ = mlx.mlx_vector_array_append_value(vec, pair.a_t);
            if (pair.b.ctx != null) _ = mlx.mlx_vector_array_append_value(vec, pair.b);
        }
    }

    /// Appends every resident GPU weight array owned by this loop runtime into `vec` for Cooler slab ownership.
    pub fn appendWeights(self: *const LoopRuntime, vec: mlx.mlx_vector_array) void {
        inline for (.{ self.entry.norm_s_w, self.entry.norm_a_w, self.entry.a_flat_t, self.entry.b_per_hc }) |arr| {
            if (arr.ctx != null) _ = mlx.mlx_vector_array_append_value(vec, arr);
        }
        for (self.entry.gs_tanh) |arr| if (arr.ctx != null) {
            _ = mlx.mlx_vector_array_append_value(vec, arr);
        };
        for (self.entry.gm) |arr| if (arr.ctx != null) {
            _ = mlx.mlx_vector_array_append_value(vec, arr);
        };
        for (self.mixers) |*m| {
            inline for (.{ m.norm_w, m.a_flat_t, m.b_per_hc }) |arr| {
                if (arr.ctx != null) _ = mlx.mlx_vector_array_append_value(vec, arr);
            }
            for (m.one_plus_dkappa) |arr| if (arr.ctx != null) {
                _ = mlx.mlx_vector_array_append_value(vec, arr);
            };
            for (m.gamma) |arr| if (arr.ctx != null) {
                _ = mlx.mlx_vector_array_append_value(vec, arr);
            };
        }
        for (self.core_loras) |*l| appendLayerLora(vec, l);
        for (self.coda_loras) |*l| appendLayerLora(vec, l);
        const appendSlice = struct {
            fn f(v: mlx.mlx_vector_array, sl: *const qwen4_common.FoldedSlice) void {
                inline for (.{ &sl.qkv_w, &sl.qkv_s, &sl.qkv_b, &sl.z_w, &sl.z_s, &sl.z_b, &sl.a_w, &sl.a_s, &sl.a_b, &sl.b_w, &sl.b_s, &sl.b_b, &sl.ab_w, &sl.ab_s, &sl.ab_b, &sl.out_w, &sl.out_s, &sl.out_b, &sl.q_w, &sl.q_s, &sl.q_b, &sl.k_w, &sl.k_s, &sl.k_b, &sl.v_w, &sl.v_s, &sl.v_b, &sl.o_w, &sl.o_s, &sl.o_b, &sl.router_w, &sl.router_s, &sl.router_b, &sl.shared_gate_w, &sl.shared_gate_s, &sl.shared_gate_b, &sl.shared_up_w, &sl.shared_up_s, &sl.shared_up_b, &sl.shared_down_w, &sl.shared_down_s, &sl.shared_down_b }) |arr| {
                    if (arr.*.ctx != null) _ = mlx.mlx_vector_array_append_value(v, arr.*);
                }
                inline for (.{ sl.qkvz_stack, sl.qkv_stack, sl.shared_gate_up_stack }) |st_opt| {
                    if (st_opt) |st| {
                        inline for (.{ st.p.trellis, st.p.suh, st.p.svh }) |arr| {
                            if (arr.ctx != null) _ = mlx.mlx_vector_array_append_value(v, arr);
                        }
                    }
                }
            }
        }.f;
        for (self.core_folded) |opt| if (opt) |*sl| appendSlice(vec, &sl.folded);
        for (self.coda_folded) |opt| if (opt) |*sl| appendSlice(vec, &sl.folded);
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
        const idx = slot * cl + (lid - self.meta.core_start);
        // Folded trunk covers this pass+layer: zero live LoRA (no loraDown/loraUp at all).
        if (self.folded_active and idx < self.core_folded.len and self.core_folded[idx] != null) return null;
        if (idx >= self.core_loras.len) return null;
        return &self.core_loras[idx];
    }

    /// True when the folded trunk is swapped into (`pass`, `lid`) on this visit.
    pub fn coreFoldedAt(self: *const LoopRuntime, pass: usize, lid: usize) bool {
        if (!self.folded_active or pass == 0 or lid < self.meta.core_start or lid >= self.meta.core_end) return false;
        const slot = self.meta.passSlot(pass);
        const cl: usize = self.meta.coreLen();
        const idx = slot * cl + (lid - self.meta.core_start);
        return idx < self.core_folded.len and self.core_folded[idx] != null;
    }

    pub fn codaLoraAt(self: *const LoopRuntime, lid: usize) ?*const LayerLoraGpu {
        if (lid < self.meta.core_end) return null;
        const off = lid - self.meta.core_end;
        if (self.folded_active and off < self.coda_folded.len and self.coda_folded[off] != null) return null;
        if (off >= self.coda_loras.len) return null;
        return &self.coda_loras[off];
    }

    /// True when the folded trunk is swapped into coda layer `lid`.
    pub fn codaFoldedAt(self: *const LoopRuntime, lid: usize) bool {
        if (!self.folded_active or lid < self.meta.core_end) return false;
        const off = lid - self.meta.core_end;
        return off < self.coda_folded.len and self.coda_folded[off] != null;
    }

    /// Binds the folded (or stock, when `folded == false`) slice of layer `lid` into `lw`
    /// for one adapted visit. No-op when the folded trunk is inactive or the slot is null.
    pub fn applyFoldedVisit(self: *const LoopRuntime, lw: *trunk_mod.MoeLayerWeights, lid: usize, pass: usize, folded: bool) void {
        if (!self.folded_active) return;
        if (pass >= 1 and lid >= self.meta.core_start and lid < self.meta.core_end) {
            const slot = self.meta.passSlot(pass);
            const cl: usize = self.meta.coreLen();
            const idx = slot * cl + (lid - self.meta.core_start);
            if (idx < self.core_folded.len) if (self.core_folded[idx]) |*sl| {
                (if (folded) &sl.folded else &sl.stock).applyTo(lw);
            };
            return;
        }
        if (pass == 0 and lid >= self.meta.core_end) {
            const off = lid - self.meta.core_end;
            if (off < self.coda_folded.len) if (self.coda_folded[off]) |*sl| {
                (if (folded) &sl.folded else &sl.stock).applyTo(lw);
            };
        }
    }

    pub fn mixerAt(self: *const LoopRuntime, lid: usize) ?*const CrossMixerGpu {
        const idx = self.meta.mixerIndexOf(@intCast(lid)) orelse return null;
        return &self.mixers[idx];
    }

    /// Fused `FourStreamWorkspaceEntry` on Qwen4 `[B, L, hc * D]` streams (`pass >= 1`).
    /// Zero `mlx_tile` broadcast copies, zero RMS recomputation, fused v3 and v4 `delta_rms_match`.
    pub fn applyEntry(self: *const LoopRuntime, s: S, anchor_bhc: A, prev_bhc: A, pass: usize) !A {
        var out = mlx.mlx_array_new();
        errdefer if (out.ctx != null) {
            _ = mlx.mlx_array_free(out);
        };
        try mlx.check(mlx.mlx_array_set(&out, prev_bhc));
        try self.applyEntryIntoPrev(s, anchor_bhc, &out, pass);
        return out;
    }

    /// Direct-destination `FourStreamWorkspaceEntry` overwriting `prev_bhc.*` in place via
    /// `loop_ops.entryUpMixInto` when `prev_bhc.*` is sole-owned on Cooler (0 B output allocation),
    /// falling back transparently to `loop_ops.entryUpMix` when shared or on legacy MLX.
    pub fn applyEntryIntoPrev(self: *const LoopRuntime, s: S, anchor_bhc: A, prev_bhc: *A, pass: usize) !void {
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

        // Transfer sole ownership into 3D view so `entryUpMixInto` can write in-place (0 B allocation).
        var prev3 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(prev3);
        var prev_live = prev_bhc.*;
        prev_bhc.* = .{ .ctx = null };
        errdefer if (prev_live.ctx != null) {
            _ = mlx.mlx_array_free(prev_live);
        };
        try mlx.check(mlx.mlx_reshape(&prev3, prev_live, &[_]c_int{ rows, hc, d }, 3, s));
        _ = mlx.mlx_array_free(prev_live);
        prev_live = .{ .ctx = null };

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

        // Zero-copy [rows, 1, R] broadcast view: both v3 and v4 fused Metal kernels broadcast mid_hc == 1
        // across all hc streams with zero `mlx_tile` copy dispatch.
        var mid1 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(mid1);
        try mlx.check(mlx.mlx_reshape(&mid1, mid2, &[_]c_int{ rows, 1, self.entry.rank }, 3, s));

        const entry_bufs: loop_ops.EntryBuffers = .{
            .gs = self.entry.gs_tanh[p_slot],
            .gm = self.entry.gm[p_slot],
            .a_t = self.entry.a_flat_t,
            .b = self.entry.b_per_hc,
            .norm_s_w = self.entry.norm_s_w,
            .norm_a_w = self.entry.norm_a_w,
            .s_hat_mode = self.s_hat_mode,
            .gs_is_tanh = true,
            .delta_rms_match = self.meta.delta_rms_match,
            .eps = 1e-6,
        };
        if (try loop_ops.entryUpMixInto(s, prev3, anchor3, prev3, nc.stats, mid1, entry_bufs)) {
            var out_bhc = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(out_bhc);
            try mlx.check(mlx.mlx_reshape(&out_bhc, prev3, &[_]c_int{ b_dim, l_dim, hc * d }, 3, s));
            prev_bhc.* = out_bhc;
            return;
        }

        const out3 = try loop_ops.entryUpMix(s, anchor3, prev3, nc.stats, mid1, entry_bufs);
        defer _ = mlx.mlx_array_free(out3);

        var out_bhc = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out_bhc);
        try mlx.check(mlx.mlx_reshape(&out_bhc, out3, &[_]c_int{ b_dim, l_dim, hc * d }, 3, s));
        prev_bhc.* = out_bhc;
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

        // Transfer sole ownership into 3D view so `crossUpMixIntoWith` can write in-place (0 B allocation).
        var h3 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(h3);
        var h_live = h_cur_bhc.*;
        h_cur_bhc.* = .{ .ctx = null };
        errdefer if (h_live.ctx != null) {
            _ = mlx.mlx_array_free(h_live);
        };
        try mlx.check(mlx.mlx_reshape(&h3, h_live, &[_]c_int{ rows, hc, d }, 3, s));
        _ = mlx.mlx_array_free(h_live);
        h_live = .{ .ctx = null };

        var mid1 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(mid1);
        try mlx.check(mlx.mlx_reshape(&mid1, mid2, &[_]c_int{ rows, 1, mixer.rank }, 3, s));

        const out3 = try loop_ops.crossUpMixIntoWith(
            s,
            h3,
            mid1,
            mixer.b_per_hc,
            mixer.one_plus_dkappa[p_slot],
            mixer.gamma[p_slot],
            .{ .delta_rms_match = self.meta.delta_rms_match, .eps = 1e-6 },
        );
        defer _ = mlx.mlx_array_free(out3);

        var out_bhc = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out_bhc);
        try mlx.check(mlx.mlx_reshape(&out_bhc, out3, &[_]c_int{ b_dim, l_dim, hc * d }, 3, s));
        h_cur_bhc.* = out_bhc;
    }

    /// LoopCD-Hidden on `[B, L, hc * D]` streams honoring `cd_rms_mode` (`.global` / `.per_stream`) and
    /// per-row `thinking_mask`. Short-circuits with 0 dispatches when `cd_omega == 0` or `thinking_mask == 0`.
    pub fn applyLoopCd(self: *const LoopRuntime, s: S, final_bhc: A, ref_bhc: A, thinking_mask: u32) !A {
        var out = mlx.mlx_array_new();
        errdefer if (out.ctx != null) {
            _ = mlx.mlx_array_free(out);
        };
        try mlx.check(mlx.mlx_array_set(&out, final_bhc));
        try self.applyLoopCdInto(s, &out, ref_bhc, thinking_mask);
        return out;
    }

    /// Direct-destination LoopCD-Hidden overwriting `final_bhc.*` in place via `loop_ops.loopCdHiddenModeInto`
    /// when `final_bhc.*` is sole-owned on Cooler (0 B output allocation for both `.per_stream` and `.global`
    /// RMS modes), falling back transparently to `loop_ops.loopCdHiddenMode` when shared or on legacy MLX.
    pub fn applyLoopCdInto(self: *const LoopRuntime, s: S, final_bhc: *A, ref_bhc: A, thinking_mask: u32) !void {
        if (self.cd_omega == 0.0 or thinking_mask == 0) return;
        const sh = mlx.getShape(final_bhc.*);
        if (sh.len != 3) return error.TensorShape;
        const b_dim = sh[0];
        const l_dim = sh[1];
        const hc: c_int = @intCast(self.meta.hc_count);
        const d: c_int = @intCast(self.meta.hidden_size);
        const rows = b_dim * l_dim;
        // Pre-folding `.global` into `[rows, 1, hc * d]` lets `.per_stream` skip its internal reshape
        // view so sole-owned `f3` keeps `refs == 1` and writes 0-B in place for both RMS modes.
        const s_dim: c_int = if (self.cd_rms_mode == .per_stream) hc else 1;
        const w_dim: c_int = if (self.cd_rms_mode == .per_stream) d else hc * d;

        var f3 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(f3);
        var f_live = final_bhc.*;
        final_bhc.* = .{ .ctx = null };
        errdefer if (f_live.ctx != null) {
            _ = mlx.mlx_array_free(f_live);
        };
        try mlx.check(mlx.mlx_reshape(&f3, f_live, &[_]c_int{ rows, s_dim, w_dim }, 3, s));
        _ = mlx.mlx_array_free(f_live);
        f_live = .{ .ctx = null };

        var r3 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(r3);
        try mlx.check(mlx.mlx_reshape(&r3, ref_bhc, &[_]c_int{ rows, s_dim, w_dim }, 3, s));

        if (try loop_ops.loopCdHiddenModeInto(s, f3, f3, r3, self.cd_omega, thinking_mask, .per_stream, 1e-6)) {
            var out_bhc = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(out_bhc);
            try mlx.check(mlx.mlx_reshape(&out_bhc, f3, &[_]c_int{ b_dim, l_dim, hc * d }, 3, s));
            final_bhc.* = out_bhc;
            return;
        }

        const out3 = try loop_ops.loopCdHiddenMode(s, f3, r3, self.cd_omega, thinking_mask, .per_stream, 1e-6);
        defer _ = mlx.mlx_array_free(out3);

        var out_bhc = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out_bhc);
        try mlx.check(mlx.mlx_reshape(&out_bhc, out3, &[_]c_int{ b_dim, l_dim, hc * d }, 3, s));
        final_bhc.* = out_bhc;
    }

    /// Pre-warms every loop PSO (decode, wide prefill, entry, cross-mix, LoRA, LoopCD, plus adapter `w_dtype`
    /// when `w_dtype != act_dtype`, e.g. F16 adapter on BF16 model) for `0` late pipelines after `core.seal()`.
    pub fn warmPipelines(self: *const LoopRuntime, s: S, act_dtype: mlx.mlx_dtype) !void {
        try loop_ops.warmLoopPipelines(s, act_dtype);
        // Folded trunk: no live LoRA dispatches ever run, so the cross-dtype LoRA PSOs
        // (and the f32-router LoRA-up warm) would be pure cold-load waste — skip them.
        // Entry/mixer/LoopCD PSOs above still warm (those paths stay live under --loop).
        if (self.folded_active) return;
        if (self.w_dtype != act_dtype and self.w_dtype != .float32) {
            try warmCrossDtypeLoopPsos(s, act_dtype, self.w_dtype);
        }
        // Also warm f32 base + w_dtype B -> f32 out (for f32 router logits when `mlp.gate.lora_proj` is active).
        if (act_dtype != .float32) {
            try warmF32BaseLoraUp(s, self.w_dtype);
        }
    }
};

pub fn warmCrossDtypeLoopPsos(s: S, act_dt: mlx.mlx_dtype, w_dt: mlx.mlx_dtype) !void {
    const l_one: c_int = 1;
    const l_dec: c_int = 2;
    const l_pf: c_int = @intCast(loop_ops.joined_rows_cap + 4);
    const hc: c_int = 2;
    const d: c_int = 16;
    const r: c_int = 4;
    var buf_x: [(loop_ops.joined_rows_cap + 4) * 2 * 16]f32 = @splat(0.25);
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

    const x1 = try mk(s, buf_x[0 .. 1 * 2 * 16], &.{ l_one, hc, d }, act_dt);
    defer _ = mlx.mlx_array_free(x1);
    const xd = try mk(s, buf_x[0 .. 2 * 2 * 16], &.{ l_dec, hc, d }, act_dt);
    defer _ = mlx.mlx_array_free(xd);
    const xp = try mk(s, &buf_x, &.{ l_pf, hc, d }, act_dt);
    defer _ = mlx.mlx_array_free(xp);
    const x1_2 = try mk(s, buf_x[0..16], &.{ 1, d }, act_dt);
    defer _ = mlx.mlx_array_free(x1_2);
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

    for ([_]A{ x1, xd, xp }) |xs| {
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
        const e_out = try loop_ops.entryUpMix(s, xs, xs, nc.stats, mid1, .{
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
        const e_rms = try loop_ops.entryUpMix(s, xs, xs, nc.stats, mid1, .{
            .gs = g_f32,
            .gm = g_f32,
            .a_t = ea,
            .b = eb,
            .norm_s_w = w_f32,
            .norm_a_w = w_f32,
            .s_hat_mode = .mul_ref_rms,
            .gs_is_tanh = true,
            .delta_rms_match = true,
        });
        _ = mlx.mlx_array_free(e_rms);

        const u = try loop_ops.rmsNormOnePlus(s, xs, w_f32, w_dt, 1e-6, g_f32);
        defer _ = mlx.mlx_array_free(u);
        const c_out = try loop_ops.crossUpMix(s, xs, mid1, eb, g_f32, g_f32);
        _ = mlx.mlx_array_free(c_out);
        const c_rms = try loop_ops.crossUpMixWith(s, xs, mid1, eb, g_f32, g_f32, .{ .delta_rms_match = true });
        _ = mlx.mlx_array_free(c_rms);
    }
    for ([_]A{ x1_2, xd2, xp2 }) |x2| {
        const y = try loop_ops.loraAdd(s, x2, x2, .{ .a_t = la, .b = lb, .scale = 1.0, .round = .sushi });
        _ = mlx.mlx_array_free(y);
    }
    // Fused shared-expert gate+up LoRA + SwiGLU (`sushi_loop_lora_pair_swiglu`) for cross-dtype `(act_dt, w_dt)`.
    {
        const mid2 = try loop_ops.loraDown(s, xd2, la);
        defer _ = mlx.mlx_array_free(mid2);
        const sw = try loop_ops.loraUpPairSwiglu(s, xd2, xd2, mid2, mid2, lb, lb, 1.0, 1.0, .sushi, .sushi, 0.0, act_dt);
        _ = mlx.mlx_array_free(sw);
    }
    // Counted split-K loraDown (`sushi_loop_lora_down_splitk`, K >= 1024, L <= joined_rows_cap)
    // for `(act_dt, w_dt)` (core/coda LoRAs) and `(w_dt, w_dt)` (`applyEntry` / `applyCrossMixInto`).
    {
        var x_act_1k = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x_act_1k);
        try mlx.check(mlx.mlx_zeros(&x_act_1k, &[_]c_int{ 1, 1024 }, 2, act_dt, s));
        var x_w_1k = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x_w_1k);
        try mlx.check(mlx.mlx_zeros(&x_w_1k, &[_]c_int{ 1, 1024 }, 2, w_dt, s));
        var a_1k = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(a_1k);
        try mlx.check(mlx.mlx_zeros(&a_1k, &[_]c_int{ r, 1024 }, 2, w_dt, s));
        const d_act = try loop_ops.loraDown(s, x_act_1k, a_1k);
        _ = mlx.mlx_array_free(d_act);
        const d_w = try loop_ops.loraDown(s, x_w_1k, a_1k);
        _ = mlx.mlx_array_free(d_w);
    }
}

fn warmF32BaseLoraUp(s: S, w_dt: mlx.mlx_dtype) !void {
    var buf_base: [2 * 16]f32 = @splat(0.1);
    var buf_mid: [2 * 4]f32 = @splat(0.1);
    var buf_b: [4 * 16]f32 = @splat(0.05);
    const base = blk: {
        const host = mlx.engine.enter(s);
        defer host.end();
        break :blk try mlx.newData(&buf_base, &.{ 2, 16 }, .float32);
    };
    defer _ = mlx.mlx_array_free(base);
    const mid = blk: {
        const host = mlx.engine.enter(s);
        defer host.end();
        break :blk try mlx.newData(&buf_mid, &.{ 2, 4 }, .float32);
    };
    defer _ = mlx.mlx_array_free(mid);
    const b_f32 = blk: {
        const host = mlx.engine.enter(s);
        defer host.end();
        break :blk try mlx.newData(&buf_b, &.{ 4, 16 }, .float32);
    };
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
    return initFromLoadedFolded(gpa, loaded, spec, s, false);
}

pub fn initFromLoadedFolded(
    gpa: std.mem.Allocator,
    loaded: *const qwen4_loop.Loaded,
    spec: qwen4_loop.LoopSpec,
    s: S,
    folded_active: bool,
) !*LoopRuntime {
    const owned_wide = mlx.engine.widePhase();
    defer owned_wide.end();

    const mt = loaded.meta;
    const eff_depth: u32 = mt.effectiveDepth(spec);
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
        .digest = mt.runtimeDigest(spec),
        .resident_bytes = loaded.residentBytes() - iterableLoraBytes(loaded, folded_active),
    };
    errdefer rt.deinit();

    var eval_list = std.ArrayList(A).empty;
    defer eval_list.deinit(gpa);

    const hc: usize = mt.hc_count;
    const d: usize = mt.hidden_size;
    const pass_slots: usize = mt.num_passes - 1;

    // 1. Workspace entry: reorder entry_a_t [2*hc*D, r] -> interleaved transposed [r, 2*hc*D];
    //    split entry_b_t [r, hc*D] -> [hc, r, D] for fused v3 & v4 `entryUpMix`.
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
    rt.entry.gs_tanh = try gpa.alloc(A, pass_slots);
    @memset(rt.entry.gs_tanh, .{ .ctx = null });
    rt.entry.gm = try gpa.alloc(A, pass_slots);
    @memset(rt.entry.gm, .{ .ctx = null });
    for (0..pass_slots) |ps| {
        rt.entry.gs_tanh[ps] = try uploadF32(s, loaded.entry.gs_tanh[ps], &.{ @intCast(hc), @intCast(d) }, &eval_list, gpa);
        rt.entry.gm[ps] = try uploadF32(s, loaded.entry.gm[ps], &.{ @intCast(hc), @intCast(d) }, &eval_list, gpa);
    }

    // 2. Cross-pass mixers: transpose mix_a_t [hc*D, r] -> [r, hc*D];
    //    split mix_b_t [r, hc*D] -> [hc, r, D] for fused v3 & v4 `crossUpMixIntoWith`.
    if (loaded.mixers.len > 0) {
        rt.mixers = try gpa.alloc(CrossMixerGpu, loaded.mixers.len);
        @memset(rt.mixers, .{});
        for (loaded.mixers, rt.mixers) |*src_m, *dst_m| {
            dst_m.layer_id = src_m.layer_id;
            dst_m.rank = @intCast(src_m.rank);
            dst_m.norm_w = try uploadF32(s, src_m.norm, &.{ @intCast(hc), @intCast(d) }, &eval_list, gpa);
            const r: usize = src_m.rank;
            dst_m.a_flat_t = try uploadTransposedA(gpa, s, src_m.mix_a_t, hc * d, r, w_dt, &eval_list);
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

    rt.folded_active = folded_active;
    // 3. Core + Coda LoRAs (skipped entirely when the folded trunk covers every adapted
    //    pass+layer: zero GPU LoRA uploads, zero loraDown/loraUp dispatches).
    if (!folded_active and loaded.core_loras.len > 0) {
        rt.core_loras = try gpa.alloc(LayerLoraGpu, loaded.core_loras.len);
        @memset(rt.core_loras, .{});
        for (loaded.core_loras, rt.core_loras) |*src_l, *dst_l| {
            dst_l.* = try uploadLayerLoras(gpa, s, src_l, w_dt, &eval_list);
        }
    }
    if (!folded_active and loaded.coda_loras.len > 0) {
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
    return loadForConfigLayers(io, gpa, config, model_dir, s, null, null);
}

/// `loadForConfig` with the trunk's bound layers + owned-weight list: when a verified
/// `folded_trunk.safetensors` is present (and `SUSHI_LOOP_LIVE` is unset), every adapted
/// pass swaps folded banks in and live LoRA uploads are skipped entirely (zero tax).
/// `layers == null` (tests/probes without a trunk) or any folded mismatch falls back to
/// live LoRA cleanly.
pub fn loadForConfigLayers(
    io: std.Io,
    gpa: std.mem.Allocator,
    config: *model_mod.ModelConfig,
    model_dir: []const u8,
    s: S,
    layers_opt: ?[]trunk_mod.MoeLayerWeights,
    owned_opt: ?*std.ArrayList(A),
) !?*LoopRuntime {
    const spec = config.loop.spec;
    if (qwen4_loop.refusal(spec, null, config.num_hidden_layers)) |why| {
        log.err("[qwen4] {s}\n", .{why});
        return error.LoopRefused;
    }
    if (!spec.isRequested()) return null;
    const tp_active = blk_tp: {
        const rs = @import("../tp/slice_plan.zig").resolveRankSize(config.tp.rank, config.tp.size, config.tp.ibv_devices) catch
            break :blk_tp (config.tp.size orelse 1) > 1 or config.tp.ibv_devices != null;
        break :blk_tp rs.size > 1 or config.tp.ibv_devices != null;
    };
    if (tp_active) return error.Qwen4LoopTpUnsupported;

    const dir_opt = qwen4_loop.resolveDirForSpec(gpa, io, model_dir, spec) catch |e| {
        log.err("[qwen4] --loop: {s}\n", .{qwen4_loop.describe(e)});
        return e;
    };
    const dir = dir_opt orelse {
        log.err("[qwen4] --loop requested but no loop adapter found under {s}/{s}\n", .{ model_dir, qwen4_loop.baked_subdir });
        return error.LoopMissing;
    };
    defer gpa.free(dir);

    const meta = qwen4_loop.readMetaFromDir(gpa, io, dir) catch |e| {
        log.err("[qwen4] --loop ({s}): {s}\n", .{ dir, qwen4_loop.describe(e) });
        return e;
    };
    if (qwen4_loop.refusal(spec, meta, config.num_hidden_layers)) |why| {
        log.err("[qwen4] {s}\n", .{why});
        return error.LoopRefused;
    }

    const geom = geometryFromConfig(config);
    var loaded = qwen4_loop.load(gpa, io, dir, geom) catch |e| {
        log.err("[qwen4] --loop ({s}): {s}\n", .{ dir, qwen4_loop.describe(e) });
        return e;
    };
    defer loaded.deinit();

    if (qwen4_loop.refusal(spec, loaded.meta, config.num_hidden_layers)) |why| {
        log.err("[qwen4] {s}\n", .{why});
        return error.LoopRefused;
    }

    const eff_depth: u32 = loaded.meta.effectiveDepth(spec);
    const w_tag: u8 = switch (loaded.meta.dtype) {
        .bfloat16 => 1,
        .float16 => 2,
    };
    if (eff_depth < 2) {
        config.loop.active = false;
        config.loop.planned_active = false;
        config.loop.probed = true;
        config.loop.depth = 1;
        config.loop.trained_passes = loaded.meta.num_passes;
        config.loop.core_start = loaded.meta.core_start;
        config.loop.core_end = loaded.meta.core_end;
        config.loop.resident_bytes = 0;
        config.loop.digest = loaded.meta.runtimeDigest(spec);
        config.loop.delta_rms_match = loaded.meta.delta_rms_match;
        config.loop.w_dtype_tag = w_tag;
        config.loop.cd_omega = 0;
        config.loop.cd_ref = loaded.meta.effectiveCdRef(spec);
        return null;
    }

    // Folded trunk first: verify header + base-trunk SHA BEFORE uploading anything so an
    // absent or mismatched `folded_trunk.safetensors` never wastes a GPU upload or emits a
    // spurious warning on standard live-LoRA loads.
    var rt = blk_rt: {
        if (layers_opt) |layers| {
            if (owned_opt) |owned| {
                if (qwen4_loop.liveOverrideOn()) {
                    log.info("[qwen4] loop: SUSHI_LOOP_LIVE=1 set, bypassing folded_trunk.safetensors (live LoRA)\n", .{});
                } else if (!tp_active) {
                    var rctx: RepCtx = .{ .layers = layers };
                    const projs = try qwen4_loop.foldedProjList(gpa, loaded.meta, geom, RepCtx.rep, @ptrCast(&rctx));
                    defer gpa.free(projs);
                    switch (qwen4_loop.inspectFoldedTrunk(gpa, io, dir, model_dir, loaded.meta, geom, projs)) {
                        .absent, .skipped_live_env => {},
                        .mismatch => |why| {
                            log.warn("[qwen4] loop: folded_trunk.safetensors unusable ({s}); falling back to live LoRA\n", .{why});
                        },
                        .verified => |fmeta| {
                            const probe_rt = try initFromLoadedFolded(gpa, &loaded, spec, s, true);
                            errdefer {
                                probe_rt.deinit();
                                gpa.destroy(probe_rt);
                            }
                            if (loadFoldedSlotsVerified(gpa, io, probe_rt, layers, config, dir, s, owned, projs, fmeta)) |_| {
                                probe_rt.resident_bytes += fmeta.resident_bytes;
                                probe_rt.digest = loaded.meta.runtimeDigestWithFolded(spec, fmeta.digest());
                                const mb: f64 = @as(f64, @floatFromInt(probe_rt.folded_resident_bytes)) / (1024.0 * 1024.0);
                                log.info("[qwen4] loop: folded_trunk.safetensors active (spec1-w15 rate_n={d}, {d}..{d} core + {d} coda layers, {d:.1} MB folded, zero live LoRA tax)\n", .{ fmeta.rate_n, fmeta.core_start, fmeta.core_end, fmeta.coda_layers, mb });
                                break :blk_rt probe_rt;
                            } else |err| {
                                log.warn("[qwen4] loop: folded_trunk.safetensors load failed ({s}); falling back to live LoRA\n", .{@errorName(err)});
                                probe_rt.deinit();
                                gpa.destroy(probe_rt);
                            }
                        },
                    }
                }
            }
        }
        break :blk_rt try initFromLoaded(gpa, &loaded, spec, s);
    };
    errdefer {
        rt.deinit();
        gpa.destroy(rt);
    }

    config.loop.active = rt.isActive();
    config.loop.planned_active = rt.isActive();
    config.loop.probed = true;
    config.loop.depth = rt.depth;
    config.loop.trained_passes = rt.meta.num_passes;
    config.loop.core_start = rt.meta.core_start;
    config.loop.core_end = rt.meta.core_end;
    config.loop.resident_bytes = if (rt.isActive()) rt.resident_bytes else 0;
    config.loop.digest = rt.digest;
    config.loop.delta_rms_match = rt.meta.delta_rms_match;
    config.loop.w_dtype_tag = w_tag;
    config.loop.cd_omega = rt.cd_omega;
    config.loop.cd_ref = rt.cd_ref;
    config.loop.folded_rate_n = rt.folded_rate_n;
    return rt;
}

// ── folded trunk loading / binding (zero adapter tax) ───────────────────────

fn repOfLinear(lin: *const linear_mod.Linear) ?qwen4_loop.FoldedRep {
    return switch (lin.*) {
        .trellis => .stq,
        .affine => .affine8,
        .dense => .bf16,
        .absent, .fp8_block => null,
    };
}

/// Rep of one adapted target's live `Linear` on layer `lid` of `layers` (null when unbound).
pub fn repOfTarget(layers: []const trunk_mod.MoeLayerWeights, lid: usize, tgt: qwen4_loop.Target) ?qwen4_loop.FoldedRep {
    if (lid >= layers.len) return null;
    const lw = &layers[lid];
    switch (tgt) {
        .gdn_qkv => if (lw.attn == .linear) return repOfLinear(&lw.attn.linear.qkv),
        .gdn_z => if (lw.attn == .linear) return repOfLinear(&lw.attn.linear.z),
        .gdn_a => if (lw.attn == .linear) return repOfLinear(&lw.attn.linear.a),
        .gdn_b => if (lw.attn == .linear) return repOfLinear(&lw.attn.linear.b),
        .gdn_out => if (lw.attn == .linear) return repOfLinear(&lw.attn.linear.out),
        .attn_q => if (lw.attn == .full) return repOfLinear(&lw.attn.full.q),
        .attn_k => if (lw.attn == .full) return repOfLinear(&lw.attn.full.k),
        .attn_v => if (lw.attn == .full) return repOfLinear(&lw.attn.full.v),
        .attn_o => if (lw.attn == .full) return repOfLinear(&lw.attn.full.o),
        .moe_gate => if (lw.mlp == .moe) return repOfLinear(&lw.mlp.moe.router),
        .shared_gate => if (lw.mlp == .moe) return repOfLinear(&lw.mlp.moe.shared_gate),
        .shared_up => if (lw.mlp == .moe) return repOfLinear(&lw.mlp.moe.shared_up),
        .shared_down => if (lw.mlp == .moe) return repOfLinear(&lw.mlp.moe.shared_down),
    }
    return null;
}

const RepCtx = struct {
    layers: []const trunk_mod.MoeLayerWeights,
    fn rep(ctx: *anyopaque, lid: u32, tgt: qwen4_loop.Target) ?qwen4_loop.FoldedRep {
        const self: *const RepCtx = @ptrCast(@alignCast(ctx));
        return repOfTarget(self.layers, lid, tgt);
    }
};

fn putTriple(dst_w: *A, dst_s: *A, dst_b: *A, dst_lin: *linear_mod.Linear, config: *const model_mod.ModelConfig, w: A, sc: A, bi: A) !void {
    dst_w.* = w;
    dst_s.* = sc;
    dst_b.* = bi;
    dst_lin.* = try linear_mod.Linear.bind(config, w, sc, bi);
}

fn loadFoldedTriple(
    weights: *const model_weights.Weights,
    base: []const u8,
    rep: qwen4_loop.FoldedRep,
    config: *const model_mod.ModelConfig,
    owned: *std.ArrayList(A),
    gpa: std.mem.Allocator,
    s: S,
    dst_w: *A,
    dst_s: *A,
    dst_b: *A,
    dst_lin: *linear_mod.Linear,
    bytes_out: *u64,
) !void {
    var nb: [3][320]u8 = undefined;
    switch (rep) {
        .stq => {
            const tname = std.fmt.bufPrint(&nb[0], "{s}.trellis", .{base}) catch return error.NameTooLong;
            const triple = try trunk_stq.load(weights, base, config.trunk_quant, owned, gpa, s) orelse {
                log.err("[qwen4] folded_trunk: missing STQ bank {s}\n", .{tname});
                return error.MissingWeight;
            };
            bytes_out.* += @as(u64, @intCast(
                mlx.mlx_array_size(triple.w) * mlx.mlx_array_itemsize(triple.w) +
                    mlx.mlx_array_size(triple.s) * mlx.mlx_array_itemsize(triple.s) +
                    mlx.mlx_array_size(triple.b) * mlx.mlx_array_itemsize(triple.b),
            ));
            try putTriple(dst_w, dst_s, dst_b, dst_lin, config, triple.w, triple.s, triple.b);
        },
        .affine8 => {
            const wname = std.fmt.bufPrint(&nb[0], "{s}.weight", .{base}) catch return error.NameTooLong;
            const sname = std.fmt.bufPrint(&nb[1], "{s}.scales", .{base}) catch return error.NameTooLong;
            const bname = std.fmt.bufPrint(&nb[2], "{s}.biases", .{base}) catch return error.NameTooLong;
            const w_src = weights.get(wname) orelse return error.MissingWeight;
            const sc_src = weights.get(sname) orelse return error.MissingWeight;
            const bi_src = weights.get(bname) orelse return error.MissingWeight;
            const copyOwned = struct {
                fn f(src: A, own: *std.ArrayList(A), alloc: std.mem.Allocator, st: S) !A {
                    var copy = mlx.mlx_array_new();
                    var pushed = false;
                    errdefer if (!pushed) {
                        _ = mlx.mlx_array_free(copy);
                    };
                    try mlx.check(mlx.mlx_copy(&copy, src, st));
                    try own.append(alloc, copy);
                    pushed = true;
                    return copy;
                }
            }.f;
            const w = try copyOwned(w_src, owned, gpa, s);
            const sc = try copyOwned(sc_src, owned, gpa, s);
            const bi = try copyOwned(bi_src, owned, gpa, s);
            bytes_out.* += @as(u64, @intCast(mlx.mlx_array_size(w) * mlx.mlx_array_itemsize(w) + mlx.mlx_array_size(sc) * mlx.mlx_array_itemsize(sc) + mlx.mlx_array_size(bi) * mlx.mlx_array_itemsize(bi)));
            try putTriple(dst_w, dst_s, dst_b, dst_lin, config, w, sc, bi);
        },
        .bf16 => {
            const wname = std.fmt.bufPrint(&nb[0], "{s}.weight", .{base}) catch return error.NameTooLong;
            const w = weights.get(wname) orelse return error.MissingWeight;
            // Router dense weights are stored [out, in] and transposed at load by the trunk
            // loader (`[in, out]`); folded BF16 keeps the stored [out, in] and transposes here.
            var wt = mlx.mlx_array_new();
            var pushed = false;
            errdefer if (!pushed) {
                _ = mlx.mlx_array_free(wt);
            };
            try mlx.check(mlx.mlx_transpose(&wt, w, s));
            try mlx.check(mlx.mlx_contiguous(&wt, wt, false, s));
            try owned.append(gpa, wt);
            pushed = true;
            bytes_out.* += @as(u64, @intCast(mlx.mlx_array_size(wt) * mlx.mlx_array_itemsize(wt)));
            try putTriple(dst_w, dst_s, dst_b, dst_lin, config, wt, .{ .ctx = null }, .{ .ctx = null });
        },
    }
}

/// Loads `<loop_dir>/folded_trunk.safetensors` banks into per-pass `FoldedSlot`s on `rt`.
/// Arrays are appended to `owned` (the trunk weight vec) so they stay resident; display of
/// the weights map frees its own refs. Returns the folded resident bytes added.
pub fn loadFoldedSlots(
    gpa: std.mem.Allocator,
    io: std.Io,
    rt: *LoopRuntime,
    layers: []trunk_mod.MoeLayerWeights,
    config: *const model_mod.ModelConfig,
    loop_dir: []const u8,
    pack_dir: []const u8,
    s: S,
    owned: *std.ArrayList(A),
) !qwen4_loop.FoldedMeta {
    const mt = rt.meta;
    const geom = geometryFromConfig(config);
    var rctx: RepCtx = .{ .layers = layers };
    const projs = try qwen4_loop.foldedProjList(gpa, mt, geom, RepCtx.rep, @ptrCast(&rctx));
    defer gpa.free(projs);
    const fmeta = switch (qwen4_loop.inspectFoldedTrunk(gpa, io, loop_dir, pack_dir, mt, geom, projs)) {
        .absent => return error.LoopMissing,
        .skipped_live_env => return error.LoopMissing,
        .mismatch => return error.LoopMissing,
        .verified => |m| m,
    };
    return loadFoldedSlotsVerified(gpa, io, rt, layers, config, loop_dir, s, owned, projs, fmeta);
}

fn loadFoldedSlotsVerified(
    gpa: std.mem.Allocator,
    io: std.Io,
    rt: *LoopRuntime,
    layers: []trunk_mod.MoeLayerWeights,
    config: *const model_mod.ModelConfig,
    loop_dir: []const u8,
    s: S,
    owned: *std.ArrayList(A),
    projs: []const qwen4_loop.FoldedProj,
    fmeta: qwen4_loop.FoldedMeta,
) !qwen4_loop.FoldedMeta {
    const mt = rt.meta;

    const pass_slots: usize = mt.num_passes - 1;
    const core_len: usize = mt.coreLen();
    if (rt.core_folded.len == 0) {
        rt.core_folded = try gpa.alloc(?qwen4_common.FoldedSlot, pass_slots * core_len);
        @memset(rt.core_folded, null);
    }
    if (rt.coda_folded.len == 0) {
        rt.coda_folded = try gpa.alloc(?qwen4_common.FoldedSlot, @intCast(mt.coda_lora_layers));
        @memset(rt.coda_folded, null);
    }

    var ldir = try std.Io.Dir.cwd().openDir(io, loop_dir, .{});
    defer ldir.close(io);
    const abs_path = try ldir.realPathFileAlloc(io, qwen4_loop.folded_filename, gpa);
    defer gpa.free(abs_path);
    var folded_w = try model_weights.loadWeightsSingleFile(gpa, abs_path);
    defer folded_w.deinit();
    const owned_start = owned.items.len;
    errdefer {
        while (owned.items.len > owned_start) {
            _ = mlx.mlx_array_free(owned.pop().?);
        }
    }

    var added: u64 = 0;
    // Build one slot per (pass, layer) present in `projs`.
    var idx: usize = 0;
    while (idx < projs.len) {
        const first = projs[idx];
        const lid = first.layer;
        if (lid >= layers.len) return error.LoopPayload;
        var slot: qwen4_common.FoldedSlot = .{ .stock = qwen4_common.FoldedSlice.capture(&layers[lid]), .folded = .{} };
        slot.folded.has_gdn = slot.stock.has_gdn;
        slot.folded.has_attn = slot.stock.has_attn;
        // Start folded from stock, clearing stock's stacked fast paths so we never alias
        // stock's stacked GEMMs on adapted passes; below we re-fuse folded banks identically
        // (`qkvz_stack`, `ab`, `qkv_stack`, `shared_gate_up_stack`) while keeping `shared_geo`.
        slot.folded = slot.stock;
        slot.folded.qkvz_stack = null;
        slot.folded.qkvzab_w = .{ .ctx = null };
        slot.folded.qkvzab_s = .{ .ctx = null };
        slot.folded.qkvzab_b = .{ .ctx = null };
        slot.folded.qkvzab = .absent;
        slot.folded.ab_w = .{ .ctx = null };
        slot.folded.ab_s = .{ .ctx = null };
        slot.folded.ab_b = .{ .ctx = null };
        slot.folded.ab = .absent;
        slot.folded.qkv_stack = null;
        slot.folded.qkv_idx_w = .{ .ctx = null };
        slot.folded.qkv_idx_s = .{ .ctx = null };
        slot.folded.qkv_idx_b = .{ .ctx = null };
        slot.folded.qkv_idx = .absent;
        slot.folded.shared_gate_up_stack = null;
        slot.folded.shared_geo = @splat(null);
        var j = idx;
        while (j < projs.len and projs[j].pass == first.pass and projs[j].layer == lid) : (j += 1) {
            const p = projs[j];
            var bb: [320]u8 = undefined;
            const base = if (p.pass == 0)
                try std.fmt.bufPrint(&bb, "coda.language_model.model.layers.{d}.{s}", .{ lid, p.target.baseSuffix() })
            else
                try std.fmt.bufPrint(&bb, "pass.{d}.language_model.model.layers.{d}.{s}", .{ p.pass, lid, p.target.baseSuffix() });
            switch (p.target) {
                .gdn_qkv => try loadFoldedTriple(&folded_w, base, p.rep, config, owned, gpa, s, &slot.folded.qkv_w, &slot.folded.qkv_s, &slot.folded.qkv_b, &slot.folded.qkv, &added),
                .gdn_z => try loadFoldedTriple(&folded_w, base, p.rep, config, owned, gpa, s, &slot.folded.z_w, &slot.folded.z_s, &slot.folded.z_b, &slot.folded.z, &added),
                .gdn_a => try loadFoldedTriple(&folded_w, base, p.rep, config, owned, gpa, s, &slot.folded.a_w, &slot.folded.a_s, &slot.folded.a_b, &slot.folded.a, &added),
                .gdn_b => try loadFoldedTriple(&folded_w, base, p.rep, config, owned, gpa, s, &slot.folded.b_w, &slot.folded.b_s, &slot.folded.b_b, &slot.folded.b, &added),
                .gdn_out => try loadFoldedTriple(&folded_w, base, p.rep, config, owned, gpa, s, &slot.folded.out_w, &slot.folded.out_s, &slot.folded.out_b, &slot.folded.out, &added),
                .attn_q => try loadFoldedTriple(&folded_w, base, p.rep, config, owned, gpa, s, &slot.folded.q_w, &slot.folded.q_s, &slot.folded.q_b, &slot.folded.q, &added),
                .attn_k => try loadFoldedTriple(&folded_w, base, p.rep, config, owned, gpa, s, &slot.folded.k_w, &slot.folded.k_s, &slot.folded.k_b, &slot.folded.k, &added),
                .attn_v => try loadFoldedTriple(&folded_w, base, p.rep, config, owned, gpa, s, &slot.folded.v_w, &slot.folded.v_s, &slot.folded.v_b, &slot.folded.v, &added),
                .attn_o => try loadFoldedTriple(&folded_w, base, p.rep, config, owned, gpa, s, &slot.folded.o_w, &slot.folded.o_s, &slot.folded.o_b, &slot.folded.o, &added),
                .moe_gate => try loadFoldedTriple(&folded_w, base, p.rep, config, owned, gpa, s, &slot.folded.router_w, &slot.folded.router_s, &slot.folded.router_b, &slot.folded.router, &added),
                .shared_gate => try loadFoldedTriple(&folded_w, base, p.rep, config, owned, gpa, s, &slot.folded.shared_gate_w, &slot.folded.shared_gate_s, &slot.folded.shared_gate_b, &slot.folded.shared_gate, &added),
                .shared_up => try loadFoldedTriple(&folded_w, base, p.rep, config, owned, gpa, s, &slot.folded.shared_up_w, &slot.folded.shared_up_s, &slot.folded.shared_up_b, &slot.folded.shared_up, &added),
                .shared_down => try loadFoldedTriple(&folded_w, base, p.rep, config, owned, gpa, s, &slot.folded.shared_down_w, &slot.folded.shared_down_s, &slot.folded.shared_down_b, &slot.folded.shared_down, &added),
            }
        }
        // Re-fuse stacked fast paths on the folded slice so adapted passes execute the exact
        // same single-GEMM stacks as pass 0 (0% adapter tax): qkvz_stack, ab, qkv_stack,
        // and shared_gate_up_stack.
        if (slot.folded.has_gdn) {
            if (slot.folded.qkv == .trellis and slot.folded.z == .trellis) {
                var t_qkv: trunk_stq.Triple = .{ .w = slot.folded.qkv_w, .s = slot.folded.qkv_s, .b = slot.folded.qkv_b };
                var t_z: trunk_stq.Triple = .{ .w = slot.folded.z_w, .s = slot.folded.z_s, .b = slot.folded.z_b };
                if (try trunk_stq.fuse(&.{ &t_qkv, &t_z }, owned, gpa, s)) |st| {
                    slot.folded.qkvz_stack = st;
                    try putTriple(&slot.folded.qkv_w, &slot.folded.qkv_s, &slot.folded.qkv_b, &slot.folded.qkv, config, t_qkv.w, t_qkv.s, t_qkv.b);
                    try putTriple(&slot.folded.z_w, &slot.folded.z_s, &slot.folded.z_b, &slot.folded.z, config, t_z.w, t_z.s, t_z.b);
                }
            }
            if (slot.folded.a == .affine and slot.folded.b == .affine) {
                const cat2 = struct {
                    fn run(a0: A, b0: A, own: *std.ArrayList(A), alloc: std.mem.Allocator, st: S) !A {
                        var out = mlx.mlx_array_new();
                        errdefer _ = mlx.mlx_array_free(out);
                        const pair = [_]A{ a0, b0 };
                        const v = mlx.mlx_vector_array_new_data(&pair, 2);
                        defer _ = mlx.mlx_vector_array_free(v);
                        try mlx.check(mlx.mlx_concatenate_axis(&out, v, 0, st));
                        try own.append(alloc, out);
                        return out;
                    }
                }.run;
                const ab_w = try cat2(slot.folded.a_w, slot.folded.b_w, owned, gpa, s);
                const ab_s = try cat2(slot.folded.a_s, slot.folded.b_s, owned, gpa, s);
                const ab_b = if (slot.folded.a_b.ctx != null and slot.folded.b_b.ctx != null)
                    try cat2(slot.folded.a_b, slot.folded.b_b, owned, gpa, s)
                else
                    A{ .ctx = null };
                try putTriple(&slot.folded.ab_w, &slot.folded.ab_s, &slot.folded.ab_b, &slot.folded.ab, config, ab_w, ab_s, ab_b);
            }
        } else if (slot.folded.has_attn) {
            if (slot.folded.q == .trellis and slot.folded.k == .trellis and slot.folded.v == .trellis) {
                var t_q: trunk_stq.Triple = .{ .w = slot.folded.q_w, .s = slot.folded.q_s, .b = slot.folded.q_b };
                var t_k: trunk_stq.Triple = .{ .w = slot.folded.k_w, .s = slot.folded.k_s, .b = slot.folded.k_b };
                var t_v: trunk_stq.Triple = .{ .w = slot.folded.v_w, .s = slot.folded.v_s, .b = slot.folded.v_b };
                if (try trunk_stq.fuse(&.{ &t_q, &t_k, &t_v }, owned, gpa, s)) |st| {
                    slot.folded.qkv_stack = st;
                    try putTriple(&slot.folded.q_w, &slot.folded.q_s, &slot.folded.q_b, &slot.folded.q, config, t_q.w, t_q.s, t_q.b);
                    try putTriple(&slot.folded.k_w, &slot.folded.k_s, &slot.folded.k_b, &slot.folded.k, config, t_k.w, t_k.s, t_k.b);
                    try putTriple(&slot.folded.v_w, &slot.folded.v_s, &slot.folded.v_b, &slot.folded.v, config, t_v.w, t_v.s, t_v.b);
                }
            }
        }
        if (slot.folded.shared_gate == .trellis and slot.folded.shared_up == .trellis) {
            var t_sg: trunk_stq.Triple = .{ .w = slot.folded.shared_gate_w, .s = slot.folded.shared_gate_s, .b = slot.folded.shared_gate_b };
            var t_su: trunk_stq.Triple = .{ .w = slot.folded.shared_up_w, .s = slot.folded.shared_up_s, .b = slot.folded.shared_up_b };
            if (try trunk_stq.fuse(&.{ &t_sg, &t_su }, owned, gpa, s)) |st| {
                slot.folded.shared_gate_up_stack = st;
                try putTriple(&slot.folded.shared_gate_w, &slot.folded.shared_gate_s, &slot.folded.shared_gate_b, &slot.folded.shared_gate, config, t_sg.w, t_sg.s, t_sg.b);
                try putTriple(&slot.folded.shared_up_w, &slot.folded.shared_up_s, &slot.folded.shared_up_b, &slot.folded.shared_up, config, t_su.w, t_su.s, t_su.b);
            }
        }
        // Recompute `shared_geo` against the folded shared-expert banks so a folded rate_n
        // differing from the base trunk never launches riders with stale `NHW`/`RowsGeom`.
        if (layers[lid].mlp == .moe) {
            var tmp_mw = layers[lid].mlp.moe;
            tmp_mw.shared_gate_w = slot.folded.shared_gate_w;
            tmp_mw.shared_gate_s = slot.folded.shared_gate_s;
            tmp_mw.shared_gate_b = slot.folded.shared_gate_b;
            tmp_mw.shared_up_w = slot.folded.shared_up_w;
            tmp_mw.shared_up_s = slot.folded.shared_up_s;
            tmp_mw.shared_up_b = slot.folded.shared_up_b;
            tmp_mw.shared_down_w = slot.folded.shared_down_w;
            tmp_mw.shared_down_s = slot.folded.shared_down_s;
            tmp_mw.shared_down_b = slot.folded.shared_down_b;
            tmp_mw.shared_gate = slot.folded.shared_gate;
            tmp_mw.shared_up = slot.folded.shared_up;
            tmp_mw.shared_down = slot.folded.shared_down;
            tmp_mw.shared_gate_up_stack = slot.folded.shared_gate_up_stack;
            tmp_mw.shared_geo = @splat(null);
            try layer_weights.bindSharedGeometry(&tmp_mw, config, s);
            slot.folded.shared_geo = tmp_mw.shared_geo;
        }
        if (first.pass == 0) {
            rt.coda_folded[lid - mt.core_end] = slot;
        } else {
            rt.core_folded[(first.pass - 1) * core_len + (lid - mt.core_start)] = slot;
        }
        idx = j;
    }
    // Materialize every reshaped/copied/transposed folded tensor before `folded_w.deinit()`
    // so all Metal buffers are standalone and resident prior to Cooler `core.seal()`.
    if (owned.items.len > owned_start) {
        const eval_slice = owned.items[owned_start..];
        const vec = mlx.mlx_vector_array_new_data(eval_slice.ptr, eval_slice.len);
        defer _ = mlx.mlx_vector_array_free(vec);
        try mlx.check(mlx.mlx_eval(vec));
    }
    rt.folded_resident_bytes = added;
    rt.folded_active = true;
    rt.folded_rate_n = fmeta.rate_n;
    rt.folded_digest = fmeta.digest();
    return fmeta;
}

fn iterableLoraBytes(loaded: *const qwen4_loop.Loaded, folded: bool) u64 {
    if (!folded) return 0;
    var total: u64 = 0;
    for (loaded.core_loras) |*l| total += l.residentBytes();
    for (loaded.coda_loras) |*l| total += l.residentBytes();
    return total;
}

/// Installs or clears the looped visit schedule on `xfm.expert_stream`.
/// Callers must join any background expert SSD load (`awaitAsyncResidentLoad` / `awaitAsyncWarmCache`)
/// first, since `Engine.setVisitSchedule` refuses concurrent mutation with `error.AsyncLoadActive`.
pub fn syncVisitScheduleWith(allocator: std.mem.Allocator, xfm: *trunk_mod.Trunk, loop_rt: ?*const LoopRuntime) !void {
    const eng = xfm.expert_stream orelse return;
    if (loop_rt) |rt| {
        if (rt.isActive()) {
            const n_visits = qwen4_loop.visits(rt.meta, xfm.config.num_hidden_layers, rt.depth);
            const sched_layers = try allocator.alloc(u16, n_visits);
            defer allocator.free(sched_layers);
            for (0..n_visits) |v| {
                sched_layers[v] = @intCast(qwen4_loop.visitLayer(rt.meta, rt.depth, v));
            }
            try eng.setVisitSchedule(sched_layers);
            return;
        }
    }
    try eng.setVisitSchedule(null);
}
