//! Step-5-Preview MTP-3 speculative drafter (`num_nextn_predict_layers = 1..=3`, checkpoint layers
//! `num_hidden_layers .. num_hidden_layers + num_nextn_predict_layers`, i.e. `92, 93, 94` on release).
//!
//! Matches official vLLM `vllm/models/step5/nvidia/mtp.py` verbatim:
//! - Backbone emits un-normed FP32 residual `h_target` (`[T, H]` F32, before `model.norm`).
//! - Step `k in 0..num_layers`:
//!   1. `emb = embed_tokens(input_ids).to(bf16)`
//!   2. `eh_in = concat([rmsNorm(bf16(emb), enorm, 1+w), rmsNorm(bf16(prev_hidden), hnorm, 1+w)], axis=-1)` -> `[T, 2*H]` BF16
//!   3. `res = eh_proj(eh_in).to(f32)` -> `[T, H]` FP32 residual
//!   4. Sliding-window dense `fwd.forwardLayer(...)` (reusing `step5_forward.Layer` + `step5_store.SlidingState`) -> un-normed FP32 `h_k`
//!   5. `logits = shared_head_out(rmsNorm(bf16(h_k), shared_head_norm, 1+w))` -> `[T, V]` F32 -> argmax `d_{k+1}`
//! - Each MTP layer maintains its own per-request `step5_store.SlidingState` (BF16 / `kv8` / `kv6` / `kv4`)
//!   with pre-allocated fixed rollback marks (`mark` / `rollback`), committed history sync (`syncCommitted`),
//!   read-only `draftBlock` (restores tentative ring overwrites atomically), and batched `draftBatch`.
const std = @import("std");
const builtin = @import("builtin");
const log = @import("../log.zig");
const mlx = @import("../mlx.zig");
const mlx_pages = @import("../mlx_pages.zig");
const Ops = @import("../mlx_ops.zig").Ops;
const model_weights = @import("../model_weights.zig");
const owned_weights = @import("../owned_weights.zig");
const kv_quant = @import("../kv_quant.zig");
const pool_class = @import("../tensor/pool_class.zig");
const ssm_cache = @import("../ssm_cache.zig");
const step5_config = @import("step5_config.zig");
const step5_norm = @import("step5_norm.zig");
const step5_rope = @import("step5_rope.zig");
const step5_attn = @import("step5_attn.zig");
const step5_store = @import("step5_store.zig");
const step5_stq = @import("step5_stq.zig");
const step5_model = @import("step5_model.zig");
const fwd = @import("step5_forward.zig");
const Arr = mlx.mlx_array;

pub const max_layers: usize = 3;
pub const max_batch_slots: usize = fwd.max_joined_slots;
/// Maximum trailing prompt tokens primed into `MtpRequestState` after prefill (matches Step-5's 512 sliding window).
pub const prime_tail_max: usize = 512;

const none: Arr = .{ .ctx = null };
const kv_group_size: u64 = 64;
const f32b: u64 = 4;
const bf16b: u64 = 2;

fn ci(v: usize) c_int {
    return @intCast(v);
}

// ── Draft & Debug Output Structs ─────────────────────────────────────────────────────────────────

/// One drafted block: `ids = [t1, d_1, ..., d_n]` (`len == n + 1`) and per-draft softmax confidence `conf` (`len == n`).
pub const Draft = struct {
    gpa: std.mem.Allocator,
    ids: []u32,
    conf: []f32,
    n: usize,

    pub fn drafts(self: *const Draft) []const u32 {
        return if (self.ids.len > 1) self.ids[1..] else &.{};
    }

    pub fn deinit(self: *Draft) void {
        self.gpa.free(self.ids);
        self.gpa.free(self.conf);
        self.ids = &.{};
        self.conf = &.{};
        self.n = 0;
    }
};

/// Optional per-step FP32 hidden & logits captures for oracle parity verification (caller frees).
pub const StepCapture = struct {
    hidden: Arr = none,
    logits: Arr = none,

    pub fn deinit(self: *StepCapture) void {
        if (self.hidden.ctx != null) {
            _ = mlx.mlx_array_free(self.hidden);
            self.hidden = none;
        }
        if (self.logits.ctx != null) {
            _ = mlx.mlx_array_free(self.logits);
            self.logits = none;
        }
    }
};

// ── Per-Request MTP State & Rollback Marks ───────────────────────────────────────────────────────

pub const Mark = struct {
    committed_pos: usize = 0,
    layer_pos: [max_layers]usize = @splat(0),
    has_tail: [max_layers]bool = @splat(false),
    epoch: u64 = 0,
};

/// Per-request sliding-window KV state and committed tail hiddens across `num_layers` (`1..=3`) MTP layers,
/// with pre-allocated fixed rollback marks (tiny: `<= 3` sliding-512 rings + `3` `[1, H]` FP32 tails).
pub const MtpRequestState = struct {
    num_layers: usize = 0,
    window: usize = 0,
    hkv: usize = 0,
    head_dim: usize = 0,
    hidden_size: usize = 0,
    kv_cfg: kv_quant.KVQuantConfig = .dense,
    /// Total committed target tokens synced so far (`t_0 .. t_{committed_pos - 1}`).
    committed_pos: usize = 0,
    epoch: u64 = 1,
    layers: [max_layers]step5_store.LayerState = undefined,
    /// Pending tail hidden `[1, hidden_size]` F32 per layer `k`: `h^{(k-1)}_{committed_pos - k - 1}`.
    tail_h: [max_layers]?Arr = @splat(null),
    has_tail: [max_layers]bool = @splat(false),
    /// Pre-allocated rollback mark buffers for all `num_layers` rings and pending tails.
    mark_kv: [max_layers][6]?Arr = @splat(@splat(null)),
    mark_tail_h: [max_layers]?Arr = @splat(null),
    marked: bool = false,

    pub fn init(cfg: step5_config.Config, num_layers: usize, kv_cfg: kv_quant.KVQuantConfig) MtpRequestState {
        const n = @min(num_layers, max_layers);
        var st: MtpRequestState = .{
            .num_layers = n,
            .window = cfg.sliding_window,
            .hkv = cfg.num_attention_groups,
            .head_dim = cfg.head_dim,
            .hidden_size = cfg.hidden_size,
            .kv_cfg = kv_cfg,
        };
        st.initLayers();
        return st;
    }

    fn initLayers(self: *MtpRequestState) void {
        for (0..self.num_layers) |k| {
            self.layers[k] = .{ .sliding = step5_store.SlidingState.init(
                self.window,
                self.hkv,
                self.head_dim,
                self.kv_cfg,
            ) };
        }
    }

    pub fn deinit(self: *MtpRequestState) void {
        for (0..self.num_layers) |k| {
            self.layers[k].deinit();
            for (&self.mark_kv[k]) |*slot| freeOpt(slot);
            freeOpt(&self.tail_h[k]);
            freeOpt(&self.mark_tail_h[k]);
            self.has_tail[k] = false;
        }
        self.committed_pos = 0;
        self.marked = false;
        self.num_layers = 0;
    }

    /// Drops all allocated GPU buffers and resets logical state to position 0.
    pub fn reset(self: *MtpRequestState) void {
        self.epoch += 1;
        for (0..self.num_layers) |k| {
            self.layers[k].deinit();
            for (&self.mark_kv[k]) |*slot| freeOpt(slot);
            freeOpt(&self.tail_h[k]);
            freeOpt(&self.mark_tail_h[k]);
            self.has_tail[k] = false;
        }
        self.committed_pos = 0;
        self.marked = false;
        self.initLayers();
    }

    /// Resets logical positions to 0 while keeping pre-allocated ring and mark buffers resident.
    pub fn empty(self: *MtpRequestState) void {
        self.epoch += 1;
        for (0..self.num_layers) |k| {
            self.layers[k].empty();
            self.has_tail[k] = false;
        }
        self.committed_pos = 0;
        self.marked = false;
    }

    /// Pre-allocates all sliding rings, rollback ring backups, and `[1, H]` tail buffers (`mlx_pages.ringBuffer`).
    pub fn reserve(self: *MtpRequestState, s: mlx.mlx_stream) !void {
        if (self.num_layers == 0) return;
        const owned = if (mlx.engine.isStream(s)) mlx.engine.widePhase() else null;
        defer if (owned) |w| w.end();
        const h_shape = [_]c_int{ 1, ci(self.hidden_size) };
        for (0..self.num_layers) |k| {
            const sl = &self.layers[k].sliding;
            try sl.reserve(s);
            const srcs = slidingBlocks(sl);
            for (0..6) |i| if (srcs[i]) |b| if (self.mark_kv[k][i] == null) {
                self.mark_kv[k][i] = (try mlx_pages.ringBuffer(mlx.getShape(b), mlx.mlx_array_dtype(b), s)).array;
            };
            if (self.tail_h[k] == null) {
                self.tail_h[k] = (try mlx_pages.ringBuffer(&h_shape, .float32, s)).array;
            }
            if (self.mark_tail_h[k] == null) {
                self.mark_tail_h[k] = (try mlx_pages.ringBuffer(&h_shape, .float32, s)).array;
            }
        }
    }

    /// Dry-mode state setup for D97 `step5_plan` probes: reserves rings/tails and positions every layer at `pos -| (k + 1)`.
    pub fn dryState(self: *MtpRequestState, pos: usize, s: mlx.mlx_stream) !void {
        if (!mlx.engine.dryOn()) return error.Step5DryStateNotDry;
        self.reset();
        errdefer self.reset();
        try self.reserve(s);
        self.committed_pos = pos;
        for (0..self.num_layers) |k| {
            self.layers[k].sliding.pos = pos -| (k + 1);
            self.has_tail[k] = pos > k;
        }
    }

    /// Exact pool-classed bytes currently held across all active rings, mark rings, and tail hidden slots.
    pub fn residentBytes(self: *const MtpRequestState) u64 {
        var total: u64 = 0;
        for (0..self.num_layers) |k| {
            total +|= self.layers[k].residentBytes();
            for (self.mark_kv[k]) |b| total +|= bufPoolBytes(b);
            total +|= bufPoolBytes(self.tail_h[k]);
            total +|= bufPoolBytes(self.mark_tail_h[k]);
        }
        return total;
    }

    /// Snapshots all MTP sliding rings and pending tail hiddens into pre-allocated rollback buffers.
    pub fn mark(self: *MtpRequestState, s: mlx.mlx_stream) !Mark {
        if (self.marked) return error.Step5MtpMarkHeld;
        var mk: Mark = .{ .committed_pos = self.committed_pos, .epoch = self.epoch };
        const h_shape = [_]c_int{ 1, ci(self.hidden_size) };
        for (0..self.num_layers) |k| {
            const sl = &self.layers[k].sliding;
            mk.layer_pos[k] = sl.pos;
            mk.has_tail[k] = self.has_tail[k];
            const srcs = slidingBlocks(sl);
            for (0..6) |i| if (srcs[i]) |b| {
                try step5_store.writeFixed(&self.mark_kv[k][i], b, mlx.getShape(b), s);
            };
            if (self.has_tail[k]) {
                if (self.tail_h[k]) |th| {
                    try step5_store.writeFixed(&self.mark_tail_h[k], th, &h_shape, s);
                }
            }
        }
        self.marked = true;
        return mk;
    }

    /// Releases an open rollback mark without mutating state.
    pub fn dropMark(self: *MtpRequestState, mk: *const Mark) void {
        if (mk.epoch == self.epoch) self.marked = false;
    }

    /// Restores every MTP sliding ring and tail hidden bit-for-bit to `mk`.
    pub fn rollback(self: *MtpRequestState, mk: *const Mark, s: mlx.mlx_stream) !void {
        if (!self.marked or mk.epoch != self.epoch) return error.Step5MtpMarkMismatch;
        const h_shape = [_]c_int{ 1, ci(self.hidden_size) };
        for (0..self.num_layers) |k| {
            const sl = &self.layers[k].sliding;
            const dsts = slidingBlockPtrs(sl);
            for (0..6) |i| if (self.mark_kv[k][i]) |src| {
                try step5_store.writeFixed(dsts[i], src, mlx.getShape(src), s);
            };
            sl.pos = mk.layer_pos[k];
            self.has_tail[k] = mk.has_tail[k];
            if (mk.has_tail[k]) {
                if (self.mark_tail_h[k]) |src| {
                    try step5_store.writeFixed(&self.tail_h[k], src, &h_shape, s);
                }
            }
        }
        self.committed_pos = mk.committed_pos;
    }

    /// Truncates logical MTP state to `new_pos`. Truncation back to 0 empties in place; rolling back past an
    /// overwritten sliding ring without an open mark resets cleanly so subsequent drafts re-seed from `h_target`.
    pub fn truncate(self: *MtpRequestState, new_pos: usize) !void {
        if (new_pos > self.committed_pos) return error.Step5TruncatePastPos;
        if (new_pos == self.committed_pos) return;
        self.empty();
    }

    /// Catches up all `num_layers` MTP sliding rings on newly committed tokens `ids[0..n]` and their un-normed FP32
    /// target hidden states `h_target[0..n, H]`, maintaining exact per-layer causal alignment (`kv[k].pos == P -| (k+1)`).
    pub fn syncCommitted(
        self: *MtpRequestState,
        drafter: *const Drafter,
        m: *step5_model.Model,
        ids: []const u32,
        h_target: Arr,
    ) !void {
        const n = ids.len;
        if (n == 0 or self.num_layers == 0) return;
        const h_sh = mlx.getShape(h_target);
        if (h_sh.len != 2 or @as(usize, @intCast(h_sh[0])) != n or @as(usize, @intCast(h_sh[1])) != self.hidden_size) {
            return error.Step5MtpShapeMismatch;
        }
        const n_use = @min(self.num_layers, drafter.num_layers);
        const p_old = self.committed_pos;
        const p_new = p_old + n;
        const h_shape = [_]c_int{ 1, ci(self.hidden_size) };

        var cur_h = mlx.mlx_array_new();
        defer if (cur_h.ctx != null) {
            _ = mlx.mlx_array_free(cur_h);
        };
        {
            var o0: Ops = .{ .s = m.s };
            defer o0.deinit();
            cur_h = try o0.result(try o0.cast(h_target, .float32));
        }

        for (0..n_use) |k| {
            const cur_len: usize = @intCast(mlx.getShape(cur_h)[0]);
            if (cur_len == 0) break;
            const stream_len: usize = cur_len + @as(usize, @intFromBool(self.has_tail[k]));
            const run_len = stream_len - 1;

            var next_h: Arr = none;
            errdefer if (next_h.ctx != null) {
                _ = mlx.mlx_array_free(next_h);
            };
            if (run_len > 0) {
                var ok: Ops = .{ .s = m.s };
                defer ok.deinit();
                const step_h: Arr = if (self.has_tail[k]) blk: {
                    if (cur_len == 1) break :blk self.tail_h[k].?;
                    const prefix = try ok.slice(cur_h, 0, 0, ci(cur_len - 1));
                    break :blk try ok.concat(&.{ self.tail_h[k].?, prefix }, 0);
                } else try ok.slice(cur_h, 0, 0, ci(cur_len - 1));

                const s0 = self.layers[k].sliding.pos;
                const tok_start = (s0 + k + 1) - p_old;
                if (tok_start + run_len != n) return error.Step5MtpPositionMismatch;
                const step_ids = ids[tok_start .. tok_start + run_len];

                const out_h = try drafter.forwardLayerStep(&ok, m, k, step_ids, step_h, &self.layers[k], s0);
                if (k + 1 < n_use) {
                    try mlx.check(mlx.mlx_array_eval(out_h));
                    next_h = try ok.result(out_h);
                } else if (!mlx.engine.isStream(m.s)) {
                    var eval_buf: [6]Arr = undefined;
                    var en: usize = 0;
                    for (slidingBlocks(&self.layers[k].sliding)) |opt| if (opt) |b| {
                        eval_buf[en] = b;
                        en += 1;
                    };
                    if (en > 0) {
                        const vec = mlx.mlx_vector_array_new_data(&eval_buf, en);
                        defer _ = mlx.mlx_vector_array_free(vec);
                        try mlx.check(mlx.mlx_eval(vec));
                    }
                }
            }

            // `ok` has dropped every reference to old `tail_h[k]`: overwrite `tail_h[k]` in place with last row of `cur_h`.
            {
                var ot: Ops = .{ .s = m.s };
                defer ot.deinit();
                const new_tail = if (cur_len == 1) cur_h else try ot.slice(cur_h, 0, ci(cur_len - 1), ci(cur_len));
                try step5_store.writeFixed(&self.tail_h[k], new_tail, &h_shape, m.s);
                self.has_tail[k] = true;
            }

            if (run_len == 0 or k + 1 == n_use) break;
            _ = mlx.mlx_array_free(cur_h);
            cur_h = next_h;
        }
        self.committed_pos = p_new;
    }

    pub fn appendEvalArrays(self: *const MtpRequestState, vec: mlx.mlx_vector_array) void {
        for (0..self.num_layers) |k| {
            for (slidingBlocks(&self.layers[k].sliding)) |opt| if (opt) |a| {
                _ = mlx.mlx_vector_array_append_value(vec, a);
            };
            if (self.has_tail[k]) if (self.tail_h[k]) |th| {
                _ = mlx.mlx_vector_array_append_value(vec, th);
            };
        }
    }
};

// ── MTP Layer & Drafter ──────────────────────────────────────────────────────────────────────────

pub const MtpLayer = struct {
    enorm: Arr,
    hnorm: Arr,
    eh_proj: fwd.Lin,
    block: fwd.Layer,
    shared_head_norm: Arr,
    shared_head_out: fwd.Lin,
};

pub const Drafter = struct {
    gpa: std.mem.Allocator,
    num_layers: usize = 0,
    layers: [max_layers]MtpLayer = undefined,
    owned_arrays: std.ArrayList(Arr) = .empty,

    /// True when `w` contains at least layer `cfg.num_hidden_layers`'s MTP `eh_proj` weight (BF16 or STQ).
    pub fn hasMtpWeights(cfg: *const step5_config.Config, w: *const model_weights.Weights) bool {
        if (cfg.num_nextn_predict_layers == 0) return false;
        return layerPresent(w, cfg.num_hidden_layers);
    }

    /// Loads `1..=3` MTP layers from `w` (supporting BF16 or STQ `SPEC1` banks).
    /// On GPU streams, packs dense BF16 Q/K/V (or K/V when Q is STQ) into owned weight regions,
    /// replaces `q/k/v.w` with zero-copy slices, and drops the originals from `w` so zero bytes are double-billed.
    /// Returns `null` cleanly when `cfg.num_nextn_predict_layers == 0` or no MTP weights exist in `w`.
    pub fn init(
        gpa: std.mem.Allocator,
        cfg: *const step5_config.Config,
        w: *model_weights.Weights,
        quant: step5_stq.Quant,
        s: mlx.mlx_stream,
    ) !?Drafter {
        if (cfg.num_nextn_predict_layers == 0) return null;
        const limit = @min(@as(usize, cfg.num_nextn_predict_layers), max_layers);
        var count: usize = 0;
        var any_present = false;
        for (0..limit) |k| {
            if (layerPresent(w, cfg.num_hidden_layers + k)) {
                any_present = true;
                if (count == k) count += 1;
            }
        }
        if (!any_present) return null;
        if (count < limit) {
            if (!builtin.is_test) log.err(
                "step5_vl: partial MTP stack: config declares {d} MTP layers, missing model.layers.{d}.eh_proj.{{weight,trellis}} (only {d} contiguous present)\n",
                .{ limit, cfg.num_hidden_layers + count, count },
            );
            return error.Step5MtpPartialStack;
        }
        if (cfg.num_hidden_layers + count > step5_config.max_layers) return error.Step5MtpLayerOutOfRange;
        if (cfg.sliding_window == 0) return error.UnsupportedStep5Config;

        var d: Drafter = .{
            .gpa = gpa,
            .num_layers = count,
        };
        errdefer d.deinit();

        const on_gpu = mlx.streamIsGpu(s);
        for (0..count) |k| {
            const l = cfg.num_hidden_layers + k;
            const pfx = "model.layers.{d}.";
            var q_lin = try d.loadLin(w, quant, s, pfx ++ "self_attn.q_proj", .{l});
            var k_lin = try d.loadLin(w, quant, s, pfx ++ "self_attn.k_proj", .{l});
            var v_lin = try d.loadLin(w, quant, s, pfx ++ "self_attn.v_proj", .{l});

            var qkv_packed: ?Arr = null;
            var kv_packed: ?Arr = null;
            if (on_gpu and q_lin.stq == null and k_lin.stq == null and v_lin.stq == null and
                mlx.mlx_array_dtype(q_lin.w) == .bfloat16 and mlx.mlx_array_dtype(k_lin.w) == .bfloat16 and mlx.mlx_array_dtype(v_lin.w) == .bfloat16)
            {
                const q_rows = mlx.getShape(q_lin.w)[0];
                const k_rows = mlx.getShape(k_lin.w)[0];
                const v_rows = mlx.getShape(v_lin.w)[0];
                const cols = mlx.getShape(q_lin.w)[1];
                const packed_qkv = try d.packRowsOwned(&.{ q_lin.w, k_lin.w, v_lin.w }, s);
                q_lin.w = try d.sliceRowsOwned(packed_qkv, 0, q_rows, cols, s);
                k_lin.w = try d.sliceRowsOwned(packed_qkv, q_rows, q_rows + k_rows, cols, s);
                v_lin.w = try d.sliceRowsOwned(packed_qkv, q_rows + k_rows, q_rows + k_rows + v_rows, cols, s);
                dropWeight(w, pfx ++ "self_attn.q_proj.weight", .{l});
                dropWeight(w, pfx ++ "self_attn.k_proj.weight", .{l});
                dropWeight(w, pfx ++ "self_attn.v_proj.weight", .{l});
                qkv_packed = packed_qkv;
            } else if (on_gpu and q_lin.stq != null and k_lin.stq == null and v_lin.stq == null and
                mlx.mlx_array_dtype(k_lin.w) == .bfloat16 and mlx.mlx_array_dtype(v_lin.w) == .bfloat16)
            {
                const k_rows = mlx.getShape(k_lin.w)[0];
                const v_rows = mlx.getShape(v_lin.w)[0];
                const cols = mlx.getShape(k_lin.w)[1];
                const packed_kv = try d.packRowsOwned(&.{ k_lin.w, v_lin.w }, s);
                k_lin.w = try d.sliceRowsOwned(packed_kv, 0, k_rows, cols, s);
                v_lin.w = try d.sliceRowsOwned(packed_kv, k_rows, k_rows + v_rows, cols, s);
                dropWeight(w, pfx ++ "self_attn.k_proj.weight", .{l});
                dropWeight(w, pfx ++ "self_attn.v_proj.weight", .{l});
                kv_packed = packed_kv;
            }

            // Per-layer RoPE inv_freq directly from this MTP layer's parsed config entry `l`.
            const rot_span = cfg.rotarySpan(l);
            const theta = cfg.ropeTheta(l);
            const sc_opt = cfg.ropeScalingFor(l);
            const rs: ?step5_rope.RopeScaling = if (sc_opt) |sc| .{
                .factor = sc.factor,
                .low_freq_factor = sc.low_freq_factor,
                .high_freq_factor = sc.high_freq_factor,
                .original_max_position_embeddings = @floatFromInt(sc.original_max_position_embeddings),
            } else null;
            const attn_inv = try step5_rope.buildInvFreqArray(gpa, rot_span, theta, rs);
            {
                errdefer _ = mlx.mlx_array_free(attn_inv);
                try d.owned_arrays.append(gpa, attn_inv);
            }

            const attn: fwd.Attn = .{
                .qkv = qkv_packed,
                .kv_packed = kv_packed,
                .q = q_lin,
                .k = k_lin,
                .v = v_lin,
                .o = try d.loadLin(w, quant, s, pfx ++ "self_attn.o_proj", .{l}),
                .g = if (cfg.use_head_wise_attn_gate) try d.loadLin(w, quant, s, pfx ++ "self_attn.g_proj", .{l}) else null,
                .q_norm = try getReq(w, pfx ++ "self_attn.q_norm.weight", .{l}),
                .k_norm = try getReq(w, pfx ++ "self_attn.k_norm.weight", .{l}),
                .indexer = null,
            };

            d.layers[k] = .{
                .enorm = try getReq(w, pfx ++ "enorm.weight", .{l}),
                .hnorm = try getReq(w, pfx ++ "hnorm.weight", .{l}),
                .eh_proj = try d.loadLin(w, quant, s, pfx ++ "eh_proj", .{l}),
                .block = .{
                    .idx = l,
                    .input_norm = try getReq(w, pfx ++ "input_layernorm.weight", .{l}),
                    .post_norm = try getReq(w, pfx ++ "post_attention_layernorm.weight", .{l}),
                    .attn = attn,
                    .attn_inv_freq = attn_inv,
                    .idx_inv_freq = null,
                    .ffn = .{ .dense = .{
                        .gate = try d.loadLin(w, quant, s, pfx ++ "mlp.gate_proj", .{l}),
                        .up = try d.loadLin(w, quant, s, pfx ++ "mlp.up_proj", .{l}),
                        .down = try d.loadLin(w, quant, s, pfx ++ "mlp.down_proj", .{l}),
                    } },
                },
                .shared_head_norm = try getReq(w, pfx ++ "transformer.shared_head.norm.weight", .{l}),
                .shared_head_out = try d.loadLin(w, quant, s, pfx ++ "transformer.shared_head.output", .{l}),
            };
        }
        return d;
    }

    pub fn deinit(self: *Drafter) void {
        for (self.owned_arrays.items) |a| _ = mlx.mlx_array_free(a);
        self.owned_arrays.deinit(self.gpa);
        self.num_layers = 0;
    }

    fn packRowsOwned(self: *Drafter, parts: []const Arr, s: mlx.mlx_stream) !Arr {
        if (try owned_weights.stack(parts, .rows)) |stacked| {
            errdefer _ = mlx.mlx_array_free(stacked);
            try self.owned_arrays.append(self.gpa, stacked);
            return stacked;
        }
        const owned_scope = mlx.engine.widePhase();
        defer owned_scope.end();
        var o: Ops = .{ .s = s };
        defer o.deinit();
        const cat = try o.result(try o.contiguous(try o.concat(parts, 0)));
        errdefer _ = mlx.mlx_array_free(cat);
        try mlx.check(mlx.mlx_array_eval(cat));
        try self.owned_arrays.append(self.gpa, cat);
        return cat;
    }

    fn sliceRowsOwned(self: *Drafter, src: Arr, start_row: c_int, stop_row: c_int, cols: c_int, s: mlx.mlx_stream) !Arr {
        var view = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(view);
        try mlx.check(mlx.mlx_slice(&view, src, &[_]c_int{ start_row, 0 }, 2, &[_]c_int{ stop_row, cols }, 2, &[_]c_int{ 1, 1 }, 2, s));
        try mlx.check(mlx.mlx_array_eval(view));
        try self.owned_arrays.append(self.gpa, view);
        return view;
    }

    /// Bytes of extra arrays owned directly by `Drafter` (`qkv_packed`, `attn_inv_freq`, STQ views).
    pub fn ownedBytes(self: *const Drafter) u64 {
        var total: u64 = 0;
        for (self.owned_arrays.items) |a| total +|= ssm_cache.arrayBytes(a);
        return total;
    }

    pub fn newState(self: *const Drafter, cfg: step5_config.Config, kv_cfg: kv_quant.KVQuantConfig) MtpRequestState {
        return MtpRequestState.init(cfg, self.num_layers, kv_cfg);
    }

    /// Warms every MTP kernel path (syncCommitted + draftBlock + draftBatch across all layers) on throwaway states.
    pub fn warmKernels(self: *const Drafter, m: *step5_model.Model, kv_cfg: kv_quant.KVQuantConfig) !void {
        var st = self.newState(m.config, kv_cfg);
        defer st.deinit();
        try st.reserve(m.s);

        const hist_len: usize = 4;
        var ids: [hist_len]u32 = undefined;
        for (&ids, 0..) |*id, i| id.* = @intCast(i % m.config.vocab_size);
        var o: Ops = .{ .s = m.s };
        defer o.deinit();
        const h_hist = try o.zeros(&.{ ci(hist_len), ci(m.config.hidden_size) }, .float32);
        try st.syncCommitted(self, m, &ids, h_hist);
        const h_last = try o.zeros(&.{ 1, ci(m.config.hidden_size) }, .float32);
        var draft = try self.draftBlock(m, &st, 0, h_last, self.num_layers);
        draft.deinit();

        // Warm batched draft (`draftBatch`) for 2 concurrent slots so grouped speculative rounds compile zero late kernels.
        var st2 = self.newState(m.config, kv_cfg);
        defer st2.deinit();
        try st2.reserve(m.s);
        try st2.syncCommitted(self, m, &ids, h_hist);
        var states = [_]*MtpRequestState{ &st, &st2 };
        const t1s = [_]u32{ 0, 1 % m.config.vocab_size };
        const h_targets = [_]Arr{ h_last, h_last };
        var batch_out: [2]Draft = undefined;
        try self.draftBatch(m, &states, &t1s, &h_targets, self.num_layers, &batch_out);
        for (&batch_out) |*b| b.deinit();
    }

    fn loadLin(
        self: *Drafter,
        w: *const model_weights.Weights,
        quant: step5_stq.Quant,
        s: mlx.mlx_stream,
        comptime fmt: []const u8,
        args: anytype,
    ) !fwd.Lin {
        var buf: [160]u8 = undefined;
        const base = std.fmt.bufPrint(&buf, fmt, args) catch return error.Step5WeightName;
        if (try step5_stq.load(w, base, quant.trunk, &self.owned_arrays, self.gpa, s)) |b| {
            return .{ .stq = b };
        }
        return fwd.Lin.dense(try getReq(w, fmt ++ ".weight", args));
    }

    /// Embeds `ids` to `[ids.len, H]` BF16 via the target model's embedding table (BF16 or STQ).
    fn embedBf16(self: *const Drafter, o: *Ops, m: *step5_model.Model, ids: []const u32) !Arr {
        if (m.embed_gpu) |g| {
            const f32_rows = try o.own(try g.rows(self.gpa, o.s, ids));
            return o.cast(f32_rows, .bfloat16);
        }
        if (m.embed_gather) |g| {
            const out = try self.gpa.alloc(f32, ids.len * g.dim);
            defer self.gpa.free(out);
            try g.rows(self.gpa, ids, out);
            const f32_rows = try o.own(try mlx.newData(out.ptr, &.{ ci(ids.len), ci(g.dim) }, .float32));
            return o.cast(f32_rows, .bfloat16);
        }
        const id_arr = try o.own(try mlx.newData(ids.ptr, &.{ci(ids.len)}, .uint32));
        const raw = try o.take(m.embed, id_arr, 0);
        return if (mlx.mlx_array_dtype(raw) == .bfloat16) raw else try o.cast(raw, .bfloat16);
    }

    /// Runs MTP layer `k` on `(ids[0..T], prev_hidden[T, H] F32)` at `pos`, returning un-normed `[T, H]` F32.
    pub fn forwardLayerStep(
        self: *const Drafter,
        o: *Ops,
        m: *step5_model.Model,
        k: usize,
        ids: []const u32,
        prev_hidden: Arr,
        layer_state: *step5_store.LayerState,
        pos: usize,
    ) !Arr {
        const ly = &self.layers[k];
        const eps = m.config.rms_norm_eps;
        const emb = try self.embedBf16(o, m, ids);
        const en = try fwd.rmsNorm(o, emb, ly.enorm, eps, true, .bfloat16);
        const hn = try fwd.rmsNorm(o, prev_hidden, ly.hnorm, eps, true, .bfloat16);
        const eh_in = try o.concat(&.{ en, hn }, 1);
        const res = try fwd.linearF32(o, eh_in, ly.eh_proj, false);
        return fwd.forwardLayer(o, self.gpa, &m.config, &ly.block, res, layer_state, pos, null, null);
    }

    /// Computes `[T, V]` FP32 logits from un-normed FP32 `hidden` via `shared_head.{norm,output}` (`narrow_in = true`).
    pub fn computeLogits(self: *const Drafter, o: *Ops, m: *step5_model.Model, k: usize, hidden: Arr) !Arr {
        const ly = &self.layers[k];
        const normed = try fwd.rmsNorm(o, hidden, ly.shared_head_norm, m.config.rms_norm_eps, true, .bfloat16);
        return fwd.linearF32(o, normed, ly.shared_head_out, false);
    }

    /// Drafts up to `max_drafts` (`1..=num_layers`) tokens from pending `t1` and target un-normed FP32 `h_target`.
    /// Read-only on `state`: tentative ring writes during steps `0..n_draft` are restored bit-for-bit on exit.
    pub fn draftBlock(
        self: *const Drafter,
        m: *step5_model.Model,
        state: *MtpRequestState,
        t1: u32,
        h_target: ?Arr,
        max_drafts: usize,
    ) !Draft {
        return self.draftBlockInternal(m, state, t1, h_target, max_drafts, null);
    }

    /// Oracle/test seam: `draftBlock` additionally capturing per-step un-normed FP32 hidden `[1, H]` and FP32 logits `[1, V]`.
    pub fn draftBlockDebug(
        self: *const Drafter,
        m: *step5_model.Model,
        state: *MtpRequestState,
        t1: u32,
        h_target: ?Arr,
        max_drafts: usize,
        captures: []StepCapture,
    ) !Draft {
        return self.draftBlockInternal(m, state, t1, h_target, max_drafts, captures);
    }

    fn draftBlockInternal(
        self: *const Drafter,
        m: *step5_model.Model,
        state: *MtpRequestState,
        t1: u32,
        h_target: ?Arr,
        max_drafts: usize,
        captures: ?[]StepCapture,
    ) !Draft {
        const n_draft = @min(max_drafts, @min(self.num_layers, state.num_layers));
        if (n_draft == 0) return error.Step5MtpNoLayers;

        const h_row_src: Arr = if (h_target) |ht| blk: {
            if (ht.ctx == null) break :blk (if (state.has_tail[0]) state.tail_h[0] else null) orelse return error.Step5MtpNoHandover;
            break :blk ht;
        } else (if (state.has_tail[0]) state.tail_h[0] else null) orelse return error.Step5MtpNoHandover;

        const ids_out = try self.gpa.alloc(u32, n_draft + 1);
        errdefer self.gpa.free(ids_out);
        const conf_out = try self.gpa.alloc(f32, n_draft);
        errdefer self.gpa.free(conf_out);
        ids_out[0] = t1;

        var prev_rows = mlx.mlx_array_new();
        defer if (prev_rows.ctx != null) {
            _ = mlx.mlx_array_free(prev_rows);
        };
        {
            var o0: Ops = .{ .s = m.s };
            defer o0.deinit();
            const sh = mlx.getShape(h_row_src);
            const h_2d = if (sh.len == 2)
                h_row_src
            else if (sh.len == 1)
                try o0.reshape(h_row_src, &.{ 1, sh[0] })
            else
                return error.Step5MtpShapeMismatch;
            const rows_in = mlx.getShape(h_2d)[0];
            const last = if (rows_in > 1) try o0.slice(h_2d, 0, rows_in - 1, rows_in) else h_2d;
            prev_rows = try o0.result(try o0.cast(last, .float32));
        }

        if (captures) |caps| {
            for (caps) |*c| c.* = .{};
        }
        errdefer if (captures) |caps| {
            for (caps) |*c| c.deinit();
        };

        for (0..n_draft) |k| {
            const prev_len: usize = @intCast(mlx.getShape(prev_rows)[0]);
            const r: usize = prev_len + @as(usize, @intFromBool(k > 0 and state.has_tail[k]));
            const sl = &state.layers[k].sliding;
            const pos0 = sl.pos;
            // Capture BEFORE `ok` so `defer ok.deinit()` releases every ref to `sl` BEFORE `save.restore` writes in place!
            var save = try RingTailSave.capture(sl, r, m.s);
            defer save.restore(sl, m.s);
            {
                var ok: Ops = .{ .s = m.s };
                defer ok.deinit();

                const step_h: Arr = if (k > 0 and state.has_tail[k])
                    try ok.concat(&.{ state.tail_h[k].?, prev_rows }, 0)
                else
                    prev_rows;
                const step_ids = ids_out[k + 1 - r .. k + 1];

                const h_k = try self.forwardLayerStep(&ok, m, k, step_ids, step_h, &state.layers[k], pos0);
                const h_last = if (r > 1) try ok.slice(h_k, 0, ci(r - 1), ci(r)) else h_k;
                const logits = try self.computeLogits(&ok, m, k, h_last);

                const pick = try argmaxAndConf(&ok, logits, m.config.vocab_size);
                ids_out[k + 1] = pick.id;
                conf_out[k] = pick.conf;

                if (captures) |caps| if (k < caps.len) {
                    caps[k].hidden = try ok.result(h_last);
                    caps[k].logits = try ok.result(logits);
                };

                if (k + 1 < n_draft) {
                    try mlx.check(mlx.mlx_array_eval(h_k));
                    const next_prev = try ok.result(h_k);
                    _ = mlx.mlx_array_free(prev_rows);
                    prev_rows = next_prev;
                }
            }
        }

        return .{
            .gpa = self.gpa,
            .ids = ids_out,
            .conf = conf_out,
            .n = n_draft,
        };
    }

    /// Batched MTP draft across `N = states.len` concurrent speculative requests (`1 <= N <= max_batch_slots`):
    /// shares every MTP layer's projection & `shared_head` weight read once across all `N` requests per step.
    /// Read-only on every `states[i]`.
    pub fn draftBatch(
        self: *const Drafter,
        m: *step5_model.Model,
        states: []*MtpRequestState,
        t1s: []const u32,
        h_targets: []const Arr,
        max_drafts: usize,
        out_drafts: []Draft,
    ) !void {
        const n = states.len;
        if (n == 0 or n > max_batch_slots or t1s.len != n or h_targets.len != n or out_drafts.len != n) {
            return error.Step5RowsWidth;
        }
        const n_draft = @min(max_drafts, self.num_layers);
        if (n_draft == 0) return error.Step5MtpNoLayers;
        if (n == 1) {
            out_drafts[0] = try self.draftBlock(m, states[0], t1s[0], h_targets[0], n_draft);
            return;
        }
        for (states, 0..) |st, i| {
            if (st.num_layers < n_draft) return error.Step5MtpNoLayers;
            for (states[0..i]) |other| if (other == st) return error.Step5RowsSameRequest;
        }

        var made: usize = 0;
        errdefer for (out_drafts[0..made]) |*d| d.deinit();
        for (0..n) |i| {
            const ids = try self.gpa.alloc(u32, n_draft + 1);
            errdefer self.gpa.free(ids);
            const conf = try self.gpa.alloc(f32, n_draft);
            ids[0] = t1s[i];
            out_drafts[i] = .{ .gpa = self.gpa, .ids = ids, .conf = conf, .n = n_draft };
            made = i + 1;
        }

        // Per-slot `prev_rows[i]` carries step `k-1`'s output `[r_i, H]` FP32 (starts as `[1, H]` `h_targets[i]`).
        var prev_rows: [max_batch_slots]Arr = @splat(none);
        defer for (prev_rows[0..n]) |a| if (a.ctx != null) {
            _ = mlx.mlx_array_free(a);
        };
        {
            var o0: Ops = .{ .s = m.s };
            defer o0.deinit();
            for (0..n) |i| {
                const ht = h_targets[i];
                const sh = mlx.getShape(ht);
                const h_2d = if (sh.len == 2) ht else if (sh.len == 1) try o0.reshape(ht, &.{ 1, sh[0] }) else return error.Step5MtpShapeMismatch;
                const rows_in = mlx.getShape(h_2d)[0];
                const last = if (rows_in > 1) try o0.slice(h_2d, 0, rows_in - 1, rows_in) else h_2d;
                prev_rows[i] = try o0.result(try o0.cast(last, .float32));
            }
        }

        for (0..n_draft) |k| {
            var ok: Ops = .{ .s = m.s };
            defer ok.deinit();

            const max_total = max_batch_slots * max_layers;
            var flat_ids: [max_total]u32 = undefined;
            var flat_pos: [max_total]c_int = undefined;
            var row_offs: [max_batch_slots]usize = undefined;
            var row_lens: [max_batch_slots]usize = undefined;
            var h_parts: [max_batch_slots]Arr = undefined;
            var total_rows: usize = 0;

            for (0..n) |i| {
                const st = states[i];
                const sh_i: Arr = if (k > 0 and st.has_tail[k])
                    try ok.concat(&.{ st.tail_h[k].?, prev_rows[i] }, 0)
                else
                    prev_rows[i];
                const r_i: usize = @intCast(mlx.getShape(sh_i)[0]);
                row_offs[i] = total_rows;
                row_lens[i] = r_i;
                h_parts[i] = sh_i;

                const slice_ids = out_drafts[i].ids[k + 1 - r_i .. k + 1];
                @memcpy(flat_ids[total_rows .. total_rows + r_i], slice_ids);
                const pos0 = st.layers[k].sliding.pos;
                for (0..r_i) |j| flat_pos[total_rows + j] = ci(pos0 + j);
                total_rows += r_i;
            }

            const batched_h = try ok.concat(h_parts[0..n], 0);
            const ly = &self.layers[k];
            const eps = m.config.rms_norm_eps;
            const emb = try self.embedBf16(&ok, m, flat_ids[0..total_rows]);
            const en = try fwd.rmsNorm(&ok, emb, ly.enorm, eps, true, .bfloat16);
            const hn = try fwd.rmsNorm(&ok, batched_h, ly.hnorm, eps, true, .bfloat16);
            const eh_in = try ok.concat(&.{ en, hn }, 1);
            const res = try fwd.linearF32(&ok, eh_in, ly.eh_proj, false);

            const attn_in = try fwd.preAttn(&ok, &m.config, &ly.block, res, null);
            const attn_out = try self.forwardAttnBatched(
                &ok,
                m,
                k,
                attn_in,
                states,
                row_offs[0..n],
                row_lens[0..n],
                flat_pos[0..total_rows],
            );
            const mid = try fwd.postAttn(&ok, &m.config, &ly.block, res, attn_out, null);
            const mlp_out = try fwd.forwardDenseMlp(&ok, mid.ffn_in, ly.block.ffn.dense, m.config.swigluLimit(ly.block.idx), null);
            const h_k_all = try ok.binary(.add, mid.residual_mid, try ok.cast(mlp_out, .float32));

            // Slice each request's last row -> batched shared_head projection + single GPU sync.
            var last_parts: [max_batch_slots]Arr = undefined;
            for (0..n) |i| {
                const end_r = row_offs[i] + row_lens[i];
                last_parts[i] = try ok.slice(h_k_all, 0, ci(end_r - 1), ci(end_r));
            }
            const h_last_batch = try ok.concat(last_parts[0..n], 0);
            const logits_batch = try self.computeLogits(&ok, m, k, h_last_batch);

            const am = try ok.slot();
            try mlx.check(mlx.mlx_argmax_axis(am, logits_batch, 1, false, ok.s));
            const best = try ok.contiguous(try ok.cast(am.*, .uint32));
            const conf = try ok.contiguous(try softmaxMaxBatch(&ok, logits_batch));
            const vec = mlx.mlx_vector_array_new_data(&[_]Arr{ best, conf }, 2);
            defer _ = mlx.mlx_vector_array_free(vec);
            try mlx.check(mlx.mlx_eval(vec));
            const best_host = try mlx.hostResult(u32, best, m.config.vocab_size);
            const conf_host = try mlx.hostResult(f32, conf, null);
            for (0..n) |i| {
                out_drafts[i].ids[k + 1] = best_host[i];
                out_drafts[i].conf[k] = conf_host[i];
            }

            if (k + 1 < n_draft) {
                for (0..n) |i| {
                    const part = try ok.slice(h_k_all, 0, ci(row_offs[i]), ci(row_offs[i] + row_lens[i]));
                    const next_i = try ok.result(part);
                    _ = mlx.mlx_array_free(prev_rows[i]);
                    prev_rows[i] = next_i;
                }
            }
        }
    }

    /// Batched QKV + per-row RoPE + per-request read-only sliding attention + batched headGate + `o_proj`.
    fn forwardAttnBatched(
        self: *const Drafter,
        o: *Ops,
        m: *step5_model.Model,
        k: usize,
        normed: Arr,
        states: []*MtpRequestState,
        row_offs: []const usize,
        row_lens: []const usize,
        positions: []const c_int,
    ) !Arr {
        const cfg = &m.config;
        const ly = &self.layers[k].block;
        const attn = ly.attn;
        const n = states.len;
        const total_t = positions.len;
        const hq: usize = cfg.num_attention_heads;
        const g: usize = cfg.num_attention_groups;
        const d: usize = cfg.head_dim;
        const rot_span: usize = cfg.rotarySpan(ly.idx);
        const half: usize = rot_span / 2;
        const eps = cfg.rms_norm_eps;
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(d)));
        const use_gpu = fwd.kernels_on and mlx.streamIsGpu(o.s);
        const window: usize = cfg.sliding_window;

        // 1. Batched QKV + QK-Norm + per-row NeoX RoPE across all `total_t` rows.
        var q: Arr = undefined;
        var kv_k: Arr = undefined;
        var kv_v: Arr = undefined;
        if (use_gpu) {
            if (attn.qkv) |qkv_w| {
                const qkv = try fwd.linearBf16(o, normed, .{ .w = qkv_w });
                const res = try step5_rope.qknormRopePerRow(
                    o.s,
                    try o.contiguous(qkv),
                    attn.q_norm,
                    attn.k_norm,
                    ly.attn_inv_freq,
                    positions,
                    ci(hq),
                    ci(g),
                    ci(d),
                    ci(half),
                    eps,
                );
                q = try o.own(res.q);
                kv_k = try o.own(res.k);
                kv_v = try o.own(res.v);
            } else {
                const q_raw = try fwd.linearBf16(o, normed, attn.q);
                var k_raw: Arr = undefined;
                var v_raw: Arr = undefined;
                if (attn.kv_packed) |kv_w| {
                    const kv_all = try fwd.linearBf16(o, normed, .{ .w = kv_w });
                    const kv_cols = ci(g * d);
                    k_raw = try o.slice(kv_all, 1, 0, kv_cols);
                    v_raw = try o.slice(kv_all, 1, kv_cols, kv_cols * 2);
                } else {
                    k_raw = try fwd.linearBf16(o, normed, attn.k);
                    v_raw = try fwd.linearBf16(o, normed, attn.v);
                }
                q = try o.own(try step5_rope.headNormRope(o.s, try o.contiguous(q_raw), attn.q_norm, ly.attn_inv_freq, positions, true, ci(hq), ci(d), ci(half), eps));
                kv_k = try o.own(try step5_rope.headNormRope(o.s, try o.contiguous(k_raw), attn.k_norm, ly.attn_inv_freq, positions, true, ci(g), ci(d), ci(half), eps));
                kv_v = try o.reshape(v_raw, &.{ ci(total_t), ci(g), ci(d) });
            }
        } else {
            const q_raw = try o.reshape(try fwd.linearBf16(o, normed, attn.q), &.{ ci(total_t), ci(hq), ci(d) });
            const k_raw = try o.reshape(try fwd.linearBf16(o, normed, attn.k), &.{ ci(total_t), ci(g), ci(d) });
            const v_raw = try o.reshape(try fwd.linearBf16(o, normed, attn.v), &.{ ci(total_t), ci(g), ci(d) });
            const qn = try rmsNorm3dRef(o, q_raw, attn.q_norm, eps);
            const kn = try rmsNorm3dRef(o, k_raw, attn.k_norm, eps);
            var q_parts: [max_batch_slots * max_layers]Arr = undefined;
            var k_parts: [max_batch_slots * max_layers]Arr = undefined;
            for (0..total_t) |r| {
                const ri: c_int = @intCast(r);
                q_parts[r] = try neoxRopeRef(o, self.gpa, try o.slice(qn, 0, ri, ri + 1), ly.attn_inv_freq, @intCast(positions[r]), rot_span);
                k_parts[r] = try neoxRopeRef(o, self.gpa, try o.slice(kn, 0, ri, ri + 1), ly.attn_inv_freq, @intCast(positions[r]), rot_span);
            }
            q = try o.concat(q_parts[0..total_t], 0);
            kv_k = try o.concat(k_parts[0..total_t], 0);
            kv_v = v_raw;
        }

        // 2. Per-request read-only sliding attention (`prior + new_kv`, never mutating `states[i]`).
        var req_outs: [max_batch_slots]Arr = undefined;
        for (0..n) |i| {
            var ro: Ops = .{ .s = o.s };
            defer ro.deinit();
            const r0 = row_offs[i];
            const t_i = row_lens[i];
            const qi = try ro.slice(q, 0, ci(r0), ci(r0 + t_i));
            const ki = try ro.slice(kv_k, 0, ci(r0), ci(r0 + t_i));
            const vi = try ro.slice(kv_v, 0, ci(r0), ci(r0 + t_i));
            const sl = &states[i].layers[k].sliding;
            const cur_kv = try fwd.roundTripQuantKv(&ro, ki, vi, sl);
            var k_all = cur_kv.k;
            var v_all = cur_kv.v;
            var p0: usize = 0;
            if (sl.pos > 0 and window > 1) {
                const prior = try sl.readBf16(&ro, true);
                const live = sl.liveLen();
                const keep = @min(live, window - 1);
                const drop = live - keep;
                const pk = if (drop > 0) try ro.slice(prior.k, 0, ci(drop), ci(live)) else prior.k;
                const pv = if (drop > 0) try ro.slice(prior.v, 0, ci(drop), ci(live)) else prior.v;
                k_all = try ro.concat(&.{ pk, cur_kv.k }, 0);
                v_all = try ro.concat(&.{ pv, cur_kv.v }, 0);
                p0 = keep;
            }
            const out_i = if (use_gpu and step5_attn.applies(ro.s, qi, k_all, v_all))
                try ro.own(try step5_attn.slidingRange(ro.s, try ro.contiguous(qi), try ro.contiguous(k_all), try ro.contiguous(v_all), ci(p0), ci(window), scale))
            else
                try fwd.slidingAttnRef(&ro, self.gpa, qi, k_all, v_all, ci(p0), ci(window), scale);
            req_outs[i] = try o.own(try ro.result(out_i));
        }
        const attn_out_3d = try o.concat(req_outs[0..n], 0);

        // 3. Batched head-wise sigmoid gate + `o_proj`.
        var o_in: Arr = undefined;
        if (cfg.use_head_wise_attn_gate) {
            const g_lin = attn.g orelse return error.Step5MissingHeadGate;
            const g_logits = try fwd.linearBf16(o, normed, g_lin);
            if (use_gpu and step5_norm.headGateApplies(o.s, attn_out_3d, g_logits)) {
                o_in = try o.own(try step5_norm.headGate(o.s, try o.contiguous(attn_out_3d), try o.contiguous(g_logits)));
            } else {
                const gate = try o.reshape(try o.cast(try o.unary(.sigmoid, try o.cast(g_logits, .float32)), .bfloat16), &.{ ci(total_t), ci(hq), 1 });
                o_in = try o.reshape(try o.binary(.mul, attn_out_3d, gate), &.{ ci(total_t), ci(hq * d) });
            }
        } else {
            o_in = try o.reshape(attn_out_3d, &.{ ci(total_t), ci(hq * d) });
        }
        return fwd.linearBf16(o, o_in, attn.o);
    }
};

// ── Exact Billing Helpers (step5_bill.zig / step5_load.zig) ──────────────────────────────────────

/// Exact pool-classed bytes of one `MtpRequestState` after `reserve()` (delegates to MLX-free `step5_bill`).
pub fn drafterStateBytes(c: *const step5_config.Config, kv_bits: u64) u64 {
    return @import("step5_bill.zig").drafterStateBytes(c, kv_bits);
}

/// Exact stored weight bytes of all MTP layers present in `w` (detects MTP layer indices via `eh_proj.{weight,trellis}`,
/// summing every `model.layers.{L}.*` tensor in `w` for those indices). Returns 0 when no MTP weights exist.
pub fn drafterResidentBytes(w: *const model_weights.Weights) u64 {
    var mtp_layers: [max_layers]u32 = undefined;
    var n_mtp: usize = 0;
    var it1 = w.map.iterator();
    while (it1.next()) |e| {
        const key = e.key_ptr.*;
        if (mtpLayerFromEhProj(key)) |l| {
            var dup = false;
            for (mtp_layers[0..n_mtp]) |prev| if (prev == l) {
                dup = true;
                break;
            };
            if (!dup and n_mtp < max_layers) {
                mtp_layers[n_mtp] = l;
                n_mtp += 1;
            }
        }
    }
    if (n_mtp == 0) return 0;

    var total: u64 = 0;
    var it2 = w.map.iterator();
    while (it2.next()) |e| {
        const l = parseLayerPrefix(e.key_ptr.*) orelse continue;
        for (mtp_layers[0..n_mtp]) |ml| if (ml == l) {
            total +|= ssm_cache.arrayBytes(e.value_ptr.*);
            break;
        };
    }
    return total;
}

/// Additional resident bytes owned by `Drafter` beyond checkpoint tensors (packed BF16 QKV + RoPE `inv_freq`).
pub fn drafterPackedBytes(c: *const step5_config.Config, is_stq_trunk: bool) u64 {
    const n_mtp: u64 = @min(@as(u64, c.num_nextn_predict_layers), max_layers);
    if (n_mtp == 0) return 0;
    const inv_b = @as(u64, c.head_dim / 2) * f32b;
    if (is_stq_trunk) return inv_b;
    const qkv_rows: u64 = @as(u64, c.qSize()) + 2 * @as(u64, c.kvSize());
    return inv_b +| n_mtp *| qkv_rows *| @as(u64, c.hidden_size) *| bf16b;
}

// ── Internal Helpers ─────────────────────────────────────────────────────────────────────────────

/// Saves only the `<= 3` sliding ring slots that `draftBlock`'s tentative `append` overwrites, then restores
/// them bit-for-bit on `defer` (zero extra ring allocation, safe even while an outer `mark()` is active).
const RingTailSave = struct {
    old_pos: usize = 0,
    start_slot: usize = 0,
    first: usize = 0,
    rem: usize = 0,
    saved: bool = false,
    part1: [6]?Arr = @splat(null),
    part2: [6]?Arr = @splat(null),

    fn capture(sl: *const step5_store.SlidingState, count: usize, s: mlx.mlx_stream) !RingTailSave {
        var out: RingTailSave = .{ .old_pos = sl.pos };
        if (sl.pos == 0 or sl.pos + count <= sl.window) return out;

        const save_n = @min(count, sl.window);
        const start_slot = sl.pos % sl.window;
        const first = @min(save_n, sl.window - start_slot);
        const rem = save_n - first;
        out.start_slot = start_slot;
        out.first = first;
        out.rem = rem;
        out.saved = true;
        errdefer out.freeAll();

        const srcs = slidingBlocks(sl);
        for (srcs, 0..) |opt, i| {
            const b = opt orelse continue;
            const cols = mlx.getShape(b)[1];
            out.part1[i] = try copyRows(b, start_slot, start_slot + first, cols, s);
            if (rem > 0) out.part2[i] = try copyRows(b, 0, rem, cols, s);
        }
        // Materialize saved slices before `forwardLayerStep` overwrites `sl` in place so `sl` remains sole.
        var eval_buf: [12]Arr = undefined;
        var en: usize = 0;
        for (0..6) |i| {
            if (out.part1[i]) |a| {
                eval_buf[en] = a;
                en += 1;
            }
            if (out.part2[i]) |a| {
                eval_buf[en] = a;
                en += 1;
            }
        }
        if (en > 0) {
            const vec = mlx.mlx_vector_array_new_data(&eval_buf, en);
            defer _ = mlx.mlx_vector_array_free(vec);
            try mlx.check(mlx.mlx_eval(vec));
        }
        return out;
    }

    fn restore(self: *RingTailSave, sl: *step5_store.SlidingState, s: mlx.mlx_stream) void {
        defer self.freeAll();
        if (self.saved) {
            const dsts = slidingBlockPtrs(sl);
            for (0..6) |i| {
                const dst_slot = dsts[i];
                const full = dst_slot.* orelse continue;
                const sh_ref = mlx.getShape(full);
                const sh = [2]c_int{ sh_ref[0], sh_ref[1] };
                if (self.part1[i]) |p1| {
                    step5_store.writeFixedAt(dst_slot, p1, self.start_slot, &sh, s) catch {};
                }
                if (self.part2[i]) |p2| {
                    step5_store.writeFixedAt(dst_slot, p2, 0, &sh, s) catch {};
                }
            }
        }
        sl.pos = self.old_pos;
    }

    fn freeAll(self: *RingTailSave) void {
        for (&self.part1) |*p| freeOpt(p);
        for (&self.part2) |*p| freeOpt(p);
        self.saved = false;
    }
};

fn copyRows(b: Arr, row0: usize, row1: usize, cols: c_int, s: mlx.mlx_stream) !Arr {
    var view = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(view);
    try mlx.check(mlx.mlx_slice(&view, b, &[_]c_int{ ci(row0), 0 }, 2, &[_]c_int{ ci(row1), cols }, 2, &[_]c_int{ 1, 1 }, 2, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    // Cooler's `mlx_copy` is a zero-copy share; `copyOwned` makes an independent copy so `b` stays sole and uncorrupted.
    try mlx.check(if (mlx.engine.isOurs(view)) mlx.engine.copyOwned(&out, view) else mlx.mlx_copy(&out, view, s));
    return out;
}

const Pick = struct { id: u32, conf: f32 };

fn argmaxAndConf(o: *Ops, logits: Arr, vocab_size: u32) !Pick {
    const am = try o.slot();
    try mlx.check(mlx.mlx_argmax_axis(am, logits, 1, false, o.s));
    const best = try o.contiguous(try o.cast(am.*, .uint32));
    const conf = try o.contiguous(try softmaxMaxBatch(o, logits));
    const vec = mlx.mlx_vector_array_new_data(&[_]Arr{ best, conf }, 2);
    defer _ = mlx.mlx_vector_array_free(vec);
    try mlx.check(mlx.mlx_eval(vec));
    const best_host = try mlx.hostResult(u32, best, vocab_size);
    const conf_host = try mlx.hostResult(f32, conf, null);
    return .{ .id = best_host[0], .conf = conf_host[0] };
}

/// Computes `max(softmax(logits, axis=-1))` in FP32 for `[B, V]` logits -> `[B]` F32.
fn softmaxMaxBatch(o: *Ops, logits: Arr) !Arr {
    const lf = if (mlx.mlx_array_dtype(logits) == .float32) logits else try o.cast(logits, .float32);
    const max_v = try o.slot();
    try mlx.check(mlx.mlx_max_axis(max_v, lf, 1, true, o.s));
    const shifted = try o.binary(.sub, lf, max_v.*);
    const exps = try o.unary(.exp, shifted);
    const sum_exp = try o.reduce(exps, 1, false, false);
    return o.binary(.div, try o.scalar(1.0, .float32), sum_exp);
}

fn rmsNorm3dRef(o: *Ops, x: Arr, w: Arr, eps: f32) !Arr {
    const xf = try o.cast(x, .float32);
    const mean_sq = try o.reduce(try o.binary(.mul, xf, xf), -1, true, true);
    const inv = try o.unary(.rsqrt, try o.binary(.add, mean_sq, try o.scalar(eps, .float32)));
    const wf = try o.binary(.add, try o.cast(w, .float32), try o.scalar(1.0, .float32));
    return o.cast(try o.binary(.mul, try o.binary(.mul, xf, inv), wf), .bfloat16);
}

fn neoxRopeRef(o: *Ops, gpa: std.mem.Allocator, x: Arr, inv_freq: Arr, pos0: usize, rot_span: usize) !Arr {
    const sh = mlx.getShape(x);
    const t: usize = @intCast(sh[0]);
    const d: usize = @intCast(sh[2]);
    const half = rot_span / 2;
    if (half == 0) return x;

    const inv_c = try o.contiguous(try o.cast(inv_freq, .float32));
    try mlx.check(mlx.mlx_array_eval(inv_c));
    const inv_d = (mlx.mlx_array_data_float32(inv_c) orelse return error.HostRead)[0..half];

    const cos_host = try gpa.alloc(f32, t * half);
    defer gpa.free(cos_host);
    const sin_host = try gpa.alloc(f32, t * half);
    defer gpa.free(sin_host);
    for (0..t) |ti| {
        const p: f32 = @floatFromInt(pos0 + ti);
        for (0..half) |i| {
            const ang = p * inv_d[i];
            cos_host[ti * half + i] = bf16Round(@cos(ang));
            sin_host[ti * half + i] = bf16Round(@sin(ang));
        }
    }
    const cos_b = try o.own(try mlx.newData(cos_host.ptr, &.{ ci(t), 1, ci(half) }, .float32));
    const sin_b = try o.own(try mlx.newData(sin_host.ptr, &.{ ci(t), 1, ci(half) }, .float32));

    const real = try o.cast(try o.slice(x, 2, 0, ci(half)), .float32);
    const imag = try o.cast(try o.slice(x, 2, ci(half), ci(rot_span)), .float32);
    const r0 = try o.cast(try o.binary(.sub, try o.binary(.mul, real, cos_b), try o.binary(.mul, imag, sin_b)), .bfloat16);
    const r1 = try o.cast(try o.binary(.add, try o.binary(.mul, real, sin_b), try o.binary(.mul, imag, cos_b)), .bfloat16);
    if (rot_span == d) return o.concat(&.{ r0, r1 }, 2);
    return o.concat(&.{ r0, r1, try o.slice(x, 2, ci(rot_span), ci(d)) }, 2);
}

fn bf16Round(x: f32) f32 {
    const bits: u32 = @bitCast(x);
    if ((bits & 0x7FFF_FFFF) > 0x7F80_0000) return x;
    const lsb = (bits >> 16) & 1;
    return @bitCast((bits +% 0x7FFF +% lsb) & 0xFFFF_0000);
}

fn layerPresent(w: *const model_weights.Weights, l: usize) bool {
    var buf: [128]u8 = undefined;
    const w_name = std.fmt.bufPrint(&buf, "model.layers.{d}.eh_proj.weight", .{l}) catch return false;
    if (w.get(w_name) != null) return true;
    const t_name = std.fmt.bufPrint(&buf, "model.layers.{d}.eh_proj.trellis", .{l}) catch return false;
    return w.get(t_name) != null;
}

fn dropWeight(w: *model_weights.Weights, comptime fmt: []const u8, args: anytype) void {
    var buf: [160]u8 = undefined;
    const name = std.fmt.bufPrint(&buf, fmt, args) catch return;
    w.drop(name);
}

fn mtpLayerFromEhProj(key: []const u8) ?u32 {
    if (!std.mem.endsWith(u8, key, ".eh_proj.weight") and !std.mem.endsWith(u8, key, ".eh_proj.trellis")) return null;
    return parseLayerPrefix(key);
}

fn parseLayerPrefix(key: []const u8) ?u32 {
    if (!std.mem.startsWith(u8, key, "model.layers.")) return null;
    const rest = key["model.layers.".len..];
    const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return null;
    return std.fmt.parseInt(u32, rest[0..dot], 10) catch null;
}

fn getReq(w: *const model_weights.Weights, comptime fmt: []const u8, args: anytype) !Arr {
    var buf: [160]u8 = undefined;
    const name = std.fmt.bufPrint(&buf, fmt, args) catch return error.Step5WeightName;
    return w.get(name) orelse {
        if (!builtin.is_test) log.err("step5_vl: the pack has no MTP tensor {s}\n", .{name});
        return error.Step5MtpTensorMissing;
    };
}

fn freeOpt(slot: *?Arr) void {
    if (slot.*) |a| {
        _ = mlx.mlx_array_free(a);
        slot.* = null;
    }
}

fn bufPoolBytes(a: ?Arr) u64 {
    const arr = a orelse return 0;
    if (arr.ctx == null) return 0;
    return pool_class.poolBytes(@intCast(ssm_cache.arrayBytes(arr)));
}

fn slidingBlocks(sl: *const step5_store.SlidingState) [6]?Arr {
    if (!sl.kv_cfg.isQuant()) return .{ sl.k_bf16, sl.v_bf16, null, null, null, null };
    return .{ sl.k_q, sl.v_q, sl.k_s, sl.k_b, sl.v_s, sl.v_b };
}

fn slidingBlockPtrs(sl: *step5_store.SlidingState) [6]*?Arr {
    if (!sl.kv_cfg.isQuant()) return .{ &sl.k_bf16, &sl.v_bf16, &sl.k_s, &sl.k_b, &sl.v_s, &sl.v_b };
    return .{ &sl.k_q, &sl.v_q, &sl.k_s, &sl.k_b, &sl.v_s, &sl.v_b };
}
