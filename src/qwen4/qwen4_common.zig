//! Shared Tier 0 leaf for Flash-Next (`qwen4_exp`) forward modules: diagnostics, standins, trace,
//! verify/row counters, MLX closure helpers, M-RoPE/YaRN helpers, and host-safe MTP KV quant policy.
//! Imports only shared `src/` modules — never any sibling `src/qwen4/*.zig`.

var fc_q8_env: ?bool = null;

pub fn fcQ8Enabled() bool {
    return @import("../mtp_gate.zig").envEnabled(&fc_q8_env, "SUSHI_QWEN4_MTP_FC_Q8");
}

const std = @import("std");
const shared_cell = @import("../shared_cell.zig");
const mlx = @import("../tensor.zig");
const loop_ops = @import("../tensor/loop_ops.zig");
const trunk_mod = @import("../trunk.zig");
const trunk_stq = @import("../trunk_stq.zig");
const sushi_trellis = @import("sushi_trellis");
const Linear = @import("../linear.zig").Linear;
const kv_quant = @import("../kv_quant.zig");
const moe_gqmv = @import("../moe_gqmv.zig");
const arch_config = @import("../arch/config.zig");
const ModelConfig = @import("../model.zig").ModelConfig;

const Trunk = trunk_mod.Trunk;
const KVCache = trunk_mod.KVCache;
const SSMCacheEntry = trunk_mod.SSMCacheEntry;
const KVQuantConfig = kv_quant.KVQuantConfig;
const QsaHeadMarkSet = trunk_mod.QsaHeadMarkSet;
const ProfClock = trunk_mod.ProfClock;
const constTableAs = trunk_mod.constTableAs;
const decodeRowsProjection = trunk_mod.decodeRowsProjection;
const diagEnvOn = trunk_mod.diagEnvOn;
const diagEnvOnCached = trunk_mod.diagEnvOnCached;
const log = trunk_mod.log;
const ropeAngleRows = trunk_mod.ropeAngleRows;
const scalarOf = trunk_mod.scalarOf;
const verifyJoinedProjection = trunk_mod.verifyJoinedProjection;
const VerifyProjectionKind = trunk_mod.VerifyProjectionKind;

/// Maximum summed decode/verify tokens eligible for joined projections and a single joined lm_head projection
/// on Sushi Cooler (64 on M5 NAX, 32 on SIMD).
pub const JOIN_LMHEAD_MAX_ROWS: c_int = 64;
pub const SIMD_JOINED_MAX_ROWS: c_int = 32;

/// Joined-row ceiling on Sushi Cooler: 64 on NAX, 32 on SIMD.
pub inline fn joinedMaxRows(_: mlx.mlx_stream) c_int {
    return if (sushi_trellis.device.current().has(.matrix_g17)) JOIN_LMHEAD_MAX_ROWS else SIMD_JOINED_MAX_ROWS;
}

// ── Shared instrumentation counters & test seams ──

pub var qwen4_mtp_head_graphs: usize = 0;
pub var mtp_verify_moe_group_graphs: u64 = 0;
pub var mtp_verify_moe_group_last_ops: u64 = 0;
pub var mtp_head_force_batched_override: ?bool = null;
pub var mtp_verify_gdn_rows_calls: u64 = 0;
pub var mtp_verify_gdn_output_calls: u64 = 0;
pub var mtp_verify_lmhead_rows_calls: u64 = 0;
pub var qwen4_rows_logged: bool = false;
pub var verify_fault_after_ple_row: ?usize = null;
pub var qwen4_batched_ladder_engaged = false;
/// One-shot `[batched-prefill]` engaged line for packed multi-prompt prefill (`forwardQwen4PrefillRows`).
pub var qwen4_packed_prefill_logged: bool = false;
/// One-shot `[qwen4-macro]` engaged line (`qwen4_macro.forward`).
pub var qwen4_macro_logged: bool = false;

/// Cross-unit shared Qwen4 trace, standin, env-cache, and verify-row counters (`qwen4_forward.o` <-> `qwen4_attn.o`).
pub const SharedState = struct {
    qwen4_trace: ?*Qwen4Trace = null,
    standin_cached: ?Standin = null,
    qwen4_standin_override: if (@import("build_options").test_seams) ?Standin else void = if (@import("build_options").test_seams) null else {},
    qwen4_no_pooled_env: ?bool = null,
    qwen4_debug_scores_env: ?bool = null,
    qwen4_profile_qsa_env: ?bool = null,
    trellis_rows_joined: u64 = 0,
    mtp_verify_attn_rows_calls: u64 = 0,
    mtp_verify_attn_output_calls: u64 = 0,
    attn_prof_on: ?bool = null,
    attn_prof_active: bool = false,
    attn_prof_clock: ProfClock = undefined,
    attn_prof_ns: [4]u64 = @splat(0),
    attn_prof_layers: u32 = 0,
};

pub const state_cell = shared_cell.SharedOwned(.qwen4_forward, SharedState, "qwen4_common_state", .{});

pub inline fn shared() *SharedState {
    return state_cell.get();
}

// ── Pointers to one MTP head's live runtime (shared with qwen4_store) ──

/// Pointers to one head's live runtime. The tick holds N of these without a module swap.
pub const Qwen4MtpLive = struct {
    cache: *KVCache,
    entry: *SSMCacheEntry,
    seq_offset: *usize,
    pos_base: *c_int,
    qsa_marks: *QsaHeadMarkSet,
};

// ── Host-safe policy helpers ──

/// Batched Qwen4 overlaps graph construction with execution; an explicit setting still wins.
pub fn qwen4DecodeLadderStride(raw: ?[]const u8) u32 {
    return if (raw == null) 4 else Trunk.decodeAsyncLadderStride(raw);
}

pub fn mtpHeadKvQuantEnabled() bool {
    if (comptime @import("build_options").test_seams) if (Trunk.mtpHeadKvQuantOverridePtr().*) |v| return v;
    return Trunk.mtpHeadKvQuantFlag().*;
}

/// The head's KV scheme: dense unless `--mtp-head-kv-quant` is set, then the trunk's.
/// Fixed at load at both construction sites, so a session never mixes schemes and the
/// bill prices the head at THIS scheme, never at a request's kv_quant override.
pub fn qwen4MtpHeadKvConfig(trunk: KVQuantConfig) KVQuantConfig {
    if (mtpHeadKvQuantEnabled()) return trunk;
    return KVQuantConfig.dense;
}

/// Flash-Next decodes concurrent slots as per-row decode ticks of one forward (`forwardQwen4DecodeRows`); a streamed load keeps the padded batch.
pub fn supportsBatchedRows(config: *const ModelConfig) bool {
    return arch_config.is(config, "qwen4") and !config.expert_streaming;
}

/// Pure-config half of "can this arch ride the batched GatedDeltaNet decode kernel?" (`Trunk.forwardMoeBatchedDecode`):
/// a dense GDN trunk with periodic full attention. The server and the scheduler both read it.
pub fn supportsBatchedGdnDecode(config: *const ModelConfig) bool {
    return arch_config.is(config, "qwen4") and config.full_attention_interval > 0;
}

// ── MLX closure helpers ──

pub fn closureIn(input: mlx.mlx_vector_array, i: usize) ?mlx.mlx_array {
    var a = mlx.mlx_array_new();
    if (mlx.mlx_vector_array_get(&a, input, i) != 0) return null;
    return a;
}

// ── YaRN / RoPE & stream helpers ──

/// Average `[B, L, hc*H]` over its `hc` streams into a bf16 `[B, L, H]` tap.
pub fn hcStreamMean(s: mlx.mlx_stream, h: mlx.mlx_array, hc: u32) !mlx.mlx_array {
    const shape = mlx.getShape(h);
    const split = [_]c_int{ shape[0], shape[1], @intCast(hc), @divExact(shape[2], @as(c_int, @intCast(hc))) };
    var streams = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(streams);
    try mlx.check(mlx.mlx_reshape(&streams, h, &split, 4, s));
    var mean = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(mean);
    try mlx.check(mlx.mlx_mean_axis(&mean, streams, 2, false, s));
    var tap = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(tap);
    try mlx.check(mlx.mlx_astype(&tap, mean, .bfloat16, s));
    return tap;
}

pub fn verifyLmHeadProjection(s: mlx.mlx_stream, x: mlx.mlx_array, w: mlx.mlx_array, sc: mlx.mlx_array, bi: mlx.mlx_array, widths: []const c_int) !?mlx.mlx_array {
    return verifyJoinedProjection(s, x, w, sc, bi, widths, .lm_head);
}

/// Extract the exact cos|sin row the stock RoPE kernel computes at `offset`:
/// a [1,1,1,rd] f32 probe with ones in the first half rotates to
/// [cos(theta_p) | sin(theta_p)] — the same floats, not a re-derivation (the
/// angle math inside `mlx_fast_rope` is float regardless of the tensor
/// dtype, so the f32 probe reads it out exactly).
pub fn ropeAngleRow(
    s: mlx.mlx_stream,
    rd: c_int,
    base: mlx.mlx_optional_float,
    freqs: mlx.mlx_array,
    offset: c_int,
    allocator: std.mem.Allocator,
) !mlx.mlx_array {
    return ropeAngleRows(s, rd, base, freqs, offset, 1, allocator, 1.0);
}

/// YaRN mscale on rope'd q and k: multiply by the [head_dim] table
/// (attention_factor on the rotated slice, 1.0 on the pass-through tail).
/// That is the reference's `cos, sin = cos*af, sin*af` — every rotary pair
/// shares one frequency and both of its dims carry it, so scaling the
/// rotation and scaling q/k are the same product. The table MUST be read in
/// the tensors' dtype: an f32 operand promotes the result, and the f32 then
/// rides SDPA → o_proj → residual, upcasting every weight read downstream.
pub fn yarnScaleQK(self: *Trunk, q: *mlx.mlx_array, k: *mlx.mlx_array) !void {
    const ms = try constTableAs(self.yarn.mscale.?, mlx.mlx_array_dtype(q.*), &self.yarn.mscale_cast, self.s);
    var qs = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_multiply(&qs, q.*, ms, self.s));
    _ = mlx.mlx_array_free(q.*);
    q.* = qs;
    var ks = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_multiply(&ks, k.*, ms, self.s));
    _ = mlx.mlx_array_free(k.*);
    k.* = ks;
}

/// YaRN mscale on a rope'd array whose last dim may not be `head_dim`
/// (the QSA indexer is 128-wide / 64 rotated). Slice the first `rope_dims`,
/// multiply by a same-dtype scalar, concat the pass-through tail. NEVER
/// `yarnScaleQK` here: that table is `[head_dim]` (256 on qwen4).
pub fn yarnScaleRotated(self: *Trunk, q: *mlx.mlx_array, rope_dims: c_int) !void {
    const sh = mlx.getShape(q.*);
    const dt = mlx.mlx_array_dtype(q.*);
    const st = [_]c_int{ 1, 1, 1, 1 };
    var rot = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(rot);
    try mlx.check(mlx.mlx_slice(&rot, q.*, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ sh[0], sh[1], sh[2], rope_dims }, 4, &st, 4, self.s));
    var pass = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(pass);
    try mlx.check(mlx.mlx_slice(&pass, q.*, &[_]c_int{ 0, 0, 0, rope_dims }, 4, &[_]c_int{ sh[0], sh[1], sh[2], sh[3] }, 4, &st, 4, self.s));
    const ms = try scalarOf(self.config.yarn_attention_factor, dt, self.s);
    defer _ = mlx.mlx_array_free(ms);
    var scaled = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(scaled);
    try mlx.check(mlx.mlx_multiply(&scaled, rot, ms, self.s));
    const parts = [_]mlx.mlx_array{ scaled, pass };
    const vec = mlx.mlx_vector_array_new_data(&parts, 2);
    defer _ = mlx.mlx_vector_array_free(vec);
    var out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_concatenate_axis(&out, vec, -1, self.s));
    _ = mlx.mlx_array_free(q.*);
    q.* = out;
}

/// The angle row for `offset` in the given rope family, rebuilt when the
/// offset moves (per decode token: 38-of-40 layers hit the cache).
pub fn qkAngleFor(self: *Trunk, family: usize, rd: c_int, base: mlx.mlx_optional_float, freqs: mlx.mlx_array, offset: c_int, mscale: f32) !@import("../trunk_ops.zig").AngleRows {
    return self.qkAngleRowsFor(family, rd, base, freqs, offset, 1, mscale);
}

// ── Trace, standins & profiling diagnostics ──

pub const Qwen4Trace = struct {
    mixed_attn: mlx.mlx_array = .{ .ctx = null },
    inj_attn: mlx.mlx_array = .{ .ctx = null },
    attn_out: mlx.mlx_array = .{ .ctx = null },
    mixed_mlp: mlx.mlx_array = .{ .ctx = null },
    inj_mlp: mlx.mlx_array = .{ .ctx = null },
    mlp_out: mlx.mlx_array = .{ .ctx = null },
    ple_emb: mlx.mlx_array = .{ .ctx = null },
    ple_out: mlx.mlx_array = .{ .ctx = null },
    qsa_mask: mlx.mlx_array = .{ .ctx = null },
    attn3_out: mlx.mlx_array = .{ .ctx = null },
    attn3_input: mlx.mlx_array = .{ .ctx = null },
    q3_raw: mlx.mlx_array = .{ .ctx = null },
    k3_raw: mlx.mlx_array = .{ .ctx = null },
    v3_raw: mlx.mlx_array = .{ .ctx = null },
    q3_rope: mlx.mlx_array = .{ .ctx = null },
    k3_rope: mlx.mlx_array = .{ .ctx = null },
    v3_t: mlx.mlx_array = .{ .ctx = null },
    kv3_k: mlx.mlx_array = .{ .ctx = null },
    kv3_v: mlx.mlx_array = .{ .ctx = null },
    attn3_pre_tail: mlx.mlx_array = .{ .ctx = null },
    gate3: mlx.mlx_array = .{ .ctx = null },
    pub fn set(dst: *mlx.mlx_array, src: mlx.mlx_array) void {
        if (dst.ctx != null) _ = mlx.mlx_array_free(dst.*);
        dst.* = mlx.mlx_array_new();
        _ = mlx.mlx_array_set(dst, src);
    }
    pub fn deinit(self: *Qwen4Trace) void {
        inline for (.{ &self.mixed_attn, &self.inj_attn, &self.attn_out, &self.mixed_mlp, &self.inj_mlp, &self.mlp_out, &self.ple_emb, &self.ple_out, &self.qsa_mask, &self.attn3_out, &self.attn3_input, &self.q3_raw, &self.k3_raw, &self.v3_raw, &self.q3_rope, &self.k3_rope, &self.v3_t, &self.kv3_k, &self.kv3_v, &self.attn3_pre_tail, &self.gate3 }) |f| {
            if (f.ctx != null) _ = mlx.mlx_array_free(f.*);
        }
    }
};

/// QWEN4_STANDIN=gdn,attn,mlp,gdn_recur,gdn_proj,attn_qsa,attn_sdpa,hc,moe_shared,moe_router,moe_gateup,moe_down — replace a block
/// with a free stand-in (a +1 ref of its input / a cached ones array) so the
/// in-situ fwd-ubench reports what that block costs. Diagnostic only.
pub const Standin = packed struct(u16) { gdn: bool = false, attn: bool = false, mlp: bool = false, gdn_recur: bool = false, gdn_proj: bool = false, attn_qsa: bool = false, attn_sdpa: bool = false, hc: bool = false, moe_shared: bool = false, moe_router: bool = false, moe_gateup: bool = false, moe_down: bool = false, _pad: u4 = 0 };

pub fn qwen4Standin() Standin {
    const st = shared();
    if (comptime @import("build_options").test_seams) if (st.qwen4_standin_override) |v| return v;
    if (st.standin_cached) |v| return v;
    var v = Standin{};
    if (std.c.getenv("QWEN4_STANDIN")) |raw| {
        var it = std.mem.splitScalar(u8, std.mem.sliceTo(raw, 0), ',');
        while (it.next()) |tok| {
            if (std.mem.eql(u8, tok, "gdn")) v.gdn = true;
            if (std.mem.eql(u8, tok, "attn")) v.attn = true;
            if (std.mem.eql(u8, tok, "mlp")) v.mlp = true;
            if (std.mem.eql(u8, tok, "gdn_recur")) v.gdn_recur = true;
            if (std.mem.eql(u8, tok, "gdn_proj")) v.gdn_proj = true;
            if (std.mem.eql(u8, tok, "attn_qsa")) v.attn_qsa = true;
            if (std.mem.eql(u8, tok, "attn_sdpa")) v.attn_sdpa = true;
            if (std.mem.eql(u8, tok, "hc")) v.hc = true;
            if (std.mem.eql(u8, tok, "moe_shared")) v.moe_shared = true;
            if (std.mem.eql(u8, tok, "moe_router")) v.moe_router = true;
            if (std.mem.eql(u8, tok, "moe_gateup")) v.moe_gateup = true;
            if (std.mem.eql(u8, tok, "moe_down")) v.moe_down = true;
        }
    }
    st.standin_cached = v;
    return v;
}

/// Forward-pass diagnostics for qwen4_exp. QWEN4_PROFILE_FWD=1 (S 2..16) or
/// =all: per-block GPU ms with a sync per block, never on by default;
/// QWEN4_OPCOUNT=1: FFI op attribution per block, no syncs.
pub var qwen4_stream_f32_env: ?bool = null;

/// Caches for the qwen4 per-layer diagnostic switches: a `getenv` per layer per forward is a libc scan of the environ block.
pub var qwen4_profile_fwd_env: ?bool = null;
pub var expert_defer_sync_env: ?bool = null;
var qwen4_opcount_env: ?bool = null;

pub const Qwen4FwdProf = struct {
    const Block = enum(u8) { ple, hc_read, gdn, attn, hc_write, mlp };
    timing: bool,
    ops: bool,
    clock: ProfClock,
    ns: [6]u64 = @splat(0),
    layer_ns: u64 = 0,
    kind_ns: [3]u64 = @splat(0), // ple layer, gdn layers, attn layers
    op_mark: u64 = 0,
    op_ns: [6]u64 = @splat(0),

    pub fn init(seq_len: c_int, h: mlx.mlx_array) !Qwen4FwdProf {
        const env = if (diagEnvOnCached(&qwen4_profile_fwd_env, "QWEN4_PROFILE_FWD")) std.c.getenv("QWEN4_PROFILE_FWD") else null;
        // `=1`: S 2..16 (verify). `=all`: any S, including decode S=1 and prefill.
        const all = env != null and env.?[0] == 'a';
        const timing = env != null and (all or (seq_len >= 2 and seq_len <= 16));
        var p: Qwen4FwdProf = .{ .timing = timing, .ops = diagEnvOnCached(&qwen4_opcount_env, "QWEN4_OPCOUNT"), .clock = ProfClock.init() };
        if (p.ops) {
            moe_gqmv.moe_rows_fused_layers = 0;
            moe_gqmv.moe_sorted_layers = 0;
        }
        if (timing) {
            try mlx.check(mlx.mlx_array_eval(h));
            _ = p.clock.lap();
        }
        if (p.ops) p.op_mark = mlx.op_count.load(.monotonic);
        return p;
    }

    pub fn lap(self: *Qwen4FwdProf, arr: mlx.mlx_array, block: Block) !void {
        if (self.ops) {
            const now = mlx.op_count.load(.monotonic);
            self.op_ns[@backingInt(block)] += now - self.op_mark;
            self.op_mark = now;
        }
        if (!self.timing) return;
        try mlx.check(mlx.mlx_array_eval(arr));
        const ns = self.clock.lap();
        self.ns[@backingInt(block)] += ns;
        self.layer_ns += ns;
    }

    pub fn endLayer(self: *Qwen4FwdProf, kind: Block) void {
        const slot: usize = switch (kind) {
            .ple => 0,
            .gdn => 1,
            else => 2,
        };
        self.kind_ns[slot] += self.layer_ns;
        self.layer_ns = 0;
    }

    pub fn report(self: *const Qwen4FwdProf, seq_len: c_int, kv: usize, capture: bool, gdn_layers: u32, attn_layers: u32) void {
        if (self.ops) log.info("[qwen4-ops] S={d} ple {d} hcRead {d} gdn {d} attn {d} hcWrite {d} mlp {d} moeFused {d} moeSorted {d}\n", .{ seq_len, self.op_ns[0], self.op_ns[1], self.op_ns[2], self.op_ns[3], self.op_ns[4], self.op_ns[5], moe_gqmv.moe_rows_fused_layers, moe_gqmv.moe_sorted_layers });
        if (!self.timing) return;
        const ms = struct {
            fn f(n: u64) f64 {
                return @as(f64, @floatFromInt(n)) / 1e6;
            }
        }.f;
        log.info("[qwen4-prof] S={d} kv={d} capture={} gdn {d:.3} ms ({d} us, {d} layers, {d:.3}/layer) attn {d:.3} ms ({d} us, {d} layers, {d:.3}/layer) ple-layer {d:.3} ms ({d} us)\n", .{
            seq_len,
            kv,
            capture,
            ms(self.kind_ns[1]),
            self.kind_ns[1] / 1000,
            gdn_layers,
            ms(self.kind_ns[1]) / @as(f64, @floatFromInt(@max(gdn_layers, 1))),
            ms(self.kind_ns[2]),
            self.kind_ns[2] / 1000,
            attn_layers,
            ms(self.kind_ns[2]) / @as(f64, @floatFromInt(@max(attn_layers, 1))),
            ms(self.kind_ns[0]),
            self.kind_ns[0] / 1000,
        });
        log.info("[qwen4-prof] blocks (whole forward): ple {d:.3} ms / {d} us  hcRead {d:.3} ms / {d} us  gdn {d:.3} ms / {d} us  attn {d:.3} ms / {d} us  hcWrite {d:.3} ms / {d} us  mlp {d:.3} ms / {d} us\n", .{
            ms(self.ns[0]), self.ns[0] / 1000,
            ms(self.ns[1]), self.ns[1] / 1000,
            ms(self.ns[2]), self.ns[2] / 1000,
            ms(self.ns[3]), self.ns[3] / 1000,
            ms(self.ns[4]), self.ns[4] / 1000,
            ms(self.ns[5]), self.ns[5] / 1000,
        });
    }
};

pub const Qwen4AttnProf = struct {
    pub const Stage = enum(u2) { indexer, proj, qsa, tail };

    pub inline fn isActive() bool {
        return shared().attn_prof_active;
    }

    pub inline fn setActive(v: bool) void {
        shared().attn_prof_active = v;
    }

    pub fn sync(arr: mlx.mlx_array) void {
        if (arr.ctx == null) return;
        mlx.check(mlx.mlx_array_eval(arr)) catch {};
    }

    pub fn begin(x: mlx.mlx_array, seq_len: c_int) bool {
        const st = shared();
        if (st.attn_prof_on == null) st.attn_prof_on = diagEnvOn("SUSHI_PROFILE_ATTN");
        if (!st.attn_prof_on.? or seq_len <= 16) return false;
        sync(x);
        st.attn_prof_clock = ProfClock.init();
        st.attn_prof_active = true;
        st.attn_prof_layers += 1;
        return true;
    }

    pub fn lap(arr: mlx.mlx_array, stage: Stage) void {
        const st = shared();
        sync(arr);
        st.attn_prof_ns[@backingInt(stage)] += st.attn_prof_clock.lap();
    }

    pub fn flush(seq_len: c_int, kv: usize) void {
        const st = shared();
        if (st.attn_prof_layers == 0) return;
        const ms = struct {
            fn f(n: u64) f64 {
                return @as(f64, @floatFromInt(n)) / 1e6;
            }
        }.f;
        log.info("[qwen4-attn] S={d} kv={d} layers={d} indexer {d:.3} ms  proj+rope+kv {d:.3} ms  qsa {d:.3} ms  gate+o_proj {d:.3} ms\n", .{ seq_len, kv, st.attn_prof_layers, ms(st.attn_prof_ns[0]), ms(st.attn_prof_ns[1]), ms(st.attn_prof_ns[2]), ms(st.attn_prof_ns[3]) });
        reset();
    }

    pub fn reset() void {
        const st = shared();
        st.attn_prof_active = false;
        st.attn_prof_ns = @splat(0);
        st.attn_prof_layers = 0;
    }
};

// ── Folded-trunk layer slices (zero live-LoRA tax on adapted passes) ──

/// One layer's adapted projection fields as a self-contained snapshot swapped as a unit
/// (mirrors DeepSeek-V4.1's `TrunkSlice`/`FoldedSlot`). `applyTo` writes the fields back;
/// the stacked fast paths are nulled on folded slices so the per-projection (unstacked)
/// arms read the folded banks instead. All arrays stay owned by the trunk's weight vec;
/// slices only borrow them.
pub const FoldedSlice = struct {
    // GDN (linear attention)
    qkv_w: mlx.mlx_array = .{ .ctx = null },
    qkv_s: mlx.mlx_array = .{ .ctx = null },
    qkv_b: mlx.mlx_array = .{ .ctx = null },
    z_w: mlx.mlx_array = .{ .ctx = null },
    z_s: mlx.mlx_array = .{ .ctx = null },
    z_b: mlx.mlx_array = .{ .ctx = null },
    a_w: mlx.mlx_array = .{ .ctx = null },
    a_s: mlx.mlx_array = .{ .ctx = null },
    a_b: mlx.mlx_array = .{ .ctx = null },
    b_w: mlx.mlx_array = .{ .ctx = null },
    b_s: mlx.mlx_array = .{ .ctx = null },
    b_b: mlx.mlx_array = .{ .ctx = null },
    out_w: mlx.mlx_array = .{ .ctx = null },
    out_s: mlx.mlx_array = .{ .ctx = null },
    out_b: mlx.mlx_array = .{ .ctx = null },
    qkv: Linear = .absent,
    z: Linear = .absent,
    a: Linear = .absent,
    b: Linear = .absent,
    out: Linear = .absent,
    qkvz_stack: ?trunk_stq.Shared = null,
    qkvzab_w: mlx.mlx_array = .{ .ctx = null },
    qkvzab_s: mlx.mlx_array = .{ .ctx = null },
    qkvzab_b: mlx.mlx_array = .{ .ctx = null },
    qkvzab: Linear = .absent,
    ab_w: mlx.mlx_array = .{ .ctx = null },
    ab_s: mlx.mlx_array = .{ .ctx = null },
    ab_b: mlx.mlx_array = .{ .ctx = null },
    ab: Linear = .absent,
    // QSA (full attention)
    q_w: mlx.mlx_array = .{ .ctx = null },
    q_s: mlx.mlx_array = .{ .ctx = null },
    q_b: mlx.mlx_array = .{ .ctx = null },
    k_w: mlx.mlx_array = .{ .ctx = null },
    k_s: mlx.mlx_array = .{ .ctx = null },
    k_b: mlx.mlx_array = .{ .ctx = null },
    v_w: mlx.mlx_array = .{ .ctx = null },
    v_s: mlx.mlx_array = .{ .ctx = null },
    v_b: mlx.mlx_array = .{ .ctx = null },
    o_w: mlx.mlx_array = .{ .ctx = null },
    o_s: mlx.mlx_array = .{ .ctx = null },
    o_b: mlx.mlx_array = .{ .ctx = null },
    q: Linear = .absent,
    k: Linear = .absent,
    v: Linear = .absent,
    o: Linear = .absent,
    qkv_stack: ?trunk_stq.Shared = null,
    qkv_idx_w: mlx.mlx_array = .{ .ctx = null },
    qkv_idx_s: mlx.mlx_array = .{ .ctx = null },
    qkv_idx_b: mlx.mlx_array = .{ .ctx = null },
    qkv_idx: Linear = .absent,
    // MoE router + shared expert
    router_w: mlx.mlx_array = .{ .ctx = null },
    router_s: mlx.mlx_array = .{ .ctx = null },
    router_b: mlx.mlx_array = .{ .ctx = null },
    router: Linear = .absent,
    shared_gate_w: mlx.mlx_array = .{ .ctx = null },
    shared_gate_s: mlx.mlx_array = .{ .ctx = null },
    shared_gate_b: mlx.mlx_array = .{ .ctx = null },
    shared_up_w: mlx.mlx_array = .{ .ctx = null },
    shared_up_s: mlx.mlx_array = .{ .ctx = null },
    shared_up_b: mlx.mlx_array = .{ .ctx = null },
    shared_down_w: mlx.mlx_array = .{ .ctx = null },
    shared_down_s: mlx.mlx_array = .{ .ctx = null },
    shared_down_b: mlx.mlx_array = .{ .ctx = null },
    shared_gate: Linear = .absent,
    shared_up: Linear = .absent,
    shared_down: Linear = .absent,
    shared_gate_up_stack: ?trunk_stq.Shared = null,
    shared_geo: [@intCast(sushi_trellis.policy.GATED_FOLD_MAX_ROWS)]?sushi_trellis.riders_gated.Geometry = @splat(null),
    has_gdn: bool = false,
    has_attn: bool = false,

    pub fn capture(lw: *const trunk_mod.MoeLayerWeights) FoldedSlice {
        var s: FoldedSlice = .{};
        switch (lw.attn) {
            .linear => |*la| {
                s.has_gdn = true;
                s.qkv_w = la.qkv_w;
                s.qkv_s = la.qkv_s;
                s.qkv_b = la.qkv_b;
                s.z_w = la.z_w;
                s.z_s = la.z_s;
                s.z_b = la.z_b;
                s.a_w = la.a_w;
                s.a_s = la.a_s;
                s.a_b = la.a_b;
                s.b_w = la.b_w;
                s.b_s = la.b_s;
                s.b_b = la.b_b;
                s.out_w = la.out_w;
                s.out_s = la.out_s;
                s.out_b = la.out_b;
                s.qkv = la.qkv;
                s.z = la.z;
                s.a = la.a;
                s.b = la.b;
                s.out = la.out;
                s.qkvz_stack = la.qkvz_stack;
                s.qkvzab_w = la.qkvzab_w;
                s.qkvzab_s = la.qkvzab_s;
                s.qkvzab_b = la.qkvzab_b;
                s.qkvzab = la.qkvzab;
                s.ab_w = la.ab_w;
                s.ab_s = la.ab_s;
                s.ab_b = la.ab_b;
                s.ab = la.ab;
            },
            .full => |*fa| {
                s.has_attn = true;
                s.q_w = fa.q_w;
                s.q_s = fa.q_s;
                s.q_b = fa.q_b;
                s.k_w = fa.k_w;
                s.k_s = fa.k_s;
                s.k_b = fa.k_b;
                s.v_w = fa.v_w;
                s.v_s = fa.v_s;
                s.v_b = fa.v_b;
                s.o_w = fa.o_w;
                s.o_s = fa.o_s;
                s.o_b = fa.o_b;
                s.q = fa.q;
                s.k = fa.k;
                s.v = fa.v;
                s.o = fa.o;
                s.qkv_stack = fa.qkv_stack;
                s.qkv_idx_w = fa.qkv_idx_w;
                s.qkv_idx_s = fa.qkv_idx_s;
                s.qkv_idx_b = fa.qkv_idx_b;
                s.qkv_idx = fa.qkv_idx;
            },
        }
        if (lw.mlp == .moe) {
            const mw = &lw.mlp.moe;
            s.router = mw.router;
            s.router_w = mw.router.weight();
            s.router_s = mw.router.scales();
            s.router_b = mw.router.biases();
            s.shared_gate_w = mw.shared_gate_w;
            s.shared_gate_s = mw.shared_gate_s;
            s.shared_gate_b = mw.shared_gate_b;
            s.shared_up_w = mw.shared_up_w;
            s.shared_up_s = mw.shared_up_s;
            s.shared_up_b = mw.shared_up_b;
            s.shared_down_w = mw.shared_down_w;
            s.shared_down_s = mw.shared_down_s;
            s.shared_down_b = mw.shared_down_b;
            s.shared_gate = mw.shared_gate;
            s.shared_up = mw.shared_up;
            s.shared_down = mw.shared_down;
            s.shared_gate_up_stack = mw.shared_gate_up_stack;
            s.shared_geo = mw.shared_geo;
        }
        return s;
    }

    /// Writes this slice (including its stacked fast paths and `shared_geo`) into `lw`.
    pub fn applyTo(self: *const FoldedSlice, lw: *trunk_mod.MoeLayerWeights) void {
        if (self.has_gdn) {
            if (lw.attn == .linear) {
                const la = &lw.attn.linear;
                la.qkv_w = self.qkv_w;
                la.qkv_s = self.qkv_s;
                la.qkv_b = self.qkv_b;
                la.z_w = self.z_w;
                la.z_s = self.z_s;
                la.z_b = self.z_b;
                la.a_w = self.a_w;
                la.a_s = self.a_s;
                la.a_b = self.a_b;
                la.b_w = self.b_w;
                la.b_s = self.b_s;
                la.b_b = self.b_b;
                la.out_w = self.out_w;
                la.out_s = self.out_s;
                la.out_b = self.out_b;
                la.qkv = self.qkv;
                la.z = self.z;
                la.a = self.a;
                la.b = self.b;
                la.out = self.out;
                la.qkvz_stack = self.qkvz_stack;
                la.qkvzab_w = self.qkvzab_w;
                la.qkvzab_s = self.qkvzab_s;
                la.qkvzab_b = self.qkvzab_b;
                la.qkvzab = self.qkvzab;
                la.ab_w = self.ab_w;
                la.ab_s = self.ab_s;
                la.ab_b = self.ab_b;
                la.ab = self.ab;
            }
        } else if (self.has_attn) {
            if (lw.attn == .full) {
                const fa = &lw.attn.full;
                fa.q_w = self.q_w;
                fa.q_s = self.q_s;
                fa.q_b = self.q_b;
                fa.k_w = self.k_w;
                fa.k_s = self.k_s;
                fa.k_b = self.k_b;
                fa.v_w = self.v_w;
                fa.v_s = self.v_s;
                fa.v_b = self.v_b;
                fa.o_w = self.o_w;
                fa.o_s = self.o_s;
                fa.o_b = self.o_b;
                fa.q = self.q;
                fa.k = self.k;
                fa.v = self.v;
                fa.o = self.o;
                fa.qkv_stack = self.qkv_stack;
                fa.qkv_idx_w = self.qkv_idx_w;
                fa.qkv_idx_s = self.qkv_idx_s;
                fa.qkv_idx_b = self.qkv_idx_b;
                fa.qkv_idx = self.qkv_idx;
            }
        }
        if (lw.mlp == .moe) {
            const mw = &lw.mlp.moe;
            mw.router = self.router;
            mw.shared_gate_w = self.shared_gate_w;
            mw.shared_gate_s = self.shared_gate_s;
            mw.shared_gate_b = self.shared_gate_b;
            mw.shared_up_w = self.shared_up_w;
            mw.shared_up_s = self.shared_up_s;
            mw.shared_up_b = self.shared_up_b;
            mw.shared_down_w = self.shared_down_w;
            mw.shared_down_s = self.shared_down_s;
            mw.shared_down_b = self.shared_down_b;
            mw.shared_gate = self.shared_gate;
            mw.shared_up = self.shared_up;
            mw.shared_down = self.shared_down;
            mw.shared_gate_up_stack = self.shared_gate_up_stack;
            mw.shared_geo = self.shared_geo;
        }
    }
};

/// Paired stock + folded `FoldedSlice` for one adapted layer (zero-allocation pass swaps).
pub const FoldedSlot = struct {
    stock: FoldedSlice,
    folded: FoldedSlice,
};

// ── Cooler-native looped reasoning GPU LoRA views (Tier-0 leaf, zero sibling imports) ──

/// One pre-folded BF16/F16 LoRA pair (`scale = 1.0`, `.sushi` rounding) on GPU.
/// For shared-input stacked targets, `a_t` is null and `r_off` indexes into the group's stacked `mid`.
pub const LoraGpuPair = struct {
    a_t: mlx.mlx_array = .{ .ctx = null },
    b: mlx.mlx_array = .{ .ctx = null },
    rank: c_int = 0,
    r_off: c_int = 0,
    scale: f32 = 1.0,
    round: loop_ops.Round = .sushi,

    pub fn present(self: LoraGpuPair) bool {
        return self.b.ctx != null and self.rank > 0;
    }

    pub fn deinit(self: *LoraGpuPair) void {
        if (self.a_t.ctx != null) _ = mlx.mlx_array_free(self.a_t);
        if (self.b.ctx != null) _ = mlx.mlx_array_free(self.b);
        self.* = .{};
    }
};

/// All 13 pre-folded LoRA targets for one physical layer at one core pass or coda position,
/// with shared-input down-projections pre-stacked into ONE `a_t` per input (`attn_in` / `ffn_in`).
pub const LayerLoraGpu = struct {
    gdn_in_a_t: mlx.mlx_array = .{ .ctx = null },
    gdn_qkv: LoraGpuPair = .{},
    gdn_z: LoraGpuPair = .{},
    gdn_a: LoraGpuPair = .{},
    gdn_b: LoraGpuPair = .{},
    gdn_out: LoraGpuPair = .{},

    attn_in_a_t: mlx.mlx_array = .{ .ctx = null },
    attn_q: LoraGpuPair = .{},
    attn_k: LoraGpuPair = .{},
    attn_v: LoraGpuPair = .{},
    attn_o: LoraGpuPair = .{},

    moe_in_a_t: mlx.mlx_array = .{ .ctx = null },
    moe_gate: LoraGpuPair = .{},
    shared_expert_gate: LoraGpuPair = .{},
    shared_gate: LoraGpuPair = .{},
    shared_up: LoraGpuPair = .{},
    shared_down: LoraGpuPair = .{},

    pub fn hasGdnIn(self: *const LayerLoraGpu) bool {
        return self.gdn_in_a_t.ctx != null;
    }

    pub fn hasAttnIn(self: *const LayerLoraGpu) bool {
        return self.attn_in_a_t.ctx != null;
    }

    pub fn hasMoeIn(self: *const LayerLoraGpu) bool {
        return self.moe_in_a_t.ctx != null;
    }

    pub fn hasSharedMoe(self: *const LayerLoraGpu) bool {
        return self.shared_expert_gate.present() or self.shared_gate.present() or self.shared_up.present() or self.shared_down.present();
    }

    pub fn hasAnyMoe(self: *const LayerLoraGpu) bool {
        return self.moe_gate.present() or self.hasSharedMoe();
    }

    pub fn hasAny(self: *const LayerLoraGpu) bool {
        return self.hasGdnIn() or self.gdn_out.present() or self.hasAttnIn() or self.attn_o.present() or self.hasAnyMoe();
    }

    pub fn deinit(self: *LayerLoraGpu) void {
        inline for (.{ &self.gdn_in_a_t, &self.attn_in_a_t, &self.moe_in_a_t }) |a| {
            if (a.ctx != null) _ = mlx.mlx_array_free(a.*);
            a.* = .{ .ctx = null };
        }
        inline for (.{
            &self.gdn_qkv,            &self.gdn_z,       &self.gdn_a,     &self.gdn_b,   &self.gdn_out,
            &self.attn_q,             &self.attn_k,      &self.attn_v,    &self.attn_o,  &self.moe_gate,
            &self.shared_expert_gate, &self.shared_gate, &self.shared_up, &self.shared_down,
        }) |p| p.deinit();
    }
};

/// Cooler-native GPU runtime state for Qwen4 regular (`T=1`) LoRA (`--lora <dir>`).
/// Lightweight Tier-0 struct shared across `qwen4.o`, `qwen4_forward.o`, and `qwen4_attn.o`
/// while keeping loader & pipeline-warming code (`qwen4_lora_rt.zig`) isolated inside `qwen4_attn.o`.
pub const Qwen4LoraRuntime = struct {
    gpa: std.mem.Allocator,
    rank: u32,
    scale: f32,
    w_dtype: mlx.mlx_dtype,
    w_dtype_tag: u8,
    round: loop_ops.Round,
    round_tag: u8,
    digest: u64,
    resident_bytes: u64,
    active_layers: u32,
    active_pairs: u32,
    layers: []LayerLoraGpu = &.{},

    pub fn deinit(self: *Qwen4LoraRuntime) void {
        for (self.layers) |*l| l.deinit();
        if (self.layers.len > 0) self.gpa.free(self.layers);
        self.* = undefined;
    }

    /// Returns the GPU LoRA struct for physical `layer_idx`, or `null` when that layer has zero active pairs.
    pub fn layerAt(self: *const Qwen4LoraRuntime, layer_idx: usize) ?*const LayerLoraGpu {
        if (layer_idx >= self.layers.len) return null;
        const l = &self.layers[layer_idx];
        return if (l.hasAny()) l else null;
    }

    fn appendLayerLora(vec: mlx.mlx_vector_array, l: *const LayerLoraGpu) void {
        inline for (.{ l.gdn_in_a_t, l.attn_in_a_t, l.moe_in_a_t }) |arr| {
            if (arr.ctx != null) _ = mlx.mlx_vector_array_append_value(vec, arr);
        }
        inline for (.{
            l.gdn_qkv,            l.gdn_z,       l.gdn_a,     l.gdn_b,   l.gdn_out,
            l.attn_q,             l.attn_k,      l.attn_v,    l.attn_o,  l.moe_gate,
            l.shared_expert_gate, l.shared_gate, l.shared_up, l.shared_down,
        }) |pair| {
            if (pair.a_t.ctx != null) _ = mlx.mlx_vector_array_append_value(vec, pair.a_t);
            if (pair.b.ctx != null) _ = mlx.mlx_vector_array_append_value(vec, pair.b);
        }
    }

    /// Appends every resident GPU weight array owned by this LoRA runtime into `vec` for Cooler slab ownership.
    pub fn appendWeights(self: *const Qwen4LoraRuntime, vec: mlx.mlx_vector_array) void {
        for (self.layers) |*l| appendLayerLora(vec, l);
    }
};

/// Runs ONE stacked `loraDown` on 2D `[M, D]` or 3D `[B, L, D]` input `x` -> `[M, r_sum]` F32.
pub fn computeStackedMid(s: mlx.mlx_stream, x: mlx.mlx_array, stacked_a_t: mlx.mlx_array) !mlx.mlx_array {
    const xsh = mlx.getShape(x);
    if (xsh.len == 2) return loop_ops.loraDown(s, x, stacked_a_t);
    if (xsh.len != 3) return error.TensorShape;
    var x2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x2);
    try mlx.check(mlx.mlx_reshape(&x2, x, &[_]c_int{ xsh[0] * xsh[1], xsh[2] }, 2, s));
    return loop_ops.loraDown(s, x2, stacked_a_t);
}

/// Applies one member target from a stacked `mid_full: [M, r_sum]` in place onto `base.*` (`[B, L, out]` or `[M, out]`).
pub fn applyStackedMidUpInto(s: mlx.mlx_stream, base: *mlx.mlx_array, mid_full: mlx.mlx_array, pair: LoraGpuPair) !void {
    if (!pair.present()) return;
    const bsh = mlx.getShape(base.*);
    const orig_ndim = bsh.len;
    if (orig_ndim < 2 or orig_ndim > 3) return error.TensorShape;
    var orig_shape: [3]c_int = @splat(0);
    for (bsh, 0..) |d, i| orig_shape[i] = d;
    const rows: c_int = if (orig_ndim == 3) orig_shape[0] * orig_shape[1] else orig_shape[0];
    const out_dim: c_int = orig_shape[orig_ndim - 1];

    const msh = mlx.getShape(mid_full);
    var mid_slice = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(mid_slice);
    if (pair.r_off == 0 and pair.rank == msh[1]) {
        try mlx.check(mlx.mlx_array_set(&mid_slice, mid_full));
    } else {
        try mlx.check(mlx.mlx_slice(&mid_slice, mid_full, &[_]c_int{ 0, pair.r_off }, 2, &[_]c_int{ rows, pair.r_off + pair.rank }, 2, &[_]c_int{ 1, 1 }, 2, s));
    }

    var b2 = base.*;
    base.* = .{ .ctx = null };
    var b2_live = true;
    errdefer if (b2_live and b2.ctx != null) {
        _ = mlx.mlx_array_free(b2);
    };
    if (orig_ndim == 3) {
        var reshaped = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_reshape(&reshaped, b2, &[_]c_int{ rows, out_dim }, 2, s));
        _ = mlx.mlx_array_free(b2);
        b2 = reshaped;
    }
    const updated_2d = try loop_ops.loraUpAddInto(s, b2, mid_slice, pair.b, pair.scale, pair.round, null);
    _ = mlx.mlx_array_free(b2);
    b2_live = false;
    errdefer _ = mlx.mlx_array_free(updated_2d);
    if (orig_ndim == 3) {
        var out3 = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_reshape(&out3, updated_2d, &orig_shape, 3, s));
        _ = mlx.mlx_array_free(updated_2d);
        base.* = out3;
    } else {
        base.* = updated_2d;
    }
}

/// Applies one standalone LoRA pair (`gdn_out`, `attn_o`, `shared_down`) in place onto `base.*` (`[B, L, out]` or `[M, out]`).
pub fn applyStandaloneLoraInto(s: mlx.mlx_stream, base: *mlx.mlx_array, x: mlx.mlx_array, pair: LoraGpuPair) !void {
    if (!pair.present()) return;
    const mid = try computeStackedMid(s, x, pair.a_t);
    defer _ = mlx.mlx_array_free(mid);
    var p = pair;
    p.r_off = 0;
    try applyStackedMidUpInto(s, base, mid, p);
}

// ── Joined decode/verify projection helpers shared between `qwen4_forward.o` and `qwen4_attn.o` ──

pub const VerifyRowsKind = enum { attention, gdn };

pub const AttnVerifyInputs = struct {
    q: mlx.mlx_array = .{},
    k: mlx.mlx_array = .{},
    v: mlx.mlx_array = .{},

    pub fn deinit(self: *AttnVerifyInputs) void {
        inline for (.{ "q", "k", "v" }) |name| {
            if (@field(self, name).ctx != null) _ = mlx.mlx_array_free(@field(self, name));
        }
    }

    pub fn slice(self: *const AttnVerifyInputs, s: mlx.mlx_stream, start: c_int, width: c_int) !AttnVerifyInputs {
        var result: AttnVerifyInputs = .{};
        errdefer result.deinit();
        inline for (.{ "q", "k", "v" }) |name| {
            const value = @field(self, name);
            try mlx.check(mlx.mlx_slice(&@field(result, name), value, &.{ 0, start, 0 }, 3, &.{ 1, start + width, mlx.getShape(value)[2] }, 3, &.{ 1, 1, 1 }, 3, s));
        }
        return result;
    }
};

/// Loop passes feed these projections back into the router. Keep the dynamic
/// joined pipeline but use the exact row chunks for unstacked banks too.
pub fn projectJoinedTrellisWith(self: *Trunk, x: mlx.mlx_array, lin: *const Linear, loop_active: bool) !mlx.mlx_array {
    if (loop_active) return self.qmatmul(x, lin);
    return self.qmatmulJoinedTrellis(x, lin);
}

/// Keep the stacked inputs to repeated loop passes on the solo BF16 path
/// without disabling the width-independent pipelines for joined rows.
pub fn projectJoinedStackWith(self: *Trunk, comptime kind: VerifyRowsKind, joined: mlx.mlx_array, w: anytype, projections: anytype, loop_active: bool) !bool {
    const stack = (if (kind == .attention) w.qkv_stack else w.qkvz_stack) orelse return true;
    const names = if (kind == .attention) .{ "q", "k", "v" } else .{ "qkv", "z" };
    const dec = self.config.trunk_quant orelse return error.TrunkQuantMissing;
    const shape = mlx.getShape(joined);
    var outs: [names.len]mlx.mlx_array = undefined;
    if (shape[1] > sushi_trellis.project_rows.ROWS_NAX_BF16_MAX and loop_active) {
        var flat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(flat);
        try mlx.check(mlx.mlx_reshape(&flat, joined, &.{ shape[1], shape[2] }, 2, self.s));
        try sushi_trellis.linear.linearSharedWith(self.s, flat, stack, dec, &outs, .{
            .rows = .{ .exact = true, .wide = true, .i8_row32 = false },
        });
        defer for (outs) |out| {
            _ = mlx.mlx_array_free(out);
        };
        inline for (names, outs) |name, out| {
            try mlx.check(mlx.mlx_reshape(&@field(projections.*, name), out, &.{ 1, shape[1], mlx.getShape(out)[1] }, 3, self.s));
        }
    } else {
        if (!try trunk_stq.sharedProject(self.s, joined, stack, dec, &outs, self.wideRows())) return false;
        inline for (names, outs) |name, out| @field(projections.*, name) = out;
    }
    return true;
}

pub fn projectRows(s: mlx.mlx_stream, comptime decode: bool, comptime kind: VerifyRowsKind, x: mlx.mlx_array, lin: *const Linear, widths: []const c_int) !?mlx.mlx_array {
    const pk: VerifyProjectionKind = switch (kind) {
        .attention => .attention,
        .gdn => .gdn,
    };
    const a = switch (lin.*) {
        .affine => |a| a,
        else => return null,
    };
    return if (decode) decodeRowsProjection(s, x, a.w, a.s, a.b, widths) else verifyJoinedProjection(s, x, a.w, a.s, a.b, widths, pk);
}
