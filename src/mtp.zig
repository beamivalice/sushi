//! Shared MTP (multi-token prediction) machinery: draft depth bounds, per-chip
//! depth caps, the cost-profile classifiers the adaptive planner reads, and the
//! draft-rerank scheme (coarse low-bit readout, exact top-32 re-score through
//! the TARGET's lm_head).
//!
//! The heads themselves live with their models: qwen4_exp's in-checkpoint head
//! in `qwen4_forward.zig`, MiMo's in `mimo_mtp.zig`, DeepSeek's DSpark stages in
//! the dsv41 modules. `Generator` (src/generate.zig) drives them through
//! `MtpHeadRef`.

const arch_config = @import("arch/config.zig");
const std = @import("std");
const mlx = @import("mlx.zig");
const mrope = @import("mrope.zig");
const model_mod = @import("model.zig");
const transformer_mod = @import("trunk.zig");
const moe_gqmv = @import("moe_gqmv.zig");
const log = @import("log.zig");
const sushi_exl3 = @import("sushi_exl3");
const trunk_stq = @import("trunk_stq.zig");
const expectError = @import("test_expect.zig").expectError;
const Linear = @import("linear.zig").Linear;
const Trunk = transformer_mod.Trunk;

/// Default draft depth (tokens drafted per round). Flipped 1 -> 3 after the
/// round-v2 rebuild made rejected drafts ~free (scalar-anchor rollback + the
/// 3-bit draft-only lm_head replaced the old full trunk re-forward): the old
/// cost model was what made depth 1 optimal. 2026-07-12 validation matrix on
/// a 27B 4-bit trunk (M4 Max, adaptive controller active, decode tok/s
/// depth-3 vs depth-1): code 54.3 vs 43.3 (+25%), coding-agent ladder 2K
/// 52.1 vs 41.4 (+26%) and 16K 43.9 vs 38.1 (+15%), 2-turn pi agentic
/// (weighted) 48.6 vs 40.9 (+19%), creative temp-0.8 39.1 vs 37.9 (+3% —
/// the class that REGRESSED under the old cost model now holds even at ~30%
/// per-draft acceptance because the controller demotes without churn).
/// Users can cap rounds with `--mtp-max-depth`; the Generator's adaptive
/// controller demotes/promotes within [1, configured].
pub const DEFAULT_DEPTH: u32 = 3;
pub const MAX_DEPTH: u32 = @import("mtp_depth_bounds.zig").default_max_depth;

/// `--max-mtp-ctx`: MTP stays off past this many prompt tokens (inclusive; 0 = unlimited).
/// A machine limit: `enable_mtp:true` in the body does not lift it. MTP only.
pub fn mtpCtxWithinLimit(max: u32, ctx_tokens: usize) bool {
    if (max == 0) return true;
    return ctx_tokens <= @as(usize, max);
}

/// Per-silicon adaptive depth cap for machines on an uncalibrated (`generic`) cost
/// surface. The cap is a MACHINE measurement, so each row is one, never
/// interpolated between chips; an unmeasured chip keeps the default row.
///   M1 Pro: 4 (2026-08-20, Qwen3.8-27B iQ-3.8bpw, forced-depth sweep:
///     13.01 tok/s at depth 4 vs 10.78/9.63 at 5/6 — the verify width 6
///     cliff; auto at cap 6 measured 10.64, barely over --no-mtp's 10.57).
/// `chip` is sysctl machdep.cpu.brand_string via `chip.chipBrand`
/// (the GPU arch string cannot tell Ultra from Max); "" lands on default.
/// The row carries its own LABEL so the resolve site can say which one it
/// applied: a bare depth=4 in the spec-stats line is indistinguishable from
/// the EV controller having picked 4 on its own, or from `--mtp-max-depth 4`.
/// `measured` marks a row a HUMAN swept as realized throughput. Those beat the
/// boot probe's cost ladder, which cannot see acceptance or the extension sync
/// — see `generate.mtpDepthCapResolved`.
pub const DepthCap = struct { cap: u32, label: []const u8, measured: bool = false };

pub fn adaptiveDepthCapForMachine(chip: []const u8, default_cap: u32) DepthCap {
    if (std.mem.indexOf(u8, chip, "M1 Pro") != null) return .{ .cap = 4, .label = "m1-pro", .measured = true };
    // Base M4 (2026-08-22, tester report, a 9B 6-bit trunk, 16 GB):
    // saturated echo, median of 5, decode tok/s by forced depth —
    //   3: 47.44   4: 55.50   5: 47.50   6: 47.28
    // Depth 4 is the only width where the cap BINDS (m_lo == cap), so the
    // plan collapses to one chunk and pays no extension sync; from 5 on every
    // round pays it to buy ~1 more accepted token (4.00 -> 4.96/round) and
    // that trade is a 17% net LOSS there. Novel content sits at depth ~2
    // whatever the cap is, so capping at 4 costs nothing outside the echo
    // regime. The boot probe picks 6 on this chip — a cost ladder cannot see
    // either half of that sentence.
    if (std.mem.indexOf(u8, chip, "M4") != null and
        std.mem.indexOf(u8, chip, "M4 Pro") == null and
        std.mem.indexOf(u8, chip, "M4 Max") == null and
        std.mem.indexOf(u8, chip, "M4 Ultra") == null) return .{ .cap = 4, .label = "m4-base", .measured = true };
    if (std.mem.indexOf(u8, chip, "M4 Max") != null) return .{ .cap = default_cap, .label = "m4-max", .measured = true };
    // Base M5 only — the Pro/Max/Ultra dies are their own (unmeasured) rows.
    if (std.mem.indexOf(u8, chip, "M5") != null and
        std.mem.indexOf(u8, chip, "M5 Pro") == null and
        std.mem.indexOf(u8, chip, "M5 Max") == null and
        std.mem.indexOf(u8, chip, "M5 Ultra") == null) return .{ .cap = 4, .label = "m5", .measured = true };
    return .{ .cap = default_cap, .label = "default" };
}

/// One linear: quantized (w packed u32, s/b bf16) when `s.ctx != null`,
/// otherwise a pre-transposed bf16 weight `[in, out]` for plain matmul.
pub const QLinear = struct {
    w: mlx.mlx_array,
    s: mlx.mlx_array,
    b: mlx.mlx_array,

    pub fn deinit(self: *QLinear) void {
        _ = mlx.mlx_array_free(self.w);
        _ = mlx.mlx_array_free(self.s);
        _ = mlx.mlx_array_free(self.b);
    }
};

/// Coarse-head width AT BUILD TIME. The default is `draftHeadBitsFromEnv` (3),
/// so SUSHI_MTP_DRAFT_HEAD_BITS retunes it and "0"/"off" disables the build
/// entirely. 2 is what the scheme was first measured at and is the obvious
/// second A/B arm; a coarser head is fewer bytes and a longer tail of
/// shortlist misses, and a miss costs acceptance, never output.
///
/// Read exactly ONCE, where a head is built. The width a head is READ at is a
/// property of its packed weights (`RerankCoarse.bits`), never of the
/// environment at draft time — packed geometry implies K, so a re-read that
/// disagrees with the build reads a different vocab entirely.
pub fn rerankCoarseBits() u32 {
    const p = std.c.getenv("SUSHI_MTP_DRAFT_HEAD_BITS");
    return draftHeadBitsFrom(if (p) |v| std.mem.span(v) else null, 3);
}

/// SUSHI_MTP_DRAFT_HEAD_BITS as read against a head family's unset default.
pub fn draftHeadBitsFrom(raw: ?[]const u8, default: u32) u32 {
    const v = std.fmt.parseInt(u32, raw orelse return default, 10) catch return 0;
    return switch (v) {
        2, 3, 4, 6, 8 => v,
        else => 0,
    };
}

/// Group size every coarse head is packed at.
pub const RERANK_COARSE_GROUP: u32 = 64;

fn isValidCoarseBits(bits: u32) bool {
    return switch (bits) {
        2, 3, 4, 6, 8 => true,
        else => false,
    };
}

/// Coarse bit width for a 4D STQ trellis `lm_head` with `n_packed = 16 * k` `u16` elements
/// (`32 * k` bytes) per 16x16 tile:
/// - `0` or unsupported affine bit width (`!= 2, 3, 4, 6, 8`) declines the coarse head.
/// - Keeps `requested` (default 3, 3.5 bpw incl. gs64 tables = n=56) whenever it strictly beats
///   the trellis bank (`n_packed > requested * 16 + 8`, e.g., 5–6 bpw STQ heads — preserving 100%
///   top-32 recall while saving ~120 MB/draft and eliminating Hadamard + trellis decode).
/// - Steps down monotonically through supported widths (`8 -> 6 -> 4 -> 3 -> 2`) to the highest
///   width that strictly beats `n_packed`, never skipping 3-bit straight to 2-bit.
/// - Returns `0` (declines coarse build) when `n_packed <= 40` (`<= 2.5 bpw`), where even 2-bit
///   gives no byte saving.
pub fn stqCoarseBits(requested: u32, n_packed: c_int) u32 {
    if (!isValidCoarseBits(requested) or n_packed <= 0) return 0;
    const avail: u64 = @intCast(n_packed);
    for ([_]u32{ 8, 6, 4, 3, 2 }) |cand| {
        if (cand > requested) continue;
        const need: u64 = @as(u64, cand) * 16 + 8;
        if (avail > need) return cand;
    }
    return 0;
}

/// A BUILT coarse readout head: the packed weights plus the geometry they
/// were packed with. Both live together because `mlx_quantized_matmul` needs
/// all three and only the build knows them.
pub const RerankCoarse = struct {
    q: QLinear,
    bits: u32,
    group_size: u32,
    rows: c_int,

    pub fn deinit(self: *RerankCoarse) void {
        self.q.deinit();
    }
};

fn headTrellisDecode(target: *const Trunk) ?sushi_exl3.format.Decode {
    return switch (target.head.linear) {
        .trellis => |t| t.dec,
        else => target.config.trunk_quant,
    };
}

/// The coarse readout head: a low-bit/gs64 requantized copy of the target's
/// lm_head (affine/MXFP, dense BF16/float, or 4D STQ trellis), materialized so
/// the first draft does not pay for it. On MLX's stream every refusal returns
/// null and the caller keeps its full-readout path; on the engine's a failed
/// build is the load's error.
pub fn buildRerankCoarse(s: mlx.mlx_stream, target: *Trunk, bits: u32) !?RerankCoarse {
    if (!isValidCoarseBits(bits) or target.head.w.ctx == null) return null;
    const w_shape = mlx.getShape(target.head.w);

    var eff_bits: u32 = bits;
    var rows: c_int = 0;
    var rc: QLinear = undefined;

    if (trunk_stq.isStq(target.head.w)) {
        if (w_shape.len != 4 or w_shape[0] != 1) return null;
        if (target.head.s.ctx == null or target.head.b.ctx == null) return null;
        const in_dim = w_shape[1] * 16;
        rows = w_shape[2] * 16;
        if (rows < TOP32_MIN_ROWS or in_dim <= 0 or @rem(in_dim, 128) != 0 or @rem(rows, 128) != 0) return null;
        eff_bits = stqCoarseBits(bits, w_shape[3]);
        if (eff_bits == 0) return null;
        const dec = headTrellisDecode(target) orelse return null;
        rc = requantizeStqRows(
            s,
            target.head.w,
            target.head.s,
            target.head.b,
            dec,
            RERANK_COARSE_GROUP,
            eff_bits,
            16384,
        ) catch |err| {
            if (mlx.engine.isStream(s)) return err;
            log.warn("[mtp] draft rerank STQ coarse build failed ({s}) - keeping the full-readout path\n", .{@errorName(err)});
            return null;
        };
    } else if (target.head.s.ctx == null) {
        if (w_shape.len != 2 or w_shape[0] < TOP32_MIN_ROWS) return null;
        const hidden_c: c_int = std.math.cast(c_int, target.config.hidden_size) orelse return null;
        if (w_shape[1] <= 0 or (hidden_c > 0 and w_shape[1] != hidden_c)) return null;
        if (@rem(w_shape[1], @as(c_int, @intCast(RERANK_COARSE_GROUP))) != 0) return null;
        switch (mlx.mlx_array_dtype(target.head.w)) {
            .bfloat16, .float16, .float32 => {},
            else => return null,
        }
        eff_bits = bits;
        if (eff_bits == 0) return null;
        rows = w_shape[0];
        rc = requantizeRows(
            s,
            target.head.w,
            target.head.s,
            target.head.b,
            0,
            16,
            "affine",
            RERANK_COARSE_GROUP,
            eff_bits,
            32768,
        ) catch |err| {
            if (mlx.engine.isStream(s)) return err;
            log.warn("[mtp] draft rerank dense coarse build failed ({s}) - keeping the full-readout path\n", .{@errorName(err)});
            return null;
        };
    } else {
        if (w_shape.len != 2 or w_shape[0] < TOP32_MIN_ROWS) return null;
        if (mlx.mlx_array_dtype(target.head.w) == .uint8) return null; // FP8 block head: no affine row-gather path
        const head_qp = try headQuantParams(&target.config, target.head.w, target.head.s);
        if (bits >= head_qp.bits) return null; // no byte saving over the head we already read
        rows = w_shape[0];
        rc = requantizeRows(
            s,
            target.head.w,
            target.head.s,
            target.head.b,
            head_qp.group_size,
            head_qp.bits,
            head_qp.mode.cstr(),
            RERANK_COARSE_GROUP,
            bits,
            32768,
        ) catch |err| {
            if (mlx.engine.isStream(s)) return err;
            log.warn("[mtp] draft rerank coarse build failed ({s}) - keeping the full-readout path\n", .{@errorName(err)});
            return null;
        };
    }
    errdefer rc.deinit();

    const eval_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(eval_vec);
    _ = mlx.mlx_vector_array_append_value(eval_vec, rc.w);
    _ = mlx.mlx_vector_array_append_value(eval_vec, rc.s);
    _ = mlx.mlx_vector_array_append_value(eval_vec, rc.b);
    mlx.check(mlx.mlx_eval(eval_vec)) catch |err| {
        if (mlx.engine.isStream(s)) return err;
        rc.deinit();
        log.warn("[mtp] draft rerank coarse eval failed - keeping the full-readout path\n", .{});
        return null;
    };
    return .{ .q = rc, .bits = eff_bits, .group_size = RERANK_COARSE_GROUP, .rows = rows };
}

/// Resident bytes of a coarse head over `rows` x `hidden` at `bits`/gs64:
/// packed weights plus bf16 scales AND biases. Reported at build so the log
/// line carries the number the change is claiming.
pub fn rerankCoarseBytes(rows: c_int, hidden: c_int, bits: u32) u64 {
    const r: u64 = @intCast(rows);
    const h: u64 = @intCast(hidden);
    const packed_bytes = r * h * @as(u64, bits) / 8;
    const groups = h / 64;
    return packed_bytes + 2 * (r * groups * 2);
}

/// `argmax(where(mask, -inf, logits))` as a lazy [.., 1] int32 id - the tail
/// every full-readout draft path shares.
pub fn maskAndArgmax(s: mlx.mlx_stream, logits_in: mlx.mlx_array, suppress_mask: ?mlx.mlx_array) !mlx.mlx_array {
    var logits = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(logits);
    try mlx.check(mlx.mlx_array_set(&logits, logits_in));
    if (suppress_mask) |m| {
        const neg_inf = try mlx.newFloat(-std.math.inf(f32));
        defer _ = mlx.mlx_array_free(neg_inf);
        var masked = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_where(&masked, m, neg_inf, logits, s));
        _ = mlx.mlx_array_free(logits);
        logits = masked;
    }
    var amax = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(amax);
    try mlx.check(mlx.mlx_argmax_axis(&amax, logits, -1, false, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_astype(&out, amax, .int32, s));
    return out;
}

/// Full trunk-lm_head readout + argmax. The qwen4 arm's fallback: there is no
/// low-bit draft head to prefer.
pub fn fullReadoutArgmax(
    s: mlx.mlx_stream,
    target: *Trunk,
    x: mlx.mlx_array,
    suppress_mask: ?mlx.mlx_array,
) !mlx.mlx_array {
    if (trunk_stq.isStq(target.head.w)) {
        const head_logits = try target.lmHeadLogits(x);
        defer _ = mlx.mlx_array_free(head_logits);
        return maskAndArgmax(s, head_logits, suppress_mask);
    }
    var logits = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(logits);
    if (target.head.s.ctx == null) {
        const axes = [_]c_int{ 1, 0 };
        var wt = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(wt);
        try mlx.check(mlx.mlx_transpose_axes(&wt, target.head.w, &axes, 2, s));
        try mlx.check(mlx.mlx_matmul(&logits, x, wt, s));
    } else {
        const qp = try headQuantParams(&target.config, target.head.w, target.head.s);
        try mlx.check(mlx.mlx_quantized_matmul(
            &logits,
            x,
            target.head.w,
            target.head.s,
            target.head.b,
            true,
            mlx.mlx_optional_int.some(@intCast(qp.group_size)),
            mlx.mlx_optional_int.some(@intCast(qp.bits)),
            qp.mode.cstr(),
            s,
        ));
    }
    return maskAndArgmax(s, logits, suppress_mask);
}

/// `-inf` on every suppressed id of a coarse readout, in place.
fn rerankMaskCoarse(s: mlx.mlx_stream, logits: *mlx.mlx_array, suppress_mask: ?mlx.mlx_array) !void {
    // The mask goes on the COARSE row: a reserved id that never enters the
    // shortlist cannot be re-scored back into the draft.
    const m = suppress_mask orelse return;
    const neg_inf = try mlx.newFloat(-std.math.inf(f32));
    defer _ = mlx.mlx_array_free(neg_inf);
    var masked = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_where(&masked, m, neg_inf, logits.*, s));
    _ = mlx.mlx_array_free(logits.*);
    logits.* = masked;
}

/// The exact re-scored shortlist behind every rerank draft: the coarse head's
/// top-32 candidate ids plus their trunk-head logits. A greedy draft is the
/// argmax over `exact`; a sampled draft is drawn from the filtered softmax over
/// it, so q's support is exactly these ids.
pub const Shortlist = struct {
    /// `[32]` uint32 vocab ids.
    cands: mlx.mlx_array,
    /// `[.., 32]` trunk-head logits for those ids.
    exact: mlx.mlx_array,
    /// The head's vocab rows — the width a dense proposal row must have.
    rows: c_int,

    pub fn deinit(self: *Shortlist) void {
        _ = mlx.mlx_array_free(self.cands);
        _ = mlx.mlx_array_free(self.exact);
    }
};

/// Frees the coarse head and leaves null in its one owner, so every reader sees it gone.
pub fn retireCoarse(coarse: *?RerankCoarse) void {
    if (coarse.*) |*dead| dead.deinit();
    coarse.* = null;
}

/// Shortlist one coarse row `flat` `[rows]` and re-score it through the trunk head.
/// Null retires the coarse head, so every later step lands on the caller's fallback.
fn rerankShortlistRow(
    s: mlx.mlx_stream,
    target: *const Trunk,
    coarse: *?RerankCoarse,
    flat: mlx.mlx_array,
    rows: c_int,
    x_row: mlx.mlx_array,
) !?Shortlist {
    const cands = draftTop32(s, flat, rows) catch |err| {
        // On the engine's stream a launch is never refused for the GPU's sake: a refusal is the request's error, and
        // the head stays for the next request. Only a shape the kernel does not serve declines it there.
        if (mlx.engine.isStream(s) and err != error.UnsupportedTop32Shape) return err;
        log.warn("[mtp] draft rerank shortlist failed ({s}) - dropping to the full readout\n", .{@errorName(err)});
        retireCoarse(coarse);
        return null;
    };
    errdefer _ = mlx.mlx_array_free(cands);

    // Re-score the 32 shortlisted rows through the trunk head's exact storage kind.
    const exact = if (trunk_stq.isStq(target.head.w))
        try rescoreStqTop32(s, target, cands, x_row)
    else if (target.head.s.ctx == null)
        try rescoreDenseTop32(s, target, cands, x_row)
    else
        try rescoreQuantTop32(s, target, cands, x_row);
    return .{ .cands = cands, .exact = exact, .rows = rows };
}

fn rescoreQuantTop32(
    s: mlx.mlx_stream,
    target: *const Trunk,
    cands: mlx.mlx_array,
    x_row: mlx.mlx_array,
) !mlx.mlx_array {
    const qp = try headQuantParams(&target.config, target.head.w, target.head.s);
    var w32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(w32);
    var s32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(s32);
    var b32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(b32);
    try mlx.check(mlx.mlx_take_axis(&w32, target.head.w, cands, 0, s));
    try mlx.check(mlx.mlx_take_axis(&s32, target.head.s, cands, 0, s));
    if (target.head.b.ctx != null)
        try mlx.check(mlx.mlx_take_axis(&b32, target.head.b, cands, 0, s));

    var exact = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(exact);
    try mlx.check(mlx.mlx_quantized_matmul(
        &exact,
        x_row,
        w32,
        s32,
        b32,
        true,
        mlx.mlx_optional_int.some(@intCast(qp.group_size)),
        mlx.mlx_optional_int.some(@intCast(qp.bits)),
        qp.mode.cstr(),
        s,
    ));
    return exact;
}

fn rescoreDenseTop32(
    s: mlx.mlx_stream,
    target: *const Trunk,
    cands: mlx.mlx_array,
    x_row: mlx.mlx_array,
) !mlx.mlx_array {
    var w32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(w32);
    try mlx.check(mlx.mlx_take_axis(&w32, target.head.w, cands, 0, s));
    const x_dt = mlx.mlx_array_dtype(x_row);
    var w32_cast = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(w32_cast);
    const w32_use = if (mlx.mlx_array_dtype(w32) == x_dt) w32 else blk: {
        try mlx.check(mlx.mlx_astype(&w32_cast, w32, x_dt, s));
        break :blk w32_cast;
    };
    const axes = [_]c_int{ 1, 0 };
    var wt32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wt32);
    try mlx.check(mlx.mlx_transpose_axes(&wt32, w32_use, &axes, 2, s));
    var exact = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(exact);
    try mlx.check(mlx.mlx_matmul(&exact, x_row, wt32, s));
    return exact;
}

/// Exact top-32 rescoring for a 4D STQ trellis `lm_head`: each candidate id `c` belongs to an
/// independent 128-column Hadamard block `b = c / 128`, so gathering the 32 fixed blocks
/// (`32 * 128 = 4096` columns, < 1.7% of 248K vocab) preserves fixed D97 shapes with zero CPU
/// sync and zero new Metal kernels while projecting through the exact `trunk_stq.matmul` path.
fn rescoreStqTop32(
    s: mlx.mlx_stream,
    target: *const Trunk,
    cands: mlx.mlx_array,
    x_row: mlx.mlx_array,
) !mlx.mlx_array {
    const tsh = mlx.getShape(target.head.w);
    if (tsh.len != 4 or tsh[0] != 1) return error.UnsupportedDraftHeadShape;
    const in_tiles = tsh[1];
    const out_tiles = tsh[2];
    const n_packed = tsh[3];
    if (@rem(out_tiles, 8) != 0) return error.UnsupportedDraftHeadShape;
    const nblocks = @divExact(out_tiles, 8);
    const dec = headTrellisDecode(target) orelse return error.TrunkQuantMissing;

    const c128_val: u32 = 128;
    const c128 = try mlx.newData(&c128_val, &.{}, .uint32);
    defer _ = mlx.mlx_array_free(c128);

    var block_ids = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(block_ids);
    try mlx.check(mlx.mlx_floor_divide(&block_ids, cands, c128, s));

    var block_base = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(block_base);
    try mlx.check(mlx.mlx_multiply(&block_base, block_ids, c128, s));

    var lane_ids = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(lane_ids);
    try mlx.check(mlx.mlx_subtract(&lane_ids, cands, block_base, s));

    // Gather 32 Hadamard output blocks along the block axis of trellis [in/16, nblocks, 8*n] and svh [nblocks, 128].
    var tr_blocks = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(tr_blocks);
    try mlx.check(mlx.mlx_reshape(&tr_blocks, target.head.w, &[_]c_int{ in_tiles, nblocks, 8 * n_packed }, 3, s));
    var tr_gathered = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(tr_gathered);
    try mlx.check(mlx.mlx_take_axis(&tr_gathered, tr_blocks, block_ids, 1, s));
    var tr_32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(tr_32);
    try mlx.check(mlx.mlx_reshape(&tr_32, tr_gathered, &[_]c_int{ 1, in_tiles, TOP32_K * 8, n_packed }, 4, s));

    var svh_blocks = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(svh_blocks);
    try mlx.check(mlx.mlx_reshape(&svh_blocks, target.head.b, &[_]c_int{ nblocks, 128 }, 2, s));
    var svh_gathered = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(svh_gathered);
    try mlx.check(mlx.mlx_take_axis(&svh_gathered, svh_blocks, block_ids, 0, s));
    var svh_32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(svh_32);
    try mlx.check(mlx.mlx_reshape(&svh_32, svh_gathered, &[_]c_int{ 1, TOP32_K * 128 }, 2, s));

    const block_logits = try trunk_stq.matmul(s, x_row, tr_32, target.head.s, svh_32, dec, false);
    defer _ = mlx.mlx_array_free(block_logits);

    var row_offsets = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(row_offsets);
    try mlx.check(mlx.mlx_arange(&row_offsets, 0.0, @as(f64, @floatFromInt(TOP32_K * 128)), 128.0, .uint32, s));

    var gather_idx = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gather_idx);
    try mlx.check(mlx.mlx_add(&gather_idx, row_offsets, lane_ids, s));

    var block_flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(block_flat);
    try mlx.check(mlx.mlx_reshape(&block_flat, block_logits, &[_]c_int{TOP32_K * 128}, 1, s));

    var picked = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(picked);
    try mlx.check(mlx.mlx_take_axis(&picked, block_flat, gather_idx, 0, s));

    const xsh = mlx.getShape(x_row);
    var out_shape: [8]c_int = undefined;
    if (xsh.len == 0 or xsh.len > out_shape.len) return error.UnsupportedDraftHeadShape;
    @memcpy(out_shape[0..xsh.len], xsh);
    out_shape[xsh.len - 1] = TOP32_K;
    var exact = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(exact);
    try mlx.check(mlx.mlx_reshape(&exact, picked, &out_shape, xsh.len, s));
    return exact;
}

/// The greedy draft's tail: argmax over the re-scored shortlist, mapped back to
/// a vocab id as a lazy int32 array.
pub fn shortlistArgmax(s: mlx.mlx_stream, sl: Shortlist) !mlx.mlx_array {
    var amax = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(amax);
    try mlx.check(mlx.mlx_argmax_axis(&amax, sl.exact, -1, false, s));
    var picked = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(picked);
    try mlx.check(mlx.mlx_take_axis(&picked, sl.cands, amax, 0, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_astype(&out, picked, .int32, s));
    return out;
}

/// The coarse full-vocab readout of one row as a flat `[rows]` array, reserved
/// ids already at `-inf` — the front half every rerank draft shares.
fn rerankCoarseFlat(
    s: mlx.mlx_stream,
    rc: *const RerankCoarse,
    x: mlx.mlx_array,
    suppress_mask: ?mlx.mlx_array,
) !mlx.mlx_array {
    var coarse_logits = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(coarse_logits);
    try mlx.check(mlx.mlx_quantized_matmul(
        &coarse_logits,
        x,
        rc.q.w,
        rc.q.s,
        rc.q.b,
        true,
        mlx.mlx_optional_int.some(@intCast(rc.group_size)),
        // The BUILT width and group, never `rerankCoarseBits()`: the packed
        // geometry implies K, so a per-step env re-read that disagrees with the
        // build does not read a coarser vocab - it reads a different one.
        mlx.mlx_optional_int.some(@intCast(rc.bits)),
        "affine",
        s,
    ));
    try rerankMaskCoarse(s, &coarse_logits, suppress_mask);
    var flat = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(flat);
    const flat_shape = [_]c_int{rc.rows};
    try mlx.check(mlx.mlx_reshape(&flat, coarse_logits, &flat_shape, 1, s));
    return flat;
}

/// `rerankSelect` without its argmax tail: the caller owns the shortlist and
/// decides the proposal over it (argmax for a greedy request, a draw from the
/// draft sampler's filtered softmax for a sampled one). Null means the coarse
/// head is unavailable, exactly as in `rerankSelect`.
pub fn rerankShortlist(
    s: mlx.mlx_stream,
    target: *Trunk,
    coarse: *?RerankCoarse,
    logged: *bool,
    x: mlx.mlx_array,
    suppress_mask: ?mlx.mlx_array,
) !?Shortlist {
    const rc = if (coarse.*) |*p| p else return null;
    const coarse_bits = rc.bits;
    const rows = rc.rows;

    const flat = try rerankCoarseFlat(s, rc, x, suppress_mask);
    defer _ = mlx.mlx_array_free(flat);

    const sl = (try rerankShortlistRow(s, target, coarse, flat, rows, x)) orelse return null;
    if (!logged.*) {
        log.info("[mtp] draft rerank engaged ({d}-bit coarse -> top-32 -> trunk re-score)\n", .{coarse_bits});
        logged.* = true;
    }
    return sl;
}

/// One greedy draft proposal via the rerank scheme: coarse full-vocab readout
/// -> exact top-32 shortlist (two dispatches) -> the trunk head's own 32 rows
/// re-score -> argmax. Returns a lazy [1,1] int32 token id, or NULL when the
/// coarse head is unavailable - never built, or a shortlist-kernel failure
/// just dropped it (`coarse` is freed and nulled in that case, so every later
/// step of the same chain lands on the caller's fallback too).
///
/// PROPOSAL SIDE ONLY: verification still reads the trunk forward's logits, so
/// a coarse miss costs acceptance, never output.
pub fn rerankSelect(
    s: mlx.mlx_stream,
    target: *Trunk,
    coarse: *?RerankCoarse,
    logged: *bool,
    x: mlx.mlx_array,
    suppress_mask: ?mlx.mlx_array,
) !?mlx.mlx_array {
    var sl = (try rerankShortlist(s, target, coarse, logged, x, suppress_mask)) orelse return null;
    defer sl.deinit();
    return try shortlistArgmax(s, sl);
}

fn rerankCoarseRows(s: mlx.mlx_stream, x: mlx.mlx_array, rc: *const RerankCoarse) !mlx.mlx_array {
    const shape = mlx.getShape(x);
    if (shape.len < 2 or shape.len > 3 or shape[0] < 1 or shape[0] > transformer_mod.MAX_BATCH_ROWS) return error.MtpRerankBatchTooWide;
    if (shape.len == 3 and shape[1] != 1) return error.MtpRerankInputShape;
    if (try @import("verify_qmm.zig").mtpCoarseNax(s, x, rc.q.w, rc.q.s, rc.q.b, rc.bits, rc.group_size)) |out| return out;
    if (try transformer_mod.mtpCoarsePairs(s, x, rc.q.w, rc.q.s, rc.q.b, rc.bits, rc.group_size)) |out| return out;
    if (try @import("trunk.zig").msvQmvRows(s, x, rc.q.w, rc.q.s, rc.q.b, rc.bits, rc.group_size)) |out| return out;
    // None of the kernels above cover 2-bit (`mtpCoarseNax` / `mtpCoarsePairs` are 3-bit only,
    // `msvQmvRows` takes 3/4/8), so without this a 2-bit head falls to the
    // per-row loop below and reads the ~159 MB coarse weight N times. One
    // batched qmm reads it once for the whole [N, 1, K] block.
    if (rc.bits == 2) {
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_quantized_matmul(&out, x, rc.q.w, rc.q.s, rc.q.b, true, mlx.mlx_optional_int.some(@intCast(rc.group_size)), mlx.mlx_optional_int.some(@intCast(rc.bits)), "affine", s));
        return out;
    }
    const n: usize = @intCast(shape[0]);
    var parts: [transformer_mod.MAX_BATCH_ROWS]mlx.mlx_array = @splat(.{ .ctx = null });
    defer for (parts[0..n]) |p| {
        if (p.ctx != null) _ = mlx.mlx_array_free(p);
    };
    for (0..n) |i| {
        var start: [3]c_int = @splat(0);
        var stop: [3]c_int = @splat(0);
        const strides: [3]c_int = @splat(1);
        @memcpy(stop[0..shape.len], shape);
        start[0] = @intCast(i);
        stop[0] = @intCast(i + 1);
        var row = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(row);
        try mlx.check(mlx.mlx_slice(&row, x, &start, @intCast(shape.len), &stop, @intCast(shape.len), &strides, @intCast(shape.len), s));
        parts[i] = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_quantized_matmul(&parts[i], row, rc.q.w, rc.q.s, rc.q.b, true, mlx.mlx_optional_int.some(@intCast(rc.group_size)), mlx.mlx_optional_int.some(@intCast(rc.bits)), "affine", s));
    }
    const vec = mlx.mlx_vector_array_new_data(parts[0..n].ptr, n);
    defer _ = mlx.mlx_vector_array_free(vec);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_concatenate_axis(&out, vec, 0, s));
    return out;
}
/// Per-row exact re-scored shortlists from mixer rows `x` `[N,1,H]`: ONE coarse
/// readout over N, then the top-32 select and the 32-row re-score per row.
/// False = the coarse head is unavailable (nothing is written to `out`).
pub fn rerankShortlistsBatched(
    s: mlx.mlx_stream,
    target: *const Trunk,
    coarse: *?RerankCoarse,
    logged: *bool,
    x: mlx.mlx_array,
    suppress_mask: ?mlx.mlx_array,
    out: []Shortlist,
) !bool {
    const rc = if (coarse.*) |*p| p else return false;
    const xsh = mlx.getShape(x);
    if (xsh.len < 2 or xsh.len > 3 or xsh[0] < 1) return error.MtpRerankInputShape;
    const N: usize = @intCast(xsh[0]);
    if (N != out.len) return error.MtpRerankBatchLengthMismatch;
    if (N > transformer_mod.MAX_BATCH_ROWS) return error.MtpRerankBatchTooWide;

    var coarse_logits = try rerankCoarseRows(s, x, rc);
    defer _ = mlx.mlx_array_free(coarse_logits);
    try rerankMaskCoarse(s, &coarse_logits, suppress_mask);
    if (!logged.*) {
        log.info("[mtp] draft rerank engaged ({d}-bit coarse -> top-32 -> trunk re-score)\n", .{rc.bits});
        logged.* = true;
    }

    const rows = rc.rows;
    var built: usize = 0;
    errdefer for (out[0..built]) |*sl| sl.deinit();
    const csh = mlx.getShape(coarse_logits);
    const last = csh[csh.len - 1];
    for (0..N) |i| {
        const i_c: c_int = @intCast(i);
        var row = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(row);
        if (csh.len == 3) {
            try mlx.check(mlx.mlx_slice(&row, coarse_logits, &[_]c_int{ i_c, 0, 0 }, 3, &[_]c_int{ i_c + 1, 1, last }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
        } else {
            try mlx.check(mlx.mlx_slice(&row, coarse_logits, &[_]c_int{ i_c, 0 }, 2, &[_]c_int{ i_c + 1, last }, 2, &[_]c_int{ 1, 1 }, 2, s));
        }
        var flat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(flat);
        try mlx.check(mlx.mlx_reshape(&flat, row, &[_]c_int{rows}, 1, s));
        var xi = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(xi);
        try mlx.check(mlx.mlx_slice(&xi, x, &[_]c_int{ i_c, 0, 0 }, 3, &[_]c_int{ i_c + 1, 1, xsh[xsh.len - 1] }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
        // A shortlist failure retires the coarse head mid-loop; the caller's
        // fallback answers for the whole group, so the rows already built go.
        out[i] = (try rerankShortlistRow(s, target, coarse, flat, rows, xi)) orelse {
            for (out[0..built]) |*sl| sl.deinit();
            return false;
        };
        built = i + 1;
    }
    return true;
}

/// Batched greedy draft ids from mixer rows `x` `[N,1,H]`. Same scheme as
/// `rerankSelect` per row; one coarse readout over N.
pub fn rerankSelectBatched(
    s: mlx.mlx_stream,
    target: *Trunk,
    coarse: *?RerankCoarse,
    logged: *bool,
    x: mlx.mlx_array,
    suppress_mask: ?mlx.mlx_array,
) !?mlx.mlx_array {
    const xsh = mlx.getShape(x);
    if (xsh.len < 2 or xsh.len > 3 or xsh[0] < 1) return error.MtpRerankInputShape;
    const N: usize = @intCast(xsh[0]);
    if (N <= 1) return rerankSelect(s, target, coarse, logged, x, suppress_mask);
    if (N > transformer_mod.MAX_BATCH_ROWS) return error.MtpRerankBatchTooWide;

    var shortlists: [transformer_mod.MAX_BATCH_ROWS]Shortlist = undefined;
    if (!try rerankShortlistsBatched(s, target, coarse, logged, x, suppress_mask, shortlists[0..N])) return null;
    defer for (shortlists[0..N]) |*sl| sl.deinit();

    var id_parts: [transformer_mod.MAX_BATCH_ROWS]mlx.mlx_array = @splat(.{ .ctx = null });
    defer for (id_parts[0..N]) |p| {
        if (p.ctx != null) _ = mlx.mlx_array_free(p);
    };
    for (0..N) |i| {
        const id = try shortlistArgmax(s, shortlists[i]);
        defer _ = mlx.mlx_array_free(id);
        id_parts[i] = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_reshape(&id_parts[i], id, &[_]c_int{ 1, 1 }, 2, s));
    }
    const vec = mlx.mlx_vector_array_new_data(id_parts[0..N].ptr, N);
    defer _ = mlx.mlx_vector_array_free(vec);
    var stacked = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(stacked);
    try mlx.check(mlx.mlx_concatenate_axis(&stacked, vec, 0, s));
    return stacked;
}

/// Sanity bound for index.json / safetensors headers (headers of the largest
/// checkpoints stay well under this).
const checkpoint_header_limit: usize = 64 * 1024 * 1024;

/// Read a file under `dir` fully (bounded); null on absence or overflow.
fn readDirFileAlloc(io: std.Io, allocator: std.mem.Allocator, dir: std.Io.Dir, sub_path: []const u8, limit: usize) ?[]u8 {
    const f = dir.openFile(io, sub_path, .{}) catch return null;
    defer f.close(io);
    var rb: [8192]u8 = undefined;
    var rs = f.reader(io, &rb);
    return rs.interface.allocRemaining(allocator, .limited(limit)) catch null;
}

/// Advertisement probe: does the checkpoint carry a head some built arch ships in its index.
pub fn dirAdvertisesMtp(io: std.Io, allocator: std.mem.Allocator, dir: std.Io.Dir) bool {
    if (arch_config.mtp_head_markers.len == 0) return false;
    const bytes = readDirFileAlloc(io, allocator, dir, "model.safetensors.index.json", checkpoint_header_limit) orelse
        readDirFileAlloc(io, allocator, dir, "consolidated.safetensors.index.json", checkpoint_header_limit) orelse
        return false;
    defer allocator.free(bytes);
    inline for (arch_config.mtp_head_markers) |marker| {
        if (std.mem.indexOf(u8, bytes, marker) != null) return true;
    }
    return false;
}

/// Requantize a row-quantized affine weight `(w, scales, biases)` from
/// `(from_gs, from_bits)` to `(to_gs, to_bits)`, chunk-wise over rows so the
/// dequantized bf16 transient stays bounded (~chunk_rows × in_features × 2 B
/// instead of the whole matrix — a 248K×5120 lm_head would otherwise
/// materialize 2.5 GB). Rows quantize independently in MLX's affine packing,
/// so per-chunk triples concatenate along axis 0 into a valid whole.
///
/// A DENSE source (`scales.ctx == null`, e.g. a bf16 lm_head) skips the
/// dequantize and quantizes the row chunk directly — same chunking, one
/// requantizer.
pub fn requantizeRows(
    s: mlx.mlx_stream,
    w: mlx.mlx_array,
    scales: mlx.mlx_array,
    biases: mlx.mlx_array,
    from_gs: u32,
    from_bits: u32,
    from_mode: [*:0]const u8,
    to_gs: u32,
    to_bits: u32,
    chunk_rows: c_int,
) !QLinear {
    const w_shape = mlx.getShape(w);
    if (w_shape.len != 2) return error.UnsupportedDraftHeadShape;
    const rows: c_int = w_shape[0];

    const wv = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(wv);
    const sv = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(sv);
    const bv = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(bv);

    var r0: c_int = 0;
    while (r0 < rows) : (r0 += chunk_rows) {
        const r1: c_int = @min(rows, r0 + chunk_rows);

        var dense = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(dense);
        if (scales.ctx == null) {
            var raw = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(raw);
            try sliceRows(&raw, w, r0, r1, s);
            try mlx.check(mlx.mlx_astype(&dense, raw, .bfloat16, s));
        } else {
            var wq = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(wq);
            var sq = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(sq);
            var bq = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(bq);
            try sliceRows(&wq, w, r0, r1, s);
            try sliceRows(&sq, scales, r0, r1, s);
            if (biases.ctx != null) try sliceRows(&bq, biases, r0, r1, s);
            try mlx.check(mlx.mlx_dequantize(
                &dense,
                wq,
                sq,
                bq,
                mlx.mlx_optional_int.some(@intCast(from_gs)),
                mlx.mlx_optional_int.some(@intCast(from_bits)),
                from_mode,
                .{}, // global_scale
                .{ .value = .bfloat16, .has_value = true },
                s,
            ));
        }

        try quantizeChunkInto(s, dense, to_gs, to_bits, wv, sv, bv);
    }

    var out = QLinear{
        .w = mlx.mlx_array_new(),
        .s = mlx.mlx_array_new(),
        .b = mlx.mlx_array_new(),
    };
    errdefer out.deinit();
    try mlx.check(mlx.mlx_concatenate_axis(&out.w, wv, 0, s));
    try mlx.check(mlx.mlx_concatenate_axis(&out.s, sv, 0, s));
    try mlx.check(mlx.mlx_concatenate_axis(&out.b, bv, 0, s));
    return out;
}

/// Requantize a 4D STQ trellis bank `[1, in/16, rows/16, n]` with `[1, in]` `suh` and `[1, rows]` `svh`
/// into an affine `(to_gs, to_bits)` `QLinear`, chunked over 128-row Hadamard output blocks so transient
/// memory stays bounded (~chunk_rows * in * 2 B). Splitting `in` into `G = in / 128` grouped banks lets
/// `linearGrouped(I_128)` apply both `H_128` butterflies in 20x fewer FLOPs than a full `[in, in]` matmul
/// on both NAX and non-NAX hardware without adding any Metal kernels.
pub fn requantizeStqRows(
    s: mlx.mlx_stream,
    trellis: mlx.mlx_array,
    suh: mlx.mlx_array,
    svh: mlx.mlx_array,
    dec: sushi_exl3.format.Decode,
    to_gs: u32,
    to_bits: u32,
    chunk_rows: c_int,
) !QLinear {
    const tsh = mlx.getShape(trellis);
    if (tsh.len != 4 or tsh[0] != 1) return error.UnsupportedDraftHeadShape;
    const in_tiles = tsh[1];
    const out_tiles = tsh[2];
    const n_packed = tsh[3];
    const in_dim = in_tiles * 16;
    const rows = out_tiles * 16;
    if (in_dim <= 0 or rows <= 0 or @rem(in_dim, 128) != 0 or @rem(rows, 128) != 0)
        return error.UnsupportedDraftHeadShape;
    if (chunk_rows <= 0 or @rem(chunk_rows, 128) != 0) return error.UnsupportedDraftHeadShape;
    const groups = @divExact(in_dim, 128);

    // Keep temporary grouped-GEMM window tables scoped to this build so none leak into global cache.
    const gemm_scope: ?sushi_exl3.linear.GemmScope = sushi_exl3.linear.GemmScope.begin() catch |err| switch (err) {
        error.GemmScopeOpen => null,
    };
    defer if (gemm_scope) |gs| gs.end();

    var eye_bf16: [128 * 128]u16 = @splat(0);
    for (0..128) |i| eye_bf16[i * 128 + i] = 0x3F80; // bf16 1.0
    const eye_1 = try mlx.newData(&eye_bf16, &[_]c_int{ 1, 128, 128 }, .bfloat16);
    defer _ = mlx.mlx_array_free(eye_1);

    var x_eye = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x_eye);
    if (groups == 1) {
        try mlx.check(mlx.mlx_array_set(&x_eye, eye_1));
    } else {
        try mlx.check(mlx.mlx_repeat_axis(&x_eye, eye_1, groups, 0, s));
    }

    var suh_g = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(suh_g);
    try mlx.check(mlx.mlx_reshape(&suh_g, suh, &[_]c_int{ groups, 128 }, 2, s));

    const wv = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(wv);
    const sv = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(sv);
    const bv = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(bv);

    const ones4 = [_]c_int{ 1, 1, 1, 1 };
    const ones2 = [_]c_int{ 1, 1 };
    const t_axes = [_]c_int{ 1, 0 };

    var r0: c_int = 0;
    while (r0 < rows) : (r0 += chunk_rows) {
        const r1: c_int = @min(rows, r0 + chunk_rows);
        const c: c_int = r1 - r0;
        const c_tiles = @divExact(c, 16);

        var tr_slice = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(tr_slice);
        try mlx.check(mlx.mlx_slice(
            &tr_slice,
            trellis,
            &[_]c_int{ 0, 0, @divExact(r0, 16), 0 },
            4,
            &[_]c_int{ 1, in_tiles, @divExact(r1, 16), n_packed },
            4,
            &ones4,
            4,
            s,
        ));
        var tr_contig = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(tr_contig);
        try mlx.check(mlx.mlx_contiguous(&tr_contig, tr_slice, false, s));
        var tr_g = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(tr_g);
        try mlx.check(mlx.mlx_reshape(&tr_g, tr_contig, &[_]c_int{ groups, 8, c_tiles, n_packed }, 4, s));

        var svh_slice = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(svh_slice);
        try mlx.check(mlx.mlx_slice(&svh_slice, svh, &[_]c_int{ 0, r0 }, 2, &[_]c_int{ 1, r1 }, 2, &ones2, 2, s));
        var svh_g = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(svh_g);
        if (groups == 1) {
            try mlx.check(mlx.mlx_contiguous(&svh_g, svh_slice, false, s));
        } else {
            try mlx.check(mlx.mlx_repeat_axis(&svh_g, svh_slice, groups, 0, s));
        }

        const y = try sushi_exl3.linear.linearGrouped(s, x_eye, .{ .trellis = tr_g, .suh = suh_g, .svh = svh_g }, dec);
        defer _ = mlx.mlx_array_free(y);

        var wt_chunk = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(wt_chunk);
        try mlx.check(mlx.mlx_reshape(&wt_chunk, y, &[_]c_int{ in_dim, c }, 2, s));

        var dense_t = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(dense_t);
        try mlx.check(mlx.mlx_transpose_axes(&dense_t, wt_chunk, &t_axes, 2, s));

        var dense = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(dense);
        try mlx.check(mlx.mlx_contiguous(&dense, dense_t, false, s));

        try quantizeChunkInto(s, dense, to_gs, to_bits, wv, sv, bv);
    }

    var out = QLinear{
        .w = mlx.mlx_array_new(),
        .s = mlx.mlx_array_new(),
        .b = mlx.mlx_array_new(),
    };
    errdefer out.deinit();
    try mlx.check(mlx.mlx_concatenate_axis(&out.w, wv, 0, s));
    try mlx.check(mlx.mlx_concatenate_axis(&out.s, sv, 0, s));
    try mlx.check(mlx.mlx_concatenate_axis(&out.b, bv, 0, s));
    return out;
}

fn quantizeChunkInto(
    s: mlx.mlx_stream,
    dense: mlx.mlx_array,
    to_gs: u32,
    to_bits: u32,
    wv: mlx.mlx_vector_array,
    sv: mlx.mlx_vector_array,
    bv: mlx.mlx_vector_array,
) !void {
    var triple = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(triple);
    try mlx.check(mlx.mlx_quantize(
        &triple,
        dense,
        mlx.mlx_optional_int.some(@intCast(to_gs)),
        mlx.mlx_optional_int.some(@intCast(to_bits)),
        "affine",
        .{}, // global_scale
        s,
    ));
    if (mlx.mlx_vector_array_size(triple) != 3) return error.UnexpectedQuantizeOutput;
    var part = [3]mlx.mlx_array{ mlx.mlx_array_new(), mlx.mlx_array_new(), mlx.mlx_array_new() };
    defer {
        for (part) |p| _ = mlx.mlx_array_free(p);
    }
    try mlx.check(mlx.mlx_vector_array_get(&part[0], triple, 0));
    try mlx.check(mlx.mlx_vector_array_get(&part[1], triple, 1));
    try mlx.check(mlx.mlx_vector_array_get(&part[2], triple, 2));
    // Realize the chunk so its dense transient can be reclaimed before
    // the next chunk builds (lazy eval would otherwise stack them all).
    {
        const ev = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(ev);
        for (part) |p| _ = mlx.mlx_vector_array_append_value(ev, p);
        try mlx.check(mlx.mlx_eval(ev));
    }
    _ = mlx.mlx_vector_array_append_value(wv, part[0]);
    _ = mlx.mlx_vector_array_append_value(sv, part[1]);
    _ = mlx.mlx_vector_array_append_value(bv, part[2]);
}

fn sliceRows(out: *mlx.mlx_array, src: mlx.mlx_array, r0: c_int, r1: c_int, s: mlx.mlx_stream) !void {
    const shape = mlx.getShape(src);
    const start = [_]c_int{ r0, 0 };
    const stop = [_]c_int{ r1, shape[1] };
    const strides = [_]c_int{ 1, 1 };
    try mlx.check(mlx.mlx_slice(out, src, &start, 2, &stop, 2, &strides, 2, s));
}

/// The trunk lm_head's TRUE quant params, via the same dtype-gated resolver
/// the trunk itself uses: uint8 scales → the config's non-affine mode (a raw
/// geometry solve mis-reads mxfp8 8-bit/gs32 as AFFINE 8-bit/gs32 — issue
/// #81, "Biases must be provided" crash on biasless heads); float scales →
/// exact per-geometry affine solve (the head's bits routinely differ from
/// the trunk global on mixed checkpoints — an 8-bit head over a 2-bit trunk).
fn headQuantParams(config: *const model_mod.ModelConfig, w: mlx.mlx_array, sc: mlx.mlx_array) error{InvalidQuantParams}!transformer_mod.QuantParams {
    return transformer_mod.computeQuantParams(config, w, sc, config.hidden_size);
}

pub const StepOut = struct {
    /// `[1, 1, vocab]` LAST-row logits, or `.ctx == null` when the caller did
    /// not ask for `.logits` (multi-row calls never project the history rows —
    /// only the last row feeds the draft chain).
    logits: mlx.mlx_array,
    /// MTP post-norm hidden — the next depth's `hidden` input. `[1, 1, H]`
    /// (last row) under `.logits`, the full `[1, L, H]` otherwise.
    hidden_next: mlx.mlx_array,
    /// The vector the TARGET's lm_head consumes, for `.mixed` steps. Null on
    /// every arm where that is just `hidden_next`; non-null on
    /// qwen4_exp, whose `hidden_next` is the PRE-mixer stream and whose
    /// lm_head input is the mixer output. Owned by the caller when non-null.
    rerank_x: mlx.mlx_array = .{ .ctx = null },
};

/// What a head step owes its caller. `want_logits: bool` could not tell the
/// two zero-logits cases apart: a history append wants nothing past the
/// stream, while a rerank draft still needs the vector the lm_head consumes.
pub const StepWant = enum {
    /// Last-row logits (and the last-row hidden).
    logits,
    /// No logits, but the lm_head's INPUT vector for the last row — the
    /// rerank draft path.
    mixed,
    /// Nothing past the stream: committed-history appends.
    none,
};

pub const MropeContext = mrope.PositionContext;

// ── Draft-rerank shortlist (port of the mlx.fast challenge draft-rerank
// scheme, submission 942e5ab2 in mlx.fast-qwen-3.8-mtp-challenge) ──
//
// PROPOSAL SIDE ONLY: a coarse 2-bit requant of the trunk lm_head scores the
// full vocab, an exact top-32 shortlist is taken in TWO dispatches (MLX's
// GPU argpartition is a full multi-block argsort — 14 dependent dispatches
// for 32 read values), and the trunk head's own 32 rows re-score the
// shortlist. The draft is the trunk's argmax over those rows, so whenever
// the coarse top-32 contains the trunk argmax the draft IS the trunk's
// choice — acceptance rides the trunk's order at ~2-bit readout cost.
// Verification is untouched: a coarse miss costs acceptance, never output.
//
// Ordinal: a monotone map from float into uint32 inducing (value asc, NaN
// above every number, -0.0 == +0.0). Real values never map to 0, so the
// zero-initialized empty slots below can never be selected while a
// simdgroup still has real candidates (guaranteed by rows >= TILES*TG).
pub const TOP32_ORDINAL_HEADER =
    \\inline uint sushi_top32_ordinal(float v) {
    \\    if (isnan(v))  { return 0xFFFFFFFFu; }
    \\    if (v == 0.0f) { return 0x80000000u; }
    \\    uint u = as_type<uint>(v);
    \\    return (u & 0x80000000u) ? (~u) : (u | 0x80000000u);
    \\}
;

// Stage 1: TILES threadgroups partition [0, RC); each emits its local top 32
// as (ordinal, index) pairs — TILES * 32 candidates. Selection is 32 rounds
// of simd_max over per-thread slots with a `taken` bitmask (hence the
// PER_THREAD <= 32 static_assert), then one simdgroup reduces the
// threadgroup's per-simd lists the same way.
pub const TOP32_PARTIAL_SRC =
    \\const uint REAL_COUNT = (uint)RC;
    \\constexpr uint TG_SIZE    = 256;
    \\constexpr uint STRIDE     = 64u * 256u;
    \\const uint PER_THREAD = (REAL_COUNT + STRIDE - 1u) / STRIDE;
    \\constexpr uint TOPK       = 32;
    \\constexpr uint SIMD_SIZE  = 32;
    \\constexpr uint NSIMD      = TG_SIZE / SIMD_SIZE;
    \\constexpr uint PB         = (NSIMD * TOPK) / SIMD_SIZE;
    \\#ifndef SUSHI_METALLIB
    \\static_assert(PB <= 32, "PB exceeds tk2-bitmask width");
    \\#endif
    \\
    \\uint tile = threadgroup_position_in_grid.x;
    \\uint tid  = thread_position_in_threadgroup.x;
    \\uint lane = thread_index_in_simdgroup;
    \\uint sg   = simdgroup_index_in_threadgroup;
    \\
    \\uint ord[32];
    \\uint idx[32];
    \\for (uint t = 0; t < PER_THREAD; ++t) { ord[t] = 0u; idx[t] = 0u; }
    \\uint n = 0;
    \\for (uint i = tile * TG_SIZE + tid; i < REAL_COUNT; i += STRIDE) {
    \\    ord[n] = sushi_top32_ordinal(float(logits[i]));
    \\    idx[n] = i;
    \\    n++;
    \\}
    \\
    \\threadgroup uint sc_ord[NSIMD * TOPK];
    \\threadgroup uint sc_idx[NSIMD * TOPK];
    \\
    \\uint taken = 0u;
    \\for (uint r = 0; r < TOPK; ++r) {
    \\    uint bo = 0u, bi = 0u, bs = 0xFFFFFFFFu;
    \\    for (uint t = 0; t < PER_THREAD; ++t) {
    \\        if ((taken & (1u << t)) != 0u) { continue; }
    \\        if (ord[t] > bo || (ord[t] == bo && idx[t] > bi)) {
    \\            bo = ord[t]; bi = idx[t]; bs = t;
    \\        }
    \\    }
    \\    uint mo = simd_max(bo);
    \\    uint mi = simd_max((bo == mo) ? bi : 0u);
    \\    if (bs != 0xFFFFFFFFu && bo == mo && bi == mi) {
    \\        taken |= (1u << bs);
    \\    }
    \\    if (lane == 0) {
    \\        sc_ord[sg * TOPK + r] = mo;
    \\        sc_idx[sg * TOPK + r] = mi;
    \\    }
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\if (sg == 0) {
    \\    uint o2[PB];
    \\    uint i2[PB];
    \\    for (uint t = 0; t < PB; ++t) {
    \\        uint p = t * SIMD_SIZE + lane;
    \\        o2[t] = sc_ord[p];
    \\        i2[t] = sc_idx[p];
    \\    }
    \\    uint tk2 = 0u;
    \\    for (uint r = 0; r < TOPK; ++r) {
    \\        uint bo = 0u, bi = 0u, bs = 0xFFFFFFFFu;
    \\        for (uint t = 0; t < PB; ++t) {
    \\            if ((tk2 & (1u << t)) != 0u) { continue; }
    \\            if (o2[t] > bo || (o2[t] == bo && i2[t] > bi)) {
    \\                bo = o2[t]; bi = i2[t]; bs = t;
    \\            }
    \\        }
    \\        uint mo = simd_max(bo);
    \\        uint mi = simd_max((bo == mo) ? bi : 0u);
    \\        if (bs != 0xFFFFFFFFu && bo == mo && bi == mi) {
    \\            tk2 |= (1u << bs);
    \\        }
    \\        if (lane == 0) {
    \\            cand_ord[tile * TOPK + r] = mo;
    \\            cand_idx[tile * TOPK + r] = mi;
    \\        }
    \\    }
    \\}
;

// Stage 2: one threadgroup reduces the TILES*32 candidates to the final 32
// ids (written ascending by (value, index) — consumers are order-blind).
pub const TOP32_FINAL_SRC =
    \\constexpr uint TG_SIZE    = 256;
    \\constexpr uint PER_THREAD = 8;
    \\constexpr uint TOPK       = 32;
    \\constexpr uint SIMD_SIZE  = 32;
    \\constexpr uint NSIMD      = TG_SIZE / SIMD_SIZE;
    \\constexpr uint PB         = (NSIMD * TOPK) / SIMD_SIZE;
    \\
    \\uint tid  = thread_position_in_threadgroup.x;
    \\uint lane = thread_index_in_simdgroup;
    \\uint sg   = simdgroup_index_in_threadgroup;
    \\
    \\uint ord[PER_THREAD];
    \\uint idx[PER_THREAD];
    \\for (uint t = 0; t < PER_THREAD; ++t) {
    \\    uint p = t * TG_SIZE + tid;
    \\    ord[t] = cand_ord[p];
    \\    idx[t] = cand_idx[p];
    \\}
    \\
    \\threadgroup uint sc_ord[NSIMD * TOPK];
    \\threadgroup uint sc_idx[NSIMD * TOPK];
    \\
    \\uint taken = 0u;
    \\for (uint r = 0; r < TOPK; ++r) {
    \\    uint bo = 0u, bi = 0u, bs = 0xFFFFFFFFu;
    \\    for (uint t = 0; t < PER_THREAD; ++t) {
    \\        if ((taken & (1u << t)) != 0u) { continue; }
    \\        if (ord[t] > bo || (ord[t] == bo && idx[t] > bi)) {
    \\            bo = ord[t]; bi = idx[t]; bs = t;
    \\        }
    \\    }
    \\    uint mo = simd_max(bo);
    \\    uint mi = simd_max((bo == mo) ? bi : 0u);
    \\    if (bs != 0xFFFFFFFFu && bo == mo && bi == mi) {
    \\        taken |= (1u << bs);
    \\    }
    \\    if (lane == 0) {
    \\        sc_ord[sg * TOPK + r] = mo;
    \\        sc_idx[sg * TOPK + r] = mi;
    \\    }
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\if (sg == 0) {
    \\    uint o2[PB];
    \\    uint i2[PB];
    \\    for (uint t = 0; t < PB; ++t) {
    \\        uint p = t * SIMD_SIZE + lane;
    \\        o2[t] = sc_ord[p];
    \\        i2[t] = sc_idx[p];
    \\    }
    \\    uint tk2 = 0u;
    \\    for (uint r = 0; r < TOPK; ++r) {
    \\        uint bo = 0u, bi = 0u, bs = 0xFFFFFFFFu;
    \\        for (uint t = 0; t < PB; ++t) {
    \\            if ((tk2 & (1u << t)) != 0u) { continue; }
    \\            if (o2[t] > bo || (o2[t] == bo && i2[t] > bi)) {
    \\                bo = o2[t]; bi = i2[t]; bs = t;
    \\            }
    \\        }
    \\        uint mo = simd_max(bo);
    \\        uint mi = simd_max((bo == mo) ? bi : 0u);
    \\        if (bs != 0xFFFFFFFFu && bo == mo && bi == mi) {
    \\            tk2 |= (1u << bs);
    \\        }
    \\        if (lane == 0) { token_ids[TOPK - 1u - r] = mi; }
    \\    }
    \\}
;

const TOP32_K: c_int = 32;
const TOP32_TG: c_int = 256;
const TOP32_TILES: c_int = 64;
const TOP32_CANDS: c_int = TOP32_TILES * TOP32_K;
/// Minimum row count: below TILES*TG some simdgroups hold fewer than 32 real
/// candidates and the zero-initialized empty slots become reachable.
pub const TOP32_MIN_ROWS: c_int = TOP32_TILES * TOP32_TG;

var top32_partial_cached: ?mlx.mlx_fast_metal_kernel = null;
var top32_final_cached: ?mlx.mlx_fast_metal_kernel = null;

fn getTop32Partial() !mlx.mlx_fast_metal_kernel {
    if (top32_partial_cached) |k| return k;
    const input_names = [_][*:0]const u8{"logits"};
    const output_names = [_][*:0]const u8{ "cand_ord", "cand_idx" };
    const in_vec = mlx.mlx_vector_string_new_data(&input_names, input_names.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(&output_names, output_names.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const kernel = mlx.mlx_fast_metal_kernel_new(
        "sushi_mtp_top32_partial",
        in_vec,
        out_vec,
        TOP32_PARTIAL_SRC,
        TOP32_ORDINAL_HEADER,
        true,
        false,
    );
    if (kernel.ctx == null) return error.MetalKernelCompileFailed;
    top32_partial_cached = kernel;
    return kernel;
}

fn getTop32Final() !mlx.mlx_fast_metal_kernel {
    if (top32_final_cached) |k| return k;
    const input_names = [_][*:0]const u8{ "cand_ord", "cand_idx" };
    const output_names = [_][*:0]const u8{"token_ids"};
    const in_vec = mlx.mlx_vector_string_new_data(&input_names, input_names.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(&output_names, output_names.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const kernel = mlx.mlx_fast_metal_kernel_new(
        "sushi_mtp_top32_finalize",
        in_vec,
        out_vec,
        TOP32_FINAL_SRC,
        "",
        true,
        false,
    );
    if (kernel.ctx == null) return error.MetalKernelCompileFailed;
    top32_final_cached = kernel;
    return kernel;
}

/// Exact top-32 ids of `row` ([rows], any float dtype) as a lazy [32] uint32
/// array, ascending by (value, index) — ties break toward the higher index,
/// NaN above every number. `rows` rides as a template int (stable per model,
/// so MLX caches one specialization per vocab width).
pub fn draftTop32(s: mlx.mlx_stream, row: mlx.mlx_array, rows: c_int) !mlx.mlx_array {
    if (!mlx.streamIsGpu(s)) return error.MetalKernelNeedsGpuStream;
    if (rows < TOP32_MIN_ROWS) return error.UnsupportedTop32Shape;
    const per_thread = @divTrunc(rows + TOP32_TILES * TOP32_TG - 1, TOP32_TILES * TOP32_TG);
    if (per_thread > 32) return error.UnsupportedTop32Shape;

    const pk = try getTop32Partial();
    var cand_ord = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cand_ord);
    var cand_idx = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cand_idx);
    {
        const cfg = mlx.mlx_fast_metal_kernel_config_new();
        defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
        const cand_shape = [_]c_int{TOP32_CANDS};
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &cand_shape, 1, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &cand_shape, 1, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, TOP32_TILES * TOP32_TG, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, TOP32_TG, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "RC", rows));
        const inputs = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(inputs);
        _ = mlx.mlx_vector_array_append_value(inputs, row);
        var outputs = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(outputs);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outputs, pk, inputs, cfg, s));
        try mlx.check(mlx.mlx_vector_array_get(&cand_ord, outputs, 0));
        try mlx.check(mlx.mlx_vector_array_get(&cand_idx, outputs, 1));
    }

    const fk = try getTop32Final();
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    const out_shape = [_]c_int{TOP32_K};
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &out_shape, 1, .uint32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, TOP32_TG, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, TOP32_TG, 1, 1));
    const inputs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(inputs);
    _ = mlx.mlx_vector_array_append_value(inputs, cand_ord);
    _ = mlx.mlx_vector_array_append_value(inputs, cand_idx);
    var outputs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outputs);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outputs, fk, inputs, cfg, s));
    var token_ids = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(token_ids);
    try mlx.check(mlx.mlx_vector_array_get(&token_ids, outputs, 0));
    return token_ids;
}

// ── Tests ──

const testing = std.testing;

test "mtp: requantizeRows round-trips through a finer re-encode (chunked)" {
    const s = mlx.gpuStream();
    const rows: usize = 64;
    const cols: usize = 256;

    var prng = std.Random.DefaultPrng.init(42);
    const buf = try testing.allocator.alloc(f32, rows * cols);
    defer testing.allocator.free(buf);
    for (buf) |*x| x.* = prng.random().floatNorm(f32);
    const shape = [_]c_int{ @intCast(rows), @intCast(cols) };
    const dense_f32 = mlx.mlx_array_new_data(buf.ptr, &shape, 2, .float32);
    defer _ = mlx.mlx_array_free(dense_f32);
    var dense = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(dense);
    try mlx.check(mlx.mlx_astype(&dense, dense_f32, .bfloat16, s));

    // "Trunk" 4-bit/gs64 triple.
    var triple = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(triple);
    try mlx.check(mlx.mlx_quantize(&triple, dense, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(4), "affine", .{}, s));
    var q4 = QLinear{ .w = mlx.mlx_array_new(), .s = mlx.mlx_array_new(), .b = mlx.mlx_array_new() };
    defer q4.deinit();
    try mlx.check(mlx.mlx_vector_array_get(&q4.w, triple, 0));
    try mlx.check(mlx.mlx_vector_array_get(&q4.s, triple, 1));
    try mlx.check(mlx.mlx_vector_array_get(&q4.b, triple, 2));

    // Requantize to 8-bit/gs64, chunked at 16 rows (4 chunks → exercises concat).
    var q8 = try requantizeRows(s, q4.w, q4.s, q4.b, 64, 4, "affine", 64, 8, 16);
    defer q8.deinit();

    // Dequantize both and compare — an 8-bit re-encode of 4-bit-quantized
    // values is near-lossless, so cosine must be ~1.
    var deq = [2]mlx.mlx_array{ mlx.mlx_array_new(), mlx.mlx_array_new() };
    defer for (deq) |d| {
        _ = mlx.mlx_array_free(d);
    };
    try mlx.check(mlx.mlx_dequantize(&deq[0], q4.w, q4.s, q4.b, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(4), "affine", .{}, .{ .value = .float32, .has_value = true }, s));
    try mlx.check(mlx.mlx_dequantize(&deq[1], q8.w, q8.s, q8.b, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(8), "affine", .{}, .{ .value = .float32, .has_value = true }, s));
    for (deq) |d| try mlx.check(mlx.mlx_array_eval(d));

    const a = mlx.mlx_array_data_float32(deq[0]).?;
    const b = mlx.mlx_array_data_float32(deq[1]).?;
    var dot: f64 = 0;
    var na: f64 = 0;
    var nb: f64 = 0;
    for (0..rows * cols) |i| {
        dot += @as(f64, a[i]) * b[i];
        na += @as(f64, a[i]) * a[i];
        nb += @as(f64, b[i]) * b[i];
    }
    const cos = dot / (@sqrt(na) * @sqrt(nb));
    try testing.expect(cos > 0.999);

    // Shape sanity: 8-bit packs 4 in-features per u32 → cols/4 packed cols.
    const w8_shape = mlx.getShape(q8.w);
    try testing.expectEqual(@as(c_int, @intCast(rows)), w8_shape[0]);
    try testing.expectEqual(@as(c_int, @intCast(cols / 4)), w8_shape[1]);
}

test "mtp: requantizeRows accepts a non-affine (mxfp8) source — the issue-#81 draft-head path" {
    // With headQuantParams fixed, buildDraftHead on an mxfp8 trunk passes
    // mode="mxfp8" and the load path's null-ctx biases into requantizeRows.
    // The source dequantize must ride that without demanding affine biases
    // (else the crash just moves from the first forward to bind time), and
    // the 3-bit affine draft re-encode must stay correlated.
    const s = mlx.gpuStream();
    const rows: usize = 64;
    const cols: usize = 256;

    var prng = std.Random.DefaultPrng.init(7);
    const buf = try testing.allocator.alloc(f32, rows * cols);
    defer testing.allocator.free(buf);
    for (buf) |*x| x.* = prng.random().floatNorm(f32);
    const shape = [_]c_int{ @intCast(rows), @intCast(cols) };
    const dense_f32 = mlx.mlx_array_new_data(buf.ptr, &shape, 2, .float32);
    defer _ = mlx.mlx_array_free(dense_f32);
    var dense = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(dense);
    try mlx.check(mlx.mlx_astype(&dense, dense_f32, .bfloat16, s));

    // mxfp8 "trunk head": a (w, scales) pair — no biases tensor, by design.
    var pair = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(pair);
    try mlx.check(mlx.mlx_quantize(&pair, dense, mlx.mlx_optional_int.some(32), mlx.mlx_optional_int.some(8), "mxfp8", .{}, s));
    var qmx = QLinear{ .w = mlx.mlx_array_new(), .s = mlx.mlx_array_new(), .b = mlx.mlx_array_new() };
    defer qmx.deinit();
    try mlx.check(mlx.mlx_vector_array_get(&qmx.w, pair, 0));
    try mlx.check(mlx.mlx_vector_array_get(&qmx.s, pair, 1));
    // qmx.b stays null-ctx — exactly what the load path hands buildDraftHead.

    // The live buildDraftHead call shape: 3-bit/gs64 draft re-encode, chunked.
    var q3 = try requantizeRows(s, qmx.w, qmx.s, qmx.b, 32, 8, "mxfp8", 64, 3, 16);
    defer q3.deinit();

    var deq = [2]mlx.mlx_array{ mlx.mlx_array_new(), mlx.mlx_array_new() };
    defer for (deq) |d| {
        _ = mlx.mlx_array_free(d);
    };
    try mlx.check(mlx.mlx_dequantize(&deq[0], qmx.w, qmx.s, qmx.b, mlx.mlx_optional_int.some(32), mlx.mlx_optional_int.some(8), "mxfp8", .{}, .{ .value = .float32, .has_value = true }, s));
    try mlx.check(mlx.mlx_dequantize(&deq[1], q3.w, q3.s, q3.b, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(3), "affine", .{}, .{ .value = .float32, .has_value = true }, s));
    for (deq) |d| try mlx.check(mlx.mlx_array_eval(d));

    const a = mlx.mlx_array_data_float32(deq[0]).?;
    const b = mlx.mlx_array_data_float32(deq[1]).?;
    var dot: f64 = 0;
    var na: f64 = 0;
    var nb: f64 = 0;
    for (0..rows * cols) |i| {
        dot += @as(f64, a[i]) * b[i];
        na += @as(f64, a[i]) * a[i];
        nb += @as(f64, b[i]) * b[i];
    }
    const cos = dot / (@sqrt(na) * @sqrt(nb));
    try testing.expect(cos > 0.95);
}

test "mtp: headQuantParams never mis-resolves a non-affine lm_head as affine (issue #81)" {
    // An mxfp8 8-bit/gs32 lm_head's GEOMETRY coincidentally solves as a valid
    // affine 8-bit/gs32 (w [V, H/4] u32, scales [V, H/32]) — but the scales
    // are fp8-encoded uint8 and no biases tensor exists, so a mode="affine"
    // matmul/dequantize throws "Biases must be provided for affine
    // quantization" and kills the first MTP forward. The scales-dtype gate
    // (uint8 → the config's non-affine mode) must win over the geometry
    // shortcut, exactly as computeQuantParams resolves the trunk.
    const s = mlx.gpuStream();
    const H = 512;
    const V = 8;

    const mk = struct {
        fn arr(shape: []const c_int, dt: mlx.mlx_dtype, st: mlx.mlx_stream) !mlx.mlx_array {
            var a = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(a);
            try mlx.check(mlx.mlx_zeros(&a, shape.ptr, shape.len, dt, st));
            return a;
        }
    };

    // mxfp8 head: w [V, H*8/32] u32, scales [V, H/32] u8.
    const w8 = try mk.arr(&.{ V, H * 8 / 32 }, .uint32, s);
    defer _ = mlx.mlx_array_free(w8);
    const s8 = try mk.arr(&.{ V, H / 32 }, .uint8, s);
    defer _ = mlx.mlx_array_free(s8);

    var cfg = model_mod.ModelConfig{};
    cfg.hidden_size = H;
    cfg.quant_bits = 8;
    cfg.quant_group_size = 32;
    cfg.quant_mode = .mxfp8;

    const qp8 = try headQuantParams(&cfg, w8, s8);
    try testing.expectEqual(model_mod.QuantMode.mxfp8, qp8.mode);
    try testing.expectEqual(@as(u32, 8), qp8.bits);
    try testing.expectEqual(@as(u32, 32), qp8.group_size);

    // mxfp4 (same class, 4-bit/gs32 — also a false-positive affine geometry).
    const w4 = try mk.arr(&.{ V, H * 4 / 32 }, .uint32, s);
    defer _ = mlx.mlx_array_free(w4);
    cfg.quant_bits = 4;
    cfg.quant_mode = .mxfp4;
    const qp4 = try headQuantParams(&cfg, w4, s8);
    try testing.expectEqual(model_mod.QuantMode.mxfp4, qp4.mode);

    // Characterization (green before AND after): the mixed-AFFINE shape this
    // function exists for — an 8-bit/gs32 head (bf16 scales) over a
    // 2-bit/gs64 trunk still resolves per-geometry, never per-config.
    const sb = try mk.arr(&.{ V, H / 32 }, .bfloat16, s);
    defer _ = mlx.mlx_array_free(sb);
    cfg.quant_bits = 2;
    cfg.quant_group_size = 64;
    cfg.quant_mode = .affine;
    const qpa = try headQuantParams(&cfg, w8, sb);
    try testing.expectEqual(model_mod.QuantMode.affine, qpa.mode);
    try testing.expectEqual(@as(u32, 8), qpa.bits);
    try testing.expectEqual(@as(u32, 32), qpa.group_size);
}

/// A bare Trunk carrying nothing but a quantized lm_head + the config
/// fields `headQuantParams` reads. Every function under test touches exactly
/// those, which is the property that let the qwen4_exp head reuse the scheme.
/// A minimal target for the rerank scheme: a Trunk carrying nothing
/// but a quantized `lm_head`, which is all the scheme ever reads. `pub` so
/// the qwen4 arm's tests in generate.zig build the same target.
pub const RerankFixture = struct {
    xfm: Trunk,
    dense: mlx.mlx_array,
    vocab: c_int,
    hidden: c_int,

    pub fn init(s: mlx.mlx_stream, vocab: c_int, hidden: c_int, bits: u32, gs: u32, seed: u64) !RerankFixture {
        var prng = std.Random.DefaultPrng.init(seed);
        const rand = prng.random();
        const n: usize = @intCast(vocab * hidden);
        const buf = try testing.allocator.alloc(f32, n);
        defer testing.allocator.free(buf);
        // bf16-exact levels: the dense reference and the requantized source
        // must not differ by a rounding the test would read as a rerank miss.
        for (buf) |*v| v.* = @as(f32, @floatFromInt(rand.intRangeAtMost(i32, -128, 127))) * 0.0078125;
        const shape = [_]c_int{ vocab, hidden };
        const f32_arr = try mlx.newData(buf.ptr, &shape, .float32);
        defer _ = mlx.mlx_array_free(f32_arr);
        var dense = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(dense);
        try mlx.check(mlx.mlx_astype(&dense, f32_arr, .bfloat16, s));

        var qv = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(qv);
        try mlx.check(mlx.mlx_quantize(
            &qv,
            dense,
            mlx.mlx_optional_int.some(@intCast(gs)),
            mlx.mlx_optional_int.some(@intCast(bits)),
            "affine",
            .{ .ctx = null },
            s,
        ));
        var xfm: Trunk = undefined;
        xfm.arch_state = .{};
        xfm.cells = .{};
        xfm.spec_capture_ssm = false;
        xfm.suppress_mask = null;
        xfm.config = .{};
        xfm.config.hidden_size = @intCast(hidden);
        xfm.config.quant_mode = .affine;
        xfm.config.quant_bits = bits;
        xfm.config.quant_group_size = gs;
        xfm.s = s;
        xfm.head = .{
            .w = mlx.mlx_array_new(),
            .s = mlx.mlx_array_new(),
            .b = mlx.mlx_array_new(),
        };
        try mlx.check(mlx.mlx_vector_array_get(&xfm.head.w, qv, 0));
        try mlx.check(mlx.mlx_vector_array_get(&xfm.head.s, qv, 1));
        try mlx.check(mlx.mlx_vector_array_get(&xfm.head.b, qv, 2));
        xfm.head.linear = try Linear.bind(&xfm.config, xfm.head.w, xfm.head.s, xfm.head.b);
        return .{ .xfm = xfm, .dense = dense, .vocab = vocab, .hidden = hidden };
    }

    pub fn deinit(self: *RerankFixture) void {
        _ = mlx.mlx_array_free(self.dense);
        _ = mlx.mlx_array_free(self.xfm.head.w);
        _ = mlx.mlx_array_free(self.xfm.head.s);
        _ = mlx.mlx_array_free(self.xfm.head.b);
    }

    /// `[1, 1, hidden]` bf16 activation.
    fn randomX(self: *const RerankFixture, s: mlx.mlx_stream, seed: u64) !mlx.mlx_array {
        var prng = std.Random.DefaultPrng.init(seed);
        const rand = prng.random();
        const buf = try testing.allocator.alloc(f32, @intCast(self.hidden));
        defer testing.allocator.free(buf);
        for (buf) |*v| v.* = @as(f32, @floatFromInt(rand.intRangeAtMost(i32, -64, 63))) * 0.015625;
        const shape = [_]c_int{ 1, 1, self.hidden };
        const f32_arr = try mlx.newData(buf.ptr, &shape, .float32);
        defer _ = mlx.mlx_array_free(f32_arr);
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_astype(&out, f32_arr, .bfloat16, s));
        return out;
    }

    /// The full-vocab logits the real head would produce — the exact answer
    /// the rerank is judged against.
    fn exactLogits(self: *const RerankFixture, s: mlx.mlx_stream, x: mlx.mlx_array) !mlx.mlx_array {
        const qp = try headQuantParams(&self.xfm.config, self.xfm.head.w, self.xfm.head.s);
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_quantized_matmul(
            &out,
            x,
            self.xfm.head.w,
            self.xfm.head.s,
            self.xfm.head.b,
            true,
            mlx.mlx_optional_int.some(@intCast(qp.group_size)),
            mlx.mlx_optional_int.some(@intCast(qp.bits)),
            qp.mode.cstr(),
            s,
        ));
        return out;
    }
};

fn readIdScalar(arr: mlx.mlx_array) !u32 {
    try mlx.check(mlx.mlx_array_eval(arr));
    var v: i32 = 0;
    try mlx.check(mlx.mlx_array_item_int32(&v, arr));
    return @intCast(v);
}

fn readRow(allocator: std.mem.Allocator, s: mlx.mlx_stream, arr: mlx.mlx_array, n: usize) ![]f32 {
    var f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(f);
    try mlx.check(mlx.mlx_astype(&f, arr, .float32, s));
    try mlx.check(mlx.mlx_array_eval(f));
    const ptr = mlx.mlx_array_data_float32(f) orelse return error.NoData;
    const out = try allocator.alloc(f32, n);
    @memcpy(out, ptr[0..n]);
    return out;
}

test "mtp: draft rerank returns the exact argmax whenever it is inside the coarse shortlist" {
    // The scheme's whole contract. The coarse head only SHORTLISTS; the 32
    // survivors are re-scored through the real head's own rows, so the pick is
    // exact given the shortlist — and matches the full-vocab argmax exactly
    // when the coarse pass kept it. A miss costs ACCEPTANCE (the trunk verify
    // rejects a bad draft), never output, which is why the bar is conditional
    // rather than an equality on every draw.
    //
    // The bar is on the drafted token's exact LOGIT, not its id. A random
    // small head ties constantly — 256-wide dot products of bf16-exact levels
    // through an 8-bit quantizer collide, and the tie rate is scale-invariant
    // — and under a tie the host's first-max and a GPU argmax over the
    // shortlist's own ordering disagree on the id while agreeing on the value.
    // Two ids with the same logit are the same draft as far as acceptance is
    // concerned; convicting on the id would be judging our output against our
    // output's ordering. Id equality is still demanded wherever the reference's
    // OWN margin says the winner is unique.
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const allocator = testing.allocator;

    // Vocab must clear TOP32_MIN_ROWS with a ragged tail, like the top32 test.
    var fx = try RerankFixture.init(s, TOP32_MIN_ROWS + 96, 256, 8, 64, 0x5EED);
    defer fx.deinit();

    const coarse = (try buildRerankCoarse(s, &fx.xfm, 3)) orelse return error.CoarseBuildDeclined;
    var slot: ?RerankCoarse = coarse;
    defer if (slot) |*q| q.deinit();
    var logged = false;

    // Two different fp paths read the same rows (a full-width qmm vs a 32-row
    // gathered one), so equality between them is approximate by construction.
    const eps: f32 = 1e-3;
    var kept: u32 = 0;
    var decisive: u32 = 0;
    var draws: u32 = 0;
    var seed: u64 = 1;
    while (seed <= 8) : (seed += 1) {
        const x = try fx.randomX(s, seed);
        defer _ = mlx.mlx_array_free(x);

        const exact = try fx.exactLogits(s, x);
        defer _ = mlx.mlx_array_free(exact);
        const ex = try readRow(allocator, s, exact, @intCast(fx.vocab));
        defer allocator.free(ex);
        var want: u32 = 0;
        for (ex, 0..) |v, i| if (v > ex[want]) {
            want = @intCast(i);
        };

        const picked_arr = (try rerankSelect(s, &fx.xfm, &slot, &logged, x, null)) orelse
            return error.RerankDeclined;
        defer _ = mlx.mlx_array_free(picked_arr);
        const picked = try readIdScalar(picked_arr);
        draws += 1;

        // What the coarse pass actually shortlisted, read the same way the
        // scheme reads it.
        var coarse_logits = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(coarse_logits);
        try mlx.check(mlx.mlx_quantized_matmul(
            &coarse_logits,
            x,
            slot.?.q.w,
            slot.?.q.s,
            slot.?.q.b,
            true,
            mlx.mlx_optional_int.some(64),
            mlx.mlx_optional_int.some(3),
            "affine",
            s,
        ));
        var flat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(flat);
        const flat_shape = [_]c_int{fx.vocab};
        try mlx.check(mlx.mlx_reshape(&flat, coarse_logits, &flat_shape, 1, s));
        const cands = try draftTop32(s, flat, fx.vocab);
        defer _ = mlx.mlx_array_free(cands);
        try mlx.check(mlx.mlx_array_eval(cands));
        const cand_ptr = mlx.mlx_array_data_uint32(cands) orelse return error.NoData;

        var picked_in_list = false;
        var best_in_list: u32 = cand_ptr[0];
        var runner_up: f32 = -std.math.inf(f32);
        for (cand_ptr[0..32]) |c| {
            if (c == picked) picked_in_list = true;
            if (ex[c] > ex[best_in_list]) best_in_list = c;
        }
        // The reference's OWN margin: the gap between the shortlist's best and
        // the best OTHER value in it. Zero means the winner is not unique and
        // no id assertion is decidable.
        for (cand_ptr[0..32]) |c| {
            if (c == best_in_list) continue;
            if (ex[c] > runner_up) runner_up = ex[c];
        }
        const unique = (ex[best_in_list] - runner_up) > eps;

        // Unconditional: the pick is always FROM the shortlist and always
        // carries the shortlist's best exact logit. That is the re-scoring
        // step's own bar and it holds whether or not the coarse pass kept the
        // true argmax.
        try testing.expect(picked_in_list);
        try testing.expectApproxEqAbs(ex[best_in_list], ex[picked], eps);
        // Under a unique winner the id is decidable, so demand it.
        if (unique) {
            decisive += 1;
            try testing.expectEqual(best_in_list, picked);
        }

        // Conditional: the shortlist kept a row scoring the global max => the
        // drafted token scores the global max. This is the property acceptance
        // actually depends on — the trunk verify compares TOKENS, and two rows
        // with the same logit are the same draft.
        if (@abs(ex[best_in_list] - ex[want]) <= eps) {
            try testing.expectApproxEqAbs(ex[want], ex[picked], eps);
            kept += 1;
        }
    }
    // A coarse head that never keeps the argmax would satisfy every assertion
    // above while proposing garbage every step — the acceptance collapse this
    // change would otherwise ship silently.
    try testing.expect(kept * 2 >= draws);
    // And a fixture that ties on every draw would make the id bar vacuous.
    try testing.expect(decisive > 0);
}

extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
extern "c" fn unsetenv(name: [*:0]const u8) c_int;

test "mtp: the coarse rerank head drafts at its BUILT width, not the env's current one" {
    // The width a coarse head is READ at is a property of the BUILT weights.
    // `rerankCoarseBits()` is the env-backed BUILD default; re-reading it per
    // draft step means a head packed at one width gets dispatched at another
    // the moment the variable moves — a retune between build and draft, or any
    // caller passing `buildRerankCoarse` an explicit width, which both the
    // qwen4 and MiMo arms do. Packed geometry implies K, so a mismatched
    // width does not degrade gracefully: it reads a different vocab entirely.
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const allocator = testing.allocator;

    var fx = try RerankFixture.init(s, TOP32_MIN_ROWS + 96, 256, 8, 64, 0x5EED);
    defer fx.deinit();

    // Built at 3 bits...
    const coarse = (try buildRerankCoarse(s, &fx.xfm, 3)) orelse return error.CoarseBuildDeclined;
    var slot: ?RerankCoarse = coarse;
    defer if (slot) |*q| q.deinit();
    // ...and the head SAYS so, without asking the environment.
    try testing.expectEqual(@as(u32, 3), slot.?.bits);
    try testing.expectEqual(@as(u32, 64), slot.?.group_size);
    try testing.expectEqual(fx.vocab, slot.?.rows);

    // ...while the environment now says 2. Every draft below must still be
    // dispatched at 3.
    _ = setenv("SUSHI_MTP_DRAFT_HEAD_BITS", "2", 1);
    defer _ = unsetenv("SUSHI_MTP_DRAFT_HEAD_BITS");
    try testing.expectEqual(@as(u32, 2), rerankCoarseBits());

    var logged = false;
    const eps: f32 = 1e-3;
    var kept: u32 = 0;
    var draws: u32 = 0;
    var seed: u64 = 1;
    while (seed <= 8) : (seed += 1) {
        const x = try fx.randomX(s, seed);
        defer _ = mlx.mlx_array_free(x);

        const exact = try fx.exactLogits(s, x);
        defer _ = mlx.mlx_array_free(exact);
        const ex = try readRow(allocator, s, exact, @intCast(fx.vocab));
        defer allocator.free(ex);
        var want: u32 = 0;
        for (ex, 0..) |v, i| if (v > ex[want]) {
            want = @intCast(i);
        };

        const picked_arr = (try rerankSelect(s, &fx.xfm, &slot, &logged, x, null)) orelse
            return error.RerankDeclined;
        defer _ = mlx.mlx_array_free(picked_arr);
        const picked = try readIdScalar(picked_arr);
        draws += 1;

        // The shortlist the 3-bit head actually produces — read at 3 bits,
        // which is the whole point.
        var coarse_logits = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(coarse_logits);
        try mlx.check(mlx.mlx_quantized_matmul(
            &coarse_logits,
            x,
            slot.?.q.w,
            slot.?.q.s,
            slot.?.q.b,
            true,
            mlx.mlx_optional_int.some(64),
            mlx.mlx_optional_int.some(3),
            "affine",
            s,
        ));
        var flat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(flat);
        const flat_shape = [_]c_int{fx.vocab};
        try mlx.check(mlx.mlx_reshape(&flat, coarse_logits, &flat_shape, 1, s));
        const cands = try draftTop32(s, flat, fx.vocab);
        defer _ = mlx.mlx_array_free(cands);
        try mlx.check(mlx.mlx_array_eval(cands));
        const cand_ptr = mlx.mlx_array_data_uint32(cands) orelse return error.NoData;

        var picked_in_list = false;
        var best_in_list: u32 = cand_ptr[0];
        for (cand_ptr[0..32]) |c| {
            if (c == picked) picked_in_list = true;
            if (ex[c] > ex[best_in_list]) best_in_list = c;
        }
        // The draft came from the BUILT head's shortlist and carries its best
        // exact logit. Dispatched at any other width it comes from somewhere
        // else entirely.
        try testing.expect(picked_in_list);
        try testing.expectApproxEqAbs(ex[best_in_list], ex[picked], eps);
        if (@abs(ex[best_in_list] - ex[want]) <= eps) kept += 1;
    }
    // And the 3-bit head is still a USEFUL shortlister — a mis-dispatched read
    // that happened to stay in range would not be.
    try testing.expect(kept * 2 >= draws);
}

test "mtp: batched rerank ids equal N solo rerankSelect" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    var fx = try RerankFixture.init(s, TOP32_MIN_ROWS + 96, 256, 8, 64, 0xBA7C);
    defer fx.deinit();
    const coarse = (try buildRerankCoarse(s, &fx.xfm, 3)) orelse return error.CoarseBuildDeclined;
    var slot: ?RerankCoarse = coarse;
    defer if (slot) |*q| q.deinit();
    var logged = false;
    const xa = try fx.randomX(s, 11);
    defer _ = mlx.mlx_array_free(xa);
    const xb = try fx.randomX(s, 23);
    defer _ = mlx.mlx_array_free(xb);
    const sa = (try rerankSelect(s, &fx.xfm, &slot, &logged, xa, null)) orelse return error.SoloRerankDeclined;
    defer _ = mlx.mlx_array_free(sa);
    const sb = (try rerankSelect(s, &fx.xfm, &slot, &logged, xb, null)) orelse return error.SoloRerankDeclined;
    defer _ = mlx.mlx_array_free(sb);
    const vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(vec);
    _ = mlx.mlx_vector_array_append_value(vec, xa);
    _ = mlx.mlx_vector_array_append_value(vec, xb);
    var stacked = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(stacked);
    try mlx.check(mlx.mlx_concatenate_axis(&stacked, vec, 0, s));
    const bat = (try rerankSelectBatched(s, &fx.xfm, &slot, &logged, stacked, null)) orelse return error.BatchedRerankDeclined;
    defer _ = mlx.mlx_array_free(bat);
    var a0 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(a0);
    var a1 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(a1);
    try mlx.check(mlx.mlx_slice(&a0, bat, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ 1, 1 }, 2, &[_]c_int{ 1, 1 }, 2, s));
    try mlx.check(mlx.mlx_slice(&a1, bat, &[_]c_int{ 1, 0 }, 2, &[_]c_int{ 2, 1 }, 2, &[_]c_int{ 1, 1 }, 2, s));
    try testing.expectEqual(try readIdScalar(sa), try readIdScalar(a0));
    try testing.expectEqual(try readIdScalar(sb), try readIdScalar(a1));
}

test "mtp: rerankSelect declines without a coarse head, and the full readout is the exact argmax" {
    // The fallback is not decoration: `canRerankDrafts` false, a build refusal
    // and a mid-chain shortlist failure all land here, and the answer must
    // still be a legal draft — the full-vocab argmax, which is what the qwen4
    // head did before this change.
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const allocator = testing.allocator;

    var fx = try RerankFixture.init(s, TOP32_MIN_ROWS + 96, 256, 8, 64, 0xA11CE);
    defer fx.deinit();

    var none: ?RerankCoarse = null;
    var logged = false;
    const x = try fx.randomX(s, 7);
    defer _ = mlx.mlx_array_free(x);
    try testing.expect((try rerankSelect(s, &fx.xfm, &none, &logged, x, null)) == null);
    try testing.expect(!logged);

    const exact = try fx.exactLogits(s, x);
    defer _ = mlx.mlx_array_free(exact);
    const ex = try readRow(allocator, s, exact, @intCast(fx.vocab));
    defer allocator.free(ex);
    var want: u32 = 0;
    for (ex, 0..) |v, i| if (v > ex[want]) {
        want = @intCast(i);
    };

    const got = try fullReadoutArgmax(s, &fx.xfm, x, null);
    defer _ = mlx.mlx_array_free(got);
    try testing.expectEqual(want, try readIdScalar(got));
}

test "mtp: on the engine's stream a coarse build or a shortlist refused at any checked call or pool buffer fails by its error, and the head stays" {
    // A launch there is never refused for the GPU's sake: declining would serve the load or every later request on
    // the full readout, a different load from the one that was asked for.
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("test_support.zig").restoreEngine(was);
    defer mlx.fault.disarm();
    const es = mlx.engine.stream();
    var fx = try RerankFixture.init(es, TOP32_MIN_ROWS + 96, 256, 8, 64, 0xFA17);
    defer fx.deinit();
    const x = try fx.randomX(es, 3);
    defer _ = mlx.mlx_array_free(x);

    var k: u64 = 1;
    while (true) : (k += 1) {
        mlx.fault.arm(k);
        const got = buildRerankCoarse(es, &fx.xfm, 3);
        const fired = mlx.fault.didFire();
        mlx.fault.disarm();
        if (got) |built| {
            var b = built;
            if (b) |*q| q.deinit();
            try testing.expect(!fired);
            break;
        } else |_| try testing.expect(fired);
    }

    var coarse: ?RerankCoarse = (try buildRerankCoarse(es, &fx.xfm, 3)) orelse return error.CoarseBuildDeclined;
    defer if (coarse) |*q| q.deinit();
    var logged = false;
    k = 1;
    while (true) : (k += 1) {
        mlx.fault.arm(k);
        const got = rerankShortlist(es, &fx.xfm, &coarse, &logged, x, null);
        const fired = mlx.fault.didFire();
        mlx.fault.disarm();
        try testing.expect(coarse != null);
        if (got) |sl| {
            var l = (sl orelse return error.ShortlistDeclined);
            l.deinit();
            try testing.expect(!fired);
            break;
        } else |_| try testing.expect(fired);
    }

    // The pool refusing any one buffer of a shortlist (the engine's own kernels among them) is its error alike.
    defer mlx.engine.fault.disarm();
    const c0 = mlx.engine.fault.count();
    {
        var l = (try rerankShortlist(es, &fx.xfm, &coarse, &logged, x, null)) orelse return error.ShortlistDeclined;
        l.deinit();
    }
    const total = mlx.engine.fault.count() - c0;
    try testing.expect(total > 0);
    var b: u64 = 1;
    while (b <= total) : (b += 1) {
        mlx.engine.fault.arm(b);
        const got = rerankShortlist(es, &fx.xfm, &coarse, &logged, x, null);
        mlx.engine.fault.disarm();
        var said: [300]u8 = undefined;
        if (got) |sl| {
            var l = (sl orelse return error.ShortlistDeclined);
            l.deinit();
        } else |_| _ = mlx.takeError(&said);
        try testing.expect(coarse != null);
    }
}

test "mtp: a suppressed id is never drafted, through the coarse shortlist or the full readout" {
    // The mask goes on the COARSE row, not the re-scored 32: a reserved id
    // that never enters the shortlist cannot be re-scored back into the draft.
    // Both paths are checked because a rerank build refusal silently routes
    // every draft through the other one.
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const allocator = testing.allocator;

    var fx = try RerankFixture.init(s, TOP32_MIN_ROWS + 96, 256, 8, 64, 0xBEEF);
    defer fx.deinit();
    const x = try fx.randomX(s, 3);
    defer _ = mlx.mlx_array_free(x);

    const exact = try fx.exactLogits(s, x);
    defer _ = mlx.mlx_array_free(exact);
    const ex = try readRow(allocator, s, exact, @intCast(fx.vocab));
    defer allocator.free(ex);
    var want: u32 = 0;
    for (ex, 0..) |v, i| if (v > ex[want]) {
        want = @intCast(i);
    };

    // Suppress exactly the winner.
    const mask_buf = try allocator.alloc(bool, @intCast(fx.vocab));
    defer allocator.free(mask_buf);
    @memset(mask_buf, false);
    mask_buf[want] = true;
    const mask_shape = [_]c_int{fx.vocab};
    const mask = mlx.mlx_array_new_data(mask_buf.ptr, &mask_shape, 1, .bool_);
    defer _ = mlx.mlx_array_free(mask);

    const coarse = (try buildRerankCoarse(s, &fx.xfm, 3)) orelse return error.CoarseBuildDeclined;
    var slot: ?RerankCoarse = coarse;
    defer if (slot) |*q| q.deinit();
    var logged = false;
    const picked_arr = (try rerankSelect(s, &fx.xfm, &slot, &logged, x, mask)) orelse
        return error.RerankDeclined;
    defer _ = mlx.mlx_array_free(picked_arr);
    try testing.expect((try readIdScalar(picked_arr)) != want);

    const full = try fullReadoutArgmax(s, &fx.xfm, x, mask);
    defer _ = mlx.mlx_array_free(full);
    try testing.expect((try readIdScalar(full)) != want);
}

test "mtp: coarse draft width is the env's when set, else the family default; an unreadable value turns it off" {
    try testing.expectEqual(@as(u32, 3), draftHeadBitsFrom(null, 3));
    try testing.expectEqual(@as(u32, 2), draftHeadBitsFrom(null, 2));
    try testing.expectEqual(@as(u32, 3), draftHeadBitsFrom("3", 2));
    try testing.expectEqual(@as(u32, 4), draftHeadBitsFrom("4", 2));
    try testing.expectEqual(@as(u32, 0), draftHeadBitsFrom("0", 2));
    try testing.expectEqual(@as(u32, 0), draftHeadBitsFrom("off", 2));
    try testing.expectEqual(@as(u32, 0), draftHeadBitsFrom("5", 3));
}

test "mtp: rerankCoarseBytes prices the packed weights AND both bf16 group tables" {
    // The build log claims a size; a bill that forgot scales+biases would
    // under-report the qwen4 coarse head by 40 MB.
    // 248320 x 2560 at 3 bits = 238.4 MiB packed, + 2 x (248320 x 40 x 2 B).
    const packed_mib: u64 = 248320 * 2560 * 3 / 8;
    const tables: u64 = 2 * (248320 * (2560 / 64) * 2);
    try testing.expectEqual(packed_mib + tables, rerankCoarseBytes(248320, 2560, 3));
    // 2-bit is exactly two thirds of the packed half, tables unchanged.
    try testing.expectEqual(248320 * 2560 * 2 / 8 + tables, rerankCoarseBytes(248320, 2560, 2));
}

test "mtp: draftTop32 matches a host top-32 reference (bf16, ties, -inf)" {
    const allocator = testing.allocator;
    const s = mlx.mlx_default_gpu_stream_new();

    // Two widths: the guard edge (just past TILES*TG with a ragged tail) and
    // the live qwen4 vocab.
    const counts = [_]c_int{ TOP32_MIN_ROWS + 7, 248320 };
    var prng = std.Random.DefaultPrng.init(0x7031);
    const rand = prng.random();

    for (counts) |n| {
        const un: usize = @intCast(n);
        // bf16-exact values with deliberate duplicates (ties) and a few -inf
        // (the suppress-mask spelling).
        const vals = try allocator.alloc(f32, un);
        defer allocator.free(vals);
        for (vals) |*v| {
            const level: f32 = @floatFromInt(rand.intRangeAtMost(i32, -512, 511));
            v.* = level * 0.125; // exact in bf16
        }
        vals[0] = -std.math.inf(f32);
        vals[un / 2] = -std.math.inf(f32);

        const shape = [_]c_int{n};
        const row_f32 = mlx.mlx_array_new_data(vals.ptr, &shape, 1, .float32);
        defer _ = mlx.mlx_array_free(row_f32);
        var row = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(row);
        try mlx.check(mlx.mlx_astype(&row, row_f32, .bfloat16, s));

        const ids = try draftTop32(s, row, n);
        defer _ = mlx.mlx_array_free(ids);
        try mlx.check(mlx.mlx_array_eval(ids));
        const ids_ptr = mlx.mlx_array_data_uint32(ids) orelse return error.NoData;

        // Host reference: (value asc, index asc), take the tail 32.
        const Entry = struct { v: f32, i: u32 };
        const entries = try allocator.alloc(Entry, un);
        defer allocator.free(entries);
        for (vals, 0..) |v, i| entries[i] = .{ .v = v, .i = @intCast(i) };
        std.mem.sort(Entry, entries, {}, struct {
            fn lt(_: void, a: Entry, b: Entry) bool {
                if (a.v != b.v) return a.v < b.v;
                return a.i < b.i;
            }
        }.lt);

        var expect_set = std.AutoHashMap(u32, void).init(allocator);
        defer expect_set.deinit();
        for (entries[un - 32 ..]) |e| try expect_set.put(e.i, {});

        for (0..32) |k| {
            const id = ids_ptr[k];
            try testing.expect(expect_set.contains(id));
            _ = expect_set.remove(id); // no duplicates either
        }
        try testing.expectEqual(@as(u32, 0), expect_set.count());
    }
}

test "adaptiveDepthCapForMachine names the row it applied" {
    // The cap must be nameable at runtime or an M1 Pro's depth=4 is
    // indistinguishable from the EV controller having chosen 4 by itself —
    // same reason `dflash.blockCapForMachine` carries a label.
    try testing.expectEqualStrings("m1-pro", adaptiveDepthCapForMachine("Apple M1 Pro", 6).label);
    try testing.expectEqualStrings("m4-max", adaptiveDepthCapForMachine("Apple M4 Max", 6).label);
    try testing.expectEqualStrings("default", adaptiveDepthCapForMachine("", 6).label);
}

test "base M4 caps at 4 where M4 Pro/Max keep the default (2026-08-22 sweep)" {
    // Depth 4 is the only width where the cap BINDS, collapsing the plan to
    // one chunk; from 5 on every round pays an extension sync for ~1 more
    // accepted token and loses 17%. The probe's cost cliff says 6 here.
    try testing.expectEqual(@as(u32, 4), adaptiveDepthCapForMachine("Apple M4", 6).cap);
    try testing.expectEqualStrings("m4-base", adaptiveDepthCapForMachine("Apple M4", 6).label);
    try testing.expectEqual(@as(u32, 6), adaptiveDepthCapForMachine("Apple M4 Pro", 6).cap);
    try testing.expectEqual(@as(u32, 6), adaptiveDepthCapForMachine("Apple M4 Max", 6).cap);
    // Every row above is a HUMAN sweep and outranks the boot probe.
    for ([_][]const u8{ "Apple M4", "Apple M4 Max", "Apple M1 Pro", "Apple M5" }) |c| {
        try testing.expect(adaptiveDepthCapForMachine(c, 6).measured);
    }
    try testing.expect(!adaptiveDepthCapForMachine("Apple M2 Pro", 6).measured);
}

test "adaptiveDepthCapForMachine: measured rows only, unmeasured chips keep the default" {
    try testing.expectEqual(@as(u32, 4), adaptiveDepthCapForMachine("Apple M1 Pro", 6).cap);
    try testing.expectEqual(@as(u32, 6), adaptiveDepthCapForMachine("Apple M1 Max", 6).cap);
    try testing.expectEqual(@as(u32, 6), adaptiveDepthCapForMachine("", 6).cap);
}

test "adaptiveDepthCapForMachine: base M5 caps at 4, Pro/Max/Ultra keep the default" {
    try testing.expectEqual(@as(u32, 4), adaptiveDepthCapForMachine("Apple M5", 6).cap);
    try testing.expectEqualStrings("m5", adaptiveDepthCapForMachine("Apple M5", 6).label);
    try testing.expectEqual(@as(u32, 6), adaptiveDepthCapForMachine("Apple M5 Pro", 6).cap);
    try testing.expectEqual(@as(u32, 6), adaptiveDepthCapForMachine("Apple M5 Max", 6).cap);
    try testing.expectEqual(@as(u32, 6), adaptiveDepthCapForMachine("Apple M5 Ultra", 6).cap);
}

test "mtpCtxWithinLimit: 0 is unlimited and the ceiling is inclusive" {
    try testing.expect(mtpCtxWithinLimit(0, 0));
    try testing.expect(mtpCtxWithinLimit(0, 1_000_000));

    try testing.expect(mtpCtxWithinLimit(4096, 4095));
    try testing.expect(mtpCtxWithinLimit(4096, 4096));
    try testing.expect(!mtpCtxWithinLimit(4096, 4097));
    try testing.expect(!mtpCtxWithinLimit(4096, 1_000_000));

    try testing.expect(mtpCtxWithinLimit(1, 1));
    try testing.expect(!mtpCtxWithinLimit(1, 2));
}

test "mtp: row-axis coarse logits equal each solo readout" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    var fx = try RerankFixture.init(s, TOP32_MIN_ROWS + 96, 2560, 8, 64, 0x3B17);
    defer fx.deinit();
    var rc = (try buildRerankCoarse(s, &fx.xfm, 3)) orelse return error.CoarseBuildDeclined;
    defer rc.deinit();
    const verify_qmm = @import("verify_qmm.zig");
    const nax_gate = @import("nax_gate.zig");
    const nax_hw = nax_gate.verifyQmmNaxAvailable() and nax_gate.qsaNaxOsOk();

    // Precompute the 32 random inputs and solo reference readouts once so
    // every (force_off_nax, n) pass shares the same GPU results.
    const max_n: usize = 32;
    var all_parts: [max_n]mlx.mlx_array = @splat(.{ .ctx = null });
    defer for (all_parts) |x| {
        if (x.ctx != null) _ = mlx.mlx_array_free(x);
    };
    var all_wants: [max_n]mlx.mlx_array = @splat(.{ .ctx = null });
    defer for (all_wants) |w| {
        if (w.ctx != null) _ = mlx.mlx_array_free(w);
    };
    var all_wants_f32: [max_n]mlx.mlx_array = @splat(.{ .ctx = null });
    defer for (all_wants_f32) |wf| {
        if (wf.ctx != null) _ = mlx.mlx_array_free(wf);
    };
    for (0..max_n) |i| {
        all_parts[i] = try fx.randomX(s, 17 + i);
        all_wants[i] = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_quantized_matmul(&all_wants[i], all_parts[i], rc.q.w, rc.q.s, rc.q.b, true, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(3), "affine", s));
        if (nax_hw) {
            all_wants_f32[i] = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_astype(&all_wants_f32[i], all_wants[i], .float32, s));
        }
    }

    // Pass 1: active hardware path (NAX `mtpCoarseNax` for n in 3..64 on M5+).
    // Pass 2 (on NAX hardware): pin bit-for-bit parity for both SIMD and the per-row fallback.
    for ([_]bool{ false, true }) |force_off_nax| {
        if (force_off_nax and !nax_hw) continue;
        const off = if (force_off_nax) sushi_exl3.device.forceMatrix(false) else null;
        defer if (off) |guard| guard.end();
        const use_nax = nax_hw and !force_off_nax;

        for ([_]usize{ 2, 4, 8, 17, 32 }) |n| {
            if (n == 32 and !use_nax) continue;
            const vec = mlx.mlx_vector_array_new_data(all_parts[0..n].ptr, n);
            defer _ = mlx.mlx_vector_array_free(vec);
            var x = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(x);
            try mlx.check(mlx.mlx_concatenate_axis(&x, vec, 0, s));
            const before = moe_gqmv.mtp_head_row_dispatches;
            const nax_before = verify_qmm.mtp_coarse_nax_dispatches;
            const got = try rerankCoarseRows(s, x, &rc);
            defer _ = mlx.mlx_array_free(got);
            const expect_nax = use_nax and n >= 3 and n <= 64;
            try testing.expectEqual(@as(usize, if (expect_nax) 1 else 0), verify_qmm.mtp_coarse_nax_dispatches - nax_before);
            try testing.expectEqual(@as(usize, if (!expect_nax and n <= 16) 1 else 0), moe_gqmv.mtp_head_row_dispatches - before);
            for (0..n) |i| {
                const want = all_wants[i];
                var row = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(row);
                try mlx.check(mlx.mlx_slice(&row, got, &[_]c_int{ @intCast(i), 0, 0 }, 3, &[_]c_int{ @intCast(i + 1), 1, rc.rows }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
                if (expect_nax) {
                    var rf = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(rf);
                    try mlx.check(mlx.mlx_astype(&rf, row, .float32, s));
                    try mlx.check(mlx.mlx_array_eval(rf));
                    try mlx.check(mlx.mlx_array_eval(all_wants_f32[i]));
                    const rd = mlx.mlx_array_data_float32(rf).?;
                    const wd = mlx.mlx_array_data_float32(all_wants_f32[i]).?;
                    var dot_rw: f64 = 0.0;
                    var norm_r: f64 = 0.0;
                    var norm_w: f64 = 0.0;
                    var sq_err: f64 = 0.0;
                    var max_rel: f64 = 0.0;
                    for (0..@intCast(rc.rows)) |j| {
                        const rj: f64 = rd[j];
                        const wj: f64 = wd[j];
                        try testing.expect(std.math.isFinite(rj));
                        const diff = rj - wj;
                        dot_rw += rj * wj;
                        norm_r += rj * rj;
                        norm_w += wj * wj;
                        sq_err += diff * diff;
                        const rel = @abs(diff) / @max(@as(f64, 1.0), @abs(wj));
                        if (rel > max_rel) max_rel = rel;
                    }
                    const cos = dot_rw / (@sqrt(norm_r) * @sqrt(norm_w));
                    const rms_rel = @sqrt(sq_err / norm_w);
                    if (cos < 0.9999 or rms_rel > 0.01 or max_rel > 0.25) {
                        std.debug.print("coarse NAX logits differ: N={d} row={d} cos={d:.6} rms_rel={d:.6} max_rel={d:.6}\n", .{ n, i, cos, rms_rel, max_rel });
                    }
                    try testing.expect(cos >= 0.9999);
                    try testing.expect(rms_rel <= 0.01);
                    try testing.expect(max_rel <= 0.25);
                } else {
                    var same = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(same);
                    try mlx.check(mlx.mlx_array_equal(&same, row, want, false, s));
                    try mlx.check(mlx.mlx_array_eval(same));
                    var equal: bool = false;
                    try mlx.check(mlx.mlx_array_item_bool(&equal, same));
                    if (!equal) std.debug.print("coarse logits differ: N={d} row={d}\n", .{ n, i });
                    try testing.expect(equal);
                }
            }
        }
    }
}

test "rerankCoarseRows: 2-bit batched readout matches per-row qmm" {
    try mlx.requireGpu();
    const K: usize = 256;
    const V: usize = 64;
    const bits: u32 = 2;
    const group_size: u32 = 64;

    var prng = std.Random.DefaultPrng.init(0x2b17);
    const rand = prng.random();

    const w_f32 = try testing.allocator.alloc(f32, V * K);
    defer testing.allocator.free(w_f32);
    for (w_f32) |*v| v.* = rand.float(f32) * 2.0 - 1.0;

    const x_f32 = try testing.allocator.alloc(f32, 32 * K);
    defer testing.allocator.free(x_f32);
    for (x_f32) |*v| v.* = rand.float(f32) * 2.0 - 1.0;

    for ([_]bool{ false, true }) |on_engine| {
        const was = mlx.engine.enabled;
        mlx.engine.enabled = on_engine;
        defer @import("test_support.zig").restoreEngine(was);
        const s = if (on_engine) mlx.engine.stream() else mlx.gpuStream();
        const scope = mlx.engine.enter(s);
        defer scope.end();

        const w_shape = [_]c_int{ @intCast(V), @intCast(K) };
        const w_f32_arr = try mlx.newData(w_f32.ptr, &w_shape, .float32);
        defer _ = mlx.mlx_array_free(w_f32_arr);
        var w_bf = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_astype(&w_bf, w_f32_arr, .bfloat16, s));
        defer _ = mlx.mlx_array_free(w_bf);

        var triple = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(triple);
        try mlx.check(mlx.mlx_quantize(&triple, w_bf, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(2), "affine", .{}, s));

        var rc = RerankCoarse{
            .q = .{ .w = mlx.mlx_array_new(), .s = mlx.mlx_array_new(), .b = mlx.mlx_array_new() },
            .bits = bits,
            .group_size = group_size,
            .rows = @intCast(V),
        };
        defer rc.deinit();
        try mlx.check(mlx.mlx_vector_array_get(&rc.q.w, triple, 0));
        try mlx.check(mlx.mlx_vector_array_get(&rc.q.s, triple, 1));
        try mlx.check(mlx.mlx_vector_array_get(&rc.q.b, triple, 2));

        // Cover 1-row qmv, multi-row qmvWide, and >=vlimit qmm/splitK for both 2D [N, K] and 3D [N, 1, K].
        for ([_]usize{ 1, 4, 8, 16, 32 }) |N| {
            for ([_]bool{ false, true }) |is_2d| {
                const x_f32_arr = if (is_2d) blk: {
                    const sh2 = [_]c_int{ @intCast(N), @intCast(K) };
                    break :blk try mlx.newData(x_f32[0 .. N * K].ptr, &sh2, .float32);
                } else blk: {
                    const sh3 = [_]c_int{ @intCast(N), 1, @intCast(K) };
                    break :blk try mlx.newData(x_f32[0 .. N * K].ptr, &sh3, .float32);
                };
                defer _ = mlx.mlx_array_free(x_f32_arr);
                var x_bf = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_astype(&x_bf, x_f32_arr, .bfloat16, s));
                defer _ = mlx.mlx_array_free(x_bf);

                const got = try rerankCoarseRows(s, x_bf, &rc);
                defer _ = mlx.mlx_array_free(got);
                const gsh = mlx.getShape(got);
                if (is_2d) {
                    try testing.expectEqual(@as(usize, 2), gsh.len);
                    try testing.expectEqual(@as(c_int, @intCast(N)), gsh[0]);
                    try testing.expectEqual(@as(c_int, @intCast(V)), gsh[1]);
                } else {
                    try testing.expectEqual(@as(usize, 3), gsh.len);
                    try testing.expectEqual(@as(c_int, @intCast(N)), gsh[0]);
                    try testing.expectEqual(@as(c_int, 1), gsh[1]);
                    try testing.expectEqual(@as(c_int, @intCast(V)), gsh[2]);
                }
                var got_f32 = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(got_f32);
                try mlx.check(mlx.mlx_astype(&got_f32, got, .float32, s));
                try mlx.check(mlx.mlx_array_eval(got_f32));
                const got_ptr = mlx.mlx_array_data_float32(got_f32) orelse return error.NoData;

                // Compare first, middle, and last rows against solo qmm (covers all 32 without 32x eval overhead).
                const check_rows = [_]usize{ 0, N / 2, N - 1 };
                for (check_rows) |i| {
                    const row_shape = [_]c_int{ 1, 1, @intCast(K) };
                    const row_x = try mlx.newData(x_f32[i * K ..][0..K].ptr, &row_shape, .float32);
                    defer _ = mlx.mlx_array_free(row_x);
                    var row_x_bf = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(row_x_bf);
                    try mlx.check(mlx.mlx_astype(&row_x_bf, row_x, .bfloat16, s));

                    var want = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(want);
                    try mlx.check(mlx.mlx_quantized_matmul(&want, row_x_bf, rc.q.w, rc.q.s, rc.q.b, true, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(2), "affine", s));
                    var want_f32 = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(want_f32);
                    try mlx.check(mlx.mlx_astype(&want_f32, want, .float32, s));
                    try mlx.check(mlx.mlx_array_eval(want_f32));
                    const want_ptr = mlx.mlx_array_data_float32(want_f32) orelse return error.NoData;

                    // BF16 accumulation order differs between qmv (solo), qmvWide, and NAX qmm/splitK;
                    // across K=256 U[-1,1] terms (L1 norm ~64) 1-2 BF16 ULPs of partial sums is <= 0.125.
                    for (0..V) |v| {
                        const g = got_ptr[i * V + v];
                        const w = want_ptr[v];
                        const tol: f32 = 0.15;
                        if (@abs(g - w) > tol) {
                            std.debug.print("2-bit rerank diff: engine={} N={d} is_2d={} row={d} col={d} got={d} want={d} diff={d}\n", .{ on_engine, N, is_2d, i, v, g, w, @abs(g - w) });
                        }
                        try testing.expect(@abs(g - w) <= tol);
                    }
                }
            }
        }
    }
}

test "mtp: stqCoarseBits preserves 3-bit on 5-bpw+ heads, steps down monotonically, validates widths, and avoids overflow" {
    try testing.expectEqual(@as(u32, 0), stqCoarseBits(0, 80));
    try testing.expectEqual(@as(u32, 0), stqCoarseBits(3, 0));
    try testing.expectEqual(@as(u32, 0), stqCoarseBits(3, -16));

    // Unsupported affine widths and huge values decline cleanly without ReleaseSafe signed overflow.
    try testing.expectEqual(@as(u32, 0), stqCoarseBits(1, 80));
    try testing.expectEqual(@as(u32, 0), stqCoarseBits(5, 80));
    try testing.expectEqual(@as(u32, 0), stqCoarseBits(7, 80));
    try testing.expectEqual(@as(u32, 0), stqCoarseBits(16, 1024));
    try testing.expectEqual(@as(u32, 0), stqCoarseBits(0x0800_0000, 80));
    try testing.expectEqual(@as(u32, 0), stqCoarseBits(std.math.maxInt(u32), 80));

    // 5-bpw (n=80) and 6-bpw (n=96) STQ heads keep requested 3-bit (3.5 bpw) or explicit 2-bit/4-bit.
    try testing.expectEqual(@as(u32, 3), stqCoarseBits(3, 80));
    try testing.expectEqual(@as(u32, 3), stqCoarseBits(3, 96));
    try testing.expectEqual(@as(u32, 2), stqCoarseBits(2, 80));
    try testing.expectEqual(@as(u32, 4), stqCoarseBits(4, 80));

    // Monotonic step-down through {8, 6, 4, 3, 2}: never jumps over 3-bit straight to 2-bit.
    try testing.expectEqual(@as(u32, 3), stqCoarseBits(4, 64));
    try testing.expectEqual(@as(u32, 4), stqCoarseBits(6, 80));
    try testing.expectEqual(@as(u32, 3), stqCoarseBits(6, 64));
    try testing.expectEqual(@as(u32, 4), stqCoarseBits(8, 80));
    try testing.expectEqual(@as(u32, 2), stqCoarseBits(3, 48));
    try testing.expectEqual(@as(u32, 2), stqCoarseBits(3, 56));
    try testing.expectEqual(@as(u32, 2), stqCoarseBits(4, 48));

    // <= 2.5 bpw (n=32, n=40) declines coarse build (0).
    try testing.expectEqual(@as(u32, 0), stqCoarseBits(3, 40));
    try testing.expectEqual(@as(u32, 0), stqCoarseBits(3, 32));
    try testing.expectEqual(@as(u32, 0), stqCoarseBits(2, 40));
    try testing.expectEqual(@as(u32, 0), stqCoarseBits(8, 40));
}

fn makeRandomX(s: mlx.mlx_stream, hidden: c_int, seed: u64) !mlx.mlx_array {
    var prng = std.Random.DefaultPrng.init(seed);
    const rand = prng.random();
    const buf = try testing.allocator.alloc(f32, @intCast(hidden));
    defer testing.allocator.free(buf);
    for (buf) |*v| v.* = @as(f32, @floatFromInt(rand.intRangeAtMost(i32, -64, 63))) * 0.015625;
    const shape = [_]c_int{ 1, 1, hidden };
    const f32_arr = try mlx.newData(buf.ptr, &shape, .float32);
    defer _ = mlx.mlx_array_free(f32_arr);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_astype(&out, f32_arr, .bfloat16, s));
    return out;
}

test "mtp: dense BF16 lm_head coarse rerank matches exact top-32 logits and argmax (solo, batched, suppress, Cooler)" {
    try mlx.requireGpu();
    const allocator = testing.allocator;
    const vocab: c_int = TOP32_MIN_ROWS + 96;
    const hidden: c_int = 256;

    // Build BF16 weights [vocab, hidden] once on host and verify on both MLX and Cooler streams.
    var prng = std.Random.DefaultPrng.init(0xBF16_3B);
    const rand = prng.random();
    const buf = try allocator.alloc(f32, @intCast(vocab * hidden));
    defer allocator.free(buf);
    for (buf) |*v| v.* = @as(f32, @floatFromInt(rand.intRangeAtMost(i32, -128, 127))) * 0.0078125;

    for ([_]bool{ false, true }) |on_engine| {
        const was = mlx.engine.enabled;
        mlx.engine.enabled = on_engine;
        defer @import("test_support.zig").restoreEngine(was);
        const s = if (on_engine) mlx.engine.stream() else mlx.gpuStream();

        const shape = [_]c_int{ vocab, hidden };
        const f32_arr = try mlx.newData(buf.ptr, &shape, .float32);
        defer _ = mlx.mlx_array_free(f32_arr);
        var dense = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(dense);
        try mlx.check(mlx.mlx_astype(&dense, f32_arr, .bfloat16, s));

        var xfm: Trunk = undefined;
        xfm.arch_state = .{};
        xfm.cells = .{};
        xfm.spec_capture_ssm = false;
        xfm.suppress_mask = null;
        xfm.config = .{};
        xfm.config.hidden_size = @intCast(hidden);
        xfm.config.vocab_size = @intCast(vocab);
        xfm.s = s;
        xfm.head = .{
            .w = dense,
            .s = .{ .ctx = null },
            .b = .{ .ctx = null },
            .linear = .absent,
            .wt = .{ .ctx = null },
        };

        // Unsupported affine coarse widths decline cleanly with null on both MLX and Cooler.
        try testing.expect((try buildRerankCoarse(s, &xfm, 5)) == null);
        try testing.expect((try buildRerankCoarse(s, &xfm, 16)) == null);

        var slot: ?RerankCoarse = (try buildRerankCoarse(s, &xfm, 3)) orelse return error.CoarseBuildDeclined;
        defer if (slot) |*q| q.deinit();
        try testing.expectEqual(@as(u32, 3), slot.?.bits);
        try testing.expectEqual(@as(u32, RERANK_COARSE_GROUP), slot.?.group_size);
        try testing.expectEqual(vocab, slot.?.rows);

        var logged = false;
        const eps: f32 = 2e-3;
        var kept: u32 = 0;
        var decisive: u32 = 0;
        const draws: u32 = 4;
        for (1..draws + 1) |seed| {
            const x = try makeRandomX(s, hidden, 100 + seed);
            defer _ = mlx.mlx_array_free(x);

            const exact_full = try xfm.lmHeadLogits(x);
            defer _ = mlx.mlx_array_free(exact_full);
            const ex = try readRow(allocator, s, exact_full, @intCast(vocab));
            defer allocator.free(ex);
            var want: u32 = 0;
            for (ex, 0..) |v, i| if (v > ex[want]) {
                want = @intCast(i);
            };

            var sl = (try rerankShortlist(s, &xfm, &slot, &logged, x, null)) orelse return error.RerankDeclined;
            defer sl.deinit();
            try mlx.check(mlx.mlx_array_eval(sl.cands));
            const cands = mlx.mlx_array_data_uint32(sl.cands) orelse return error.NoData;
            const sl_logits = try readRow(allocator, s, sl.exact, 32);
            defer allocator.free(sl_logits);

            var best_in_list: u32 = cands[0];
            var runner_up: f32 = -std.math.inf(f32);
            for (0..32) |k| {
                // Every shortlisted logit must match full lmHeadLogits exactly.
                try testing.expectApproxEqAbs(ex[cands[k]], sl_logits[k], eps);
                if (ex[cands[k]] > ex[best_in_list]) best_in_list = cands[k];
            }
            for (0..32) |k| {
                if (cands[k] != best_in_list and ex[cands[k]] > runner_up) runner_up = ex[cands[k]];
            }
            const picked_arr = try shortlistArgmax(s, sl);
            defer _ = mlx.mlx_array_free(picked_arr);
            const picked = try readIdScalar(picked_arr);
            try testing.expectApproxEqAbs(ex[best_in_list], ex[picked], eps);
            if (ex[best_in_list] - runner_up > eps) {
                decisive += 1;
                try testing.expectEqual(best_in_list, picked);
            }
            if (@abs(ex[best_in_list] - ex[want]) <= eps) {
                try testing.expectApproxEqAbs(ex[want], ex[picked], eps);
                kept += 1;
            }
        }
        try testing.expect(kept * 2 >= draws);
        try testing.expect(decisive > 0);

        // Batched parity (N = 2) + suppress mask check.
        const xa = try makeRandomX(s, hidden, 211);
        defer _ = mlx.mlx_array_free(xa);
        const xb = try makeRandomX(s, hidden, 223);
        defer _ = mlx.mlx_array_free(xb);
        const sa = (try rerankSelect(s, &xfm, &slot, &logged, xa, null)) orelse return error.SoloRerankDeclined;
        defer _ = mlx.mlx_array_free(sa);
        const sb = (try rerankSelect(s, &xfm, &slot, &logged, xb, null)) orelse return error.SoloRerankDeclined;
        defer _ = mlx.mlx_array_free(sb);
        const sa_id = try readIdScalar(sa);
        const sb_id = try readIdScalar(sb);

        const vec = mlx.mlx_vector_array_new_data(&[_]mlx.mlx_array{ xa, xb }, 2);
        defer _ = mlx.mlx_vector_array_free(vec);
        var stacked = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(stacked);
        try mlx.check(mlx.mlx_concatenate_axis(&stacked, vec, 0, s));
        const bat = (try rerankSelectBatched(s, &xfm, &slot, &logged, stacked, null)) orelse return error.BatchedRerankDeclined;
        defer _ = mlx.mlx_array_free(bat);
        var b0 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(b0);
        var b1 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(b1);
        try mlx.check(mlx.mlx_slice(&b0, bat, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ 1, 1 }, 2, &[_]c_int{ 1, 1 }, 2, s));
        try mlx.check(mlx.mlx_slice(&b1, bat, &[_]c_int{ 1, 0 }, 2, &[_]c_int{ 2, 1 }, 2, &[_]c_int{ 1, 1 }, 2, s));
        try testing.expectEqual(sa_id, try readIdScalar(b0));
        try testing.expectEqual(sb_id, try readIdScalar(b1));

        // Suppressing the winner prevents it from entering the shortlist.
        const mask_buf = try allocator.alloc(bool, @intCast(vocab));
        defer allocator.free(mask_buf);
        @memset(mask_buf, false);
        mask_buf[sa_id] = true;
        const mask = try mlx.newData(mask_buf.ptr, &[_]c_int{vocab}, .bool_);
        defer _ = mlx.mlx_array_free(mask);
        const sup = (try rerankSelect(s, &xfm, &slot, &logged, xa, mask)) orelse return error.RerankDeclined;
        defer _ = mlx.mlx_array_free(sup);
        try testing.expect((try readIdScalar(sup)) != sa_id);
    }
}

test "mtp: 4D STQ trellis lm_head coarse rerank matches exact top-32 logits and argmax on NAX and non-NAX" {
    try mlx.requireGpu();
    const allocator = testing.allocator;
    const vocab: c_int = TOP32_MIN_ROWS + 128; // 16512 = 129 * 128
    const hidden: c_int = 256;
    const dec = sushi_exl3.format.Decode.tabled(.spec1, .w15);

    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    var prng = std.Random.DefaultPrng.init(0x5703_3B);
    const bank = try trunk_stq.TestBank.init(arena.allocator(), prng.random(), @intCast(hidden), @intCast(vocab), 80); // k=5 (5 bpw)

    const Case = struct { on_engine: bool, force_no_nax: bool };
    for ([_]Case{
        .{ .on_engine = true, .force_no_nax = false },
        .{ .on_engine = true, .force_no_nax = true },
        .{ .on_engine = false, .force_no_nax = false },
    }) |tc| {
        const no_nax_scope = if (tc.force_no_nax) sushi_exl3.device.forceMatrix(false) else null;
        defer if (no_nax_scope) |sc| sc.end();

        const was = mlx.engine.enabled;
        mlx.engine.enabled = tc.on_engine;
        defer @import("test_support.zig").restoreEngine(was);
        const s = if (tc.on_engine) mlx.engine.stream() else mlx.gpuStream();

        const head = try bank.triple(s);
        defer {
            _ = mlx.mlx_array_free(head.w);
            _ = mlx.mlx_array_free(head.s);
            _ = mlx.mlx_array_free(head.b);
        }

        var xfm: Trunk = undefined;
        xfm.arch_state = .{};
        xfm.cells = .{};
        xfm.spec_capture_ssm = false;
        xfm.suppress_mask = null;
        xfm.config = .{};
        xfm.config.hidden_size = @intCast(hidden);
        xfm.config.vocab_size = @intCast(vocab);
        xfm.config.trunk_quant = dec;
        xfm.s = s;
        xfm.head = .{
            .w = head.w,
            .s = head.s,
            .b = head.b,
            .linear = try Linear.bind(&xfm.config, head.w, head.s, head.b),
            .wt = .{ .ctx = null },
        };

        // Unsupported affine coarse widths decline cleanly with null on both MLX and Cooler.
        try testing.expect((try buildRerankCoarse(s, &xfm, 5)) == null);
        try testing.expect((try buildRerankCoarse(s, &xfm, 16)) == null);

        var slot: ?RerankCoarse = (try buildRerankCoarse(s, &xfm, 3)) orelse return error.CoarseBuildDeclined;
        defer if (slot) |*q| q.deinit();
        // 5-bpw STQ head keeps requested 3-bit width (3.5 bpw incl. gs64 tables, ~100% top-32 recall).
        try testing.expectEqual(@as(u32, 3), slot.?.bits);
        try testing.expectEqual(@as(u32, RERANK_COARSE_GROUP), slot.?.group_size);
        try testing.expectEqual(vocab, slot.?.rows);

        var logged = false;
        const eps: f32 = 2e-2;
        var kept: u32 = 0;
        var decisive: u32 = 0;
        const draws: u32 = 4;
        for (1..draws + 1) |seed| {
            const x = try makeRandomX(s, hidden, 300 + seed);
            defer _ = mlx.mlx_array_free(x);

            const exact_full = try xfm.lmHeadLogits(x);
            defer _ = mlx.mlx_array_free(exact_full);
            const ex = try readRow(allocator, s, exact_full, @intCast(vocab));
            defer allocator.free(ex);
            var want: u32 = 0;
            for (ex, 0..) |v, i| if (v > ex[want]) {
                want = @intCast(i);
            };

            var sl = (try rerankShortlist(s, &xfm, &slot, &logged, x, null)) orelse return error.RerankDeclined;
            defer sl.deinit();
            try mlx.check(mlx.mlx_array_eval(sl.cands));
            const cands = mlx.mlx_array_data_uint32(sl.cands) orelse return error.NoData;
            const sl_logits = try readRow(allocator, s, sl.exact, 32);
            defer allocator.free(sl_logits);

            var best_in_list: u32 = cands[0];
            var runner_up: f32 = -std.math.inf(f32);
            for (0..32) |k| {
                // Every shortlisted logit must match full STQ lmHeadLogits via 128-block exact rescore.
                try testing.expectApproxEqAbs(ex[cands[k]], sl_logits[k], eps);
                if (ex[cands[k]] > ex[best_in_list]) best_in_list = cands[k];
            }
            for (0..32) |k| {
                if (cands[k] != best_in_list and ex[cands[k]] > runner_up) runner_up = ex[cands[k]];
            }
            const picked_arr = try shortlistArgmax(s, sl);
            defer _ = mlx.mlx_array_free(picked_arr);
            const picked = try readIdScalar(picked_arr);
            try testing.expectApproxEqAbs(ex[best_in_list], ex[picked], eps);
            if (ex[best_in_list] - runner_up > eps) {
                decisive += 1;
                try testing.expectEqual(best_in_list, picked);
            }
            if (@abs(ex[best_in_list] - ex[want]) <= eps) {
                try testing.expectApproxEqAbs(ex[want], ex[picked], eps);
                kept += 1;
            }
        }
        try testing.expect(kept * 2 >= draws);
        try testing.expect(decisive > 0);

        // Batched parity (N = 2) + suppress mask check on both Cooler NAX and Cooler non-NAX.
        if (tc.on_engine) {
            const xa = try makeRandomX(s, hidden, 401);
            defer _ = mlx.mlx_array_free(xa);
            const xb = try makeRandomX(s, hidden, 409);
            defer _ = mlx.mlx_array_free(xb);
            const sa = (try rerankSelect(s, &xfm, &slot, &logged, xa, null)) orelse return error.SoloRerankDeclined;
            defer _ = mlx.mlx_array_free(sa);
            const sb = (try rerankSelect(s, &xfm, &slot, &logged, xb, null)) orelse return error.SoloRerankDeclined;
            defer _ = mlx.mlx_array_free(sb);
            const sa_id = try readIdScalar(sa);
            const sb_id = try readIdScalar(sb);

            const vec = mlx.mlx_vector_array_new_data(&[_]mlx.mlx_array{ xa, xb }, 2);
            defer _ = mlx.mlx_vector_array_free(vec);
            var stacked = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(stacked);
            try mlx.check(mlx.mlx_concatenate_axis(&stacked, vec, 0, s));
            const bat = (try rerankSelectBatched(s, &xfm, &slot, &logged, stacked, null)) orelse return error.BatchedRerankDeclined;
            defer _ = mlx.mlx_array_free(bat);
            var b0 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(b0);
            var b1 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(b1);
            try mlx.check(mlx.mlx_slice(&b0, bat, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ 1, 1 }, 2, &[_]c_int{ 1, 1 }, 2, s));
            try mlx.check(mlx.mlx_slice(&b1, bat, &[_]c_int{ 1, 0 }, 2, &[_]c_int{ 2, 1 }, 2, &[_]c_int{ 1, 1 }, 2, s));
            try testing.expectEqual(sa_id, try readIdScalar(b0));
            try testing.expectEqual(sb_id, try readIdScalar(b1));

            const mask_buf = try allocator.alloc(bool, @intCast(vocab));
            defer allocator.free(mask_buf);
            @memset(mask_buf, false);
            mask_buf[sa_id] = true;
            const mask = try mlx.newData(mask_buf.ptr, &[_]c_int{vocab}, .bool_);
            defer _ = mlx.mlx_array_free(mask);
            const sup = (try rerankSelect(s, &xfm, &slot, &logged, xa, mask)) orelse return error.RerankDeclined;
            defer _ = mlx.mlx_array_free(sup);
            try testing.expect((try readIdScalar(sup)) != sa_id);
        }
    }
}

test "mtp: 4D STQ trellis lm_head declines coarse build at <= 2.5 bpw" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var prng = std.Random.DefaultPrng.init(0x5702);
    const vocab: c_int = TOP32_MIN_ROWS + 128;
    const bank = try trunk_stq.TestBank.init(arena.allocator(), prng.random(), 256, @intCast(vocab), 32); // k=2 (2 bpw)
    const head = try bank.triple(s);
    defer {
        _ = mlx.mlx_array_free(head.w);
        _ = mlx.mlx_array_free(head.s);
        _ = mlx.mlx_array_free(head.b);
    }
    var xfm: Trunk = undefined;
    xfm.arch_state = .{};
    xfm.cells = .{};
    xfm.spec_capture_ssm = false;
    xfm.suppress_mask = null;
    xfm.config = .{};
    xfm.config.hidden_size = 256;
    xfm.config.vocab_size = @intCast(vocab);
    xfm.config.trunk_quant = sushi_exl3.format.Decode.tabled(.spec1, .w15);
    xfm.s = s;
    xfm.head = .{
        .w = head.w,
        .s = head.s,
        .b = head.b,
        .linear = try Linear.bind(&xfm.config, head.w, head.s, head.b),
        .wt = .{ .ctx = null },
    };
    try testing.expect((try buildRerankCoarse(s, &xfm, 3)) == null);
    try testing.expect((try buildRerankCoarse(s, &xfm, 5)) == null);
    try testing.expect((try buildRerankCoarse(s, &xfm, 16)) == null);
}

test "mtp: MLX coarse build frees arrays cleanly on every fault including final mlx_eval" {
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = false;
    defer @import("test_support.zig").restoreEngine(was);
    const saved_level = log.getLevel();
    log.setLevel(.err);
    defer log.setLevel(saved_level);
    defer mlx.fault.disarm();

    const s = mlx.gpuStream();
    var fx = try RerankFixture.init(s, TOP32_MIN_ROWS + 96, 256, 8, 64, 0xE7A1);
    defer fx.deinit();

    // Warm MLX pipelines and measure clean resting active memory before fault sweeps.
    {
        var warm = (try buildRerankCoarse(s, &fx.xfm, 3)) orelse return error.CoarseBuildDeclined;
        warm.deinit();
    }
    _ = mlx.mlx_synchronize(s);
    _ = mlx.mlx_clear_cache();
    var base_active: usize = 0;
    try testing.expectEqual(@as(c_int, 0), mlx.mlx_get_active_memory(&base_active));

    var faults_seen: u64 = 0;
    var k: u64 = 1;
    while (true) : (k += 1) {
        mlx.fault.arm(k);
        const got = try buildRerankCoarse(s, &fx.xfm, 3);
        const fired = mlx.fault.didFire();
        mlx.fault.disarm();
        if (got) |built| {
            var b = built;
            b.deinit();
            try testing.expect(!fired);
            break;
        }
        try testing.expect(fired);
        faults_seen += 1;
    }
    try testing.expect(faults_seen > 0);
    _ = mlx.mlx_synchronize(s);
    _ = mlx.mlx_clear_cache();
    var after_active: usize = 0;
    try testing.expectEqual(@as(c_int, 0), mlx.mlx_get_active_memory(&after_active));
    // Every failed MLX build (including the final mlx_eval fault on k == faults_seen) must free rc.w/s/b.
    try testing.expect(after_active <= base_active);
}

test "rerankCoarseRows accepts MAX_BATCH_ROWS input rows" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const K: c_int = 256;
    const V: c_int = 64;
    const N: c_int = @intCast(@import("trunk.zig").MAX_BATCH_ROWS);
    var w_bf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(w_bf);
    try mlx.check(mlx.mlx_zeros(&w_bf, &.{ V, K }, 2, .bfloat16, s));
    var triple = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(triple);
    try mlx.check(mlx.mlx_quantize(&triple, w_bf, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(2), "affine", .{}, s));
    var rc = RerankCoarse{
        .q = .{ .w = mlx.mlx_array_new(), .s = mlx.mlx_array_new(), .b = mlx.mlx_array_new() },
        .bits = 2,
        .group_size = 64,
        .rows = @intCast(V),
    };
    defer rc.deinit();
    try mlx.check(mlx.mlx_vector_array_get(&rc.q.w, triple, 0));
    try mlx.check(mlx.mlx_vector_array_get(&rc.q.s, triple, 1));
    try mlx.check(mlx.mlx_vector_array_get(&rc.q.b, triple, 2));

    var x = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x);
    try mlx.check(mlx.mlx_zeros(&x, &.{ N, 1, K }, 3, .bfloat16, s));

    const out = try rerankCoarseRows(s, x, &rc);
    defer _ = mlx.mlx_array_free(out);
    try testing.expectEqual(N, mlx.getShape(out)[0]);

    var x_wide = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x_wide);
    try mlx.check(mlx.mlx_zeros(&x_wide, &.{ N + 1, 1, K }, 3, .bfloat16, s));
    try expectError(error.MtpRerankBatchTooWide, rerankCoarseRows(s, x_wide, &rc));
}
