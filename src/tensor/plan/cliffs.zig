//! Canonical hardware & regime probe widths shared across all 4 Cooler architectures.
//!
//! Single source of truth for EXL3 / NAX / non-NAX row cliffs so cliff fixes land once across all arches:
//! - `PROJECT_ROWS_MAX` (8) -> `gemm_simdmat` / NAX (`>= 9`) cliff;
//! - `ROWS_NAX_BF16_MAX` / `DECODE_ROWS_MAX` (16) -> INT8 NAX (`>= 17`) cliff;
//! - INT8 NAX pre-threshold cliffs (`MIN_M - 1` / `block_min_m - 1` / `mxfp8_min_m - 1`).
//!
//! Pure host tier: zero MLX imports.
const std = @import("std");
const trellis_policy = @import("sushi_trellis").policy;

pub const project_rows_max: usize = @intCast(trellis_policy.PROJECT_ROWS_MAX);
pub const bf16_nax_max: usize = @intCast(trellis_policy.ROWS_NAX_BF16_MAX);

pub const plain_joined_buf_len: usize = 8;
pub const narrow_buf_len: usize = 9;
pub const verify_buf_len: usize = 9;
pub const wide_buf_len: usize = 14;
pub const lm_span_buf_len: usize = 9;

fn appendUnique(out: []usize, len: *usize, value: usize, min_val: usize) void {
    if (value < min_val) return;
    for (out[0..len.*]) |prev| if (prev == value) return;
    if (len.* < out.len) {
        out[len.*] = value;
        len.* += 1;
    }
}

/// Append both sides (`min_r - 1` and `min_r`) of a non-default scalar -> `ROWS_SMAT` threshold within
/// `1..bf16_nax_max`, bounded to `[min_val .. max_rows]`.
pub fn appendSmatThreshold(out: []usize, len: *usize, max_rows: usize, min_val: usize, r_i: c_int) void {
    if (r_i <= 0) return;
    const min_r: usize = @intCast(r_i);
    if (min_r == project_rows_max + 1 or min_r > bf16_nax_max) return;
    if (min_r > 1 and min_r - 1 <= max_rows) appendUnique(out, len, min_r - 1, min_val);
    if (min_r <= max_rows) appendUnique(out, len, min_r, min_val);
}

/// When `SUSHI_EXL3_SMAT_MIN_ROWS` or `SUSHI_EXL3_SHARED_SMAT_MIN_ROWS` is overridden away from the default
/// `project_rows_max + 1` (9) within `1..bf16_nax_max`, append both sides (`min_r - 1` and `min_r`) bounded to
/// `[min_val .. max_rows]` so D97 envelopes and warmups cover the overridden scalar -> `ROWS_SMAT` cliff.
fn appendSmatOverrideCliffs(out: []usize, len: *usize, max_rows: usize, min_val: usize) void {
    for ([_]c_int{ trellis_policy.smatMinRows(), trellis_policy.sharedSmatMinRows() }) |r_i| {
        appendSmatThreshold(out, len, max_rows, min_val, r_i);
    }
}

/// Deduplicated plain joined decode widths bounded by `min(joined, max_slots)`, covering:
/// `cap = min(joined, max_slots)`, the BF16 NAX ceiling (`16`), the SIMD ceiling (`8`), `2`,
/// and any lowered EXL3 SMAT threshold cliffs.
pub fn plainJoinedWidths(joined: usize, max_slots: usize, out: []usize) []usize {
    const cap = @min(joined, max_slots);
    if (cap <= 1) return out[0..0];
    var len: usize = 0;
    appendUnique(out, &len, cap, 2);
    if (cap > bf16_nax_max) appendUnique(out, &len, bf16_nax_max, 2);
    if (cap > project_rows_max) appendUnique(out, &len, project_rows_max, 2);
    appendUnique(out, &len, 2, 2);
    appendSmatOverrideCliffs(out, &len, cap, 2);
    return out[0..len];
}

/// Deduplicated plain joined decode arm widths when dry joined probes also measure full `joined > max_slots`:
/// `{ min(joined, max_slots), joined, 16 (when joined > 16), 8 (when joined > 8) }` plus any lowered SMAT cliffs.
pub fn plainJoinedArmWidths(joined: usize, max_slots: usize, out: []usize) []usize {
    if (joined <= 1) return out[0..0];
    var len: usize = 0;
    appendUnique(out, &len, @min(joined, max_slots), 2);
    appendUnique(out, &len, joined, 2);
    if (joined > bf16_nax_max) appendUnique(out, &len, @min(joined, bf16_nax_max), 2);
    if (joined > project_rows_max) appendUnique(out, &len, @min(joined, project_rows_max), 2);
    appendSmatOverrideCliffs(out, &len, joined, 2);
    return out[0..len];
}

/// Extra `draftBatch` step widths below `n_use` covering the `9..16`-row BF16 NAX arm (`bf16_nax_max`)
/// and `<= 8`-row SIMD arm (`project_rows_max`) whenever `slots * (n_use + per_slot_extra)` crosses either cliff.
/// (`per_slot_extra = 0` for DFly2.1 `sample_from_anchor = true`, `1` for legacy `n_use + 1` query blocks.)
pub fn draftBatchClampedWidthsFor(slots: usize, n_use: usize, per_slot_extra: usize, out: *[2]usize) []usize {
    if (slots == 0 or n_use <= 1) return out[0..0];
    const total = slots * (n_use + per_slot_extra);
    var len: usize = 0;
    for ([_]usize{ bf16_nax_max, project_rows_max }) |cap| {
        if (total <= cap) continue;
        const w = @min(n_use, cap / slots -| per_slot_extra);
        if (w < 1 or w >= n_use) continue;
        appendUnique(out, &len, w, 1);
    }
    return out[0..len];
}

/// Extra `draftBatch` step widths below `n_use` for DFly2.1 (`per_slot_extra = 0`, `total = slots * n_use`).
pub fn draftBatchClampedWidths(slots: usize, n_use: usize, out: *[2]usize) []usize {
    return draftBatchClampedWidthsFor(slots, n_use, 0, out);
}

/// Bounded narrow forward cliff widths covering `{1, 2, 8, 9, max_narrow}` (`PROJECT_ROWS_MAX` 8->9
/// non-NAX cliff and `DECODE_ROWS_MAX` ceiling) plus any lowered EXL3 SMAT threshold cliffs.
pub fn narrowCliffWidths(max_narrow: usize, out: []usize) []usize {
    if (max_narrow == 0) return out[0..0];
    var len: usize = 0;
    appendUnique(out, &len, 1, 1);
    appendUnique(out, &len, @min(2, max_narrow), 1);
    appendUnique(out, &len, @min(project_rows_max, max_narrow), 1);
    appendUnique(out, &len, @min(project_rows_max + 1, max_narrow), 1);
    appendUnique(out, &len, max_narrow, 1);
    appendSmatOverrideCliffs(out, &len, max_narrow, 1);
    return out[0..len];
}

/// Deduplicated serial verify probe widths covering `{2, 6, 8, 9, v_max}` (the TP4 `wo_pair`
/// `L=6` ceiling and both sides of the non-NAX `PROJECT_ROWS_MAX` 8->9 EXL3 cliff) plus any lowered SMAT cliffs.
pub fn verifyCliffWidths(v_max: usize, out: []usize) []usize {
    if (v_max < 2) return out[0..0];
    var len: usize = 0;
    appendUnique(out, &len, 2, 2);
    if (v_max >= 6) appendUnique(out, &len, 6, 2);
    appendUnique(out, &len, @min(project_rows_max, v_max), 2);
    appendUnique(out, &len, @min(project_rows_max + 1, v_max), 2);
    appendUnique(out, &len, v_max, 2);
    appendSmatOverrideCliffs(out, &len, v_max, 2);
    return out[0..len];
}

pub const WideCliffOpts = struct {
    rows: usize,
    span_lm: usize = 0,
    extra: usize = 0,
    nax_avail: bool = true,
    /// Optional pre-threshold widths (e.g. INT8 NAX `MIN_M - 1`); ignored when `!nax_avail` or `0`.
    pre_thresholds: [3]usize = .{ 0, 0, 0 },
    /// Optional mid-tier MoE INT8 `.bm32_bn64` warm width when `rows` crosses into `.bm64_bn64_8sg`.
    moe_bm32_tail: usize = 0,
    /// Optional widest lossless F16 width (`floor - 1`) below `Class.s` pack-order's `32 * E` routed INT8 gate.
    moe_i8_gate_tail: usize = 0,
};

/// Deduplicated wide prefill probe widths covering `{rows, span_lm, rows-1, extra}`, active INT8 NAX
/// pre-thresholds plus the `rows = 64` Split-K NAX partials cliff (when `nax_avail`), and on non-NAX GPUs
/// both sides of the `8 -> 9` EXL3 cliff plus the `ROWS_SMAT` 16-row ceiling (`bf16_nax_max`) and any lowered SMAT cliffs.
pub fn wideCliffWidths(opts: WideCliffOpts, out: []usize) []usize {
    if (opts.rows == 0) return out[0..0];
    var len: usize = 0;
    appendUnique(out, &len, opts.rows, 1);
    appendUnique(out, &len, @min(opts.span_lm, opts.rows), 1);
    appendUnique(out, &len, opts.rows -| 1, 1);
    appendUnique(out, &len, @min(opts.extra, opts.rows), 1);
    if (opts.nax_avail) {
        if (opts.rows > 64) appendUnique(out, &len, 64, 1);
        for (opts.pre_thresholds) |t| {
            if (t > 0 and t < opts.rows) appendUnique(out, &len, t, 1);
        }
        if (opts.moe_bm32_tail > 0 and opts.moe_bm32_tail < opts.rows) {
            appendUnique(out, &len, opts.moe_bm32_tail, 1);
        }
        if (opts.moe_i8_gate_tail > 0 and opts.moe_i8_gate_tail < opts.rows) {
            appendUnique(out, &len, opts.moe_i8_gate_tail, 1);
        }
    } else {
        appendUnique(out, &len, @min(project_rows_max, opts.rows), 1);
        if (opts.rows > project_rows_max) {
            appendUnique(out, &len, @min(project_rows_max + 1, opts.rows), 1);
            appendUnique(out, &len, @min(bf16_nax_max, opts.rows), 1);
        }
        appendSmatOverrideCliffs(out, &len, opts.rows, 1);
    }
    return out[0..len];
}

/// Deduplicated wide `skip_lm_head = false` span probe widths covering `{span_lm, extra}` and,
/// on non-NAX GPUs, both sides of the `8 -> 9` EXL3 cliff, the `ROWS_SMAT` 16-row ceiling, and any lowered SMAT cliffs.
pub fn lmSpanCliffWidths(rows: usize, span_lm: usize, extra: usize, nax_avail: bool, out: []usize) []usize {
    if (rows == 0) return out[0..0];
    var len: usize = 0;
    appendUnique(out, &len, @min(span_lm, rows), 1);
    appendUnique(out, &len, @min(extra, rows), 1);
    if (!nax_avail) {
        appendUnique(out, &len, @min(project_rows_max, rows), 1);
        if (rows > project_rows_max) {
            appendUnique(out, &len, @min(project_rows_max + 1, rows), 1);
            appendUnique(out, &len, @min(bf16_nax_max, rows), 1);
        }
        appendSmatOverrideCliffs(out, &len, rows, 1);
    }
    return out[0..len];
}

test "plan cliffs: plainJoinedWidths covers joined, BF16 NAX (16), SIMD (8), and 2 bounded by max_slots" {
    const t = std.testing;
    var buf: [4]usize = undefined;
    try t.expectEqualSlices(usize, &.{}, plainJoinedWidths(1, 32, &buf));
    try t.expectEqualSlices(usize, &.{2}, plainJoinedWidths(2, 32, &buf));
    try t.expectEqualSlices(usize, &.{ 3, 2 }, plainJoinedWidths(3, 16, &buf));
    try t.expectEqualSlices(usize, &.{ 8, 2 }, plainJoinedWidths(8, 16, &buf));
    try t.expectEqualSlices(usize, &.{ 16, 8, 2 }, plainJoinedWidths(16, 16, &buf));
    try t.expectEqualSlices(usize, &.{ 16, 8, 2 }, plainJoinedWidths(32, 16, &buf));
    try t.expectEqualSlices(usize, &.{ 32, 16, 8, 2 }, plainJoinedWidths(32, 32, &buf));

    try t.expectEqualSlices(usize, &.{ 16, 32, 8 }, plainJoinedArmWidths(32, 16, &buf));
    try t.expectEqualSlices(usize, &.{ 32, 16, 8 }, plainJoinedArmWidths(32, 32, &buf));
    try t.expectEqualSlices(usize, &.{ 16, 8 }, plainJoinedArmWidths(16, 16, &buf));
    try t.expectEqualSlices(usize, &.{8}, plainJoinedArmWidths(8, 16, &buf));
}

test "plan cliffs: narrowCliffWidths and verifyCliffWidths cover non-NAX 8->9 and decode ceilings" {
    const t = std.testing;
    var nbuf: [5]usize = undefined;
    try t.expectEqualSlices(usize, &.{}, narrowCliffWidths(0, &nbuf));
    try t.expectEqualSlices(usize, &.{1}, narrowCliffWidths(1, &nbuf));
    try t.expectEqualSlices(usize, &.{ 1, 2 }, narrowCliffWidths(2, &nbuf));
    try t.expectEqualSlices(usize, &.{ 1, 2, 8 }, narrowCliffWidths(8, &nbuf));
    try t.expectEqualSlices(usize, &.{ 1, 2, 8, 9 }, narrowCliffWidths(9, &nbuf));
    try t.expectEqualSlices(usize, &.{ 1, 2, 8, 9, 16 }, narrowCliffWidths(16, &nbuf));

    var vbuf: [5]usize = undefined;
    try t.expectEqualSlices(usize, &.{}, verifyCliffWidths(1, &vbuf));
    try t.expectEqualSlices(usize, &.{2}, verifyCliffWidths(2, &vbuf));
    try t.expectEqualSlices(usize, &.{ 2, 5 }, verifyCliffWidths(5, &vbuf));
    try t.expectEqualSlices(usize, &.{ 2, 6 }, verifyCliffWidths(6, &vbuf));
    try t.expectEqualSlices(usize, &.{ 2, 6, 8 }, verifyCliffWidths(8, &vbuf));
    try t.expectEqualSlices(usize, &.{ 2, 6, 8, 9 }, verifyCliffWidths(9, &vbuf));
    try t.expectEqualSlices(usize, &.{ 2, 6, 8, 9, 12 }, verifyCliffWidths(12, &vbuf));
}

test "plan cliffs: wideCliffWidths, lmSpanCliffWidths, and draftBatchClampedWidths cover NAX INT8 and non-NAX cliffs" {
    const t = std.testing;
    var wbuf: [10]usize = undefined;
    try t.expectEqualSlices(
        usize,
        &.{ 512, 17, 511, 31, 64, 255, 128, 63, 400 },
        wideCliffWidths(.{ .rows = 512, .span_lm = 17, .extra = 31, .nax_avail = true, .pre_thresholds = .{ 255, 128, 63 }, .moe_i8_gate_tail = 400 }, &wbuf),
    );
    try t.expectEqualSlices(
        usize,
        &.{ 64, 17, 63, 31 },
        wideCliffWidths(.{ .rows = 64, .span_lm = 17, .extra = 31, .nax_avail = true }, &wbuf),
    );
    try t.expectEqualSlices(
        usize,
        &.{ 512, 17, 511, 31, 8, 9, 16 },
        wideCliffWidths(.{ .rows = 512, .span_lm = 17, .extra = 31, .nax_avail = false, .pre_thresholds = .{ 255, 128, 63 } }, &wbuf),
    );
    try t.expectEqualSlices(usize, &.{ 12, 11, 8, 9 }, wideCliffWidths(.{ .rows = 12, .span_lm = 12, .extra = 12, .nax_avail = false }, &wbuf));
    try t.expectEqualSlices(usize, &.{ 9, 8 }, wideCliffWidths(.{ .rows = 9, .span_lm = 9, .extra = 9, .nax_avail = false }, &wbuf));
    try t.expectEqualSlices(usize, &.{ 8, 7 }, wideCliffWidths(.{ .rows = 8, .span_lm = 8, .extra = 8, .nax_avail = false }, &wbuf));

    var lbuf: [5]usize = undefined;
    try t.expectEqualSlices(usize, &.{ 17, 31 }, lmSpanCliffWidths(512, 17, 31, true, &lbuf));
    try t.expectEqualSlices(usize, &.{ 17, 31, 8, 9, 16 }, lmSpanCliffWidths(512, 17, 31, false, &lbuf));
    try t.expectEqualSlices(usize, &.{ 12, 8, 9 }, lmSpanCliffWidths(12, 12, 12, false, &lbuf));
    try t.expectEqualSlices(usize, &.{8}, lmSpanCliffWidths(8, 8, 8, false, &lbuf));

    var cbuf: [2]usize = undefined;
    // DFly2.1 (`per_slot_extra = 0`, `total = slots * n_use`):
    try t.expectEqualSlices(usize, &.{ 4, 2 }, draftBatchClampedWidths(4, 7, &cbuf));
    try t.expectEqualSlices(usize, &.{ 5, 2 }, draftBatchClampedWidths(3, 7, &cbuf));
    try t.expectEqualSlices(usize, &.{4}, draftBatchClampedWidths(2, 7, &cbuf));
    try t.expectEqualSlices(usize, &.{}, draftBatchClampedWidths(2, 4, &cbuf));
    // Legacy `n_use + 1` query blocks (`per_slot_extra = 1`):
    try t.expectEqualSlices(usize, &.{1}, draftBatchClampedWidthsFor(4, 3, 1, &cbuf));
    try t.expectEqualSlices(usize, &.{ 4, 1 }, draftBatchClampedWidthsFor(3, 5, 1, &cbuf));
    try t.expectEqualSlices(usize, &.{}, draftBatchClampedWidthsFor(2, 3, 1, &cbuf));
}

test "plan cliffs: draftBatchClampedWidths hits DFly2.1 BF16 NAX and SIMD ceilings (H2-3)" {
    const t = std.testing;
    var buf: [2]usize = undefined;
    // At slots=4, n_use=7 (total=28 INT8 NAX), BF16 NAX max is cw=4 (4*4=16) and SIMD max is cw=2 (4*2=8).
    try t.expectEqualSlices(usize, &.{ 4, 2 }, draftBatchClampedWidths(4, 7, &buf));
    // At slots=3, n_use=7 (total=21 INT8 NAX), BF16 NAX max is cw=5 (3*5=15) and SIMD max is cw=2 (3*2=6).
    try t.expectEqualSlices(usize, &.{ 5, 2 }, draftBatchClampedWidths(3, 7, &buf));
    // At slots=2, n_use=7 (total=14 BF16 NAX), SIMD max is cw=4 (2*4=8).
    try t.expectEqualSlices(usize, &.{4}, draftBatchClampedWidths(2, 7, &buf));
    // Explicit legacy extra=1 matches `slots * (n_use + 1)` boundaries.
    try t.expectEqualSlices(usize, &.{ 3, 1 }, draftBatchClampedWidthsFor(4, 7, 1, &buf));
}

test "plan cliffs: lowered SMAT threshold overrides inject min_r - 1 and min_r bounded by valid rows" {
    const t = std.testing;
    const prev_smat = trellis_policy.smatMinRowsOverridePtr().*;
    const prev_shared = trellis_policy.sharedSmatMinRowsOverridePtr().*;
    defer {
        trellis_policy.smatMinRowsOverridePtr().* = prev_smat;
        trellis_policy.sharedSmatMinRowsOverridePtr().* = prev_shared;
    }

    trellis_policy.smatMinRowsOverridePtr().* = 5;
    trellis_policy.sharedSmatMinRowsOverridePtr().* = 3;

    var nbuf: [narrow_buf_len]usize = undefined;
    try t.expectEqualSlices(usize, &.{ 1, 2, 8, 9, 16, 4, 5, 3 }, narrowCliffWidths(16, &nbuf));
    try t.expectEqualSlices(usize, &.{ 1, 2, 4, 3 }, narrowCliffWidths(4, &nbuf));

    var vbuf: [verify_buf_len]usize = undefined;
    try t.expectEqualSlices(usize, &.{ 2, 6, 8, 9, 12, 4, 5, 3 }, verifyCliffWidths(12, &vbuf));

    var jbuf: [plain_joined_buf_len]usize = undefined;
    try t.expectEqualSlices(usize, &.{ 16, 8, 2, 4, 5, 3 }, plainJoinedWidths(16, 16, &jbuf));
    try t.expectEqualSlices(usize, &.{ 16, 8, 4, 5, 2, 3 }, plainJoinedArmWidths(16, 16, &jbuf));

    var wbuf: [wide_buf_len]usize = undefined;
    try t.expectEqualSlices(usize, &.{ 512, 17, 511, 31, 8, 9, 16, 4, 5, 2, 3 }, wideCliffWidths(.{ .rows = 512, .span_lm = 17, .extra = 31, .nax_avail = false }, &wbuf));
    // NAX path ignores SMAT overrides.
    try t.expectEqualSlices(usize, &.{ 64, 17, 63, 31 }, wideCliffWidths(.{ .rows = 64, .span_lm = 17, .extra = 31, .nax_avail = true }, &wbuf));

    var lbuf: [lm_span_buf_len]usize = undefined;
    try t.expectEqualSlices(usize, &.{ 17, 31, 8, 9, 16, 4, 5, 2, 3 }, lmSpanCliffWidths(512, 17, 31, false, &lbuf));
    try t.expectEqualSlices(usize, &.{ 17, 31 }, lmSpanCliffWidths(512, 17, 31, true, &lbuf));

    // Boundary check: min_r == 1 must never emit 0, and min_r == 2 in verify/joined must never emit 1.
    trellis_policy.smatMinRowsOverridePtr().* = 1;
    trellis_policy.sharedSmatMinRowsOverridePtr().* = 2;
    try t.expectEqualSlices(usize, &.{ 1, 2, 8, 9, 16 }, narrowCliffWidths(16, &nbuf));
    try t.expectEqualSlices(usize, &.{ 2, 6, 8, 9, 12 }, verifyCliffWidths(12, &vbuf));

    // Raised thresholds (10..16) must also probe min_r - 1 and min_r so chunked scalar peak widths are covered.
    trellis_policy.smatMinRowsOverridePtr().* = 14;
    trellis_policy.sharedSmatMinRowsOverridePtr().* = 9;
    try t.expectEqualSlices(usize, &.{ 1, 2, 8, 9, 16, 13, 14 }, narrowCliffWidths(16, &nbuf));
    try t.expectEqualSlices(usize, &.{ 16, 8, 2, 13, 14 }, plainJoinedWidths(16, 16, &jbuf));
}
