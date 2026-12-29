//! Pure rank-0 std-only math and policy helpers for layer-major macro prefill.
//!
//! Safe to import from any compilation unit (`COMMON_LEAVES` in `scripts/unit_closure.py`),
//! including `prefill_job.zig`, `scheduler`, and every architecture forward/upper unit.
const std = @import("std");

/// One sub-chunk slice inside a layer-major macro prefill group.
pub const ChunkSpan = struct {
    /// Row offset within the group's `ids` slice.
    off: usize,
    /// Number of rows in this sub-chunk (`1..width`).
    len: usize,
    /// Absolute prompt position of the first row (`base_abs + off`).
    abs_pos: usize,
    /// True only for the final sub-chunk of the group (`k + 1 == spans.len`).
    is_last: bool,
    /// True when this sub-chunk ends on an interior restore-point boundary (`!is_last` and
    /// `point_grid > 0` and `(abs_pos + len) % point_grid == 0`).
    is_point: bool,

    pub fn absEnd(self: ChunkSpan) usize {
        return self.abs_pos + self.len;
    }
};

pub const PartitionError = error{
    InvalidChunkSpec,
    TooManyChunks,
    BufferTooSmall,
};

/// Partitions `total` rows into ceiling-divided `ChunkSpan`s of at most `width` rows starting at
/// absolute prompt position `base_abs`. Marks interior restore points on `point_grid`.
pub fn partitionChunks(
    total: usize,
    width: usize,
    base_abs: usize,
    point_grid: usize,
    max_chunks: usize,
    out: []ChunkSpan,
) PartitionError![]ChunkSpan {
    if (total == 0 or width == 0 or max_chunks == 0) return error.InvalidChunkSpec;
    const n = (total - 1) / width + 1;
    if (n > max_chunks) return error.TooManyChunks;
    if (out.len < n) return error.BufferTooSmall;
    for (0..n) |k| {
        const off = k * width;
        const len = @min(width, total - off);
        const abs_pos = base_abs + off;
        const is_last = k + 1 == n;
        out[k] = .{
            .off = off,
            .len = len,
            .abs_pos = abs_pos,
            .is_last = is_last,
            .is_point = shouldCaptureInterior(point_grid, abs_pos + len, is_last),
        };
    }
    return out[0..n];
}

/// Minimum allowed trailing partial sub-chunk width in macro prefill: must exceed both
/// `sliding_window` (so chunked sliding/CED paths stay aligned) and `decode_rows_max` (wide MoE).
pub fn minTailRows(sliding_window: usize, decode_rows_max: usize) usize {
    return @max(sliding_window, decode_rows_max);
}

/// Trims a trailing partial macro sub-chunk when `0 < rem <= min_tail` so macro prefill never
/// executes a tiny tail sub-chunk that would diverge from decode/wide-MoE kernel thresholds.
pub fn clampMacroTail(pos: usize, end: usize, base_step: usize, min_tail: usize) usize {
    if (base_step == 0 or end <= pos) return end;
    const span = end - pos;
    if (span <= base_step) return end;
    const rem = span % base_step;
    if (rem > 0 and rem <= min_tail) return pos + (span / base_step) * base_step;
    return end;
}

/// Whether a capturing macro prefill group may run past interior checkpoint boundaries (capturing
/// them per layer itself). Supports both SSM-entry models (`has_arch_request == false`, e.g. Qwen4)
/// and arch-request models (`has_arch_request == true`, e.g. Hy4.1-Flash and Mistral 5) whenever
/// the arch opts into `macro_captures == true` and all active checkpoint grids align to `base_step`.
pub fn macroSpansPoints(
    macro_captures: bool,
    step_chunk: usize,
    base_step: usize,
    has_arch_request: bool,
    want_ssm_cp: bool,
    ssm_cp_stride: usize,
    cp_grid: usize,
    abs_pos: usize,
) bool {
    _ = has_arch_request;
    if (!macro_captures or step_chunk <= base_step or base_step == 0) return false;
    if (!want_ssm_cp) return true;
    return ssm_cp_stride > 0 and ssm_cp_stride % base_step == 0 and
        (cp_grid == 0 or cp_grid % base_step == 0) and
        abs_pos % base_step == 0;
}

/// Next sub-chunk's token IDs for ahead-warming (PLE / Engram) inside a macro group:
/// interior sub-chunks warm `spans[k + 1]`, while the final sub-chunk caps `saved_ahead`
/// to one `width`-row sub-chunk so the next group's sub-chunk 0 harvests 100% of warmed rows.
pub fn subchunkAheadIds(
    ids: []const i32,
    spans: []const ChunkSpan,
    k: usize,
    saved_ahead: []const i32,
    width: usize,
) []const i32 {
    if (k + 1 < spans.len) {
        const next = spans[k + 1];
        return ids[next.off..][0..next.len];
    }
    return saved_ahead[0..@min(saved_ahead.len, width)];
}

/// True when a sub-chunk ending at `abs_end` should capture an interior restore point.
/// Final sub-chunks (`is_last == true`) are captured by the outer prefill job instead.
pub fn shouldCaptureInterior(point_grid: usize, abs_end: usize, is_last: bool) bool {
    return !is_last and point_grid > 0 and abs_end % point_grid == 0;
}

/// Widest group `k` in `1..max_chunks` whose external buffers (`fixed_bytes + k * per_chunk_bytes`)
/// leave `margin` free inside `avail`, using saturating arithmetic so extreme byte counts never wrap.
pub fn chunksWithin(
    avail: u64,
    fixed_bytes: u64,
    per_chunk_bytes: u64,
    margin: u64,
    max_chunks: usize,
) usize {
    if (max_chunks < 2) return 1;
    var k: usize = max_chunks;
    while (k > 1 and fixed_bytes +| (@as(u64, k) *| per_chunk_bytes) +| margin > avail) k -= 1;
    return k;
}

/// Like `chunksWithin`, but preserves unpriced test hosts (`ceiling == 0`) by returning `max_chunks`.
pub fn chunksWithinCeiling(
    avail: u64,
    ceiling: u64,
    fixed_bytes: u64,
    per_chunk_bytes: u64,
    margin: u64,
    max_chunks: usize,
) usize {
    if (max_chunks < 2) return 1;
    if (ceiling == 0) return max_chunks;
    return chunksWithin(avail, fixed_bytes, per_chunk_bytes, margin, max_chunks);
}

/// Live host cache RAM (e.g. Engram `RowCache` + packed resident `ScaleBuf`) not yet covered by `Line.host`.
pub fn unbilledHostBytes(live_host_bytes: u64, billed_host_line: u64, stamped_host_bytes: ?u64) u64 {
    if (billed_host_line == 0) return live_host_bytes;
    const billed = @min(billed_host_line, stamped_host_bytes orelse 0);
    return live_host_bytes -| billed;
}

/// Reconciles live OS/GPU headroom against either static-ledger remaining room (minus any unbilled
/// host caches) or an off-ledger scratch reserve (`static_ledger == null`).
pub fn availWithLedger(
    live_avail: u64,
    ledger_room: ?u64,
    unbilled_host_bytes: u64,
    offledger_scratch_reserve: u64,
) u64 {
    if (ledger_room) |r| return @min(live_avail, r -| unbilled_host_bytes);
    return live_avail -| offledger_scratch_reserve;
}

/// Parses a boolean macro-prefill environment switch with explicit default.
pub fn envEnabled(name: [*:0]const u8, default: bool) bool {
    const raw = std.c.getenv(name) orelse return default;
    const v = std.mem.span(raw);
    if (v.len == 0) return default;
    if (std.mem.eql(u8, v, "0") or
        std.ascii.eqlIgnoreCase(v, "false") or
        std.ascii.eqlIgnoreCase(v, "off") or
        std.ascii.eqlIgnoreCase(v, "no")) return false;
    if (std.mem.eql(u8, v, "1") or
        std.ascii.eqlIgnoreCase(v, "true") or
        std.ascii.eqlIgnoreCase(v, "on") or
        std.ascii.eqlIgnoreCase(v, "yes")) return true;
    return default;
}

/// Parses a bounded integer macro-prefill row ceiling from `name`, returning `default` if unset,
/// unparseable, or outside `[lo, hi]`.
pub fn envMaxRows(name: [*:0]const u8, default: usize, lo: usize, hi: usize) usize {
    const raw = std.c.getenv(name) orelse return default;
    const n = std.fmt.parseInt(usize, std.mem.span(raw), 10) catch return default;
    if (n >= lo and n <= hi) return n;
    return default;
}

// ── Pure-CPU Host Tests ────────────────────────────────────────────────────────────────────────

const testing = std.testing;
const expectError = @import("test_expect.zig").expectError;

test "macro_prefill_math: partitionChunks handles exact, partial, interior points, and errors" {
    var buf: [8]ChunkSpan = undefined;
    const spans = try partitionChunks(5000, 2048, 2048, 4096, 4, &buf);
    try testing.expectEqual(@as(usize, 3), spans.len);
    // Span 0: [2048..4096) -> interior point at 4096.
    try testing.expectEqual(ChunkSpan{ .off = 0, .len = 2048, .abs_pos = 2048, .is_last = false, .is_point = true }, spans[0]);
    // Span 1: [4096..6144) -> not on 4096 grid.
    try testing.expectEqual(ChunkSpan{ .off = 2048, .len = 2048, .abs_pos = 4096, .is_last = false, .is_point = false }, spans[1]);
    // Span 2: [6144..7048) -> final chunk never marks interior point.
    try testing.expectEqual(ChunkSpan{ .off = 4096, .len = 904, .abs_pos = 6144, .is_last = true, .is_point = false }, spans[2]);

    // Even when the final sub-chunk lands on point_grid, is_point is false (outer job captures end).
    const aligned = try partitionChunks(4096, 2048, 0, 2048, 4, &buf);
    try testing.expectEqual(@as(usize, 2), aligned.len);
    try testing.expect(aligned[0].is_point);
    try testing.expect(!aligned[1].is_point);
    try testing.expect(aligned[1].is_last);

    try expectError(error.InvalidChunkSpec, partitionChunks(0, 2048, 0, 0, 4, &buf));
    try expectError(error.InvalidChunkSpec, partitionChunks(100, 0, 0, 0, 4, &buf));
    try expectError(error.TooManyChunks, partitionChunks(10000, 2048, 0, 0, 4, &buf));
    try expectError(error.BufferTooSmall, partitionChunks(4096, 2048, 0, 0, 4, buf[0..1]));

    // Narrowed sub-chunks (`sub = 1024 < base_step = 4096`) up to K = 16 with aligned checkpoint grid:
    // fires interior points only on exact `cp_grid` multiples and rejects K = 17.
    var buf16: [16]ChunkSpan = undefined;
    const narrow16 = try partitionChunks(16384, 1024, 4096, 8192, 16, &buf16);
    try testing.expectEqual(@as(usize, 16), narrow16.len);
    for (narrow16, 0..) |sp, k| {
        const expect_pt = (k == 3 or k == 11); // absEnd = 8192 and 16384 (final 20480 is not on 8192 grid)
        try testing.expectEqual(expect_pt, sp.is_point);
    }
    try expectError(error.TooManyChunks, partitionChunks(16385, 1024, 0, 4096, 16, &buf16));
}

test "macro_prefill_math: minTailRows, clampMacroTail, and shouldCaptureInterior" {
    try testing.expectEqual(@as(usize, 512), minTailRows(512, 16));
    try testing.expectEqual(@as(usize, 16), minTailRows(0, 16));
    try testing.expectEqual(@as(usize, 128), minTailRows(128, 16));

    // Trailing partial <= min_tail clamps down to exact multiple of base_step; > min_tail stays.
    try testing.expectEqual(@as(usize, 4096), clampMacroTail(0, 4096 + 16, 2048, 128));
    try testing.expectEqual(@as(usize, 4096), clampMacroTail(0, 4096 + 128, 2048, 128));
    try testing.expectEqual(@as(usize, 4096 + 129), clampMacroTail(0, 4096 + 129, 2048, 128));
    // Windowless floor (`minTailRows(0, 16) == 16`): keeps 17..1024 tails in the group, still clamps <= 16.
    try testing.expectEqual(@as(usize, 6144), clampMacroTail(0, 6144 + 16, 2048, 16));
    try testing.expectEqual(@as(usize, 6144 + 17), clampMacroTail(0, 6144 + 17, 2048, 16));
    try testing.expectEqual(@as(usize, 6660), clampMacroTail(0, 6660, 2048, 16));
    try testing.expectEqual(@as(usize, 7168), clampMacroTail(0, 7168, 2048, 16));
    // Non-macro span (<= base_step) is never clamped.
    try testing.expectEqual(@as(usize, 100), clampMacroTail(0, 100, 2048, 128));
    try testing.expectEqual(@as(usize, 2048), clampMacroTail(0, 2048, 2048, 128));
    // Non-zero pos offset preserved.
    try testing.expectEqual(@as(usize, 1000 + 2048), clampMacroTail(1000, 1000 + 2048 + 32, 2048, 128));

    try testing.expect(shouldCaptureInterior(4096, 8192, false));
    try testing.expect(!shouldCaptureInterior(4096, 8192, true));
    try testing.expect(!shouldCaptureInterior(0, 8192, false));
    try testing.expect(!shouldCaptureInterior(4096, 6144, false));
}

test "macro_prefill_math: macroSpansPoints supports both SSM and arch_request models when macro_captures is true" {
    // Non-capturing or non-widened paths never span points.
    try testing.expect(!macroSpansPoints(false, 8192, 2048, false, true, 2048, 2048, 0));
    try testing.expect(!macroSpansPoints(false, 8192, 2048, true, true, 4096, 4096, 0));
    try testing.expect(!macroSpansPoints(true, 2048, 2048, false, true, 2048, 2048, 0));
    try testing.expect(!macroSpansPoints(true, 8192, 0, true, true, 4096, 4096, 0));

    // Arch-request models (hy4flash, mistral5) WITH macro_captures == true span aligned checkpoint boundaries.
    try testing.expect(macroSpansPoints(true, 16384, 4096, true, true, 4096, 4096, 0));
    try testing.expect(macroSpansPoints(true, 8192, 2048, true, true, 4096, 4096, 2048));
    try testing.expect(macroSpansPoints(true, 8192, 2048, true, false, 0, 0, 137));

    // Misaligned cp_grid, zero stride, or off-grid abs_pos still decline for both SSM and arch_request.
    try testing.expect(!macroSpansPoints(true, 8192, 2048, true, true, 0, 2048, 0));
    try testing.expect(!macroSpansPoints(true, 8192, 2048, true, true, 2048, 3072, 0));
    try testing.expect(!macroSpansPoints(true, 8192, 2048, true, true, 2048, 2048, 1000));
    try testing.expect(!macroSpansPoints(true, 8192, 2048, false, true, 2048, 2048, 1000));
}

test "macro_prefill_math: subchunkAheadIds chains interior sub-chunks and caps final lookahead" {
    const ids = [_]i32{ 10, 11, 12, 13, 14, 15 };
    var buf: [4]ChunkSpan = undefined;
    const spans = try partitionChunks(ids.len, 2, 0, 0, 4, &buf);
    const next_group = [_]i32{ 20, 21, 22, 23, 24, 25 };
    try testing.expectEqualSlices(i32, &.{ 12, 13 }, subchunkAheadIds(&ids, spans, 0, &next_group, 2));
    try testing.expectEqualSlices(i32, &.{ 14, 15 }, subchunkAheadIds(&ids, spans, 1, &next_group, 2));
    try testing.expectEqualSlices(i32, &.{ 20, 21 }, subchunkAheadIds(&ids, spans, 2, &next_group, 2));
    try testing.expectEqualSlices(i32, &.{99}, subchunkAheadIds(&ids, spans, 2, &.{99}, 2));
    try testing.expectEqualSlices(i32, &.{}, subchunkAheadIds(&ids, spans, 2, &.{}, 2));
}

test "macro_prefill_math: chunksWithin, availWithLedger, and unbilledHostBytes saturate safely" {
    const mb: u64 = 1 << 20;
    const margin: u64 = 256 * mb;
    try testing.expectEqual(@as(usize, 4), chunksWithin(margin + 200 * mb, 32 * mb, 42 * mb, margin, 4));
    try testing.expectEqual(@as(usize, 3), chunksWithin(margin + 199 * mb, 32 * mb, 42 * mb, margin, 4));
    try testing.expectEqual(@as(usize, 1), chunksWithin(margin + 40 * mb, 32 * mb, 42 * mb, margin, 4));
    try testing.expectEqual(@as(usize, 1), chunksWithin(0, 32 * mb, 42 * mb, margin, 4));
    // Extreme saturating overflow safety.
    try testing.expectEqual(@as(usize, 1), chunksWithin(std.math.maxInt(u64) - 1, std.math.maxInt(u64) / 2, std.math.maxInt(u64) / 2, margin, 4));
    // Ceiling == 0 keeps max_chunks on unpriced test hosts; ceiling > 0 enforces avail even at avail == 0.
    try testing.expectEqual(@as(usize, 4), chunksWithinCeiling(0, 0, 32 * mb, 42 * mb, margin, 4));
    try testing.expectEqual(@as(usize, 1), chunksWithinCeiling(0, 1, 32 * mb, 42 * mb, margin, 4));

    // Unbilled host RAM reconciliation and static-ledger vs off-ledger headroom.
    try testing.expectEqual(@as(u64, 100), unbilledHostBytes(100, 0, 100));
    try testing.expectEqual(@as(u64, 40), unbilledHostBytes(100, 60, 80));
    try testing.expectEqual(@as(u64, 20), unbilledHostBytes(100, 120, 80));
    try testing.expectEqual(@as(u64, 0), unbilledHostBytes(100, 120, 150));

    // Static ledger: min(live, ledger_room - unbilled_host) (ignores offledger reserve).
    try testing.expectEqual(@as(u64, 500), availWithLedger(800, 600, 100, 300));
    try testing.expectEqual(@as(u64, 0), availWithLedger(800, 50, 100, 0));
    // Off-ledger: live - offledger_scratch_reserve.
    try testing.expectEqual(@as(u64, 500), availWithLedger(800, null, 100, 300));
    try testing.expectEqual(@as(u64, 0), availWithLedger(200, null, 0, 300));
}

test "macro_prefill_math: envEnabled and envMaxRows parse overrides and fall back cleanly" {
    const env = struct {
        extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
        extern "c" fn unsetenv(name: [*:0]const u8) c_int;
    };
    const bkey: [*:0]const u8 = "SUSHI_TEST_MACRO_BOOL_808";
    const mkey: [*:0]const u8 = "SUSHI_TEST_MACRO_MAX_808";
    defer _ = env.unsetenv(bkey);
    defer _ = env.unsetenv(mkey);

    _ = env.unsetenv(bkey);
    try testing.expect(envEnabled(bkey, true));
    try testing.expect(!envEnabled(bkey, false));
    for ([_][*:0]const u8{ "0", "false", "FALSE", "off", "no" }) |v| {
        _ = env.setenv(bkey, v, 1);
        try testing.expect(!envEnabled(bkey, true));
    }
    for ([_][*:0]const u8{ "1", "true", "TRUE", "on", "yes" }) |v| {
        _ = env.setenv(bkey, v, 1);
        try testing.expect(envEnabled(bkey, false));
    }

    _ = env.unsetenv(mkey);
    try testing.expectEqual(@as(usize, 16384), envMaxRows(mkey, 16384, 4096, 32768));
    _ = env.setenv(mkey, "8192", 1);
    try testing.expectEqual(@as(usize, 8192), envMaxRows(mkey, 16384, 4096, 32768));
    _ = env.setenv(mkey, "2048", 1); // below lo
    try testing.expectEqual(@as(usize, 16384), envMaxRows(mkey, 16384, 4096, 32768));
    _ = env.setenv(mkey, "99999", 1); // above hi
    try testing.expectEqual(@as(usize, 16384), envMaxRows(mkey, 16384, 4096, 32768));
    _ = env.setenv(mkey, "bogus", 1);
    try testing.expectEqual(@as(usize, 16384), envMaxRows(mkey, 16384, 4096, 32768));
}
