//! The fixture a `sushi kld capture` writes and `compare` reads: prompt sources, the `baseline.json` record, the
//! per-prompt files, the teacher's logits rows, and the scoring of a student row against one. Links no MLX, so a
//! host-tier test or a plugin's parity harness reads and scores a fixture without loading a model.
const std = @import("std");
const io_util = @import("io_util.zig");
const unit_split = @import("unit_split.zig");
const trunk_kld_abi = @import("trunk_kld_abi.zig");
const expectError = @import("test_expect.zig").expectError;
const testing = std.testing;

pub const SCHEMA = "mlx-serve-kld-baseline-v1";
pub const COMPARE_SCHEMA = "mlx-serve-kld-compare-v1";
pub const TOOL = "sushi";

/// A teacher position is `confident` when its top `TOP_MASS_K` logits hold at least `CONFIDENT_MASS` of the softmax:
/// loss-masked chat-template prompt tokens sit far below it and swamp an all-positions mean.
pub const TOP_MASS_K = 256;
pub const CONFIDENT_MASS: f64 = 0.995;

pub const RowScore = struct {
    kld: f64,
    nll: f64,
    top1: bool,
    cosine_similarity: f64,
    cosine_loss: f64,
    teacher_top_mass: f64,
};

/// Running totals of the positions in one teacher-confidence bucket.
pub const Bucket = struct {
    positions: usize = 0,
    top1: usize = 0,
    kld_sum: f64 = 0,
    nll_sum: f64 = 0,
    worst_kld: f64 = 0,

    fn add(self: *Bucket, s: RowScore) void {
        if (self.positions == 0 or s.kld > self.worst_kld) self.worst_kld = s.kld;
        self.positions += 1;
        self.kld_sum += s.kld;
        self.nll_sum += s.nll;
        if (s.top1) self.top1 += 1;
    }

    fn mean(self: Bucket, sum: f64) f64 {
        return if (self.positions == 0) 0 else sum / @as(f64, @floatFromInt(self.positions));
    }

    pub fn meanKld(self: Bucket) f64 {
        return self.mean(self.kld_sum);
    }

    pub fn meanNll(self: Bucket) f64 {
        return self.mean(self.nll_sum);
    }

    pub fn meanTop1(self: Bucket) f64 {
        return self.mean(@floatFromInt(self.top1));
    }
};

/// Scored positions split by the teacher's top-`TOP_MASS_K` mass at each one.
pub const MassBuckets = struct {
    confident: Bucket = .{},
    uncertain: Bucket = .{},

    pub fn add(self: *MassBuckets, s: RowScore) void {
        const bucket = if (s.teacher_top_mass >= CONFIDENT_MASS) &self.confident else &self.uncertain;
        bucket.add(s);
    }

    /// The largest KLD of any scored position; 0 when none was scored.
    pub fn worstKld(self: MassBuckets) f64 {
        if (self.confident.positions == 0) return self.uncertain.worst_kld;
        if (self.uncertain.positions == 0) return self.confident.worst_kld;
        return @max(self.confident.worst_kld, self.uncertain.worst_kld);
    }
};

pub fn scoreRow(teacher: []const f32, model: []const f32, token: u32) !RowScore {
    if (model.len != teacher.len or token >= teacher.len) return error.KldShapeMismatch;
    const scan = scanRow(teacher, model);
    if (!scan.finite) return error.NonFinite;
    const dot = scan.dot;
    const teacher_norm_sq = scan.teacher_norm_sq;
    const candidate_norm_sq = scan.candidate_norm_sq;
    if (!std.math.isFinite(dot) or !std.math.isFinite(teacher_norm_sq) or !std.math.isFinite(candidate_norm_sq)) return error.NonFinite;
    if (teacher_norm_sq == 0 or candidate_norm_sq == 0) return error.ZeroNorm;
    const cosine_similarity = dot / (@sqrt(teacher_norm_sq) * @sqrt(candidate_norm_sq));
    if (!std.math.isFinite(cosine_similarity)) return error.NonFinite;
    const teacher_max = scan.teacher_max;
    const candidate_max = scan.candidate_max;
    // Fuse the two softmax normalizers with the KL numerator:
    //   sum_i exp(log_p_i) * (log_p_i - log_q_i)
    //     = (sum_i exp(dt_i) * (dt_i - dc_i)) / Z_t + (log(Z_c) - log(Z_t))
    // where dt_i = t_i - max(t) <= 0 and dc_i = c_i - max(c) <= 0. Both differences are shift-invariant,
    // exp(dt_i) is already computed for Z_t, and the third pass + third exp() per vocab entry vanish.
    const F64x4 = @Vector(4, f64);
    const t_max_v: F64x4 = @splat(teacher_max);
    const c_max_v: F64x4 = @splat(candidate_max);
    var t_sum_v: F64x4 = @splat(0);
    var c_sum_v: F64x4 = @splat(0);
    var w_diff_v: F64x4 = @splat(0);
    var i: usize = 0;
    while (i + 4 <= teacher.len) : (i += 4) {
        const tv: F64x4 = @floatCast(@as(@Vector(4, f32), teacher[i..][0..4].*));
        const cv: F64x4 = @floatCast(@as(@Vector(4, f32), model[i..][0..4].*));
        const dt = tv - t_max_v;
        const dc = cv - c_max_v;
        const et = expNegF64x4(dt);
        const ec = expNegF64x4(dc);
        t_sum_v += et;
        c_sum_v += ec;
        w_diff_v = @mulAdd(F64x4, et, dt - dc, w_diff_v);
    }
    var teacher_sum: f64 = (t_sum_v[0] + t_sum_v[1]) + (t_sum_v[2] + t_sum_v[3]);
    var candidate_sum: f64 = (c_sum_v[0] + c_sum_v[1]) + (c_sum_v[2] + c_sum_v[3]);
    var weighted_diff: f64 = (w_diff_v[0] + w_diff_v[1]) + (w_diff_v[2] + w_diff_v[3]);
    while (i < teacher.len) : (i += 1) {
        const dt = @as(f64, teacher[i]) - teacher_max;
        const dc = @as(f64, model[i]) - candidate_max;
        const et = @exp(dt);
        teacher_sum += et;
        candidate_sum += @exp(dc);
        weighted_diff = @mulAdd(f64, et, dt - dc, weighted_diff);
    }
    const teacher_log_sum = @log(teacher_sum);
    const candidate_log_sum = @log(candidate_sum);
    const kld = weighted_diff / teacher_sum + (candidate_log_sum - teacher_log_sum);
    return .{
        .kld = kld,
        .nll = (candidate_max - @as(f64, model[token])) + candidate_log_sum,
        .top1 = scan.candidate_top == token,
        .cosine_similarity = cosine_similarity,
        .cosine_loss = 1.0 - cosine_similarity,
        .teacher_top_mass = topKMass(teacher, TOP_MASS_K, teacher_max, teacher_sum),
    };
}

/// 4-lane f64 `exp(x)` for finite `x <= 0`: Cody-Waite range reduction (`ln2_hi` exact for `|k| <= 1024`)
/// plus degree-13 Estrin polynomial (< 1 ULP on `[-708, 0]`, exact `1.0` at `0.0`). Values `<= -708.0`
/// flush cleanly to `0.0` (their true magnitude `< 3.3e-308` adds zero bits to any softmax sum `>= 1.0`).
inline fn expNegF64x4(x: @Vector(4, f64)) @Vector(4, f64) {
    const F = @Vector(4, f64);
    const I = @Vector(4, i64);
    const U = @Vector(4, u64);
    const S = @Vector(4, u6);
    const min_x: F = @splat(-708.0);
    const inv_ln2: F = @splat(1.44269504088896340736);
    // Exact 32-bit-mantissa high part + 53-bit low part of ln(2): k * ln2_hi is exact for |k| <= 1024.
    const ln2_hi: F = @splat(0.69314718036912381649017333984375);
    const ln2_lo: F = @splat(1.90821492927058770002e-10);
    const xc = @max(x, min_x);
    const k = @round(xc * inv_ln2);
    const r = @mulAdd(F, -k, ln2_lo, @mulAdd(F, -k, ln2_hi, xc));
    const r2 = r * r;
    const r4 = r2 * r2;
    const r8 = r4 * r4;
    const p01 = @mulAdd(F, r, @as(F, @splat(1.0)), @as(F, @splat(1.0)));
    const p23 = @mulAdd(F, r, @as(F, @splat(1.0 / 6.0)), @as(F, @splat(1.0 / 2.0)));
    const p45 = @mulAdd(F, r, @as(F, @splat(1.0 / 120.0)), @as(F, @splat(1.0 / 24.0)));
    const p67 = @mulAdd(F, r, @as(F, @splat(1.0 / 5040.0)), @as(F, @splat(1.0 / 720.0)));
    const p89 = @mulAdd(F, r, @as(F, @splat(1.0 / 362880.0)), @as(F, @splat(1.0 / 40320.0)));
    const p1011 = @mulAdd(F, r, @as(F, @splat(1.0 / 39916800.0)), @as(F, @splat(1.0 / 3628800.0)));
    const p1213 = @mulAdd(F, r, @as(F, @splat(1.0 / 6227020800.0)), @as(F, @splat(1.0 / 479001600.0)));
    const q0 = @mulAdd(F, r2, p23, p01);
    const q1 = @mulAdd(F, r2, p67, p45);
    const q2 = @mulAdd(F, r2, p1011, p89);
    const s0 = @mulAdd(F, r4, q1, q0);
    const s1 = @mulAdd(F, r4, p1213, q2);
    const poly = @mulAdd(F, r8, s1, s0);
    const ki: I = @intFromFloat(k);
    const scale_bits: U = @bitCast((ki + @as(I, @splat(1023))) << @as(S, @splat(52)));
    const res = poly * @as(F, @bitCast(scale_bits));
    return @select(f64, x <= min_x, @as(F, @splat(0.0)), res);
}

fn siftDownMin(heap: []f32, start: usize) void {
    var i = start;
    while (true) {
        const left = 2 * i + 1;
        if (left >= heap.len) return;
        const right = left + 1;
        const child = if (right < heap.len and heap[right] < heap[left]) right else left;
        if (heap[child] >= heap[i]) return;
        std.mem.swap(f32, &heap[i], &heap[child]);
        i = child;
    }
}

/// Exact softmax mass of the `k` largest entries of a finite `row`: `sum_top exp(v - row_max) / sum`, where `sum` is
/// the row's `sum exp(v - row_max)`. A min-heap holds the running top `k`; an 8-wide compare against its floor skips
/// every chunk that cannot enter it, so the pass costs one read of the row.
fn topKMass(row: []const f32, comptime k: usize, row_max: f64, sum: f64) f64 {
    if (row.len <= k) return 1.0;
    var heap: [k]f32 = undefined;
    @memcpy(&heap, row[0..k]);
    var h = k / 2;
    while (h > 0) {
        h -= 1;
        siftDownMin(&heap, h);
    }
    const F32 = @Vector(8, f32);
    var floor: F32 = @splat(heap[0]);
    var i: usize = k;
    while (i + 8 <= row.len) : (i += 8) {
        const chunk = row[i..][0..8];
        if (!@reduce(.Or, @as(F32, chunk.*) > floor)) continue;
        for (chunk) |v| {
            if (v > heap[0]) {
                heap[0] = v;
                siftDownMin(&heap, 0);
            }
        }
        floor = @splat(heap[0]);
    }
    while (i < row.len) : (i += 1) {
        if (row[i] > heap[0]) {
            heap[0] = row[i];
            siftDownMin(&heap, 0);
        }
    }
    var top: f64 = 0;
    for (heap) |v| top += @exp(@as(f64, v) - row_max);
    return @min(1.0, top / sum);
}

/// Fused first pass for `scoreRow`: checks finiteness, computes both row maxima and candidate's lowest-index
/// argmax on `@Vector(8, f32)`, and accumulates the cosine dot and squared norms in four `@Vector(2, f64)`
/// accumulators in one memory walk over `teacher` and `model`.
const RowScan = struct {
    finite: bool,
    teacher_max: f64,
    candidate_max: f64,
    candidate_top: usize,
    dot: f64,
    teacher_norm_sq: f64,
    candidate_norm_sq: f64,
};

fn scanRow(teacher: []const f32, model: []const f32) RowScan {
    const F32 = @Vector(8, f32);
    const U32 = @Vector(8, u32);
    const U1 = @Vector(8, u1);
    const F64 = @Vector(2, f64);
    const exp_mask: U32 = @splat(0x7F80_0000);
    var bad: U1 = @splat(0);
    var t_max_v: F32 = @splat(-std.math.inf(f32));
    var c_max_v: F32 = @splat(-std.math.inf(f32));
    var c_top_v: U32 = @splat(0);
    var lane_base: U32 = std.simd.iota(u32, 8);
    var dot: [4]F64 = @splat(@as(F64, @splat(0)));
    var tn: [4]F64 = @splat(@as(F64, @splat(0)));
    var cn: [4]F64 = @splat(@as(F64, @splat(0)));
    var i: usize = 0;
    while (i + 8 <= teacher.len) : (i += 8) {
        const tv: F32 = teacher[i..][0..8].*;
        const cv: F32 = model[i..][0..8].*;
        const t_inf: U1 = @bitCast((@as(U32, @bitCast(tv)) & exp_mask) == exp_mask);
        const c_inf: U1 = @bitCast((@as(U32, @bitCast(cv)) & exp_mask) == exp_mask);
        bad |= t_inf | c_inf;
        t_max_v = @select(f32, tv > t_max_v, tv, t_max_v);
        const c_gt = cv > c_max_v;
        c_top_v = @select(u32, c_gt, lane_base, c_top_v);
        c_max_v = @select(f32, c_gt, cv, c_max_v);
        lane_base += @splat(@as(u32, 8));
        inline for (0..4) |u| {
            const pair_mask = [2]i32{ u * 2, u * 2 + 1 };
            const t2: F64 = @floatCast(@shuffle(f32, tv, undefined, pair_mask));
            const c2: F64 = @floatCast(@shuffle(f32, cv, undefined, pair_mask));
            dot[u] += t2 * c2;
            tn[u] += t2 * t2;
            cn[u] += c2 * c2;
        }
    }
    var finite = !@reduce(.Or, @as(@Vector(8, bool), @bitCast(bad)));
    var t_max: f32 = -std.math.inf(f32);
    inline for (0..8) |l| t_max = @max(t_max, t_max_v[l]);
    var c_max: f32 = c_max_v[0];
    var c_top: u32 = c_top_v[0];
    inline for (1..8) |l| {
        const lv = c_max_v[l];
        const li = c_top_v[l];
        if (lv > c_max or (lv == c_max and li < c_top)) {
            c_max = lv;
            c_top = li;
        }
    }
    var d: F64 = @splat(0);
    var a: F64 = @splat(0);
    var b: F64 = @splat(0);
    inline for (0..4) |u| {
        d += dot[u];
        a += tn[u];
        b += cn[u];
    }
    var dot_s = d[0] + d[1];
    var tn_s = a[0] + a[1];
    var cn_s = b[0] + b[1];
    while (i < teacher.len) : (i += 1) {
        const tv = teacher[i];
        const cv = model[i];
        if (!std.math.isFinite(tv) or !std.math.isFinite(cv)) finite = false;
        if (tv > t_max) t_max = tv;
        if (cv > c_max or (cv == c_max and @as(u32, @intCast(i)) < c_top)) {
            c_max = cv;
            c_top = @intCast(i);
        }
        const t64: f64 = @floatCast(tv);
        const c64: f64 = @floatCast(cv);
        dot_s += t64 * c64;
        tn_s += t64 * t64;
        cn_s += c64 * c64;
    }
    return .{
        .finite = finite,
        .teacher_max = @floatCast(t_max),
        .candidate_max = @floatCast(c_max),
        .candidate_top = c_top,
        .dot = dot_s,
        .teacher_norm_sq = tn_s,
        .candidate_norm_sq = cn_s,
    };
}

/// The raw-logit cosine's three accumulators.
const DotNorms = struct { dot: f64, teacher_norm_sq: f64, candidate_norm_sq: f64 };

fn dotAndNorms(teacher: []const f32, model: []const f32) DotNorms {
    const s = scanRow(teacher, model);
    return .{ .dot = s.dot, .teacher_norm_sq = s.teacher_norm_sq, .candidate_norm_sq = s.candidate_norm_sq };
}

pub const RowStats = struct {
    nll: f64,
    entropy: f64,
};

/// Exact negative log-likelihood of `chosen` and full-vocab Shannon entropy (nats) for one logits row:
/// `H = log(Z) - sum_i exp(u_i) * u_i / Z` where `u_i = v_i - max <= 0`, so every term is bounded and
/// both contributions to `H` are non-negative with zero catastrophic cancellation.
pub fn rowNllAndEntropy(row: []const f32, chosen: u32) RowStats {
    const rm = rowMaxFinite(row);
    const max = rm.max;
    var sum: f64 = 0;
    var weighted: f64 = 0;
    if (rm.finite) {
        const F64x4 = @Vector(4, f64);
        const max_v: F64x4 = @splat(max);
        var sum_v: F64x4 = @splat(0);
        var weighted_v: F64x4 = @splat(0);
        var i: usize = 0;
        while (i + 4 <= row.len) : (i += 4) {
            const v: F64x4 = @floatCast(@as(@Vector(4, f32), row[i..][0..4].*));
            const u = v - max_v;
            const e = expNegF64x4(u);
            sum_v += e;
            weighted_v = @mulAdd(F64x4, e, u, weighted_v);
        }
        sum = (sum_v[0] + sum_v[1]) + (sum_v[2] + sum_v[3]);
        weighted = (weighted_v[0] + weighted_v[1]) + (weighted_v[2] + weighted_v[3]);
        while (i < row.len) : (i += 1) {
            const u = @as(f64, row[i]) - max;
            const e = @exp(u);
            sum += e;
            weighted += e * u;
        }
    } else {
        for (row) |v| {
            const u = @as(f64, v) - max;
            const e = @exp(u);
            sum += e;
            weighted += e * u;
        }
    }
    const log_z = @log(sum);
    const ent = log_z - weighted / sum;
    return .{
        .nll = (max - @as(f64, row[chosen])) + log_z,
        .entropy = if (ent < 0 and ent > -1e-12) 0 else ent,
    };
}

pub fn rowNll(row: []const f32, chosen: u32) f64 {
    return rowNllAndEntropy(row, chosen).nll;
}

const RowMax = struct { max: f64, finite: bool };

/// The largest value of a logits row and whether every lane is finite, 8 lanes at a time. `@max` is
/// order-independent and f32->f64 is exact, so the f64 result is the scalar's; a NaN lane never wins,
/// exactly as `v > max` never does.
fn rowMaxFinite(row: []const f32) RowMax {
    const F = @Vector(8, f32);
    const U32 = @Vector(8, u32);
    const U1 = @Vector(8, u1);
    const exp_mask: U32 = @splat(0x7F80_0000);
    var bad: U1 = @splat(0);
    var acc: F = @splat(-std.math.inf(f32));
    var i: usize = 0;
    while (i + 8 <= row.len) : (i += 8) {
        const v: F = row[i..][0..8].*;
        bad |= @as(U1, @bitCast((@as(U32, @bitCast(v)) & exp_mask) == exp_mask));
        acc = @select(f32, v > acc, v, acc);
    }
    var finite = !@reduce(.Or, @as(@Vector(8, bool), @bitCast(bad)));
    var m: f32 = -std.math.inf(f32);
    inline for (0..8) |l| m = @max(m, acc[l]);
    while (i < row.len) : (i += 1) {
        const v = row[i];
        if (!std.math.isFinite(v)) finite = false;
        if (v > m) m = v;
    }
    return .{ .max = @floatCast(m), .finite = finite };
}

fn rowMax(row: []const f32) f64 {
    return rowMaxFinite(row).max;
}

/// The token row `step` is scored against: the forced continuation's, else the greedy one.
pub fn pickToken(force: ?[]const u32, step: usize, row: []const f32) u32 {
    return if (force) |f| f[step] else argmaxOf(row);
}

/// The first index of the row's maximum, ties to the lowest index. A NaN row keeps index 0, exactly
/// as the scalar does (`v > NaN` is false everywhere).
pub fn argmaxOf(row: []const f32) u32 {
    if (row.len == 0) return 0;
    const F = @Vector(8, f32);
    const I = @Vector(8, u32);
    var best_v: F = @splat(-std.math.inf(f32));
    var best_i: I = @splat(0);
    var lane_base: I = std.simd.iota(u32, 8);
    var i: usize = 0;
    while (i + 8 <= row.len) : (i += 8) {
        const v: F = row[i..][0..8].*;
        const gt = v > best_v; // NaN -> false, exactly like the scalar
        best_i = @select(u32, gt, lane_base, best_i);
        best_v = @select(f32, gt, v, best_v);
        lane_base += @splat(@as(u32, 8));
    }
    // Each lane already holds its own first index, so (value desc, index asc) is the global first argmax.
    var out: u32 = best_i[0];
    var out_v: f32 = best_v[0];
    inline for (1..8) |l| {
        const lv = best_v[l];
        const li = best_i[l];
        if (lv > out_v or (lv == out_v and li < out)) {
            out_v = lv;
            out = li;
        }
    }
    while (i < row.len) : (i += 1) {
        const v = row[i];
        if (v > out_v or (v == out_v and @as(u32, @intCast(i)) < out)) {
            out_v = v;
            out = @intCast(i);
        }
    }
    return out;
}

/// `ids` set: the prompt is these token ids as given (no template, no tokenizer). `force` set (needs `ids`): capture
/// scores this continuation teacher-forced instead of generating one.
pub const Prompt = struct { id: []u8, text: []u8, ids: ?[]u32 = null, force: ?[]u32 = null };

pub const PromptList = struct {
    allocator: std.mem.Allocator,
    items: []Prompt = &.{},

    pub fn deinit(self: *PromptList) void {
        for (self.items) |p| {
            self.allocator.free(p.id);
            self.allocator.free(p.text);
            if (p.ids) |ids| self.allocator.free(ids);
            if (p.force) |f| self.allocator.free(f);
        }
        self.allocator.free(self.items);
        self.items = &.{};
    }
};

pub const SourceKind = enum { fixture, text_dir, jsonl };

pub fn classifySource(io: std.Io, path: []const u8) !SourceKind {
    if (path.len == 0) return error.PromptSourceUnreadable;
    if (std.mem.endsWith(u8, path, ".jsonl")) return .jsonl;
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const baseline = std.fmt.bufPrint(&buf, "{s}/baseline.json", .{path}) catch return error.KldPathTooLong;
    if (std.Io.Dir.cwd().statFile(io, baseline, .{})) |_| {
        return .fixture;
    } else |_| {}
    const st = std.Io.Dir.cwd().statFile(io, path, .{}) catch return error.PromptSourceUnreadable;
    if (st.kind != .directory) return error.PromptSourceUnreadable;
    return .text_dir;
}

const MAX_PROMPT_BYTES = 8 * 1024 * 1024;

/// A jsonl of token-id windows runs to several MiB per thousand windows.
const MAX_JSONL_BYTES = 256 * 1024 * 1024;

pub fn loadPrompts(allocator: std.mem.Allocator, io: std.Io, path: []const u8, limit: u32) !PromptList {
    if (comptime unit_split.call_trunk_kld_extern) return trunk_kld_abi.callHashed("kld_fixture_loadPrompts", @TypeOf(loadPromptsImpl), .{ allocator, io, path, limit });
    return loadPromptsImpl(allocator, io, path, limit);
}

pub fn loadPromptsImpl(allocator: std.mem.Allocator, io: std.Io, path: []const u8, limit: u32) anyerror!PromptList {
    var list = PromptList{ .allocator = allocator };
    var items: std.ArrayList(Prompt) = .empty;
    errdefer {
        for (items.items) |p| {
            allocator.free(p.id);
            allocator.free(p.text);
            if (p.ids) |ids| allocator.free(ids);
            if (p.force) |f| allocator.free(f);
        }
        items.deinit(allocator);
    }
    const bundled = std.mem.eql(u8, path, "standard4");
    switch (if (bundled) SourceKind.jsonl else try classifySource(io, path)) {
        .fixture => {
            var base = try readBaseline(allocator, io, path);
            defer base.deinit();
            for (base.prompts) |fp| {
                if (limit > 0 and items.items.len >= limit) break;
                const text_path = try std.fmt.allocPrint(allocator, "{s}/{s}/prompt.txt", .{ path, fp.dir });
                defer allocator.free(text_path);
                const text = std.Io.Dir.cwd().readFileAlloc(io, text_path, allocator, .limited(MAX_PROMPT_BYTES)) catch |err| switch (err) {
                    error.FileNotFound => try allocator.dupe(u8, ""),
                    else => return err,
                };
                errdefer allocator.free(text);
                // Ids-based fixtures (e.g. 8-category token-window sets) store empty prompt.txt and keep exact
                // token ids in prompt_tokens.txt; preserve them instead of silently capturing on an empty prompt.
                const ids: ?[]u32 = if (text.len == 0) blk: {
                    const tokens_path = try std.fmt.allocPrint(allocator, "{s}/{s}/prompt_tokens.txt", .{ path, fp.dir });
                    defer allocator.free(tokens_path);
                    const loaded = try readIdList(allocator, io, tokens_path);
                    errdefer allocator.free(loaded);
                    if (loaded.len == 0) return error.EmptyFixturePrompt;
                    break :blk loaded;
                } else null;
                errdefer if (ids) |i| allocator.free(i);
                const id = try allocator.dupe(u8, fp.id);
                errdefer allocator.free(id);
                try items.append(allocator, .{ .id = id, .text = text, .ids = ids });
            }
        },
        .text_dir => {
            var names: std.ArrayList([]u8) = .empty;
            defer {
                for (names.items) |n| allocator.free(n);
                names.deinit(allocator);
            }
            {
                var dir = std.Io.Dir.cwd().openDir(io, path, .{ .iterate = true }) catch return error.PromptSourceUnreadable;
                defer dir.close(io);
                var it = dir.iterate();
                while (try it.next(io)) |dent| {
                    if (dent.kind == .directory) continue;
                    if (!std.mem.endsWith(u8, dent.name, ".txt")) continue;
                    try names.ensureUnusedCapacity(allocator, 1);
                    names.appendAssumeCapacity(try allocator.dupe(u8, dent.name));
                }
            }
            std.mem.sortUnstable([]u8, names.items, {}, struct {
                fn lt(_: void, a: []u8, b: []u8) bool {
                    return std.mem.lessThan(u8, a, b);
                }
            }.lt);
            for (names.items) |name| {
                if (limit > 0 and items.items.len >= limit) break;
                const text_path = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ path, name });
                defer allocator.free(text_path);
                const text = try std.Io.Dir.cwd().readFileAlloc(io, text_path, allocator, .limited(MAX_PROMPT_BYTES));
                errdefer allocator.free(text);
                const id = try allocator.dupe(u8, name[0 .. name.len - 4]);
                errdefer allocator.free(id);
                try items.append(allocator, .{ .id = id, .text = text });
            }
        },
        .jsonl => {
            const body: []const u8 = if (bundled) @embedFile("fixtures/kld-standard4.jsonl") else std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(MAX_JSONL_BYTES)) catch return error.PromptSourceUnreadable;
            defer if (!bundled) allocator.free(body);
            var lines = std.mem.splitScalar(u8, body, '\n');
            var seq: usize = 0;
            while (lines.next()) |raw_line| {
                const line = std.mem.trim(u8, raw_line, " \t\r\n");
                if (line.len == 0) continue;
                if (limit > 0 and items.items.len >= limit) break;
                var parsed = std.json.parseFromSlice(std.json.Value, allocator, line, .{}) catch return error.BadPromptJsonl;
                defer parsed.deinit();
                const obj = switch (parsed.value) {
                    .object => |o| o,
                    else => return error.BadPromptJsonl,
                };
                const ids = if (obj.get("prompt_ids")) |v| try tokenIdsField(allocator, v) else null;
                errdefer if (ids) |i| allocator.free(i);
                const force = if (obj.get("continuation_ids")) |v| try tokenIdsField(allocator, v) else null;
                errdefer if (force) |f| allocator.free(f);
                if (force != null and ids == null) return error.BadPromptJsonl;
                const text = if (ids != null) try allocator.dupe(u8, "") else blk: {
                    const text_value = obj.get("prompt") orelse return error.BadPromptJsonl;
                    break :blk switch (text_value) {
                        .string => |s| try allocator.dupe(u8, s),
                        else => return error.BadPromptJsonl,
                    };
                };
                errdefer allocator.free(text);
                const id = if (obj.get("id")) |v| switch (v) {
                    .string => |s| try allocator.dupe(u8, s),
                    .integer => |n| try std.fmt.allocPrint(allocator, "{d}", .{n}),
                    else => try std.fmt.allocPrint(allocator, "prompt-{d:0>2}", .{seq}),
                } else try std.fmt.allocPrint(allocator, "prompt-{d:0>2}", .{seq});
                errdefer allocator.free(id);
                try items.append(allocator, .{ .id = id, .text = text, .ids = ids, .force = force });
                seq += 1;
            }
        },
    }
    list.items = try items.toOwnedSlice(allocator);
    return list;
}

fn tokenIdsField(allocator: std.mem.Allocator, v: std.json.Value) ![]u32 {
    const arr = switch (v) {
        .array => |a| a,
        else => return error.BadPromptJsonl,
    };
    if (arr.items.len == 0) return error.BadPromptJsonl;
    const ids = try allocator.alloc(u32, arr.items.len);
    errdefer allocator.free(ids);
    for (arr.items, ids) |item, *id| id.* = switch (item) {
        .integer => |n| std.math.cast(u32, n) orelse return error.BadPromptJsonl,
        else => return error.BadPromptJsonl,
    };
    return ids;
}

pub const PromptRecord = struct {
    id: []u8,
    dir: []u8,
    prompt_tokens: usize,
    generated_tokens: usize,
    strict_nll_mean: f64,
    strict_perplexity: f64,
    entropy_mean: f64 = 0,

    pub fn deinit(self: *const PromptRecord, allocator: std.mem.Allocator) void {
        allocator.free(self.id);
        allocator.free(self.dir);
    }
};

/// The RoPE a capture or a compare ran under, stamped so a YaRN teacher is never read as a native one.
pub const Rope = struct {
    pub const Source = enum {
        none,
        model_settings,
        launch_flag,
        both,

        pub fn name(self: Source) []const u8 {
            return switch (self) {
                .none => "none",
                .model_settings => "yarn_factor",
                .launch_flag => "config-overrides",
                .both => "yarn_factor+config-overrides",
            };
        }
    };

    yarn: bool,
    /// 1 when the RoPE is not YaRN.
    factor: f32,
    /// The window a YaRN factor scales from; the model's window otherwise.
    original: u32,
    /// `max_position_embeddings` as parsed.
    window: u32,
    /// What changed the RoPE from the config.json's own.
    source: Source = .none,

    pub fn text(self: Rope, buf: []u8) []const u8 {
        var w: std.Io.Writer = .fixed(buf);
        const printed = if (self.yarn)
            w.print("yarn x{d} over {d}, window {d}", .{ self.factor, self.original, self.window })
        else
            w.print("native, window {d}", .{self.window});
        printed catch return "RoPE not printable";
        if (self.source != .none) w.print(" [override: {s}]", .{self.source.name()}) catch {};
        return buf[0..w.end];
    }

    pub fn writeJson(self: Rope, w: *std.Io.Writer) !void {
        try w.print("{{\"method\": \"{s}\", \"factor\": {d}, \"original\": {d}, \"window\": {d}, \"override\": \"{s}\"}}", .{
            if (self.yarn) "yarn" else "native", self.factor, self.original, self.window, self.source.name(),
        });
    }

    fn fromJson(v: std.json.Value) ?Rope {
        const o = switch (v) {
            .object => |x| x,
            else => return null,
        };
        const method = switch (o.get("method") orelse return null) {
            .string => |s| s,
            else => return null,
        };
        const name = switch (o.get("override") orelse return null) {
            .string => |s| s,
            else => return null,
        };
        const source: Source = for (std.enums.values(Source)) |s| {
            if (std.mem.eql(u8, name, s.name())) break s;
        } else return null;
        return .{
            .yarn = std.mem.eql(u8, method, "yarn"),
            .factor = @floatCast(floatField(o, "factor")),
            .original = parseU32Field(o, "original") catch return null,
            .window = parseU32Field(o, "window") catch return null,
            .source = source,
        };
    }
};

pub const BaselineMeta = struct {
    /// Null stamps nothing: a path that cannot say what RoPE it ran.
    rope: ?Rope = null,
    label: []const u8,
    model: []const u8,
    run: []const u8,
    kv_cache_format: []const u8,
    inference_profile: []const u8,
    prompt_set: []const u8,
    ssd_budget_gb: u64,
    tokens_per_prompt: u32,
    top_k: u32,
    elapsed_secs: f64,
};

pub const FixturePrompt = struct {
    id: []u8,
    dir: []u8,
    prompt_tokens: usize = 0,
    generated_tokens: usize = 0,
    strict_nll_mean: f64 = 0,
    strict_perplexity: f64 = 0,
    entropy_mean: f64 = 0,
};

pub const Baseline = struct {
    allocator: std.mem.Allocator,
    schema: []u8 = &.{},
    tool: []u8 = &.{},
    label: []u8 = &.{},
    model: []u8 = &.{},
    kv_cache_format: []u8 = &.{},
    inference_profile: []u8 = &.{},
    prompt_set: []u8 = &.{},
    tokens_per_prompt: u32 = 0,
    top_k: u32 = 0,
    ssd_budget_gb: u64 = 0,
    /// The RoPE the teacher ran under; null for a fixture captured before it was stamped.
    rope: ?Rope = null,
    prompts: []FixturePrompt = &.{},

    pub fn deinit(self: *Baseline) void {
        const a = self.allocator;
        a.free(self.schema);
        a.free(self.tool);
        a.free(self.label);
        a.free(self.model);
        a.free(self.kv_cache_format);
        a.free(self.inference_profile);
        a.free(self.prompt_set);
        for (self.prompts) |p| {
            a.free(p.id);
            a.free(p.dir);
        }
        a.free(self.prompts);
        self.prompts = &.{};
    }
};

fn dupStringField(allocator: std.mem.Allocator, obj: std.json.ObjectMap, key: []const u8) ![]u8 {
    if (obj.get(key)) |v| switch (v) {
        .string => |s| return allocator.dupe(u8, s),
        else => {},
    };
    return allocator.dupe(u8, "");
}

fn floatField(obj: std.json.ObjectMap, key: []const u8) f64 {
    if (obj.get(key)) |v| switch (v) {
        .float => |f| return f,
        .integer => |n| return @floatFromInt(n),
        .number_string => |t| return std.fmt.parseFloat(f64, t) catch 0,
        else => {},
    };
    return 0;
}

fn parseU64Field(obj: std.json.ObjectMap, key: []const u8) error{BadBaselineJson}!u64 {
    const v = obj.get(key) orelse return 0;
    return switch (v) {
        .integer => |n| std.math.cast(u64, n) orelse return error.BadBaselineJson,
        .number_string => |s| std.fmt.parseInt(u64, s, 10) catch return error.BadBaselineJson,
        .float => |f| {
            if (!std.math.isFinite(f) or f < 0 or f >= @as(f64, 0x1p64) or @trunc(f) != f) return error.BadBaselineJson;
            return @intFromFloat(f);
        },
        else => return error.BadBaselineJson,
    };
}

fn parseU32Field(obj: std.json.ObjectMap, key: []const u8) error{BadBaselineJson}!u32 {
    return std.math.cast(u32, try parseU64Field(obj, key)) orelse return error.BadBaselineJson;
}

fn parseUsizeField(obj: std.json.ObjectMap, key: []const u8) error{BadBaselineJson}!usize {
    return std.math.cast(usize, try parseU64Field(obj, key)) orelse return error.BadBaselineJson;
}

fn isSafeRelativePath(path: []const u8) bool {
    if (path.len == 0 or path[0] == '/') return false;
    if (std.mem.indexOfAny(u8, path, "\\\x00") != null) return false;
    var segs = std.mem.splitScalar(u8, path, '/');
    while (segs.next()) |seg| {
        if (seg.len == 0 or std.mem.eql(u8, seg, ".") or std.mem.eql(u8, seg, "..")) return false;
    }
    return true;
}

pub fn readBaseline(allocator: std.mem.Allocator, io: std.Io, dir: []const u8) !Baseline {
    const path = try std.fmt.allocPrint(allocator, "{s}/baseline.json", .{dir});
    defer allocator.free(path);
    const body = std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(64 * 1024 * 1024)) catch return error.BaselineUnreadable;
    defer allocator.free(body);
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, body, .{}) catch return error.BadBaselineJson;
    defer parsed.deinit();
    const root = switch (parsed.value) {
        .object => |o| o,
        else => return error.BadBaselineJson,
    };
    var b = Baseline{ .allocator = allocator };
    errdefer b.deinit();
    b.schema = try dupStringField(allocator, root, "schema");
    b.tool = try dupStringField(allocator, root, "tool");
    b.label = try dupStringField(allocator, root, "label");
    b.model = try dupStringField(allocator, root, "model");
    b.kv_cache_format = try dupStringField(allocator, root, "kv_cache_format");
    b.inference_profile = try dupStringField(allocator, root, "inference_profile");
    b.prompt_set = try dupStringField(allocator, root, "prompt_set");
    b.tokens_per_prompt = try parseU32Field(root, "tokens_per_prompt");
    b.top_k = try parseU32Field(root, "top_k");
    b.ssd_budget_gb = try parseU64Field(root, "ssd_budget_gb");
    if (root.get("rope")) |r| b.rope = Rope.fromJson(r);
    const arr = switch (root.get("prompts") orelse return error.BadBaselineJson) {
        .array => |a| a,
        else => return error.BadBaselineJson,
    };
    var prompts: std.ArrayList(FixturePrompt) = .empty;
    errdefer {
        for (prompts.items) |p| {
            allocator.free(p.id);
            allocator.free(p.dir);
        }
        prompts.deinit(allocator);
    }
    for (arr.items) |item| {
        const obj = switch (item) {
            .object => |o| o,
            else => return error.BadBaselineJson,
        };
        const id = try dupStringField(allocator, obj, "id");
        errdefer allocator.free(id);
        const sub = try dupStringField(allocator, obj, "dir");
        errdefer allocator.free(sub);
        if (!isSafeRelativePath(sub)) return error.BadBaselineJson;
        try prompts.append(allocator, .{
            .id = id,
            .dir = sub,
            .prompt_tokens = try parseUsizeField(obj, "prompt_tokens"),
            .generated_tokens = try parseUsizeField(obj, "generated_tokens"),
            .strict_nll_mean = floatField(obj, "strict_nll_mean"),
            .strict_perplexity = floatField(obj, "strict_perplexity"),
            .entropy_mean = floatField(obj, "entropy_mean"),
        });
    }
    b.prompts = try prompts.toOwnedSlice(allocator);
    return b;
}

pub fn writeJsonString(w: *std.Io.Writer, s: []const u8) !void {
    try w.writeAll("\"");
    for (s) |c| switch (c) {
        '"' => try w.writeAll("\\\""),
        '\\' => try w.writeAll("\\\\"),
        '\n' => try w.writeAll("\\n"),
        '\r' => try w.writeAll("\\r"),
        '\t' => try w.writeAll("\\t"),
        else => {
            if (c < 0x20) {
                try w.print("\\u{x:0>4}", .{c});
            } else {
                try w.writeByte(c);
            }
        },
    };
    try w.writeAll("\"");
}

pub fn writeBaseline(
    allocator: std.mem.Allocator,
    io: std.Io,
    out_root: []const u8,
    meta: BaselineMeta,
    records: []const PromptRecord,
) !void {
    if (comptime unit_split.call_trunk_kld_extern) return trunk_kld_abi.callHashed("kld_fixture_writeBaseline", @TypeOf(writeBaselineImpl), .{ allocator, io, out_root, meta, records });
    return writeBaselineImpl(allocator, io, out_root, meta, records);
}

pub fn writeBaselineImpl(
    allocator: std.mem.Allocator,
    io: std.Io,
    out_root: []const u8,
    meta: BaselineMeta,
    records: []const PromptRecord,
) anyerror!void {
    _ = allocator;
    try io_util.makeDirPath(io, out_root);
    var dir = try std.Io.Dir.cwd().openDir(io, out_root, .{});
    defer dir.close(io);
    var f = try dir.createFile(io, "baseline.json", .{});
    defer f.close(io);
    var buf: [64 * 1024]u8 = undefined;
    var fw = f.writer(io, &buf);
    const w = &fw.interface;
    try w.writeAll("{\n  \"schema\": ");
    try writeJsonString(w, SCHEMA);
    try w.writeAll(",\n  \"tool\": ");
    try writeJsonString(w, TOOL);
    try w.writeAll(",\n  \"label\": ");
    try writeJsonString(w, meta.label);
    try w.writeAll(",\n  \"model\": ");
    try writeJsonString(w, meta.model);
    try w.writeAll(",\n  \"run\": ");
    try writeJsonString(w, meta.run);
    try w.writeAll(",\n  \"kv_cache_format\": ");
    try writeJsonString(w, meta.kv_cache_format);
    try w.writeAll(",\n  \"inference_profile\": ");
    try writeJsonString(w, meta.inference_profile);
    try w.print(",\n  \"ssd_budget_gb\": {d}", .{meta.ssd_budget_gb});
    try w.writeAll(",\n  \"prompt_set\": ");
    try writeJsonString(w, meta.prompt_set);
    try w.print(",\n  \"tokens_per_prompt\": {d}", .{meta.tokens_per_prompt});
    try w.print(",\n  \"top_k\": {d}", .{meta.top_k});
    try w.print(",\n  \"elapsed_secs\": {d}", .{meta.elapsed_secs});
    if (meta.rope) |r| {
        try w.writeAll(",\n  \"rope\": ");
        try r.writeJson(w);
    }
    try w.writeAll(",\n  \"prompts\": [\n");
    for (records, 0..) |r, i| {
        try w.writeAll("    {\"id\": ");
        try writeJsonString(w, r.id);
        try w.writeAll(", \"dir\": ");
        try writeJsonString(w, r.dir);
        try w.print(", \"prompt_tokens\": {d}, \"generated_tokens\": {d}, \"strict_nll_mean\": {d}, \"strict_perplexity\": {d}, \"entropy_mean\": {d}}}", .{
            r.prompt_tokens,
            r.generated_tokens,
            r.strict_nll_mean,
            r.strict_perplexity,
            r.entropy_mean,
        });
        if (i + 1 < records.len) try w.writeAll(",");
        try w.writeAll("\n");
    }
    try w.writeAll("  ]\n}\n");
    try w.flush();
}

pub fn readIdList(allocator: std.mem.Allocator, io: std.Io, path: []const u8) ![]u32 {
    const raw = std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(64 * 1024 * 1024)) catch return error.TokenListUnreadable;
    defer allocator.free(raw);
    var ids: std.ArrayList(u32) = .empty;
    errdefer ids.deinit(allocator);
    var parts = std.mem.splitScalar(u8, std.mem.trim(u8, raw, " \t\r\n"), ',');
    while (parts.next()) |part| {
        const t = std.mem.trim(u8, part, " \t\r\n");
        if (t.len == 0) continue;
        try ids.append(allocator, std.fmt.parseInt(u32, t, 10) catch return error.BadTokenList);
    }
    return ids.toOwnedSlice(allocator);
}

fn writeTextFile(io: std.Io, dir: std.Io.Dir, name: []const u8, body: []const u8) !void {
    var f = try dir.createFile(io, name, .{});
    defer f.close(io);
    var buf: [16 * 1024]u8 = undefined;
    var fw = f.writer(io, &buf);
    try fw.interface.writeAll(body);
    try fw.interface.flush();
}

fn writeIdListFile(io: std.Io, dir: std.Io.Dir, name: []const u8, ids: []const u32) !void {
    var f = try dir.createFile(io, name, .{});
    defer f.close(io);
    var buf: [16 * 1024]u8 = undefined;
    var fw = f.writer(io, &buf);
    try writeIdList(&fw.interface, ids);
    try fw.interface.flush();
}

/// The text of a fixture's `prompt_tokens.txt` / `generated_tokens.txt`: comma-separated decimal ids.
pub fn writeIdList(w: *std.Io.Writer, ids: []const u32) !void {
    for (ids, 0..) |id, i| {
        if (i > 0) try w.writeAll(",");
        try w.print("{d}", .{id});
    }
}

pub fn sanitizeDirName(allocator: std.mem.Allocator, id: []const u8) ![]u8 {
    const out = try allocator.alloc(u8, id.len);
    for (id, 0..) |c, i| {
        out[i] = switch (c) {
            'a'...'z', 'A'...'Z', '0'...'9', '-', '_' => c,
            else => '_',
        };
    }
    return out;
}

pub fn writeAllFd(fd: std.c.fd_t, bytes: []const u8) !void {
    var done: usize = 0;
    while (done < bytes.len) {
        const got = std.c.write(fd, bytes[done..].ptr, bytes.len - done);
        if (got < 0) {
            if (std.c._errno().* == @backingInt(std.c.E.INTR)) continue;
            return error.LogitsWriteFailed;
        }
        if (got == 0) return error.LogitsWriteFailed;
        done += @intCast(got);
    }
}

pub const PromptWriter = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    rel_dir: []u8,
    abs_dir: []u8,
    id: []u8,
    fd: std.c.fd_t,
    write_logits: bool = true,
    rows: usize = 0,
    vocab: usize = 0,
    nll_sum: f64 = 0,
    entropy_sum: f64 = 0,

    pub fn begin(
        allocator: std.mem.Allocator,
        io: std.Io,
        out_root: []const u8,
        index: usize,
        id: []const u8,
    ) !PromptWriter {
        return beginWithLogits(allocator, io, out_root, index, id, true);
    }

    pub fn beginWithLogits(
        allocator: std.mem.Allocator,
        io: std.Io,
        out_root: []const u8,
        index: usize,
        id: []const u8,
        write_logits: bool,
    ) !PromptWriter {
        const safe = try sanitizeDirName(allocator, id);
        defer allocator.free(safe);
        const rel_dir = try std.fmt.allocPrint(allocator, "prompts/{d:0>2}_{s}", .{ index, safe });
        errdefer allocator.free(rel_dir);
        const abs_dir = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ out_root, rel_dir });
        errdefer allocator.free(abs_dir);
        const own_id = try allocator.dupe(u8, id);
        errdefer allocator.free(own_id);
        try io_util.makeDirPath(io, abs_dir);
        var fd: std.c.fd_t = -1;
        if (write_logits) {
            const logits_path = try std.fmt.allocPrintSentinel(allocator, "{s}/logits.f32", .{abs_dir}, 0);
            defer allocator.free(logits_path);
            fd = std.c.open(logits_path.ptr, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o644));
            if (fd < 0) return error.LogitsCreateFailed;
        }
        return .{
            .allocator = allocator,
            .io = io,
            .rel_dir = rel_dir,
            .abs_dir = abs_dir,
            .id = own_id,
            .fd = fd,
            .write_logits = write_logits,
        };
    }

    pub fn appendRow(self: *PromptWriter, row: []const f32, chosen: u32) !void {
        if (self.rows == 0) {
            self.vocab = row.len;
        } else if (row.len != self.vocab) {
            return error.LogitsRowWidthChanged;
        }
        if (chosen >= row.len) return error.ChosenTokenOutOfRange;
        if (self.write_logits) {
            try writeAllFd(self.fd, std.mem.sliceAsBytes(row));
        }
        const st = rowNllAndEntropy(row, chosen);
        self.nll_sum += st.nll;
        self.entropy_sum += st.entropy;
        self.rows += 1;
    }

    pub fn finish(
        self: *PromptWriter,
        prompt_text: []const u8,
        rendered: []const u8,
        prompt_ids: []const u32,
        generated_ids: []const u32,
    ) !PromptRecord {
        if (self.fd >= 0) {
            _ = std.c.close(self.fd);
            self.fd = -1;
        }
        var dir = try std.Io.Dir.cwd().openDir(self.io, self.abs_dir, .{});
        defer dir.close(self.io);
        try writeTextFile(self.io, dir, "id.txt", self.id);
        try writeTextFile(self.io, dir, "prompt.txt", prompt_text);
        try writeTextFile(self.io, dir, "rendered_prompt.txt", rendered);
        try writeIdListFile(self.io, dir, "prompt_tokens.txt", prompt_ids);
        try writeIdListFile(self.io, dir, "generated_tokens.txt", generated_ids);
        const mean = if (self.rows == 0) 0 else self.nll_sum / @as(f64, @floatFromInt(self.rows));
        const mean_ent = if (self.rows == 0) 0 else self.entropy_sum / @as(f64, @floatFromInt(self.rows));
        const id = try self.allocator.dupe(u8, self.id);
        errdefer self.allocator.free(id);
        const rel = try self.allocator.dupe(u8, self.rel_dir);
        return .{
            .id = id,
            .dir = rel,
            .prompt_tokens = prompt_ids.len,
            .generated_tokens = generated_ids.len,
            .strict_nll_mean = mean,
            .strict_perplexity = @exp(mean),
            .entropy_mean = mean_ent,
        };
    }

    pub fn deinit(self: *PromptWriter) void {
        if (self.fd >= 0) {
            _ = std.c.close(self.fd);
            self.fd = -1;
        }
        self.allocator.free(self.rel_dir);
        self.allocator.free(self.abs_dir);
        self.allocator.free(self.id);
    }
};

pub fn firstEosPosition(generated: []const u32, eos: []const u32) ?usize {
    for (generated, 0..) |t, i| {
        for (eos) |e| if (t == e) return i;
    }
    return null;
}

/// A prompt's `prompt_tokens.txt` and `generated_tokens.txt`, both non-empty.
pub const PromptTokens = struct {
    prompt: []u32,
    generated: []u32,

    pub fn deinit(self: PromptTokens, allocator: std.mem.Allocator) void {
        allocator.free(self.prompt);
        allocator.free(self.generated);
    }
};

pub fn readPromptTokens(allocator: std.mem.Allocator, io: std.Io, fixture: []const u8, prompt_dir: []const u8) !PromptTokens {
    if (!isSafeRelativePath(prompt_dir)) return error.BadBaselineJson;
    const prompt_path = try std.fmt.allocPrint(allocator, "{s}/{s}/prompt_tokens.txt", .{ fixture, prompt_dir });
    defer allocator.free(prompt_path);
    const prompt = try readIdList(allocator, io, prompt_path);
    errdefer allocator.free(prompt);
    const gen_path = try std.fmt.allocPrint(allocator, "{s}/{s}/generated_tokens.txt", .{ fixture, prompt_dir });
    defer allocator.free(gen_path);
    const generated = try readIdList(allocator, io, gen_path);
    errdefer allocator.free(generated);
    if (prompt.len == 0 or generated.len == 0) return error.EmptyFixturePrompt;
    return .{ .prompt = prompt, .generated = generated };
}

/// The positions a prompt is scored over up to its first EOS, inclusive; no EOS scores the whole span.
pub fn positionsToEos(generated: []const u32, eos: []const u32) usize {
    return if (firstEosPosition(generated, eos)) |e| e + 1 else generated.len;
}

/// A prompt's `logits.f32`: one full-vocabulary f32 row per generated token, read by position.
pub const TeacherLogits = struct {
    fd: std.c.fd_t,
    vocab: usize,

    /// The vocabulary is the file size over `rows` rows of f32.
    pub fn open(allocator: std.mem.Allocator, fixture: []const u8, prompt_dir: []const u8, rows: usize) !TeacherLogits {
        if (!isSafeRelativePath(prompt_dir)) return error.BadBaselineJson;
        const path = try std.fmt.allocPrintSentinel(allocator, "{s}/{s}/logits.f32", .{ fixture, prompt_dir }, 0);
        defer allocator.free(path);
        const fd = std.c.open(path.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
        if (fd < 0) return error.TeacherLogitsMissing;
        errdefer _ = std.c.close(fd);
        var st: std.c.Stat = undefined;
        if (std.c.fstat(fd, &st) != 0 or st.size < 0) return error.TeacherLogitsStatFailed;
        const size: u64 = @intCast(st.size);
        const row_bytes = rows * @sizeOf(f32);
        if (row_bytes == 0 or size % row_bytes != 0) return error.TeacherLogitsSizeMismatch;
        return .{ .fd = fd, .vocab = @intCast(size / row_bytes) };
    }

    pub fn close(self: TeacherLogits) void {
        _ = std.c.close(self.fd);
    }

    pub fn readRow(self: TeacherLogits, position: usize, dst: []f32) !void {
        std.debug.assert(dst.len == self.vocab);
        const bytes = std.mem.sliceAsBytes(dst);
        try io_util.readExact(self.fd, bytes, position * self.vocab * @sizeOf(f32));
    }
};

test "kld fixture: scoreRow on identical logits is zero divergence and the plain NLL" {
    const logits = [_]f32{ 0.5, -1.0, 2.0, 0.0, 3.5, -2.5, 1.0, 0.25 };
    const s = try scoreRow(&logits, &logits, 4);
    try testing.expectApproxEqAbs(@as(f64, 0), s.kld, 1e-12);
    try testing.expectApproxEqAbs(@as(f64, 1), s.cosine_similarity, 1e-12);
    try testing.expectApproxEqAbs(@as(f64, 0), s.cosine_loss, 1e-12);
    try testing.expect(s.top1);
    var sum: f64 = 0;
    for (logits) |v| sum += @exp(@as(f64, v) - 3.5);
    try testing.expectApproxEqAbs(@log(sum), s.nll, 1e-12);
}

test "kld fixture: scoreRow reports raw-logit cosine for identical, orthogonal, opposite, and scaling rows" {
    const teacher = [_]f32{ 3.0, 4.0 };
    const identical = [_]f32{ 3.0, 4.0 };
    const scaled = [_]f32{ 30.0, 40.0 };
    const orthogonal = [_]f32{ 4.0, -3.0 };
    const opposite = [_]f32{ -3.0, -4.0 };

    const same = try scoreRow(&teacher, &identical, 0);
    try testing.expectApproxEqAbs(@as(f64, 1), same.cosine_similarity, 1e-12);
    try testing.expectApproxEqAbs(@as(f64, 0), same.cosine_loss, 1e-12);

    const scale = try scoreRow(&teacher, &scaled, 0);
    try testing.expectApproxEqAbs(@as(f64, 1), scale.cosine_similarity, 1e-12);
    try testing.expectApproxEqAbs(@as(f64, 0), scale.cosine_loss, 1e-12);

    const right_angle = try scoreRow(&teacher, &orthogonal, 0);
    try testing.expectApproxEqAbs(@as(f64, 0), right_angle.cosine_similarity, 1e-12);
    try testing.expectApproxEqAbs(@as(f64, 1), right_angle.cosine_loss, 1e-12);

    const reverse = try scoreRow(&teacher, &opposite, 0);
    try testing.expectApproxEqAbs(@as(f64, -1), reverse.cosine_similarity, 1e-12);
    try testing.expectApproxEqAbs(@as(f64, 2), reverse.cosine_loss, 1e-12);
}

/// The scalar argmax `argmaxOf` must reproduce.
fn argmaxOfScalar(row: []const f32) u32 {
    var best: usize = 0;
    var best_v = -std.math.inf(f64);
    for (row, 0..) |v, i| {
        if (v > best_v) {
            best_v = v;
            best = i;
        }
    }
    return @intCast(best);
}

test "kld fixture: argmaxOf's 8-lane scan matches the scalar over edge lengths, ties and NaN rows" {
    const a = testing.allocator;
    const lens = [_]usize{ 0, 1, 2, 3, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 127 };
    var prng = std.Random.DefaultPrng.init(0x4a2c_1f09);
    const rnd = prng.random();
    for (lens) |n| {
        const row = try a.alloc(f32, n);
        defer a.free(row);
        for (0..6) |kind| {
            for (row) |*x| {
                x.* = switch (kind) {
                    0 => rnd.floatNorm(f32) * 2.5,
                    1 => 1.25, // every lane ties: index 0 must win
                    2 => -1.0,
                    3 => std.math.nan(f32), // a NaN row keeps index 0
                    4 => @floatFromInt(rnd.intRangeAtMost(i32, -2, 2)),
                    else => rnd.floatNorm(f32) * 0.001,
                };
            }
            if (kind == 2 and n > 0) row[n - 1] = 7.5;
            if (kind == 3 and n > 2) row[2] = 1.0;
            try testing.expectEqual(argmaxOfScalar(row), argmaxOf(row));
        }
    }
}

test "kld fixture: rowMax's 8-lane scan matches the scalar and never lets a NaN lane win" {
    const a = testing.allocator;
    const lens = [_]usize{ 0, 1, 2, 3, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 127 };
    for (lens) |n| {
        const row = try a.alloc(f32, n);
        defer a.free(row);
        for (0..5) |kind| {
            for (row, 0..) |*x, i| {
                x.* = switch (kind) {
                    0 => @floatFromInt(@as(i32, @intCast(i)) - 3),
                    1 => std.math.nan(f32),
                    2 => -std.math.inf(f32),
                    3 => if (i % 2 == 0) 1.5 else -2.5,
                    else => 0.0,
                };
            }
            var want: f64 = -std.math.inf(f64);
            for (row) |v| {
                if (v > want) want = v;
            }
            try testing.expectEqual(want, rowMax(row));
        }
    }
}

test "kld fixture: dotAndNorms is within a few ULP of the scalar accumulators over edge lengths" {
    const a = testing.allocator;
    const lens = [_]usize{ 0, 1, 2, 3, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 127, 1024 };
    var prng = std.Random.DefaultPrng.init(0x9d31_7c02);
    const rnd = prng.random();
    for (lens) |n| {
        const teacher = try a.alloc(f32, n);
        defer a.free(teacher);
        const model = try a.alloc(f32, n);
        defer a.free(model);
        for (0..4) |kind| {
            for (teacher, model) |*tv, *mv| {
                tv.* = switch (kind) {
                    0 => rnd.floatNorm(f32) * 2.5,
                    1 => @floatFromInt(rnd.intRangeAtMost(i32, -3, 3)),
                    2 => 1.25,
                    else => rnd.floatNorm(f32) * 0.001,
                };
                mv.* = switch (kind) {
                    0 => rnd.floatNorm(f32) * 2.5,
                    1 => @floatFromInt(rnd.intRangeAtMost(i32, -3, 3)),
                    2 => -1.0,
                    else => rnd.floatNorm(f32) * 0.001,
                };
            }
            var want = DotNorms{ .dot = 0, .teacher_norm_sq = 0, .candidate_norm_sq = 0 };
            for (teacher, model) |tv, mv| {
                const t: f64 = @floatCast(tv);
                const c: f64 = @floatCast(mv);
                want.dot += t * c;
                want.teacher_norm_sq += t * t;
                want.candidate_norm_sq += c * c;
            }
            const got = dotAndNorms(teacher, model);
            // Reassociation only: a few ULP, never a different sign or finiteness class.
            for ([_]struct { a: f64, b: f64 }{
                .{ .a = want.dot, .b = got.dot },
                .{ .a = want.teacher_norm_sq, .b = got.teacher_norm_sq },
                .{ .a = want.candidate_norm_sq, .b = got.candidate_norm_sq },
            }) |pair| {
                const scale = @max(@abs(pair.a), @abs(pair.b));
                if (scale == 0) {
                    try testing.expectEqual(pair.a, pair.b);
                } else {
                    try testing.expect(@abs(pair.a - pair.b) <= scale * 1e-13);
                }
            }
        }
    }
}

test "kld fixture: scoreRow rejects nonfinite and zero-norm cosine rows" {
    const valid = [_]f32{ 1.0, 2.0 };
    const zero = [_]f32{ 0.0, 0.0 };
    const nan_row = [_]f32{ std.math.nan(f32), 2.0 };
    const inf_row = [_]f32{ 1.0, std.math.inf(f32) };

    try expectError(error.NonFinite, scoreRow(&nan_row, &valid, 0));
    try expectError(error.NonFinite, scoreRow(&valid, &inf_row, 0));
    try expectError(error.ZeroNorm, scoreRow(&zero, &valid, 0));
    try expectError(error.ZeroNorm, scoreRow(&valid, &zero, 0));

    // Also catch non-finite values inside full 8-lane vector blocks and in the scalar tail.
    var t_long: [19]f32 = @splat(1.0);
    var m_long: [19]f32 = @splat(2.0);
    for ([_]usize{ 0, 4, 7, 8, 15, 16, 18 }) |pos| {
        for ([_]f32{ std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) }) |bad| {
            t_long[pos] = bad;
            try expectError(error.NonFinite, scoreRow(&t_long, &m_long, 0));
            t_long[pos] = 1.0;
            m_long[pos] = bad;
            try expectError(error.NonFinite, scoreRow(&t_long, &m_long, 0));
            m_long[pos] = 2.0;
        }
    }
}

test "kld fixture: fused scoreRow matches 3-pass refScore across edge lengths, ties and shifts" {
    const a = testing.allocator;
    const lens = [_]usize{ 1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 127, 256, 257, 264, 515, 1024 };
    var prng = std.Random.DefaultPrng.init(0x51a7_2b0f);
    const rnd = prng.random();
    for (lens) |n| {
        const teacher = try a.alloc(f32, n);
        defer a.free(teacher);
        const model = try a.alloc(f32, n);
        defer a.free(model);
        for (0..5) |kind| {
            for (teacher, model, 0..) |*tv, *mv, idx| {
                switch (kind) {
                    0 => {
                        tv.* = rnd.floatNorm(f32) * 3.0;
                        mv.* = tv.* + rnd.floatNorm(f32) * 0.25;
                    },
                    1 => {
                        tv.* = 1.5;
                        mv.* = 2.5; // all ties -> index 0 wins
                    },
                    2 => {
                        tv.* = if (idx == n - 1) 40.0 else -30.0;
                        mv.* = if (idx == 0) 35.0 else -25.0;
                    },
                    3 => {
                        tv.* = 90000.0 + rnd.floatNorm(f32) * 2.0;
                        mv.* = 90000.0 + rnd.floatNorm(f32) * 2.0;
                    },
                    else => {
                        const v = rnd.floatNorm(f32) * 4.0;
                        tv.* = v;
                        mv.* = v; // identical -> exact 0 KLD
                    },
                }
            }
            const tok: u32 = @intCast(n / 2);
            const got = try scoreRow(teacher, model, tok);
            const want = refScore(teacher, model, tok);
            // refScore adds +90000 into tlz/mlz before subtracting, losing ~2e-11 on kind==3.
            const tol_scale: f64 = if (kind == 3) 1e-9 else 1e-11;
            const kld_tol = tol_scale * @max(1.0, @abs(want.kld));
            const nll_tol = tol_scale * @max(1.0, @abs(want.nll));
            try testing.expectApproxEqAbs(want.kld, got.kld, kld_tol);
            try testing.expectApproxEqAbs(want.nll, got.nll, nll_tol);
            try testing.expectEqual(want.top1, got.top1);
            try testing.expectApproxEqAbs(want.cosine_similarity, got.cosine_similarity, 1e-12);
            try testing.expectApproxEqAbs(want.cosine_loss, got.cosine_loss, 1e-12);
            try testing.expectApproxEqAbs(want.teacher_top_mass, got.teacher_top_mass, 1e-12);
            if (kind == 4) try testing.expectEqual(@as(f64, 0.0), got.kld);
        }
    }
}

fn refScore(teacher: []const f32, model: []const f32, token: usize) RowScore {
    var tmax: f64 = -std.math.inf(f64);
    var mmax: f64 = -std.math.inf(f64);
    var mtop: usize = 0;
    var dot: f64 = 0;
    var teacher_norm_sq: f64 = 0;
    var model_norm_sq: f64 = 0;
    for (teacher, 0..) |v, i| {
        if (v > tmax) tmax = v;
        if (model[i] > mmax) {
            mmax = model[i];
            mtop = i;
        }
        const tv = @as(f64, v);
        const mv = @as(f64, model[i]);
        dot += tv * mv;
        teacher_norm_sq += tv * tv;
        model_norm_sq += mv * mv;
    }
    var tsum: f64 = 0;
    var msum: f64 = 0;
    for (teacher, 0..) |v, i| {
        tsum += @exp(@as(f64, v) - tmax);
        msum += @exp(@as(f64, model[i]) - mmax);
    }
    const tlz = tmax + @log(tsum);
    const mlz = mmax + @log(msum);
    var kld: f64 = 0;
    for (teacher, 0..) |v, i| {
        const lp = @as(f64, v) - tlz;
        const lq = @as(f64, model[i]) - mlz;
        kld += @exp(lp) * (lp - lq);
    }
    const cosine_similarity = dot / (@sqrt(teacher_norm_sq) * @sqrt(model_norm_sq));
    return .{
        .kld = kld,
        .nll = mlz - model[token],
        .top1 = mtop == token,
        .cosine_similarity = cosine_similarity,
        .cosine_loss = 1.0 - cosine_similarity,
        .teacher_top_mass = refTopMass(teacher, TOP_MASS_K),
    };
}

fn refTopMass(teacher: []const f32, k: usize) f64 {
    if (teacher.len <= k) return 1.0;
    const sorted = testing.allocator.dupe(f32, teacher) catch @panic("out of memory");
    defer testing.allocator.free(sorted);
    std.mem.sortUnstable(f32, sorted, {}, std.sort.desc(f32));
    const peak: f64 = sorted[0];
    var top: f64 = 0;
    var all: f64 = 0;
    for (sorted, 0..) |v, i| {
        const e = @exp(@as(f64, v) - peak);
        all += e;
        if (i < k) top += e;
    }
    return top / all;
}

test "kld fixture: scoreRow matches the closed form on two 8-vocab rows" {
    const teacher = [_]f32{ 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5 };
    const model = [_]f32{ 1.0, 0.5, -0.5, 2.0, 0.0, -1.0, 0.25, 3.0 };

    var msum: f64 = 0;
    for (model) |v| msum += @exp(@as(f64, v));
    const log_z = @log(msum);
    var mean_logit: f64 = 0;
    for (model) |v| mean_logit += @as(f64, v) / 8.0;
    const expected_kld = -@log(@as(f64, 8.0)) - mean_logit + log_z;
    const expected_nll = log_z - 2.0;

    const s = try scoreRow(&teacher, &model, 3);
    try testing.expectApproxEqAbs(expected_kld, s.kld, 1e-12);
    try testing.expectApproxEqAbs(expected_nll, s.nll, 1e-12);
    try testing.expect(!s.top1);
    const s7 = try scoreRow(&teacher, &model, 7);
    try testing.expect(s7.top1);
    try testing.expectApproxEqAbs(refScore(&teacher, &model, 7).kld, s7.kld, 1e-12);
}

test "kld fixture: scoreRow is log-sum-exp stable on large logits" {
    var teacher: [8]f32 = .{ 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5 };
    var model: [8]f32 = .{ 1.0, 0.5, -0.5, 2.0, 0.0, -1.0, 0.25, 3.0 };
    const base = try scoreRow(&teacher, &model, 3);
    for (&teacher) |*v| v.* += 90000.0;
    for (&model) |*v| v.* += 90000.0;
    const shifted = try scoreRow(&teacher, &model, 3);
    try testing.expect(std.math.isFinite(shifted.kld));
    try testing.expect(std.math.isFinite(shifted.nll));
    try testing.expectApproxEqAbs(base.kld, shifted.kld, 1e-9);
    try testing.expectApproxEqAbs(base.nll, shifted.nll, 1e-9);
}

const BUCKET_VOCAB = 512;

/// A teacher row whose softmax puts its mass on `hot` (peaked) or spreads it evenly (flat).
fn bucketRow(peaked: bool, hot: usize) [BUCKET_VOCAB]f32 {
    var row: [BUCKET_VOCAB]f32 = @splat(0.5);
    if (peaked) row[hot] = 14.0;
    return row;
}

/// The student's row for `teacher`: `bump` extra logit on index 0.
fn bucketStudent(teacher: [BUCKET_VOCAB]f32, bump: f32) [BUCKET_VOCAB]f32 {
    var row = teacher;
    row[0] += bump;
    return row;
}

test "kld fixture: a peaked teacher row is confident, a flat loss-masked row is uncertain" {
    const peaked = bucketRow(true, 3);
    const flat = bucketRow(false, 0);
    const peaked_score = try scoreRow(&peaked, &bucketStudent(peaked, 0.5), 3);
    const flat_score = try scoreRow(&flat, &bucketStudent(flat, 0.5), 3);
    try testing.expect(peaked_score.teacher_top_mass >= CONFIDENT_MASS);
    try testing.expect(flat_score.teacher_top_mass < CONFIDENT_MASS);
    try testing.expectApproxEqAbs(@as(f64, TOP_MASS_K) / BUCKET_VOCAB, flat_score.teacher_top_mass, 1e-12);

    var buckets: MassBuckets = .{};
    buckets.add(peaked_score);
    buckets.add(flat_score);
    try testing.expectEqual(@as(usize, 1), buckets.confident.positions);
    try testing.expectEqual(@as(usize, 1), buckets.uncertain.positions);
}

test "kld fixture: a row no wider than the top-k window holds all its mass" {
    const teacher = [_]f32{ 0.5, 0.25, -1.0, 2.0 };
    const s = try scoreRow(&teacher, &teacher, 3);
    try testing.expectEqual(@as(f64, 1.0), s.teacher_top_mass);
}

test "kld fixture: the confident bucket ranks two students by their confident rows whatever the masked rows do" {
    // A is the better student where the teacher is confident and the worse one on the noisy masked rows; B is the
    // reverse. The all-positions mean ranks B first, the confident bucket ranks A first.
    var a: MassBuckets = .{};
    var b: MassBuckets = .{};
    const peaked = bucketRow(true, 3);
    const flat = bucketRow(false, 0);
    for (0..6) |_| {
        a.add(try scoreRow(&peaked, &bucketStudent(peaked, 0.05), 3));
        b.add(try scoreRow(&peaked, &bucketStudent(peaked, 0.2), 3));
    }
    for (0..4) |_| {
        a.add(try scoreRow(&flat, &bucketStudent(flat, 6.0), 0));
        b.add(try scoreRow(&flat, &bucketStudent(flat, 1.0), 0));
    }
    try testing.expectEqual(@as(usize, 6), a.confident.positions);
    try testing.expectEqual(@as(usize, 4), a.uncertain.positions);
    try testing.expectEqual(@as(usize, 6), b.confident.positions);
    try testing.expectEqual(@as(usize, 4), b.uncertain.positions);

    const a_all = (a.confident.kld_sum + a.uncertain.kld_sum) / 10.0;
    const b_all = (b.confident.kld_sum + b.uncertain.kld_sum) / 10.0;
    try testing.expect(a_all > b_all);
    try testing.expect(a.confident.meanKld() < b.confident.meanKld());
    try testing.expect(a.uncertain.meanKld() > b.uncertain.meanKld());
    try testing.expect(a.uncertain.meanKld() > 10 * a.confident.meanKld());
}

test "kld fixture: worst_kld is the exact maximum row and each bucket keeps its own" {
    const peaked = bucketRow(true, 3);
    const flat = bucketRow(false, 0);
    var buckets: MassBuckets = .{};
    var want_all: f64 = 0;
    var want_confident: f64 = 0;
    var want_uncertain: f64 = 0;
    const bumps = [_]f32{ 0.1, 2.5, 0.4, 1.7 };
    for (bumps) |bump| {
        const c = try scoreRow(&peaked, &bucketStudent(peaked, bump), 3);
        const u = try scoreRow(&flat, &bucketStudent(flat, bump * 0.5), 0);
        buckets.add(c);
        buckets.add(u);
        want_confident = @max(want_confident, c.kld);
        want_uncertain = @max(want_uncertain, u.kld);
        want_all = @max(want_all, @max(c.kld, u.kld));
    }
    try testing.expectEqual(want_confident, buckets.confident.worst_kld);
    try testing.expectEqual(want_uncertain, buckets.uncertain.worst_kld);
    try testing.expectEqual(want_all, buckets.worstKld());
    try testing.expect(buckets.worstKld() > buckets.confident.meanKld());
}

test "kld fixture: a row exactly at the cutoff is confident, the next float down is not" {
    const at: RowScore = .{ .kld = 0, .nll = 0, .top1 = true, .cosine_similarity = 1, .cosine_loss = 0, .teacher_top_mass = CONFIDENT_MASS };
    var below = at;
    below.teacher_top_mass = std.math.nextAfter(f64, CONFIDENT_MASS, 0);
    var buckets: MassBuckets = .{};
    buckets.add(at);
    buckets.add(below);
    try testing.expectEqual(@as(usize, 1), buckets.confident.positions);
    try testing.expectEqual(@as(usize, 1), buckets.uncertain.positions);
}

test "kld fixture: worst_kld of negative-noise rows is their maximum, not the empty zero" {
    const teacher = [_]f32{ 0, -51 };
    const model = [_]f32{ 0, -50 };
    const s = try scoreRow(&teacher, &model, 0);
    var buckets: MassBuckets = .{};
    buckets.add(s);
    try testing.expectEqual(s.kld, buckets.worstKld());
    try testing.expectEqual(s.kld, buckets.confident.worst_kld);
}

test "kld fixture: an empty bucket reads zero, never NaN" {
    const peaked = bucketRow(true, 3);
    var buckets: MassBuckets = .{};
    buckets.add(try scoreRow(&peaked, &peaked, 3));
    try testing.expectEqual(@as(usize, 0), buckets.uncertain.positions);
    try testing.expectEqual(@as(f64, 0), buckets.uncertain.meanKld());
    try testing.expectEqual(@as(f64, 0), buckets.uncertain.meanTop1());
    try testing.expectEqual(@as(f64, 0), buckets.uncertain.meanNll());
    try testing.expectEqual(@as(f64, 1), buckets.confident.meanTop1());
    try testing.expectEqual(@as(f64, 0), MassBuckets.worstKld(.{}));
}

test "kld fixture: a captured fixture round-trips through the reader byte for byte" {
    const allocator = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [512]u8 = undefined;
    const root_len = try tmp.dir.realPath(io, &path_buf);
    const out_root = path_buf[0..root_len];

    const ids = [_][]const u32{ &.{ 5, 6, 7 }, &.{ 1, 2 } };
    const gen = [_][]const u32{ &.{ 0, 3, 6 }, &.{ 7, 1, 2 } };
    const texts = [_][]const u8{ "first prompt", "second prompt" };
    const rendered = [_][]const u8{ "<|im_start|>user\nfirst prompt<|im_end|>\n", "<|im_start|>user\nsecond prompt<|im_end|>\n" };
    var rows_written: [2][3][8]f32 = undefined;

    var records: [2]PromptRecord = undefined;
    for (0..2) |p| {
        var w = try PromptWriter.begin(allocator, io, out_root, p, if (p == 0) "alpha" else "beta");
        defer w.deinit();
        for (0..3) |r| {
            var row: [8]f32 = undefined;
            for (&row, 0..) |*v, i| v.* = @as(f32, @floatFromInt(p * 100 + r * 10 + i)) * 0.125;
            row[gen[p][r]] = 9.0;
            rows_written[p][r] = row;
            try w.appendRow(&row, gen[p][r]);
        }
        records[p] = try w.finish(texts[p], rendered[p], ids[p], gen[p]);
    }
    defer for (&records) |*r| r.deinit(allocator);

    try writeBaseline(allocator, io, out_root, .{
        .label = "round-trip",
        .model = "/models/fake",
        .run = "round-trip",
        .kv_cache_format = "bf16",
        .inference_profile = "greedy",
        .prompt_set = "unit-test",
        .ssd_budget_gb = 0,
        .tokens_per_prompt = 3,
        .top_k = 10,
        .elapsed_secs = 1.5,
    }, &records);

    var base = try readBaseline(allocator, io, out_root);
    defer base.deinit();
    try testing.expectEqualStrings(SCHEMA, base.schema);
    try testing.expectEqualStrings(TOOL, base.tool);
    try testing.expectEqualStrings("round-trip", base.label);
    try testing.expectEqualStrings("bf16", base.kv_cache_format);
    try testing.expectEqualStrings("greedy", base.inference_profile);
    try testing.expectEqual(@as(u32, 3), base.tokens_per_prompt);
    try testing.expectEqual(@as(usize, 2), base.prompts.len);
    try testing.expectEqualStrings("alpha", base.prompts[0].id);
    try testing.expectEqualStrings("prompts/00_alpha", base.prompts[0].dir);
    try testing.expectEqualStrings("prompts/01_beta", base.prompts[1].dir);
    try testing.expectEqual(@as(usize, 3), base.prompts[0].prompt_tokens);
    try testing.expectEqual(@as(usize, 3), base.prompts[0].generated_tokens);
    try testing.expectEqual(@as(usize, 2), base.prompts[1].prompt_tokens);
    try testing.expectApproxEqAbs(records[0].strict_nll_mean, base.prompts[0].strict_nll_mean, 1e-9);
    try testing.expectApproxEqAbs(records[0].strict_perplexity, base.prompts[0].strict_perplexity, 1e-9);

    for (0..2) |p| {
        const dir_path = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ out_root, base.prompts[p].dir });
        defer allocator.free(dir_path);
        const tok_path = try std.fmt.allocPrint(allocator, "{s}/prompt_tokens.txt", .{dir_path});
        defer allocator.free(tok_path);
        const got_prompt = try readIdList(allocator, io, tok_path);
        defer allocator.free(got_prompt);
        try testing.expectEqualSlices(u32, ids[p], got_prompt);

        const gen_path = try std.fmt.allocPrint(allocator, "{s}/generated_tokens.txt", .{dir_path});
        defer allocator.free(gen_path);
        const got_gen = try readIdList(allocator, io, gen_path);
        defer allocator.free(got_gen);
        try testing.expectEqualSlices(u32, gen[p], got_gen);

        const text_path = try std.fmt.allocPrint(allocator, "{s}/prompt.txt", .{dir_path});
        defer allocator.free(text_path);
        const got_text = try std.Io.Dir.cwd().readFileAlloc(io, text_path, allocator, .limited(1 << 16));
        defer allocator.free(got_text);
        try testing.expectEqualStrings(texts[p], got_text);

        const rend_path = try std.fmt.allocPrint(allocator, "{s}/rendered_prompt.txt", .{dir_path});
        defer allocator.free(rend_path);
        const got_rend = try std.Io.Dir.cwd().readFileAlloc(io, rend_path, allocator, .limited(1 << 16));
        defer allocator.free(got_rend);
        try testing.expectEqualStrings(rendered[p], got_rend);

        const id_path = try std.fmt.allocPrint(allocator, "{s}/id.txt", .{dir_path});
        defer allocator.free(id_path);
        const got_id = try std.Io.Dir.cwd().readFileAlloc(io, id_path, allocator, .limited(1 << 16));
        defer allocator.free(got_id);
        try testing.expectEqualStrings(base.prompts[p].id, got_id);

        const logits_path = try std.fmt.allocPrint(allocator, "{s}/logits.f32", .{dir_path});
        defer allocator.free(logits_path);
        const got_logits = try std.Io.Dir.cwd().readFileAlloc(io, logits_path, allocator, .limited(1 << 20));
        defer allocator.free(got_logits);
        try testing.expectEqual(@as(usize, 3 * 8 * 4), got_logits.len);
        try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&rows_written[p]), got_logits);

        var nll: f64 = 0;
        for (0..3) |r| nll += refScore(&rows_written[p][r], &rows_written[p][r], gen[p][r]).nll;
        try testing.expectApproxEqAbs(nll / 3.0, records[p].strict_nll_mean, 1e-9);
        try testing.expectApproxEqAbs(@exp(nll / 3.0), records[p].strict_perplexity, 1e-9);
    }
}

test "kld fixture: prompt sources parse from a fixture dir, a text dir and a jsonl file" {
    const allocator = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [512]u8 = undefined;
    const root_len = try tmp.dir.realPath(io, &path_buf);
    const root = path_buf[0..root_len];

    try tmp.dir.createDirPath(io, "texts");
    {
        var d = try tmp.dir.openDir(io, "texts", .{});
        defer d.close(io);
        const names = [_][]const u8{ "b_second.txt", "a_first.txt", "skipme.md" };
        const bodies = [_][]const u8{ "second body", "first body", "not a prompt" };
        for (names, bodies) |n, b| {
            var f = try d.createFile(io, n, .{});
            defer f.close(io);
            var wb: [256]u8 = undefined;
            var w = f.writer(io, &wb);
            try w.interface.writeAll(b);
            try w.interface.flush();
        }
    }
    {
        var f = try tmp.dir.createFile(io, "prompts.jsonl", .{});
        defer f.close(io);
        var wb: [512]u8 = undefined;
        var w = f.writer(io, &wb);
        try w.interface.writeAll(
            \\{"id":"one","prompt":"prompt one"}
            \\
            \\{"id":"two","prompt":"prompt two"}
            \\{"id":"ids","prompt_ids":[3,1,2]}
        );
        try w.interface.flush();
    }

    const texts_dir = try std.fmt.allocPrint(allocator, "{s}/texts", .{root});
    defer allocator.free(texts_dir);
    try testing.expectEqual(SourceKind.text_dir, try classifySource(io, texts_dir));
    var from_dir = try loadPrompts(allocator, io, texts_dir, 0);
    defer from_dir.deinit();
    try testing.expectEqual(@as(usize, 2), from_dir.items.len);
    try testing.expectEqualStrings("a_first", from_dir.items[0].id);
    try testing.expectEqualStrings("first body", from_dir.items[0].text);
    try testing.expectEqualStrings("b_second", from_dir.items[1].id);

    const jsonl = try std.fmt.allocPrint(allocator, "{s}/prompts.jsonl", .{root});
    defer allocator.free(jsonl);
    try testing.expectEqual(SourceKind.jsonl, try classifySource(io, jsonl));
    var from_jsonl = try loadPrompts(allocator, io, jsonl, 0);
    defer from_jsonl.deinit();
    try testing.expectEqual(@as(usize, 3), from_jsonl.items.len);
    try testing.expectEqualStrings("one", from_jsonl.items[0].id);
    try testing.expectEqualStrings("prompt two", from_jsonl.items[1].text);
    try testing.expect(from_jsonl.items[1].ids == null);
    // Token ids are taken as given: no template, no tokenizer.
    try testing.expectEqualSlices(u32, &.{ 3, 1, 2 }, from_jsonl.items[2].ids.?);
    try testing.expectEqualStrings("", from_jsonl.items[2].text);

    var limited = try loadPrompts(allocator, io, jsonl, 1);
    defer limited.deinit();
    try testing.expectEqual(@as(usize, 1), limited.items.len);
}

test "kld fixture: a prompt directory is named by index and id" {
    const allocator = testing.allocator;
    const plain = try sanitizeDirName(allocator, "wikitext2-test-00-robert-boulter");
    defer allocator.free(plain);
    try testing.expectEqualStrings("wikitext2-test-00-robert-boulter", plain);
    const messy = try sanitizeDirName(allocator, "a b/c.d:e");
    defer allocator.free(messy);
    try testing.expectEqualStrings("a_b_c_d_e", messy);
}

test "kld fixture: the first EOS position bounds the scored span, and no EOS means the whole span" {
    const eos = [_]u32{ 248044, 248046 };
    try std.testing.expectEqual(@as(?usize, 2), firstEosPosition(&[_]u32{ 5, 6, 248046, 7 }, &eos));
    try std.testing.expectEqual(@as(?usize, 0), firstEosPosition(&[_]u32{ 248044, 1 }, &eos));
    try std.testing.expectEqual(@as(?usize, null), firstEosPosition(&[_]u32{ 1, 2, 3 }, &eos));
    try std.testing.expectEqual(@as(?usize, null), firstEosPosition(&[_]u32{}, &eos));
}

test "kld fixture: standard4 bundled texts identifiers and limits" {
    const a = testing.allocator;
    var full = try loadPrompts(a, testing.io, "standard4", 0);
    defer full.deinit();
    try testing.expectEqual(@as(usize, 4), full.items.len);
    const ids = [_][]const u8{ "code-python-topological-sort", "code-zig-byte-reader", "prose-water-cycle", "prose-navigation" };
    const digests = [_][]const u8{ "524e3d4590d0935d3a8e40f29bb75f502eba2f39eca0684d3de36a04ddf6fd30", "af2dc27bd24d4643ecaf0fd849ade54d56a8eb42c6434fcd61b47db2cd8e1d35", "a54cbe6b15eb667b5d87cfff019d5430dd84239d119a9cbf2dfac79d09efe00e", "882dd467214d1b696fa5ac04dd1277a3bb7720d2c88ce7e6a278008696adaf09" };
    for (full.items, ids, digests) |prompt, id, digest| {
        try testing.expectEqualStrings(id, prompt.id);
        try testing.expect(prompt.ids == null);
        var hash: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(prompt.text, &hash, .{});
        try testing.expectEqualStrings(digest, &std.fmt.bytesToHex(hash, .lower));
    }
    var limited = try loadPrompts(a, testing.io, "standard4", 2);
    defer limited.deinit();
    try testing.expectEqual(@as(usize, 2), limited.items.len);
    for (limited.items, full.items[0..2]) |actual, expected| {
        try testing.expectEqualStrings(expected.id, actual.id);
        try testing.expectEqualStrings(expected.text, actual.text);
    }
    var above = try loadPrompts(a, testing.io, "standard4", 5);
    defer above.deinit();
    try testing.expectEqual(@as(usize, 4), above.items.len);
}

test "kld fixture: a jsonl line may force its continuation, and only after prompt_ids" {
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try writeTextFile(io, tmp.dir, "ok.jsonl", "{\"id\":\"t\",\"prompt_ids\":[1,2,3],\"continuation_ids\":[4,5]}\n");
    try writeTextFile(io, tmp.dir, "bad.jsonl", "{\"id\":\"t\",\"prompt\":\"x\",\"continuation_ids\":[4,5]}\n");
    var path_buf: [512]u8 = undefined;
    const root = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
    const ok_path = try std.fmt.allocPrint(a, "{s}/ok.jsonl", .{root});
    defer a.free(ok_path);
    var list = try loadPrompts(a, io, ok_path, 0);
    defer list.deinit();
    try testing.expectEqualSlices(u32, &.{ 4, 5 }, list.items[0].force.?);
    const bad_path = try std.fmt.allocPrint(a, "{s}/bad.jsonl", .{root});
    defer a.free(bad_path);
    try expectError(error.BadPromptJsonl, loadPrompts(a, io, bad_path, 0));
}

test "kld fixture: pickToken scores the forced token and falls back to the argmax" {
    const row = [_]f32{ 0.1, 2.0, 0.3 };
    try testing.expectEqual(@as(u32, 1), pickToken(null, 0, &row));
    try testing.expectEqual(@as(u32, 2), pickToken(&.{ 2, 0 }, 0, &row));
    try testing.expectEqual(@as(u32, 0), pickToken(&.{ 2, 0 }, 1, &row));
}

/// The 60x64 teacher fixture under the models root, or null when it is absent.
pub fn teacherFixture(buf: []u8, io: std.Io, pack: ?[]const u8) ?[]const u8 {
    const path = @import("test_models.zig").packPath(buf, pack orelse return null) catch return null;
    var dir = std.Io.Dir.openDirAbsolute(io, path, .{}) catch return null;
    defer dir.close(io);
    _ = dir.statFile(io, "baseline.json", .{}) catch return null;
    return path;
}

test "kld fixture: scoreRow on known rows is the hand-computed divergence, NLL and top-1" {
    const teacher = [_]f32{ @log(2.0), 0 };
    const model = [_]f32{ @log(3.0), 0 };
    const hit = try scoreRow(&teacher, &model, 0);
    try testing.expectApproxEqAbs(2.0 / 3.0 * @log(8.0 / 9.0) + 1.0 / 3.0 * @log(4.0 / 3.0), hit.kld, 1e-6);
    try testing.expectApproxEqAbs(@log(4.0 / 3.0), hit.nll, 1e-6);
    try testing.expect(hit.top1);
    try testing.expectApproxEqAbs(@as(f64, 1), hit.cosine_similarity, 1e-12);
    const miss = try scoreRow(&teacher, &model, 1);
    try testing.expectApproxEqAbs(@log(4.0), miss.nll, 1e-6);
    try testing.expect(!miss.top1);
    try expectError(error.KldShapeMismatch, scoreRow(&teacher, model[0..1], 0));
    try expectError(error.KldShapeMismatch, scoreRow(&teacher, &model, 2));
}

test "kld fixture: the first EOS cuts the scored span after the EOS token itself" {
    const eos = [_]u32{ 7, 9 };
    try testing.expectEqual(@as(usize, 3), positionsToEos(&.{ 1, 2, 9, 4, 5 }, &eos));
    try testing.expectEqual(@as(usize, 1), positionsToEos(&.{ 7, 2, 3 }, &eos));
    try testing.expectEqual(@as(usize, 4), positionsToEos(&.{ 1, 2, 3, 4 }, &eos));
}

test "kld fixture: a tiny fixture reads back through the sources, the token lists and the teacher rows" {
    const allocator = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [512]u8 = undefined;
    const root = path_buf[0..try tmp.dir.realPath(io, &path_buf)];

    const generated = [_]u32{ 2, 0, 1 };
    const rows = [3][4]f32{ .{ 0, 1, 5, 2 }, .{ 6, 1, 0, 2 }, .{ 1, 4, 0, 2 } };
    var writer = try PromptWriter.begin(allocator, io, root, 0, "tiny one");
    defer writer.deinit();
    for (rows, generated) |row, token| try writer.appendRow(&row, token);
    const record = try writer.finish("tiny prompt", "tiny prompt", &.{ 9, 8 }, &generated);
    defer record.deinit(allocator);
    try writeBaseline(allocator, io, root, .{
        .label = "tiny",
        .model = "none",
        .run = "tiny",
        .kv_cache_format = "bf16",
        .inference_profile = "greedy",
        .prompt_set = "tiny",
        .ssd_budget_gb = 0,
        .tokens_per_prompt = 3,
        .top_k = 1,
        .elapsed_secs = 0,
    }, &.{record});

    try testing.expectEqual(SourceKind.fixture, try classifySource(io, root));
    var base = try readBaseline(allocator, io, root);
    defer base.deinit();
    try testing.expectEqual(@as(usize, 1), base.prompts.len);
    try testing.expectEqualStrings("prompts/00_tiny_one", base.prompts[0].dir);

    const tokens = try readPromptTokens(allocator, io, root, base.prompts[0].dir);
    defer tokens.deinit(allocator);
    try testing.expectEqualSlices(u32, &.{ 9, 8 }, tokens.prompt);
    try testing.expectEqualSlices(u32, &generated, tokens.generated);

    const teacher = try TeacherLogits.open(allocator, root, base.prompts[0].dir, generated.len);
    defer teacher.close();
    try testing.expectEqual(@as(usize, 4), teacher.vocab);
    var row: [4]f32 = undefined;
    for (rows, 0..) |want, position| {
        try teacher.readRow(position, &row);
        try testing.expectEqualSlices(f32, &want, &row);
        const self_score = try scoreRow(&row, &row, generated[position]);
        try testing.expectEqual(argmaxOf(&row) == generated[position], self_score.top1);
    }
    try expectError(error.TeacherLogitsSizeMismatch, TeacherLogits.open(allocator, root, base.prompts[0].dir, 5));
    try expectError(error.TeacherLogitsMissing, TeacherLogits.open(allocator, root, "prompts/99_none", 3));
}

test "kld fixture: the RoPE a teacher ran under is stamped in baseline.json and read back; an older fixture reads as unstamped" {
    const allocator = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [512]u8 = undefined;
    const root = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
    const meta: BaselineMeta = .{ .label = "t", .model = "m", .run = "t", .kv_cache_format = "bf16", .inference_profile = "greedy", .prompt_set = "p", .ssd_budget_gb = 0, .tokens_per_prompt = 1, .top_k = 1, .elapsed_secs = 0 };

    try writeBaseline(allocator, io, root, meta, &.{});
    var plain = try readBaseline(allocator, io, root);
    defer plain.deinit();
    try testing.expectEqual(@as(?Rope, null), plain.rope);

    const yarn: Rope = .{ .yarn = true, .factor = 2, .original = 262144, .window = 524288, .source = .model_settings };
    var stamped = meta;
    stamped.rope = yarn;
    try writeBaseline(allocator, io, root, stamped, &.{});
    var base = try readBaseline(allocator, io, root);
    defer base.deinit();
    try testing.expectEqual(yarn, base.rope.?);

    var buf: [128]u8 = undefined;
    try testing.expectEqualStrings("yarn x2 over 262144, window 524288 [override: yarn_factor]", yarn.text(&buf));
    const native: Rope = .{ .yarn = false, .factor = 1, .original = 262144, .window = 262144 };
    try testing.expectEqualStrings("native, window 262144", native.text(&buf));
}

test "kld fixture: loadPrompts preserves non-empty prompt_ids from an ids-based fixture (M-72)" {
    const allocator = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = path_buf[0..try tmp.dir.realPath(io, &path_buf)];

    var w0 = try PromptWriter.begin(allocator, io, root, 0, "cat_code_00");
    defer w0.deinit();
    try w0.appendRow(&.{ 0.1, 2.0, -0.5, 0.0 }, 1);
    const r0 = try w0.finish("", "decoded code prompt", &.{ 101, 202, 303 }, &.{1});
    defer r0.deinit(allocator);

    var w1 = try PromptWriter.begin(allocator, io, root, 1, "text_prompt_01");
    defer w1.deinit();
    try w1.appendRow(&.{ 0.1, 2.0, -0.5, 0.0 }, 1);
    const r1 = try w1.finish("Write a poem.", "rendered poem", &.{ 7, 8 }, &.{1});
    defer r1.deinit(allocator);

    const meta: BaselineMeta = .{
        .label = "t",
        .model = "m",
        .run = "t",
        .kv_cache_format = "bf16",
        .inference_profile = "greedy",
        .prompt_set = "8cat",
        .ssd_budget_gb = 0,
        .tokens_per_prompt = 1,
        .top_k = 1,
        .elapsed_secs = 0,
    };
    try writeBaseline(allocator, io, root, meta, &.{ r0, r1 });

    var loaded = try loadPrompts(allocator, io, root, 0);
    defer loaded.deinit();
    try testing.expectEqual(@as(usize, 2), loaded.items.len);
    // ids-based fixture entry: prompt.txt is empty -> MUST preserve non-empty prompt_tokens.txt ids.
    try testing.expectEqualStrings("cat_code_00", loaded.items[0].id);
    try testing.expect(loaded.items[0].ids != null);
    try testing.expectEqualSlices(u32, &.{ 101, 202, 303 }, loaded.items[0].ids.?);
    // text-based fixture entry: keeps its text and leaves ids null so another tokenizer re-encodes text.
    try testing.expectEqualStrings("text_prompt_01", loaded.items[1].id);
    try testing.expectEqualStrings("Write a poem.", loaded.items[1].text);
    try testing.expect(loaded.items[1].ids == null);

    // An ids-based fixture with empty prompt.txt AND empty prompt_tokens.txt must fail explicitly.
    var bad_tmp = testing.tmpDir(.{});
    defer bad_tmp.cleanup();
    var bad_buf: [std.fs.max_path_bytes]u8 = undefined;
    const bad_root = bad_buf[0..try bad_tmp.dir.realPath(io, &bad_buf)];
    var wb = try PromptWriter.begin(allocator, io, bad_root, 0, "empty_both");
    defer wb.deinit();
    try wb.appendRow(&.{ 0.1, 2.0 }, 1);
    const rb = try wb.finish("", "", &.{}, &.{1});
    defer rb.deinit(allocator);
    try writeBaseline(allocator, io, bad_root, meta, &.{rb});
    try expectError(error.EmptyFixturePrompt, loadPrompts(allocator, io, bad_root, 0));
}

test "kld_fixture: rowNllAndEntropy matches exact Shannon entropy and beginWithLogits(false) omits logits.f32" {
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();

    // Uniform over 4 tokens: NLL = ln(4), H = ln(4).
    const uni = rowNllAndEntropy(&.{ 3.0, 3.0, 3.0, 3.0 }, 2);
    try testing.expectApproxEqAbs(@log(@as(f64, 4.0)), uni.nll, 1e-12);
    try testing.expectApproxEqAbs(@log(@as(f64, 4.0)), uni.entropy, 1e-12);

    // Non-uniform [0, -1]: p0 = 1/(1+e^-1), p1 = e^-1/(1+e^-1).
    const z = 1.0 + @exp(@as(f64, -1.0));
    const p0 = 1.0 / z;
    const p1 = @exp(@as(f64, -1.0)) / z;
    const expected_h = -(p0 * @log(p0) + p1 * @log(p1));
    const skewed = rowNllAndEntropy(&.{ 10.0, 9.0 }, 0);
    try testing.expectApproxEqAbs(-@log(p0), skewed.nll, 1e-12);
    try testing.expectApproxEqAbs(expected_h, skewed.entropy, 1e-12);

    // beginWithLogits(false) records exact NLL/PPL/entropy without creating logits.f32.
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = root_buf[0..try tmp.dir.realPath(io, &root_buf)];
    var pw = try PromptWriter.beginWithLogits(a, io, root, 0, "p0", false);
    defer pw.deinit();
    try pw.appendRow(&.{ 10.0, 9.0 }, 0);
    const rec = try pw.finish("hi", "hi", &.{1}, &.{0});
    defer rec.deinit(a);
    try testing.expectApproxEqAbs(-@log(p0), rec.strict_nll_mean, 1e-12);
    try testing.expectApproxEqAbs(expected_h, rec.entropy_mean, 1e-12);
    const logits_path = try std.fmt.allocPrint(a, "{s}/logits.f32", .{rec.dir});
    defer a.free(logits_path);
    try expectError(error.FileNotFound, tmp.dir.statFile(io, logits_path, .{}));
}

fn scoreRowScalarRef(teacher: []const f32, model: []const f32, token: u32) !RowScore {
    if (model.len != teacher.len or token >= teacher.len) return error.KldShapeMismatch;
    var teacher_max: f64 = -std.math.inf(f64);
    var candidate_max: f64 = -std.math.inf(f64);
    var candidate_top: usize = 0;
    var dot: f64 = 0;
    var teacher_norm_sq: f64 = 0;
    var candidate_norm_sq: f64 = 0;
    for (teacher, model, 0..) |tv, cv, i| {
        if (!std.math.isFinite(tv) or !std.math.isFinite(cv)) return error.NonFinite;
        const t64: f64 = tv;
        const c64: f64 = cv;
        if (t64 > teacher_max) teacher_max = t64;
        if (c64 > candidate_max) {
            candidate_max = c64;
            candidate_top = i;
        }
        dot += t64 * c64;
        teacher_norm_sq += t64 * t64;
        candidate_norm_sq += c64 * c64;
    }
    if (!std.math.isFinite(dot) or !std.math.isFinite(teacher_norm_sq) or !std.math.isFinite(candidate_norm_sq)) return error.NonFinite;
    if (teacher_norm_sq == 0 or candidate_norm_sq == 0) return error.ZeroNorm;
    const cosine_similarity = dot / (@sqrt(teacher_norm_sq) * @sqrt(candidate_norm_sq));
    var teacher_sum: f64 = 0;
    var candidate_sum: f64 = 0;
    var weighted_diff: f64 = 0;
    for (teacher, model) |tv, cv| {
        const dt = @as(f64, tv) - teacher_max;
        const dc = @as(f64, cv) - candidate_max;
        const et = @exp(dt);
        teacher_sum += et;
        candidate_sum += @exp(dc);
        weighted_diff = @mulAdd(f64, et, dt - dc, weighted_diff);
    }
    const teacher_log_sum = @log(teacher_sum);
    const candidate_log_sum = @log(candidate_sum);
    return .{
        .kld = weighted_diff / teacher_sum + (candidate_log_sum - teacher_log_sum),
        .nll = (candidate_max - @as(f64, model[token])) + candidate_log_sum,
        .top1 = candidate_top == token,
        .cosine_similarity = cosine_similarity,
        .cosine_loss = 1.0 - cosine_similarity,
        .teacher_top_mass = refTopMass(teacher, TOP_MASS_K),
    };
}

fn rowNllAndEntropyScalarRef(row: []const f32, chosen: u32) RowStats {
    var max: f64 = -std.math.inf(f64);
    for (row) |v| if (@as(f64, v) > max) {
        max = v;
    };
    var sum: f64 = 0;
    var weighted: f64 = 0;
    for (row) |v| {
        const u = @as(f64, v) - max;
        const e = @exp(u);
        sum += e;
        weighted += e * u;
    }
    const log_z = @log(sum);
    const ent = log_z - weighted / sum;
    return .{
        .nll = (max - @as(f64, row[chosen])) + log_z,
        .entropy = if (ent < 0 and ent > -1e-12) 0 else ent,
    };
}

test "kld_fixture: expNegF64x4, scoreRow, and rowNllAndEntropy match scalar across edge lengths and numeric boundaries" {
    const t = testing;
    const a = t.allocator;
    // 1. Direct ULP / relative-error sweep of expNegF64x4 across [-707.5, 0] and underflow <= -708.
    {
        const probes = [_]f64{
            0.0,         -0.0,   -1e-16, -1e-8,
            -0.34657359, -0.5,   -1.0,   -2.718281828,
            -10.0,       -37.0,  -100.0, -350.25,
            -700.0,      -707.5, -708.0, -1000.0,
        };
        var k: usize = 0;
        while (k < probes.len) : (k += 4) {
            const x: @Vector(4, f64) = probes[k..][0..4].*;
            const got = expNegF64x4(x);
            inline for (0..4) |lane| {
                const xv = probes[k + lane];
                if (xv <= -708.0) {
                    try t.expectEqual(@as(f64, 0.0), got[lane]);
                } else {
                    const want = @exp(xv);
                    const rel = @abs(got[lane] - want) / want;
                    try t.expect(rel <= 5e-16);
                }
            }
        }
        // Exact 1.0 at 0.0 and -0.0.
        const z = expNegF64x4(.{ 0.0, -0.0, -0.0, 0.0 });
        inline for (0..4) |lane| try t.expectEqual(@as(f64, 1.0), z[lane]);
    }
    // 2. Full length sweep (1..sub-vector, exact multiples, odd tails, realistic vocab width).
    const lens = [_]usize{ 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 127, 128, 129, 2051 };
    var prng = std.Random.DefaultPrng.init(0x9a4c_e217);
    const rnd = prng.random();
    for (lens) |n| {
        const teacher = try a.alloc(f32, n);
        defer a.free(teacher);
        const model = try a.alloc(f32, n);
        defer a.free(model);
        for (0..4) |kind| {
            for (teacher, model, 0..) |*tv, *mv, idx| {
                switch (kind) {
                    0 => {
                        tv.* = rnd.floatNorm(f32) * 5.0;
                        mv.* = tv.* + rnd.floatNorm(f32) * 0.25;
                    },
                    1 => {
                        // Huge dynamic range: forces underflow below -708 alongside near-max entries.
                        tv.* = if (idx == n - 1) 500.0 else -500.0 - @as(f32, @floatFromInt(idx % 7));
                        mv.* = if (idx == 0) 400.0 else -400.0;
                    },
                    2 => {
                        // All equal + signed zeros.
                        tv.* = if (idx % 2 == 0) 0.0 else -0.0;
                        mv.* = if (idx % 2 == 0) -0.0 else 0.0;
                    },
                    else => {
                        // Near -708 boundary relative to max.
                        tv.* = if (idx == 0) 1.0 else -706.5 - @as(f32, @floatFromInt(idx % 3)) * 0.5;
                        mv.* = if (idx == n - 1) 1.0 else -706.5 - @as(f32, @floatFromInt(idx % 3)) * 0.5;
                    },
                }
            }
            const tok: u32 = @intCast(n - 1);
            const want_stat = rowNllAndEntropyScalarRef(teacher, tok);
            const got_stat = rowNllAndEntropy(teacher, tok);
            try t.expectApproxEqAbs(want_stat.nll, got_stat.nll, 1e-12);
            try t.expectApproxEqAbs(want_stat.entropy, got_stat.entropy, 1e-12);

            if (kind != 2) {
                const want_score = try scoreRowScalarRef(teacher, model, tok);
                const got_score = try scoreRow(teacher, model, tok);
                try t.expectEqual(want_score.top1, got_score.top1);
                try t.expectApproxEqAbs(want_score.kld, got_score.kld, 1e-12);
                try t.expectApproxEqAbs(want_score.nll, got_score.nll, 1e-12);
                try t.expectApproxEqAbs(want_score.cosine_similarity, got_score.cosine_similarity, 1e-12);
                try t.expectApproxEqAbs(want_score.cosine_loss, got_score.cosine_loss, 1e-12);
                try t.expectApproxEqAbs(want_score.teacher_top_mass, got_score.teacher_top_mass, 1e-12);
            } else {
                try expectError(error.ZeroNorm, scoreRow(teacher, model, tok));
            }
        }
    }
    // 3. Adversarial non-finite rows in rowNllAndEntropy fall back cleanly without UB.
    const nan_row = [_]f32{ 1.0, 2.0, std.math.nan(f32), 0.5, -1.0, 0.0, 3.0, 1.5, 0.2 };
    const nan_got = rowNllAndEntropy(&nan_row, 0);
    try t.expect(std.math.isNan(nan_got.nll));
    try t.expect(std.math.isNan(nan_got.entropy));
    const inf_row = [_]f32{ 1.0, std.math.inf(f32), 2.0, 0.5, -1.0, 0.0, 3.0, 1.5 };
    const inf_got = rowNllAndEntropy(&inf_row, 1);
    try t.expect(std.math.isNan(inf_got.nll));
    const ninf_row = [_]f32{ -std.math.inf(f32), 1.0, 2.0, -std.math.inf(f32), 0.0, -1.0, 0.5, 1.5 };
    const ninf_want = rowNllAndEntropyScalarRef(&ninf_row, 2);
    const ninf_got = rowNllAndEntropy(&ninf_row, 2);
    try t.expectApproxEqAbs(ninf_want.nll, ninf_got.nll, 1e-12);
    try t.expect(std.math.isNan(ninf_want.entropy) and std.math.isNan(ninf_got.entropy));
    // scoreRow still rejects non-finite in any lane.
    try expectError(error.NonFinite, scoreRow(&nan_row, &nan_row, 0));
    try expectError(error.NonFinite, scoreRow(&inf_row, &inf_row, 0));
    try expectError(error.NonFinite, scoreRow(&ninf_row, &ninf_row, 0));
}

test "kld_fixture: readBaseline rejects overflowing ints/floats, round-trips maxInt(u64), and NLL is shift-invariant" {
    const t = testing;
    const io = t.io;

    // 1. V4-24: overflowing u32/u64/float fields return BadBaselineJson cleanly instead of panicking.
    const bad_jsons = [_][]const u8{
        "{\"tokens_per_prompt\":5000000000,\"top_k\":1,\"prompts\":[]}",
        "{\"tokens_per_prompt\":1,\"top_k\":5000000000,\"prompts\":[]}",
        "{\"tokens_per_prompt\":1e30,\"top_k\":1,\"prompts\":[]}",
        "{\"tokens_per_prompt\":1,\"top_k\":1,\"ssd_budget_gb\":18446744073709551616,\"prompts\":[]}",
        "{\"tokens_per_prompt\":-1,\"top_k\":1,\"prompts\":[]}",
        "{\"tokens_per_prompt\":1,\"top_k\":1,\"prompts\":[{\"id\":\"p\",\"dir\":\"d\",\"prompt_tokens\":1e30}]}",
    };
    for (bad_jsons) |body| {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        try tmp.dir.writeFile(io, .{ .sub_path = "baseline.json", .data = body });
        var path_buf: [std.fs.max_path_bytes]u8 = undefined;
        const dir = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
        try expectError(error.BadBaselineJson, readBaseline(t.allocator, io, dir));
    }

    // 1b. Sibling Rope.fromJson rejects overflowing original/window cleanly (returns null instead of panicking).
    {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        try tmp.dir.writeFile(io, .{
            .sub_path = "baseline.json",
            .data = "{\"tokens_per_prompt\":1,\"top_k\":1,\"rope\":{\"method\":\"native\",\"factor\":1,\"original\":5000000000,\"window\":1024,\"override\":\"none\"},\"prompts\":[]}",
        });
        var path_buf: [std.fs.max_path_bytes]u8 = undefined;
        const dir = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
        var base = try readBaseline(t.allocator, io, dir);
        defer base.deinit();
        try t.expectEqual(@as(?Rope, null), base.rope);
    }

    // 2. V4-32: maxInt(u64) round-trips through writeBaselineImpl -> readBaseline via .number_string.
    {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        var path_buf: [std.fs.max_path_bytes]u8 = undefined;
        const dir = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
        try writeBaseline(t.allocator, io, dir, .{
            .label = "t",
            .model = "m",
            .run = "r",
            .kv_cache_format = "bf16",
            .inference_profile = "greedy",
            .prompt_set = "p",
            .ssd_budget_gb = std.math.maxInt(u64),
            .tokens_per_prompt = 1,
            .top_k = 1,
            .elapsed_secs = 0,
        }, &.{});
        var base = try readBaseline(t.allocator, io, dir);
        defer base.deinit();
        try t.expectEqual(std.math.maxInt(u64), base.ssd_budget_gb);
    }

    // 3. V4-25: large constant logit shift (1e18) preserves exact NLL = ln(V) for both scoreRow and rowNllAndEntropy.
    {
        const shift: f32 = 1e18;
        const unif2 = [_]f32{ shift, shift };
        const s2 = try scoreRow(&unif2, &unif2, 0);
        try t.expectApproxEqRel(@log(@as(f64, 2.0)), s2.nll, 1e-12);
        const r2 = rowNllAndEntropy(&unif2, 0);
        try t.expectApproxEqRel(@log(@as(f64, 2.0)), r2.nll, 1e-12);

        const unif4 = [_]f32{ shift, shift, shift, shift };
        const s4 = try scoreRow(&unif4, &unif4, 3);
        try t.expectApproxEqRel(@log(@as(f64, 4.0)), s4.nll, 1e-12);
        const r4 = rowNllAndEntropy(&unif4, 3);
        try t.expectApproxEqRel(@log(@as(f64, 4.0)), r4.nll, 1e-12);
    }
}

test "kld_fixture: prompt dir rejects traversal and accepts safe relative paths" {
    const t = testing;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "fixture");
    try tmp.dir.createDirPath(io, "outside");
    try tmp.dir.writeFile(io, .{ .sub_path = "outside/prompt_tokens.txt", .data = "1,2" });
    try tmp.dir.writeFile(io, .{ .sub_path = "outside/generated_tokens.txt", .data = "3" });
    try tmp.dir.writeFile(io, .{ .sub_path = "outside/logits.f32", .data = std.mem.sliceAsBytes(&[_]f32{ 1.0, 2.0 }) });

    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
    const fixture_dir = try std.fmt.allocPrint(t.allocator, "{s}/fixture", .{root});
    defer t.allocator.free(fixture_dir);

    const bad_dirs = [_][]const u8{
        "",
        "../outside",
        "a/../../b",
        "/abs",
        "a\\b",
        "a\x00b",
        ".",
        "..",
        "a/./b",
        "a//b",
        "prompts/001/",
    };
    for (bad_dirs) |bad| {
        var json_buf: [256]u8 = undefined;
        var jw: std.Io.Writer = .fixed(&json_buf);
        try jw.writeAll("{\"prompts\":[{\"id\":\"x\",\"dir\":");
        try writeJsonString(&jw, bad);
        try jw.writeAll("}]}");
        try tmp.dir.writeFile(io, .{ .sub_path = "fixture/baseline.json", .data = jw.buffered() });
        try expectError(error.BadBaselineJson, readBaseline(t.allocator, io, fixture_dir));
        try expectError(error.BadBaselineJson, readPromptTokens(t.allocator, io, fixture_dir, bad));
        try expectError(error.BadBaselineJson, TeacherLogits.open(t.allocator, fixture_dir, bad, 1));
    }

    const good_dirs = [_][]const u8{ "prompts/001", "p0" };
    for (good_dirs) |good| {
        var json_buf: [256]u8 = undefined;
        var jw: std.Io.Writer = .fixed(&json_buf);
        try jw.writeAll("{\"prompts\":[{\"id\":\"x\",\"dir\":");
        try writeJsonString(&jw, good);
        try jw.writeAll("}]}");
        try tmp.dir.writeFile(io, .{ .sub_path = "fixture/baseline.json", .data = jw.buffered() });
        var base = try readBaseline(t.allocator, io, fixture_dir);
        defer base.deinit();
        try t.expectEqual(@as(usize, 1), base.prompts.len);
        try t.expectEqualStrings(good, base.prompts[0].dir);
    }
}
