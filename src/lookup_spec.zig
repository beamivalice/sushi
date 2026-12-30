//! Head-less lookup speculation: verify rounds whose drafts come only from tokens the engine has already seen
//! (the request's own prompt and output, and optionally past outputs when opted in), with no drafter head.
//! A round is `[t1, d1..dk]` read through the trunk in one verify; the longest agreeing prefix stays, so the
//! text matches serial decode regardless of drafts.
//!
//! Draft width is a cost decision:
//! - `q[src][bucket]` is the learned probability that the next copied token is accepted at agreement `bucket`.
//!   Expected accepted drafts for `k` drafts is `S(k) = sum_{t < k} prod_{u <= t} q(m + u)`.
//! - `ms[rows]` is the observed wall ms of a verify round of that width. A `k`-draft round verifies `k + 1` rows
//!   and pays `(1 + S(k)) / ms[k + 1]` tok/ms against plain's `1 / ms[1]`. The highest rate beating plain by
//!   `margin` wins; otherwise a plain 1-row round runs.
//!
//! Knobs (arch-neutral):
//! - `SUSHI_LOOKUP_SPEC=0`: disable head-less lookup speculation on width-exact `--no-mtp` loads (default on).
//! - `SUSHI_LOOKUP_WIDTH`: max verify rows per round (`2..16`, default `8`).
//! - `SUSHI_LOOKUP_GLOBAL_TOKENS`: cross-request output corpus size in tokens (default `0` = off; opt-in).
//! - `SUSHI_EV_ZMSC=0`: disable confidence-gated causal tail-clamping on streamed verify rounds (default on).

const std = @import("std");
const runtime_cells = @import("runtime_cells.zig");
const log = @import("log.zig");
const mtp_lookup = @import("mtp_lookup.zig");

const NGRAM: usize = mtp_lookup.NGRAM;

pub const env_on: [:0]const u8 = "SUSHI_LOOKUP_SPEC";
pub const env_width: [:0]const u8 = "SUSHI_LOOKUP_WIDTH";
pub const env_global_tokens: [:0]const u8 = "SUSHI_LOOKUP_GLOBAL_TOKENS";

/// Is lookup-only speculation enabled on width-exact `--no-mtp` loads? Default on (`SUSHI_LOOKUP_SPEC=0|off|false`
/// disables it). Read at config and model load, never per round.
pub fn requested() bool {
    if (sharedState().requested_override) |v| return v;
    const raw = std.c.getenv(env_on) orelse return true;
    const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
    return !std.mem.eql(u8, s, "0") and !std.ascii.eqlIgnoreCase(s, "off") and !std.ascii.eqlIgnoreCase(s, "false");
}

pub const Params = runtime_cells.LookupParams;

fn parseEnvNum(comptime T: type, raw_opt: ?[]const u8, default: T) T {
    const raw = raw_opt orelse return default;
    const s = std.mem.trim(u8, raw, " \t\r\n");
    return switch (@typeInfo(T)) {
        .float => blk: {
            const v = std.fmt.parseFloat(T, s) catch break :blk default;
            break :blk if (std.math.isFinite(v)) v else default;
        },
        else => std.fmt.parseInt(T, s, 10) catch default,
    };
}

fn envNum(comptime T: type, name: [:0]const u8, default: T) T {
    const raw = std.c.getenv(name) orelse return default;
    return parseEnvNum(T, std.mem.span(raw), default);
}

/// Thread-safe cached configuration knobs, initialized once under `sharedState().lock`.
pub fn params() Params {
    const st = sharedState();
    if (st.params_inited.load(.acquire)) return st.params_val;
    lockShared();
    defer st.lock.unlock();
    return paramsValLocked();
}

/// Widest verify supported by the cost tables (matches verify ring slack).
pub const max_rows: usize = 16;

/// Agreement length buckets (`2` and `3` serve consensus-gated 2-gram/3-gram hits; `4..64+` suffix matches).
const edges = [_]u32{ 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16, 20, 24, 32, 48, 64 };
const NB = edges.len;

fn bucketOf(m: u32) usize {
    var b: usize = 0;
    for (edges, 0..) |e, i| {
        if (m >= e) b = i else break;
    }
    return b;
}

pub const Src = enum(u1) { request, global };

/// Chosen draft parameters for one round, kept for observation and tail survival gating.
pub const Pick = struct {
    k: usize = 0,
    src: Src = .request,
    m0: u32 = 0,
    /// Cumulative survival probability `prod_{u < r} q_u` for verify row `r` (`surv[0] = 1.0`).
    surv: [max_rows]f32 = ([1]f32{1.0} ++ @as([max_rows - 1]f32, @splat(0.0))),
};

/// Result of width selection for a match.
pub const Choice = struct {
    k: usize = 0,
    rate: f32 = 0,
    surv: [max_rows]f32 = ([1]f32{1.0} ++ @as([max_rows - 1]f32, @splat(0.0))),
};

const prior_q = [2][NB]f32{
    .{ 0.72, 0.75, 0.68, 0.74, 0.79, 0.82, 0.85, 0.87, 0.89, 0.91, 0.93, 0.94, 0.95, 0.96, 0.97, 0.98, 0.985 },
    .{ 0.60, 0.66, 0.58, 0.65, 0.71, 0.75, 0.79, 0.82, 0.85, 0.88, 0.90, 0.92, 0.93, 0.95, 0.96, 0.97, 0.98 },
};
const prior_weight: f32 = 4.0;
const count_decay_at: f32 = 600.0;

/// Relative wall-ms shape by verify row count; scaled to observed widths once measured.
const prior_ms = [_]f32{ 0, 24.0, 37.0, 48.0, 58.5, 69.0, 79.5, 90.0, 100.5, 111.0, 121.5, 132.0, 142.5, 153.0, 163.5, 174.0, 184.5 };
const cost_decay: f32 = 0.85;

const sentinel: u32 = std.math.maxInt(u32);
const none: u32 = std.math.maxInt(u32);

/// Opt-in cross-request 4-gram index; allocates zero bytes while `global_tokens == 0`.
const GlobalIndex = runtime_cells.LookupGlobalIndex;

/// Lazily heap-allocated 2-way associative 3-gram consensus table (allocated only when `global_tokens > 0`).
const TriEntry = runtime_cells.LookupTriEntry;
const TRI_SETS: usize = 65536;

fn hash3(a: u32, b: u32, c: u32) u64 {
    var x: u64 = (@as(u64, a) *% 0x9E3779B185EBCA87) ^ (@as(u64, b) *% 0xC2B2AE3D27D4EB4F) ^ (@as(u64, c) *% 0x165667B19E3779F9);
    x ^= x >> 33;
    x *%= 0xFF51AFD7ED558CCD;
    x ^= x >> 33;
    return if (x == 0) 1 else x;
}

/// Request history context: committed prompt + generated tokens plus pending `t1`.
pub const History = struct {
    prompt: []const u32,
    generated: []const u32,
    t1: u32,

    fn len(self: History) usize {
        return self.prompt.len + self.generated.len + 1;
    }

    fn at(self: History, i: usize) u32 {
        if (i < self.prompt.len) return self.prompt[i];
        const j = i - self.prompt.len;
        return if (j < self.generated.len) self.generated[j] else self.t1;
    }
};

/// Descending scan of `prompt[lo..hi+1]` for 3-gram `(ctx0, ctx1, ctx2)` followed by a token, observing the
/// token after each match; `lo >= 2` and `hi + 1 < prompt.len`. Same order and stop rule as `History.at`.
fn scanPrompt3Desc(prompt: []const u32, lo: usize, hi: usize, ctx0: u32, ctx1: u32, ctx2: u32, votes: *Top2) void {
    var p = hi + 1;
    while (p > lo and votes.total < 32) {
        if (p - lo >= 8) {
            const start = p - 8;
            const chunk: @Vector(8, u32) = prompt[start..][0..8].*;
            if (@reduce(.Or, chunk == @as(@Vector(8, u32), @splat(ctx2)))) {
                var j: usize = 8;
                while (j > 0) : (j -= 1) {
                    const idx = start + j - 1;
                    if (prompt[idx] == ctx2 and prompt[idx - 1] == ctx1 and prompt[idx - 2] == ctx0) {
                        votes.observe(prompt[idx + 1], idx + 1);
                        if (votes.total >= 32) return;
                    }
                }
            }
            p = start;
        } else {
            p -= 1;
            if (prompt[p] == ctx2 and prompt[p - 1] == ctx1 and prompt[p - 2] == ctx0) {
                votes.observe(prompt[p + 1], p + 1);
            }
        }
    }
}

/// Descending scan of `prompt[lo..hi+1]` for 2-gram `(b0, b1)` followed by a token; `lo >= 1`, `hi + 1 < prompt.len`.
fn scanPrompt2Desc(prompt: []const u32, lo: usize, hi: usize, b0: u32, b1: u32, votes: *Top2) void {
    var p = hi + 1;
    while (p > lo and votes.total < 32) {
        if (p - lo >= 8) {
            const start = p - 8;
            const chunk: @Vector(8, u32) = prompt[start..][0..8].*;
            if (@reduce(.Or, chunk == @as(@Vector(8, u32), @splat(b1)))) {
                var j: usize = 8;
                while (j > 0) : (j -= 1) {
                    const idx = start + j - 1;
                    if (prompt[idx] == b1 and prompt[idx - 1] == b0) {
                        votes.observe(prompt[idx + 1], idx + 1);
                        if (votes.total >= 32) return;
                    }
                }
            }
            p = start;
        } else {
            p -= 1;
            if (prompt[p] == b1 and prompt[p - 1] == b0) {
                votes.observe(prompt[p + 1], p + 1);
            }
        }
    }
}

/// Windowed descending 3-gram scan over `h` (`n >= 4`): tail via `History.at`, bulk prompt via `scanPrompt3Desc`.
fn scanHistory3Desc(h: History, ctx0: u32, ctx1: u32, ctx2: u32) Top2 {
    const n = h.len();
    var votes: Top2 = .{};
    const scan_lo: usize = n -| 65536;
    const min_pos = scan_lo + 2;
    const last_pos = n - 2;
    const bulk_hi = if (h.prompt.len >= 2) @min(last_pos, h.prompt.len - 2) else 0;
    if (h.prompt.len >= 2 and min_pos <= bulk_hi) {
        var pos = last_pos;
        while (pos > bulk_hi and votes.total < 32) : (pos -= 1) {
            if (h.at(pos) == ctx2 and h.at(pos - 1) == ctx1 and h.at(pos - 2) == ctx0) {
                votes.observe(h.at(pos + 1), pos + 1);
            }
        }
        if (votes.total < 32) scanPrompt3Desc(h.prompt, min_pos, bulk_hi, ctx0, ctx1, ctx2, &votes);
    } else {
        var pos = last_pos;
        while (pos >= min_pos and votes.total < 32) : (pos -= 1) {
            if (h.at(pos) == ctx2 and h.at(pos - 1) == ctx1 and h.at(pos - 2) == ctx0) {
                votes.observe(h.at(pos + 1), pos + 1);
            }
        }
    }
    return votes;
}

/// Windowed descending 2-gram scan over `h` (`n >= 3`): tail via `History.at`, bulk prompt via `scanPrompt2Desc`.
fn scanHistory2Desc(h: History, b0: u32, b1: u32) Top2 {
    const n = h.len();
    var votes: Top2 = .{};
    const lo2 = n -| 16384;
    const min_pos2 = lo2 + 1;
    const last_pos2 = n - 2;
    const bulk_hi2 = if (h.prompt.len >= 2) @min(last_pos2, h.prompt.len - 2) else 0;
    if (h.prompt.len >= 2 and min_pos2 <= bulk_hi2) {
        var pos = last_pos2;
        while (pos > bulk_hi2 and votes.total < 32) : (pos -= 1) {
            if (h.at(pos) == b1 and h.at(pos - 1) == b0) {
                votes.observe(h.at(pos + 1), pos + 1);
            }
        }
        if (votes.total < 32) scanPrompt2Desc(h.prompt, min_pos2, bulk_hi2, b0, b1, &votes);
    } else {
        var pos = last_pos2;
        while (pos >= min_pos2 and votes.total < 32) : (pos -= 1) {
            if (h.at(pos) == b1 and h.at(pos - 1) == b0) {
                votes.observe(h.at(pos + 1), pos + 1);
            }
        }
    }
    return votes;
}

pub const GlobalMatch = struct { len: usize, suffix: u32 };

const Tally = runtime_cells.LookupTally;

pub const Shared = runtime_cells.LookupSpecShared;

fn initCounts(comptime hits: bool) [2][NB]f32 {
    var out: [2][NB]f32 = undefined;
    for (0..2) |s| for (0..NB) |b| {
        out[s][b] = if (hits) prior_q[s][b] * prior_weight else prior_weight;
    };
    return out;
}

pub const state_cell = runtime_cells.lookup_spec_state_cell;
pub inline fn sharedState() *Shared {
    return state_cell.get();
}

fn lockShared() void {
    const st = sharedState();
    while (!st.lock.tryLock()) std.atomic.spinLoopHint();
}

fn freeTriLocked() void {
    const st = sharedState();
    if (st.tri) |t| {
        GlobalIndex.alloc.free(t);
        st.tri = null;
    }
}

fn ensureTriLocked() ?[][2]TriEntry {
    const st = sharedState();
    if (st.tri) |t| return t;
    const buf = GlobalIndex.alloc.alloc([2]TriEntry, TRI_SETS) catch return null;
    @memset(buf, @as([2]TriEntry, @splat(.{})));
    st.tri = buf;
    return buf;
}

/// Releases any opt-in global corpus allocations cleanly.
pub fn deinitGlobal() void {
    const st = sharedState();
    lockShared();
    defer st.lock.unlock();
    st.index.deinit();
    freeTriLocked();
    st.index_failed = false;
}

fn qOf(src: Src) [NB]f32 {
    const st = sharedState();
    var out: [NB]f32 = undefined;
    const s = @backingInt(src);
    out[0] = @min(st.hit[s][0] / @max(st.tot[s][0], 1e-3), 0.95);
    out[1] = @min(@max(out[0], st.hit[s][1] / @max(st.tot[s][1], 1e-3)), 0.97);
    var run: f32 = 0;
    for (2..NB) |b| {
        run = @max(run, st.hit[s][b] / @max(st.tot[s][b], 1e-3));
        out[b] = @min(run, 0.995);
    }
    return out;
}

/// Wall ms of a verify of `rows`: observed EMA where seen, else interpolated or prior-scaled from nearest seen width.
fn costOf(rows: usize) f32 {
    const st = sharedState();
    const r = std.math.clamp(rows, 1, max_rows);
    if (st.ms[r] > 0) return st.ms[r];
    var lo: usize = 0;
    var i: usize = r;
    while (i > 1) {
        i -= 1;
        if (st.ms[i] > 0) {
            lo = i;
            break;
        }
    }
    var hi: usize = 0;
    i = r + 1;
    while (i <= max_rows) : (i += 1) {
        if (st.ms[i] > 0) {
            hi = i;
            break;
        }
    }
    if (lo != 0 and hi != 0) {
        const f: f32 = @as(f32, @floatFromInt(r - lo)) / @as(f32, @floatFromInt(hi - lo));
        return st.ms[lo] + (st.ms[hi] - st.ms[lo]) * f;
    }
    const anchor = if (lo != 0) lo else if (hi != 0) hi else 0;
    if (anchor == 0) return prior_ms[r];
    return prior_ms[r] * (st.ms[anchor] / prior_ms[anchor]);
}

fn chooseLockedWithFloor(src: Src, m: u32, min_m: u32, draft: []const u32, p: Params) Choice {
    const kmax = @min(draft.len, @as(usize, p.max_draft), @as(usize, p.width_cap) - 1);
    if (kmax == 0 or m < min_m) return .{};
    const q = qOf(src);
    const base = (1.0 + p.margin) / costOf(1);
    var survive: f32 = 1.0;
    var kept: f32 = 0;
    var surv_arr: [max_rows]f32 = ([1]f32{1.0} ++ @as([max_rows - 1]f32, @splat(0.0)));
    var best: Choice = .{};
    var best_rate = base;
    for (0..kmax) |t| {
        const eff_m: u32 = if (m < 4) m else m + @as(u32, @intCast(t));
        survive *= q[bucketOf(eff_m)];
        if (t + 1 < max_rows) surv_arr[t + 1] = survive;
        kept += survive;
        const rate = (1.0 + kept) / costOf(t + 2);
        if (rate > best_rate) {
            best_rate = rate;
            best = .{ .k = t + 1, .rate = rate, .surv = surv_arr };
        }
    }
    return best;
}

pub fn choose(src: Src, m: u32, draft: []const u32) Choice {
    const st = sharedState();
    lockShared();
    defer st.lock.unlock();
    const prm = paramsValLocked();
    return chooseLockedWithFloor(src, m, prm.min_match, draft, prm);
}

fn paramsValLocked() Params {
    const st = sharedState();
    if (!st.params_inited.load(.monotonic)) {
        var p: Params = .{};
        p.width_cap = std.math.clamp(envNum(u32, env_width, p.width_cap), 2, @as(u32, max_rows));
        p.max_draft = p.width_cap - 1;
        p.global_tokens = envNum(usize, env_global_tokens, p.global_tokens);
        st.params_val = p;
        st.params_inited.store(true, .release);
    }
    return st.params_val;
}

fn triUpdateLocked(ids: []const u32, prev_tail: []const u32) void {
    const tri = ensureTriLocked() orelse return;
    const pre = @min(prev_tail.len, 3);
    const base_off = prev_tail.len - pre;
    const total = pre + ids.len;
    if (total < 4) return;
    var i: usize = 3;
    while (i < total) : (i += 1) {
        const at = struct {
            fn f(pt: []const u32, bo: usize, pr: usize, cur: []const u32, idx: usize) u32 {
                return if (idx < pr) pt[bo + idx] else cur[idx - pr];
            }
        }.f;
        const a = at(prev_tail, base_off, pre, ids, i - 3);
        const b = at(prev_tail, base_off, pre, ids, i - 2);
        const c = at(prev_tail, base_off, pre, ids, i - 1);
        const nxt = at(prev_tail, base_off, pre, ids, i);
        if (a == sentinel or b == sentinel or c == sentinel or nxt == sentinel) continue;
        const h = hash3(a, b, c);
        const set = &tri[@intCast(h & (TRI_SETS - 1))];
        var matched = false;
        for (set) |*e| {
            if (e.key_hi == h) {
                matched = true;
                if (e.tok1 == nxt) {
                    e.cnt1 +|= 1;
                } else if (e.tok2 == nxt) {
                    e.cnt2 +|= 1;
                    if (e.cnt2 > e.cnt1) {
                        std.mem.swap(u32, &e.tok1, &e.tok2);
                        std.mem.swap(u16, &e.cnt1, &e.cnt2);
                    }
                } else if (e.cnt2 <= 1) {
                    e.tok2 = nxt;
                    e.cnt2 = 1;
                } else {
                    e.cnt2 -= 1;
                }
                break;
            }
        }
        if (!matched) {
            const sum0: u32 = @as(u32, set[0].cnt1) + @as(u32, set[0].cnt2);
            const sum1: u32 = @as(u32, set[1].cnt1) + @as(u32, set[1].cnt2);
            const victim = if (sum0 <= sum1) &set[0] else &set[1];
            victim.* = .{ .key_hi = h, .tok1 = nxt, .tok2 = sentinel, .cnt1 = 1, .cnt2 = 0 };
        }
    }
}

fn triQueryLocked(a: u32, b: u32, c: u32) ?struct { tok: u32, hits: u32, tot: u32 } {
    const tri = sharedState().tri orelse return null;
    const h = hash3(a, b, c);
    const set = &tri[@intCast(h & (TRI_SETS - 1))];
    for (set) |e| {
        if (e.key_hi == h and e.tok1 != sentinel and e.cnt1 >= 2) {
            return .{ .tok = e.tok1, .hits = e.cnt1, .tot = @as(u32, e.cnt1) + @as(u32, e.cnt2) };
        }
    }
    return null;
}

/// Consensus-boosted agreement length for a request-local `mtp_lookup.Index` 4-gram match.
pub fn chooseLocal(m: mtp_lookup.Match, second_agrees: usize) Pick {
    const st = sharedState();
    lockShared();
    defer st.lock.unlock();
    const prm = paramsValLocked();
    const boost: u32 = if (!prm.hsa_spec) 0 else if (second_agrees >= 2) 3 else if (second_agrees >= 1) 1 else 0;
    const eff_m: u32 = m.suffix + boost;
    const c = chooseLockedWithFloor(.request, eff_m, prm.min_match, m.draft, prm);
    if (c.k == 0) return .{};
    return .{ .k = c.k, .src = .request, .m0 = eff_m, .surv = c.surv };
}

/// Two-slot frequent-element tracker (Misra-Gries decrement on 3rd distinct token) for consensus voting.
const Top2 = struct {
    tok1: u32 = sentinel,
    cnt1: u32 = 0,
    pos1: usize = 0,
    tok2: u32 = sentinel,
    cnt2: u32 = 0,
    pos2: usize = 0,
    total: u32 = 0,

    fn observe(self: *Top2, tok: u32, pos: usize) void {
        self.total += 1;
        if (tok == self.tok1) {
            self.cnt1 += 1;
        } else if (tok == self.tok2) {
            self.cnt2 += 1;
            if (self.cnt2 > self.cnt1) {
                std.mem.swap(u32, &self.tok1, &self.tok2);
                std.mem.swap(u32, &self.cnt1, &self.cnt2);
                std.mem.swap(usize, &self.pos1, &self.pos2);
            }
        } else if (self.cnt1 == 0) {
            self.tok1 = tok;
            self.cnt1 = 1;
            self.pos1 = pos;
        } else if (self.cnt2 <= 1) {
            self.tok2 = tok;
            self.cnt2 = 1;
            self.pos2 = pos;
        } else {
            self.cnt2 -= 1;
        }
    }
};

/// Multi-order 3-gram / 2-gram consensus fallback when 4-gram suffix lookup misses or declines.
pub fn hsaFallbackDraft(h: History, drafts: []u32, cap: usize) Pick {
    const prm = params();
    if (!prm.hsa_spec or cap == 0 or drafts.len == 0) return .{};
    const n = h.len();
    if (n < 3) return .{};
    const max_steps = @min(cap, drafts.len, 4);

    // 1. Request-local (and optional global) 3-gram consensus + contiguous span continuation.
    if (n >= 4) {
        const ctx0 = h.at(n - 3);
        const ctx1 = h.at(n - 2);
        const ctx2 = h.at(n - 1);
        const votes = scanHistory3Desc(h, ctx0, ctx1, ctx2);

        lockShared();
        defer sharedState().lock.unlock();

        var cand_buf: [3]u32 = undefined;
        var built: usize = 0;
        var src: Src = .request;
        const recent_gen_ok = votes.total == 1 and votes.pos1 > h.prompt.len and (n - votes.pos1) <= 384;
        if ((votes.cnt1 >= 2 and votes.cnt1 * 2 >= votes.total) or recent_gen_ok) {
            const span_max = @min(max_steps, if (votes.cnt1 >= 2) @as(usize, 3) else @as(usize, 2));
            while (built < span_max and votes.pos1 + built < n - 1) : (built += 1) {
                cand_buf[built] = h.at(votes.pos1 + built);
            }
        } else if (prm.global_tokens > 0) {
            if (triQueryLocked(ctx0, ctx1, ctx2)) |gt| {
                if (votes.cnt1 == 1 and votes.tok1 == gt.tok) {
                    const span_max = @min(max_steps, 2);
                    while (built < span_max and votes.pos1 + built < n - 1) : (built += 1) {
                        cand_buf[built] = h.at(votes.pos1 + built);
                    }
                    src = .request;
                } else if (votes.total == 0 and gt.hits >= 3 and gt.hits * 5 >= gt.tot * 3) {
                    cand_buf[0] = gt.tok;
                    built = 1;
                    src = .global;
                }
            }
        }

        if (built > 0) {
            const c = chooseLockedWithFloor(src, 3, 2, cand_buf[0..built], prm);
            if (c.k > 0) {
                @memcpy(drafts[0..c.k], cand_buf[0..c.k]);
                return .{ .k = c.k, .src = src, .m0 = 3, .surv = c.surv };
            }
        }
    }

    // 2. High-precision 2-gram consensus: 2/2 unanimous in recent generation or 3+ with >=70% dominance.
    {
        const b0 = h.at(n - 2);
        const b1 = h.at(n - 1);
        const votes = scanHistory2Desc(h, b0, b1);
        const recent_2of2 = votes.cnt1 == 2 and votes.total == 2 and votes.pos1 > h.prompt.len and (n - votes.pos1) <= 512;
        const strong_dom = votes.cnt1 >= 3 and votes.cnt1 * 10 >= votes.total * 7;
        if (recent_2of2 or strong_dom) {
            var cand2: [2]u32 = undefined;
            cand2[0] = votes.tok1;
            var built2: usize = 1;
            if (max_steps >= 2 and votes.cnt1 >= 3 and votes.pos1 + 1 < n - 1) {
                cand2[1] = h.at(votes.pos1 + 1);
                built2 = 2;
            }
            lockShared();
            defer sharedState().lock.unlock();
            const c = chooseLockedWithFloor(.request, 2, 2, cand2[0..built2], prm);
            if (c.k > 0) {
                @memcpy(drafts[0..c.k], cand2[0..c.k]);
                return .{ .k = c.k, .src = .request, .m0 = 2, .surv = c.surv };
            }
        }
    }
    return .{};
}

/// Opt-in cross-request 4-gram continuation lookup. Returns null when `global_tokens == 0`.
pub fn globalMatch(h: History, out: []u32) ?GlobalMatch {
    if (params().global_tokens == 0 or out.len == 0) return null;
    const n = h.len();
    if (n < NGRAM) return null;
    const st = sharedState();
    lockShared();
    defer st.lock.unlock();
    const ix = &st.index;
    const a = h.at(n - 4);
    const b = h.at(n - 3);
    const c = h.at(n - 2);
    const d = h.at(n - 1);
    var p: usize = ix.lookup(a, b, c, d) orelse return null;
    var best_p: usize = 0;
    var best_suffix: usize = 0;
    var seen: u32 = 0;
    while (seen < 8) : (seen += 1) {
        var suffix: usize = 0;
        while (suffix < 64 and p > suffix and n > suffix) : (suffix += 1) {
            if (ix.toks.items[p - 1 - suffix] != h.at(n - 1 - suffix)) break;
        }
        if (suffix > best_suffix) {
            best_suffix = suffix;
            best_p = p;
        }
        const pv = ix.prev.items[p];
        if (pv == none) break;
        p = pv;
    }
    if (best_suffix == 0) return null;
    const toks = ix.toks.items;
    var len: usize = 0;
    while (len < out.len and best_p + len < toks.len and toks[best_p + len] != sentinel) : (len += 1) out[len] = toks[best_p + len];
    if (len == 0) return null;
    return .{ .len = len, .suffix = @intCast(best_suffix) };
}

/// Appends a finished request's output to the opt-in cross-request index under a single lock acquisition.
/// Strict no-op (zero allocations) when `global_tokens == 0` (the default).
pub fn publishRequest(tokens: []const u32) void {
    const cap = params().global_tokens;
    if (cap == 0 or tokens.len < 2 * NGRAM) return;
    // Keep at most `cap - 1` newest tokens so one sentinel always fits within `cap`.
    const max_take = cap -| 1;
    if (max_take < NGRAM) return;
    const slice = if (tokens.len > max_take) tokens[tokens.len - max_take ..] else tokens;
    lockShared();
    defer sharedState().lock.unlock();
    publishLocked(slice, cap);
}

fn publishLocked(ids: []const u32, cap: usize) void {
    const st = sharedState();
    const ix = &st.index;
    if (st.index_failed) return;
    ix.trimToFit(ids.len + 1, cap) catch {
        st.index_failed = true;
        return;
    };
    var tail_buf: [3]u32 = undefined;
    const pre = @min(ix.toks.items.len, 3);
    if (pre > 0) @memcpy(tail_buf[0..pre], ix.toks.items[ix.toks.items.len - pre ..]);
    triUpdateLocked(ids, tail_buf[0..pre]);
    ix.append(ids) catch {
        st.index_failed = true;
        return;
    };
    ix.append(&.{sentinel}) catch {
        st.index_failed = true;
    };
}

/// Records a solo lookup round's observed latency and acceptance (`gpu_rows` verified, `exact_rows` un-clamped).
pub fn observeRound(pick: Pick, rows: usize, accepted: usize, ms: f32) void {
    observeRoundEx(pick, rows, rows, accepted, ms);
}

pub fn observeRoundEx(pick: Pick, gpu_rows: usize, exact_rows: usize, accepted: usize, ms: f32) void {
    const prm = params();
    var line: ?Tally = null;
    var total: Tally = undefined;
    var ms_by_rows: [max_rows + 1]f32 = undefined;
    var index_tokens: usize = 0;
    {
        const st = sharedState();
        lockShared();
        defer st.lock.unlock();
        const r = std.math.clamp(gpu_rows, 1, max_rows);
        const r_exact = std.math.clamp(exact_rows, 1, r);
        const drafted = r_exact - 1;
        if (std.math.isFinite(ms) and ms > 0) {
            var eff_ms = ms;
            if (r == 1) {
                if (st.ms[1] == 0 and ms > prior_ms[1] * 1.6) eff_ms = prior_ms[1] * 1.3;
            } else {
                const anchor1 = if (st.ms[1] > 0) st.ms[1] else prior_ms[1];
                const expected = prior_ms[r] * (anchor1 / prior_ms[1]);
                if (st.ms[r] == 0) {
                    if (ms > expected * 1.25) eff_ms = expected * 1.125;
                } else {
                    eff_ms = @min(ms, expected * 1.40);
                }
            }
            st.ms[r] = if (st.ms[r] > 0) cost_decay * st.ms[r] + (1 - cost_decay) * eff_ms else eff_ms;
        }
        if (drafted > 0 and pick.k > 0) {
            const s = @backingInt(pick.src);
            const tested = @min(accepted + 1, drafted);
            for (0..tested) |t| {
                const eff_m: u32 = if (pick.m0 < 4) pick.m0 else pick.m0 + @as(u32, @intCast(t));
                const b = bucketOf(eff_m);
                st.tot[s][b] += 1;
                if (t < accepted) st.hit[s][b] += 1;
                if (st.tot[s][b] > count_decay_at) {
                    st.tot[s][b] *= 0.5;
                    st.hit[s][b] *= 0.5;
                }
            }
        }
        for ([_]*Tally{ &st.window, &st.total }) |t| {
            t.rounds += 1;
            t.rows_hist[r] += 1;
            t.tokens += @intCast(1 + accepted);
            t.drafted += @intCast(drafted);
            t.accepted += @intCast(accepted);
            t.ms += @as(f64, ms);
            if (r > 1) t.drafted_rounds += 1;
            if (r > 1 and pick.src == .global) t.global_rounds += 1;
        }
        if (st.window.rounds >= prm.log_every) {
            line = st.window;
            st.window = .{};
            total = st.total;
            ms_by_rows = st.ms;
            index_tokens = st.index.toks.items.len;
        }
    }
    if (line) |w| logLine(w, total, ms_by_rows, index_tokens);
}

fn logLine(w: Tally, total: Tally, ms_by_rows: [max_rows + 1]f32, index_tokens: usize) void {
    const rounds: f64 = @floatFromInt(@max(w.rounds, 1));
    const drafted: f64 = @floatFromInt(@max(w.drafted, 1));
    var hist_buf: [128]u8 = undefined;
    var hist: []const u8 = "";
    var used: usize = 0;
    for (1..@as(usize, @min(max_rows, 8)) + 1) |r| {
        const part = std.fmt.bufPrint(hist_buf[used..], "{s}{d}", .{ if (r == 1) "" else ",", w.rows_hist[r] }) catch break;
        used += part.len;
        hist = hist_buf[0..used];
    }
    log.info("[lookup-spec] rounds={d} drafted_rounds={d} (global {d}) rows[1..8]={s} drafted={d} accepted={d} ({d:.0}%) tok/round={d:.2} ms/round={d:.1} ms[1,2,4,8]={d:.1},{d:.1},{d:.1},{d:.1} index={d} tok; total rounds={d} drafted_rounds={d}\n", .{
        w.rounds,
        w.drafted_rounds,
        w.global_rounds,
        hist,
        w.drafted,
        w.accepted,
        100.0 * @as(f64, @floatFromInt(w.accepted)) / drafted,
        @as(f64, @floatFromInt(w.tokens)) / rounds,
        w.ms / rounds,
        ms_by_rows[1],
        ms_by_rows[2],
        ms_by_rows[4],
        ms_by_rows[8],
        index_tokens,
        total.rounds,
        total.drafted_rounds,
    });
}

/// Resets shared state and caches default params for tests (safe across suites).
pub fn resetForTest() void {
    resetForTestWith(.{});
}

pub fn resetForTestWith(p: Params) void {
    const st = sharedState();
    lockShared();
    defer st.lock.unlock();
    const prev_override = st.requested_override;
    st.index.deinit();
    freeTriLocked();
    st.* = .{
        .requested_override = prev_override,
        .params_inited = .init(true),
        .params_val = p,
        .lock = .locked,
    };
}

const testing = std.testing;

test "choose: a long agreement is drafted at length, a short one against a costly wide verify is not" {
    const st = sharedState();
    resetForTest();
    const strong = [_]u32{ 1, 2, 3, 4, 5, 6, 7 };
    const c = choose(.request, 48, &strong);
    try testing.expect(c.k >= 4);
    {
        lockShared();
        defer st.lock.unlock();
        for (st.ms[1..9], 1..) |*x, r| x.* = 20.0 + 40.0 * @as(f32, @floatFromInt(r - 1));
        for (&st.hit[0]) |*h| h.* = 0.1 * prior_weight;
    }
    const weak = choose(.request, 4, &strong);
    try testing.expectEqual(@as(usize, 0), weak.k);
    try testing.expectEqual(@as(usize, 0), choose(.request, 48, &.{}).k);
    try testing.expectEqual(@as(usize, 0), choose(.request, 3, &strong).k);
}

test "observeRound and observeRoundEx: hits, misses, and clamped exact_rows update only tested buckets and gpu_rows cost" {
    const st = sharedState();
    resetForTest();
    const b4 = bucketOf(4);
    const b5 = bucketOf(5);
    const b6 = bucketOf(6);
    const b7 = bucketOf(7);
    const h4 = st.hit[0][b4];
    const h6 = st.hit[0][b6];
    const t4 = st.tot[0][b4];
    const t5 = st.tot[0][b5];
    const t6 = st.tot[0][b6];
    const t7 = st.tot[0][b7];
    // Four drafts picked at agreement 4: two stayed, the third missed, the fourth was not read.
    observeRound(.{ .k = 4, .src = .request, .m0 = 4 }, 5, 2, 50.0);
    try testing.expectEqual(h4 + 1, st.hit[0][b4]);
    try testing.expectEqual(t4 + 1, st.tot[0][b4]);
    try testing.expectEqual(t5 + 1, st.tot[0][b5]);
    try testing.expectEqual(h6, st.hit[0][b6]);
    try testing.expectEqual(t6 + 1, st.tot[0][b6]);
    try testing.expectEqual(t7, st.tot[0][b7]);
    try testing.expectEqual(@as(f32, 50.0), st.ms[5]);
    // Plain round updates only row-1 cost.
    observeRound(.{}, 1, 0, 24.0);
    try testing.expectEqual(@as(f32, 24.0), st.ms[1]);
    try testing.expectEqual(t4 + 1, st.tot[0][b4]);
    // EV-ZMSC clamped round (`gpu_rows = 8`, `exact_rows = 3`, `accepted = 2`): records cost on `ms[8]`,
    // credits only the `exact_rows - 1 = 2` evaluated drafts (buckets 4 and 5), never bucket 6.
    const h4_pre = st.hit[0][b4];
    const h5_pre = st.hit[0][b5];
    const t6_pre = st.tot[0][b6];
    observeRoundEx(.{ .k = 7, .src = .request, .m0 = 4 }, 8, 3, 2, 95.0);
    try testing.expectEqual(@as(f32, 95.0), st.ms[8]);
    try testing.expectEqual(h4_pre + 1, st.hit[0][b4]);
    try testing.expectEqual(h5_pre + 1, st.hit[0][b5]);
    try testing.expectEqual(t6_pre, st.tot[0][b6]);
    try testing.expectEqual(@as(u64, 4 + 2), st.total.drafted);
}

test "costOf: unseen widths scale from seen widths and interpolate between seen brackets" {
    const st = sharedState();
    resetForTest();
    try testing.expectApproxEqAbs(@as(f32, 100.5), costOf(8), 1e-3);
    {
        lockShared();
        defer st.lock.unlock();
        st.ms[1] = 48.0;
    }
    try testing.expectApproxEqAbs(@as(f32, 201.0), costOf(8), 1e-3);
    {
        lockShared();
        defer st.lock.unlock();
        st.ms[5] = 100.0;
    }
    try testing.expectApproxEqAbs(@as(f32, 74.0), costOf(3), 1e-3);
}

test "global_tokens defaults to 0 with zero global allocation; opt-in global index isolates sentinels and trims to fit" {
    const st = sharedState();
    resetForTest();
    try testing.expectEqual(@as(usize, 0), params().global_tokens);
    const old = [_]u32{ 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23 };
    publishRequest(&old);
    try testing.expectEqual(@as(usize, 0), st.index.toks.items.len);
    try testing.expect(st.tri == null);
    var out: [8]u32 = undefined;
    const h: History = .{ .prompt = &.{ 99, 98 }, .generated = &.{ 10, 11, 12 }, .t1 = 13 };
    try testing.expect(globalMatch(h, &out) == null);

    // Explicitly opt in with small cap to exercise trimToFit and sentinel boundary isolation.
    resetForTestWith(.{ .global_tokens = 20 });
    defer resetForTest();
    publishRequest(&old);
    try testing.expect(st.tri != null);
    const m = globalMatch(h, &out) orelse return error.NoMatch;
    try testing.expect(m.suffix >= 4);
    try testing.expectEqualSlices(u32, &.{ 14, 15, 16, 17, 18, 19, 20, 21 }, out[0..m.len]);
    // Near the output's end the continuation stops at the sentinel.
    const h2: History = .{ .prompt = &.{}, .generated = &.{ 20, 21, 22 }, .t1 = 23 };
    try testing.expect(globalMatch(h2, &out) == null);
    // Second publish exceeds cap=20, triggering trimToFit until len <= cap.
    const next_req = [_]u32{ 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41 };
    publishRequest(&next_req);
    try testing.expect(st.index.toks.items.len <= 20);
    const h3: History = .{ .prompt = &.{}, .generated = &.{ 30, 31, 32 }, .t1 = 33 };
    const m3 = globalMatch(h3, &out) orelse return error.NoMatchAfterTrim;
    try testing.expectEqualSlices(u32, &.{ 34, 35, 36, 37, 38, 39, 40, 41 }, out[0..m3.len]);
    deinitGlobal();
    try testing.expectEqual(@as(usize, 0), st.index.toks.items.len);
    try testing.expect(st.tri == null);
}

test "hsaFallbackDraft: long prompt bulk scan matches the windowed scan for 3-grams and 2-grams" {
    resetForTest();
    defer resetForTest();
    const a = testing.allocator;
    const n: usize = 70000;
    const prompt = try a.alloc(u32, n);
    defer a.free(prompt);
    @memset(prompt, 5);
    // Outside the 65536-token 3-gram window (h3.len() = 70003, min_pos = 4469): must not vote
    // even with enough occurrences to overturn the in-window majority.
    for ([_]usize{ 10, 20, 30, 40, 4466 }) |base| {
        prompt[base] = 1;
        prompt[base + 1] = 2;
        prompt[base + 2] = 3;
        prompt[base + 3] = 99;
    }
    // Inside the bulk prompt region: two 70s and one 60; descending order keeps 70's majority.
    prompt[50000] = 1;
    prompt[50001] = 2;
    prompt[50002] = 3;
    prompt[50003] = 60;
    prompt[60000] = 1;
    prompt[60001] = 2;
    prompt[60002] = 3;
    prompt[60003] = 70;
    prompt[65000] = 1;
    prompt[65001] = 2;
    prompt[65002] = 3;
    prompt[65003] = 70;
    var drafts: [4]u32 = @splat(0);
    const h3: History = .{ .prompt = prompt, .generated = &.{ 1, 2 }, .t1 = 3 };
    const pick3 = hsaFallbackDraft(h3, &drafts, drafts.len);
    try testing.expect(pick3.k >= 1);
    try testing.expectEqual(@as(u32, 3), pick3.m0);
    try testing.expectEqual(@as(u32, 70), drafts[0]);

    // No 3-gram match for (9, 1, 2): 2-gram (1, 2) majority inside the 16384-token window
    // (h2.len() = 70003, min_pos2 = 53620) drafts 80 via scanPrompt2Desc.
    @memset(prompt, 5);
    // Outside the 16384-token 2-gram window (pos <= 53619): must not vote.
    for ([_]usize{ 50000, 50010, 50020, 50030, 53618 }) |base| {
        prompt[base] = 1;
        prompt[base + 1] = 2;
        prompt[base + 2] = 99;
    }
    // Inside the bulk 2-gram window (>= 53620): 3/3 votes for 80 satisfy strong_dom.
    for ([_]usize{ 55000, 60000, 65000 }) |base| {
        prompt[base] = 1;
        prompt[base + 1] = 2;
        prompt[base + 2] = 80;
    }
    @memset(&drafts, 0);
    const h2: History = .{ .prompt = prompt, .generated = &.{ 9, 1 }, .t1 = 2 };
    const pick2 = hsaFallbackDraft(h2, &drafts, drafts.len);
    try testing.expect(pick2.k >= 1);
    try testing.expectEqual(@as(u32, 2), pick2.m0);
    try testing.expectEqual(@as(u32, 80), drafts[0]);
}

test "hsaFallbackDraft: bulk prompt scans match scalar History.at across seams, short lengths, and 32-vote cap" {
    const Ref = struct {
        fn scan3(h: History) Top2 {
            const n = h.len();
            const ctx0 = h.at(n - 3);
            const ctx1 = h.at(n - 2);
            const ctx2 = h.at(n - 1);
            var votes: Top2 = .{};
            var pos: usize = n - 1;
            const scan_lo: usize = n -| 65536;
            while (pos > scan_lo + 2 and votes.total < 32) {
                pos -= 1;
                if (h.at(pos) == ctx2 and h.at(pos - 1) == ctx1 and h.at(pos - 2) == ctx0) {
                    votes.observe(h.at(pos + 1), pos + 1);
                }
            }
            return votes;
        }
        fn scan2(h: History) Top2 {
            const n = h.len();
            const b0 = h.at(n - 2);
            const b1 = h.at(n - 1);
            var votes: Top2 = .{};
            var pos: usize = n - 1;
            const lo2 = n -| 16384;
            while (pos > lo2 + 1 and votes.total < 32) {
                pos -= 1;
                if (h.at(pos) == b1 and h.at(pos - 1) == b0) {
                    votes.observe(h.at(pos + 1), pos + 1);
                }
            }
            return votes;
        }
    };

    var prng = std.Random.DefaultPrng.init(0x1681);
    const rng = prng.random();
    var pbuf: [200]u32 = undefined;
    var gbuf: [24]u32 = undefined;
    // Covers prompt.len = 0..20 (including 0/1/2/3/4 and 8-lane chunk edges) x generated.len = 0..8,
    // including the prompt/generated seam at pos == prompt.len - 1.
    for (0..21) |plen| {
        for (0..9) |glen| {
            const n = plen + glen + 1;
            if (n < 3) continue;
            for (0..plen) |i| pbuf[i] = rng.uintLessThan(u32, 2);
            for (0..glen) |i| gbuf[i] = rng.uintLessThan(u32, 2);
            const h: History = .{ .prompt = pbuf[0..plen], .generated = gbuf[0..glen], .t1 = rng.uintLessThan(u32, 2) };
            try testing.expectEqual(Ref.scan2(h), scanHistory2Desc(h, h.at(n - 2), h.at(n - 1)));
            if (n >= 4) try testing.expectEqual(Ref.scan3(h), scanHistory3Desc(h, h.at(n - 3), h.at(n - 2), h.at(n - 1)));
        }
    }
    // 32-vote cutoff mid-8-lane-chunk across all 8 chunk alignments, with distinct next tokens per match.
    for (0..pbuf.len) |i| pbuf[i] = if (i % 4 == 3) @intCast(100 + i) else @intCast(i % 4);
    for (192..201) |plen| {
        const h: History = .{ .prompt = pbuf[0..plen], .generated = &.{ 0, 1 }, .t1 = 2 };
        const v3 = scanHistory3Desc(h, 0, 1, 2);
        const v2 = scanHistory2Desc(h, 1, 2);
        try testing.expectEqual(@as(u32, 32), v3.total);
        try testing.expectEqual(@as(u32, 32), v2.total);
        try testing.expectEqual(Ref.scan3(h), v3);
        try testing.expectEqual(Ref.scan2(h), v2);
    }
}

test "hsaFallbackDraft: 3rd distinct token majority beats earlier 1-off noise via Misra-Gries Top2 tracking" {
    resetForTest();
    // Reverse-recency matches of 3-gram (1,2,3): noise A=50 (1x), noise B=60 (1x), then true majority C=70 (4x).
    const prompt = [_]u32{
        1, 2, 3, 70, 71, 99,
        1, 2, 3, 70, 71, 98,
        1, 2, 3, 70, 71, 97,
        1, 2, 3, 70, 71, 96,
        1, 2, 3, 60, 61, 95,
        1, 2, 3, 50, 51, 94,
    };
    var drafts: [4]u32 = @splat(0);
    const h: History = .{ .prompt = &prompt, .generated = &.{ 1, 2 }, .t1 = 3 };
    const pick = hsaFallbackDraft(h, &drafts, drafts.len);
    try testing.expect(pick.k >= 1);
    try testing.expectEqual(@as(u32, 70), drafts[0]);
}

test "parseEnvNum rejects NaN and Inf floats; params() is thread-safe under concurrent readers" {
    try testing.expectEqual(@as(f32, 0.25), parseEnvNum(f32, "NaN", 0.25));
    try testing.expectEqual(@as(f32, 0.25), parseEnvNum(f32, "inf", 0.25));
    try testing.expectEqual(@as(f32, 0.25), parseEnvNum(f32, "-inf", 0.25));
    try testing.expectEqual(@as(f32, 0.5), parseEnvNum(f32, "0.5", 0.25));

    resetForTest();
    sharedState().params_inited.store(false, .release);
    defer resetForTest();
    const Worker = struct {
        fn run(out: *Params) void {
            out.* = params();
        }
    };
    var results: [4]Params = undefined;
    var threads: [4]std.Thread = undefined;
    for (0..4) |i| threads[i] = try std.Thread.spawn(.{}, Worker.run, .{&results[i]});
    for (threads) |t| t.join();
    for (results[1..]) |r| try testing.expectEqual(results[0], r);
}

test "requested: defaults on and honors requested_override" {
    const st = sharedState();
    const prev = st.requested_override;
    defer st.requested_override = prev;
    st.requested_override = null;
    if (std.c.getenv(env_on) == null) try testing.expect(requested());
    st.requested_override = false;
    try testing.expect(!requested());
    st.requested_override = true;
    try testing.expect(requested());
}

test "repro: lookup_spec triUpdateLocked u16 victim sum overflow" {
    resetForTestWith(.{ .global_tokens = 256 });
    defer resetForTest();

    const h1 = hash3(1, 2, 3);
    const set_idx: usize = @intCast(h1 & (TRI_SETS - 1));
    var c2: u32 = 1;
    while (true) : (c2 += 1) {
        const h = hash3(1000, 2000, c2);
        if (@as(usize, @intCast(h & (TRI_SETS - 1))) == set_idx and h != h1) break;
    }
    const h2 = hash3(1000, 2000, c2);
    var c3: u32 = c2 + 1;
    while (true) : (c3 += 1) {
        const h = hash3(1000, 2000, c3);
        if (@as(usize, @intCast(h & (TRI_SETS - 1))) == set_idx and h != h1 and h != h2) break;
    }
    const h3 = hash3(1000, 2000, c3);

    lockShared();
    defer sharedState().lock.unlock();
    const tri = ensureTriLocked() orelse return error.OutOfMemory;
    const set = &tri[set_idx];

    // Case 1: set[0] sum = 65535 + 1 = 65536 (would overflow u16 to 0) vs cooler set[1] sum = 5.
    set[0] = .{ .key_hi = h1, .tok1 = 10, .tok2 = 11, .cnt1 = 65535, .cnt2 = 1 };
    set[1] = .{ .key_hi = h2, .tok1 = 20, .tok2 = sentinel, .cnt1 = 5, .cnt2 = 0 };
    triUpdateLocked(&.{ 1000, 2000, c3, 30 }, &.{});
    try testing.expectEqual(h1, set[0].key_hi);
    try testing.expectEqual(@as(u16, 65535), set[0].cnt1);
    try testing.expectEqual(@as(u16, 1), set[0].cnt2);
    try testing.expectEqual(h3, set[1].key_hi);
    try testing.expectEqual(@as(u32, 30), set[1].tok1);

    // Case 2: symmetric — set[1] sum = 65535 + 65535 = 131070 vs cooler set[0] sum = 100.
    set[0] = .{ .key_hi = h2, .tok1 = 20, .tok2 = sentinel, .cnt1 = 100, .cnt2 = 0 };
    set[1] = .{ .key_hi = h1, .tok1 = 10, .tok2 = 11, .cnt1 = 65535, .cnt2 = 65535 };
    triUpdateLocked(&.{ 1000, 2000, c3, 31 }, &.{});
    try testing.expectEqual(h3, set[0].key_hi);
    try testing.expectEqual(@as(u32, 31), set[0].tok1);
    try testing.expectEqual(h1, set[1].key_hi);
    try testing.expectEqual(@as(u16, 65535), set[1].cnt1);
    try testing.expectEqual(@as(u16, 65535), set[1].cnt2);
}
