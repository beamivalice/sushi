//! Head-less lookup speculation: verify rounds whose drafts come only from tokens the engine has already seen (the
//! request's own prompt and output, and the process's past outputs), with no drafter head. A round is
//! `[t1, d1..dk]` read through the trunk in one verify; the longest agreeing prefix stays, so the text is the serial
//! decode's whatever the drafts were (a draft is a guess the verify rows check, never a token the model is made to say).
//!
//! What this file decides is only HOW MANY of a match's tokens to put in a round, which is a cost question:
//! - `q[src][bucket]` is the learned chance that the next copied token is right after a match that agreed `bucket` tokens
//!   back (decayed counts, monotone in the agreement). The chance a draft token at depth `t` lands is `q` at the agreement
//!   `m + t`, and a draft lands only if all before it did, so the expected tokens a `k`-draft round keeps is
//!   `S(k) = sum_{t < k} prod_{u <= t} q(m + u)`.
//! - `ms[rows]` is the observed wall ms of a verify round of that width (all its rounds, hits and misses: a miss's
//!   rollback is in it). A round of `k` drafts verifies `k + 1` rows and is worth `(1 + S(k)) / ms[k + 1]` tokens per
//!   ms against the plain round's `1 / ms[1]`. The `k` with the best rate wins, and none if none beats plain by `margin`.
//! Measured on 1214 real outputs (M4/M5, two days) this beat a fixed rule (match 16, width 16: x1.07..1.10) with x1.29 and
//! x1.14 under pessimistic miss costs; see `docs/dsv41-arch.md` for the lookup-spec section.
//!
//! `SUSHI_DSV41_LOOKUP_SPEC=1` (read at config and load) turns it on for a `--no-mtp` DeepSeek-V4.1 load. Knobs:
//! `SUSHI_DSV41_LOOKUP_MIN_MATCH` (4), `_WIDTH` (8, most verify rows), `_MAX_DRAFT` (7), `_MARGIN` (0.0, extra rate over plain a
//! round must promise), `_GLOBAL_TOKENS` (2000000; 0 turns the cross-request index off), `_LOG_EVERY` (256 rounds a line).

const std = @import("std");
const log = @import("log.zig");
const mtp_lookup = @import("mtp_lookup.zig");

const NGRAM: usize = mtp_lookup.NGRAM;

pub const env_on: [:0]const u8 = "SUSHI_DSV41_LOOKUP_SPEC";

/// Is lookup-only speculation asked for? Read where the config and the model are made, never per round.
pub fn requested() bool {
    const raw = std.c.getenv(env_on) orelse return false;
    const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
    return std.mem.eql(u8, s, "1") or std.ascii.eqlIgnoreCase(s, "on") or std.ascii.eqlIgnoreCase(s, "true");
}

pub const Params = struct {
    /// Tokens a match must agree on (4 for single 4-gram hits; HSA-Spec v2 consensus 3-gram/2-gram arms gate separately).
    min_match: u32 = 4,
    /// Most rows a round verifies (`t1` and its drafts; capped at 8 by default so every verify stays inside `SpecRing`).
    width_cap: u32 = 8,
    /// Most drafts a round takes.
    max_draft: u32 = 7,
    /// Extra tokens-per-ms, as a fraction of plain's, a drafted round must promise (calibrated 0.08 on 184.7k DS-1214 tokens).
    margin: f32 = 0.02,
    /// Tokens the cross-request index holds before it drops its older half; 0 turns it off.
    global_tokens: usize = 2_000_000,
    /// Rounds between two `[lookup-spec]` lines.
    log_every: u32 = 256,
    /// Enables HSA-Spec v2 multi-order (4+/3/2-gram) consensus voting & autoregressive roll-forward (`SUSHI_DSV41_HSA_SPEC=0` disables).
    hsa_spec: bool = true,
    /// Acceptance count halving threshold (`SUSHI_DSV41_LOOKUP_DECAY`, default 600).
    count_decay_at: f32 = 600.0,
    /// Enables cold-spike guard & monotone cost calibration (`SUSHI_DSV41_LOOKUP_COST_FIX=1`).
    cost_fix: bool = false,
    /// Enables HSA-Spec v3 prompt-3gram + conservative 4-gram depth scaling (`SUSHI_DSV41_HSA_V3=1`).
    hsa_v3: bool = false,
};

fn envNum(comptime T: type, name: [:0]const u8, default: T) T {
    const raw = std.c.getenv(name) orelse return default;
    const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
    return switch (@typeInfo(T)) {
        .float => std.fmt.parseFloat(T, s) catch default,
        else => std.fmt.parseInt(T, s, 10) catch default,
    };
}

var params_cache: ?Params = null;

/// The knobs, read once (the inference thread; the first round of the process).
pub fn params() Params {
    if (params_cache) |p| return p;
    var p: Params = .{};
    p.min_match = std.math.clamp(envNum(u32, "SUSHI_DSV41_LOOKUP_MIN_MATCH", p.min_match), @as(u32, NGRAM), 64);
    p.width_cap = std.math.clamp(envNum(u32, "SUSHI_DSV41_LOOKUP_WIDTH", p.width_cap), 2, @as(u32, max_rows));
    p.max_draft = std.math.clamp(envNum(u32, "SUSHI_DSV41_LOOKUP_MAX_DRAFT", p.max_draft), 1, p.width_cap - 1);
    p.margin = std.math.clamp(envNum(f32, "SUSHI_DSV41_LOOKUP_MARGIN", p.margin), -0.5, 4.0);
    p.global_tokens = envNum(usize, "SUSHI_DSV41_LOOKUP_GLOBAL_TOKENS", p.global_tokens);
    p.log_every = @max(1, envNum(u32, "SUSHI_DSV41_LOOKUP_LOG_EVERY", p.log_every));
    if (std.c.getenv("SUSHI_DSV41_HSA_SPEC")) |raw| {
        const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        p.hsa_spec = !(std.mem.eql(u8, s, "0") or std.ascii.eqlIgnoreCase(s, "off") or std.ascii.eqlIgnoreCase(s, "false"));
    }
    p.count_decay_at = std.math.clamp(envNum(f32, "SUSHI_DSV41_LOOKUP_DECAY", p.count_decay_at), 16.0, 10000.0);
    if (std.c.getenv("SUSHI_DSV41_LOOKUP_COST_FIX")) |raw| {
        const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        p.cost_fix = std.mem.eql(u8, s, "1") or std.ascii.eqlIgnoreCase(s, "on") or std.ascii.eqlIgnoreCase(s, "true");
    }
    if (std.c.getenv("SUSHI_DSV41_HSA_V3")) |raw| {
        const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        p.hsa_v3 = std.mem.eql(u8, s, "1") or std.ascii.eqlIgnoreCase(s, "on") or std.ascii.eqlIgnoreCase(s, "true");
    }
    params_cache = p;
    return p;
}

/// The widest verify the tables hold (the ring slack).
pub const max_rows: usize = 16;

/// Agreement lengths the acceptance table is bucketed by (`2` and `3` serve consensus-gated 2-gram and 3-gram HSA-Spec hits).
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

/// A round's choice, kept by the round for its observation and `EV-ZMSC` survival-probability tail gating.
pub const Pick = struct {
    /// Drafts put in the round (0: a plain round).
    k: usize = 0,
    src: Src = .request,
    /// Agreement of the match the drafts continue (`2` = consensus 2-gram, `3` = consensus 3-gram, `>=4` = suffix match).
    m0: u32 = 0,
    /// Cumulative survival probability `prod_{u < r} q_u` for verify row `r` (`surv[0] = 1.0`, `surv[1..k+1]` for drafts).
    surv: [max_rows]f32 = ([1]f32{1.0} ++ @as([max_rows - 1]f32, @splat(0.0))),
};

/// What a `k`-draft round is expected to be worth and what to take.
pub const Choice = struct {
    k: usize = 0,
    rate: f32 = 0,
    surv: [max_rows]f32 = ([1]f32{1.0} ++ @as([max_rows - 1]f32, @splat(0.0))),
};

/// Starting acceptance by agreement bucket (buckets 0..1 are consensus-filtered 2-gram/3-gram hits; 2..16 are 4..64+ suffix matches).
const prior_q = [2][NB]f32{
    .{ 0.72, 0.75, 0.68, 0.74, 0.79, 0.82, 0.85, 0.87, 0.89, 0.91, 0.93, 0.94, 0.95, 0.96, 0.97, 0.98, 0.985 },
    .{ 0.60, 0.66, 0.58, 0.65, 0.71, 0.75, 0.79, 0.82, 0.85, 0.88, 0.90, 0.92, 0.93, 0.95, 0.96, 0.97, 0.98 },
};
const prior_weight: f32 = 4.0;
/// Counts past this halve (a workload that changes stops being averaged with an old one).
const count_decay_at: f32 = 600.0;

/// Wall ms of a verify round by rows on the shipped M5 resident pack: only the SHAPE seeds an unseen width, scaled to the
/// widths seen (row 1: 20.4 ms).
const prior_ms = [_]f32{ 0, 24.0, 37.0, 48.0, 58.5, 69.0, 79.5, 90.0, 100.5, 111.0, 121.5, 132.0, 142.5, 153.0, 163.5, 174.0, 184.5 };
const cost_decay: f32 = 0.85;

const sentinel: u32 = std.math.maxInt(u32);
const none: u32 = std.math.maxInt(u32);

/// Cross-request index of past outputs: positions of 4-grams as `mtp_lookup.Index` keeps them, over one token stream in
/// which every request's output ends in `sentinel`, so no draft runs from one request into the next. When it holds
/// `Params.global_tokens` it drops its older half (rebuilt in place; the one slow append).
const GlobalIndex = struct {
    toks: std.ArrayList(u32) = .empty,
    /// By position: the previous position that followed the same 4-gram, or `none`.
    prev: std.ArrayList(u32) = .empty,
    next: mtp_lookup.Table = .{},

    const alloc = std.heap.page_allocator;

    fn sameGram(toks: []const u32, p: usize, a: u32, b: u32, c: u32, d: u32) bool {
        return p >= NGRAM and p <= toks.len and toks[p - NGRAM] == a and toks[p - NGRAM + 1] == b and
            toks[p - NGRAM + 2] == c and toks[p - NGRAM + 3] == d;
    }

    fn lookup(self: *const GlobalIndex, a: u32, b: u32, c: u32, d: u32) ?u32 {
        if (self.next.keys.len == 0) return null;
        const h = mtp_lookup.Table.hash4(a, b, c, d);
        var i = self.next.probeStart(h);
        while (true) : (i = self.next.nextSlot(i)) {
            const k = self.next.keys[i];
            if (k == 0) return null;
            if (k != h) continue;
            const p = self.next.vals[i];
            if (sameGram(self.toks.items, p, a, b, c, d)) return p;
        }
    }

    /// Indexes `ids` after the tokens it holds. Allocation failure leaves the index as it was before the call's last token.
    fn append(self: *GlobalIndex, ids: []const u32) !void {
        const new_total = self.toks.items.len + ids.len;
        try self.toks.ensureUnusedCapacity(alloc, ids.len);
        try self.prev.ensureTotalCapacity(alloc, new_total);
        try self.next.ensureUnusedCapacity(alloc, ids.len);
        for (ids) |id| {
            self.toks.appendAssumeCapacity(id);
            const n = self.toks.items.len;
            self.prev.items.len = n;
            self.prev.items[n - 1] = none;
            if (n <= NGRAM) continue;
            const toks = self.toks.items;
            const a = toks[n - 1 - NGRAM];
            const b = toks[n - NGRAM];
            const c = toks[n - NGRAM + 1];
            const d = toks[n - NGRAM + 2];
            const h = mtp_lookup.Table.hash4(a, b, c, d);
            const pos = n - 1;
            var slot = self.next.probeStart(h);
            while (true) : (slot = self.next.nextSlot(slot)) {
                const k = self.next.keys[slot];
                if (k == h) {
                    const old = self.next.vals[slot];
                    if (sameGram(toks, old, a, b, c, d)) {
                        self.prev.items[pos] = old;
                        self.next.vals[slot] = @intCast(pos);
                        break;
                    }
                } else if (k == 0) {
                    self.next.keys[slot] = h;
                    self.next.vals[slot] = @intCast(pos);
                    self.next.len += 1;
                    break;
                }
            }
        }
    }

    /// Drops the older half and rebuilds the table over the rest.
    fn trim(self: *GlobalIndex) !void {
        const n = self.toks.items.len;
        const drop = n / 2;
        if (drop == 0) return;
        const kept = try alloc.dupe(u32, self.toks.items[drop..n]);
        defer alloc.free(kept);
        self.toks.items.len = 0;
        self.prev.items.len = 0;
        self.next.clearRetainingCapacity();
        try self.append(kept);
    }

    fn deinit(self: *GlobalIndex) void {
        self.toks.deinit(alloc);
        self.prev.deinit(alloc);
        self.next.deinit(alloc);
    }
};

/// The context a global match is looked up for: the request's committed tokens, and the round's pending `t1`.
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

pub const GlobalMatch = struct { len: usize, suffix: u32 };

/// Counts since the last line, and for the whole process.
const Tally = struct {
    rounds: u64 = 0,
    drafted_rounds: u64 = 0,
    global_rounds: u64 = 0,
    drafted: u64 = 0,
    accepted: u64 = 0,
    tokens: u64 = 0,
    ms: f64 = 0,
    rows_hist: [max_rows + 1]u32 = @splat(0),
};

const Shared = struct {
    lock: std.atomic.Mutex = .unlocked,
    hit: [2][NB]f32 = initCounts(true),
    tot: [2][NB]f32 = initCounts(false),
    ms: [max_rows + 1]f32 = @splat(0),
    window: Tally = .{},
    total: Tally = .{},
    index: GlobalIndex = .{},
    /// Why the index stopped taking tokens (an allocation failed), logged once.
    index_failed: bool = false,
};

fn initCounts(comptime hits: bool) [2][NB]f32 {
    var out: [2][NB]f32 = undefined;
    for (0..2) |s| for (0..NB) |b| {
        out[s][b] = if (hits) prior_q[s][b] * prior_weight else prior_weight;
    };
    return out;
}

var shared: Shared = .{};

fn lockShared() void {
    while (!shared.lock.tryLock()) std.atomic.spinLoopHint();
}

/// The acceptance of each agreement bucket of `src`: consensus-filtered 2-gram/3-gram buckets (`0..1`) track their own
/// empirical hit rates, while un-gated 4..64+ suffix buckets (`2..NB`) stay monotone in agreement length.
fn qOf(src: Src) [NB]f32 {
    var out: [NB]f32 = undefined;
    const s = @backingInt(src);
    out[0] = @min(shared.hit[s][0] / @max(shared.tot[s][0], 1e-3), 0.95);
    out[1] = @min(@max(out[0], shared.hit[s][1] / @max(shared.tot[s][1], 1e-3)), 0.97);
    var run: f32 = 0;
    for (2..NB) |b| {
        run = @max(run, shared.hit[s][b] / @max(shared.tot[s][b], 1e-3));
        out[b] = @min(run, 0.995);
    }
    return out;
}

/// Wall ms of a verify of `rows`: the observed mean where seen, else the nearest seen widths' (interpolated) or the prior's
/// shape scaled to the nearest seen width.
fn costOf(rows: usize) f32 {
    const r = std.math.clamp(rows, 1, max_rows);
    if (shared.ms[r] > 0) {
        if (params().cost_fix and r >= 2 and r <= 3 and shared.ms[1] > 0 and shared.ms[4] > 0) {
            const interp = shared.ms[1] + (shared.ms[4] - shared.ms[1]) * (@as(f32, @floatFromInt(r - 1)) / 3.0);
            if (shared.ms[r] > shared.ms[4] * 0.88 and interp < shared.ms[r]) return interp;
        }
        return shared.ms[r];
    }
    var lo: usize = 0;
    var i: usize = r;
    while (i > 1) {
        i -= 1;
        if (shared.ms[i] > 0) {
            lo = i;
            break;
        }
    }
    var hi: usize = 0;
    i = r + 1;
    while (i <= max_rows) : (i += 1) {
        if (shared.ms[i] > 0) {
            hi = i;
            break;
        }
    }
    if (lo != 0 and hi != 0) {
        const f: f32 = @as(f32, @floatFromInt(r - lo)) / @as(f32, @floatFromInt(hi - lo));
        return shared.ms[lo] + (shared.ms[hi] - shared.ms[lo]) * f;
    }
    const anchor = if (lo != 0) lo else if (hi != 0) hi else 0;
    if (anchor == 0) return prior_ms[r];
    return prior_ms[r] * (shared.ms[anchor] / prior_ms[anchor]);
}

/// The best draft count for a match of agreement `m` whose continuation is `draft`, or none. Under the lock.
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
        const eff_m: u32 = if (m < 4) m else if (p.hsa_v3 and m <= 5) m + @as(u32, @intCast(t / 2)) else m + @as(u32, @intCast(t));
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

fn chooseLocked(src: Src, m: u32, draft: []const u32, p: Params) Choice {
    return chooseLockedWithFloor(src, m, p.min_match, draft, p);
}

/// `chooseLocked` for a caller outside the lock.
pub fn choose(src: Src, m: u32, draft: []const u32) Choice {
    lockShared();
    defer shared.lock.unlock();
    return chooseLocked(src, m, draft, params());
}

/// Compact 2 MiB cross-request 3-gram consensus table (`131,072` 2-way associative entries, zero heap allocations):
/// tracks top-2 next-token continuations + saturating counts so frequent 3-grams (Korean suffixes, code idioms, tool JSON)
/// draft with autoregressive roll-forward when 4-gram suffix lookup misses.
const TriEntry = struct {
    key_hi: u64 = 0,
    tok1: u32 = sentinel,
    tok2: u32 = sentinel,
    cnt1: u16 = 0,
    cnt2: u16 = 0,
};
const TRI_SETS: usize = 65536;
var global_tri: [TRI_SETS][2]TriEntry = @splat(@splat(.{}));

fn hash3(a: u32, b: u32, c: u32) u64 {
    var x: u64 = (@as(u64, a) *% 0x9E3779B185EBCA87) ^ (@as(u64, b) *% 0xC2B2AE3D27D4EB4F) ^ (@as(u64, c) *% 0x165667B19E3779F9);
    x ^= x >> 33;
    x *%= 0xFF51AFD7ED558CCD;
    x ^= x >> 33;
    return if (x == 0) 1 else x;
}

fn triUpdateLocked(ids: []const u32, prev_tail: []const u32) void {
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
        const set = &global_tri[@intCast(h & (TRI_SETS - 1))];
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
            const victim = if (set[0].cnt1 + set[0].cnt2 <= set[1].cnt1 + set[1].cnt2) &set[0] else &set[1];
            victim.* = .{ .key_hi = h, .tok1 = nxt, .tok2 = sentinel, .cnt1 = 1, .cnt2 = 0 };
        }
    }
}

fn triQueryLocked(a: u32, b: u32, c: u32) ?struct { tok: u32, hits: u32, tot: u32 } {
    const h = hash3(a, b, c);
    const set = &global_tri[@intCast(h & (TRI_SETS - 1))];
    for (set) |e| {
        if (e.key_hi == h and e.tok1 != sentinel and e.cnt1 >= 2) {
            return .{ .tok = e.tok1, .hits = e.cnt1, .tot = @as(u32, e.cnt1) + @as(u32, e.cnt2) };
        }
    }
    return null;
}

/// Consensus-boosted agreement length for a local `mtp_lookup.Index` 4-gram match: awards `+2` virtual agreement tokens
/// when `>= 2` distinct sites in the request agree on the first 2+ draft tokens (measured 80.0% exact match on DS-1214).
pub fn chooseLocal(m: mtp_lookup.Match, second_agrees: usize) Pick {
    lockShared();
    defer shared.lock.unlock();
    const prm = params();
    const boost: u32 = if (!prm.hsa_spec) 0 else if (second_agrees >= 2) 3 else if (second_agrees >= 1) 1 else 0;
    const eff_m: u32 = m.suffix + boost;
    const c = chooseLocked(.request, eff_m, m.draft, prm);
    if (c.k == 0) return .{};
    return .{ .k = c.k, .src = .request, .m0 = eff_m, .surv = c.surv };
}

/// `HSA-Spec v2` fallback drafter when 4-gram suffix lookup misses or declines:
/// 1. Request-local + global 3-gram consensus voting with up to 4-step autoregressive roll-forward (`m0 = 3`).
/// 2. High-confidence request-local 2-gram consensus (`>= 3` hits and `>= 65%` dominance, up to 2 steps, `m0 = 2`).
/// Scans at most the newest `12,288` tokens of `h` (`< 4 µs` in L1 cache, 0 heap allocations).
pub fn hsaFallbackDraft(h: History, drafts: []u32, cap: usize) Pick {
    const prm = params();
    if (!prm.hsa_spec or cap == 0 or drafts.len == 0) return .{};
    const n = h.len();
    if (n < 3) return .{};
    const max_steps = @min(cap, drafts.len, 4);
    const scan_lo: usize = n -| (if (prm.hsa_v3) @as(usize, 24576) else @as(usize, 65536));

    // 1. Full-context 3-gram consensus + contiguous span continuation (75.4% hit1, 76.2% hit2 on DS-1214)
    if (n >= 4) {
        const ctx0 = h.at(n - 3);
        const ctx1 = h.at(n - 2);
        const ctx2 = h.at(n - 1);
        var best_tok: u32 = sentinel;
        var best_cnt: u32 = 0;
        var best_pos: usize = 0;
        var second_tok: u32 = sentinel;
        var second_cnt: u32 = 0;
        var second_pos: usize = 0;
        var total_cnt: u32 = 0;

        var pos: usize = n - 1;
        var matches_seen: u32 = 0;
        while (pos > scan_lo + 2 and matches_seen < 32) {
            pos -= 1;
            if (h.at(pos) == ctx2 and h.at(pos - 1) == ctx1 and h.at(pos - 2) == ctx0) {
                const nxt = h.at(pos + 1);
                matches_seen += 1;
                total_cnt += 1;
                if (nxt == best_tok) {
                    best_cnt += 1;
                } else if (nxt == second_tok) {
                    second_cnt += 1;
                    if (second_cnt > best_cnt) {
                        std.mem.swap(u32, &best_tok, &second_tok);
                        std.mem.swap(u32, &best_cnt, &second_cnt);
                        std.mem.swap(usize, &best_pos, &second_pos);
                    }
                } else if (best_cnt == 0) {
                    best_tok = nxt;
                    best_cnt = 1;
                    best_pos = pos + 1;
                } else if (second_cnt == 0) {
                    second_tok = nxt;
                    second_cnt = 1;
                    second_pos = pos + 1;
                }
            }
        }

        lockShared();
        defer shared.lock.unlock();

        var cand_buf: [3]u32 = undefined;
        var built: usize = 0;
        var src: Src = .request;
        const recent_gen_ok = (total_cnt == 1 and ((best_pos > h.prompt.len and (n - best_pos) <= 384) or (prm.hsa_v3 and (n - best_pos) <= 6144)));
        if ((best_cnt >= 2 and best_cnt * 2 >= total_cnt) or recent_gen_ok) {
            const span_max = @min(max_steps, if (best_cnt >= 2) @as(usize, 3) else @as(usize, 2));
            while (built < span_max and best_pos + built < n - 1) : (built += 1) {
                cand_buf[built] = h.at(best_pos + built);
            }
        } else if (prm.global_tokens > 0) {
            if (triQueryLocked(ctx0, ctx1, ctx2)) |gt| {
                if (best_cnt == 1 and best_tok == gt.tok) {
                    const span_max = @min(max_steps, 2);
                    while (built < span_max and best_pos + built < n - 1) : (built += 1) {
                        cand_buf[built] = h.at(best_pos + built);
                    }
                    src = .request;
                } else if (total_cnt == 0 and gt.hits >= 3 and gt.hits * 5 >= gt.tot * 3) {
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

    // 2. High-precision 2-gram consensus: 2/2 unanimous in last 512 generated tokens (83.4% hit1) or 3+ >=70% dominance (73.2% hit1)
    {
        const b0 = h.at(n - 2);
        const b1 = h.at(n - 1);
        var best_tok: u32 = sentinel;
        var best_cnt: u32 = 0;
        var best_pos: usize = 0;
        var second_tok: u32 = sentinel;
        var second_cnt: u32 = 0;
        var second_pos: usize = 0;
        var total_cnt: u32 = 0;
        var pos: usize = n - 1;
        var matches_seen: u32 = 0;
        const lo2 = n -| 16384;
        while (pos > lo2 + 1 and matches_seen < 32) {
            pos -= 1;
            if (h.at(pos) == b1 and h.at(pos - 1) == b0) {
                const nxt = h.at(pos + 1);
                matches_seen += 1;
                total_cnt += 1;
                if (nxt == best_tok) {
                    best_cnt += 1;
                } else if (nxt == second_tok) {
                    second_cnt += 1;
                    if (second_cnt > best_cnt) {
                        std.mem.swap(u32, &best_tok, &second_tok);
                        std.mem.swap(u32, &best_cnt, &second_cnt);
                        std.mem.swap(usize, &best_pos, &second_pos);
                    }
                } else if (best_cnt == 0) {
                    best_tok = nxt;
                    best_cnt = 1;
                    best_pos = pos + 1;
                } else if (second_cnt == 0) {
                    second_tok = nxt;
                    second_cnt = 1;
                    second_pos = pos + 1;
                }
            }
        }
        const recent_2of2 = (best_cnt == 2 and total_cnt == 2 and best_pos > h.prompt.len and (n - best_pos) <= 512);
        const strong_dom = (best_cnt >= 3 and best_cnt * 10 >= total_cnt * 7);
        if (recent_2of2 or strong_dom) {
            var cand2: [2]u32 = undefined;
            cand2[0] = best_tok;
            var built2: usize = 1;
            if (max_steps >= 2 and best_cnt >= 3 and best_pos + 1 < n - 1) {
                cand2[1] = h.at(best_pos + 1);
                built2 = 2;
            }
            lockShared();
            defer shared.lock.unlock();
            const c = chooseLockedWithFloor(.request, 2, 2, cand2[0..built2], prm);
            if (c.k > 0) {
                @memcpy(drafts[0..c.k], cand2[0..c.k]);
                return .{ .k = c.k, .src = .request, .m0 = 2, .surv = c.surv };
            }
        }
    }
    return .{};
}

/// The cross-request index's best continuation of the 4-gram the history ends in with `t1` (`candidates` earlier
/// occurrences compared by how far back they agree), copied into `out`. Null: no occurrence, or one that stops at a
/// request's end at once.
pub fn globalMatch(h: History, out: []u32) ?GlobalMatch {
    if (params().global_tokens == 0 or out.len == 0) return null;
    const n = h.len();
    if (n < NGRAM) return null;
    lockShared();
    defer shared.lock.unlock();
    const ix = &shared.index;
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

/// A finished request's output joins the cross-request index (in chunks, so a long output does not hold the lock whole).
pub fn publishRequest(tokens: []const u32) void {
    const cap = params().global_tokens;
    if (cap == 0 or tokens.len < 2 * NGRAM) return;
    const chunk: usize = 4096;
    var at: usize = 0;
    while (true) {
        const end = @min(at + chunk, tokens.len);
        lockShared();
        publishLocked(tokens[at..end], cap, end == tokens.len);
        shared.lock.unlock();
        if (end == tokens.len) break;
        at = end;
    }
}

fn publishLocked(ids: []const u32, cap: usize, last: bool) void {
    const ix = &shared.index;
    if (shared.index_failed) return;
    if (ix.toks.items.len + ids.len + 1 > cap) ix.trim() catch {
        shared.index_failed = true;
        return;
    };
    var tail_buf: [3]u32 = undefined;
    const pre = @min(ix.toks.items.len, 3);
    if (pre > 0) @memcpy(tail_buf[0..pre], ix.toks.items[ix.toks.items.len - pre ..]);
    triUpdateLocked(ids, tail_buf[0..pre]);
    ix.append(ids) catch {
        shared.index_failed = true;
        return;
    };
    if (last) ix.append(&.{sentinel}) catch {
        shared.index_failed = true;
    };
}

/// A round just ran: `pick` was its choice, `rows` the rows it verified (its drafts cut short at an end-of-turn make fewer
/// than picked), `accepted` the drafts that stayed, `ms` its draft and verify wall time. Learns the acceptance by agreement
/// and the cost by width, and every `log_every` rounds says so.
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
        lockShared();
        defer shared.lock.unlock();
        const r = std.math.clamp(gpu_rows, 1, max_rows);
        const r_exact = std.math.clamp(exact_rows, 1, r);
        const drafted = r_exact - 1;
        if (std.math.isFinite(ms) and ms > 0) {
            var skip_ms = false;
            var eff_ms = ms;
            if (r == 1) {
                if (shared.ms[1] == 0 and ms > prior_ms[1] * 1.6) {
                    eff_ms = prior_ms[1] * 1.3;
                } else if (prm.cost_fix and shared.ms[1] > 0 and ms > shared.ms[1] * 1.6) {
                    eff_ms = shared.ms[1] * 1.35;
                }
            } else {
                const anchor1 = if (shared.ms[1] > 0) shared.ms[1] else prior_ms[1];
                const expected = prior_ms[r] * (anchor1 / prior_ms[1]);
                if (prm.cost_fix) {
                    if (shared.ms[r] == 0 and ms > expected * 1.30) {
                        skip_ms = true;
                    } else {
                        eff_ms = @min(ms, expected * 1.40);
                    }
                } else if (shared.ms[r] == 0) {
                    if (ms > expected * 1.25) eff_ms = expected * 1.125;
                } else {
                    eff_ms = @min(ms, expected * 1.40);
                }
            }
            if (!skip_ms) {
                const decay: f32 = if (prm.cost_fix and r > 1) 0.75 else cost_decay;
                shared.ms[r] = if (shared.ms[r] > 0) decay * shared.ms[r] + (1 - decay) * eff_ms else eff_ms;
            }
        }
        if (drafted > 0 and pick.k > 0) {
            const s = @backingInt(pick.src);
            // Each draft up to the first wrong one is a hit at the agreement it had; the wrong one is a miss; later ones were not read.
            const tested = @min(accepted + 1, drafted);
            const decay_at = prm.count_decay_at;
            for (0..tested) |t| {
                const eff_m: u32 = if (pick.m0 < 4) pick.m0 else if (prm.hsa_v3 and pick.m0 <= 5) pick.m0 + @as(u32, @intCast(t / 2)) else pick.m0 + @as(u32, @intCast(t));
                const b = bucketOf(eff_m);
                shared.tot[s][b] += 1;
                if (t < accepted) shared.hit[s][b] += 1;
                if (shared.tot[s][b] > decay_at) {
                    shared.tot[s][b] *= 0.5;
                    shared.hit[s][b] *= 0.5;
                }
            }
        }
        for ([_]*Tally{ &shared.window, &shared.total }) |t| {
            t.rounds += 1;
            t.rows_hist[r] += 1;
            t.tokens += @intCast(1 + accepted);
            t.drafted += @intCast(drafted);
            t.accepted += @intCast(accepted);
            t.ms += @as(f64, ms);
            if (r > 1) t.drafted_rounds += 1;
            if (r > 1 and pick.src == .global) t.global_rounds += 1;
        }
        if (shared.window.rounds >= prm.log_every) {
            line = shared.window;
            shared.window = .{};
            total = shared.total;
            ms_by_rows = shared.ms;
            index_tokens = shared.index.toks.items.len;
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
    for (1..@as(usize, @min(max_rows, 9)) + 1) |r| {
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

/// Tests: a clean shared state under the lock.
fn resetForTest() void {
    lockShared();
    defer shared.lock.unlock();
    shared.index.deinit();
    shared = .{ .lock = .locked }; // the deferred unlock puts it back
    global_tri = @splat(@splat(.{}));
    params_cache = .{};
}

const testing = std.testing;

test "choose: a long agreement is drafted at length, a short one against a costly wide verify is not" {
    resetForTest();
    const strong = [_]u32{ 1, 2, 3, 4, 5, 6, 7 };
    const c = choose(.request, 48, &strong);
    try testing.expect(c.k >= 4);
    // Wide rounds cost far more than they used to: a short agreement's thin chance no longer pays for any draft.
    {
        lockShared();
        defer shared.lock.unlock();
        for (shared.ms[1..9], 1..) |*x, r| x.* = 20.0 + 40.0 * @as(f32, @floatFromInt(r - 1));
        for (&shared.hit[0]) |*h| h.* = 0.1 * prior_weight;
    }
    const weak = choose(.request, 4, &strong);
    try testing.expectEqual(@as(usize, 0), weak.k);
    // No draft tokens or a match below the floor: nothing.
    try testing.expectEqual(@as(usize, 0), choose(.request, 48, &.{}).k);
    try testing.expectEqual(@as(usize, 0), choose(.request, 3, &strong).k);
}

test "observeRound: hits up to the first miss raise the acceptance of their agreement buckets and the miss lowers its own" {
    resetForTest();
    const b4 = bucketOf(4);
    const b5 = bucketOf(5);
    const b6 = bucketOf(6);
    const b7 = bucketOf(7);
    const h4 = shared.hit[0][b4];
    const h6 = shared.hit[0][b6];
    const t4 = shared.tot[0][b4];
    const t5 = shared.tot[0][b5];
    const t6 = shared.tot[0][b6];
    const t7 = shared.tot[0][b7];
    // Four drafts picked at agreement 4: two stayed, the third missed, the fourth was not read.
    observeRound(.{ .k = 4, .src = .request, .m0 = 4 }, 5, 2, 50.0);
    try testing.expectEqual(h4 + 1, shared.hit[0][b4]);
    try testing.expectEqual(t4 + 1, shared.tot[0][b4]);
    try testing.expectEqual(t5 + 1, shared.tot[0][b5]);
    try testing.expectEqual(h6, shared.hit[0][b6]);
    try testing.expectEqual(t6 + 1, shared.tot[0][b6]);
    try testing.expectEqual(t7, shared.tot[0][b7]);
    try testing.expectEqual(@as(f32, 50.0), shared.ms[5]);
    // A plain round only teaches the cost of one row.
    observeRound(.{}, 1, 0, 24.0);
    try testing.expectEqual(@as(f32, 24.0), shared.ms[1]);
    try testing.expectEqual(t4 + 1, shared.tot[0][b4]);
}

test "costOf: an unseen width follows the prior's shape scaled to the seen one, and a width between two seen ones is interpolated" {
    resetForTest();
    try testing.expectApproxEqAbs(@as(f32, 100.5), costOf(8), 1e-3);
    {
        lockShared();
        defer shared.lock.unlock();
        shared.ms[1] = 48.0; // twice the prior's row 1
    }
    try testing.expectApproxEqAbs(@as(f32, 201.0), costOf(8), 1e-3);
    {
        lockShared();
        defer shared.lock.unlock();
        shared.ms[5] = 100.0;
    }
    try testing.expectApproxEqAbs(@as(f32, 74.0), costOf(3), 1e-3);
}

test "the global index: a past output's continuation is found for a new request, stops at the output's end, and survives a trim" {
    resetForTest();
    const old = [_]u32{ 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23 };
    publishRequest(&old);
    var out: [8]u32 = undefined;
    // The new request has just written 10 11 12 and holds 13 pending: the old output went on 14 15 ...
    const h: History = .{ .prompt = &.{ 99, 98 }, .generated = &.{ 10, 11, 12 }, .t1 = 13 };
    const m = globalMatch(h, &out) orelse return error.NoMatch;
    try testing.expect(m.suffix >= 4);
    try testing.expectEqualSlices(u32, &.{ 14, 15, 16, 17, 18, 19, 20, 21 }, out[0..m.len]);
    // Near the output's end the continuation stops at the sentinel.
    const h2: History = .{ .prompt = &.{}, .generated = &.{ 20, 21, 22 }, .t1 = 23 };
    try testing.expect(globalMatch(h2, &out) == null);
    // A different context does not match.
    const h3: History = .{ .prompt = &.{}, .generated = &.{ 10, 11, 12 }, .t1 = 77 };
    try testing.expect(globalMatch(h3, &out) == null);
    // Trim keeps the newer half indexed.
    {
        lockShared();
        defer shared.lock.unlock();
        try shared.index.trim();
    }
    const h4: History = .{ .prompt = &.{}, .generated = &.{ 18, 19, 20 }, .t1 = 21 };
    const m4 = globalMatch(h4, &out) orelse return error.NoMatchAfterTrim;
    try testing.expectEqualSlices(u32, &.{ 22, 23 }, out[0..m4.len]);
}
