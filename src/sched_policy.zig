//! The scheduler's decisions, apart from the slots and arrays they act on: which slots join a tick and in
//! which bucket, how a batched group is capped, the order pending requests admit in, the slot's end-state
//! transitions, and the interleave and idle-park arithmetic. Every function reads flags, counts and lengths
//! only, so the host tier runs them (`server-lifecycle.md#scheduler-policy`).

const std = @import("std");
const spec_kind = @import("spec_kind.zig");
const expectError = @import("test_expect.zig").expectError;
const testing = std.testing;

/// Slots one batched forward can carry; the tail decodes serial this tick.
/// 64 since the Qwen4 64-slot port (mlx-serve #1673): archs whose joined-row
/// kernels stop at 16/32 rows keep their own `row_cap` below this ceiling.
pub const MAX_BATCH_GROUP = 64;

/// A short prompt's burst prefill: what the pick needs to recognise one.
pub const BurstPrefillCand = struct {
    /// The request's first unit has not run yet.
    unstarted: bool,
    /// Prompt tokens not served from a hot-cache entry.
    uncached: usize,
    /// The request arrived first (admission order).
    arrival: u64,
};

/// The earliest-arrived unstarted short prompt of a burst, if any.
pub fn pickBurstPrefill(cands: []const BurstPrefillCand, decode_wait_ns: ?u64) ?usize {
    var best: ?usize = null;
    for (cands, 0..) |c, i| {
        if (!burstPrefillWins(c.unstarted, c.uncached, decode_wait_ns)) continue;
        const b = cands[
            best orelse {
                best = i;
                continue;
            }
        ];
        if (c.arrival < b.arrival) best = i;
    }
    return best;
}

/// A short prompt whose prefill fits this many tokens runs as one unit: it joins the decode set in one step.
pub const BURST_PREFILL_TOKENS: usize = 2048;

/// A stream decoding for this long without a tick is served before a further burst prefill, so a steady decode set
/// never starves behind a burst.
pub const BURST_DECODE_WAIT_NS: u64 = 150 * std.time.ns_per_ms;

/// Whether a queued short prompt preempts the decoding streams' share repayment: an unstarted prompt (no unit of it
/// ran yet) whose prefill fits one unit. Eight such prompts arriving together then all reach decode together instead
/// of staggering a repayment round each, which is the x8 worst-TTFT slope. A long prompt repays the share as before,
/// and the streams decoding are served once they waited `BURST_DECODE_WAIT_NS` so the burst never starves them.
pub fn burstPrefillWins(unstarted: bool, uncached_tokens: usize, decode_wait_ns: ?u64) bool {
    if (!unstarted or uncached_tokens > BURST_PREFILL_TOKENS) return false;
    if (decode_wait_ns) |wait| return wait < BURST_DECODE_WAIT_NS;
    return true;
}

/// The longest a round the MTP planner chooses may hold a row's next token back, in ms, read against the round's
/// measured upper bound (`engine-mtp.md#batched-mtp`). A probe with no standing price may pass it, and a prefill
/// unit's width is its arch's own, fixed at load.
pub const STALL_CEILING_MS: f32 = 250;

pub const SlotState = enum { pending_prefill, decoding, finished, errored };

/// The state `markFinished` moves a slot to; null when it already finished (idempotent). An earlier error does not block it.
pub fn finishState(finished: bool) ?SlotState {
    return if (finished) null else .finished;
}

/// `markError` latches only on a slot that has not ended, whichever way.
pub fn errorLands(errored: bool, finished: bool) bool {
    return !(errored or finished);
}

/// A slot the tick loop still drives.
pub fn joinsTick(cancelled: bool, finished: bool, errored: bool) bool {
    return !(cancelled or finished or errored);
}

/// A cancel nothing else has ended yet.
pub fn cancelOpen(cancelled: bool, finished: bool, errored: bool) bool {
    return cancelled and !finished and !errored;
}

/// Until the inference thread has released it, a slot that has not ended keeps blocking exclusive
/// admission, cancelled or not.
pub fn holdsAdmission(finished: bool, errored: bool) bool {
    return !finished and !errored;
}

pub const BatchVerdict = enum {
    ok,
    spec_active,
    head_release_pending,
    grammar,
    forced_call,
    penalty,
    arch,
    pad_waste,
    row_cap,
    /// The model owns its decode state (`slotExclusiveDecode`): requests queue, never co-decode.
    exclusive,
};

/// What a slot's decode tick reads to decide whether it rides the batched kernel.
pub const BatchFacts = struct {
    /// Its next tick runs the regular (non-speculative) path: read from dispatch (`specTickMode`), never from
    /// the armed `enable_drafter` / `enable_mtp` flags.
    ticks_regular: bool,
    /// A module-head release is armed but not landed, so the slot still holds the head.
    release_pending: bool,
    grammar: bool,
    /// A forced call decides its own successor, and the batched tick samples every slot's.
    forced_call_pending: bool,
    penalty: bool,
    /// The transformer's batching answer, never a config compare; null when the slot has no transformer.
    model_batches: ?bool,
};

/// Why a slot does or does not ride the batched kernel, first match wins.
pub fn batchVerdictOf(f: BatchFacts) BatchVerdict {
    if (!f.ticks_regular) return .spec_active;
    if (f.release_pending) return .head_release_pending;
    if (f.grammar) return .grammar;
    if (f.forced_call_pending) return .forced_call;
    if (f.penalty) return .penalty;
    return if (f.model_batches orelse false) .ok else .arch;
}

/// How a slot is ticked while it speculates.
pub const TickClass = enum {
    /// Runs its round alone.
    none,
    /// Its MTP round may join the grouped verify, or drop to a plain batched tick when crowded.
    mtp_group,
    /// Decodes as a plain row of the grouped tick when its model has company.
    rows_company,
};

pub const TickBucket = enum { batch, mtp, rows, serial };

/// How many slots each bucket holds so far this tick.
pub const BucketFill = struct { batch: usize = 0, mtp: usize = 0, rows: usize = 0 };

/// Where a slot goes this tick. A full bucket sends the slot to the serial path.
pub fn bucketOf(why: BatchVerdict, cls: TickClass, fill: BucketFill) TickBucket {
    if (why == .ok and fill.batch < MAX_BATCH_GROUP) return .batch;
    if (why == .spec_active and cls == .mtp_group and fill.mtp < MAX_BATCH_GROUP) return .mtp;
    if (why == .spec_active and cls == .rows_company and fill.rows < MAX_BATCH_GROUP) return .rows;
    return .serial;
}

/// A crowd of MTP slots on one model beats its sub-grouped verify rounds with one plain batched tick when
/// it reaches the threshold and still fits the batch.
pub fn crowdFits(run: usize, threshold: usize, batch_n: usize) bool {
    return run >= threshold and batch_n + run <= MAX_BATCH_GROUP;
}

/// How many of a group's rows one batched forward takes: the arch's bound, where it declares one.
pub fn rowsKept(len: usize, row_cap: ?usize) usize {
    return @min(len, row_cap orelse MAX_BATCH_GROUP);
}

/// Items sorted by `model` pointer, so one model's slots run contiguously.
pub fn sortByModel(comptime T: type, items: []T) void {
    std.sort.pdq(T, items, {}, struct {
        fn lt(_: void, a: T, b: T) bool {
            return @intFromPtr(a.model) < @intFromPtr(b.model);
        }
    }.lt);
}

/// Moves the items `want` takes to the front, both parts in their order; returns how many it took. A permutation, so a
/// caller's slice still holds every item it held.
pub fn takeFront(comptime T: type, items: []T, ctx: anytype, comptime want: fn (@TypeOf(ctx), T) bool) usize {
    var taken: usize = 0;
    for (0..items.len) |i| {
        if (!want(ctx, items[i])) continue;
        std.mem.rotate(T, items[taken .. i + 1], i - taken);
        taken += 1;
    }
    return taken;
}

/// The end of the run that starts at `start` and shares its `model` (items sorted by it).
pub fn modelRunEnd(comptime T: type, items: []const T, start: usize) usize {
    var end = start + 1;
    while (end < items.len and items[end].model == items[start].model) end += 1;
    return end;
}

/// Stable ascending insertion sort of `items` by their parallel `keys`. Stable, since off a long-context trunk
/// the keys all tie and the order decides which slots fall out of the group.
pub fn sortByKeyStable(comptime T: type, items: []T, keys: []u32) void {
    var i: usize = 1;
    while (i < items.len) : (i += 1) {
        const item_i = items[i];
        const key_i = keys[i];
        var j = i;
        while (j > 0 and keys[j - 1] > key_i) : (j -= 1) {
            items[j] = items[j - 1];
            keys[j] = keys[j - 1];
        }
        items[j] = item_i;
        keys[j] = key_i;
    }
}

/// Batched decode pads every slot's KV to the group's LONGEST (`padAndStackBatchedKV`),
/// so the tensor it builds is `N x kv_max`, not `sum(kv_len)`. A group mixing one
/// 100k-token stream with three 1k ones therefore materializes ~100x the bytes the
/// short slots need on a long-context trunk, and NOTHING bills it: it is a per-tick
/// transient, invisible to `prefillTransientReserve` and to the load-time gate. An
/// uncatchable Metal OOM is the failure mode.
///
/// So the group is capped by PADDING WASTE, which is the quantity that actually hurts,
/// rather than by a length ratio: keep the largest prefix of the ascending-sorted
/// lengths whose padded tensor stays within `MAX_PAD_WASTE` of its useful bytes. The
/// slots that fall out are the LONGEST ones — the ones dominating kv_max — and they
/// decode serially this tick, so every slot still advances.
///
/// Returns how many of `kv_lens_asc` may batch together (0 or 1 = nobody batches).
/// The lengths are the arch's true attention KV length (`batchKvLenOf`), pre-tick counts,
/// so this is a heuristic bar on the padding the forward will build, not an accounting identity.
/// The padded tensor may be at most this multiple of the bytes the group
/// actually needs. It must stay BELOW 2.0 or a two-slot group can never be
/// vetoed: one 1-token slot beside one 200k slot pads to exactly 2x, which is
/// the worst case for N=2 and the pathological pair this cap exists for.
pub const MAX_PAD_WASTE: f64 = 1.5;

pub fn batchedKvKeepCount(kv_lens_asc: []const u32) usize {
    if (kv_lens_asc.len < 2) return 0;
    var k: usize = kv_lens_asc.len;
    while (k >= 2) : (k -= 1) {
        var sum: u64 = 0;
        for (kv_lens_asc[0..k]) |l| sum += l;
        if (sum == 0) return k; // nothing prefilled yet: no padding to waste
        const padded: f64 = @floatFromInt(@as(u64, k) * kv_lens_asc[k - 1]);
        if (padded <= MAX_PAD_WASTE * @as(f64, @floatFromInt(sum))) return k;
    }
    return 0;
}

/// The padding waste the whole group would pay; reported by the cap's log.
pub fn batchedPadWaste(kv_lens_asc: []const u32) f64 {
    var sum: u64 = 0;
    for (kv_lens_asc) |l| sum += l;
    if (sum == 0 or kv_lens_asc.len == 0) return 1.0;
    const padded: f64 = @floatFromInt(@as(u64, kv_lens_asc.len) * kv_lens_asc[kv_lens_asc.len - 1]);
    return padded / @as(f64, @floatFromInt(sum));
}

/// A group whose longest billed slot is at most this long pads a small tensor, and splitting it sends a slot
/// through a whole serial forward instead: under a gather arm every long slot bills at the indexer
/// budget, so a short sub-agent beside long streams reads as a 2x pad.
pub const PAD_FREE_KV: u32 = 4096;

/// The floor only engages once a slot holds this much context: below it the serial forward it saves is cheap.
pub const PAD_FREE_MIN_CTX: u32 = 131072;

/// `batchedKvKeepCount` for a group whose longest TRUE context is `ctx_max`.
pub fn groupKeepCount(kv_lens_asc: []const u32, ctx_max: u32) usize {
    if (kv_lens_asc.len >= 2 and ctx_max >= PAD_FREE_MIN_CTX and kv_lens_asc[kv_lens_asc.len - 1] <= PAD_FREE_KV) return kv_lens_asc.len;
    return batchedKvKeepCount(kv_lens_asc);
}

/// Pure core of `slotExclusiveDecode`. `model_owns_state` wins outright and is never
/// released; the head clause is a module-owned head, released for good once the
/// adaptive switch moved the slot to serial (`Generator.mtpModuleHeadReleased`).
pub fn headExclusiveFor(
    model_owns_state: bool,
    head_module_owned: bool,
    slot_enable_mtp: bool,
    head_released: bool,
) bool {
    if (model_owns_state) return true;
    if (!head_module_owned or !slot_enable_mtp) return false;
    return !head_released;
}

/// A slot whose drafter outranks the head (`specTickMode`) never touches the module-owned head.
pub fn slotDrivesHead(enable_mtp: bool, enable_drafter: bool, has_dflash: bool) bool {
    return enable_mtp and !(enable_drafter and has_dflash);
}

/// One pending-drain candidate (or live decoding slot), reduced to what
/// admission needs: an opaque model identity, the exclusive-decode bit, and
/// the model's concurrency and KV-token facts.
pub const AdmitCand = struct {
    model: usize,
    exclusive: bool,
    /// Live slots of this model that hold admission this tick (decoding,
    /// prefilling, or queued for cleanup and not freed).
    live: u32 = 0,
    /// Prompt + max_tokens of those live slots.
    reserved: u64 = 0,
    /// Tokens this model's retained hot-cache entries hold; counted only
    /// when `max_kv_tokens` is set.
    retained: u64 = 0,
    /// Tokens of the retained entry this candidate would restore from, already
    /// inside `reservation`: counted once, never also as retained.
    own_retained: u64 = 0,
    /// The retained entry `own_retained` is (0: none), so two candidates restoring from one entry count it once.
    own_id: u64 = 0,
    /// This candidate's own prompt + max_tokens.
    reservation: u64 = 0,
    /// The model's resolved count cap; 0 = none (no flag and no key: no count gate).
    max_concurrent: u32 = 0,
    /// The model's KV-token cap; 0 = no cap.
    max_kv_tokens: u64 = 0,
    /// True when `reserved` saturated past `maxInt(u64)` (live slots already exceed `maxInt(u64)`).
    reserved_overflow: bool = false,
    /// True when `reservation` saturated past `maxInt(u64)` (`prompt + max_tokens > maxInt(u64)`).
    reservation_overflow: bool = false,
};

pub const AdmitVerdict = enum { admit, wait, refuse, reclaim };

/// True when mathematical `a + b > cap`, preventing `maxInt(u64)` saturation bypass
/// (`Admission.max_cap_saturation`).
pub fn sumExceedsCap(a: u64, b: u64, cap: u64) bool {
    return a > cap or b > cap - a;
}

pub const HeldTokens = struct {
    live: u64,
    retained: u64,
    live_overflow: bool = false,

    pub fn total(self: HeldTokens) u64 {
        return self.live +| self.retained;
    }

    pub fn liveExceeds(self: HeldTokens, add: u64, cap: u64) bool {
        return self.live_overflow or sumExceedsCap(self.live, add, cap);
    }

    pub fn totalExceeds(self: HeldTokens, add: u64, cap: u64) bool {
        if (self.liveExceeds(add, cap)) return true;
        return sumExceedsCap(self.live + add, self.retained, cap);
    }
};

/// One tally for the cap decision and its wait line: an admitted sibling's restored entry is inside its reservation.
pub fn heldTokensFor(c: AdmitCand, cands: []const AdmitCand, verdicts: []const AdmitVerdict) HeldTokens {
    var tick_reserved: u128 = 0;
    var tick_own: u64 = 0;
    for (verdicts, 0..) |v, k| {
        const o = cands[k];
        if (v != .admit or o.model != c.model) continue;
        tick_reserved += o.reservation;
        const id = o.own_id;
        if (id == 0 or id == c.own_id) continue;
        const seen = for (cands[0..k], verdicts[0..k]) |e, ev| {
            if (ev == .admit and e.model == c.model and e.own_id == id) break true;
        } else false;
        if (!seen) tick_own +|= o.own_retained;
    }
    const live_total: u128 = @as(u128, c.reserved) + tick_reserved;
    const live_overflow = c.reserved_overflow or live_total > std.math.maxInt(u64);
    return .{
        .live = if (live_overflow) std.math.maxInt(u64) else @intCast(live_total),
        // `Admission.credit_saturated`: single subtraction of saturating credit sum.
        .retained = c.retained -| (c.own_retained +| tick_own),
        .live_overflow = live_overflow,
    };
}

/// FIFO admission for one drain tick. An EXCLUSIVE candidate admits only if
/// no EXCLUSIVE `active` slot (live decoding) holds its model and no earlier
/// admitted exclusive candidate claimed it this tick
/// (a same-tick sibling is not in `decoding` yet — the claim covers the
/// window). A non-exclusive candidate waits while its model already runs
/// `max_concurrent` slots. With a `max_kv_tokens` cap, a candidate whose
/// reservation would not fit beside the live reservations is `refuse`d when
/// it alone exceeds the cap, and is `reclaim` when only retained entries
/// stand in its way (the caller evicts them and asks again); it `wait`s when
/// live slots alone fill the pool. Writes admitted candidate indices to `out`
/// (queue order preserved) and one verdict per candidate to `verdicts`,
/// returns the admitted count. Held candidates stay where they are and retry
/// next tick; no release bookkeeping exists — the busy signal IS presence in
/// `decoding`.
fn exclusiveClaimed(cands: []const AdmitCand, active: []const AdmitCand, admitted: []const usize, model: usize) bool {
    for (active) |a| if (a.exclusive and a.model == model) return true;
    for (admitted) |j| if (cands[j].exclusive and cands[j].model == model) return true;
    return false;
}

fn modelBlockedFallback(
    cands: []const AdmitCand,
    verdicts: []const AdmitVerdict,
    active: []const AdmitCand,
    admitted: []const usize,
    out_full_at: ?usize,
    model: usize,
) bool {
    for (cands[0..verdicts.len], verdicts, 0..) |prev, v, j| {
        if (prev.model != model) continue;
        if (v == .reclaim) return true;
        if (v != .wait) continue;
        if (prev.exclusive and exclusiveClaimed(cands, active, admitted, model)) continue;
        if (out_full_at == null or j < out_full_at.?) return true;
        // Once `out` filled, `tick_live` is fixed; distinguish cap waits from `n >= out.len`.
        var tick_live: u32 = 0;
        for (admitted) |a| if (cands[a].model == model) {
            tick_live += 1;
        };
        if (prev.max_concurrent > 0 and prev.live +| tick_live >= prev.max_concurrent) return true;
        if (prev.max_kv_tokens > 0 and heldTokensFor(prev, cands, verdicts[0 .. j + 1]).liveExceeds(prev.reservation, prev.max_kv_tokens)) return true;
    }
    return false;
}

pub fn admitPendingTick(cands: []const AdmitCand, active: []const AdmitCand, out: []usize, verdicts: []AdmitVerdict) usize {
    const ModelState = struct {
        model: usize,
        tick_live: u32 = 0,
        tick_reserved: u128 = 0,
        tick_own_sum: u64 = 0,
        tick_own_saturated: bool = false,
        excl_claimed: bool = false,
        blocked: bool = false,
    };
    const AdmittedOwn = struct {
        model: usize,
        own_id: u64,
        own_retained: u64,
    };
    var n: usize = 0;
    // FIFO per model: a candidate that waits holds back every later candidate of the same model, so a small request
    // never passes a large one of its own model.
    var models: [MAX_BATCH_GROUP * 2]ModelState = undefined;
    var n_models: usize = 0;
    var admitted_owns: [MAX_BATCH_GROUP * 2]AdmittedOwn = undefined;
    var n_owns: usize = 0;
    var own_overflow = false;
    var out_full_at: ?usize = if (out.len == 0) 0 else null;
    for (cands, 0..) |c, i| {
        verdicts[i] = .wait;
        if (c.max_kv_tokens > 0 and (c.reservation_overflow or c.reservation > c.max_kv_tokens)) {
            verdicts[i] = .refuse;
            continue;
        }
        const ms: ?*ModelState = blk: {
            for (models[0..n_models]) |*m| {
                if (m.model == c.model) break :blk m;
            }
            if (n_models < models.len) {
                var excl = false;
                for (active) |a| {
                    if (a.exclusive and a.model == c.model) {
                        excl = true;
                        break;
                    }
                }
                models[n_models] = .{ .model = c.model, .excl_claimed = excl };
                n_models += 1;
                break :blk &models[n_models - 1];
            }
            break :blk null;
        };
        if (ms) |m| {
            if (m.blocked) continue;
            if (c.exclusive and m.excl_claimed) continue;
            if (c.max_concurrent > 0 and c.live +| m.tick_live >= c.max_concurrent) {
                m.blocked = true;
                continue;
            }
            if (c.max_kv_tokens > 0) {
                const held_tokens: HeldTokens = if (!own_overflow and !m.tick_own_saturated) blk: {
                    var tick_own = m.tick_own_sum;
                    if (c.own_id != 0 and tick_own > 0) {
                        for (admitted_owns[0..n_owns]) |ao| {
                            if (ao.model == c.model and ao.own_id == c.own_id) {
                                tick_own -= ao.own_retained;
                                break;
                            }
                        }
                    }
                    const live_total: u128 = @as(u128, c.reserved) + m.tick_reserved;
                    const live_overflow = c.reserved_overflow or live_total > std.math.maxInt(u64);
                    break :blk .{
                        .live = if (live_overflow) std.math.maxInt(u64) else @intCast(live_total),
                        // `Admission.credit_saturated`: single subtraction of saturating credit sum.
                        .retained = c.retained -| (c.own_retained +| tick_own),
                        .live_overflow = live_overflow,
                    };
                } else heldTokensFor(c, cands, verdicts[0 .. i + 1]);
                if (held_tokens.liveExceeds(c.reservation, c.max_kv_tokens)) {
                    m.blocked = true;
                    continue;
                }
                if (held_tokens.retained > 0 and held_tokens.totalExceeds(c.reservation, c.max_kv_tokens)) {
                    verdicts[i] = .reclaim;
                    m.blocked = true;
                    continue;
                }
            }
        } else {
            if (modelBlockedFallback(cands, verdicts[0..i], active, out[0..n], out_full_at, c.model)) continue;
            if (c.exclusive and exclusiveClaimed(cands, active, out[0..n], c.model)) continue;
            var tick_live: u32 = 0;
            for (out[0..n]) |j| {
                if (cands[j].model == c.model) tick_live += 1;
            }
            if (c.max_concurrent > 0 and c.live +| tick_live >= c.max_concurrent) continue;
            if (c.max_kv_tokens > 0) {
                const held_tokens = heldTokensFor(c, cands, verdicts[0 .. i + 1]);
                if (held_tokens.liveExceeds(c.reservation, c.max_kv_tokens)) continue;
                if (held_tokens.retained > 0 and held_tokens.totalExceeds(c.reservation, c.max_kv_tokens)) {
                    verdicts[i] = .reclaim;
                    continue;
                }
            }
        }
        if (n >= out.len) continue;
        verdicts[i] = .admit;
        out[n] = i;
        n += 1;
        if (n == out.len and out_full_at == null) out_full_at = i + 1;
        if (ms) |m| {
            m.tick_live += 1;
            m.tick_reserved += c.reservation;
            if (c.exclusive) m.excl_claimed = true;
            if (c.own_id != 0 and !own_overflow) {
                const seen = for (admitted_owns[0..n_owns]) |ao| {
                    if (ao.model == c.model and ao.own_id == c.own_id) break true;
                } else false;
                if (!seen) {
                    if (n_owns < admitted_owns.len) {
                        admitted_owns[n_owns] = .{
                            .model = c.model,
                            .own_id = c.own_id,
                            .own_retained = c.own_retained,
                        };
                        n_owns += 1;
                        const sum, const ov = @addWithOverflow(m.tick_own_sum, c.own_retained);
                        if (ov != 0) {
                            m.tick_own_saturated = true;
                        } else {
                            m.tick_own_sum = sum;
                        }
                    } else {
                        own_overflow = true;
                    }
                }
            }
        }
    }
    return n;
}

/// What a slot's request wishes for speculation, and what the generator armed, decide which
/// modes `runPrefill` arms in its Generator init options.
pub const SpecInitWiring = struct {
    use_mtp: bool,
    use_dflash: bool,
};

/// Per-site spec gating for one slot, as a pure function.
///
/// Speculative decode must be able to ROLL BACK a rejected tail, and the shell
/// rolls back what it owns: the slot's KVCache and ssm_entries. A MODULE-OWNED
/// arch uses neither — by the time a verify forward returns, its own state has
/// already absorbed every draft token, and the shell's snapshot/truncate run
/// over an empty entries array. So every shell-driven spec mode is off there.
pub fn specInitWiring(
    owns_module_state: bool,
    module_spec_rollback: bool,
    enable_mtp: bool,
    has_mtp: bool,
    enable_drafter: bool,
    has_dflash: bool,
) SpecInitWiring {
    if (owns_module_state) {
        // A module-owned arch that CAN rewind its state across a verify runs
        // a DFlash2 drafter or its own MTP head like any other target. Without
        // rollback every spec mode stays off.
        const use_dflash = module_spec_rollback and enable_drafter and has_dflash;
        return .{
            .use_mtp = !use_dflash and module_spec_rollback and enable_mtp and has_mtp,
            .use_dflash = use_dflash,
        };
    }
    // enable_drafter is the request-level "assistant sidecar" switch for BOTH
    // sidecar kinds; the loader guarantees at most one of drafter/dflash is
    // loaded per model. Priority: dflash > MTP — a
    // loaded DFlash sidecar is an explicit choice (`--drafter` or the pack's
    // own `drafter/`) while the MTP head ships with the checkpoint;
    // `--no-drafter` (or `enable_drafter:false`) hands the round back to MTP.
    const use_dflash = enable_drafter and has_dflash;
    const use_mtp = !use_dflash and enable_mtp and has_mtp;
    return .{
        .use_mtp = use_mtp,
        .use_dflash = use_dflash,
    };
}

/// Authoritative decode-tick speculation paradigm. Keeps autoregressive MTP heads,
/// parallel block drafters, and legacy 1.x DFlash2 strictly distinct.
pub const SpecParadigm = spec_kind.SpecParadigm;

/// Pure decode-tick dispatch decision. The slot flags carry the REQUEST's wish; the
/// generator-side booleans carry what prefill actually armed. Every arm requires BOTH.
pub fn specParadigm(
    slot_enable_mtp: bool,
    gen_has_mtp: bool,
    gen_has_block_drafter: bool,
    slot_enable_drafter: bool,
    gen_has_dflash: bool,
) SpecParadigm {
    if (slot_enable_drafter and gen_has_dflash) return .legacy_dflash;
    if (slot_enable_mtp and gen_has_block_drafter) return .parallel_block;
    if (slot_enable_mtp and gen_has_mtp) return .autoregressive_mtp;
    return .none;
}

/// Compatibility projection for arch schedulers outside Track F.2's edit scope;
/// shared scheduler/outcome/tick callers use `specParadigm` (`spec_kind.SpecParadigm`).
pub const SpecTickMode = enum { mtp, dflash, regular };

pub fn specTickMode(
    slot_enable_mtp: bool,
    gen_has_mtp: bool,
    slot_enable_drafter: bool,
    gen_has_dflash: bool,
) SpecTickMode {
    return switch (specParadigm(slot_enable_mtp, gen_has_mtp, false, slot_enable_drafter, gen_has_dflash)) {
        .autoregressive_mtp, .parallel_block => .mtp,
        .legacy_dflash => .dflash,
        .none => .regular,
    };
}

pub const PREFILL_DECODE_SHARE_DEFAULT: f32 = 0.25;
pub const PREFILL_DECODE_SHARE_AUTO_MAX: f32 = 0.50;
pub const PREFILL_DECODE_SHARE_MAX: f32 = 0.9;

pub fn parseDecodeShare(text: []const u8) error{InvalidDecodeShare}!f32 {
    const v = std.fmt.parseFloat(f32, text) catch return error.InvalidDecodeShare;
    if (!(v >= 0 and v <= PREFILL_DECODE_SHARE_MAX)) return error.InvalidDecodeShare;
    return v;
}

/// Effective decode share during prefill-decode interleaving for `n_dec` active decoding slots
/// competing against `n_pref` active prefilling slots.
///
/// Explicit overrides (`explicit_override == true`, or any non-default `base_share != 0.25`) are
/// preserved verbatim. Under the un-overridden default (`0.25`):
/// - `n_dec <= 2`: stays at `0.25` (low-concurrency contracts unchanged).
/// - `n_dec >= 3`: ramps smoothly toward `0.50` as `0.25 + 0.25 * min(1, (n_dec - 2) / (max(n_pref, 1) + 2))`,
///   preventing 1 prefiller from starving 4–7 concurrent decoding slots while always keeping >= 50% GPU
///   time for prefill (and scaling back down when multiple slots prefill simultaneously).
pub fn effectiveDecodeShare(base_share: f32, explicit_override: bool, n_dec: usize, n_pref: usize) f32 {
    if (std.math.isNan(base_share) or base_share <= 0) return 0;
    const clamped = @min(base_share, PREFILL_DECODE_SHARE_MAX);
    if (explicit_override or clamped != PREFILL_DECODE_SHARE_DEFAULT) return clamped;
    if (n_dec <= 2) return clamped;
    const excess: f32 = @floatFromInt(n_dec - 2);
    const denom: f32 = @floatFromInt(@max(n_pref, 1) + 2);
    const ramp: f32 = @min(@as(f32, 1.0), excess / denom);
    return clamped + (PREFILL_DECODE_SHARE_AUTO_MAX - clamped) * ramp;
}
pub fn decodeShareBudgetNs(chunk_ns: u64, share: f32) u64 {
    if (std.math.isNan(share) or share <= 0) return 0;
    const fraction: f64 = @min(share, PREFILL_DECODE_SHARE_MAX);
    const budget = @as(f64, @floatFromInt(chunk_ns)) * fraction / (1 - fraction);
    if (budget >= @as(f64, @floatFromInt(std.math.maxInt(u64)))) return std.math.maxInt(u64);
    return @intFromFloat(budget);
}

/// Maximum number of distinct concurrently decoding models tracked by `ModelDecodeShare` and `DecodeShare`.
pub const MAX_DECODE_MODELS: usize = 16;

/// What the loop owes the decoding streams after a prefill unit: one tick at any share, then ticks until their time
/// reaches `unit * S / (1 - S)`. A unit may leave GPU work in flight, which the first tick after it waits out: the part
/// of that tick past `TAIL_TICKS` clean ticks is the unit's, so no synchronize is needed to split the two.
/// Clean-tick baselines are keyed per model so fast and slow co-resident models never corrupt each other's tail split.
pub const DecodeShare = struct {
    pub const CleanTick = struct {
        model: usize,
        ns: u64,
    };

    unit_ns: u64 = 0,
    spent_ns: u64 = 0,
    /// Ticks since the unit; null when no unit is being paid for.
    ticks: ?u32 = null,
    /// Per-model last tick that did not follow a unit directly (keyed by `@intFromPtr(slot.model)`, or `0` unkeyed).
    clean_ticks: [MAX_DECODE_MODELS]CleanTick = undefined,
    clean_ticks_len: usize = 0,

    pub const TAIL_TICKS = 2;

    pub fn prefillRan(self: *DecodeShare, unit_ns: u64) void {
        self.unit_ns = unit_ns;
        self.spent_ns = 0;
        self.ticks = 0;
    }

    fn cleanTickFor(self: *const DecodeShare, model: usize) u64 {
        for (self.clean_ticks[0..self.clean_ticks_len]) |e| {
            if (e.model == model) return e.ns;
        }
        return 0;
    }

    fn recordCleanTick(self: *DecodeShare, model: usize, ns: u64) void {
        for (self.clean_ticks[0..self.clean_ticks_len]) |*e| {
            if (e.model == model) {
                e.ns = ns;
                return;
            }
        }
        if (self.clean_ticks_len < self.clean_ticks.len) {
            self.clean_ticks[self.clean_ticks_len] = .{ .model = model, .ns = ns };
            self.clean_ticks_len += 1;
        } else {
            // Evict oldest entry when more than MAX_DECODE_MODELS distinct models have been seen.
            std.mem.copyForwards(CleanTick, self.clean_ticks[0 .. self.clean_ticks.len - 1], self.clean_ticks[1..]);
            self.clean_ticks[self.clean_ticks.len - 1] = .{ .model = model, .ns = ns };
        }
    }

    /// Counts a decode tick for `model` (`@intFromPtr(slot.model)`, or `0` for unkeyed callers).
    /// Returns the part of it that was the unit's GPU tail (0 for a clean tick or an unseen model).
    pub fn decodeRanFor(self: *DecodeShare, model: usize, tick_ns: u64) u64 {
        const n = self.ticks orelse {
            self.recordCleanTick(model, tick_ns);
            return 0;
        };
        self.ticks = n +| 1;
        if (n > 0) {
            self.recordCleanTick(model, tick_ns);
            self.spent_ns +|= tick_ns;
            return 0;
        }
        const clean = self.cleanTickFor(model);
        const own = if (clean == 0) tick_ns else @min(tick_ns, TAIL_TICKS *| clean);
        self.spent_ns = own;
        self.unit_ns +|= tick_ns - own;
        return tick_ns - own;
    }

    /// Counts a decode tick on the default unkeyed model (0).
    pub fn decodeRan(self: *DecodeShare, tick_ns: u64) u64 {
        return self.decodeRanFor(0, tick_ns);
    }

    /// Whether the decoding streams tick before the next prefill unit.
    pub fn owed(self: DecodeShare, share: f32) bool {
        const n = self.ticks orelse return false;
        return n == 0 or self.spent_ns < decodeShareBudgetNs(self.unit_ns, share);
    }
};

/// Zero-allocation wall-time deficit scheduler across concurrently decoding models.
///
/// When `<= 1` distinct model has active decoding slots, `pick()` resets state and returns `null` so the
/// single-model decode path is bypassed with zero overhead. When `>= 2` distinct models are active, each
/// decode tick runs one model — the active model with the lowest accumulated wall time (`spent_ns`) —
/// converging to equal wall-time share (`1/N`, 50/50 for two models) regardless of per-tick speed ratio.
/// Newly joining models start at the current active minimum (`min(spent_ns)`) to prevent burst catch-up,
/// and rebasing by `min(spent_ns)` prevents drift or overflow.
pub const ModelDecodeShare = struct {
    pub const Entry = struct {
        model: usize,
        spent_ns: u64,
    };

    entries: [MAX_DECODE_MODELS]Entry = undefined,
    len: usize = 0,
    last_picked: usize = 0,

    pub fn reset(self: *ModelDecodeShare) void {
        self.len = 0;
        self.last_picked = 0;
    }

    fn find(self: *const ModelDecodeShare, model: usize) ?usize {
        for (self.entries[0..self.len], 0..) |e, i| {
            if (e.model == model) return i;
        }
        return null;
    }

    fn rebase(self: *ModelDecodeShare) void {
        if (self.len == 0) return;
        var min_spent: u64 = std.math.maxInt(u64);
        for (self.entries[0..self.len]) |e| min_spent = @min(min_spent, e.spent_ns);
        if (min_spent == 0) return;
        for (self.entries[0..self.len]) |*e| e.spent_ns -= min_spent;
    }

    /// Picks which model runs this decode tick from `active_models` (may contain duplicates).
    /// Returns `null` when `<= 1` distinct model is active (single-model bypass).
    pub fn pick(self: *ModelDecodeShare, active_models: []const usize) ?usize {
        var unique: [MAX_DECODE_MODELS]usize = undefined;
        var u_len: usize = 0;
        for (active_models) |m| {
            const seen = for (unique[0..u_len]) |u| {
                if (u == m) break true;
            } else false;
            if (!seen and u_len < unique.len) {
                unique[u_len] = m;
                u_len += 1;
            }
        }
        if (u_len <= 1) {
            self.reset();
            return null;
        }

        // Prune inactive models, preserving relative order of survivors.
        var write_idx: usize = 0;
        for (self.entries[0..self.len]) |e| {
            const still_active = for (unique[0..u_len]) |u| {
                if (u == e.model) break true;
            } else false;
            if (still_active) {
                self.entries[write_idx] = e;
                write_idx += 1;
            }
        }
        self.len = write_idx;
        self.rebase();

        // After rebase, active survivors have `min(spent_ns) == 0` (or `len == 0`), so newly-active
        // models enter at `min_spent` (`0`), preventing burst catch-up or starvation.
        for (unique[0..u_len]) |u| {
            if (self.find(u) == null and self.len < self.entries.len) {
                self.entries[self.len] = .{ .model = u, .spent_ns = 0 };
                self.len += 1;
            }
        }

        // Pick active model with minimum `spent_ns`, rotating past `last_picked` on ties so even 0-ns ticks
        // round-robin cleanly.
        var start_idx: usize = 0;
        if (self.last_picked != 0) {
            for (unique[0..u_len], 0..) |u, i| {
                if (u == self.last_picked) {
                    start_idx = (i + 1) % u_len;
                    break;
                }
            }
        }
        var best_model: usize = unique[start_idx];
        var best_spent: u64 = std.math.maxInt(u64);
        for (0..u_len) |offset| {
            const m = unique[(start_idx + offset) % u_len];
            const idx = self.find(m) orelse continue;
            const spent = self.entries[idx].spent_ns;
            if (spent < best_spent) {
                best_spent = spent;
                best_model = m;
            }
        }
        self.last_picked = best_model;
        return best_model;
    }

    /// Picks one hosted model from `eligible_models` (already excluding the suspended host model) without
    /// pruning or resetting existing entries in `self`, preserving the suspended host model's wall-time balance.
    /// Inserts unseen eligible models when tracking multiple models (`self.len > 0 or eligible_models.len > 1`)
    /// so `record(chosen, h_ns)` tracks every candidate and unseen models cannot starve seen ones.
    /// Returns null when `eligible_models` is empty.
    pub fn pickHosted(self: *ModelDecodeShare, eligible_models: []const usize) ?usize {
        if (eligible_models.len == 0) return null;
        if (self.len > 0 or eligible_models.len > 1) {
            for (eligible_models) |m| {
                if (self.find(m) == null and self.len < self.entries.len) {
                    self.entries[self.len] = .{ .model = m, .spent_ns = 0 };
                    self.len += 1;
                }
            }
        }
        if (eligible_models.len == 1) {
            self.last_picked = eligible_models[0];
            return eligible_models[0];
        }
        var start_idx: usize = 0;
        if (self.last_picked != 0) {
            for (eligible_models, 0..) |m, i| {
                if (m == self.last_picked) {
                    start_idx = (i + 1) % eligible_models.len;
                    break;
                }
            }
        }
        var best_model: usize = eligible_models[start_idx];
        var best_spent: u64 = std.math.maxInt(u64);
        for (0..eligible_models.len) |offset| {
            const m = eligible_models[(start_idx + offset) % eligible_models.len];
            const spent: u64 = if (self.find(m)) |idx| self.entries[idx].spent_ns else 0;
            if (spent < best_spent) {
                best_spent = spent;
                best_model = m;
            }
        }
        self.last_picked = best_model;
        return best_model;
    }

    /// Charges `tick_ns` of decode wall time to `model` and rebases active entries by `min(spent_ns)`.
    pub fn record(self: *ModelDecodeShare, model: usize, tick_ns: u64) void {
        if (self.find(model)) |idx| {
            self.entries[idx].spent_ns +|= tick_ns;
            self.rebase();
        }
    }
};

/// Whether `prefillChunk` yields `.more` after a chunk ran so `DecodeShare` can tick active decoders before
/// `PrefillJob.finish()` runs the final-span forward (preventing last-chunk + last-token back-to-back stalls).
pub fn yieldBeforePrefillFinish(interleave_enabled: bool, ran_chunk: bool, has_active_decoders: bool) bool {
    return interleave_enabled and ran_chunk and has_active_decoders;
}

/// The widest chunk a prefill runs beside a decoding request, fixed with the load's chunk: the arch's width where
/// the load is on Sushi Cooler, never above the chunk the load prices and warms, so no request runs a width the load
/// did not. 0 = a chunk keeps its width.
pub fn interleaveChunkAt(arch_width: u32, on_engine: bool, chunk: u32) u32 {
    if (!on_engine or arch_width == 0) return 0;
    return if (chunk == 0) arch_width else @min(arch_width, chunk);
}

/// The chunk width the pick counts a prefill's units at before its load pinned one.
pub const UNPINNED_PICK_WIDTH: usize = 2048;

/// Maximum consecutive fresh-arrival prefill units that may preempt an already-started prefill before
/// that started prefill is guaranteed its next chunk (`SchedProgress.starvation_trace`). Matches the
/// 8-prompt burst group size so simultaneous short bursts still drain together while preventing
/// unbounded starvation under continuous fresh 1-token arrivals.
pub const MAX_FRESH_PREFILL_PASSES: u32 = 8;

/// One request's prefill as the loop's pick sees it.
pub const PrefillCand = struct {
    /// Units its prefill has left (chunks at its width, and what comes before them).
    remaining: u32,
    /// Units of other prefills that ran while it waited, since it last ran.
    passed: u32,
    /// Admission order: the lower arrived first.
    arrival: u64,
};

/// Which prefill runs the next unit: the fewest remaining, each unit it waited through counting one off, ties to the
/// earliest arrival. A prefill with n units left runs after at most n units of others. Null when there is none.
pub fn pickPrefill(cands: []const PrefillCand) ?usize {
    var best: ?usize = null;
    for (cands, 0..) |c, i| {
        const b = cands[
            best orelse {
                best = i;
                continue;
            }
        ];
        const key = c.remaining -| c.passed;
        const best_key = b.remaining -| b.passed;
        if (key < best_key or (key == best_key and c.arrival < b.arrival)) best = i;
    }
    return best;
}

/// A wall clock over one request's own decode work. The loop moves its epoch whenever it ran anything else, and a lap
/// across that move has no sample: no site resets a clock by hand.
pub const EpochClock = struct {
    at_ns: u64 = 0,
    epoch: u64 = 0,
    running: bool = false,

    /// The time since the clock last started, null when it is stopped or the epoch moved since.
    pub fn read(self: EpochClock, now_ns: u64, epoch: u64) ?u64 {
        if (!self.running or self.epoch != epoch or now_ns < self.at_ns) return null;
        return now_ns - self.at_ns;
    }

    pub fn start(self: *EpochClock, now_ns: u64, epoch: u64) void {
        self.* = .{ .at_ns = now_ns, .epoch = epoch, .running = true };
    }

    /// `read`, then `start`.
    pub fn lap(self: *EpochClock, now_ns: u64, epoch: u64) ?u64 {
        defer self.start(now_ns, epoch);
        return self.read(now_ns, epoch);
    }

    pub fn stop(self: *EpochClock) void {
        self.running = false;
    }
};

/// What one unit of a request's restore from SSD reads before the loop has the thread back
/// (`server-lifecycle.md#restore-units`).
pub const RESTORE_UNIT_BYTES: u64 = 256 << 20;

/// Shorter than the idle time after which the state is gone.
pub const GPU_WARM_TICK_NS: u64 = 500 * std.time.ns_per_ms;

/// PURE: whether an idle thread ticks now. `idle_ns` is null until the thread has run a
/// prefill or decode; a thread with work never ticks.
pub fn gpuWarmTickDue(has_work: bool, idle_ns: ?u64, window_ns: u64) bool {
    const idle = idle_ns orelse return false;
    return !has_work and idle < window_ns;
}

/// PURE: how long an idle thread parks before its next tick, or null to park until work arrives.
pub fn gpuWarmParkNs(idle_ns: ?u64, window_ns: u64) ?u64 {
    const idle = idle_ns orelse return null;
    if (idle >= window_ns) return null;
    return @min(GPU_WARM_TICK_NS, window_ns - idle);
}

/// How often the idle or busy loop looks for room to re-arm a declined SSD tier, and how soon it looks again
/// when a request held the model.
pub const REARM_PROBE_NS: u64 = 60 * std.time.ns_per_s;
pub const REARM_BUSY_RETRY_NS: u64 = 5 * std.time.ns_per_s;

/// PURE: whether the re-arm check runs now. Only a declined tier is looked after, once per `wait_ns`; a settings
/// save (`forced`) skips the wait.
pub fn rearmDue(forced: bool, declined: u32, since_ns: u64, wait_ns: u64) bool {
    return forced or (declined > 0 and since_ns >= wait_ns);
}

/// PURE: how long until the next check after one that found a model a request still held.
pub fn rearmWaitNs(busy: bool) u64 {
    return if (busy) REARM_BUSY_RETRY_NS else REARM_PROBE_NS;
}

pub const GpuWarmWindow = enum { keep, restart, close };

/// PURE: the window as the thread is about to park. The last pass's prefill or decode restarts it;
/// an unload closes it, since no model may be left to keep warm.
pub fn gpuWarmBeforePark(worked: bool, unloaded: bool) GpuWarmWindow {
    if (unloaded) return .close;
    return if (worked) .restart else .keep;
}

/// Poll interval for the idle-eviction sweep, given the configured window.
///
/// A quarter of the window, so a model is evicted within ~1.25x the configured
/// idle time rather than up to 2x it. Floored at a second so `--idle-evict-secs 1`
/// does not spin, capped at 30s so a long window still costs ~nothing.
pub fn idleEvictTickMs(window_ms: i64) i64 {
    return @max(1000, @min(@divTrunc(window_ms, 4), 30_000));
}

/// Next sleep for `idleEvictLoop`: null to park on `state_cond` when no idle `.ready` model exists,
/// 0 when an entry is already due, else the remaining window capped at `tick_ms` (so a lid-close wake
/// still evicts promptly).
pub fn idleEvictWaitMs(min_remaining_ms: ?i64, tick_ms: i64) ?i64 {
    const rem = min_remaining_ms orelse return null;
    if (rem <= 0) return 0;
    return @min(rem, tick_ms);
}

// Tests.

test "a slot ends once: a second finish, and an error after any end, are ignored" {
    try testing.expectEqual(@as(?SlotState, .finished), finishState(false));
    try testing.expectEqual(@as(?SlotState, null), finishState(true));
    try testing.expect(errorLands(false, false));
    try testing.expect(!errorLands(true, false));
    try testing.expect(!errorLands(false, true));
    try testing.expect(!errorLands(true, true));
}

test "tick membership: a cancelled, finished or errored slot leaves the tick, and a cancel is open only until another end" {
    try testing.expect(joinsTick(false, false, false));
    try testing.expect(!joinsTick(true, false, false));
    try testing.expect(!joinsTick(false, true, false));
    try testing.expect(!joinsTick(false, false, true));
    try testing.expect(cancelOpen(true, false, false));
    try testing.expect(!cancelOpen(false, false, false));
    try testing.expect(!cancelOpen(true, true, false));
    try testing.expect(!cancelOpen(true, false, true));
    // A cancelled slot keeps blocking exclusive admission until the inference thread has released it.
    try testing.expect(holdsAdmission(false, false));
    try testing.expect(!holdsAdmission(true, false));
    try testing.expect(!holdsAdmission(false, true));
}

test "batchVerdictOf: the first reason in the gate's order wins, and a model with no answer does not batch" {
    const base = BatchFacts{
        .ticks_regular = true,
        .release_pending = false,
        .grammar = false,
        .forced_call_pending = false,
        .penalty = false,
        .model_batches = true,
    };
    try testing.expectEqual(BatchVerdict.ok, batchVerdictOf(base));

    var f = base;
    f.model_batches = false;
    try testing.expectEqual(BatchVerdict.arch, batchVerdictOf(f));
    f.model_batches = null;
    try testing.expectEqual(BatchVerdict.arch, batchVerdictOf(f));

    // Each reason alone, then stacked on all later ones: the earlier arm names the slot.
    const order = [_]struct { field: []const u8, why: BatchVerdict }{
        .{ .field = "release_pending", .why = .head_release_pending },
        .{ .field = "grammar", .why = .grammar },
        .{ .field = "forced_call_pending", .why = .forced_call },
        .{ .field = "penalty", .why = .penalty },
    };
    var all = base;
    inline for (order) |o| @field(all, o.field) = true;
    inline for (order, 0..) |o, i| {
        var one = base;
        @field(one, o.field) = true;
        try testing.expectEqual(o.why, batchVerdictOf(one));
        try testing.expectEqual(o.why, batchVerdictOf(blk: {
            var rest = base;
            inline for (order[i..]) |later| @field(rest, later.field) = true;
            break :blk rest;
        }));
    }
    all.ticks_regular = false;
    try testing.expectEqual(BatchVerdict.spec_active, batchVerdictOf(all));
}

test "bucketOf: a plain slot batches, a speculating one by its class, and a full bucket sends the slot serial" {
    const empty = BucketFill{};
    try testing.expectEqual(TickBucket.batch, bucketOf(.ok, .none, empty));
    try testing.expectEqual(TickBucket.batch, bucketOf(.ok, .mtp_group, empty));
    try testing.expectEqual(TickBucket.mtp, bucketOf(.spec_active, .mtp_group, empty));
    try testing.expectEqual(TickBucket.rows, bucketOf(.spec_active, .rows_company, empty));
    try testing.expectEqual(TickBucket.serial, bucketOf(.spec_active, .none, empty));
    inline for (.{ .grammar, .penalty, .arch, .forced_call, .head_release_pending }) |why| {
        try testing.expectEqual(TickBucket.serial, bucketOf(why, .none, empty));
    }

    const full = MAX_BATCH_GROUP;
    try testing.expectEqual(TickBucket.batch, bucketOf(.ok, .none, .{ .batch = full - 1 }));
    try testing.expectEqual(TickBucket.serial, bucketOf(.ok, .none, .{ .batch = full }));
    try testing.expectEqual(TickBucket.serial, bucketOf(.spec_active, .mtp_group, .{ .mtp = full }));
    try testing.expectEqual(TickBucket.serial, bucketOf(.spec_active, .rows_company, .{ .rows = full }));
    // Another bucket's fill never blocks this one.
    try testing.expectEqual(TickBucket.mtp, bucketOf(.spec_active, .mtp_group, .{ .batch = full, .rows = full }));
}

test "crowdFits: a crowd goes plain at the threshold and only while the batch has room" {
    try testing.expect(!crowdFits(2, 4, 0));
    try testing.expect(crowdFits(4, 4, 0));
    try testing.expect(crowdFits(4, 4, MAX_BATCH_GROUP - 4));
    try testing.expect(!crowdFits(4, 4, MAX_BATCH_GROUP - 3));
}

test "rowsKept: the arch's bound caps a group, none declared means the batch width" {
    try testing.expectEqual(@as(usize, 3), rowsKept(5, 3));
    try testing.expectEqual(@as(usize, 2), rowsKept(2, 3));
    try testing.expectEqual(@as(usize, 5), rowsKept(5, null));
    try testing.expectEqual(@as(usize, MAX_BATCH_GROUP), rowsKept(MAX_BATCH_GROUP + 8, null));
}

test "a group is ordered by model, and a model's slots form one run" {
    const Item = struct { model: *const u8, id: u8 };
    var a: u8 = 0;
    var b: u8 = 0;
    const lo: *const u8, const hi: *const u8 = if (@intFromPtr(&a) < @intFromPtr(&b)) .{ &a, &b } else .{ &b, &a };
    var items = [_]Item{ .{ .model = hi, .id = 1 }, .{ .model = lo, .id = 2 }, .{ .model = hi, .id = 3 }, .{ .model = lo, .id = 4 } };
    sortByModel(Item, &items);
    try testing.expect(items[0].model == lo and items[1].model == lo);
    try testing.expect(items[2].model == hi and items[3].model == hi);
    try testing.expectEqual(@as(usize, 2), modelRunEnd(Item, &items, 0));
    try testing.expectEqual(@as(usize, 4), modelRunEnd(Item, &items, 2));
}

test "sortByKeyStable: ascending, and equal keys keep their order" {
    var items = [_]u8{ 'a', 'b', 'c', 'd', 'e' };
    var keys = [_]u32{ 7, 0, 7, 0, 3 };
    sortByKeyStable(u8, &items, &keys);
    try testing.expectEqualSlices(u8, "bdeac", &items);
    try testing.expectEqualSlices(u32, &.{ 0, 0, 3, 7, 7 }, &keys);

    var all_tied = [_]u8{ 'x', 'y', 'z' };
    var zero = [_]u32{ 0, 0, 0 };
    sortByKeyStable(u8, &all_tied, &zero);
    try testing.expectEqualSlices(u8, "xyz", &all_tied);
}

test "batchedKvKeepCount: padding waste caps the group, and the long slots are the ones dropped" {
    // Even lengths: no padding waste, everybody batches.
    try testing.expectEqual(@as(usize, 4), batchedKvKeepCount(&[_]u32{ 1000, 1000, 1000, 1000 }));
    try testing.expectEqual(@as(usize, 4), batchedKvKeepCount(&[_]u32{ 900, 1000, 1100, 1200 }));

    // The case this exists for: three short streams and one long one. Batching
    // all four pads to 4 x 100000 = 400k against 103k useful (3.9x); dropping
    // the long one leaves 3 x 1000 vs 3000 (1.0x).
    try testing.expectEqual(@as(usize, 3), batchedKvKeepCount(&[_]u32{ 1000, 1000, 1000, 100_000 }));

    // Two long ones: the pair still batches together, since 2 x 100000 against
    // 200000 useful wastes nothing — the veto is about the padding, not length.
    try testing.expectEqual(@as(usize, 2), batchedKvKeepCount(&[_]u32{ 100_000, 100_000 }));
    // One short slot among two long ones still batches: 3 x 100000 padded
    // against 200010 useful is 1.5x, inside the bar. The veto is about the
    // WASTE the padding creates, not about any slot being an outlier.
    try testing.expectEqual(@as(usize, 3), batchedKvKeepCount(&[_]u32{ 10, 100_000, 100_000 }));

    // One slot never "batches", and neither does an empty group.
    try testing.expectEqual(@as(usize, 0), batchedKvKeepCount(&[_]u32{1000}));
    try testing.expectEqual(@as(usize, 0), batchedKvKeepCount(&[_]u32{}));

    // Nothing prefilled yet: no padding to waste, so nothing is vetoed (the
    // ready gate, not this one, is what keeps unprefilled slots out).
    try testing.expectEqual(@as(usize, 3), batchedKvKeepCount(&[_]u32{ 0, 0, 0 }));

    // A pathological pair degrades to no batch at all rather than making the
    // 1-token slot build a 200k-wide tensor nobody billed. This is why the bar
    // has to sit below 2.0 — at 2.0 a pair is unvetoable by construction.
    try testing.expectEqual(@as(usize, 0), batchedKvKeepCount(&[_]u32{ 1, 200_000 }));
}

test "groupKeepCount: the small-pad floor keeps a group whole only at long context" {
    // A long stream billed at the gather arm's 2052-row cap beside two short sub-agents: 3x pad.
    const billed = [_]u32{ 10, 10, 2052 };
    try testing.expectEqual(@as(usize, 2), groupKeepCount(&billed, PAD_FREE_MIN_CTX - 1));
    try testing.expectEqual(@as(usize, 3), groupKeepCount(&billed, PAD_FREE_MIN_CTX));
    // Past the floor's billed bound the cap holds at any context.
    try testing.expectEqual(@as(usize, 0), groupKeepCount(&[_]u32{ 1, PAD_FREE_KV + 1 }, 300_000));
    try testing.expectEqual(@as(usize, 2), groupKeepCount(&[_]u32{ 1, PAD_FREE_KV }, 300_000));
    // A group of one never batches.
    try testing.expectEqual(@as(usize, 0), groupKeepCount(&[_]u32{2052}, 300_000));
}

test "a slot running a DFlash drafter does not hold the module-owned MTP head" {
    try testing.expect(slotDrivesHead(true, false, true));
    try testing.expect(slotDrivesHead(true, true, false));
    try testing.expect(!slotDrivesHead(true, true, true));
    try testing.expect(!slotDrivesHead(false, false, false));
}

test "S21: a released module head drops the slot's exclusivity, and the MODEL bit is untouched" {
    try testing.expect(headExclusiveFor(false, true, true, false));
    try testing.expect(!headExclusiveFor(false, true, true, true));
    try testing.expect(!headExclusiveFor(false, true, false, false));
    try testing.expect(!headExclusiveFor(false, true, false, true));
    try testing.expect(!headExclusiveFor(false, false, true, false));
    try testing.expect(!headExclusiveFor(false, false, true, true));
    try testing.expect(headExclusiveFor(true, false, false, true));
    try testing.expect(headExclusiveFor(true, true, true, true));
}

test "admitPendingTick: exclusive single-flight FIFO contract" {
    const A: usize = 0xA0;
    const B: usize = 0xB0;
    var out: [16]usize = undefined;
    var verdicts: [16]AdmitVerdict = undefined;

    // Held while a live slot on the same exclusive model is decoding.
    {
        const cands = [_]AdmitCand{.{ .model = A, .exclusive = true }};
        const active = [_]AdmitCand{.{ .model = A, .exclusive = true }};
        try testing.expectEqual(@as(usize, 0), admitPendingTick(&cands, &active, &out, &verdicts));
        try testing.expectEqual(AdmitVerdict.wait, verdicts[0]);
    }
    // Admits once no live slot holds the model.
    {
        const cands = [_]AdmitCand{.{ .model = A, .exclusive = true }};
        try testing.expectEqual(@as(usize, 1), admitPendingTick(&cands, &.{}, &out, &verdicts));
        try testing.expectEqual(@as(usize, 0), out[0]);
    }
    // Two exclusive candidates on the SAME model in one tick: only the
    // first admits — the tick-claim covers slots not yet in `decoding`.
    {
        const cands = [_]AdmitCand{
            .{ .model = A, .exclusive = true },
            .{ .model = A, .exclusive = true },
        };
        try testing.expectEqual(@as(usize, 1), admitPendingTick(&cands, &.{}, &out, &verdicts));
        try testing.expectEqual(@as(usize, 0), out[0]);
    }
    // Distinct exclusive models admit independently.
    {
        const cands = [_]AdmitCand{
            .{ .model = A, .exclusive = true },
            .{ .model = B, .exclusive = true },
        };
        try testing.expectEqual(@as(usize, 2), admitPendingTick(&cands, &.{}, &out, &verdicts));
        try testing.expectEqual(@as(usize, 0), out[0]);
        try testing.expectEqual(@as(usize, 1), out[1]);
    }
}

test "admitPendingTick: non-exclusive concurrency and queue order preserved" {
    const A: usize = 0xA0;
    const L: usize = 0x10;
    const wide = MAX_BATCH_GROUP;
    var out: [16]usize = undefined;
    var verdicts: [16]AdmitVerdict = undefined;

    // Non-exclusive candidates (per-slot state) admit freely
    // even beside live slots — their serial-tick interleave is safe.
    {
        const cands = [_]AdmitCand{
            .{ .model = L, .exclusive = false, .max_concurrent = wide },
            .{ .model = L, .exclusive = false, .max_concurrent = wide },
        };
        const active = [_]AdmitCand{.{ .model = L, .exclusive = false }};
        try testing.expectEqual(@as(usize, 2), admitPendingTick(&cands, &active, &out, &verdicts));
    }
    // A held exclusive candidate must not head-of-line-block a later
    // candidate on another model (requests for OTHER models keep flowing).
    {
        const cands = [_]AdmitCand{
            .{ .model = A, .exclusive = true },
            .{ .model = L, .exclusive = false, .max_concurrent = wide },
        };
        const active = [_]AdmitCand{.{ .model = A, .exclusive = true }};
        try testing.expectEqual(@as(usize, 1), admitPendingTick(&cands, &active, &out, &verdicts));
        try testing.expectEqual(@as(usize, 1), out[0]);
    }
    // `out` caps the admitted count (mirrors to_prefill's 16), in order.
    {
        const cands = [_]AdmitCand{
            .{ .model = L, .exclusive = false, .max_concurrent = wide },
            .{ .model = L, .exclusive = false, .max_concurrent = wide },
            .{ .model = L, .exclusive = false, .max_concurrent = wide },
        };
        var small: [2]usize = undefined;
        try testing.expectEqual(@as(usize, 2), admitPendingTick(&cands, &.{}, &small, &verdicts));
        try testing.expectEqual(@as(usize, 0), small[0]);
        try testing.expectEqual(@as(usize, 1), small[1]);
    }
}

test "admitPendingTick: a model at its max_concurrent holds the next candidate, another model still admits, and a freed slot admits it" {
    const A: usize = 0xA0;
    const B: usize = 0xB0;
    var out: [16]usize = undefined;
    var verdicts: [16]AdmitVerdict = undefined;

    // A runs its one slot: its next request waits, B's still admits.
    {
        const cands = [_]AdmitCand{
            .{ .model = A, .exclusive = false, .max_concurrent = 1, .live = 1 },
            .{ .model = B, .exclusive = false, .max_concurrent = 2, .live = 0 },
        };
        try testing.expectEqual(@as(usize, 1), admitPendingTick(&cands, &.{}, &out, &verdicts));
        try testing.expectEqual(@as(usize, 1), out[0]);
        try testing.expectEqual(AdmitVerdict.wait, verdicts[0]);
        try testing.expectEqual(AdmitVerdict.admit, verdicts[1]);
    }
    // One frees: the held candidate admits on the next tick.
    {
        const cands = [_]AdmitCand{.{ .model = A, .exclusive = false, .max_concurrent = 1, .live = 0 }};
        try testing.expectEqual(@as(usize, 1), admitPendingTick(&cands, &.{}, &out, &verdicts));
        try testing.expectEqual(AdmitVerdict.admit, verdicts[0]);
    }
    // Two arrivals on a two-slot model: the first admits, the second sees the tick's claim and waits.
    {
        const cands = [_]AdmitCand{
            .{ .model = A, .exclusive = false, .max_concurrent = 2, .live = 1 },
            .{ .model = A, .exclusive = false, .max_concurrent = 2, .live = 1 },
        };
        try testing.expectEqual(@as(usize, 1), admitPendingTick(&cands, &.{}, &out, &verdicts));
        try testing.expectEqual(AdmitVerdict.admit, verdicts[0]);
        try testing.expectEqual(AdmitVerdict.wait, verdicts[1]);
    }
}

test "admitPendingTick: a KV cap holds a candidate that would pass the sum, admits one that fits beside, and refuses a lone one over it" {
    const A: usize = 0xA0;
    var out: [16]usize = undefined;
    var verdicts: [16]AdmitVerdict = undefined;

    // Live 6,000 + candidate 4,000 = the cap exactly: fits.
    {
        const cands = [_]AdmitCand{.{ .model = A, .exclusive = false, .max_concurrent = 4, .reserved = 6_000, .reservation = 4_000, .max_kv_tokens = 10_000 }};
        try testing.expectEqual(@as(usize, 1), admitPendingTick(&cands, &.{}, &out, &verdicts));
        try testing.expectEqual(AdmitVerdict.admit, verdicts[0]);
    }
    // 6,000 + 4,001 passes the cap: waits.
    {
        const cands = [_]AdmitCand{.{ .model = A, .exclusive = false, .max_concurrent = 4, .reserved = 6_000, .reservation = 4_001, .max_kv_tokens = 10_000 }};
        try testing.expectEqual(@as(usize, 0), admitPendingTick(&cands, &.{}, &out, &verdicts));
        try testing.expectEqual(AdmitVerdict.wait, verdicts[0]);
    }
    // Retained entries are the only thing over the line: reclaim them, do not wait.
    {
        const cands = [_]AdmitCand{.{ .model = A, .exclusive = false, .max_concurrent = 4, .reserved = 6_000, .retained = 3_000, .reservation = 4_000, .max_kv_tokens = 10_000 }};
        try testing.expectEqual(@as(usize, 0), admitPendingTick(&cands, &.{}, &out, &verdicts));
        try testing.expectEqual(AdmitVerdict.reclaim, verdicts[0]);
    }
    // A lone candidate over the cap is refused, never waited out.
    {
        const cands = [_]AdmitCand{.{ .model = A, .exclusive = false, .max_concurrent = 4, .reservation = 12_000, .max_kv_tokens = 10_000 }};
        try testing.expectEqual(@as(usize, 0), admitPendingTick(&cands, &.{}, &out, &verdicts));
        try testing.expectEqual(AdmitVerdict.refuse, verdicts[0]);
    }
    // Siblings in one tick share the pool.
    {
        const cands = [_]AdmitCand{
            .{ .model = A, .exclusive = false, .max_concurrent = 4, .reservation = 6_000, .max_kv_tokens = 10_000 },
            .{ .model = A, .exclusive = false, .max_concurrent = 4, .reservation = 6_000, .max_kv_tokens = 10_000 },
        };
        try testing.expectEqual(@as(usize, 1), admitPendingTick(&cands, &.{}, &out, &verdicts));
        try testing.expectEqual(AdmitVerdict.admit, verdicts[0]);
        try testing.expectEqual(AdmitVerdict.wait, verdicts[1]);
    }
    // No cap: reservations never hold anyone.
    {
        const cands = [_]AdmitCand{.{ .model = A, .exclusive = false, .max_concurrent = 4, .reserved = 1_000_000, .reservation = 1_000_000 }};
        try testing.expectEqual(@as(usize, 1), admitPendingTick(&cands, &.{}, &out, &verdicts));
        try testing.expectEqual(AdmitVerdict.admit, verdicts[0]);
    }
}

test "a candidate restoring its own retained entry counts that entry once and admits at the cap" {
    const A: usize = 0xA0;
    var out: [16]usize = undefined;
    var verdicts: [16]AdmitVerdict = undefined;
    // Cap 100,000; the entry it restores from holds 60,000; its own request reserves
    // 70,000 prompt + 20,000 reply = 90,000, which fits alone. Counting the entry
    // again would wait forever, since that entry is the one it restores from.
    const cands = [_]AdmitCand{.{
        .model = A,
        .exclusive = false,
        .max_concurrent = 4,
        .retained = 60_000,
        .own_retained = 60_000,
        .reservation = 90_000,
        .max_kv_tokens = 100_000,
    }};
    try testing.expectEqual(@as(usize, 1), admitPendingTick(&cands, &.{}, &out, &verdicts));
    try testing.expectEqual(AdmitVerdict.admit, verdicts[0]);
}

test "no max_concurrent means no count gate: any number of that model's requests admit" {
    const A: usize = 0xA0;
    var out: [16]usize = undefined;
    var verdicts: [16]AdmitVerdict = undefined;
    const cands = [_]AdmitCand{
        .{ .model = A, .exclusive = false, .max_concurrent = 0, .live = 5 },
        .{ .model = A, .exclusive = false, .max_concurrent = 0, .live = 5 },
    };
    try testing.expectEqual(@as(usize, 2), admitPendingTick(&cands, &.{}, &out, &verdicts));
}

test "a candidate waiting on max_kv_tokens holds back later candidates of its own model" {
    const A: usize = 0xA0;
    var out: [16]usize = undefined;
    var verdicts: [16]AdmitVerdict = undefined;
    // The first needs 80 of 70 free (30 live); the second would fit, but FIFO keeps it behind the big one.
    const cands = [_]AdmitCand{
        .{ .model = A, .exclusive = false, .max_concurrent = 4, .reserved = 30, .reservation = 80, .max_kv_tokens = 100 },
        .{ .model = A, .exclusive = false, .max_concurrent = 4, .reserved = 30, .reservation = 5, .max_kv_tokens = 100 },
    };
    try testing.expectEqual(@as(usize, 0), admitPendingTick(&cands, &.{}, &out, &verdicts));
    try testing.expectEqual(AdmitVerdict.wait, verdicts[0]);
    try testing.expectEqual(AdmitVerdict.wait, verdicts[1]);
    // Once the big one fits, it admits before the small one.
    const roomy = [_]AdmitCand{
        .{ .model = A, .exclusive = false, .max_concurrent = 4, .reserved = 0, .reservation = 80, .max_kv_tokens = 100 },
        .{ .model = A, .exclusive = false, .max_concurrent = 4, .reserved = 0, .reservation = 5, .max_kv_tokens = 100 },
    };
    try testing.expectEqual(@as(usize, 2), admitPendingTick(&roomy, &.{}, &out, &verdicts));
    try testing.expectEqual(@as(usize, 0), out[0]);
    try testing.expectEqual(@as(usize, 1), out[1]);
}

test "a candidate over max_kv_tokens alone is refused at once, even behind a waiting one of its model" {
    const A: usize = 0xA0;
    var out: [16]usize = undefined;
    var verdicts: [16]AdmitVerdict = undefined;
    const cands = [_]AdmitCand{
        .{ .model = A, .exclusive = false, .reserved = 30, .reservation = 80, .max_kv_tokens = 100 },
        .{ .model = A, .exclusive = false, .reserved = 30, .reservation = 120, .max_kv_tokens = 100 },
    };
    try testing.expectEqual(@as(usize, 0), admitPendingTick(&cands, &.{}, &out, &verdicts));
    try testing.expectEqual(AdmitVerdict.wait, verdicts[0]);
    try testing.expectEqual(AdmitVerdict.refuse, verdicts[1]);
}

test "idleEvictTickMs: sweeps well inside the window without spinning" {
    // Bar: a quarter of the window, clamped to [1s, 30s] — eviction lands near
    // the configured time without the sweep becoming a busy loop.
    try testing.expectEqual(@as(i64, 5_000), idleEvictTickMs(20_000));
    try testing.expectEqual(@as(i64, 15_000), idleEvictTickMs(60_000));
    try testing.expectEqual(@as(i64, 30_000), idleEvictTickMs(900_000));
    try testing.expectEqual(@as(i64, 1000), idleEvictTickMs(1000));
    try testing.expectEqual(@as(i64, 1000), idleEvictTickMs(2000));
    try testing.expectEqual(@as(i64, 30_000), idleEvictTickMs(28_800_000));
    try testing.expect(idleEvictTickMs(0) >= 1000);
    try testing.expectEqual(@as(?i64, null), idleEvictWaitMs(null, 30_000));
    try testing.expectEqual(@as(?i64, 0), idleEvictWaitMs(0, 30_000));
    try testing.expectEqual(@as(?i64, 0), idleEvictWaitMs(-50, 30_000));
    try testing.expectEqual(@as(?i64, 4_200), idleEvictWaitMs(4_200, 30_000));
    try testing.expectEqual(@as(?i64, 30_000), idleEvictWaitMs(250_000, 30_000));
}

test "re-arm: a declined tier is looked at once a minute, a settings save at once, a tier that is up never" {
    const s = std.time.ns_per_s;
    try testing.expect(!rearmDue(false, 1, 59 * s, REARM_PROBE_NS));
    try testing.expect(rearmDue(false, 1, 60 * s, REARM_PROBE_NS));
    try testing.expect(!rearmDue(false, 0, 600 * s, REARM_PROBE_NS));
    try testing.expect(rearmDue(true, 0, 0, REARM_PROBE_NS));
    try testing.expectEqual(REARM_PROBE_NS, rearmWaitNs(false));
    try testing.expect(rearmWaitNs(true) < rearmWaitNs(false));
}

test "gpu warm: ticks every half second inside the window after work, never past it or with work" {
    const w: u64 = 60 * std.time.ns_per_s;
    try testing.expectEqual(@as(?u64, null), gpuWarmParkNs(null, w));
    try testing.expectEqual(@as(?u64, GPU_WARM_TICK_NS), gpuWarmParkNs(0, w));
    try testing.expectEqual(@as(?u64, GPU_WARM_TICK_NS), gpuWarmParkNs(30 * std.time.ns_per_s, w));
    try testing.expectEqual(@as(?u64, 100), gpuWarmParkNs(w - 100, w));
    try testing.expectEqual(@as(?u64, null), gpuWarmParkNs(w, w));
    try testing.expectEqual(@as(?u64, null), gpuWarmParkNs(0, 0));
    try testing.expect(gpuWarmTickDue(false, 0, w));
    try testing.expect(!gpuWarmTickDue(true, 0, w));
    try testing.expect(!gpuWarmTickDue(false, null, w));
    try testing.expect(!gpuWarmTickDue(false, w, w));
    try testing.expect(!gpuWarmTickDue(false, 0, 0));
    try testing.expectEqual(GpuWarmWindow.restart, gpuWarmBeforePark(true, false));
    try testing.expectEqual(GpuWarmWindow.keep, gpuWarmBeforePark(false, false));
    try testing.expectEqual(GpuWarmWindow.close, gpuWarmBeforePark(false, true));
    try testing.expectEqual(GpuWarmWindow.close, gpuWarmBeforePark(true, true));
}

test "specInitWiring: a module-owned arch only gets the spec modes it can roll back" {
    // Spec decode must be able to ROLL BACK a rejected tail. The shell rolls
    // back its KVCache/ssm_entries — which a module-owned arch does not use, so
    // by the time the verify returns, the module has already absorbed every
    // draft and the shell's snapshot/truncate run over an EMPTY entries array.
    // The predicate is per-ARCH CAPABILITY (`moduleStateSpecRollback`), not ownership.
    // Args: (owns_module_state, module_spec_rollback,
    //        enable_mtp, has_mtp, enable_drafter, has_dflash)

    // Plain arch: MTP wins over a missing sidecar.
    {
        const w = specInitWiring(false, false, true, true, true, false);
        try testing.expect(w.use_mtp and !w.use_dflash);
    }
    // A flag with no loaded handle never arms.
    {
        const w = specInitWiring(false, false, true, false, false, false);
        try testing.expect(!w.use_mtp and !w.use_dflash);
    }

    // DFlash rides the enable_drafter switch: dflash > MTP.
    {
        const w = specInitWiring(false, false, false, false, true, true);
        try testing.expect(!w.use_mtp and w.use_dflash);
    }
    // A loaded drafter outranks the checkpoint's own MTP head: the sidecar
    // is an explicit choice (`--drafter` or the in-dir `drafter/`), the head
    // ships with every pack; `--no-drafter` restores MTP by not loading it.
    {
        const w = specInitWiring(false, false, true, true, true, true);
        try testing.expect(w.use_dflash and !w.use_mtp);
    }
    // enable_drafter:false on the request hands the round back to MTP.
    {
        const w = specInitWiring(false, false, true, true, false, true);
        try testing.expect(w.use_mtp and !w.use_dflash);
    }
    // enable_drafter:false opts the sidecar out.
    {
        const w = specInitWiring(false, false, false, false, false, true);
        try testing.expect(!w.use_dflash);
    }

    // Module-owned with NO rollback: everything off.
    {
        const w = specInitWiring(true, false, true, true, true, true);
        try testing.expect(!w.use_mtp and !w.use_dflash);
    }

    // Module-owned WITH rollback: a loaded, requested drafter outranks the head;
    // without one the head arms.
    {
        const w = specInitWiring(true, true, true, true, true, true);
        try testing.expect(w.use_dflash and !w.use_mtp);
    }
    {
        const w = specInitWiring(true, true, true, true, false, true);
        try testing.expect(w.use_mtp and !w.use_dflash);
    }
    {
        const w = specInitWiring(true, false, false, false, true, true);
        try testing.expect(!w.use_mtp and !w.use_dflash);
    }
    // Rollback capability alone never arms a head or a drafter that is not loaded.
    {
        const w = specInitWiring(true, true, true, false, true, false);
        try testing.expect(!w.use_mtp and !w.use_dflash);
    }
    // ...nor one the request opted out of.
    {
        const w = specInitWiring(true, true, false, true, true, false);
        try testing.expect(!w.use_mtp);
    }
    // An image request keeps the head when the drafter is off for it.
    {
        const w = specInitWiring(true, true, true, true, false, true);
        try testing.expect(w.use_mtp and !w.use_dflash);
    }
}

test "specParadigm: separates autoregressive MTP, parallel block drafters, and legacy DFlash2" {
    // Each paradigm requires both the slot's wish AND the generator's armed state.
    try testing.expectEqual(SpecParadigm.autoregressive_mtp, specParadigm(true, true, false, false, false));
    try testing.expectEqual(SpecParadigm.parallel_block, specParadigm(true, false, true, false, false));
    try testing.expectEqual(SpecParadigm.none, specParadigm(true, false, false, false, false));
    try testing.expectEqual(SpecParadigm.none, specParadigm(false, true, false, false, false));
    try testing.expectEqual(SpecParadigm.none, specParadigm(false, false, true, false, false));
    try testing.expectEqual(SpecParadigm.none, specParadigm(false, false, false, true, false));
    try testing.expectEqual(SpecParadigm.none, specParadigm(false, false, false, false, false));

    // Legacy DFlash2 outranks MTP/block when explicitly armed; dropping enable_drafter falls back.
    try testing.expectEqual(SpecParadigm.legacy_dflash, specParadigm(false, false, false, true, true));
    try testing.expectEqual(SpecParadigm.legacy_dflash, specParadigm(true, true, false, true, true));
    try testing.expectEqual(SpecParadigm.autoregressive_mtp, specParadigm(true, true, false, false, true));
    try testing.expectEqual(SpecParadigm.parallel_block, specParadigm(true, false, true, false, true));
    try testing.expectEqual(SpecParadigm.none, specParadigm(false, false, false, false, true));
}

test "specTickMode: every spec arm requires the GENERATOR's armed state, not the slot flag alone" {
    // mtp and dflash each need the slot's wish AND the generator's handle.
    try testing.expectEqual(SpecTickMode.mtp, specTickMode(true, true, false, false));
    try testing.expectEqual(SpecTickMode.regular, specTickMode(true, false, false, false));
    try testing.expectEqual(SpecTickMode.regular, specTickMode(false, false, true, false));
    // Generator armed but the request opted enable_mtp off → serial.
    try testing.expectEqual(SpecTickMode.regular, specTickMode(false, true, false, false));
    try testing.expectEqual(SpecTickMode.regular, specTickMode(false, false, false, false));

    // DFlash: slot's enable_drafter + generator's dflash handle; outranks the MTP
    // head (a loaded sidecar is the explicit choice). A generator handle alone never
    // resurrects it, and a dflash generator with the slot flag off stays regular, or
    // MTP when that is armed.
    try testing.expectEqual(SpecTickMode.dflash, specTickMode(false, false, true, true));
    try testing.expectEqual(SpecTickMode.dflash, specTickMode(true, true, true, true));
    try testing.expectEqual(SpecTickMode.mtp, specTickMode(true, true, false, true));
    try testing.expectEqual(SpecTickMode.regular, specTickMode(false, false, false, true));
}

test "decode share: parse takes 0 to 0.9 and rejects anything else" {
    try testing.expectEqual(@as(f32, 0), try parseDecodeShare("0"));
    try testing.expectEqual(@as(f32, 0.5), try parseDecodeShare("0.5"));
    try testing.expectEqual(PREFILL_DECODE_SHARE_MAX, try parseDecodeShare("0.9"));
    for ([_][]const u8{ "", "abc", "nan", "inf", "0.95", "1", "-0.3", "0.5x" }) |bad| {
        try expectError(error.InvalidDecodeShare, parseDecodeShare(bad));
    }
}

test "decode share: the budget is chunk * S / (1 - S), zero when off" {
    const ms = std.time.ns_per_ms;
    try testing.expectEqual(@as(u64, 0), decodeShareBudgetNs(400 * ms, 0));
    try testing.expectApproxEqAbs(@as(f64, 400 * ms), @as(f64, @floatFromInt(decodeShareBudgetNs(400 * ms, 0.5))), 1e3);
    try testing.expectApproxEqAbs(@as(f64, 3600 * ms), @as(f64, @floatFromInt(decodeShareBudgetNs(400 * ms, 0.9))), 1e4);
    try testing.expectApproxEqAbs(@as(f64, 400 * ms * 3 / 7), @as(f64, @floatFromInt(decodeShareBudgetNs(400 * ms, 0.3))), 1e4);
}

test "decode share: after a prefill unit the streams tick once at any share, then to the unit's budget" {
    const ms = std.time.ns_per_ms;
    // Nothing is owed before a prefill unit ran.
    var share: DecodeShare = .{};
    try testing.expect(!share.owed(0.5));
    // S=0.5 on a 400 ms unit with 8 ms ticks: 50 ticks, 400 ms of decode.
    share.prefillRan(400 * ms);
    var ticks: u32 = 0;
    while (share.owed(0.5)) : (ticks += 1) try testing.expectEqual(@as(u64, 0), share.decodeRan(8 * ms));
    try testing.expectEqual(@as(u32, 50), ticks);
    try testing.expectEqual(@as(u64, 400 * ms), share.spent_ns);
    // Share zero keeps the one tick of the boundary, whatever the unit took.
    for ([_]u64{ 100, 300, 2300, 8000 }) |unit| {
        share.prefillRan(unit * ms);
        try testing.expect(share.owed(0));
        _ = share.decodeRan(8 * ms);
        try testing.expect(!share.owed(0));
    }
    // 0.25 owes a third of the unit's time.
    share.prefillRan(3000 * ms);
    ticks = 0;
    while (share.owed(0.25)) : (ticks += 1) _ = share.decodeRan(10 * ms);
    try testing.expectEqual(@as(u32, 100), ticks);
}

test "decode share: a first tick that waited out the unit's GPU work gives that wait to the unit" {
    const ms = std.time.ns_per_ms;
    var share: DecodeShare = .{};
    // No clean tick measured yet: the first tick is all decode.
    share.prefillRan(100 * ms);
    try testing.expectEqual(@as(u64, 0), share.decodeRan(900 * ms));
    try testing.expect(!share.owed(0.5));
    // A clean 10 ms tick is known: a 910 ms first tick is 20 ms of decode and 890 ms of the unit, which the budget
    // then counts, so the streams are not starved by a wait they did not cause.
    share = .{};
    try testing.expectEqual(@as(u64, 0), share.decodeRan(10 * ms));
    share.prefillRan(100 * ms);
    try testing.expectEqual(@as(u64, 890 * ms), share.decodeRan(910 * ms));
    try testing.expectEqual(@as(u64, 990 * ms), share.unit_ns);
    try testing.expectEqual(@as(u64, 20 * ms), share.spent_ns);
    try testing.expect(share.owed(0.5));
    // A first tick within twice a clean one is a tick: nothing moves to the unit.
    share.prefillRan(100 * ms);
    try testing.expectEqual(@as(u64, 0), share.decodeRan(19 * ms));
    try testing.expectEqual(@as(u64, 100 * ms), share.unit_ns);
}

test "decode share: effectiveDecodeShare scales smoothly with n_dec vs n_pref under default 0.25 and preserves overrides" {
    const def = PREFILL_DECODE_SHARE_DEFAULT;

    // Low concurrency (n_dec <= 2): always stays at default 0.25 regardless of n_pref.
    for ([_]usize{ 0, 1, 2 }) |n_dec| {
        for ([_]usize{ 0, 1, 2, 4, 8 }) |n_pref| {
            try testing.expectEqual(def, effectiveDecodeShare(def, false, n_dec, n_pref));
        }
    }

    // 8x serving regimes under un-overridden default 0.25:
    // 7 decoders vs 1 prefiller -> 0.50 (2x decode budget vs 0.25); 6 dec vs 2 pref -> 0.50;
    // 4 dec vs 1 pref -> 0.25 + 0.25*(2/3) = 0.4167; 5 dec vs 3 pref -> 0.40; 4 dec vs 4 pref -> 0.3333.
    try testing.expectApproxEqAbs(@as(f32, 0.50), effectiveDecodeShare(def, false, 7, 1), 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 0.50), effectiveDecodeShare(def, false, 6, 1), 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 0.50), effectiveDecodeShare(def, false, 5, 1), 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 0.25 + 0.25 * (2.0 / 3.0)), effectiveDecodeShare(def, false, 4, 1), 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 0.25 + 0.25 * (1.0 / 3.0)), effectiveDecodeShare(def, false, 3, 1), 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 0.50), effectiveDecodeShare(def, false, 6, 2), 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 0.4375), effectiveDecodeShare(def, false, 5, 2), 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 0.375), effectiveDecodeShare(def, false, 4, 2), 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 0.40), effectiveDecodeShare(def, false, 5, 3), 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 0.25 + 0.25 * (2.0 / 6.0)), effectiveDecodeShare(def, false, 4, 4), 1e-6);

    // Monotonicity: non-decreasing in n_dec, non-increasing in n_pref, always in [0.25, 0.50].
    for (1..9) |n_pref| {
        var prev: f32 = 0;
        for (0..16) |n_dec| {
            const s = effectiveDecodeShare(def, false, n_dec, n_pref);
            try testing.expect(s >= def and s <= PREFILL_DECODE_SHARE_AUTO_MAX);
            try testing.expect(s >= prev);
            prev = s;
        }
    }
    for (0..12) |n_dec| {
        var prev: f32 = 1.0;
        for (1..10) |n_pref| {
            const s = effectiveDecodeShare(def, false, n_dec, n_pref);
            try testing.expect(s <= prev);
            prev = s;
        }
    }

    // Explicit --prefill-decode-share override (including explicit 0.25!) is preserved 100%.
    for ([_]f32{ 0.0, 0.1, 0.25, 0.45, 0.75, 0.9 }) |ov| {
        try testing.expectEqual(ov, effectiveDecodeShare(ov, true, 7, 1));
        try testing.expectEqual(ov, effectiveDecodeShare(ov, true, 1, 1));
    }
    // Non-default base_share (e.g. test setting scheduler.prefill_decode_share directly) is also preserved.
    try testing.expectEqual(@as(f32, 0.4), effectiveDecodeShare(0.4, false, 7, 1));
    try testing.expectEqual(@as(f32, 0.0), effectiveDecodeShare(0.0, false, 7, 1));

    // Edge cases: NaN, negative, > max, n_pref == 0, huge concurrency.
    try testing.expectEqual(@as(f32, 0.0), effectiveDecodeShare(std.math.nan(f32), false, 7, 1));
    try testing.expectEqual(@as(f32, 0.0), effectiveDecodeShare(-0.5, true, 7, 1));
    try testing.expectEqual(PREFILL_DECODE_SHARE_MAX, effectiveDecodeShare(1.5, true, 7, 1));
    try testing.expectApproxEqAbs(@as(f32, 0.50), effectiveDecodeShare(def, false, 7, 0), 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 0.50), effectiveDecodeShare(def, false, 1000, 1), 1e-6);

    // DecodeShare budget integration: 600ms prefill unit gives 200ms at 1 dec / 1 pref (0.25)
    // vs 600ms at 7 dec / 1 pref (0.50).
    const ms = std.time.ns_per_ms;
    const budget_1x = decodeShareBudgetNs(600 * ms, effectiveDecodeShare(def, false, 1, 1));
    const budget_7x = decodeShareBudgetNs(600 * ms, effectiveDecodeShare(def, false, 7, 1));
    try testing.expectApproxEqAbs(@as(f64, 200 * ms), @as(f64, @floatFromInt(budget_1x)), 1e4);
    try testing.expectApproxEqAbs(@as(f64, 600 * ms), @as(f64, @floatFromInt(budget_7x)), 1e4);
}

test "interleave chunk: the arch's width on Cooler, never above the load's chunk; none off the engine" {
    try testing.expectEqual(@as(u32, 2048), interleaveChunkAt(2048, true, 4096));
    try testing.expectEqual(@as(u32, 2048), interleaveChunkAt(2048, true, 8192));
    // A load whose chunk is narrower runs that chunk: nothing wider than what it billed and warmed.
    try testing.expectEqual(@as(u32, 512), interleaveChunkAt(2048, true, 512));
    try testing.expectEqual(@as(u32, 2048), interleaveChunkAt(2048, true, 0));
    try testing.expectEqual(@as(u32, 0), interleaveChunkAt(2048, false, 4096));
    try testing.expectEqual(@as(u32, 0), interleaveChunkAt(0, true, 4096));
}

test "prefill pick: the fewest units left runs first, a wait counts one off, ties go to the earliest arrival" {
    try testing.expectEqual(@as(?usize, null), pickPrefill(&.{}));
    // A turn of 2 chunks that arrived behind a 13-chunk prefill runs first.
    try testing.expectEqual(@as(?usize, 1), pickPrefill(&.{
        .{ .remaining = 13, .passed = 0, .arrival = 1 },
        .{ .remaining = 2, .passed = 0, .arrival = 2 },
    }));
    // Equal keys: the earlier arrival.
    try testing.expectEqual(@as(?usize, 0), pickPrefill(&.{
        .{ .remaining = 3, .passed = 0, .arrival = 4 },
        .{ .remaining = 3, .passed = 0, .arrival = 9 },
    }));
    try testing.expectEqual(@as(?usize, 1), pickPrefill(&.{
        .{ .remaining = 3, .passed = 0, .arrival = 9 },
        .{ .remaining = 5, .passed = 2, .arrival = 4 },
    }));
    // A wait longer than the units left saturates: it never outranks an earlier arrival at zero.
    try testing.expectEqual(@as(?usize, 0), pickPrefill(&.{
        .{ .remaining = 1, .passed = 1, .arrival = 1 },
        .{ .remaining = 2, .passed = 7, .arrival = 2 },
    }));
}

test "prefill pick: a long prefill behind a stream of one-unit turns waits at most its own unit count" {
    // The long prefill has 5 units; a one-unit turn arrives after every unit served. At 4 pass-overs it ties and is the
    // earlier arrival.
    var long: PrefillCand = .{ .remaining = 5, .passed = 0, .arrival = 0 };
    var waited: u32 = 0;
    var arrival: u64 = 1;
    while (true) : (arrival += 1) {
        const picked = pickPrefill(&.{ long, .{ .remaining = 1, .passed = 0, .arrival = arrival } }).?;
        if (picked == 0) break;
        long.passed += 1;
        waited += 1;
        try testing.expect(waited <= 5);
    }
    try testing.expectEqual(@as(u32, 4), waited);
}

test "burst prefill: an unstarted short prompt wins the unit over the streams' repayment" {
    // Eight short prompts arriving together: every one of them is a burst prefill.
    try testing.expect(burstPrefillWins(true, 512, null));
    try testing.expect(burstPrefillWins(true, BURST_PREFILL_TOKENS, null));
    // Past the burst width, started already, or the streams waited too long: the share is repaid as before.
    try testing.expect(!burstPrefillWins(true, BURST_PREFILL_TOKENS + 1, null));
    try testing.expect(!burstPrefillWins(false, 512, null));
    try testing.expect(!burstPrefillWins(true, 512, BURST_DECODE_WAIT_NS));
    try testing.expect(burstPrefillWins(true, 512, BURST_DECODE_WAIT_NS - 1));
}

test "burst prefill pick: the earliest arrival of the burst, and none once a stream waited too long" {
    const burst = [_]BurstPrefillCand{
        .{ .unstarted = false, .uncached = 100, .arrival = 1 }, // already prefilling: not a burst candidate
        .{ .unstarted = true, .uncached = 9000, .arrival = 2 }, // long: repays the share first
        .{ .unstarted = true, .uncached = 512, .arrival = 7 },
        .{ .unstarted = true, .uncached = 512, .arrival = 3 },
    };
    try testing.expectEqual(@as(?usize, 3), pickBurstPrefill(&burst, null));
    try testing.expectEqual(@as(?usize, null), pickBurstPrefill(&burst, BURST_DECODE_WAIT_NS));
    try testing.expectEqual(@as(?usize, null), pickBurstPrefill(&.{}, null));
    // A burst of one short prompt behind started prefills still wins its unit.
    try testing.expectEqual(@as(?usize, 0), pickBurstPrefill(&.{
        .{ .unstarted = true, .uncached = BURST_PREFILL_TOKENS, .arrival = 1 },
    }, 0));
}

test "epoch clock: a lap has a sample only inside one epoch" {
    var c: EpochClock = .{};
    // Stopped: no sample, and the lap starts it.
    try testing.expectEqual(@as(?u64, null), c.lap(100, 7));
    try testing.expectEqual(@as(?u64, 40), c.lap(140, 7));
    try testing.expectEqual(@as(?u64, 25), c.read(165, 7));
    // The loop ran something else: the interval is no one's sample, and the clock restarts in the new epoch.
    try testing.expectEqual(@as(?u64, null), c.lap(900, 8));
    try testing.expectEqual(@as(?u64, 5), c.lap(905, 8));
    c.stop();
    try testing.expectEqual(@as(?u64, null), c.read(910, 8));
}

test "takeFront moves the taken items to the front in their order and keeps every item" {
    var items = [_]u8{ 1, 2, 3, 4, 5, 6 };
    const odd = struct {
        fn want(_: void, x: u8) bool {
            return x % 2 == 1;
        }
    }.want;
    try testing.expectEqual(@as(usize, 3), takeFront(u8, &items, {}, odd));
    try testing.expectEqualSlices(u8, &.{ 1, 3, 5, 2, 4, 6 }, &items);
    var none = [_]u8{ 2, 4 };
    try testing.expectEqual(@as(usize, 0), takeFront(u8, &none, {}, odd));
    try testing.expectEqualSlices(u8, &.{ 2, 4 }, &none);
    var all = [_]u8{ 1, 3 };
    try testing.expectEqual(@as(usize, 2), takeFront(u8, &all, {}, odd));
    try testing.expectEqualSlices(u8, &.{ 1, 3 }, &all);
}

test "admitPendingTick: more than 64 blocked models preserve FIFO without out-of-bounds slice" {
    const N_BLOCKED = MAX_BATCH_GROUP * 2 + 6; // 70 distinct blocked models (> 64)
    var cands: [N_BLOCKED + 2]AdmitCand = undefined;
    for (0..N_BLOCKED) |i| {
        // Blocked on max_kv_tokens (live 60 + req 50 > 100), so a later small req on the same model must still wait.
        cands[i] = .{
            .model = 0x1000 + i,
            .exclusive = false,
            .max_concurrent = 4,
            .reserved = 60,
            .reservation = 50,
            .max_kv_tokens = 100,
        };
    }
    // Follow-up small request for the 69th blocked model (past the 64-entry stack cache): must stay held behind it.
    cands[N_BLOCKED] = .{
        .model = 0x1000 + N_BLOCKED - 2,
        .exclusive = false,
        .max_concurrent = 4,
        .reserved = 60,
        .reservation = 10,
        .max_kv_tokens = 100,
    };
    // Unblocked distinct model at the tail must still admit.
    cands[N_BLOCKED + 1] = .{
        .model = 0x9000,
        .exclusive = false,
        .max_concurrent = 4,
        .reserved = 0,
        .reservation = 10,
        .max_kv_tokens = 100,
    };
    var out: [16]usize = undefined;
    var verdicts: [cands.len]AdmitVerdict = undefined;
    const admitted = admitPendingTick(&cands, &.{}, &out, &verdicts);
    try testing.expectEqual(@as(usize, 1), admitted);
    try testing.expectEqual(@as(usize, N_BLOCKED + 1), out[0]);
    for (verdicts[0..N_BLOCKED]) |v| try testing.expectEqual(AdmitVerdict.wait, v);
    try testing.expectEqual(AdmitVerdict.wait, verdicts[N_BLOCKED]);
    try testing.expectEqual(AdmitVerdict.admit, verdicts[N_BLOCKED + 1]);

    // Overflow + `out_full_at != null`: distinguish cap-blocked waits from `n >= out.len` waits past the 64-entry stack cache.
    var full_cands: [N_BLOCKED + 6]AdmitCand = undefined;
    // Candidate 0 fills `small_out` (`out_full_at = 1`).
    full_cands[0] = .{ .model = 0x8000, .exclusive = false, .max_concurrent = 4, .reserved = 0, .reservation = 10, .max_kv_tokens = 100 };
    // Candidates 1..N_BLOCKED: 69 blocked on max_kv_tokens + 1 blocked on max_concurrent, overflowing `blocked[64]`.
    for (0..N_BLOCKED - 1) |i| {
        full_cands[1 + i] = .{ .model = 0x1000 + i, .exclusive = false, .max_concurrent = 4, .reserved = 60, .reservation = 50, .max_kv_tokens = 100 };
    }
    full_cands[N_BLOCKED] = .{ .model = 0x1000 + N_BLOCKED - 1, .exclusive = false, .live = 2, .max_concurrent = 2, .reserved = 0, .reservation = 10, .max_kv_tokens = 100 };
    // Candidate N_BLOCKED + 1 (model 0x9000): fits caps, so it waits ONLY because `n >= small_out.len`.
    full_cands[N_BLOCKED + 1] = .{ .model = 0x9000, .exclusive = false, .max_concurrent = 4, .reserved = 0, .reservation = 10, .max_kv_tokens = 100 };
    // Follow-up for 0x9000 needing reclaim: must NOT be treated as blocked by the `out`-full wait above -> `.reclaim`.
    full_cands[N_BLOCKED + 2] = .{ .model = 0x9000, .exclusive = false, .max_concurrent = 4, .reserved = 0, .retained = 60, .reservation = 50, .max_kv_tokens = 100 };
    // Follow-up for the 69th kv-blocked model (past `out_full_at` and past `blocked[64]`): stays `.wait` instead of `.reclaim`.
    full_cands[N_BLOCKED + 3] = .{ .model = 0x1000 + N_BLOCKED - 2, .exclusive = false, .max_concurrent = 4, .reserved = 0, .retained = 60, .reservation = 50, .max_kv_tokens = 100 };
    // Follow-up for the 70th max_concurrent-blocked model (past `out_full_at` and past `blocked[64]`): stays `.wait` instead of `.reclaim`.
    full_cands[N_BLOCKED + 4] = .{ .model = 0x1000 + N_BLOCKED - 1, .exclusive = false, .live = 1, .max_concurrent = 4, .reserved = 0, .retained = 60, .reservation = 50, .max_kv_tokens = 100 };
    // Follow-up for model 0x8000 (admitted at 0, not blocked) needing reclaim: reaches `.reclaim`.
    full_cands[N_BLOCKED + 5] = .{ .model = 0x8000, .exclusive = false, .max_concurrent = 4, .reserved = 0, .retained = 60, .reservation = 50, .max_kv_tokens = 100 };

    var small_out: [1]usize = undefined;
    var full_verdicts: [full_cands.len]AdmitVerdict = undefined;
    try testing.expectEqual(@as(usize, 1), admitPendingTick(&full_cands, &.{}, &small_out, &full_verdicts));
    try testing.expectEqual(@as(usize, 0), small_out[0]);
    try testing.expectEqual(AdmitVerdict.admit, full_verdicts[0]);
    for (full_verdicts[1 .. N_BLOCKED + 2]) |v| try testing.expectEqual(AdmitVerdict.wait, v);
    try testing.expectEqual(AdmitVerdict.reclaim, full_verdicts[N_BLOCKED + 2]);
    try testing.expectEqual(AdmitVerdict.wait, full_verdicts[N_BLOCKED + 3]);
    try testing.expectEqual(AdmitVerdict.wait, full_verdicts[N_BLOCKED + 4]);
    try testing.expectEqual(AdmitVerdict.reclaim, full_verdicts[N_BLOCKED + 5]);
}

test "ModelDecodeShare: <= 1 distinct model bypasses and resets state" {
    var ms: ModelDecodeShare = .{};
    try testing.expectEqual(@as(?usize, null), ms.pick(&.{}));
    try testing.expectEqual(@as(usize, 0), ms.len);
    try testing.expectEqual(@as(?usize, null), ms.pick(&.{0x100}));
    try testing.expectEqual(@as(?usize, null), ms.pick(&.{ 0x100, 0x100, 0x100 }));
    try testing.expectEqual(@as(usize, 0), ms.len);

    // Engage 2 models, charge one, then return to 1 model -> must reset cleanly.
    const picked = ms.pick(&.{ 0x100, 0x200 });
    try testing.expect(picked != null);
    try testing.expectEqual(@as(usize, 2), ms.len);
    ms.record(picked.?, 200 * std.time.ns_per_ms);
    try testing.expectEqual(@as(?usize, null), ms.pick(&.{0x100}));
    try testing.expectEqual(@as(usize, 0), ms.len);
    try testing.expectEqual(@as(usize, 0), ms.last_picked);
}

test "ModelDecodeShare: 35ms vs 229ms converges to 50/50 wall time (~6-7 fast ticks per slow tick)" {
    const fast: usize = 0x1000;
    const slow: usize = 0x2000;
    const fast_ns: u64 = 35 * std.time.ns_per_ms;
    const slow_ns: u64 = 229 * std.time.ns_per_ms;

    var ms: ModelDecodeShare = .{};
    var fast_ticks: u64 = 0;
    var slow_ticks: u64 = 0;
    var fast_wall: u64 = 0;
    var slow_wall: u64 = 0;

    // Include duplicate model entries to mirror multiple concurrent slots on the same model.
    const active = [_]usize{ fast, fast, slow, fast };
    for (0..150) |_| {
        const chosen = ms.pick(&active) orelse return error.TestUnexpectedResult;
        if (chosen == fast) {
            fast_ticks += 1;
            fast_wall += fast_ns;
            ms.record(fast, fast_ns);
        } else {
            try testing.expectEqual(slow, chosen);
            slow_ticks += 1;
            slow_wall += slow_ns;
            ms.record(slow, slow_ns);
        }
        // At every tick boundary, wall-time difference stays within one slow tick.
        const diff = if (fast_wall >= slow_wall) fast_wall - slow_wall else slow_wall - fast_wall;
        try testing.expect(diff <= slow_ns);
    }

    // 229 / 35 = 6.543 -> ~130 fast ticks, ~20 slow ticks (ratio 6.0..7.0).
    try testing.expect(slow_ticks >= 18 and slow_ticks <= 22);
    try testing.expect(fast_ticks >= slow_ticks * 6 and fast_ticks <= slow_ticks * 7);
    const total_wall: f64 = @floatFromInt(fast_wall + slow_wall);
    const fast_frac: f64 = @as(f64, @floatFromInt(fast_wall)) / total_wall;
    try testing.expect(fast_frac >= 0.47 and fast_frac <= 0.53);
}

test "ModelDecodeShare: 3-model equal 1/3 wall-time share and zero-ns tie round-robin" {
    const m1: usize = 0x10;
    const m2: usize = 0x20;
    const m3: usize = 0x30;
    var ms: ModelDecodeShare = .{};

    // 0-ns ticks must round-robin cleanly without starving any model.
    const first = ms.pick(&.{ m1, m2, m3 }).?;
    ms.record(first, 0);
    const second = ms.pick(&.{ m1, m2, m3 }).?;
    ms.record(second, 0);
    const third = ms.pick(&.{ m1, m2, m3 }).?;
    ms.record(third, 0);
    try testing.expect(first != second and second != third and first != third);

    ms.reset();
    const costs = [_]u64{ 20 * std.time.ns_per_ms, 60 * std.time.ns_per_ms, 180 * std.time.ns_per_ms };
    const ids = [_]usize{ m1, m2, m3 };
    var walls = [_]u64{ 0, 0, 0 };
    for (0..180) |_| {
        const chosen = ms.pick(&ids).?;
        const idx: usize = if (chosen == m1) 0 else if (chosen == m2) 1 else 2;
        walls[idx] += costs[idx];
        ms.record(chosen, costs[idx]);
    }
    const tot: f64 = @floatFromInt(walls[0] + walls[1] + walls[2]);
    for (walls) |w| {
        const frac = @as(f64, @floatFromInt(w)) / tot;
        try testing.expect(frac >= 0.30 and frac <= 0.37);
    }
}

test "ModelDecodeShare: dynamic join starts at active min (no burst starvation) and overflow-safe rebase" {
    const a: usize = 0xA;
    const b: usize = 0xB;
    const c: usize = 0xC;
    var ms: ModelDecodeShare = .{};

    // Run A and B until B holds a large spent lead (194ms ahead of A).
    try testing.expectEqual(@as(?usize, a), ms.pick(&.{ a, b }));
    ms.record(a, 35 * std.time.ns_per_ms);
    try testing.expectEqual(@as(?usize, b), ms.pick(&.{ a, b }));
    ms.record(b, 229 * std.time.ns_per_ms);

    // C joins alongside A and B: C starts at min(spent_ns) == 0, NOT behind B by 194ms nor ahead of A.
    const next1 = ms.pick(&.{ a, b, c }).?;
    try testing.expect(next1 == a or next1 == c);
    ms.record(next1, 35 * std.time.ns_per_ms);
    const next2 = ms.pick(&.{ a, b, c }).?;
    // Whichever of {a, c} did not run runs next, proving neither bursts ahead of the other.
    try testing.expect(next2 == (if (next1 == a) c else a));
    ms.record(next2, 35 * std.time.ns_per_ms);

    // A departs while C and B stay: rebasing prevents stale debt from A affecting B vs C.
    const after_leave = ms.pick(&.{ b, c }).?;
    try testing.expectEqual(c, after_leave);
    try testing.expectEqual(@as(usize, 2), ms.len);

    // Overflow safety under huge tick_ns: charging both models equally saturates without wrapping
    // and preserves the pre-existing 159ms difference (`b = 159ms, c = 0`).
    const huge: u64 = std.math.maxInt(u64) - 10;
    ms.record(c, huge);
    try testing.expectEqual(@as(?usize, b), ms.pick(&.{ b, c }));
    ms.record(b, huge);
    try testing.expectEqual(@as(u64, 159 * std.time.ns_per_ms), ms.entries[ms.find(b).?].spent_ns);
    try testing.expectEqual(@as(u64, 0), ms.entries[ms.find(c).?].spent_ns);
}

test "yieldBeforePrefillFinish requires interleave, a real chunk, and active decoders" {
    try testing.expect(yieldBeforePrefillFinish(true, true, true));
    try testing.expect(!yieldBeforePrefillFinish(false, true, true));
    try testing.expect(!yieldBeforePrefillFinish(true, false, true));
    try testing.expect(!yieldBeforePrefillFinish(true, true, false));
}

test "DecodeShare: per-model clean_tick_ns isolates fast and slow co-resident models in both directions" {
    const ms = std.time.ns_per_ms;
    const fast: usize = 0x1000;
    const slow: usize = 0x2000;
    const fast_ns: u64 = 35 * ms;
    const slow_ns: u64 = 229 * ms;

    var share: DecodeShare = .{};
    // 1. Fast model sets its 35ms clean baseline.
    try testing.expectEqual(@as(u64, 0), share.decodeRanFor(fast, fast_ns));

    // Prefill runs (100ms), then first post-prefill tick runs slow model (unseen -> no clamp!).
    share.prefillRan(100 * ms);
    try testing.expectEqual(@as(u64, 0), share.decodeRanFor(slow, slow_ns));
    try testing.expectEqual(slow_ns, share.spent_ns);
    try testing.expectEqual(100 * ms, share.unit_ns);

    // Second tick (n == 1) on slow model establishes slow's 229ms clean baseline without overwriting fast's 35ms!
    try testing.expectEqual(@as(u64, 0), share.decodeRanFor(slow, slow_ns));

    // 2. Slow -> fast direction: prefill leaves 200ms GPU tail on fast's first post-prefill tick (235ms total).
    //    Must split against fast's own 35ms baseline (TAIL_TICKS * 35ms = 70ms), NOT slow's 229ms baseline!
    share.prefillRan(100 * ms);
    const tail_on_fast = share.decodeRanFor(fast, fast_ns + 200 * ms);
    try testing.expectEqual((235 - 70) * ms, tail_on_fast);
    try testing.expectEqual(70 * ms, share.spent_ns);
    try testing.expectEqual((100 + 165) * ms, share.unit_ns);

    // 3. Fast -> slow direction with both baselines established: clean 229ms slow tick after prefill is NOT clamped!
    share.prefillRan(100 * ms);
    try testing.expectEqual(@as(u64, 0), share.decodeRanFor(slow, slow_ns));
    try testing.expectEqual(slow_ns, share.spent_ns);
    try testing.expectEqual(100 * ms, share.unit_ns);
}

test "ModelDecodeShare.pickHosted balances hosted models without pruning or resetting the suspended host model" {
    const ms = std.time.ns_per_ms;
    const host: usize = 0x1000;
    const qwen: usize = 0x2000;
    const mlx_m: usize = 0x3000;

    var ms_share: ModelDecodeShare = .{};
    try testing.expectEqual(@as(?usize, null), ms_share.pickHosted(&.{}));

    // Seed balance with host ahead of qwen (e.g. host ran 50ms, qwen 0ms).
    try testing.expectEqual(@as(?usize, host), ms_share.pick(&.{ host, qwen }));
    ms_share.record(host, 50 * ms);
    try testing.expectEqual(@as(usize, 2), ms_share.len);

    // Single eligible hosted model must NOT reset `ms_share` or prune `host`.
    try testing.expectEqual(@as(?usize, qwen), ms_share.pickHosted(&.{qwen}));
    try testing.expectEqual(@as(usize, 2), ms_share.len);
    ms_share.record(qwen, 70 * ms);
    // Rebased: host has 0ms, qwen now has 20ms -> top-level pick chooses host next!
    try testing.expectEqual(@as(?usize, host), ms_share.pick(&.{ host, qwen }));

    // Two eligible hosted models beside suspended host: minimum spent_ns wins, tie round-robins, host stays tracked.
    ms_share.reset();
    _ = ms_share.pick(&.{ host, qwen, mlx_m });
    ms_share.record(host, 40 * ms);
    ms_share.record(qwen, 30 * ms);
    ms_share.record(mlx_m, 10 * ms);
    // mlx_m (0ms after rebase) beats qwen (20ms); host (30ms) remains intact.
    try testing.expectEqual(@as(?usize, mlx_m), ms_share.pickHosted(&.{ qwen, mlx_m }));
    ms_share.record(mlx_m, 20 * ms);
    try testing.expectEqual(@as(usize, 3), ms_share.len);
    // Now qwen (20ms) and mlx_m (20ms) are tied -> rotates past last_picked (mlx_m) to qwen.
    try testing.expectEqual(@as(?usize, qwen), ms_share.pickHosted(&.{ qwen, mlx_m }));
    try testing.expect(ms_share.find(host) != null);
}

test "ModelDecodeShare.pickHosted inserts unseen models to prevent starvation and ensure empty-share wall-time fairness" {
    const ms = std.time.ns_per_ms;
    const model_a: usize = 0x1000;
    const model_b: usize = 0x2000;
    const model_c: usize = 0x3000;

    // (a) 3-model [A suspended, B seen, C unseen]: C must be inserted so record(C, h_ns) increments its spent_ns
    //     and C cannot starve B forever while A's balance stays preserved.
    var share: ModelDecodeShare = .{};
    _ = share.pick(&.{ model_a, model_b });
    share.record(model_a, 60 * ms);
    share.record(model_b, 20 * ms); // after rebase: A=40ms, B=0ms
    try testing.expectEqual(@as(usize, 2), share.len);

    // First hosted pick sees [B, C]: C is inserted at 0ms, B is at 0ms (last_picked was A -> starts at B).
    const p1 = share.pickHosted(&.{ model_b, model_c }).?;
    try testing.expectEqual(@as(usize, 3), share.len);
    try testing.expect(share.find(model_a) != null);
    try testing.expect(share.find(model_c) != null);
    share.record(p1, 15 * ms);

    // Second hosted pick MUST choose the other model (0ms < 15ms), and recording 30ms puts it ahead!
    const p2 = share.pickHosted(&.{ model_b, model_c }).?;
    try testing.expect(p2 != p1);
    share.record(p2, 30 * ms);

    // Third hosted pick MUST return to p1 (15ms < 30ms) -> zero starvation!
    const p3 = share.pickHosted(&.{ model_b, model_c }).?;
    try testing.expectEqual(p1, p3);
    try testing.expect(share.find(model_a) != null);

    // (b) Empty share (e.g. runPrefill) with fast B (10ms) and slow C (40ms): converges to wall-time fairness.
    var prefill_share: ModelDecodeShare = .{};
    try testing.expectEqual(@as(usize, 0), prefill_share.len);
    var b_ns: u64 = 0;
    var c_ns: u64 = 0;
    for (0..10) |_| {
        const chosen = prefill_share.pickHosted(&.{ model_b, model_c }).?;
        const tick_ns: u64 = if (chosen == model_b) 10 * ms else 40 * ms;
        prefill_share.record(chosen, tick_ns);
        if (chosen == model_b) b_ns += tick_ns else c_ns += tick_ns;
    }
    try testing.expectEqual(@as(usize, 2), prefill_share.len);
    // 8 ticks of B (80ms) + 2 ticks of C (80ms) = exact 50/50 wall-time share!
    try testing.expectEqual(80 * ms, b_ns);
    try testing.expectEqual(80 * ms, c_ns);

    // (c) Single unseen eligible model while share already tracks host A: inserts B so host A's balance tracks against B.
    var two_share: ModelDecodeShare = .{};
    two_share.entries[0] = .{ .model = model_a, .spent_ns = 30 * ms };
    two_share.len = 1;
    try testing.expectEqual(@as(?usize, model_b), two_share.pickHosted(&.{model_b}));
    try testing.expectEqual(@as(usize, 2), two_share.len);
    two_share.record(model_b, 50 * ms);
    try testing.expectEqual(@as(?usize, model_a), two_share.pick(&.{ model_a, model_b }));
}

test "S7 admitPendingTick: O(C) accumulator matches original O(C^3) reference across models, own_ids, caps, saturation, and overflow" {
    const refAdmit = struct {
        fn run(cands: []const AdmitCand, active: []const AdmitCand, out: []usize, verdicts: []AdmitVerdict) usize {
            var n: usize = 0;
            var blocked: [MAX_BATCH_GROUP * 2]usize = undefined;
            var n_blocked: usize = 0;
            var overflow = false;
            var out_full_at: ?usize = if (out.len == 0) 0 else null;
            for (cands, 0..) |c, i| {
                verdicts[i] = .wait;
                if (c.max_kv_tokens > 0 and c.reservation > c.max_kv_tokens) {
                    verdicts[i] = .refuse;
                    continue;
                }
                var is_blocked = false;
                for (blocked[0..n_blocked]) |m| {
                    if (m == c.model) {
                        is_blocked = true;
                        break;
                    }
                }
                if (!is_blocked and overflow) {
                    is_blocked = modelBlockedFallback(cands, verdicts[0..i], active, out[0..n], out_full_at, c.model);
                }
                if (is_blocked) continue;
                if (c.exclusive and exclusiveClaimed(cands, active, out[0..n], c.model)) continue;
                var tick_live: u32 = 0;
                for (out[0..n]) |j| if (cands[j].model == c.model) {
                    tick_live += 1;
                };
                if (c.max_concurrent > 0 and c.live +| tick_live >= c.max_concurrent) {
                    if (n_blocked < blocked.len) {
                        blocked[n_blocked] = c.model;
                        n_blocked += 1;
                    } else overflow = true;
                    continue;
                }
                if (c.max_kv_tokens > 0) {
                    const held_tokens = heldTokensFor(c, cands, verdicts[0 .. i + 1]);
                    const live_tokens = held_tokens.live +| c.reservation;
                    if (live_tokens > c.max_kv_tokens) {
                        if (n_blocked < blocked.len) {
                            blocked[n_blocked] = c.model;
                            n_blocked += 1;
                        } else overflow = true;
                        continue;
                    }
                    if (held_tokens.retained > 0 and live_tokens +| held_tokens.retained > c.max_kv_tokens) {
                        verdicts[i] = .reclaim;
                        if (n_blocked < blocked.len) {
                            blocked[n_blocked] = c.model;
                            n_blocked += 1;
                        } else overflow = true;
                        continue;
                    }
                }
                if (n >= out.len) continue;
                verdicts[i] = .admit;
                out[n] = i;
                n += 1;
                if (n == out.len and out_full_at == null) out_full_at = i + 1;
            }
            return n;
        }
    }.run;

    var prng = std.Random.DefaultPrng.init(0x57_AD_0001);
    const rnd = prng.random();

    // 1. Randomized differential fuzz over 1..4 models, own_id dedup, exclusive, active, caps, out.len in {0, 1, 4, 16, 64}.
    for (0..64) |trial| {
        const n_cands: usize = if (trial == 0) 0 else rnd.uintLessThan(usize, 64) + 1;
        const n_active: usize = rnd.uintLessThan(usize, 6);
        var cands: [64]AdmitCand = undefined;
        var active: [6]AdmitCand = undefined;
        for (0..n_active) |a| {
            active[a] = .{
                .model = 0x100 + rnd.uintLessThan(usize, 4),
                .exclusive = rnd.boolean(),
            };
        }
        for (0..n_cands) |i| {
            const own_id: u64 = if (rnd.uintLessThan(u8, 4) == 0) 0 else 1 + rnd.uintLessThan(u64, 5);
            const retained: u64 = rnd.uintLessThan(u64, 80);
            const own_ret: u64 = if (own_id == 0) 0 else rnd.uintLessThan(u64, 30);
            cands[i] = .{
                .model = 0x100 + rnd.uintLessThan(usize, 4),
                .exclusive = rnd.uintLessThan(u8, 5) == 0,
                .live = rnd.uintLessThan(u32, 3),
                .reserved = rnd.uintLessThan(u64, 50),
                .retained = retained,
                .own_retained = own_ret,
                .own_id = own_id,
                .reservation = rnd.uintLessThan(u64, 60),
                .max_concurrent = rnd.uintLessThan(u32, 5),
                .max_kv_tokens = if (rnd.uintLessThan(u8, 5) == 0) 0 else 40 + rnd.uintLessThan(u64, 160),
            };
        }
        for ([_]usize{ 0, 1, 4, 16, 64 }) |out_len| {
            var got_out: [64]usize = undefined;
            var ref_out: [64]usize = undefined;
            var got_v: [64]AdmitVerdict = undefined;
            var ref_v: [64]AdmitVerdict = undefined;
            const got_n = admitPendingTick(cands[0..n_cands], active[0..n_active], got_out[0..out_len], got_v[0..n_cands]);
            const ref_n = refAdmit(cands[0..n_cands], active[0..n_active], ref_out[0..out_len], ref_v[0..n_cands]);
            try testing.expectEqual(ref_n, got_n);
            try testing.expectEqualSlices(usize, ref_out[0..ref_n], got_out[0..got_n]);
            try testing.expectEqualSlices(AdmitVerdict, ref_v[0..n_cands], got_v[0..n_cands]);
        }
    }

    // 2. Overflow >64 distinct models AND >64 admitted distinct own_ids + u64 own_retained saturation.
    var big_cands: [76]AdmitCand = undefined;
    for (&big_cands, 0..) |*c, i| {
        c.* = .{
            .model = if (i < 70) 0xA000 else 0xB000 + (i - 70),
            .exclusive = false,
            .retained = 1000,
            .own_retained = if (i < 2) std.math.maxInt(u64) - 5 else 10,
            .own_id = @intCast(i + 1),
            .reservation = 1,
            .max_kv_tokens = 10_000,
        };
    }
    var got_out2: [76]usize = undefined;
    var ref_out2: [76]usize = undefined;
    var got_v2: [76]AdmitVerdict = undefined;
    var ref_v2: [76]AdmitVerdict = undefined;
    const gn2 = admitPendingTick(&big_cands, &.{}, &got_out2, &got_v2);
    const rn2 = refAdmit(&big_cands, &.{}, &ref_out2, &ref_v2);
    try testing.expectEqual(rn2, gn2);
    try testing.expectEqualSlices(usize, ref_out2[0..rn2], got_out2[0..gn2]);
    try testing.expectEqualSlices(AdmitVerdict, &ref_v2, &got_v2);
}

test "admitPendingTick: max_cap_saturation and credit_saturated prevent u64.max bypass (proof/sched-batch/Admission.lean)" {
    const top = std.math.maxInt(u64);
    var out: [4]usize = undefined;
    var verdicts: [1]AdmitVerdict = undefined;

    // `Admission.max_cap_saturation`: cap = u64.max, live base = u64.max, ask = 1 must wait (not admit).
    const sat_live = [_]AdmitCand{.{
        .model = 0x1,
        .exclusive = false,
        .reserved = top,
        .reservation = 1,
        .max_kv_tokens = top,
    }};
    try testing.expectEqual(@as(usize, 0), admitPendingTick(&sat_live, &.{}, &out, &verdicts));
    try testing.expectEqual(AdmitVerdict.wait, verdicts[0]);

    // Retained tokens pushing past u64.max require reclaim instead of saturating past cap.
    const sat_ret = [_]AdmitCand{.{
        .model = 0x1,
        .exclusive = false,
        .reserved = top - 10,
        .retained = 1,
        .reservation = 10,
        .max_kv_tokens = top,
    }};
    try testing.expectEqual(@as(usize, 0), admitPendingTick(&sat_ret, &.{}, &out, &verdicts));
    try testing.expectEqual(AdmitVerdict.reclaim, verdicts[0]);

    // `reservation_overflow` (prompt + max_tokens > u64.max) refuses even at cap = u64.max.
    const over_ask = [_]AdmitCand{.{
        .model = 0x1,
        .exclusive = false,
        .reservation = top,
        .reservation_overflow = true,
        .max_kv_tokens = top,
    }};
    try testing.expectEqual(@as(usize, 0), admitPendingTick(&over_ask, &.{}, &out, &verdicts));
    try testing.expectEqual(AdmitVerdict.refuse, verdicts[0]);

    // `reserved_overflow` (live sum > u64.max) blocks even a 0-token ask at cap = u64.max.
    const over_live = [_]AdmitCand{.{
        .model = 0x1,
        .exclusive = false,
        .reserved = top,
        .reserved_overflow = true,
        .reservation = 0,
        .max_kv_tokens = top,
    }};
    try testing.expectEqual(@as(usize, 0), admitPendingTick(&over_live, &.{}, &out, &verdicts));
    try testing.expectEqual(AdmitVerdict.wait, verdicts[0]);

    // `Admission.credit_saturated`: saturating credit sum avoids overflow and matches truncated subtraction.
    const cred_cands = [_]AdmitCand{
        .{ .model = 0x2, .exclusive = false, .retained = 100, .own_retained = top - 5, .own_id = 1, .reservation = 1, .max_kv_tokens = 1000 },
        .{ .model = 0x2, .exclusive = false, .retained = 100, .own_retained = 10, .own_id = 2, .reservation = 1, .max_kv_tokens = 1000 },
    };
    const held = heldTokensFor(cred_cands[1], &cred_cands, &.{ .admit, .wait });
    try testing.expectEqual(@as(u64, 0), held.retained);
}
