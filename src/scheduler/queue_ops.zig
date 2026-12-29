//! Acyclic leaf owning request submission/continuation/completion queues, cleanup &
//! pass-synchronization primitives, shutdown & gauge snapshots, prompt respelling &
//! pending admission, slot drain & SSM group teardown eviction, and live KV/token metrics.
//!
//! Kept strictly acyclic under `src/scheduler/`: never imports `../scheduler.zig`,
//! `../server.zig`, `../slot_admission.zig`, `../slot_outcome.zig`, `../vision_queue.zig`,
//! or architecture modules. Concrete `Scheduler`, `Slot`, and hooks are supplied by
//! `src/scheduler.zig` via `Deps`.
const std = @import("std");
const sched = @import("../arch/sched.zig");
const scheduler_mod = @import("../scheduler.zig");
const slot_admission = @import("../slot_admission.zig");
const slot_outcome = @import("../slot_outcome.zig");
const vision_queue = @import("../media_types.zig");
const build_options = @import("build_options");
const arch_handle = @import("../arch/handle.zig");
const split = @import("../unit_split.zig");
const billing_call = @import("../billing/engine_call.zig");
const ledger_mod = @import("../billing/ledger.zig");
const log = @import("../log.zig");
const timeline = @import("../timeline_trace.zig");
const kv_offload_types = @import("../kv_offload/types.zig");
const metrics_mod = @import("../metrics.zig");
const mlx = @import("../tensor.zig");
const model_mod = @import("../model.zig");
const model_registry_mod = @import("../model_registry.zig");
const prefix_cache_mod = @import("../prefix_cache_client.zig");
const trunk = @import("../trunk.zig");

const ModelConfig = model_mod.ModelConfig;
const LoadedModel = model_registry_mod.LoadedModel;

/// Appends a non-zero media token ID to `extras` without duplicating an entry already collected.
fn pushMediaExtra(extras: *[16]u32, n: *usize, id: u32) void {
    if (id == 0 or n.* >= extras.len) return;
    for (extras[0..n.*]) |x| if (x == id) return;
    extras[n.*] = id;
    n.* += 1;
}

fn isOptionalStruct(comptime T: type) bool {
    return switch (@typeInfo(T)) {
        .optional => |o| switch (@typeInfo(o.child)) {
            .@"struct" => true,
            else => false,
        },
        else => false,
    };
}

/// Every prompt-visible media placeholder/delimiter ID a config declares: the shared vision/video
/// fields plus any arch `OwnConfig` image/video delimiters, deduplicated. Arch-specific fields are found by
/// reflection so this leaf never names an architecture.
fn collectMediaExtraSpecials(cfg: *const ModelConfig, extras: *[16]u32, n: *usize) void {
    pushMediaExtra(extras, n, cfg.image_token_id);
    pushMediaExtra(extras, n, cfg.video_token_id);
    pushMediaExtra(extras, n, cfg.vision_start_token_id);
    pushMediaExtra(extras, n, cfg.vision_end_token_id);
    const sinfo = @typeInfo(ModelConfig).@"struct";
    inline for (sinfo.field_names, sinfo.field_types) |fname, FType| {
        if (comptime isOptionalStruct(FType)) {
            if (@field(cfg, fname)) |v| {
                inline for (.{
                    "image_id",
                    "image_token_id",
                    "image_start_id",
                    "image_start_token_id",
                    "image_end_id",
                    "image_end_token_id",
                    "image_newline_id",
                    "image_newline_token_id",
                    "video_id",
                    "video_token_id",
                    "video_start_token_id",
                    "video_end_token_id",
                }) |name| {
                    if (comptime @hasField(@TypeOf(v), name)) {
                        const F = @FieldType(@TypeOf(v), name);
                        if (F == u32) {
                            pushMediaExtra(extras, n, @field(v, name));
                        } else if (F == ?u32) {
                            if (@field(v, name)) |id| pushMediaExtra(extras, n, id);
                        }
                    }
                }
            }
        }
    }
}

pub const TO_PREFILL_MAX = 16;

pub const GaugeState = @import("state.zig").GaugeState;

const Scheduler = scheduler_mod.Scheduler;
const Slot = scheduler_mod.Slot;
const SubmitParams = scheduler_mod.SubmitParams;

/// What one inference pass takes under `queue_mu` for teardown and admin commands.
pub const TeardownTake = scheduler_mod.state_mod.TeardownTake;

/// Submit a new request. Builds a Slot, queues it, returns the handle.
/// Blocks if the queue is full (i.e. `in_flight >= queue_cap`). When
/// the scheduler is shutting down this returns `error.Shutdown`.
pub fn submit(self: *Scheduler, params: SubmitParams) !*Slot {
    const slot = initSlot(self, params) catch |err| {
        if (params.vision_embeddings) |ve| orphanVision(self, ve);
        if (params.deferred_media) |d| d.deinit();
        return err;
    };
    // The slot may own GPU arrays that only the inference thread frees.
    errdefer abandon(self, slot);

    self.queue_mu.lockUncancelable(self.io);
    defer self.queue_mu.unlock(self.io);

    while (self.in_flight >= self.queue_cap and !self.refusingLocked()) {
        self.submit_cond.waitUncancelable(self.io, &self.queue_mu);
    }
    if (self.refusingLocked()) return error.Shutdown;

    try self.prefilling.ensureUnusedCapacity(self.allocator, self.in_flight + 1);
    // The stable id the log lines and the `/metrics.json` session rows carry, stamped before the slot becomes
    // visible to the inference thread; immutable from here.
    slot.request_id = params.request_id orelse self.takeRequestId();
    if (comptime build_options.test_seams) self.submitted_for_test += 1;

    try self.pending.append(self.allocator, slot);
    if (comptime build_options.test_seams) if (self.end_turn_for_test) |e| if (e.cache_key == params.cache_key) {
        self.end_turn_for_test = null;
        slot.max_tokens = @min(slot.max_tokens, e.after);
        slot.end_turn_at_cap_for_test = true;
    };
    self.in_flight += 1;
    self.queue_cond.broadcast(self.io);
    return slot;
}

/// Atomically hands `old_slot` (a completed thought-head slot) off to the cleanup queue and
/// enqueues its once-only continuation `params` without waiting on `in_flight >= queue_cap`.
/// Net change to `in_flight` is zero, preventing queue deadlocks when `queue_cap` requests are
/// all in flight while immediately releasing `old_slot`'s GPU state and `live_hold` reservation.
pub fn replaceForContinuation(self: *Scheduler, old_slot: *Slot, params: SubmitParams) !*Slot {
    const cont = initSlot(self, params) catch |err| {
        if (params.vision_embeddings) |ve| orphanVision(self, ve);
        if (params.deferred_media) |d| d.deinit();
        return err;
    };
    // The slot may own GPU arrays that only the inference thread frees.
    errdefer abandon(self, cont);

    self.queue_mu.lockUncancelable(self.io);
    defer self.queue_mu.unlock(self.io);

    if (self.refusingLocked()) return error.Shutdown;
    waitPassesOut(self, &old_slot.in_pass);
    if (self.refusingLocked()) return error.Shutdown;

    try self.prefilling.ensureUnusedCapacity(self.allocator, self.in_flight + 1);
    cont.request_id = params.request_id orelse self.takeRequestId();
    try self.pending.append(self.allocator, cont);
    if (comptime build_options.test_seams) {
        self.submitted_for_test += 1;
        if (self.end_turn_for_test) |e| if (e.cache_key == params.cache_key) {
            self.end_turn_for_test = null;
            cont.max_tokens = @min(cont.max_tokens, e.after);
            cont.end_turn_at_cap_for_test = true;
        };
    }

    // Infallible handoff: detach `old_slot`, remove it from active lists, hand over metrics,
    // and queue it for cleanup on the inference thread while keeping `in_flight` unchanged.
    old_slot.detached.store(true, .release);
    var i: usize = 0;
    while (i < self.pending.items.len) : (i += 1) {
        if (self.pending.items[i] == old_slot) {
            _ = self.pending.orderedRemove(i);
            break;
        }
    }
    i = 0;
    while (i < self.decoding.items.len) : (i += 1) {
        if (self.decoding.items[i] == old_slot) {
            _ = self.decoding.orderedRemove(i);
            break;
        }
    }
    slot_outcome.handOver(old_slot);
    pushCleanupLocked(self, old_slot);
    self.queue_cond.broadcast(self.io);
    return cont;
}

pub fn abandon(self: *Scheduler, slot: *Slot) void {
    self.queue_mu.lockUncancelable(self.io);
    defer self.queue_mu.unlock(self.io);
    slot.abandoned_next = self.abandoned;
    self.abandoned = slot;
    self.queue_cond.broadcast(self.io);
}

pub fn initSlot(self: *Scheduler, params: SubmitParams) !*Slot {
    // The table became the slot's with the call (`SubmitParams.mrope_pos`): with no slot made, it is freed here.
    errdefer if (params.mrope_pos) |table| self.allocator.free(table);
    if ((params.full_prompt orelse params.prompt_ids).len == 0) return error.EmptyPrompt;
    const slot_config: *const ModelConfig = params.model.config orelse return error.ModelNotReady;
    const eff_kv_quant = params.kv_quant_config orelse
        trunk.KvCacheChoice.resolve(self.kv_quant, slot_config.overrides.kv_quant).config;
    try sched.checkKvQuant(slot_config, eff_kv_quant);
    return Slot.init(self.allocator, self.io, slot_config, params, eff_kv_quant);
}

/// `submit` failed before any slot owned `ve`; only the inference thread may free it. Waits
/// for room rather than allocating; a shutting-down scheduler drops it with the process.
pub fn orphanVision(self: *Scheduler, ve: mlx.mlx_array) void {
    self.queue_mu.lockUncancelable(self.io);
    defer self.queue_mu.unlock(self.io);
    while (self.orphan_vision_n == vision_queue.orphan_vision_cap and !self.refusingLocked()) {
        self.submit_cond.waitUncancelable(self.io, &self.queue_mu);
    }
    if (self.orphan_vision_n == vision_queue.orphan_vision_cap) return;
    self.orphan_vision[self.orphan_vision_n] = ve;
    self.orphan_vision_n += 1;
    self.queue_cond.broadcast(self.io);
}

/// Hand the slot off to the inference thread for cleanup, and notify any
/// submitter waiting for queue space. Must be called once per slot
/// returned by `submit`. Safe whether or not the slot finished normally.
pub fn complete(self: *Scheduler, slot: *Slot) void {
    // Distinguish a normal or errored client detach from cancellation: finished or
    // errored slots set `detached` without touching `cancelled` or `cancelReason()`,
    // whereas unfinished detaches assign a cancel reason and mark `cancelled` so any
    // in-flight prefill or decode pass aborts before `waitPassesOut`. Idempotent.
    slot.out_mu.lockUncancelable(self.io);
    const ended_cleanly = slot.finished or slot.error_code != null;
    slot.out_mu.unlock(self.io);
    slot.detached.store(true, .release);
    if (!ended_cleanly) {
        slot.recordCancelReason(if (slot.stop_hit.load(.acquire)) .stop_sequence else .client_cancel);
        slot.cancelled.store(true, .release);
    }

    self.queue_mu.lockUncancelable(self.io);

    // Remove from pending (rare — only if conn thread cancels before
    // prefill) and from decoding (the common case). After this, only the
    // cleanup queue references the slot, so the next inference-thread
    // cleanup drain can safely deinit it.
    var i: usize = 0;
    while (i < self.pending.items.len) : (i += 1) {
        if (self.pending.items[i] == slot) {
            _ = self.pending.orderedRemove(i);
            break;
        }
    }
    // No new pass can take it (cancelled, detached, finished, or errored); wait out
    // the one that has it. It stays in `decoding` meanwhile, so exclusive admission sees
    // it until it reaches the cleanup queue, unless a cull already dropped it (`commitsAtCull`).
    waitPassesOut(self, &slot.in_pass);
    i = 0;
    while (i < self.decoding.items.len) : (i += 1) {
        if (self.decoding.items[i] == slot) {
            _ = self.decoding.orderedRemove(i);
            break;
        }
    }

    pushCleanupLocked(self, slot);
    if (self.in_flight > 0) self.in_flight -= 1;
    self.queue_cond.broadcast(self.io); // wake inference thread to drain
    self.submit_cond.broadcast(self.io); // wake any blocked submitter
    self.queue_mu.unlock(self.io);
}

/// Appends `slot` to the FIFO cleanup list (queue_mu held).
pub fn pushCleanupLocked(self: *Scheduler, slot: *Slot) void {
    std.debug.assert(slot.cleanup_next == null and self.cleanup_tail != slot);
    slot.cleanup_next = null;
    if (self.cleanup_tail) |tail| {
        tail.cleanup_next = slot;
    } else {
        self.cleanup_head = slot;
    }
    self.cleanup_tail = slot;
}

/// Pops the oldest slot from the FIFO cleanup list (queue_mu held, or single-threaded teardown).
pub fn popCleanupLocked(self: *Scheduler) ?*Slot {
    const head = self.cleanup_head orelse return null;
    self.cleanup_head = head.cleanup_next;
    if (self.cleanup_head == null) self.cleanup_tail = null;
    head.cleanup_next = null;
    return head;
}

/// True once both the cleanup list and the abandoned list are empty (queue_mu held).
pub fn cleanupSettledLocked(self: *const Scheduler) bool {
    return self.cleanup_head == null and self.abandoned == null;
}

/// Drains all queued cleanup slots through `drainSlots` in batches of 16 (inference thread / tests).
pub fn drainCleanupQueue(self: *Scheduler) void {
    while (true) {
        var batch: [16]*Slot = undefined;
        var n: usize = 0;
        {
            self.queue_mu.lockUncancelable(self.io);
            defer self.queue_mu.unlock(self.io);
            while (n < batch.len) {
                batch[n] = popCleanupLocked(self) orelse break;
                n += 1;
            }
        }
        if (n == 0) return;
        drainSlots(self, batch[0..n]);
    }
}

/// Frees every queued cleanup slot directly without running `drainSlots` (test cleanup helper).
pub fn deinitCleanupQueueForTest(self: *Scheduler) void {
    while (popCleanupLocked(self)) |slot| slot.deinit();
}

/// Releases one pass reference on `slot` and wakes any waiter when `in_pass` hits 0.
/// Caller must NOT hold `self.queue_mu`.
pub fn leavePass(self: *Scheduler, slot: *Slot) void {
    leavePassBatch(self, &.{slot});
}

/// Releases one pass reference on each slot in `slots` and wakes any waiter when an `in_pass` hits 0.
/// Caller must NOT hold `self.queue_mu`.
pub fn leavePassBatch(self: *Scheduler, slots: []const *Slot) void {
    var wake = false;
    for (slots) |s| {
        if (s.in_pass.fetchSub(1, .seq_cst) == 1 and self.pass_waiters.load(.seq_cst) > 0) {
            wake = true;
        }
    }
    if (wake) {
        self.queue_mu.lockUncancelable(self.io);
        self.pass_cond.broadcast(self.io);
        self.queue_mu.unlock(self.io);
    }
}

/// Wait out the inference pass that holds a cancelled slot, so its statistics stop changing.
/// The tick filters cancelled slots under `queue_mu`, so no new pass can take it afterwards.
pub fn quiesce(self: *Scheduler, slot: *Slot) void {
    std.debug.assert(slot.cancelled.load(.acquire));
    self.queue_mu.lockUncancelable(self.io);
    waitPassesOut(self, &slot.in_pass);
    self.queue_mu.unlock(self.io);
}

/// Called with `sch.queue_mu` held; returns with it held. Registers in `pass_waiters`
/// before checking `in_pass` with `.seq_cst` so a concurrent `leavePass` cannot miss waking us.
pub fn waitPassesOut(sch: *Scheduler, in_pass: *std.atomic.Value(u32)) void {
    if (in_pass.load(.acquire) == 0) return;
    _ = sch.pass_waiters.fetchAdd(1, .seq_cst);
    defer _ = sch.pass_waiters.fetchSub(1, .seq_cst);
    while (in_pass.load(.seq_cst) != 0) {
        sch.pass_cond.waitUncancelable(sch.io, &sch.queue_mu);
    }
}

/// The first step of a shutdown, one sweep under one lock: from here every new request, load, image encode, unload
/// and cache job is refused with `error.Shutdown` (a submitter waiting for room included), every in-flight slot is
/// cancelled so its connection thread unblocks and runs its `complete`, and every queued load and encode fails.
/// `server.serve` then waits for the connection threads before `deinit`. Frees nothing: the threads own their slots.
pub fn beginShutdown(self: *Scheduler) void {
    self.queue_mu.lockUncancelable(self.io);
    defer self.queue_mu.unlock(self.io);
    self.draining = true;
    for (self.pending.items) |slot| slot.cancelForShutdown();
    for (self.prefilling.items) |slot| slot.cancelForShutdown();
    for (self.decoding.items) |slot| slot.cancelForShutdown();
    self.failQueuedWaiters();
    self.submit_cond.broadcast(self.io);
    self.queue_cond.broadcast(self.io);
}

/// What a shutdown still waits on, for its log line: the requests not yet completed, by id, and the models still
/// held, with their holds.
pub fn stillHeld(self: *Scheduler, buf: []u8) []const u8 {
    var w: std.Io.Writer = .fixed(buf);
    w.writeAll("requests") catch {};
    {
        self.queue_mu.lockUncancelable(self.io);
        defer self.queue_mu.unlock(self.io);
        for ([_][]const *Slot{ self.pending.items, self.prefilling.items, self.decoding.items }) |list| for (list) |slot| {
            w.print(" {d}", .{slot.request_id}) catch {};
        };
    }
    w.writeAll(", models") catch {};
    self.registry.mutex.lockUncancelable(self.io);
    defer self.registry.mutex.unlock(self.io);
    var it = self.registry.entries.valueIterator();
    while (it.next()) |e| {
        const n = e.*.refcount.load(.acquire);
        if (n > 0) w.print(" {s} ({d} holds)", .{ e.*.id, n }) catch {};
    }
    return w.buffered();
}

/// Queue counts plus whether the inference loop is actively servicing work (requests, loads, unloads, media),
/// read in one hold of `queue_mu` for the adaptive gauge sampler.
pub fn gaugeState(self: *Scheduler) GaugeState {
    self.queue_mu.lockUncancelable(self.io);
    defer self.queue_mu.unlock(self.io);
    var prefilling: u64 = 0;
    // A slot is appended to `decoding` before its prefill pass lets go of it, so the two lists overlap: a prefilling
    // slot already decoding is not counted twice. `decoding` is hashed once into a stack set (it is never longer than
    // half the buckets here, so the open-addressed probe always meets an empty slot; past that the scan is used) so the membership test is O(1) instead of a scan of `decoding`
    // for every prefilling slot.
    const decoded: ?[]const *Slot = if (self.decoding.items.len <= decoding_buckets / 2) self.decoding.items else null;
    var buckets: [decoding_buckets]?*Slot = @splat(null);
    if (decoded) |list| for (list) |slot| {
        var idx = decodingBucket(slot);
        while (buckets[idx]) |occupant| : (idx = (idx + 1) & (decoding_buckets - 1)) {
            if (occupant == slot) break;
        } else buckets[idx] = slot;
    };
    for (self.prefilling.items) |slot| {
        const also_decoding = if (decoded != null) blk: {
            var idx = decodingBucket(slot);
            while (buckets[idx]) |occupant| : (idx = (idx + 1) & (decoding_buckets - 1)) {
                if (occupant == slot) break :blk true;
            }
            break :blk false;
        } else std.mem.indexOfScalar(*Slot, self.decoding.items, slot) != null;
        if (!also_decoding) prefilling += 1;
    }
    return .{
        .phases = .{ .pending = self.pending.items.len, .prefilling = prefilling, .decoding = self.decoding.items.len },
        .busy = !self.parked or self.in_flight > 0 or hasWorkPendingLocked(self),
    };
}

/// Buckets of the stack set `gaugeState` hashes `decoding` into: at most half this many decoding slots are hashed (load
/// factor <= 50%), so a probe for an absent slot always terminates.
pub const decoding_buckets = 64;

pub fn decodingBucket(slot: *Slot) usize {
    return (@intFromPtr(slot) >> 4) & (decoding_buckets - 1);
}

/// The requests it holds, by where each one is: what the queue gauges publish (`Metrics.setPhases`).
pub fn phaseCounts(self: *Scheduler) metrics_mod.Phases {
    return gaugeState(self).phases;
}

/// Cancel a single in-flight slot by its request_id (user/dashboard cancellation).
/// Returns true if a matching slot was found and cancelled, false otherwise.
pub fn cancelSlotById(self: *Scheduler, request_id: u64) bool {
    self.queue_mu.lockUncancelable(self.io);
    defer self.queue_mu.unlock(self.io);
    for (self.pending.items) |slot| {
        if (slot.request_id == request_id) {
            slot.cancel();
            return true;
        }
    }
    for (self.prefilling.items) |slot| {
        if (slot.request_id == request_id) {
            slot.cancel();
            return true;
        }
    }
    for (self.decoding.items) |slot| {
        if (slot.request_id == request_id) {
            slot.cancel();
            return true;
        }
    }
    return false;
}

pub fn hasActiveDecoders(sch: *Scheduler) bool {
    sch.queue_mu.lockUncancelable(sch.io);
    defer sch.queue_mu.unlock(sch.io);
    for (sch.decoding.items) |s| if (s.joinsTick()) return true;
    return false;
}

/// Number of decoders currently joining ticks (drives adaptive prefill chunk sizing).
pub fn activeDecoderCount(sch: *Scheduler) u32 {
    sch.queue_mu.lockUncancelable(sch.io);
    defer sch.queue_mu.unlock(sch.io);
    var n: u32 = 0;
    for (sch.decoding.items) |s| {
        if (s.joinsTick()) n += 1;
    }
    return n;
}

/// Caller holds `queue_mu`.
pub fn takeTeardownLocked(sch: *Scheduler, batch: []*Slot) TeardownTake {
    var n: usize = 0;
    while (n < batch.len) {
        batch[n] = popCleanupLocked(sch) orelse break;
        n += 1;
    }
    const abandoned = sch.abandoned;
    sch.abandoned = null;
    // A queued slot's generator points into its model's transformer, and its connection released
    // the model before the job was queued: the job waits until the whole queue is destroyed.
    const settled = cleanupSettledLocked(sch);
    return .{
        .cleanup_n = n,
        .abandoned = abandoned,
        .admin = sch.admin.popSettledLocked(settled),
    };
}

pub fn destroyAbandoned(head: ?*Slot) void {
    var next = head;
    while (next) |slot| {
        next = slot.abandoned_next;
        const turn = arch_handle.turnFor(slot.model.handle, slot.model.config);
        defer turn.end();
        slot.deinit();
    }
}

/// Caller holds `queue_mu`; wakes a submit waiting for room in `orphan_vision`.
pub fn takeOrphanedVisionLocked(sch: *Scheduler, out: *[vision_queue.orphan_vision_cap]mlx.mlx_array) usize {
    const n = sch.orphan_vision_n;
    if (n == 0) return 0;
    @memcpy(out[0..n], sch.orphan_vision[0..n]);
    sch.orphan_vision_n = 0;
    sch.submit_cond.broadcast(sch.io);
    return n;
}

/// Caller holds `queue_mu`. Shared with the wait condition in `inferenceLoop`.
pub fn hasWorkPendingLocked(sch: *const Scheduler) bool {
    // A refused pending slot waits for its connection to complete it, which wakes the loop.
    return (sch.pending.items.len > 0 and !sch.refusingLocked()) or
        sch.decoding.items.len > 0 or
        sch.prefilling.items.len > 0 or
        sch.cleanup_head != null or
        sch.abandoned != null or
        sch.orphan_vision_n > 0 or
        sch.admin.len() > 0 or
        sch.rearm.forced.load(.acquire);
}

fn canRespellSlot(slot: *const Slot) bool {
    if (slot.keepIds() or slot.skipPrefixCache() or slot.vision_embeddings != null or slot.mrope.pos != null) return false;
    const has_media = slot.vision_key != 0 or slot.media_start != null or slot.media_chain.len > 0 or slot.deferred_media != null;
    if (has_media and slot.media_start == null and slot.media_chain.len == 0) return false;
    return true;
}

/// A waiting request's prompt as the conversation it continues spelled it (`HotPrefixCache.respelledPromptWithMedia`).
pub fn respellPrompt(slot: *Slot) void {
    if (!canRespellSlot(slot)) return;
    const hc: *prefix_cache_mod.HotPrefixCache = if (slot.model.prefix_cache) |*p| p else return;
    respellAgainst(slot, hc, hc.recordsStamp());
}

fn respellAgainst(slot: *Slot, hc: *prefix_cache_mod.HotPrefixCache, stamp: u64) void {
    if (!canRespellSlot(slot)) return;
    if (slot.respellStamp() == stamp | 1) return;
    slot.setRespellStamp(stamp | 1);
    const tok = slot.model.tokenizer orelse return;
    const cfg = slot.model.config;
    var extras: [16]u32 = @splat(0);
    var n: usize = 0;
    if (cfg) |c| collectMediaExtraSpecials(c, &extras, &n);
    const base_sp = tok.speller();
    const sp = base_sp.withExtraSpecials(extras[0..n]);
    const media_rule: prefix_cache_mod.MediaRule = .{
        .vision_key = slot.vision_key,
        .media_start = slot.media_start,
        .chain = slot.media_chain,
    };
    const res = (hc.respelledPromptWithMedia(slot.allocator, slot.full_prompt, slot.has_tools, slot.cache.config, media_rule, sp) catch return) orelse return;
    // A longer spelling takes its tokens from `max_tokens` where the request already filled the context, so the
    // request never asks for more than it was admitted with.
    var next_max_tokens = slot.max_tokens;
    if (res.tokens.len > slot.full_prompt.len) {
        var limit: u64 = if (cfg) |c| (if (comptime split.call_model_load_billing_extern)
            billing_call.billingGetEffectiveContextLength(c)
        else
            @import("module_root").model_load_billing_backend.billing_ledger_plan.getEffectiveContextLength(c)) else std.math.maxInt(u64);
        if (cfg) |c| if (c.max_kv_tokens > 0) {
            limit = @min(limit, c.max_kv_tokens);
        };
        const over = (@as(u64, res.tokens.len) +| slot.max_tokens) -| @min(limit, @as(u64, slot.full_prompt.len) +| slot.max_tokens);
        if (over >= slot.max_tokens) {
            res.deinit(slot.allocator);
            return;
        }
        next_max_tokens -= @intCast(over);
    }
    log.debug("[prefix] prompt respelled as its conversation's record: {d} -> {d} tokens req={d}\n", .{ slot.full_prompt.len, res.tokens.len, slot.request_id });
    slot.installRespelledPrompt(res.tokens, res.media_chain, res.media_start, next_max_tokens);
}

/// `respellPrompt` for the requests admission reads this pass, the records' stamp read once a cache.
fn respellPending(sch: *Scheduler) void {
    var cache: ?*prefix_cache_mod.HotPrefixCache = null;
    var stamp: u64 = 0;
    for (sch.pending.items[0..@min(sch.pending.items.len, slot_admission.CAND_MAX)]) |slot| {
        if (!canRespellSlot(slot)) continue;
        const hc: *prefix_cache_mod.HotPrefixCache = if (slot.model.prefix_cache) |*p| p else continue;
        if (cache != hc) {
            cache = hc;
            stamp = hc.recordsStamp();
        }
        respellAgainst(slot, hc, stamp);
    }
}

fn admitPendingLockedInner(sch: *Scheduler, do_respell: bool) usize {
    // Nothing waits: no candidate list to build and no decoding slot to scan.
    if (sch.pending.items.len == 0 or sch.refusingLocked()) return 0;
    // An admitted request takes its ledger lines and reserves its rows in its first unit, which the loop runs next:
    // until then the caps and the memory below would not see it.
    for (sch.prefilling.items) |s| if (s.prefillDriver() == null) return 0;
    if (do_respell) respellPending(sch);
    var planned: [TO_PREFILL_MAX]*Slot = undefined;
    var refused: [64]*Slot = undefined;
    const tick = slot_admission.admitWithinCaps(sch, &planned, &refused);
    var n_prefill: usize = 0;
    for (refused[0..tick.refused]) |s| removePendingLocked(sch, s);
    for (planned[0..tick.admits]) |slot| {
        removePendingLocked(sch, slot);
        _ = admitForPrefillLocked(sch, slot);
        n_prefill += 1;
    }
    var queue_line: [192]u8 = undefined;
    for (sch.pending.items) |held| {
        // Only a slot not yet logged as waiting has a line to print (and `queueLogLine` marks it): the format and the
        // wait read are skipped for every other held slot, which is all of them on a steady pass.
        if (held.isQueueLogged()) continue;
        if (slot_admission.queueLogLine(sch, &queue_line, held)) |line| log.info("{s} req={d}\n", .{ line, held.request_id });
    }
    return n_prefill;
}

/// Takes this pass's admits out of `pending` into `prefilling` and returns how many (queue_mu held).
pub fn admitPendingLocked(sch: *Scheduler) usize {
    return admitPendingLockedInner(sch, true);
}

/// The one `.parked` / `.parked_host` sync (`static_bill.syncParked`): every parked byte the model holds, VisionEmbCache included.
fn syncParked(m: *LoadedModel) void {
    if (comptime split.call_model_load_billing_extern) {
        billing_call.staticBillSyncParked(m);
    } else {
        @import("module_root").model_load_billing_backend.static_bill.syncParked(m);
    }
}

const CandSnap = struct {
    models: [64]*LoadedModel = undefined,
    bytes: [64]u64 = undefined,
    len: usize = 0,
};

fn snapshotCandModelsLocked(sch: *const Scheduler) CandSnap {
    var snap: CandSnap = .{};
    for (sch.pending.items[0..@min(sch.pending.items.len, slot_admission.CAND_MAX)]) |s| {
        if (std.mem.indexOfScalar(*LoadedModel, snap.models[0..snap.len], s.model) != null) continue;
        if (snap.len >= snap.models.len) break;
        snap.models[snap.len] = s.model;
        snap.bytes[snap.len] = if (s.model.prefix_cache) |*h| h.current_kv_bytes else 0;
        snap.len += 1;
    }
    return snap;
}

fn filterChangedModelsLocked(snap: *CandSnap) bool {
    var kept: usize = 0;
    var has_deferred = false;
    for (snap.models[0..snap.len], snap.bytes[0..snap.len]) |m, before_bytes| {
        const hc = if (m.prefix_cache) |*h| h else continue;
        const deferred = hc.deferred_evicts.len > 0;
        if (!deferred and hc.current_kv_bytes == before_bytes) continue;
        if (deferred) has_deferred = true;
        snap.models[kept] = m;
        kept += 1;
    }
    snap.len = kept;
    return has_deferred;
}

fn flushDeferredAndSync(models: []*LoadedModel) void {
    for (models) |m| {
        const hc = if (m.prefix_cache) |*h| h else continue;
        const turn = arch_handle.turnFor(m.handle, m.config);
        defer turn.end();
        const s = if (m.handle) |h| arch_handle.stream(h) else mlx.gpuStream();
        hc.flushDeferredEvicts(s);
        syncParked(m);
    }
}

/// The loop's admission step: how many requests left `pending` for `prefilling`.
/// Any lazy-dirty prefix entries evicted under `queue_mu` (`evictOldestForTokensDeferringSpill`)
/// are spilled/freed and synced to the `.parked` ledger outside `queue_mu` inside each model's
/// `arch_handle.turnFor` BEFORE `memoryAdmitFilter` checks live GPU or `.parked` memory.
pub fn admitPending(sch: *Scheduler) usize {
    var retry: usize = 0;
    var pass: usize = 0;
    while (pass < 4) : (pass += 1) {
        var snap: CandSnap = undefined;
        var fast_done = false;
        var fast_admitted: usize = 0;
        var fast_deferred = false;
        {
            sch.queue_mu.lockUncancelable(sch.io);
            defer sch.queue_mu.unlock(sch.io);
            if (sch.pending.items.len == 0 or sch.refusingLocked()) return 0;
            for (sch.prefilling.items) |s| if (s.prefillDriver() == null) return 0;
            respellPending(sch);
            snap = snapshotCandModelsLocked(sch);
            _ = slot_admission.admitWithinCaps(sch, &.{}, &.{});
            _ = filterChangedModelsLocked(&snap);
            if (snap.len == 0) {
                snap = snapshotCandModelsLocked(sch);
                fast_admitted = admitPendingLockedInner(sch, false);
                fast_deferred = filterChangedModelsLocked(&snap);
                fast_done = true;
            }
        }
        if (fast_done) {
            if (snap.len > 0) flushDeferredAndSync(snap.models[0..snap.len]);
            if (!(fast_admitted == 0 and fast_deferred)) return fast_admitted;
            retry = 1;
            break;
        }
        flushDeferredAndSync(snap.models[0..snap.len]);
    }
    while (true) : (retry += 1) {
        var snap: CandSnap = undefined;
        var has_deferred = false;
        const n_prefill = blk: {
            sch.queue_mu.lockUncancelable(sch.io);
            defer sch.queue_mu.unlock(sch.io);
            // Snapshot candidate models BEFORE `admitPendingLocked` removes admitted/refused slots
            // so even a refused candidate's model still drains any deferred eviction spills.
            snap = snapshotCandModelsLocked(sch);
            const admitted = admitPendingLocked(sch);
            has_deferred = filterChangedModelsLocked(&snap);
            break :blk admitted;
        };
        if (snap.len > 0) flushDeferredAndSync(snap.models[0..snap.len]);
        if (n_prefill == 0 and has_deferred and retry < 2) continue;
        return n_prefill;
    }
}

/// Removes `slot` from `pending` if it is there (queue_mu held).
fn removePendingLocked(sch: *Scheduler, slot: *Slot) void {
    for (sch.pending.items, 0..) |p, i| if (p == slot) {
        _ = sch.pending.orderedRemove(i);
        return;
    };
}

/// Take `pending[idx]` into this tick's prefill pass (queue_mu held; the caller removes it
/// from `pending`).
pub fn admitForPrefillLocked(sch: *Scheduler, slot: *Slot) *Slot {
    var start_line: [64]u8 = undefined;
    const waited_ns: u64 = @intCast(slot.request_start_ts.untilNow(sch.io, .boot).nanoseconds);
    if (slot_admission.queueStartLine(&start_line, slot, waited_ns)) |line| log.info("{s} req={d}\n", .{ line, slot.request_id });
    _ = slot.beginPrefill();
    _ = slot.in_pass.fetchAdd(1, .acq_rel);
    slot_admission.countHoldLocked(sch, slot);
    // `submit` reserved room for every in-flight slot.
    sch.prefilling.appendAssumeCapacity(slot);
    return slot;
}

/// The prefill pass over `slot` is over, however it ended.
pub fn endPrefillPass(sch: *Scheduler, slot: *Slot) void {
    scheduler_mod.closePrefill(slot);
    sch.queue_mu.lockUncancelable(sch.io);
    for (sch.prefilling.items, 0..) |s, i| {
        if (s != slot) continue;
        _ = sch.prefilling.swapRemove(i);
        break;
    }
    if (slot.in_pass.fetchSub(1, .seq_cst) == 1 and sch.pass_waiters.load(.seq_cst) > 0) {
        sch.pass_cond.broadcast(sch.io);
    }
    sch.queue_mu.unlock(sch.io);
}

/// The cleanup drain's step for one slot the connection thread completed, before its deinit (inference thread).
/// Ends drained slots, the inference loop's and every harness's one path: each request's end, its metrics, the slots
/// freed, each model's pool brought to rest only then (a slot's deinit returns buffers to it), and the hold released.
pub fn drainSlots(sch: *Scheduler, slots: []const *Slot) void {
    if (slots.len == 0) return;
    for (slots) |s| scheduler_mod.cleanupSlot(sch, s);
    recordDrained(sch.metrics, slots);
    const freed = slot_admission.heldBy(slots);
    // A slot's config outlives the slot; the drain's models, each once.
    var models: [16]*const ModelConfig = undefined;
    var n: usize = 0;
    var extra: std.ArrayList(*const ModelConfig) = .empty;
    defer extra.deinit(sch.allocator);
    var overflow_rest_cfg: ?*const ModelConfig = null;
    for (slots) |s| if (s.model.config) |c| {
        const seen = std.mem.indexOfScalar(*const ModelConfig, models[0..n], c) != null or
            std.mem.indexOfScalar(*const ModelConfig, extra.items, c) != null;
        if (!seen) {
            if (n < models.len) {
                models[n] = c;
                n += 1;
            } else {
                extra.append(sch.allocator, c) catch {
                    if (overflow_rest_cfg == null) {
                        overflow_rest_cfg = c;
                    }
                };
            }
        }
    };
    dropSsmGroupsBeforeDeinit(sch, slots);
    // Company still decoding (or prefilling) re-allocates the pool on its next tick: only the last finisher returns it.
    // Carry deferred return flags on `sch` so if a later finisher does not itself set `returns_pool` (multi-model,
    // cancelled/errored, or abandoned), the deferred return still runs when live work drains to zero.
    const first_model: ?*LoadedModel = if (slots.len > 0) slots[0].model else sch.current_model;
    const active_after = liveWorkCount(sch);
    deinitSlotsReturningPoolDeferred(slots, active_after > 0, &sch.deferred_mlx_pool_return, &sch.deferred_engine_pool_trim);
    for (models[0..n]) |c| arch_handle.rest(c);
    for (extra.items) |c| arch_handle.rest(c);
    if (overflow_rest_cfg) |c| arch_handle.rest(c);
    if (active_after == 0 and timeline.enabled()) {
        var extra_snap: timeline.MemSnapshotExtra = .{ .active_reqs = 0 };
        const cfg_opt: ?*const ModelConfig = if (n > 0) models[0] else if (sch.current_model) |m| m.config else null;
        var has_ledger = false;
        if (cfg_opt) |cfg| {
            if (cfg.static_ledger) |l| {
                const snap = l.snapshot();
                extra_snap.ledger_committed = snap.committed;
                extra_snap.ledger_budget = snap.budget;
                extra_snap.kv_bytes = snap.of(.state) +| snap.of(.kv_slab);
                extra_snap.parked_bytes = snap.classBytes(.parked);
                extra_snap.vision_attach = snap.of(.vision_attach);
                has_ledger = true;
            }
        }
        if (!has_ledger) {
            extra_snap.kv_bytes = sch.resident_live_kv_bytes.load(.monotonic) +| kv_offload_types.slab_bytes.load(.monotonic);
            if (first_model) |m| {
                var hot_parked: u64 = 0;
                if (m.prefix_cache) |*hc| {
                    for (hc.entries.items) |*e| {
                        if (e.checkout == null) hot_parked +|= e.kv_bytes;
                    }
                }
                const vision_parked: u64 = if (m.vision_encoder) |v| v.emb_cache.total_bytes else 0;
                extra_snap.parked_bytes = hot_parked +| sched.parkedStateBytes(m) +| vision_parked;
                if (m.vision_encoder) |v| {
                    if (v.isAttached()) extra_snap.vision_attach = v.attachBytes();
                }
            }
        }
        timeline.recordMemSnapshotFull("idle", extra_snap);
    }
    sch.queue_mu.lockUncancelable(sch.io);
    defer sch.queue_mu.unlock(sch.io);
    slot_admission.releaseHoldLocked(sch, freed);
}

/// Fails and evicts every live decoding slot on static-TP transport loss so no request can continue
/// with partial/desynchronized KV state while the group tears down and attempts to re-form.
pub fn evictAllDecodingForTpLoss(sch: *Scheduler) void {
    var evicted: [32]*Slot = undefined;
    while (true) {
        var n_evicted: usize = 0;
        {
            sch.queue_mu.lockUncancelable(sch.io);
            defer sch.queue_mu.unlock(sch.io);
            while (sch.decoding.items.len > 0 and n_evicted < evicted.len) {
                const live = sch.decoding.orderedRemove(0);
                const s_key = @intFromPtr(live);
                for (&sch.slot_req_bytes_cache) |*ce| if (ce.slot == s_key) {
                    ce.* = .{};
                    break;
                };
                _ = live.in_pass.fetchAdd(1, .seq_cst);
                evicted[n_evicted] = live;
                n_evicted += 1;
            }
            if (n_evicted > 0) {
                if (sch.decoding.items.len == 0) sch.resetJoinedGauge();
                publishLiveKvResidency(sch);
            }
        }
        if (n_evicted == 0) break;
        {
            defer leavePassBatch(sch, evicted[0..n_evicted]);
            for (evicted[0..n_evicted]) |live| {
                log.err("[scheduler] failing decoding slot due to TpLost model={s} req={d}\n", .{ live.model.id, live.request_id });
                scheduler_mod.releaseNativeState(live);
                live.markError("TpLost");
            }
            sch.queue_mu.lockUncancelable(sch.io);
            publishLiveKvResidency(sch);
            sch.queue_mu.unlock(sch.io);
        }
    }
}

/// Fails and evicts any live decoding slots on `model` whose SSM state was part of a batched
/// group whose teardown drop/repack failed, so no request can continue with desynchronized state.
pub fn evictFailedSsmGroupSlots(sch: *Scheduler, model: *LoadedModel, err: anyerror) void {
    evictFailedSsmGroupSlotsWith(sch, model, err, scheduler_mod.releaseNativeStateWith);
}

pub fn evictFailedSsmGroupSlotsWith(
    sch: *Scheduler,
    model: *LoadedModel,
    err: anyerror,
    comptime release_fn: fn (*Slot, []const u8) void,
) void {
    const err_name = mlx.settledErrorName(err);
    var evicted: [32]*Slot = undefined;
    while (true) {
        var n_evicted: usize = 0;
        {
            sch.queue_mu.lockUncancelable(sch.io);
            defer sch.queue_mu.unlock(sch.io);
            var i: usize = 0;
            while (i < sch.decoding.items.len and n_evicted < evicted.len) {
                const live = sch.decoding.items[i];
                if (live.model == model and live.ssm_entries != null) {
                    _ = sch.decoding.orderedRemove(i);
                    // Hold a pass reference across post-unlock finalization so concurrent
                    // `Scheduler.complete`/`quiesce` waits in `waitPassesOut` until `markError` lands.
                    _ = live.in_pass.fetchAdd(1, .seq_cst);
                    evicted[n_evicted] = live;
                    n_evicted += 1;
                } else {
                    i += 1;
                }
            }
            if (n_evicted > 0) {
                if (sch.decoding.items.len == 0) sch.resetJoinedGauge();
                publishLiveKvResidency(sch);
            }
        }
        if (n_evicted == 0) break;
        {
            defer leavePassBatch(sch, evicted[0..n_evicted]);
            for (evicted[0..n_evicted]) |live| {
                log.err("[scheduler] evicting decoding slot after ssm group drop failure ({s}) model={s} req={d}\n", .{ err_name, model.id, live.request_id });
                release_fn(live, "ssm group drop failed");
                live.markError(err_name);
            }
            sch.queue_mu.lockUncancelable(sch.io);
            publishLiveKvResidency(sch);
            sch.queue_mu.unlock(sch.io);
        }
    }
}

fn dropSsmGroupsBeforeDeinit(sch: *Scheduler, slots: []const *Slot) void {
    for (slots) |s| {
        const entries = s.ssm_entries orelse continue;
        const h = s.model.handle orelse continue;
        const turn = arch_handle.turnFor(s.model.handle, s.model.config);
        defer turn.end();
        arch_handle.dropGroup(arch_handle.trunk(h), entries) catch |err| {
            log.err("[scheduler] ssm group drop failed on slot teardown ({s}) model={s} req={d}\n", .{ mlx.settledErrorName(err), s.model.id, s.request_id });
            evictFailedSsmGroupSlots(sch, s.model, err);
        };
    }
}

/// Free finished slots on the inference thread. The request-end clear ran before this, so a
/// slot that reserved its whole KV up front parked it in MLX's pool, sized to its own prompt
/// (reused by no later request, and the admission bill never counts it back): return it.
///
/// The pool is returned only when nobody else decodes: a finish with company still decoding
/// cleared MLX's buffer cache and the next tick re-allocated it (the x8 regression).
pub fn deinitSlotsReturningPool(slots: []const *Slot) void {
    deinitSlotsReturningPoolWith(slots, false);
}

pub fn deinitSlotsReturningPoolWith(slots: []const *Slot, has_live_work: bool) void {
    var pending_mlx = false;
    var pending_engine = false;
    deinitSlotsReturningPoolDeferred(slots, has_live_work, &pending_mlx, &pending_engine);
}

pub fn deinitSlotsReturningPoolDeferred(
    slots: []const *Slot,
    has_live_work: bool,
    pending_mlx: *bool,
    pending_engine: *bool,
) void {
    var returns_pool = pending_mlx.*;
    var returns_engine_pool = pending_engine.*;
    for (slots) |s| {
        const turn = arch_handle.turnFor(s.model.handle, s.model.config);
        defer turn.end();
        // A model on the engine's stream returns nothing to MLX's pool.
        if (mlx.engine.isActive()) {
            returns_engine_pool = true;
        } else if (s.model.config) |c| {
            returns_pool = returns_pool or c.reservesKvCapacity();
        }
        s.deinit();
    }
    if (has_live_work) {
        pending_mlx.* = returns_pool;
        pending_engine.* = returns_engine_pool;
        return;
    }
    pending_mlx.* = false;
    pending_engine.* = false;
    if (returns_engine_pool) mlx.engine.trim();
    if (!returns_pool) return;
    const turn = mlx.engine.turnTo(false);
    defer turn.end();
    _ = mlx.mlx_clear_cache();
}

/// Flushes any pool return deferred while other slots were live once live work reaches zero (e.g. after
/// an abandoned slot is destroyed or before parking idle). Inference thread only.
pub fn flushDeferredPoolReturn(sch: *Scheduler) void {
    if (!sch.deferred_mlx_pool_return and !sch.deferred_engine_pool_trim) return;
    if (liveWorkCount(sch) > 0) return;
    const trim_engine = sch.deferred_engine_pool_trim;
    const clear_mlx = sch.deferred_mlx_pool_return;
    sch.deferred_engine_pool_trim = false;
    sch.deferred_mlx_pool_return = false;
    if (trim_engine) mlx.engine.trim();
    if (!clear_mlx) return;
    const turn = mlx.engine.turnTo(false);
    defer turn.end();
    _ = mlx.mlx_clear_cache();
}

/// Slots still working on this scheduler: decoding (cancelled/finished/errored ones excluded, as the
/// tick does) or prefilling (a cancelled prefill still holds buffers until its pass ends).
pub fn liveWorkCount(sch: *Scheduler) usize {
    sch.queue_mu.lockUncancelable(sch.io);
    defer sch.queue_mu.unlock(sch.io);
    var n: usize = 0;
    for (sch.decoding.items) |s| {
        if (s.joinsTick()) n += 1;
    }
    for (sch.prefilling.items) |p| {
        if (!p.cancelled.load(.acquire)) n += 1;
    }
    return n;
}

/// Caller holds `queue_mu`; inference thread only (it owns the slots' arrays).
/// `prefilling` is the slot mid-prefill, which is not in `decoding` yet.
/// The byte total feeds `/props` and is always published; the rows only with a `--metrics` sink.
pub fn publishLiveKvResidency(sch: *Scheduler) void {
    const observe = sch.metrics != null;
    sch.live_session_count = 0;
    var bytes: u64 = 0;
    var current_billed = false;
    var ledger_live: [16]struct { l: *ledger_mod.Ledger, bytes: u64 } = undefined;
    var n_ledgers: usize = 0;
    const addLedgerLive = struct {
        fn add(dst: []@TypeOf(ledger_live[0]), count: *usize, s: *const Slot, state_bytes: u64) void {
            if (s.ledger == null) return;
            const cfg = s.model.config orelse return;
            const l = cfg.static_ledger orelse return;
            for (dst[0..count.*]) |*entry| {
                if (entry.l == l) {
                    entry.bytes +|= state_bytes;
                    return;
                }
            }
            if (count.* < dst.len) {
                dst[count.*] = .{ .l = l, .bytes = state_bytes };
                count.* += 1;
            }
        }
    }.add;
    for (sch.prefilling.items) |p| {
        const b = slotStateBytesCached(sch, p);
        bytes += b -| slotDonatedBytes(p);
        addLedgerLive(&ledger_live, &n_ledgers, p, b);
        current_billed = current_billed or p.model == sch.current_model;
        if (observe) recordLiveSession(sch, p, .prefill, b);
    }
    for (sch.decoding.items) |s| {
        const b = slotStateBytesCached(sch, s);
        bytes += b -| slotDonatedBytes(s);
        addLedgerLive(&ledger_live, &n_ledgers, s, b);
        current_billed = current_billed or s.model == sch.current_model;
        if (observe) recordLiveSession(sch, s, .decode, b);
    }
    // Include slots still queued for cleanup (not yet freed and still holding their ledger `.state`
    // and GPU arrays in `gpu_mem.activeBytes()`).
    var cleanup_cur = sch.cleanup_head;
    while (cleanup_cur) |s| : (cleanup_cur = s.cleanup_next) {
        addLedgerLive(&ledger_live, &n_ledgers, s, slotStateBytesCached(sch, s));
    }
    for (ledger_live[0..n_ledgers]) |entry| {
        entry.l.setLiveSeen(entry.bytes);
    }
    // What the current model keeps between requests: a live slot of it bills that (`modelStateBytes`), else it is
    // here; the conversations it parks beside its running requests are here either way.
    // Models whose parked seats are accounted in the RAM prefix cache (`seats_ram_enabled`) publish them through
    // `hot_bytes` instead so `/props` `processKvCacheBytes` (`hot_bytes + resident_live_kv_bytes`) never double-counts.
    if (sch.current_model) |m| {
        const seats_in_hot = if (m.prefix_cache) |*hc| hc.seats_ram_enabled else false;
        if (!seats_in_hot) bytes += if (current_billed) sched.parkedBesideLive(m) else sched.parkedStateBytes(m);
    }
    sch.resident_live_kv_bytes.store(bytes, .monotonic);
}

fn recordLiveSession(sch: *Scheduler, s: *const Slot, phase: metrics_mod.Session.Phase, state_bytes: u64) void {
    if (sch.live_session_count == sch.live_sessions.len) return;
    const prompt: u32 = if (phase == .prefill) @intCast(s.full_prompt.len) else s.prompt_tokens;
    // A continuation shows as the reply it carries on: its id, tokens, cap and age.
    const head = s.continuation_of;
    const generated = s.completion_tokens + if (head) |h| h.completion_tokens else 0;
    var session = metrics_mod.Session.init(s.model.id, phase, prompt + s.completion_tokens, s.cached_tokens, generated, state_bytes);
    // sushi extensions over the upstream row: the stable submit sequence, the
    // request's own output cap, and its age — measured from the immutable
    // arrival anchor `Slot.init` stamped, re-derived at every publish so a
    // long tick never leaves a stale age behind.
    session.request_id = if (head) |h| h.request_id else s.request_id;
    session.max_tokens = s.max_tokens + if (head) |h| h.completion_tokens else 0;
    const own_ns: u64 = @intCast(s.request_start_ts.untilNow(sch.io, .boot).nanoseconds);
    const age_ns = own_ns + if (head) |h| h.age_ns else 0;
    session.elapsed_seconds = @as(f64, @floatFromInt(age_ns)) / @as(f64, @floatFromInt(std.time.ns_per_s));
    session.entry_id = s.restored_entry;
    if (phase == .prefill) session.prefill = .{
        .total = @intCast(@min(s.full_prompt.len, std.math.maxInt(u32))),
        .cache = s.prefill_progress.cache.load(.monotonic),
        .processed = s.prefill_progress.processed.load(.monotonic),
        .time_ms = s.prefill_progress.elapsed_ms.load(.monotonic),
    };
    sch.live_sessions[sch.live_session_count] = session;
    sch.live_session_count += 1;
}

inline fn mixU64(h: *u64, v: u64) void {
    h.* = (h.* ^ v) *% 0x9e3779b97f4a7c15;
    h.* ^= h.* >> 30;
}

inline fn arrCtx(a: anytype) u64 {
    return @intCast(@intFromPtr(a.ctx));
}

inline fn optArrCtx(opt: anytype) u64 {
    return if (opt) |a| arrCtx(a) else 0;
}

fn mixStore(h: *u64, maybe_store: anytype) void {
    const T = @TypeOf(maybe_store);
    const st = if (comptime @typeInfo(T) == .optional)
        (maybe_store orelse {
            mixU64(h, 0);
            return;
        })
    else
        maybe_store;
    mixU64(h, @intCast(st.n));
    mixU64(h, @intCast(st.cap));
    for (st.bufs[0..st.n]) |b| mixU64(h, arrCtx(b.array));
}

fn mixLayerState(h: *u64, st: anytype) void {
    const S = @TypeOf(st.*);
    switch (@typeInfo(S)) {
        .@"union" => {
            switch (st.*) {
                inline else => |*payload, tag| {
                    mixU64(h, @as(u64, @backingInt(tag)) + 1);
                    if (@TypeOf(payload.*) != void) mixLayerState(h, payload);
                },
            }
        },
        .@"struct" => {
            inline for (.{
                "k_bf16",        "v_bf16",        "k_q", "k_s",      "k_b",      "v_q",  "v_s",      "v_b",
                "pending_k_buf", "pending_z_buf", "c",   "c_scales", "c_biases", "k_pe", "open_buf",
            }) |fname| {
                if (comptime @hasField(S, fname)) mixU64(h, optArrCtx(@field(st.*, fname)));
            }
            inline for (.{ "kv_bf16", "k_qstore", "v_qstore", "rows", "pooled" }) |fname| {
                if (comptime @hasField(S, fname)) mixStore(h, @field(st.*, fname));
            }
            if (comptime @hasField(S, "summary_init") and @hasField(S, "summary")) {
                mixU64(h, @intFromBool(st.summary_init));
                if (st.summary_init and st.summary.cap > 0) {
                    mixU64(h, @intCast(st.summary.cap));
                    mixU64(h, arrCtx(st.summary.bufs[0].array));
                }
            }
        },
        else => {},
    }
}

fn mixPointRows(h: *u64, rows: anytype) void {
    for (rows) |*row| {
        for (row) |opt| mixU64(h, optArrCtx(opt));
    }
}

fn requestLayerCount(r: anytype) usize {
    const R = @TypeOf(r.*);
    if (comptime @hasField(R, "model")) {
        if (r.model) |m| {
            const Cfg = @TypeOf(m.config);
            if (comptime @hasField(Cfg, "num_hidden_layers")) return m.config.num_hidden_layers;
            if (comptime @hasField(Cfg, "layers")) return m.config.layers;
        }
    }
    if (comptime @hasField(R, "num_layers")) return r.num_layers;
    if (comptime @hasField(R, "state")) return r.state.len;
    return 0;
}

pub fn pointRequestStamp(request_id: u64, r: anytype) ?u64 {
    const R = @TypeOf(r.*);
    if (comptime !(@typeInfo(R) == .@"struct" and
        @hasField(R, "point_fixed") and
        @hasField(R, "reach") and
        @hasField(R, "pos") and
        @hasField(R, "epoch") and
        @hasField(R, "point_takes") and
        @hasField(R, "logits_fixed")))
    {
        return null;
    }
    if (r.reach == 0 or r.pos > r.reach) return null;
    const layers = requestLayerCount(r);
    var h: u64 = 0x517cc1b727220a95;
    mixU64(&h, request_id);
    mixU64(&h, @intCast(layers));
    mixU64(&h, @intCast(r.reach));
    mixU64(&h, r.epoch);
    mixU64(&h, r.point_takes);
    if (comptime @hasField(R, "model")) {
        mixU64(&h, if (r.model) |m| @intCast(@intFromPtr(m)) else 0);
    }
    if (comptime @hasField(R, "seat")) {
        mixU64(&h, if (r.seat) |st| @as(u64, st) + 1 else 0);
    }
    if (comptime @hasField(R, "kv")) {
        mixU64(&h, @backingInt(r.kv.scheme));
        mixU64(&h, r.kv.bits);
        mixU64(&h, r.kv.group_size);
    }
    if (comptime @hasField(R, "state")) {
        for (r.state[0..@min(layers, r.state.len)]) |*st| mixLayerState(&h, st);
    }
    for (r.logits_fixed) |opt| mixU64(&h, optArrCtx(opt));
    if (comptime @hasField(R, "last_hidden")) mixU64(&h, optArrCtx(r.last_hidden));
    if (comptime @hasField(R, "hidden_fixed")) mixU64(&h, optArrCtx(r.hidden_fixed));
    if (comptime @hasField(R, "verify_hiddens_fixed")) mixU64(&h, optArrCtx(r.verify_hiddens_fixed));
    if (comptime @hasField(R, "mark_hidden")) mixU64(&h, optArrCtx(r.mark_hidden));
    if (comptime @hasField(R, "rows_streams")) mixU64(&h, optArrCtx(r.rows_streams));
    if (comptime @hasField(R, "mark_fixed")) {
        mixPointRows(&h, r.mark_fixed[0..@min(layers, r.mark_fixed.len)]);
    }
    for (&r.point_fixed) |*pf| {
        mixPointRows(&h, pf[0..@min(layers, pf.len)]);
    }
    if (comptime @hasField(R, "point_hidden")) {
        for (r.point_hidden) |opt| mixU64(&h, optArrCtx(opt));
    }
    if (comptime @hasField(R, "mtp_state")) {
        const mtp_n = @min(r.mtp_state.num_layers, r.mtp_state.layers.len);
        mixU64(&h, @intCast(mtp_n));
        for (0..mtp_n) |k| {
            mixLayerState(&h, &r.mtp_state.layers[k]);
            mixU64(&h, optArrCtx(r.mtp_state.tail_h[k]));
            mixU64(&h, optArrCtx(r.mtp_state.mark_tail_h[k]));
            for (r.mtp_state.mark_kv[k]) |opt| mixU64(&h, optArrCtx(opt));
        }
    }
    if (comptime @hasField(R, "last_picks") and @hasField(R, "key_journal") and @hasField(R, "picks_rows") and @hasField(R, "picks_fixed")) {
        for (0..@min(layers, r.last_picks.len)) |l| {
            if (r.last_picks[l]) |pk| {
                mixU64(&h, arrCtx(pk.rows));
                mixU64(&h, arrCtx(pk.keep));
            } else {
                mixU64(&h, 0);
            }
            mixU64(&h, optArrCtx(r.key_journal[l]));
            for (r.picks_rows[l]) |opt| mixU64(&h, optArrCtx(opt));
            for (r.picks_fixed[l]) |opt| mixU64(&h, optArrCtx(opt));
        }
    }
    return h | 1;
}

fn requestResidencyStamp(s: *const Slot) ?u64 {
    const req = &(s.request orelse return null);
    const ReqWrap = @TypeOf(req.*);
    if (comptime !@hasField(ReqWrap, "member")) return null;
    return switch (req.member) {
        inline else => |*r| pointRequestStamp(s.request_id, r),
    };
}

fn cachedRequestBytes(sch: *Scheduler, s: *const Slot) u64 {
    const stamp = requestResidencyStamp(s) orelse return sched.requestBytes(s);
    const key: usize = @intFromPtr(s);
    for (&sch.slot_req_bytes_cache) |*ce| {
        if (ce.slot == key) {
            if (ce.stamp == stamp) return ce.bytes;
            const b = sched.requestBytes(s);
            ce.stamp = stamp;
            ce.bytes = b;
            return b;
        }
    }
    const b = sched.requestBytes(s);
    const idx = sch.slot_req_bytes_next % sch.slot_req_bytes_cache.len;
    sch.slot_req_bytes_next +%= 1;
    sch.slot_req_bytes_cache[idx] = .{ .slot = key, .stamp = stamp, .bytes = b };
    return b;
}

fn slotStateBytesWithReqBytes(s: *const Slot, req_bytes: u64) u64 {
    var bytes = s.cache.residentBytes() + req_bytes;
    if (s.ssm_entries) |ents| for (ents) |*e| {
        bytes += trunk.ssmEntryBytes(e);
    };
    if (s.legacy_gen) |*gen| for (gen.ssm_checkpoints.items) |*cp| {
        bytes += trunk.ssmCheckpointBytes(cp);
    };
    return bytes + s.ring_cps.bytes() + sched.modelStateBytes(s);
}

fn slotStateBytesCached(sch: *Scheduler, s: *const Slot) u64 {
    return slotStateBytesWithReqBytes(s, cachedRequestBytes(sch, s));
}

/// GPU bytes the slot's own state holds: its KV layers, the hybrid's recurrent entries and the
/// ring restore points it holds. A restored share whose buffer the hot cache still owns is billed
/// to that entry (`shared_view`), not here.
pub fn slotStateBytes(s: *const Slot) u64 {
    return slotStateBytesWithReqBytes(s, sched.requestBytes(s));
}

/// The part of `slotStateBytes` that the hot-cache bytes already bill: a donated checkout's buffers, which its
/// model's cache counts.
fn slotDonatedBytes(s: *const Slot) u64 {
    const hc = if (s.model.prefix_cache) |*h| h else return 0;
    return hc.donatedBytes(@intFromPtr(s));
}

/// Advances the live-token gauge by what each slot generated since it was last published. The gauge is the sum of
/// those steps, so a request's end (counted into the totals on another thread, at another time) never moves it.
/// Called on the inference thread only, over every slot that may have generated since the last call.
pub fn publishLiveTokens(metrics: ?*metrics_mod.Metrics, slots: anytype) void {
    const m = metrics orelse return;
    var step: u64 = 0;
    for (slots) |s| {
        step += s.completion_tokens -| s.live_published;
        s.live_published = @max(s.live_published, s.completion_tokens);
    }
    if (step > 0) m.generation_tokens_live.set(m.generation_tokens_live.load() + step);
}

/// The cleanup drain's request counts and the last of the drained slots' tokens: a reply cut by a stop sequence
/// enters the totals here, and the loop may park next, so the gauge follows now.
pub fn recordDrained(metrics: ?*metrics_mod.Metrics, drained: anytype) void {
    for (drained) |s| slot_outcome.recordSlotCleanup(metrics, s);
    publishLiveTokens(metrics, drained);
}

test "queue_ops: syncParked keeps VisionEmbCache bytes on the ledger (parked_host)" {
    const testing = std.testing;
    const vision_emb_cache = @import("../vision_emb_cache.zig");

    var l: ledger_mod.Ledger = .{};
    defer l.letGo();
    l.setBudget(4 << 30);
    try l.reserve(.weights, 1 << 30, null);
    l.sealFloor(1 << 30, 4096, 65536, 2 << 30);
    l.holdWhole(1 << 30);

    var cfg = ModelConfig{ .model_type = "qwen4_exp", .num_hidden_layers = 0 };
    cfg.static_ledger = &l;

    var ve: vision_queue.VisionEncoder = .{
        .allocator = testing.allocator,
        .s = undefined,
        .emb_cache = vision_emb_cache.VisionEmbCache.init(testing.allocator, 64 << 20),
        .mode = .unloaded,
    };
    defer ve.emb_cache.deinit();

    const cached_bytes: usize = 16 << 20;
    const payload = try testing.allocator.alloc(u8, cached_bytes);
    defer testing.allocator.free(payload);
    @memset(payload, 0x5a);
    ve.emb_cache.putCopy(vision_emb_cache.keyEncoded(16, 16, "img-1"), 64, 4096, 1, payload);
    try testing.expectEqual(@as(u64, cached_bytes), ve.emb_cache.total_bytes);

    var model = LoadedModel{
        .allocator = testing.allocator,
        .id = "queue-ops-vision-parked",
        .path = "/tmp/queue-ops-vision-parked",
        .bytes_on_disk = null,
        .arch_hint = .{},
        .config = &cfg,
        .weights = null,
        .handle = null,
        .tokenizer = null,
        .chat_config = null,
        .vision_encoder = &ve,
        .drafter_path = "",
        .drafter_block_size = 0,
        .prefix_cache = null,
        .refcount = .init(0),
        .last_used_ns = 0,
        .bytes_resident = 0,
        .state = .ready,
        .error_name = null,
    };

    // The cache's bytes are billed on `Line.parked_host`; `flushDeferredAndSync` (every `admitPending` flush) must
    // move them there from a stale `.parked` and not wipe them with a sync that omits the cache.
    _ = l.setLine(.parked, cached_bytes);
    _ = l.setLine(.parked_host, 0);
    syncParked(&model);
    try testing.expectEqual(@as(u64, cached_bytes), l.of(.parked_host));
    try testing.expectEqual(@as(u64, 0), l.of(.parked));
}

/// Picks the next unvisited queued prefill slot of `lead` whose estimated uncached width (from `tokensFn`,
/// honoring arch-supplied `packed_tokens_hint` deltas for pre-restore prompts) fits within `max_tokens`.
pub fn pickPackedRecruitSlot(
    prefilling: []const *Slot,
    lead: *const LoadedModel,
    visited: []const *Slot,
    group_n: usize,
    chunk_tokens: usize,
    max_tokens: usize,
    comptime tokensFn: fn (*const Slot) ?usize,
    comptime isMemberFn: fn (*const Slot, *const anyopaque) bool,
    member_ctx: *const anyopaque,
) ?*Slot {
    for (prefilling) |slot| {
        if (slot.model != lead) continue;
        var seen = false;
        for (visited) |v| {
            if (v == slot) {
                seen = true;
                break;
            }
        }
        if (seen) continue;
        if (isMemberFn(slot, member_ctx)) continue;
        const est_tok = tokensFn(slot) orelse continue;
        if (max_tokens > 0 and group_n > 0 and chunk_tokens +| est_tok > max_tokens) continue;
        return slot;
    }
    return null;
}

test "queue_ops: activeDecoderCount matches hasActiveDecoders across models and slot exclusions" {
    const testing = std.testing;

    var model_a = LoadedModel{
        .allocator = testing.allocator,
        .id = "model-a",
        .path = "/tmp/model-a",
        .bytes_on_disk = null,
        .arch_hint = .{},
        .config = null,
        .weights = null,
        .handle = null,
        .tokenizer = null,
        .chat_config = null,
        .vision_encoder = null,
        .drafter_path = "",
        .drafter_block_size = 0,
        .prefix_cache = null,
        .refcount = .init(0),
        .last_used_ns = 0,
        .bytes_resident = 0,
        .state = .ready,
        .error_name = null,
    };
    var model_b = model_a;
    model_b.id = "model-b";

    var sch = Scheduler.initForTest(testing.io, testing.allocator);
    defer sch.decoding.deinit(testing.allocator);

    // Empty decoding list: count is 0 and hasActiveDecoders is false.
    try testing.expectEqual(@as(u32, 0), activeDecoderCount(&sch));
    try testing.expect(!hasActiveDecoders(&sch));

    var s_active_a = Slot.initForTest(testing.io, testing.allocator, &model_a);
    var s_active_b = Slot.initForTest(testing.io, testing.allocator, &model_b);
    var s_cancelled = Slot.initForTest(testing.io, testing.allocator, &model_a);
    s_cancelled.cancelled.store(true, .release);
    var s_detached = Slot.initForTest(testing.io, testing.allocator, &model_a);
    s_detached.detached.store(true, .release);
    var s_finished = Slot.initForTest(testing.io, testing.allocator, &model_a);
    s_finished.finished = true;
    var s_errored = Slot.initForTest(testing.io, testing.allocator, &model_a);
    s_errored.error_code = "OutOfMemory";
    var s_deferred = Slot.initForTest(testing.io, testing.allocator, &model_b);
    s_deferred.exec_phase = .{ .decoding = .{ .deferred_finish = .{ .reason = "stop" } } };

    // Only non-joining slots present: count stays 0 and hasActiveDecoders stays false.
    try sch.decoding.appendSlice(testing.allocator, &.{
        &s_cancelled,
        &s_detached,
        &s_finished,
        &s_errored,
        &s_deferred,
    });
    try testing.expectEqual(@as(u32, 0), activeDecoderCount(&sch));
    try testing.expect(!hasActiveDecoders(&sch));

    // Add 1 active decoder on model_a -> count 1, hasActiveDecoders true.
    try sch.decoding.append(testing.allocator, &s_active_a);
    try testing.expectEqual(@as(u32, 1), activeDecoderCount(&sch));
    try testing.expect(hasActiveDecoders(&sch));

    // Add a second active decoder on a distinct model_b -> multi-model shared GPU counts both.
    try sch.decoding.append(testing.allocator, &s_active_b);
    try testing.expectEqual(@as(u32, 2), activeDecoderCount(&sch));
    try testing.expect(hasActiveDecoders(&sch));

    // Cancelling s_active_a drops count 2 -> 1; finishing s_active_b drops 1 -> 0.
    s_active_a.cancelled.store(true, .release);
    try testing.expectEqual(@as(u32, 1), activeDecoderCount(&sch));
    try testing.expect(hasActiveDecoders(&sch));

    s_active_b.finished = true;
    try testing.expectEqual(@as(u32, 0), activeDecoderCount(&sch));
    try testing.expect(!hasActiveDecoders(&sch));
}

test "queue_ops: pickPackedRecruitSlot honors packed_tokens_hint for >1024 and >64K restored prompts" {
    const testing = std.testing;
    const sched_types = @import("../arch/sched_types.zig");

    var model = LoadedModel{
        .allocator = testing.allocator,
        .id = "hy4-packed-test",
        .path = "/tmp/hy4-packed-test",
        .bytes_on_disk = null,
        .arch_hint = .{},
        .config = null,
        .weights = null,
        .handle = null,
        .tokenizer = null,
        .chat_config = null,
        .vision_encoder = null,
        .drafter_path = "",
        .drafter_block_size = 0,
        .prefix_cache = null,
        .refcount = .init(0),
        .last_used_ns = 0,
        .bytes_resident = 0,
        .state = .ready,
        .error_name = null,
    };
    var other_model = model;
    other_model.id = "other-model";

    const prompt_2500 = try testing.allocator.alloc(u32, 2500);
    defer testing.allocator.free(prompt_2500);
    @memset(prompt_2500, 7);
    const prompt_70k = try testing.allocator.alloc(u32, 70_000);
    defer testing.allocator.free(prompt_70k);
    @memset(prompt_70k, 9);
    const prompt_short = try testing.allocator.alloc(u32, 300);
    defer testing.allocator.free(prompt_short);
    @memset(prompt_short, 5);

    var slot_2500 = Slot.initForTest(testing.io, testing.allocator, &model);
    slot_2500.full_prompt = prompt_2500;
    slot_2500.cached_tokens = 0; // pre-restore

    var slot_70k = Slot.initForTest(testing.io, testing.allocator, &model);
    slot_70k.full_prompt = prompt_70k;
    slot_70k.cached_tokens = 0; // pre-restore

    var slot_short = Slot.initForTest(testing.io, testing.allocator, &model);
    slot_short.full_prompt = prompt_short;
    slot_short.cached_tokens = 0;

    var slot_other = Slot.initForTest(testing.io, testing.allocator, &other_model);
    slot_other.full_prompt = prompt_short;

    // 1. Arch that writes `packed_tokens_hint` (like Hy4.1 live-seat precheck):
    //    2500-tok prompt with 2400 cached -> delta 100; 70K-tok prompt with 69_800 cached -> delta 200.
    const HintedArch = struct {
        fn eligible(view: *const sched_types.SlotConstView) bool {
            const rem = view.full_prompt.len -| view.cached_tokens;
            const match_pos: usize = if (rem == 2500) 2400 else if (rem == 70_000) 69_800 else return rem <= 1024;
            const delta = rem -| match_pos;
            if (delta > 1024) return false;
            if (view.packed_tokens_hint) |out| out.* = delta;
            return true;
        }
        fn tokens(s: *const Slot) ?usize {
            return sched.packedPrefillTokensWith(s, eligible);
        }
    };
    const NoMember = struct {
        fn isMember(_: *const Slot, _: *const anyopaque) bool {
            return false;
        }
    };
    var dummy: u8 = 0;

    try testing.expectEqual(@as(?usize, 100), HintedArch.tokens(&slot_2500));
    try testing.expectEqual(@as(?usize, 200), HintedArch.tokens(&slot_70k));

    // With max_tokens = 1024 and group already holding 800 chunk tokens:
    // - slot_other (wrong model) is skipped
    // - slot_2500 (full_prompt.len=2500 > 1024, hinted delta=100, 800+100 <= 1024) IS recruited!
    const prefilling = [_]*Slot{ &slot_other, &slot_2500, &slot_70k, &slot_short };
    const picked1 = pickPackedRecruitSlot(&prefilling, &model, &.{}, 1, 800, 1024, HintedArch.tokens, NoMember.isMember, &dummy);
    try testing.expectEqual(@as(?*Slot, &slot_2500), picked1);

    // Once slot_2500 is visited (chunk_tokens now 824), slot_70k (full_prompt.len=70000 > 64K, hinted delta=200,
    // 824+200 == 1024 <= 1024) IS recruited!
    const visited1 = [_]*Slot{&slot_2500};
    const picked2 = pickPackedRecruitSlot(&prefilling, &model, &visited1, 2, 824, 1024, HintedArch.tokens, NoMember.isMember, &dummy);
    try testing.expectEqual(@as(?*Slot, &slot_70k), picked2);

    // If chunk_tokens is 825, slot_70k (825+200 > 1024) and slot_short (825+300 > 1024) are both skipped.
    const picked3 = pickPackedRecruitSlot(&prefilling, &model, &visited1, 2, 825, 1024, HintedArch.tokens, NoMember.isMember, &dummy);
    try testing.expectEqual(@as(?*Slot, null), picked3);

    // 2. Arch that does NOT write `packed_tokens_hint` (like DSv4.1): preserves default `full_prompt.len -| cached_tokens`.
    const PlainArch = struct {
        fn eligible(view: *const sched_types.SlotConstView) bool {
            return (view.full_prompt.len -| view.cached_tokens) <= 1024;
        }
        fn tokens(s: *const Slot) ?usize {
            return sched.packedPrefillTokensWith(s, eligible);
        }
    };
    try testing.expectEqual(@as(?usize, null), PlainArch.tokens(&slot_2500));
    try testing.expectEqual(@as(?usize, 300), PlainArch.tokens(&slot_short));
    const picked_plain = pickPackedRecruitSlot(&prefilling, &model, &.{}, 1, 700, 1024, PlainArch.tokens, NoMember.isMember, &dummy);
    try testing.expectEqual(@as(?*Slot, &slot_short), picked_plain);

    // 3. Already-visited slots and group members skip `tokensFn`, and huge estimates saturate safely without overflow.
    const GuardedTokens = struct {
        var calls: usize = 0;
        fn tokens(s: *const Slot) ?usize {
            calls += 1;
            if (s.full_prompt.len == 2500) return std.math.maxInt(usize);
            return 300;
        }
    };
    const MemberOfPtr = struct {
        fn isMember(s: *const Slot, ctx: *const anyopaque) bool {
            const target: *const Slot = @ptrCast(@alignCast(ctx));
            return s == target;
        }
    };
    GuardedTokens.calls = 0;
    const visited_short = [_]*Slot{&slot_short};
    const picked_guarded = pickPackedRecruitSlot(&prefilling, &model, &visited_short, 1, 800, 1024, GuardedTokens.tokens, MemberOfPtr.isMember, &slot_70k);
    try testing.expectEqual(@as(?*Slot, null), picked_guarded);
    try testing.expectEqual(@as(usize, 1), GuardedTokens.calls);
}
