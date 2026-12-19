//! Phase 2 GPU hardware verification for `KvOffload`:
//! - Dual-path Metal 4 (default Split-CB) + Metal 3 (Two-Encoder Same-CB) `MTLSharedEvent` sync
//! - Randomized pipelined GPU -> CPU (`F_NOCACHE=1` `pread` + remap) -> GPU checksum fuzz
//! - Injected-error `discardOpenPass` abort/poison recovery (zero watchdog hang, zero deadlock)
//! - `Device.maxBufferLength()`, `ExternalSlab` `.arena` residency + `wired_pin` retry + `slab_bytes`
//! - `plan.Mode.dry` strict no-op guards
//! - Raised `pass_cap` under `setKvOffloadActive(true)`
//! - `canSuspendExecution` / `suspendExecution` offload pin/wait gating
const std = @import("std");
const builtin = @import("builtin");
const metal = @import("metal.zig");
const api = @import("tensor/api.zig");
const core = @import("tensor/core.zig");
const plan = @import("tensor/plan/plan_api.zig");
const wired_pin = @import("wired_pin.zig");
const fill_marks = @import("fill_marks.zig");
const test_wait = @import("test_wait.zig");
const kv_offload_types = @import("kv_offload/types.zig");
const expectError = @import("test_expect.zig").expectError;

const page_bytes: usize = 16 * 1024;
const page_words: usize = page_bytes / @sizeOf(u32);

fn expectedPageWord(page_id: u32, word_idx: u32) u32 {
    // Small exact integers so 4096-word reduction never overflows u32 and stays uniquely keyed per (page_id, word_idx).
    return (page_id + 1) * 19 + (word_idx % 251) + ((page_id ^ word_idx) & 0x3F);
}

fn expectedPageSum(page_id: u32) u32 {
    var acc: u32 = 0;
    var w: u32 = 0;
    while (w < page_words) : (w += 1) {
        acc += expectedPageWord(page_id, w);
    }
    return acc;
}

fn parseFuzzIters() usize {
    const raw = std.c.getenv("SUSHI_KV_OFFLOAD_FUZZ_ITERS") orelse return 256;
    const s = std.mem.span(raw);
    if (s.len == 0) return 256;
    return std.fmt.parseInt(usize, s, 10) catch 256;
}

fn openNoCacheFile(path_z: [:0]const u8) !std.c.fd_t {
    const fd = std.c.open(
        path_z.ptr,
        .{ .ACCMODE = .RDWR, .CREAT = true, .TRUNC = true },
        @as(std.c.mode_t, 0o600),
    );
    if (fd < 0) return error.OpenFailed;
    errdefer _ = std.c.close(fd);
    if (comptime builtin.os.tag.isDarwin()) {
        _ = std.c.fcntl(fd, std.c.F.NOCACHE, @as(c_int, 1));
        _ = std.c.fcntl(fd, std.c.F.RDAHEAD, @as(c_int, 0));
    }
    return fd;
}

fn preadExact(fd: std.c.fd_t, dst: []u8, offset: u64) !void {
    var done: usize = 0;
    while (done < dst.len) {
        const n = std.c.pread(fd, dst[done..].ptr, dst.len - done, @intCast(offset + done));
        if (n > 0) {
            done += @intCast(n);
            continue;
        }
        if (n == 0) return error.UnexpectedEof;
        if (std.posix.errno(n) == .INTR) continue;
        return error.ReadFailed;
    }
}

fn pwriteExact(fd: std.c.fd_t, src: []const u8, offset: u64) !void {
    var done: usize = 0;
    while (done < src.len) {
        const n = std.c.pwrite(fd, src[done..].ptr, src.len - done, @intCast(offset + done));
        if (n > 0) {
            done += @intCast(n);
            continue;
        }
        if (n == 0) return error.WriteZero;
        if (std.posix.errno(n) == .INTR) continue;
        return error.WriteFailed;
    }
}

const k_select: usize = 8;
const w_ring: usize = 8;

fn expectedEnc1Val(step: u32, tid: u32) u32 {
    const x: u32 = (step % 97) + tid + 1;
    return x * x + (tid + 3);
}

fn expectedLogicalPage(step: u32, tid: u32, n_pages: u32) u32 {
    const raw: u32 = (step * 7) + (tid * 13 + 5);
    return raw % n_pages;
}

test "kv_offload GPU: Device.maxBufferLength, ExternalSlab wired_pin retry, slab_bytes accounting, and fill_marks isolation" {
    try api.requireGpu();
    const t = std.testing;

    const max_len = try api.maxBufferLength();
    try t.expect(max_len >= 256 * 1024 * 1024);
    try expectError(error.MetalBuffer, api.allocExternalSlab(max_len + 4096));
    _ = core.takeRefusal();

    // Simulate transient EAGAIN on initial pin, then verify retryUnpinnedExternalSlabs succeeds
    // and freeExternalSlab restores pinned_bytes, unpinned_bytes, externalSlabTotal, and slab_bytes.
    const saved_mode = wired_pin.getMode();
    defer wired_pin.setMode(saved_mode);
    const Hook = struct {
        var err_code: i32 = 0;
        var locks: usize = 0;
        var unlocks: usize = 0;
        fn lock(_: [*]const u8, _: usize) i32 {
            locks += 1;
            return err_code;
        }
        fn unlock(_: [*]const u8, _: usize) void {
            unlocks += 1;
        }
    };
    Hook.err_code = @intCast(@intFromEnum(std.c.E.AGAIN));
    Hook.locks = 0;
    Hook.unlocks = 0;
    wired_pin.setHooksForTest(Hook.lock, Hook.unlock);
    defer wired_pin.setHooksForTest(null, null);
    wired_pin.setMode(.auto);

    const pin0 = wired_pin.pinnedBytes();
    const unp0 = wired_pin.unpinnedBytes();
    const ext0 = api.externalSlabTotal();
    const kv_slab0 = kv_offload_types.slab_bytes.load(.monotonic);

    const slab = try api.allocExternalSlab(64 * 1024);
    try t.expectEqual(wired_pin.PinState.failed, slab.pin_state);
    try t.expect(slab.allocated_bytes >= 64 * 1024);
    try t.expectEqual(ext0 + slab.allocated_bytes, api.externalSlabTotal());
    try t.expectEqual(kv_slab0 + slab.allocated_bytes, kv_offload_types.slab_bytes.load(.monotonic));
    try t.expectEqual(unp0 + slab.pin_len, wired_pin.unpinnedBytes());

    Hook.err_code = 0;
    core.retryUnpinnedExternalSlabs();
    try t.expectEqual(wired_pin.PinState.pinned, slab.pin_state);
    try t.expectEqual(pin0 + slab.pin_len, wired_pin.pinnedBytes());
    try t.expectEqual(unp0, wired_pin.unpinnedBytes());

    // Wrapping ExternalSlab into a tensor and running a GPU op while an unrelated fill_marks
    // range is live must NEVER trigger ReadsFillingSlab.
    var unrelated: [4096]u8 align(4096) = @splat(0);
    fill_marks.add(@intFromPtr(&unrelated), unrelated.len);
    defer fill_marks.remove(@intFromPtr(&unrelated));

    const arr = try api.wrapExternalSlab(slab, 0, &.{16}, .float32);
    const out = try api.unary(.abs, arr);
    try api.eval(out);
    api.free(out);
    api.free(arr);

    api.freeExternalSlab(slab);
    try t.expectEqual(ext0, api.externalSlabTotal());
    try t.expectEqual(kv_slab0, kv_offload_types.slab_bytes.load(.monotonic));
    try t.expectEqual(pin0, wired_pin.pinnedBytes());
    try t.expectEqual(unp0, wired_pin.unpinnedBytes());
    try t.expectEqual(@as(usize, 1), Hook.unlocks);
}

test "kv_offload GPU: plan.Mode.dry makes encodeExternalSignal and flushEncoderAndWaitEvent strict no-ops" {
    try api.requireGpu();
    const t = std.testing;

    const ev_gpu = try api.newSharedEvent();
    defer ev_gpu.release();
    const ev_cpu = try api.newSharedEvent();
    defer ev_cpu.release();

    var rec = plan.Recorder.begin(t.allocator);
    defer rec.deinit();
    var drv: plan.Driver = .{ .gpa = t.allocator };
    defer drv.deinit();
    const submits_before = core.stats().submits;

    try core.beginRecording(.{ .dry = .{ .driver = &drv } }, &rec);
    defer core.endRecording() catch {};

    try api.encodeExternalSignal(ev_gpu, 42);
    // ev_cpu is never signaled; in dry mode this MUST be a strict no-op (zero hang, zero submit).
    try api.flushEncoderAndWaitEvent(ev_cpu, 42);
    try api.waitExternalEvent(ev_cpu, 43);

    try t.expectEqual(submits_before, core.stats().submits);
    try t.expectEqual(@as(u64, 0), ev_gpu.signaledValue());
}

test "kv_offload GPU: setKvOffloadActive raises pass_cap above PassBounds.passes (zero host waitFor stalls across 48 CBs)" {
    try api.requireGpu();
    const t = std.testing;

    const layout: plan.region.Layout = .{ .g = 64 * 1024, .h = 16 * 1024 };
    const na = try core.narrowArenaCreate(layout);
    defer core.narrowArenaDestroy(na) catch {};

    const ev_gpu = try api.newSharedEvent();
    defer ev_gpu.release();
    const ev_cpu = try api.newSharedEvent();
    defer ev_cpu.release();
    // Pre-signal ev_cpu so every wait completes immediately on GPU without host stalls.
    ev_cpu.setSignaledValue(1000);

    const saved_bounds = core.execution_pass_bounds;
    core.execution_pass_bounds = .{ .dispatches = 512, .passes = 16 };
    defer core.execution_pass_bounds = saved_bounds;

    api.setKvOffloadActive(true);
    defer api.setKvOffloadActive(false);

    try core.beginNarrowOn(na);
    defer core.endNarrow() catch core.abortNarrow();

    const waits_before = core.stats().waits;
    const total_signals: u64 = 48;
    var step: u64 = 1;
    while (step <= total_signals) : (step += 1) {
        try api.flushEncoderAndWaitEvent(ev_cpu, step);
        try api.encodeExternalSignal(ev_gpu, step);
    }
    // With pass_cap raised above PassBounds.passes=16, queueing 48 CBs must trigger ZERO host waits!
    try t.expectEqual(waits_before, core.stats().waits);

    try api.synchronize(api.stream());
    try t.expectEqual(total_signals, ev_gpu.signaledValue());
}

test "kv_offload GPU: dual-path Metal 4 Split-CB / Metal 3 Same-CB randomized GPU -> CPU pread+remap -> GPU checksum fuzz" {
    try api.requireGpu();
    const t = std.testing;

    const iters = parseFuzzIters();
    const n_pages: u32 = 64;
    const n_slabs: u32 = 32;

    // Create a cold F_NOCACHE=1 / F_RDAHEAD=0 backing file with deterministic 16 KiB pages.
    var path_buf: [128]u8 = undefined;
    const path_z = try std.fmt.bufPrintSentinel(&path_buf, "/tmp/sushi-kv-offload-gpu-test-{d}.kvp", .{std.c.getpid()}, 0);
    const fd = try openNoCacheFile(path_z);
    defer {
        _ = std.c.close(fd);
        _ = std.c.unlink(path_z.ptr);
    }

    var page_buf: [page_words]u32 align(4096) = undefined;
    var p: u32 = 0;
    while (p < n_pages) : (p += 1) {
        for (0..page_words) |w| {
            page_buf[w] = expectedPageWord(p, @intCast(w));
        }
        try pwriteExact(fd, std.mem.sliceAsBytes(&page_buf), @as(u64, p) * page_bytes);
    }

    // Allocate persistent ExternalSlabs on .arena residency set (never .pool, never fill_marks).
    const slab_pool = try api.allocExternalSlab(@as(usize, n_slabs) * page_bytes);
    defer api.freeExternalSlab(slab_pool);
    const phys_slab = try api.allocExternalSlab(w_ring * k_select * @sizeOf(u32));
    defer api.freeExternalSlab(phys_slab);

    const slab_pool_arr = try api.wrapExternalSlab(slab_pool, 0, &.{ @intCast(n_slabs), @intCast(page_words) }, .uint32);
    defer api.free(slab_pool_arr);
    var phys_slot_arrs: [w_ring]api.Arr = @splat(api.none);
    defer for (&phys_slot_arrs) |a| api.free(a);
    for (0..w_ring) |s_idx| {
        phys_slot_arrs[s_idx] = try api.wrapExternalSlab(phys_slab, s_idx * k_select * @sizeOf(u32), &.{k_select}, .uint32);
    }

    const base_tap_vals = [_]u32{ 5, 18, 31, 44, 57, 70, 83, 96 };
    const base_tap_arr = try api.newData(&base_tap_vals, &.{k_select}, .uint32);
    defer api.free(base_tap_arr);
    const enc1_bias_vals = [_]u32{ 3, 4, 5, 6, 7, 8, 9, 10 };
    const enc1_bias_arr = try api.newData(&enc1_bias_vals, &.{k_select}, .uint32);
    defer api.free(enc1_bias_arr);

    const ev_gpu_step = try api.newSharedEvent();
    defer ev_gpu_step.release();
    const ev_cpu_ready = try api.newSharedEvent();
    defer ev_cpu_ready.release();
    const ev_gpu_done = try api.newSharedEvent();
    defer ev_gpu_done.release();

    var listener = try api.SharedEventListener.init();
    defer listener.deinit();

    const WorkerCtx = struct {
        fd: std.c.fd_t,
        iters: usize,
        n_pages: u32,
        n_slabs: u32,
        slab_pool_bytes: []u8,
        tap_ptrs: *[w_ring]std.atomic.Value(usize),
        phys_words: []u32,
        ev_gpu_step: api.SharedEvent,
        ev_cpu_ready: api.SharedEvent,
        listener: *api.SharedEventListener,
        err: std.atomic.Value(u32) = .init(0),
        completed: std.atomic.Value(usize) = .init(0),

        fn run(ctx: *@This()) void {
            var next_slab: u32 = 0;
            var step: usize = 1;
            while (step <= ctx.iters) : (step += 1) {
                const outcome = ctx.listener.waitHybrid(ctx.ev_gpu_step, step, api.SharedEvent.default_spin_us, 10_000);
                if (outcome != .signaled) {
                    ctx.err.store(1, .release);
                    ctx.ev_cpu_ready.setSignaledValue(ctx.iters + 1);
                    return;
                }
                const slot = (step - 1) % w_ring;
                const tap_addr = ctx.tap_ptrs[slot].load(.acquire);
                const tap_words: [*]const u32 = @ptrFromInt(tap_addr);
                const base = slot * k_select;
                for (0..k_select) |i| {
                    const logical_page = tap_words[i] % ctx.n_pages;
                    // Pick a rotating slab outside the previous in-flight window to avoid overwriting active slabs.
                    const phys_id = next_slab;
                    next_slab = (next_slab + 1) % ctx.n_slabs;
                    const dst = ctx.slab_pool_bytes[@as(usize, phys_id) * page_bytes ..][0..page_bytes];
                    preadExact(ctx.fd, dst, @as(u64, logical_page) * page_bytes) catch {
                        ctx.err.store(2, .release);
                        ctx.ev_cpu_ready.setSignaledValue(ctx.iters + 1);
                        return;
                    };
                    ctx.phys_words[base + i] = phys_id;
                }
                ctx.ev_cpu_ready.setSignaledValue(step);
                ctx.completed.store(step, .release);
            }
        }
    };

    var tap_ptrs: [w_ring]std.atomic.Value(usize) = @splat(.init(0));
    const phys_u32: [*]u32 = @ptrCast(@alignCast(phys_slab.ptr));

    var wctx: WorkerCtx = .{
        .fd = fd,
        .iters = iters,
        .n_pages = n_pages,
        .n_slabs = n_slabs,
        .slab_pool_bytes = slab_pool.bytes(),
        .tap_ptrs = &tap_ptrs,
        .phys_words = phys_u32[0 .. w_ring * k_select],
        .ev_gpu_step = ev_gpu_step,
        .ev_cpu_ready = ev_cpu_ready,
        .listener = &listener,
    };

    api.setKvOffloadActive(true);
    defer api.setKvOffloadActive(false);

    // Warm precompiled Cooler ops once before counting CBs.
    {
        const w_step = [_]u32{ 0, 0, 0, 0, 0, 0, 0, 0 };
        const w_arr = try api.newData(&w_step, &.{k_select}, .uint32);
        defer api.free(w_arr);
        const w_tap = try api.binary(.add, base_tap_arr, w_arr);
        defer api.free(w_tap);
        const w_sq = try api.unary(.square, w_arr);
        defer api.free(w_sq);
        const w_g = try api.ops_mod.take(core.of(slab_pool_arr), core.of(phys_slot_arrs[0]), 0);
        defer core.release(w_g);
        const w_sum = try api.ops_mod.reduce(.sum, w_g, 1, false);
        defer core.release(w_sum);
        try api.synchronize(api.stream());
    }

    var slot_taps: [w_ring]api.Arr = @splat(api.none);
    defer for (&slot_taps) |a| api.free(a);
    var slot_chks: [w_ring]api.Arr = @splat(api.none);
    defer for (&slot_chks) |a| api.free(a);

    const worker = try std.Thread.spawn(.{}, WorkerCtx.run, .{&wctx});
    defer {
        listener.abort();
        ev_gpu_step.setSignaledValue(iters + 1);
        worker.join();
    }

    const is_m4 = metal.isMetal4Active();
    const submits_start = core.stats().submits;

    // Limit concurrent in-flight slots so slab rotation (n_slabs=32, k_select=8 -> 4 slots) never aliases an active GPU read.
    const max_inflight: usize = 3;
    var step: usize = 1;
    while (step <= iters) : (step += 1) {
        if (step > max_inflight) {
            const done_target: u64 = step - max_inflight;
            var wait: test_wait.Bounded = .{ .what = "ev_gpu_done slot reuse", .limit_ms = 10_000 };
            while (ev_gpu_done.signaledValue() < done_target) try wait.tick();
            // Verify checksums for the completed step before reusing its ring slot!
            const old_step: u32 = @intCast(done_target);
            const old_slot = (old_step - 1) % w_ring;
            const chk_ptr: [*]const u32 = @ptrCast(@alignCast(core.of(slot_chks[old_slot]).store.ptr));
            for (0..k_select) |i| {
                const lpage = expectedLogicalPage(old_step, @intCast(i), n_pages);
                const want = expectedPageSum(lpage) + expectedEnc1Val(old_step, @intCast(i));
                try t.expectEqual(want, chk_ptr[i]);
            }
            api.free(slot_taps[old_slot]);
            slot_taps[old_slot] = api.none;
            api.free(slot_chks[old_slot]);
            slot_chks[old_slot] = api.none;
        }

        const slot: usize = (step - 1) % w_ring;
        const step_u32: u32 = @intCast(step);

        // Phase A: GPU computes logical tap_ids -> encodeExternalSignal(ev_gpu_step, step).
        const step_delta: [k_select]u32 = @splat(step_u32 * 7);
        const delta_arr = try api.newData(&step_delta, &.{k_select}, .uint32);
        defer api.free(delta_arr);
        const gpu_tap = try api.binary(.add, base_tap_arr, delta_arr);
        slot_taps[slot] = gpu_tap;
        tap_ptrs[slot].store(@intFromPtr(core.of(gpu_tap).store.ptr), .release);
        try api.encodeExternalSignal(ev_gpu_step, step);

        // Phase B: Encoder 1 runs on GPU in parallel with CPU pread + remap!
        var enc1_in_vals: [k_select]u32 = undefined;
        for (0..k_select) |i| enc1_in_vals[i] = (step_u32 % 97) + @as(u32, @intCast(i)) + 1;
        const enc1_in = try api.newData(&enc1_in_vals, &.{k_select}, .uint32);
        defer api.free(enc1_in);
        const enc1_sq = try api.unary(.square, enc1_in);
        defer api.free(enc1_sq);
        const enc1_out = try api.binary(.add, enc1_sq, enc1_bias_arr);
        defer api.free(enc1_out);

        // Phase C: Dual-path flushEncoderAndWaitEvent(ev_cpu_ready, step):
        //   Metal 4 -> commits CB_a (Encoder 1), opens CB_b with queue wait.
        //   Metal 3 -> replays Encoder 1, mid_fence, ends Encoder 1, same-CB encodeWaitForEvent.
        try api.flushEncoderAndWaitEvent(ev_cpu_ready, step);

        // Phase D: Encoder 2 reads remapped slab_pool + enc1_out -> checksum_out[slot].
        const gathered_t = try api.ops_mod.take(core.of(slab_pool_arr), core.of(phys_slot_arrs[slot]), 0);
        defer core.release(gathered_t);
        const sums_t = try api.ops_mod.reduce(.sum, gathered_t, 1, false);
        defer core.release(sums_t);
        const chk_t = try api.ops_mod.binary(.add, sums_t, core.of(enc1_out));
        slot_chks[slot] = core.handle(chk_t);

        // Signal ev_gpu_done so host ring reuse knows this slot's checksum_out & slabs are finished.
        try api.encodeExternalSignal(ev_gpu_done, step);
    }

    try api.synchronize(api.stream());
    try t.expectEqual(@as(u32, 0), wctx.err.load(.acquire));
    try t.expectEqual(iters, wctx.completed.load(.acquire));

    // Verify tail in-flight steps' checksums.
    const tail_start: usize = if (iters > max_inflight) iters - max_inflight + 1 else 1;
    var tail: usize = tail_start;
    while (tail <= iters) : (tail += 1) {
        const s32: u32 = @intCast(tail);
        const slot = (s32 - 1) % w_ring;
        const chk_ptr: [*]const u32 = @ptrCast(@alignCast(core.of(slot_chks[slot]).store.ptr));
        for (0..k_select) |i| {
            const lpage = expectedLogicalPage(s32, @intCast(i), n_pages);
            const want = expectedPageSum(lpage) + expectedEnc1Val(s32, @intCast(i));
            try t.expectEqual(want, chk_ptr[i]);
        }
    }

    // Confirm dual-path CB count behavior:
    // Each step has: (tap -> signal) + (enc1 -> wait -> enc2 -> done_signal):
    // - Metal 3 Same-CB: 2 CBs/step (tap CB + combined Enc1+wait+Enc2 CB)
    // - Metal 4 Split-CB: 3 CBs/step (tap CB + Enc1 CB_a + wait+Enc2 CB_b)
    const submits_delta = core.stats().submits - submits_start;
    if (is_m4) {
        try t.expectEqual(@as(u64, iters * 3), submits_delta);
    } else {
        try t.expectEqual(@as(u64, iters * 2), submits_delta);
    }
}

test "kv_offload GPU: injected-error discardOpenPass abort/poison unblocks flying CBs and CPU listener with zero deadlock" {
    try api.requireGpu();
    const t = std.testing;

    const ev_gpu_step = try api.newSharedEvent();
    defer ev_gpu_step.release();
    const ev_cpu_ready = try api.newSharedEvent();
    defer ev_cpu_ready.release();

    var listener = try api.SharedEventListener.init();
    defer listener.deinit();

    const AbortState = struct {
        poisoned: std.atomic.Value(bool) = .init(false),
        abort_calls: std.atomic.Value(u32) = .init(0),
        ev_cpu_ready: api.SharedEvent,
        listener: *api.SharedEventListener,

        fn onAbort(raw: *anyopaque, _: u64) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            self.poisoned.store(true, .release);
            _ = self.abort_calls.fetchAdd(1, .acq_rel);
            // Advance ev_cpu_ready past all encoded waits so blocked GPU CBs finish immediately
            // (zero Metal 5-10s watchdog hang) and wake any CPU listener waiting on ev_gpu_step.
            self.ev_cpu_ready.setSignaledValue(std.math.maxInt(u64) >> 1);
            self.listener.abort();
        }
    };

    var abort_state: AbortState = .{
        .ev_cpu_ready = ev_cpu_ready,
        .listener = &listener,
    };
    api.setExternalEventAbort(.{
        .abort_fn = AbortState.onAbort,
        .ctx = &abort_state,
    });
    defer api.setExternalEventAbort(null);

    // Spawn a CPU thread blocked on ev_gpu_step >= 100 (which will never fire) to prove abort wakes it cleanly.
    const ListenerThread = struct {
        ev: api.SharedEvent,
        listener: *api.SharedEventListener,
        started: std.atomic.Value(bool) = .init(false),
        done: std.atomic.Value(bool) = .init(false),
        outcome: std.atomic.Value(u8) = .init(255),

        fn run(self: *@This()) void {
            self.started.store(true, .release);
            const res = self.listener.waitHybrid(self.ev, 100, 10, 10_000);
            self.outcome.store(@intFromEnum(res), .release);
            self.done.store(true, .release);
        }
    };
    var lt: ListenerThread = .{ .ev = ev_gpu_step, .listener = &listener };
    const th = try std.Thread.spawn(.{}, ListenerThread.run, .{&lt});
    defer {
        listener.abort();
        th.join();
    }
    {
        var w: test_wait.Bounded = .{ .what = "listener thread start" };
        while (!lt.started.load(.acquire)) try w.tick();
    }

    // 1. Commit a real GPU CB waiting on ev_cpu_ready >= 1 (currently 0 -> genuinely blocked on GPU!).
    try api.flushEncoderAndWaitEvent(ev_cpu_ready, 1);
    const x_vals = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    const x = try api.newData(&x_vals, &.{4}, .float32);
    defer api.free(x);
    const y = try api.unary(.square, x);
    defer api.free(y);
    try core.submit();

    // 2. Open a second pass that binds a fill_marks-marked mapped page so submit() fails with
    //    error.ReadsFillingSlab -> discardOpenPass -> ExternalEventAbort.
    const page = std.heap.pageSize();
    const mapped = try std.posix.mmap(null, page, .{ .READ = true, .WRITE = true }, .{ .TYPE = .PRIVATE, .ANONYMOUS = true }, -1, 0);
    defer std.posix.munmap(mapped);
    @memset(mapped, 0);
    const Noop = struct {
        fn release(_: ?*anyopaque) callconv(.c) void {}
    };
    const m_arr = core.handle(try core.wrapMappedFillable(mapped.ptr, .float32, &.{4}, null, Noop.release));
    defer api.free(m_arr);
    fill_marks.add(@intFromPtr(mapped.ptr), mapped.len);
    defer fill_marks.remove(@intFromPtr(mapped.ptr));

    const z = try api.unary(.abs, m_arr);
    defer api.free(z);

    const t0_ns = core.nowNs();
    try expectError(error.ReadsFillingSlab, core.submit());
    const elapsed_ms = (core.nowNs() - t0_ns) / std.time.ns_per_ms;

    // Must recover promptly (far below Metal's 5-10s watchdog!).
    try t.expect(elapsed_ms < 2_000);
    try t.expect(abort_state.poisoned.load(.acquire));
    try t.expect(abort_state.abort_calls.load(.acquire) >= 1);

    // Blocked CPU listener must have woken with `.aborted`.
    {
        var w: test_wait.Bounded = .{ .what = "listener thread abort wake" };
        while (!lt.done.load(.acquire)) try w.tick();
    }
    try t.expectEqual(@as(u8, @intFromEnum(api.WaitOutcome.aborted)), lt.outcome.load(.acquire));

    // Clear abort hook and confirm the Metal queue is completely healthy for subsequent work!
    api.setExternalEventAbort(null);
    const ok_out = try api.unary(.abs, x);
    defer api.free(ok_out);
    try api.eval(ok_out);
    const got = try api.data(f32, ok_out);
    try t.expectEqualSlices(f32, &x_vals, got);
}

test "kv_offload GPU: canSuspendExecution refuses active offload pins and suspendExecution drains cleanly" {
    try api.requireGpu();
    const t = std.testing;

    const layout: plan.region.Layout = .{ .g = 64 * 1024, .h = 16 * 1024 };
    const na = try core.narrowArenaCreate(layout);
    defer core.narrowArenaDestroy(na) catch {};

    const PinCtx = struct {
        pins: u32 = 1,
        drains: u32 = 0,
        allow_drain: bool = true,

        fn onAbort(_: *anyopaque, _: u64) void {}
        fn hasInflight(raw: *anyopaque) bool {
            const self: *@This() = @ptrCast(@alignCast(raw));
            return self.pins > 0;
        }
        fn onDrain(raw: *anyopaque) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            self.drains += 1;
            if (self.allow_drain) self.pins = 0;
        }
    };

    var pctx: PinCtx = .{};
    api.setExternalEventAbort(.{
        .abort_fn = PinCtx.onAbort,
        .inflight_fn = PinCtx.hasInflight,
        .drain_fn = PinCtx.onDrain,
        .ctx = &pctx,
    });
    defer api.setExternalEventAbort(null);

    try core.beginNarrowOn(na);
    defer core.endNarrow() catch core.abortNarrow();

    // Active pins block canSuspendExecution().
    try t.expect(!core.canSuspendExecution());

    // If drain cannot clear active pins, suspendExecution() refuses by name.
    pctx.allow_drain = false;
    try expectError(error.TensorUnsupported, core.suspendExecution());
    try t.expect(core.takeRefusal() != null);
    try t.expectEqual(@as(u32, 1), pctx.drains);

    // Once drain clears pins, suspendExecution() drains and succeeds cleanly.
    pctx.allow_drain = true;
    const saved = try core.suspendExecution();
    try t.expectEqual(@as(u32, 2), pctx.drains);
    try t.expectEqual(@as(u32, 0), pctx.pins);
    core.resumeExecution(saved);
    try t.expect(core.canSuspendExecution());
}

test "kv_offload GPU: 2D [n_slabs, page_bytes] TensorShape wrap handles >= 2 GiB without c_int overflow" {
    try api.requireGpu();
    const t = std.testing;
    const storage = @import("tensor/storage.zig");

    // 245,760 slabs * 16,384 bytes = 4,026,531,840 bytes (3.75 GiB > maxInt(c_int) = 2,147,483,647).
    // A 1D `&.{@intCast(pool_bytes)}` shape would panic/overflow `c_int`, whereas 2D `[n_slabs, page_bytes]`
    // keeps every dimension well inside `c_int` while preserving exact `u64`/`usize` total byte count.
    const n_slabs_big: usize = 245_760;
    const total_big: usize = n_slabs_big * page_bytes;
    try t.expect(total_big > @as(usize, std.math.maxInt(c_int)));

    var dummy_store: storage.Store = undefined;
    var big_tensor: storage.Tensor = .{
        .store = &dummy_store,
        .offset = 0,
        .dtype = .uint8,
        .ndim = 2,
        .shape = .{ @intCast(n_slabs_big), @intCast(page_bytes), 0, 0, 0, 0, 0, 0 },
        .strides = .{ page_bytes, 1, 0, 0, 0, 0, 0, 0 },
    };
    try t.expectEqual(@as(u8, 2), big_tensor.ndim);
    try t.expectEqual(@as(c_int, @intCast(n_slabs_big)), big_tensor.shape[0]);
    try t.expectEqual(@as(c_int, @intCast(page_bytes)), big_tensor.shape[1]);
    try t.expectEqual(total_big, big_tensor.size());
    try t.expectEqual(total_big, big_tensor.nbytes());
    try t.expectEqual(total_big, big_tensor.reach());

    // Verify a real GPU ExternalSlab wraps cleanly with 2D `&.{ n_slabs, page_bytes }` uint8 view.
    const n_slabs_gpu: usize = 64;
    const slab = try api.allocExternalSlab(n_slabs_gpu * page_bytes);
    defer api.freeExternalSlab(slab);

    const arr = try api.wrapExternalSlab(slab, 0, &.{ @intCast(n_slabs_gpu), @intCast(page_bytes) }, .uint8);
    defer api.free(arr);
    const sh = api.getShape(arr);
    try t.expectEqual(@as(usize, 2), sh.len);
    try t.expectEqual(@as(c_int, @intCast(n_slabs_gpu)), sh[0]);
    try t.expectEqual(@as(c_int, @intCast(page_bytes)), sh[1]);
}
