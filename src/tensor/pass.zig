//! Cooler Metal pass scheduling, dependency-level hazard tracking, RDMA fence sync,
//! fill-mark refusal guard, GPU span timing, kernel profiling, and late-pipeline tracking.
//!
//! Strictly acyclic leaf under `src/tensor/`: imports only `storage.zig` inside `src/tensor/`
//! and never imports `core.zig`, `route.zig`, `pool.zig`, `arena.zig`, `ops.zig`, `kernel.zig`,
//! `matmul.zig`, `stock.zig`, or architecture folders.

const std = @import("std");
const builtin = @import("builtin");
const build_options = @import("build_options");
const metal = @import("../metal.zig");
const io_util = @import("../io_util.zig");
const fill_marks = @import("../fill_marks.zig");
const timeline = @import("../timeline_trace.zig");
const log = @import("../log.zig");
const err_name = @import("../err_name.zig");
const storage = @import("storage.zig");

const Error = storage.Error;
const PassSeq = storage.PassSeq;
const Range = storage.Range;
const RdmaSeq = storage.RdmaSeq;
const Refusal = storage.Refusal;
const Stats = storage.Stats;
const Store = storage.Store;
const Stores = storage.Stores;
const Tensor = storage.Tensor;
const gpa = storage.gpa;
const phases = storage.phases;

/// The first early hand-over of a burst comes after this many dispatches; each one after takes twice as many.
pub const kick_first = 4;
const wide_max_dispatches: u32 = 512;

/// Bytes the open pass may free yet still bind before it is handed over: the pool cannot hand them out again until
/// then, so a pass grown by the kicks' doubling held every buffer it freed. MLX commits a command buffer by bytes too.
pub const pass_freed_cap: u64 = 64 * 1024 * 1024;

/// A longer pause is the host between forwards (sampling, a request's end), not a pass the GPU waited for.
const gap_limit_s: f64 = 0.05;

pub const site_frames = 40;
const key_sep = 0;

/// An execution's passes on the arena (docs/bill_redesign.md#arena): at most `dispatches` in one, since the pool's
/// `pass_freed_cap` no longer cuts them and a pass the kicks' doubling grew would hold every reuse of the arena under a
/// floor; and at most `passes` committed and unfinished, so Metal's memory for command buffers is bounded. Tests set them.
pub const PassBounds = struct {
    dispatches: u32 = 512,
    passes: u32 = 16,
};

/// What the engine refused last for a fill in flight: the bytes a dispatch of the pass binds, the range the fill is
/// writing, and how many dispatches the dropped pass held. For the refusal's message.
pub const RefusedFill = struct {
    read: usize = 0,
    read_len: usize = 0,
    fill: usize = 0,
    fill_len: usize = 0,
    dispatches: u64 = 0,
};

pub const RdmaSync = struct {
    gpu_done_buf: metal.Buffer,
    rdma_done_buf: metal.Buffer,
    gpu_done_ptr: *std.atomic.Value(u32),
    rdma_done_ptr: *std.atomic.Value(u32),
    /// Optional 64-bit monotonic completed RDMA sequence (e.g. `&tp.rdma_queue.tail`).
    /// When set, `RdmaState.doneCached` reads full 64-bit progress so sequences past 2^32 never truncate.
    rdma_done_seq: ?*const std.atomic.Value(u64) = null,
    /// Optional epoch base subtracted from 64-bit RDMA sequences before encoding 32-bit Metal fence tokens.
    /// Advanced only while GPU passes and the RDMA worker are quiesced so hardware `fence_wait` / `fence_update`
    /// values stay strictly monotonic inside `[1 .. epoch_limit)` and never wrap across `0xFFFF_FFFF -> 0`.
    fence_epoch_base: ?*const std.atomic.Value(u64) = null,
    fence_wait: metal.Pipeline,
    input_coherent: metal.Pipeline,
    fence_update: metal.Pipeline,
    /// Optional dedicated `coherent(system)` staging ring copied from GPU L2 before `fence_update`.
    stage_copy: ?metal.Pipeline = null,
    /// Multi-TG vectorized `uint4` staging copy (`sushi_rdma_stage_copy_v4`) for 16B-aligned payloads > 16 KiB.
    stage_copy_v4: ?metal.Pipeline = null,
    /// Single-TG fused `uint4` staging copy + fence signal (`sushi_rdma_stage_signal`), strictly gated to <= 16 KiB.
    stage_signal: ?metal.Pipeline = null,
    stage_buf: ?metal.Buffer = null,
    stage_ptr: ?[*]u8 = null,
    stage_slots: u32 = 0,
    stage_slot_bytes: usize = 0,
    wait_fn: *const fn (ctx: *anyopaque, seq: u64) err_name.Result(void),
    /// Optional hook invoked by `discardOpenPass` and failed-pass `waitFor` before advancing
    /// completion fences when an open or earlier pass fails with queued RDMA jobs, so the RDMA
    /// worker aborts them instead of transmitting stale or unproduced bytes.
    discard_fn: ?*const fn (ctx: *anyopaque, up_to_seq: u64) void = null,
    ctx: *anyopaque,

    pub fn wait(self: RdmaSync, seq: RdmaSeq) Error!void {
        return self.wait_fn(self.ctx, seq.raw()).unwrapExact(Error);
    }

    comptime {
        err_name.assertNoRawErrors(RdmaSync);
    }

    pub const max_stage_slots: usize = 16;
    /// Maximum payload size (bytes) eligible for the single-TG fused `sushi_rdma_stage_signal`
    /// kernel. Strictly capped at 16 KiB so larger payloads (`c=4`/`c=8` decode/verify and prefill)
    /// always retain multi-TG DRAM parallelism via `sushi_rdma_stage_copy_v4`.
    pub const stage_signal_max_bytes: usize = 16 * 1024;
    pub const stage_signal_max_tg: usize = 512;
    pub const stage_copy_v4_tg: usize = 128;
    pub const stage_copy_v4_max_tgs: usize = 256;

    pub const StageMode = enum {
        fused_signal,
        copy_v4,
        legacy,
    };

    pub const StageSlice = struct {
        slot: usize,
        offset: usize,
        ptr: [*]const u8,
    };

    pub const StagePlan = struct {
        mode: StageMode,
        slice: StageSlice,
        nbytes: u32,
        nvecs: u32,
        grid: metal.Size,
        group: metal.Size,
    };

    pub fn stageSlice(self: RdmaSync, src: *const Tensor, seq: RdmaSeq) ?StageSlice {
        const ptr = self.stage_ptr orelse return null;
        if (self.stage_buf == null or self.stage_copy == null) return null;
        const slots = @min(@as(usize, self.stage_slots), max_stage_slots);
        if (slots == 0 or self.stage_slot_bytes == 0) return null;
        const nb = src.nbytes();
        if (nb == 0 or nb > self.stage_slot_bytes or nb > std.math.maxInt(u32)) return null;
        if (!src.rowContiguous()) return null;
        if (((@intFromPtr(ptr) | self.stage_slot_bytes) & 3) != 0) return null;
        if (((src.store.at + src.offset) & 3) != 0) return null;
        const slot: usize = @intCast(seq.raw() % slots);
        const off = slot * self.stage_slot_bytes;
        return .{ .slot = slot, .offset = off, .ptr = ptr + off };
    }

    pub fn stagePlan(self: RdmaSync, src: *const Tensor, seq: RdmaSeq) ?StagePlan {
        const st = self.stageSlice(src, seq) orelse return null;
        const nb_usize = src.nbytes();
        const nb: u32 = @intCast(nb_usize);
        const aligned16 = (nb_usize & 15) == 0 and
            ((src.store.at + src.offset) & 15) == 0 and
            ((@intFromPtr(st.ptr) | st.offset) & 15) == 0;
        if (aligned16) {
            const nvecs: u32 = nb >> 4;
            if (nb_usize <= stage_signal_max_bytes) {
                if (self.stage_signal) |pipe| {
                    const max_tg = @max(@as(usize, 1), @min(stage_signal_max_tg, pipe.max_threads));
                    const aligned_vecs: usize = ((@as(usize, nvecs) + 31) / 32) * 32;
                    const tg = @max(@as(usize, 1), @min(aligned_vecs, max_tg));
                    return .{
                        .mode = .fused_signal,
                        .slice = st,
                        .nbytes = nb,
                        .nvecs = nvecs,
                        .grid = .{ .x = 1 },
                        .group = .{ .x = tg },
                    };
                }
            }
            if (self.stage_copy_v4) |pipe| {
                const max_tg = @max(@as(usize, 1), @min(stage_copy_v4_tg, pipe.max_threads));
                const aligned_vecs: usize = ((@as(usize, nvecs) + 31) / 32) * 32;
                const tg = @max(@as(usize, 1), @min(aligned_vecs, max_tg));
                const num_tgs = @max(@as(usize, 1), @min((@as(usize, nvecs) + tg - 1) / tg, stage_copy_v4_max_tgs));
                return .{
                    .mode = .copy_v4,
                    .slice = st,
                    .nbytes = nb,
                    .nvecs = nvecs,
                    .grid = .{ .x = num_tgs },
                    .group = .{ .x = tg },
                };
            }
        }
        const threads: usize = @as(usize, nb >> 2) + @intFromBool((nb & 3) != 0);
        const max_tg = @max(@as(usize, 1), @min(@as(usize, 256), self.stage_copy.?.max_threads));
        return .{
            .mode = .legacy,
            .slice = st,
            .nbytes = nb,
            .nvecs = 0,
            .grid = .{ .x = threads },
            .group = .{ .x = @min(threads, max_tg) },
        };
    }

    pub fn epochBase(self: RdmaSync) RdmaSeq {
        return if (self.fence_epoch_base) |ptr| RdmaSeq.from(ptr.load(.acquire)) else .none;
    }

    pub fn fenceToken(self: RdmaSync, seq: u64) u32 {
        return @truncate(seq -| self.epochBase().raw());
    }

    pub fn fenceTokenSeq(self: RdmaSync, seq: RdmaSeq) u32 {
        return self.fenceToken(seq.raw());
    }
};

/// Abort/poison and suspension-drain hooks for external GPU<->CPU `MTLSharedEvent`
/// synchronizers (e.g. `KvOffload`), mirroring `RdmaSync.discard_fn`.
pub const ExternalEventAbort = struct {
    /// Invoked by `discardOpenPass` and failed-pass `waitUpto` error recovery so the CPU
    /// offload engine marks poisoned, advances `ev_cpu_ready` past all encoded waits
    /// (preventing Metal's 5-10s watchdog hang), and wakes any blocked listener thread.
    abort_fn: *const fn (ctx: *anyopaque, reason_seq: u64) void,
    /// Re-arm poisoned events only after the old queue has drained.
    reset_fn: ?*const fn (?*anyopaque) void = null,
    /// Optional predicate returning true while the external engine holds active offload
    /// pins or pending GPU<->CPU event handshakes (`canSuspendExecution` / `suspendExecution`).
    inflight_fn: ?*const fn (ctx: *anyopaque) bool = null,
    /// Optional drain callback invoked by `suspendExecution` after GPU sync to release
    /// idle offload pins before switching hosted models.
    drain_fn: ?*const fn (ctx: *anyopaque) void = null,
    ctx: *anyopaque,
};

pub const RdmaState = struct {
    /// Zero-host-drain RDMA overlap watermarks.
    gpu_waited_rdma: RdmaSeq = .none,
    pass_start_gpu_waited_rdma: RdmaSeq = .none,
    rdma_seq_submitted: RdmaSeq = .none,
    pass_wait_rdma: RdmaSeq = .none,
    pass_rdma_ops: u32 = 0,
    rdma_pending_src_seq: PassSeq = .none,
    rdma_pending_src_rdma_seq: RdmaSeq = .none,
    stage_slot_seq: [RdmaSync.max_stage_slots]RdmaSeq = @splat(.none),

    pub fn reset(self: *RdmaState) void {
        self.* = .{};
    }

    pub fn hasPendingRdma(self: *const RdmaState) bool {
        if (self.pass_wait_rdma.gt(self.gpu_waited_rdma)) return true;
        if (self.pass_rdma_ops > 0) return true;
        if (self.rdma_seq_submitted.isSome()) return true;
        if (self.rdma_pending_src_rdma_seq.isSome()) return true;
        for (self.stage_slot_seq) |s| {
            if (s.isSome()) return true;
        }
        return false;
    }

    pub fn doneCached(cfg: ?RdmaSync) u64 {
        const rs = cfg orelse return std.math.maxInt(u64);
        if (rs.rdma_done_seq) |seq_ptr| return seq_ptr.load(.acquire);
        return @as(u64, rs.rdma_done_ptr.load(.acquire));
    }

    pub fn doneCachedSeq(cfg: ?RdmaSync) RdmaSeq {
        return RdmaSeq.from(doneCached(cfg));
    }

    pub fn flushWait(self: *RdmaState, open_pass: *metal.Pass, cfg: ?RdmaSync) bool {
        var waited_rdma = false;
        if (self.pass_wait_rdma.gt(self.gpu_waited_rdma)) {
            if (cfg) |rs| {
                // Sequences at or below `epochBase()` finished before the quiesced epoch rollover,
                // so their writes are already visible on GPU without encoding a stale fence_wait.
                if (self.pass_wait_rdma.gt(rs.epochBase())) {
                    open_pass.ensureEncoder();
                    const saved_rec = open_pass.rec;
                    open_pass.rec = null;
                    open_pass.pipeline(rs.fence_wait);
                    open_pass.buffer(rs.rdma_done_buf, 0, 0);
                    open_pass.constant(rs.fenceTokenSeq(self.pass_wait_rdma), 1);
                    open_pass.dispatch(.{ .x = 1 }, .{ .x = 1 });
                    open_pass.memoryBarrier();
                    open_pass.rec = saved_rec;
                    noteTestEvent(.fence_wait);
                    waited_rdma = true;
                }
            }
            self.gpu_waited_rdma = self.pass_wait_rdma;
            if (self.gpu_waited_rdma.ge(self.rdma_pending_src_rdma_seq)) self.rdma_pending_src_rdma_seq = .none;
        }
        self.pass_wait_rdma = .none;
        return waited_rdma;
    }

    pub fn encodeSignal(
        open_pass: *metal.Pass,
        cfg: ?RdmaSync,
        use_input_coherent: bool,
        rdma_src: ?*const Tensor,
        rdma_sig: RdmaSeq,
        need_barrier: bool,
    ) void {
        const rs = cfg orelse return;
        if (rdma_sig.isNone()) return;
        open_pass.ensureEncoder();
        if (need_barrier) open_pass.memoryBarrier();
        if (rdma_src) |src| {
            if (rs.stagePlan(src, rdma_sig)) |stage| {
                switch (stage.mode) {
                    .fused_signal => {
                        open_pass.pipeline(rs.stage_signal.?);
                        open_pass.buffer(src.store.buffer, src.store.at + src.offset, 0);
                        open_pass.buffer(rs.stage_buf.?, stage.slice.offset, 1);
                        open_pass.buffer(rs.gpu_done_buf, 0, 2);
                        open_pass.constant([2]u32{ stage.nvecs, rs.fenceTokenSeq(rdma_sig) }, 3);
                        open_pass.dispatchGroups(stage.grid, stage.group);
                        return;
                    },
                    .copy_v4 => {
                        open_pass.pipeline(rs.stage_copy_v4.?);
                        open_pass.buffer(src.store.buffer, src.store.at + src.offset, 0);
                        open_pass.buffer(rs.stage_buf.?, stage.slice.offset, 1);
                        open_pass.constant(stage.nvecs, 2);
                        open_pass.dispatchGroups(stage.grid, stage.group);
                        open_pass.memoryBarrier();
                    },
                    .legacy => {
                        open_pass.pipeline(rs.stage_copy.?);
                        open_pass.buffer(src.store.buffer, src.store.at + src.offset, 0);
                        open_pass.buffer(rs.stage_buf.?, stage.slice.offset, 1);
                        open_pass.constant(stage.nbytes, 2);
                        open_pass.dispatch(stage.grid, stage.group);
                        open_pass.memoryBarrier();
                    },
                }
            } else if (use_input_coherent) {
                const byte_start = src.store.at + src.offset;
                const word_start = byte_start & ~@as(usize, 3);
                const byte_end = byte_start + src.nbytes();
                const words: u32 = if (byte_end > word_start) @intCast((byte_end - word_start + 3) / 4) else 0;
                if (words > 0) {
                    open_pass.pipeline(rs.input_coherent);
                    open_pass.buffer(src.store.buffer, word_start, 0);
                    open_pass.constant(words, 1);
                    open_pass.dispatch(.{ .x = words }, .{ .x = @min(@as(usize, words), 1024) });
                    open_pass.memoryBarrier();
                }
            } else if (rs.stage_buf != null or rs.stage_copy != null) {
                // Staging was configured but did not execute, and `use_input_coherent` is off:
                // never emit `fence_update` for an unstaged / unflushed source tensor.
                return;
            }
        }
        open_pass.pipeline(rs.fence_update);
        open_pass.buffer(rs.gpu_done_buf, 0, 0);
        open_pass.constant(rs.fenceTokenSeq(rdma_sig), 1);
        open_pass.dispatch(.{ .x = 1 }, .{ .x = 1 });
    }
};

/// The kernels a pass dispatched, by name, and the bytes they bind to read and to write (each store once a dispatch);
/// filled only while the kernel profile is on.
pub const Kernels = struct {
    n: u32 = 0,
    named: u8 = 0,
    names: [8][]const u8 = undefined,
    read: u64 = 0,
    write: u64 = 0,
    /// The return addresses above the op's first dispatch: the code that made it.
    site: [site_frames]usize = undefined,
    site_n: u8 = 0,

    pub fn add(k: *Kernels, name: []const u8) void {
        if (k.named < k.names.len) {
            k.names[k.named] = name;
            k.named += 1;
        }
        k.n += 1;
    }
};

pub const KernelStat = struct {
    name: []const u8,
    dispatches: u64,
    total_ns: u64,
    max_ns: u64,
    read_bytes: u64 = 0,
    write_bytes: u64 = 0,
    site: [site_frames]usize = undefined,
    site_n: u8 = 0,
};

/// A submitted pass: its command buffer, the fence it reaches when it has run, and its number.
pub const Flying = struct {
    cmd: metal.Committed,
    fence: metal.Fence,
    seq: PassSeq,
    phase: u8 = 0,
    pass_phase: timeline.PassPhase = .{},
    kernels: Kernels = .{},
};

pub const Finished = struct {
    cmd: metal.Committed,
    phase: u8,
    pass_phase: timeline.PassPhase = .{},
    kernels: Kernels,
};

pub fn nowNs() u64 {
    var t: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &t);
    return @as(u64, @intCast(t.sec)) * std.time.ns_per_s + @as(u64, @intCast(t.nsec));
}

/// The mark of an arena store's last dispatches: the next tenant of its bytes goes above them.
pub fn markOf(store: *const Store) u64 {
    return (store.level_seq.raw() << 32) | store.level_hi;
}

pub fn noteArenaLevel(store: *Store, seq: PassSeq, lev: u32) void {
    if (store.level_seq == seq) {
        store.level_hi = @max(store.level_hi, lev);
    } else {
        store.level_seq = seq;
        store.level_hi = lev;
    }
}

// ── Kernel profile & double-dispatch switch ──

pub const KernelProfiler = struct {
    kernel_prof_env: ?bool = null,
    double_env: ?[]const u8 = null,
    /// Pipeline handle to the name it was made by.
    pipeline_names: std.AutoHashMapUnmanaged(usize, []const u8) = .empty,
    profile: std.StringHashMapUnmanaged(KernelStat) = .empty,
    profile_view: std.ArrayList(KernelStat) = .empty,

    /// With the profile on, every op's pass is handed over on its own when the next op's begins, without a wait, so
    /// the GPU stays fed and the time from the end of the buffer before to the end of the op's is the op's. Timing
    /// changes; values do not.
    pub fn kernelProfOn(self: *KernelProfiler, hook: ?bool) bool {
        return hook orelse io_util.diagEnvOnCached(&self.kernel_prof_env, "SUSHI_ENGINE_KERNEL_PROF");
    }

    pub fn pipelineName(self: *const KernelProfiler, raw: metal.id) []const u8 {
        return self.pipeline_names.get(@intFromPtr(raw)) orelse "(unnamed)";
    }

    pub fn nameOf(self: *KernelProfiler, name: []const u8, pipeline: metal.Pipeline) void {
        if (gpa.dupe(u8, name)) |owned|
            self.pipeline_names.put(gpa, @intFromPtr(pipeline.raw), owned) catch gpa.free(owned)
        else |_| {}
    }

    /// One entry per distinct name and site; a pass of several dispatches is one entry named by all of them, joined by " + ".
    pub fn noteKernels(self: *KernelProfiler, k: Kernels, ns: u64) void {
        var buf: [1024 + 1 + 8]u8 = undefined;
        var len: usize = 0;
        for (k.names[0..k.named], 0..) |name, i| {
            const sep = if (i > 0) " + " else "";
            if (len + sep.len + name.len > 1024) break;
            @memcpy(buf[len..][0..sep.len], sep);
            len += sep.len;
            @memcpy(buf[len..][0..name.len], name);
            len += name.len;
        }
        const name_len = len;
        buf[len] = key_sep;
        len += 1;
        const site_hash = std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(k.site[0..k.site_n]));
        @memcpy(buf[len..][0..8], std.mem.asBytes(&site_hash));
        len += 8;
        const key = buf[0..len];
        if (self.profile.getPtr(key)) |e| {
            e.dispatches += k.n;
            e.total_ns += ns;
            e.max_ns = @max(e.max_ns, ns);
            e.read_bytes += k.read;
            e.write_bytes += k.write;
            return;
        }
        const owned = gpa.dupe(u8, key) catch return;
        self.profile.put(gpa, owned, .{
            .name = owned[0..name_len],
            .dispatches = k.n,
            .total_ns = ns,
            .max_ns = ns,
            .read_bytes = k.read,
            .write_bytes = k.write,
            .site = k.site,
            .site_n = k.site_n,
        }) catch gpa.free(owned);
    }

    pub fn sortedView(self: *KernelProfiler) []const KernelStat {
        self.profile_view.clearRetainingCapacity();
        var it = self.profile.valueIterator();
        while (it.next()) |e| self.profile_view.append(gpa, e.*) catch break;
        std.mem.sortUnstable(KernelStat, self.profile_view.items, {}, struct {
            fn longer(_: void, a: KernelStat, b: KernelStat) bool {
                if (a.total_ns != b.total_ns) return a.total_ns > b.total_ns;
                return std.mem.lessThan(u8, a.name, b.name);
            }
        }.longer);
        return self.profile_view.items;
    }

    pub fn reset(self: *KernelProfiler) void {
        var it = self.profile.keyIterator();
        while (it.next()) |k| gpa.free(k.*);
        self.profile.clearRetainingCapacity();
    }

    /// Kernels a profile lists by name before it sums the rest as one line: every kernel where the switch reads `all`.
    pub fn profileTop(raw: ?[*:0]const u8) usize {
        const v = raw orelse return 40;
        return if (std.mem.eql(u8, std.mem.span(v), "all")) std.math.maxInt(usize) else 40;
    }

    /// The executable's own address of a return address (the load's slide taken off), which `atos -i -o <binary>` reads
    /// back to its function, inlined callers and lines.
    pub fn fileAddress(addr: usize) usize {
        return if (comptime builtin.os.tag.isDarwin()) addr -% std.c._dyld_get_image_vmaddr_slide(0) else addr;
    }

    /// Debug lines for the profile, `per` forwards to the totals; nothing while the switch is off.
    pub fn logProfile(self: *KernelProfiler, hook: ?bool, rows: []const KernelStat, per: f64) void {
        if (!self.kernelProfOn(hook)) return;
        const top = profileTop(std.c.getenv("SUSHI_ENGINE_KERNEL_PROF"));
        var other: KernelStat = .{ .name = "", .dispatches = 0, .total_ns = 0, .max_ns = 0 };
        var more: usize = 0;
        for (rows, 0..) |k, i| {
            if (i >= top) {
                other.dispatches += k.dispatches;
                other.total_ns += k.total_ns;
                other.read_bytes += k.read_bytes;
                other.write_bytes += k.write_bytes;
                more += 1;
                continue;
            }
            logKernelLine(k.name, k, per);
        }
        if (more > 0) {
            var buf: [48]u8 = undefined;
            logKernelLine(std.fmt.bufPrint(&buf, "(other, {d} kernels)", .{more}) catch "(other)", other, per);
        }
    }

    fn logKernelLine(name: []const u8, k: KernelStat, per: f64) void {
        const n: f64 = @floatFromInt(k.dispatches);
        const ns: f64 = @floatFromInt(k.total_ns);
        const r: f64 = @floatFromInt(k.read_bytes);
        const w: f64 = @floatFromInt(k.write_bytes);
        var site: [site_frames * 19]u8 = undefined;
        var sw = std.Io.Writer.fixed(&site);
        for (k.site[0..k.site_n]) |addr| sw.print(" 0x{x}", .{fileAddress(addr)}) catch break;
        log.debug("[engine-prof] {s}: {d:.1} dispatches, {d:.3} ms total, {d:.2} us each, reads {d:.0} B, writes {d:.0} B a forward; at{s}\n", .{ name, n / per, ns / 1e6 / per, ns / 1e3 / @max(n, 1), r / per, w / per, sw.buffered() });
    }

    /// The double switch's text: unset, empty, `0` or `off` is off; otherwise a piece of a pipeline name. A bare number
    /// is refused, since it would match every name holding that digit rather than switch the doubling on or off.
    pub fn doubleSwitch(raw: ?[*:0]const u8) error{EnvUnparsed}!?[]const u8 {
        const v = std.mem.span(raw orelse return null);
        if (v.len == 0 or std.mem.eql(u8, v, "0") or std.mem.eql(u8, v, "off")) return null;
        var digits = true;
        for (v) |c| {
            if (!std.ascii.isAlphanumeric(c) and c != '_') return error.EnvUnparsed;
            digits = digits and std.ascii.isDigit(c);
        }
        return if (digits) error.EnvUnparsed else v;
    }

    pub fn initDoubleEnv(self: *KernelProfiler) error{EnvUnparsed}!void {
        self.double_env = doubleSwitch(std.c.getenv("SUSHI_ENGINE_KERNEL_DOUBLE")) catch |e| {
            std.log.err("SUSHI_ENGINE_KERNEL_DOUBLE takes text from a kernel's pipeline name (letters, digits, _; not a number), or 0 or off", .{});
            return e;
        };
    }

    /// Whether the dispatch just encoded runs again behind a barrier: its pipeline name holds the switch's text. A
    /// forward then pays that kernel twice, so the forward meter's difference is what the kernel costs inside the forward,
    /// overlap and all. Its outputs are written twice from the same inputs; a kernel that reads what it writes is off.
    pub fn kernelDoubled(self: *const KernelProfiler, hook: ?[]const u8, stats: *Stats) bool {
        const sub = hook orelse self.double_env orelse return false;
        if (std.mem.indexOf(u8, self.pipelineName(metal.bound_pipeline), sub) == null) return false;
        stats.doubled += 1;
        return true;
    }
};

// ── Late pipeline tracker (test builds) ──

/// Tests: a pipeline made after the seal fails the test that made it, by name (`route.leftByTest`), unless the test
/// said it means to make one (`allowLate`, with why) or a live load skipped its warm (`warm_skipped`), so its
/// requests make every pipeline. A served miss is a stall in a request; production warns.
/// Guarded by `mu` (pthread mutex: no `Io` needed) because server tests touch these across inference and test
/// threads.
pub const LateUnallowed = struct {
    count: u64,
    first_buf: [96]u8,
    first_len: usize,

    pub fn first(self: *const LateUnallowed) []const u8 {
        return self.first_buf[0..self.first_len];
    }
};

pub const LateNamesSnapshot = struct {
    buf: [16384]u8,
    len: usize,

    pub fn slice(self: *const LateNamesSnapshot) []const u8 {
        return self.buf[0..self.len];
    }

    pub fn format(self: LateNamesSnapshot, w: *std.Io.Writer) std.Io.Writer.Error!void {
        try w.writeAll(self.buf[0..self.len]);
    }
};

pub const LateTracker = struct {
    mu: std.c.pthread_mutex_t = .{},
    allowed: ?[]const u8 = null,
    /// The live loads of a test that sealed with no warm (`ModelConfig.test_skip_warm`), each until it unloads.
    warm_skipped: usize = 0,
    unallowed: u64 = 0,
    first_buf: [96]u8 = undefined,
    first_len: usize = 0,
    names_buf: [16384]u8 = undefined,
    names_len: usize = 0,

    pub fn allowLate(self: *LateTracker, why: []const u8) void {
        if (comptime !build_options.test_seams) return;
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        self.allowed = why;
    }

    pub fn warmSkipped(self: *LateTracker) void {
        if (comptime !build_options.test_seams) return;
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        self.warm_skipped += 1;
    }

    pub fn warmSkippedEnd(self: *LateTracker) void {
        if (comptime !build_options.test_seams) return;
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        std.debug.assert(self.warm_skipped > 0);
        self.warm_skipped -= 1;
    }

    pub fn warmSkippedLoads(self: *LateTracker) usize {
        if (comptime !build_options.test_seams) return 0;
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        return self.warm_skipped;
    }

    pub fn takeLeakedWarmSkipped(self: *LateTracker, kept: usize) usize {
        if (comptime !build_options.test_seams) return 0;
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        if (self.warm_skipped <= kept) return 0;
        const leaked = self.warm_skipped - kept;
        self.warm_skipped = kept;
        return leaked;
    }

    pub fn setWarmSkippedForTest(self: *LateTracker, n: usize) void {
        if (comptime !build_options.test_seams) return;
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        self.warm_skipped = n;
    }

    pub fn noteLate(self: *LateTracker, name: []const u8) void {
        if (comptime !build_options.test_seams) return;
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        self.addNameLocked(name);
        if (self.allowed != null or self.warm_skipped > 0) return;
        if (self.unallowed == 0) {
            self.first_len = @min(name.len, self.first_buf.len);
            @memcpy(self.first_buf[0..self.first_len], name[0..self.first_len]);
        }
        self.unallowed += 1;
    }

    pub fn takeLateUnallowed(self: *LateTracker) ?LateUnallowed {
        if (comptime !build_options.test_seams) return null;
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        defer self.unallowed = 0;
        defer self.allowed = null;
        if (self.unallowed == 0) return null;
        var out: LateUnallowed = .{ .count = self.unallowed, .first_buf = undefined, .first_len = self.first_len };
        @memcpy(out.first_buf[0..self.first_len], self.first_buf[0..self.first_len]);
        return out;
    }

    fn addNameLocked(self: *LateTracker, name: []const u8) void {
        const line = name[0..@min(name.len, 120)];
        if (self.names_len + line.len + 1 > self.names_buf.len) return;
        @memcpy(self.names_buf[self.names_len..][0..line.len], line);
        self.names_buf[self.names_len + line.len] = '\n';
        self.names_len += line.len + 1;
    }

    pub fn copyNames(self: *LateTracker, out: []u8) []const u8 {
        if (comptime !build_options.test_seams) return "";
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        const n = @min(self.names_len, out.len);
        @memcpy(out[0..n], self.names_buf[0..n]);
        return out[0..n];
    }

    pub fn snapshotNames(self: *LateTracker) LateNamesSnapshot {
        var out: LateNamesSnapshot = .{ .buf = undefined, .len = 0 };
        out.len = self.copyNames(&out.buf).len;
        return out;
    }

    pub fn clearNames(self: *LateTracker) void {
        if (comptime !build_options.test_seams) return;
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        self.names_len = 0;
    }
};

// ── Pass Scheduler ──

/// Explicit execution environment passed into pass commit/wait/sync operations so `pass.zig` stays global-free.
pub const ExecEnv = struct {
    dev: *const metal.Device,
    stats: *Stats,
    narrow_mode: bool,
    pass_bounds: PassBounds,
    phase: u8,
    pass_phase: timeline.PassPhase = .{},
    rdma_cfg: ?RdmaSync,
    use_input_coherent: bool,
    rdma_cb_stride: u32,
    refused_fill: *RefusedFill,
    counters: ?*const Tensor,
    profiler: *KernelProfiler,
    retired: *std.ArrayList(*Store),
    mapped_counters: *storage.MappedCounters,
    release_tail_borrow_fn: ?*const fn (*storage.ArenaHandle) void = null,
    kv_offload_active: bool = false,
    ext_abort: ?ExternalEventAbort = null,
};

pub const TestPassEvent = enum { wait_fence, fence_wait, replay, encode_signal, update_fence };
pub var test_pass_events: if (build_options.test_seams) ?*std.ArrayList(TestPassEvent) else void = if (build_options.test_seams) null else {};

fn noteTestEvent(ev: TestPassEvent) void {
    if (comptime build_options.test_seams) if (test_pass_events) |events| events.append(std.heap.c_allocator, ev) catch {};
}

/// Small per-dispatch set of distinct `*Store` pointers backed by a fixed inline buffer
/// (`inline_cap = 16`) with automatic dynamic overflow only when a dispatch binds `> 16`
/// distinct stores. `clearRetainingCapacity()` resets in O(1) without touching heap metadata,
/// and subsequent dispatches return directly to the inline L1 fast path.
pub const InlineStoreSet = struct {
    pub const inline_cap = 16;
    pub const empty: InlineStoreSet = .{};

    spill: std.ArrayList(*Store) = .empty,
    inline_len: u8 = 0,
    inline_buf: [inline_cap]*Store = undefined,

    pub inline fn count(self: *const InlineStoreSet) usize {
        return self.inline_len + self.spill.items.len;
    }

    pub inline fn slice(self: *const InlineStoreSet) []const *Store {
        if (self.spill.items.len == 0) {
            @branchHint(.likely);
            return self.inline_buf[0..self.inline_len];
        }
        return self.spill.items;
    }

    pub fn contains(self: *const InlineStoreSet, store: *Store) bool {
        return sliceContains(self.slice(), store);
    }

    /// Inserts `store` if not already present; returns `true` if newly inserted, `false` if duplicate.
    pub fn add(self: *InlineStoreSet, allocator: std.mem.Allocator, store: *Store) std.mem.Allocator.Error!bool {
        if (self.spill.items.len == 0) {
            @branchHint(.likely);
            if (sliceContains(self.inline_buf[0..self.inline_len], store)) return false;
            if (self.inline_len < inline_cap) {
                @branchHint(.likely);
                self.inline_buf[self.inline_len] = store;
                self.inline_len += 1;
                return true;
            }
            try self.spill.ensureTotalCapacity(allocator, inline_cap + 1);
            self.spill.appendSliceAssumeCapacity(self.inline_buf[0..inline_cap]);
            self.spill.appendAssumeCapacity(store);
            self.inline_len = 0;
            return true;
        }
        if (sliceContains(self.spill.items, store)) return false;
        try self.spill.append(allocator, store);
        return true;
    }

    /// HashMap-compatible insertion used by external tests (e.g. `core_test.zig`).
    pub fn put(self: *InlineStoreSet, allocator: std.mem.Allocator, store: *Store, _: void) std.mem.Allocator.Error!void {
        _ = try self.add(allocator, store);
    }

    /// HashMap-compatible removal used by external tests (e.g. `core_test.zig`).
    pub fn remove(self: *InlineStoreSet, store: *Store) bool {
        if (self.spill.items.len == 0) {
            for (self.inline_buf[0..self.inline_len], 0..) |existing, i| {
                if (existing == store) {
                    self.inline_len -= 1;
                    self.inline_buf[i] = self.inline_buf[self.inline_len];
                    return true;
                }
            }
            return false;
        }
        for (self.spill.items, 0..) |existing, i| {
            if (existing == store) {
                _ = self.spill.swapRemove(i);
                return true;
            }
        }
        return false;
    }

    pub inline fn clearRetainingCapacity(self: *InlineStoreSet) void {
        self.inline_len = 0;
        self.spill.items.len = 0;
    }

    pub fn deinit(self: *InlineStoreSet, allocator: std.mem.Allocator) void {
        self.spill.deinit(allocator);
        self.inline_len = 0;
    }
};

inline fn sliceContains(stores: []const *Store, store: *Store) bool {
    for (stores) |existing| {
        if (existing == store) return true;
    }
    return false;
}

/// Stores a dispatch's bound and written sets settle for O(1) membership: at most four stores across both lists scan
/// that list (no stack, the common case), and more than four open-address the two sets on the stack. Either way the
/// bound-and-written overlap costs O(I + O) instead of the O(I*O) of a `sliceContains` scan per store.
const DispatchSets = struct {
    /// Slots a stack set holds: a dispatch binding more stores than this is rare, and its set scans instead.
    const cap = 64;

    /// Stores at most this many across both lists settle by scanning that list: no stack set is opened.
    const small = 4;

    const Set = struct {
        /// Occupied slots, so a probe never reads an unset one and the fast path writes no slot at all.
        used: u64 = 0,
        slots: [cap]*Store = undefined,
        /// More stores than slots: membership scans the list the set was built from.
        overflow: bool = false,

        inline fn home(store: *Store) usize {
            return (@intFromPtr(store) >> 4) & (cap - 1);
        }

        fn add(self: *Set, store: *Store) void {
            if (self.overflow) return;
            var i = home(store);
            var probes: usize = 0;
            while (probes < cap) : (probes += 1) {
                const bit = @as(u64, 1) << @intCast(i);
                if (self.used & bit == 0) {
                    self.used |= bit;
                    self.slots[i] = store;
                    return;
                }
                if (self.slots[i] == store) return;
                i = (i + 1) & (cap - 1);
            }
            self.overflow = true;
        }

        inline fn contains(self: *const Set, store: *Store, stores: []const *Store) bool {
            if (self.overflow) return sliceContains(stores, store);
            var i = home(store);
            var probes: usize = 0;
            while (probes < cap) : (probes += 1) {
                const bit = @as(u64, 1) << @intCast(i);
                if (self.used & bit == 0) return false;
                if (self.slots[i] == store) return true;
                i = (i + 1) & (cap - 1);
            }
            return false;
        }
    };

    scan: bool = true,
    in_set: Set = .{},
    out_set: Set = .{},

    fn init(self: *DispatchSets, in_stores: []const *Store, out_stores: []const *Store) void {
        if (in_stores.len + out_stores.len <= small) {
            @branchHint(.likely);
            return;
        }
        self.scan = false;
        for (in_stores) |store| self.in_set.add(store);
        for (out_stores) |store| self.out_set.add(store);
    }

    /// Whether the dispatch also binds `store` (one of its written stores).
    inline fn inSet(self: *const DispatchSets, store: *Store, in_stores: []const *Store) bool {
        if (self.scan) return sliceContains(in_stores, store);
        return self.in_set.contains(store, in_stores);
    }

    /// Whether the dispatch also writes `store` (one of its bound stores).
    inline fn outSet(self: *DispatchSets, store: *Store, out_stores: []const *Store) bool {
        if (self.scan) return sliceContains(out_stores, store);
        return self.out_set.contains(store, out_stores);
    }
};

pub const PassFlags = packed struct(u8) {
    dry_on: bool = false,
    kernel_prof_on: bool = false,
    recording_on: bool = false,
    doubling_on: bool = false,
    rep_on: bool = false,
    _pad: u3 = 0,
};

pub const Scheduler = struct {
    const RetiringFence = struct {
        fence: metal.Fence,
        ready_after: PassSeq,
    };
    const max_pooled_fences = 256;
    const max_retiring_fences = 512;

    pass: ?metal.Pass = null,
    /// Pass-scoped flags latched once per `core.pass()` so hot `bind`/`dispatch` calls avoid re-reading globals.
    pass_flags: PassFlags = .{},
    repeat_n: u32 = 1,

    /// True only when an RDMA transport is configured (or RDMA fences were recorded), skipping per-bind RDMA checks on single-node.
    rdma_active: bool = false,
    /// True while `commitPassWithSignal` holds an uncommitted `open` pass off `self.pass`.
    committing_open: bool = false,
    /// Submitted and not yet waited on, oldest first.
    flying: std.ArrayList(Flying) = .empty,
    /// The pass being encoded; a submit moves it on.
    seq: PassSeq = PassSeq.from(1),
    /// Every pass up to this one has run.
    done: PassSeq = .none,
    /// Upper bound on `done` while a timed-out Metal 4 pass may still be executing on the GPU (`null` when clear).
    /// Prevents `drainRetired` and `Pool.evictFor` from freeing buffers bound by an in-flight timed-out pass until
    /// `!metal.hasInFlightTimeout()`.
    timeout_done_cap: ?PassSeq = null,
    /// The stores the dispatch being encoded reads and writes, which give its level (`dispatchLevel`).
    next_in: InlineStoreSet = .empty,
    next_out: InlineStoreSet = .empty,
    /// Every distinct store the open pass reads or writes (deduplicated in O(1) via `store.bind_seq == self.seq`),
    /// and those it writes. No buffer of ours is hazard-tracked, so a pass waits for the fence of each earlier
    /// pass, not yet run, that wrote a store it binds (MLX's rule).
    pass_binds: std.ArrayList(*Store) = .empty,
    pass_writes: Stores = .empty,
    /// The byte ranges the open pass binds of mappings the engine wraps: a slab's views share its one store, and a
    /// host fill of one part of it must not refuse a pass that reads another (`refuseFillingReads`).
    pass_mapped: std.ArrayList(Range) = .empty,
    writers: std.AutoHashMapUnmanaged(*Store, Flying) = .empty,
    /// Dispatches in the open pass, and how many an early hand-over waits for (`openPass`).
    pass_dispatches: u32 = 0,
    kick_after: u32 = kick_first,
    /// Pool bytes freed while the open pass still binds them (`pass_freed_cap`).
    pass_freed: u64 = 0,
    /// A pass was handed over early since the host last waited: the ones after it follow without the GPU being idle.
    burst: bool = false,
    /// When the GPU ended the last command buffer whose times were read; 0 after one that had none.
    gpu_last_end: f64 = 0,
    /// `Stats.gpu_busy_ns` and `gpu_gap_ns` at the last `takeGpuTime`.
    gpu_taken: [2]u64 = .{ 0, 0 },
    /// Command buffers that have run and whose GPU times are still to read, oldest first: Metal sets them a moment
    /// after the event a wait returns on.
    untimed: std.ArrayList(Finished) = .empty,
    pass_kernels: Kernels = .{},
    /// The open pass's dispatches, held until its hand-over encodes them by level (`metal.Recorder`).
    rec: metal.Recorder = .{},
    /// The highest level of a dispatch in the open pass: with its number, the engine's mark (`markNow`).
    pass_level_hi: u32 = 0,
    rdma: RdmaState = .{},
    /// Fences already waited on inside the open pass (across `flushPassForRdma` and `commitPassWithSignal`),
    /// so `waitForFence:` is encoded before `replay()`/`encodeSignal()` without duplicate waits.
    pass_waited_fences: bool = false,
    pass_waited: [16]metal.Fence = undefined,
    pass_waited_n: usize = 0,
    /// Reusable Metal 3 fences ready for immediate checkout (avoids per-CB `[dev newFence]` + release).
    free_fences: [max_pooled_fences]metal.Fence = undefined,
    free_fences_n: usize = 0,
    /// Completed passes' fences that may still be waited on by newer in-flight passes (`ready_after > done`).
    /// Kept alive until `done >= ready_after` so unretained Metal 3 CBs never dangle and fences are never reused early.
    retiring_fences: [max_retiring_fences]RetiringFence = undefined,
    retiring_head: usize = 0,
    retiring_len: usize = 0,
    /// External GPU<->CPU shared-event abort/poison hook (e.g. `KvOffload`).
    ext_abort: ?ExternalEventAbort = null,
    /// True while the open pass carries an external `waitSharedEvent`.
    pass_has_ext_wait: bool = false,
    /// Deduplicated raw `MTLSharedEvent` handles waiting on the open Metal 4 pass (matches `M4Slot.wait_events`).
    pass_wait_events: [metal.m4_max_wait_events]usize = @splat(0),
    pass_wait_event_n: u8 = 0,
    /// Highest pass sequence carrying an external shared-event signal or wait.
    ext_event_seq: PassSeq = .none,
    /// Metal 3 Two-Encoder Same-CB intra-pass fence separating Encoder 1 from Encoder 2.
    pass_mid_fence: ?metal.Fence = null,
    /// When non-zero, `openPass` suppresses auto-kicks so multi-step gated dispatches stay in one CB.
    no_kick_depth: u32 = 0,

    pub fn setExternalEventAbort(self: *Scheduler, cfg: ?ExternalEventAbort) void {
        self.ext_abort = cfg;
    }

    /// True while any GPU pass with an external shared-event signal/wait is open or in flight,
    /// or while the external engine's `inflight_fn` reports active offload pins/waits.
    pub fn hasPendingExternalEvents(self: *const Scheduler, ext_abort_override: ?ExternalEventAbort) bool {
        if (self.pass_has_ext_wait or self.ext_event_seq.gt(self.done)) return true;
        const ea = ext_abort_override orelse self.ext_abort;
        if (ea) |h| {
            if (h.inflight_fn) |f| return f(h.ctx);
        }
        return false;
    }

    /// True if the open Metal 4 pass can record a wait on `ev` (either `ev` is already present
    /// and will deduplicate, or a slot remains below `metal.m4_max_wait_events`).
    pub fn passHasWaitEventRoom(self: *const Scheduler, ev: metal.SharedEvent) bool {
        const raw = @intFromPtr(ev.raw);
        for (self.pass_wait_events[0..self.pass_wait_event_n]) |seen| {
            if (seen == raw) return true;
        }
        return self.pass_wait_event_n < self.pass_wait_events.len;
    }

    fn notePassWaitEvent(self: *Scheduler, ev: metal.SharedEvent) void {
        const raw = @intFromPtr(ev.raw);
        for (self.pass_wait_events[0..self.pass_wait_event_n]) |seen| {
            if (seen == raw) return;
        }
        if (self.pass_wait_event_n < self.pass_wait_events.len) {
            self.pass_wait_events[self.pass_wait_event_n] = raw;
            self.pass_wait_event_n += 1;
        }
    }

    /// Flushes and drains pending passes/RDMA state before replacing or clearing `rdma_cfg`.
    /// Returns true if everything drained cleanly, false if `syncState` failed (in which case
    /// any still-open pass is discarded so no pending RDMA ops/waits are orphaned).
    pub fn drainBeforeRdmaChange(self: *Scheduler, env: ExecEnv) bool {
        if (self.pass == null and self.flying.items.len == 0 and !self.rdma.hasPendingRdma()) return true;
        self.syncState(env) catch {
            if (self.pass) |open| {
                self.pass = null;
                self.discardOpenPassInner(open, env.rdma_cfg, env.ext_abort);
            }
            return false;
        };
        return true;
    }

    fn retireMidFence(self: *Scheduler, fence: metal.Fence) void {
        if (fence.raw == null) return;
        if (self.retiring_len == max_retiring_fences) {
            self.reclaimRetiringFences();
        }
        if (self.retiring_len < max_retiring_fences) {
            const idx = (self.retiring_head + self.retiring_len) % max_retiring_fences;
            self.retiring_fences[idx] = .{ .fence = fence, .ready_after = self.seq };
            self.retiring_len += 1;
        }
    }

    fn acquireFence(self: *Scheduler, dev: *const metal.Device) Error!metal.Fence {
        // Metal 4 uses queue-stage barriers (`barrierAfterQueueStages:`) for inter-CB ordering; no MTLFence needed.
        if (dev.metal4Active()) return .{ .raw = null };
        if (self.free_fences_n > 0) {
            self.free_fences_n -= 1;
            return self.free_fences[self.free_fences_n];
        }
        return dev.fence();
    }

    fn returnFreeFence(self: *Scheduler, fence: metal.Fence) void {
        if (fence.raw == null) return;
        if (self.free_fences_n < max_pooled_fences) {
            self.free_fences[self.free_fences_n] = fence;
            self.free_fences_n += 1;
        } else {
            fence.release();
        }
    }

    fn reclaimRetiringFences(self: *Scheduler) void {
        while (self.retiring_len > 0) {
            const entry = self.retiring_fences[self.retiring_head];
            if (entry.ready_after.gt(self.done)) break;
            self.retiring_head = (self.retiring_head + 1) % max_retiring_fences;
            self.retiring_len -= 1;
            self.returnFreeFence(entry.fence);
        }
    }

    fn retireFence(self: *Scheduler, fence: metal.Fence, still_flying: bool) void {
        if (fence.raw == null) return;
        if (!still_flying and !self.pass_waited_fences) {
            self.returnFreeFence(fence);
            return;
        }
        const ready_after = if (self.pass_waited_fences) self.seq else self.seq.prev();
        if (self.done.ge(ready_after)) {
            self.returnFreeFence(fence);
            return;
        }
        if (self.retiring_len == max_retiring_fences) {
            self.reclaimRetiringFences();
        }
        if (self.retiring_len < max_retiring_fences) {
            const idx = (self.retiring_head + self.retiring_len) % max_retiring_fences;
            self.retiring_fences[idx] = .{ .fence = fence, .ready_after = ready_after };
            self.retiring_len += 1;
        }
        // Unreachable while max_flying_cb (254) < max_retiring_fences (512), but never call
        // `fence.release()` here while an unretained in-flight CB may still wait on `fence`.
    }

    fn clampRetiringOnDiscard(self: *Scheduler) void {
        const prev_seq = self.seq.prevSat();
        var i: usize = 0;
        while (i < self.retiring_len) : (i += 1) {
            const idx = (self.retiring_head + i) % max_retiring_fences;
            if (self.retiring_fences[idx].ready_after.ge(self.seq)) {
                self.retiring_fences[idx].ready_after = prev_seq;
            }
        }
        self.reclaimRetiringFences();
    }

    pub fn releaseFencePool(self: *Scheduler) void {
        if (self.pass_mid_fence) |mf| {
            mf.release();
            self.pass_mid_fence = null;
        }
        for (self.free_fences[0..self.free_fences_n]) |f| f.release();
        self.free_fences_n = 0;
        while (self.retiring_len > 0) {
            const entry = self.retiring_fences[self.retiring_head];
            self.retiring_head = (self.retiring_head + 1) % max_retiring_fences;
            self.retiring_len -= 1;
            entry.fence.release();
        }
    }

    /// The engine's mark: the open pass and the highest level of its dispatches so far; with no pass open, the next pass
    /// at level 0, which orders nothing.
    pub fn markNow(self: *const Scheduler) u64 {
        return (self.seq.raw() << 32) | (if (self.pass != null) self.pass_level_hi else 0);
    }

    /// Whether every pass handed to the GPU has run.
    pub fn gpuIdle(self: *const Scheduler) bool {
        return self.flying.items.len == 0 or self.flying.items[self.flying.items.len - 1].cmd.ended();
    }

    /// Dispatches encoded into the open pass and not yet handed to the GPU.
    pub fn openDispatches(self: *const Scheduler) u32 {
        return if (self.pass != null) self.pass_dispatches else 0;
    }

    /// No pass is open and none is running.
    pub fn idle(self: *const Scheduler) bool {
        return self.pass == null and self.flying.items.len == 0;
    }

    /// True while a Metal compute pass is currently open on the engine queue.
    pub fn hasOpenPass(self: *const Scheduler) bool {
        return self.pass != null;
    }

    /// Whether every pass that binds `t`'s bytes has run.
    pub fn settled(self: *const Scheduler, t: *const Tensor) bool {
        return t.store.seq.le(self.done);
    }

    /// GPU busy and idle-between-passes time, in ns, since the last take: what the forwards between two calls took.
    pub fn takeGpuTime(self: *Scheduler, stats: *const Stats) [2]u64 {
        const now = [2]u64{ stats.gpu_busy_ns, stats.gpu_gap_ns };
        defer self.gpu_taken = now;
        return .{ now[0] - self.gpu_taken[0], now[1] - self.gpu_taken[1] };
    }

    /// The most dispatches one pass held and the most passes in flight at once since the last take; both start again.
    pub const PassHighs = struct { longest: u64, flying: u64 };

    pub fn takePassHighs(stats: *Stats) PassHighs {
        defer {
            stats.longest_pass = 0;
            stats.most_flying = 0;
        }
        return .{ .longest = stats.longest_pass, .flying = stats.most_flying };
    }

    pub fn appendPassMapped(self: *Scheduler, ptr: usize, len: usize) void {
        const range: Range = .{ .ptr = ptr, .len = len };
        const n = self.pass_mapped.items.len;
        if (n == 0 or !std.meta.eql(self.pass_mapped.items[n - 1], range))
            self.pass_mapped.append(gpa, range) catch @panic("engine: out of memory tracking a pass");
    }

    pub fn clearPassBinds(self: *Scheduler) void {
        self.pass_binds.clearRetainingCapacity();
        self.pass_writes.clearRetainingCapacity();
        self.pass_mapped.clearRetainingCapacity();
    }

    pub fn clearHazards(self: *Scheduler) void {
        self.next_in.clearRetainingCapacity();
        self.next_out.clearRetainingCapacity();
    }

    /// Whether the open pass may kick early to keep the GPU fed: always kicks when the GPU is idle (`gpu_idle`),
    /// or during a cold-start burst ramp while fewer than 2 CBs are already flying (`burst and flying_len < 2`).
    /// Once >= 2 CBs are in flight, coalesced multi-layer passes stay intact instead of shattering mid-pass.
    pub fn earlyKickCondition(burst: bool, gpu_idle: bool, flying_len: usize) bool {
        return gpu_idle or (burst and flying_len < 2);
    }

    /// The open pass, begun now if none is. Work encoded while the GPU has none of ours to run is handed over early,
    /// in steps that double, so the GPU starts on a draft or a layer while the host still builds the rest of it.
    pub fn openPass(self: *Scheduler, env: ExecEnv, kernel_prof_on: bool) Error!metal.Pass {
        self.rdma_active = env.rdma_cfg != null;
        if (self.pass) |open| {
            if (self.next_in.count() == 0 and self.next_out.count() == 0 and self.no_kick_depth == 0 and self.rec.gate == null) {
                if (kernel_prof_on and self.pass_dispatches > 0) {
                    self.pass = null;
                    try self.commitPass(open, env);
                } else if (self.pass_dispatches >= self.kick_after and earlyKickCondition(self.burst, self.gpuIdle(), self.flying.items.len)) {
                    self.pass = null;
                    try self.commitPass(open, env);
                    self.kick_after *|= 2;
                    if (!env.narrow_mode) self.kick_after = @min(self.kick_after, wide_max_dispatches);
                    self.burst = true;
                    env.stats.kicks += 1;
                } else if (self.pass_freed >= pass_freed_cap) {
                    // What it freed goes back to the pool once handed over: a later pass may take it.
                    self.pass = null;
                    try self.commitPass(open, env);
                    env.stats.freed_kicks += 1;
                } else if (self.pass_dispatches + self.repeat_n > (if (env.narrow_mode) env.pass_bounds.dispatches else wide_max_dispatches)) {
                    self.pass = null;
                    try self.commitPass(open, env);
                    env.stats.bound_kicks += 1;
                }
            }
        }
        if (self.pass == null) {
            if (self.flying.items.len >= 254) {
                try self.waitFor(self.flying.items[self.flying.items.len - 254].seq, env);
            }
            if (env.dev.unavailable()) {
                if (self.flying.items.len != 0) try self.waitFor(self.seq.prev(), env);
                metal.recoverStalledQueue();
                if (metal.healthFault()) |reason| {
                    metal.setError(reason);
                    return error.MetalCommand;
                }
            }
            self.pass = env.dev.beginConcurrent(&self.rec);
            self.rdma.pass_start_gpu_waited_rdma = self.rdma.gpu_waited_rdma;
        }
        return self.pass.?;
    }

    /// Binds the bytes of `t`, which the dispatch being encoded reads, at `index` of the open pass.
    pub fn bind(
        self: *Scheduler,
        p: metal.Pass,
        t: *const Tensor,
        index: usize,
        dry_on: bool,
        kernel_prof_on: bool,
        arena_tail_range: ?Range,
    ) void {
        const added = self.next_in.add(gpa, t.store) catch @panic("engine: out of memory tracking a pass");
        if (dry_on) return;
        if (added and kernel_prof_on) self.pass_kernels.read += t.reach();
        if (timeline.memGuardDeepEnabled() and timeline.enabled()) {
            @branchHint(.unlikely);
            const inplace = self.next_out.contains(t.store);
            p.noteBindMeta(index, t.reach(), .r, inplace);
        }
        self.bindBuffer(p, t, index, arena_tail_range);
    }

    /// `bind` for bytes the dispatch being encoded writes.
    pub fn bindOut(
        self: *Scheduler,
        p: metal.Pass,
        t: *const Tensor,
        index: usize,
        dry_on: bool,
        kernel_prof_on: bool,
        arena_tail_range: ?Range,
    ) void {
        const added_in = self.next_in.add(gpa, t.store) catch @panic("engine: out of memory tracking a pass");
        if (dry_on) {
            _ = self.next_out.add(gpa, t.store) catch @panic("engine: out of memory tracking a pass");
            return;
        }
        if (timeline.memGuardDeepEnabled() and timeline.enabled()) {
            @branchHint(.unlikely);
            const inplace = !added_in or self.next_out.contains(t.store);
            p.noteBindMeta(index, t.reach(), if (inplace) .rw else .w, inplace);
        }
        self.bindBuffer(p, t, index, arena_tail_range);
        self.bindOutTail(t, kernel_prof_on);
    }

    /// `bindOut` for a write that misses every element the dispatches before it write to `t`: it waits for their reads,
    /// not their writes, and is not a read itself, so writes to disjoint rows of one plane run together. A reader of `t`
    /// after waits for them all.
    pub fn bindOutDisjoint(
        self: *Scheduler,
        p: metal.Pass,
        t: *const Tensor,
        index: usize,
        dry_on: bool,
        kernel_prof_on: bool,
        arena_tail_range: ?Range,
    ) void {
        if (dry_on) {
            _ = self.next_out.add(gpa, t.store) catch @panic("engine: out of memory tracking a pass");
            return;
        }
        if (timeline.memGuardDeepEnabled() and timeline.enabled()) {
            @branchHint(.unlikely);
            const inplace = self.next_in.contains(t.store) or self.next_out.contains(t.store);
            p.noteBindMeta(index, t.reach(), if (inplace) .rw else .w, inplace);
        }
        self.bindBuffer(p, t, index, arena_tail_range);
        self.bindOutTail(t, kernel_prof_on);
    }

    fn bindBuffer(self: *Scheduler, p: metal.Pass, t: *const Tensor, index: usize, arena_tail_range: ?Range) void {
        if (t.store.origin == .dry or t.store.dry_written) @panic("engine: a real dispatch binds a store a dry recording made or wrote: reset the state it ran on");
        if (t.store.escaped) @panic("engine: a dispatch binds an arena store its execution left alive: its bytes are another execution's");
        if (self.rdma_active) {
            @branchHint(.unlikely);
            const written = t.store.rdma.get().write_seq;
            if (written.gt(self.rdma.gpu_waited_rdma)) {
                self.rdma.pass_wait_rdma = self.rdma.pass_wait_rdma.max(written);
            }
        }
        t.store.seq = self.seq;
        if (t.store.bind_seq != self.seq) {
            t.store.bind_seq = self.seq;
            self.pass_binds.append(gpa, t.store) catch @panic("engine: out of memory tracking a pass");
        }
        if (t.store.fillable) {
            self.appendPassMapped(@intFromPtr(t.store.ptr) + t.offset, t.reach());
        } else if (arena_tail_range) |range| {
            self.appendPassMapped(range.ptr, range.len);
        }
        p.buffer(t.store.buffer, t.store.at + t.offset, index);
    }

    fn bindOutTail(self: *Scheduler, t: *const Tensor, kernel_prof_on: bool) void {
        if (self.next_out.add(gpa, t.store) catch @panic("engine: out of memory tracking a pass")) {
            if (kernel_prof_on) self.pass_kernels.write += t.reach();
            self.pass_writes.put(gpa, t.store, {}) catch @panic("engine: out of memory tracking a pass");
        }
    }

    pub fn beforeDispatch(
        self: *Scheduler,
        stats: *Stats,
        dry_on: bool,
        dry_rec: *metal.Recorder,
        counters: ?*const Tensor,
        recording_on: bool,
        recording_gen: u32,
        kernel_prof_on: bool,
        profiler: *const KernelProfiler,
    ) void {
        if (dry_on) {
            self.noteDispatch(recording_gen);
            for (self.next_out.slice()) |store| if (store.origin != .dry and (counters == null or store != counters.?.store)) {
                store.dry_written = true;
            };
            self.next_in.clearRetainingCapacity();
            self.next_out.clearRetainingCapacity();
            dry_rec.clear();
            return;
        }
        const rep = self.effectiveRepeat();
        stats.dispatches += rep;
        self.pass_dispatches += rep;
        if (kernel_prof_on) {
            if (self.pass_kernels.n == 0) {
                const trace = std.debug.captureCurrentStackTrace(.{}, &self.pass_kernels.site);
                self.pass_kernels.site_n = @intCast(trace.return_addresses.len);
            }
            self.pass_kernels.add(profiler.pipelineName(metal.bound_pipeline));
        }
        if (recording_on) self.noteDispatch(recording_gen);
        if (self.rec.gate) |g| {
            if (g.store) |raw_store| {
                const gate_store: *Store = @ptrCast(@alignCast(raw_store));
                gate_store.seq = self.seq;
                if (gate_store.bind_seq != self.seq) {
                    gate_store.bind_seq = self.seq;
                    self.pass_binds.append(gpa, gate_store) catch @panic("engine: out of memory tracking a pass");
                }
                _ = self.next_in.add(gpa, gate_store) catch @panic("engine: out of memory tracking a pass");
            }
        }
        self.rec.next_level = 2 * self.dispatchLevel();
        self.next_in.clearRetainingCapacity();
        self.next_out.clearRetainingCapacity();
    }

    /// Marks stores written by the dispatch just encoded so dry/real readback checks recognize GPU writes.
    fn noteDispatch(self: *const Scheduler, recording_gen: u32) void {
        for (self.next_out.slice()) |store| store.wrote_gen = recording_gen;
    }

    fn levOf(store: *const Store, seq: PassSeq) struct { read: u32, write: u32, whole: u32 } {
        if (store.lev_seq != seq) return .{ .read = 0, .write = 0, .whole = 0 };
        return .{ .read = store.lev_read, .write = store.lev_write, .whole = store.lev_whole };
    }

    fn levSet(store: *Store, seq: PassSeq, lev: u32) void {
        if (store.lev_seq != seq) {
            store.lev_seq = seq;
            store.lev_read = 0;
            store.lev_write = 0;
            store.lev_whole = 0;
        }
        store.lev_read = @max(store.lev_read, lev);
    }

    fn levSetWrite(store: *Store, seq: PassSeq, lev: u32, whole: bool) void {
        if (store.lev_seq != seq) {
            store.lev_seq = seq;
            store.lev_read = 0;
            store.lev_write = 0;
            store.lev_whole = 0;
        }
        store.lev_write = if (whole) lev else @max(store.lev_write, lev);
        if (whole) {
            store.lev_whole = lev;
            store.lev_read = 0;
        }
    }

    /// The level in the open pass of the dispatch whose stores were just bound (`Scheduler.rec`), noted for its stores.
    fn dispatchLevel(self: *Scheduler) u32 {
        return dispatchLevelOf(self, self.next_in.slice(), self.next_out.slice());
    }

    /// The level of a dispatch that binds `in_stores` and writes `out_stores`, noted on both: a store it both binds and
    /// writes goes above that store's own write, any other store it writes above its whole-level, and a store it only
    /// binds above its write level.
    ///
    /// The bound/written overlap comes from `DispatchSets` (a stack set past four stores), never from a
    /// `sliceContains` scan per store, so this costs O(I + O) on a dispatch with many stores.
    fn dispatchLevelOf(self: *Scheduler, in_stores: []const *Store, out_stores: []const *Store) u32 {
        var sets: DispatchSets = .{};
        sets.init(in_stores, out_stores);
        var lev: u32 = 0;
        for (in_stores) |store| lev = @max(lev, levOf(store, self.seq).write);
        for (out_stores) |store| {
            const l = levOf(store, self.seq);
            const after = if (sets.inSet(store, in_stores)) l.write else l.whole;
            lev = @max(lev, @max(after, l.read));
        }
        const first = lev + 1;
        // Two replay sublevels fit per dependency level. Keep every store
        // live through the last copy, including reused arena regions.
        lev = first + self.effectiveRepeat() / 2;
        self.pass_level_hi = @max(self.pass_level_hi, lev);
        for (in_stores) |store| {
            if (sets.outSet(store, out_stores)) continue;
            if (store.origin == .arena) noteArenaLevel(store, self.seq, lev);
            levSet(store, self.seq, lev);
        }
        for (out_stores) |store| {
            if (store.origin == .arena) noteArenaLevel(store, self.seq, lev);
            levSetWrite(store, self.seq, lev, sets.inSet(store, in_stores));
        }
        return first;
    }

    inline fn effectiveRepeat(self: *const Scheduler) u32 {
        return if (self.rec.gate == null) self.repeat_n else 1;
    }

    pub fn setRepeat(self: *Scheduler, n: u32) void {
        self.pass_flags.rep_on = n > 1;
        self.repeat_n = n;
    }

    /// A doubled dispatch runs after its first run and before the next level.
    pub fn doubledLevel(self: *Scheduler) void {
        self.rec.next_level += 1;
    }

    fn resetDiscardedPassBinds(self: *Scheduler) void {
        for (self.pass_binds.items) |store| {
            if (store.seq == self.seq) store.seq = self.seq.prevSat();
            if (store.bind_seq == self.seq) store.bind_seq = .none;
            if (store.lev_seq == self.seq) {
                store.lev_seq = .none;
                store.lev_read = 0;
                store.lev_write = 0;
                store.lev_whole = 0;
            }
            if (store.level_seq == self.seq) {
                store.level_seq = .none;
                store.level_hi = 0;
            }
        }
        self.clearPassBinds();
    }

    pub fn discardOpenPass(self: *Scheduler, open: metal.Pass, rdma_cfg: ?RdmaSync) void {
        self.discardOpenPassInner(open, rdma_cfg, self.ext_abort);
    }

    fn discardOpenPassInner(self: *Scheduler, open: metal.Pass, rdma_cfg: ?RdmaSync, ext_abort: ?ExternalEventAbort) void {
        open.discard();
        self.clearHazards();
        // The pass never runs, so nothing it bound waits for it: left at this pass, a freed buffer could not leave the pool
        // until a later pass ran, and a request whose first buffer needs that room would be refused for good. Also clear
        // intra-pass dependency levels recorded at `self.seq`, since `self.seq` is reused by the next pass.
        self.resetDiscardedPassBinds();
        self.rec.gate = null;
        self.rec.grids = .idle;
        self.no_kick_depth = 0;
        self.pass_kernels = .{};
        self.pass_dispatches = 0;
        self.pass_level_hi = 0;
        self.pass_freed = 0;
        if (self.pass_mid_fence) |mf| {
            self.returnFreeFence(mf);
            self.pass_mid_fence = null;
        }
        self.pass_has_ext_wait = false;
        self.pass_wait_event_n = 0;
        if (self.ext_event_seq.ge(self.seq)) self.ext_event_seq = self.seq.prevSat();

        const ea = ext_abort orelse self.ext_abort;
        // Poison the external CPU offload engine and advance `ev_cpu_ready` past all encoded waits
        // BEFORE draining already-flying passes so no flying CB waiting on `ev_cpu_ready` can hit
        // Metal's 5-10s watchdog hang.
        if (ea) |h| h.abort_fn(h.ctx, self.seq.raw());

        var waited_flying = false;
        if (self.rdma.pass_rdma_ops > 0) {
            if (rdma_cfg) |rs| {
                // Latch RDMA worker cancellation BEFORE advancing `gpu_done_ptr` so jobs belonging
                // to this discarded pass never transmit stale bytes from producers that never ran.
                if (rs.discard_fn) |dfn| dfn(rs.ctx, self.rdma.rdma_seq_submitted.raw());
                if (self.rdma.rdma_seq_submitted.gt(rs.epochBase())) {
                    const tok = rs.fenceTokenSeq(self.rdma.rdma_seq_submitted);
                    // Wait for already-flying passes oldest-first before signaling `gpu_done_ptr` so a
                    // flying `fence_update` cannot overwrite `gpu_done_ptr` backwards and the RDMA worker
                    // never reads a buffer still being written on GPU.
                    var flying_failed = false;
                    for (self.flying.items) |f| {
                        f.cmd.waitDone();
                        if (!flying_failed and f.cmd.failed()) {
                            flying_failed = true;
                            rs.gpu_done_ptr.store(tok, .release);
                            rs.rdma_done_ptr.store(tok, .release);
                        }
                    }
                    waited_flying = true;
                    // On the healthy path, advance ONLY `gpu_done_ptr` so queued RDMA jobs from this
                    // discarded pass do not stall; leave `rdma_done_ptr` untouched so GPU `fence_wait`
                    // still synchronizes against real RDMA worker completions.
                    if (!flying_failed) rs.gpu_done_ptr.store(tok, .release);
                }
            }
            self.rdma.pass_rdma_ops = 0;
        }
        if (ea != null and !waited_flying) {
            for (self.flying.items) |f| f.cmd.waitDone();
        }
        if (self.rdma.gpu_waited_rdma.gt(self.rdma.pass_start_gpu_waited_rdma)) {
            self.rdma.pass_wait_rdma = self.rdma.pass_wait_rdma.max(self.rdma.gpu_waited_rdma);
        }
        self.rdma.gpu_waited_rdma = self.rdma.pass_start_gpu_waited_rdma;
        self.pass_waited_fences = false;
        self.pass_waited_n = 0;
        self.clampRetiringOnDiscard();
    }

    /// A pass that binds bytes a host fill is still writing is dropped unrun: the GPU would read them half written.
    fn refuseFillingReads(self: *Scheduler, open: metal.Pass, refused_fill: *RefusedFill, rdma_cfg: ?RdmaSync, ext_abort: ?ExternalEventAbort) Error!void {
        const marks = fill_marks.snapshot();
        const read: Range, const mark: [2]usize = blk: {
            for (self.pass_mapped.items) |range| if (marks.met(range.ptr, range.len)) |m| break :blk .{ range, m };
            return;
        };
        refused_fill.* = .{ .read = read.ptr, .read_len = read.len, .fill = mark[0], .fill_len = mark[1] - mark[0], .dispatches = self.pass_dispatches };
        self.discardOpenPassInner(open, rdma_cfg, ext_abort);
        return error.ReadsFillingSlab;
    }

    /// Ends the open pass's encoding rules and hands it to the GPU: it waits for the passes that wrote what it binds
    /// and marks what it writes.
    pub fn commitPass(self: *Scheduler, open: metal.Pass, env: ExecEnv) Error!void {
        return self.commitPassWithSignal(open, env, null, .none, null);
    }

    /// Encodes `waitForFence:` (Metal 3) / `barrierAfterQueueStages:` (Metal 4) on the open pass for the previous
    /// flying pass (for strict pass ordering) and any still-flying writer of a bound store. Must run BEFORE
    /// `rdma.flushWait()`, `replay()`, and `encodeSignal()`, because Metal's fence/queue-stage waits only stall
    /// commands encoded after them on the same encoder; encoding `fence_wait` before the inter-pass wait lets
    /// Pass `N+1`'s spin kernel launch concurrently with Pass `N`.
    fn encodePassWaitFences(self: *Scheduler, open_pass: *metal.Pass) void {
        if (self.pass_mid_fence) |mf| {
            self.pass_mid_fence = null;
            open_pass.ensureEncoder();
            open_pass.waitFence(mf);
            noteTestEvent(.wait_fence);
            self.retireMidFence(mf);
            self.pass_waited_fences = true;
            self.pass_waited[0] = mf;
            self.pass_waited_n = 1;
        }
        if (!self.pass_waited_fences) {
            self.pass_waited_fences = true;
            if (self.flying.items.len > 0) {
                const prev = self.flying.items[self.flying.items.len - 1].fence;
                open_pass.ensureEncoder();
                open_pass.waitFence(prev);
                noteTestEvent(.wait_fence);
                self.pass_waited[0] = prev;
                self.pass_waited_n = 1;
            }
        }
        for (self.pass_binds.items) |store| {
            const writer = self.writers.get(store) orelse continue;
            if (writer.seq.le(self.done)) continue;
            var seen = false;
            for (self.pass_waited[0..self.pass_waited_n]) |w| seen = seen or w.raw == writer.fence.raw;
            if (seen) continue;
            open_pass.ensureEncoder();
            open_pass.waitFence(writer.fence);
            noteTestEvent(.wait_fence);
            if (self.pass_waited_n < self.pass_waited.len) {
                self.pass_waited[self.pass_waited_n] = writer.fence;
                self.pass_waited_n += 1;
            }
        }
    }

    fn flushPassForRdma(self: *Scheduler, open: metal.Pass, env: ExecEnv, rdma_src: *const Tensor, rdma_sig: RdmaSeq) Error!metal.Pass {
        if (fill_marks.liveCount() != 0) try self.refuseFillingReads(open, env.refused_fill, env.rdma_cfg, env.ext_abort);
        var open_pass = open;
        self.encodePassWaitFences(&open_pass);
        const waited_rdma = self.rdma.flushWait(&open_pass, env.rdma_cfg);
        const had_work = self.rec.cmds.items.len > 0 or waited_rdma;
        env.stats.barriers += open_pass.replay();
        noteTestEvent(.replay);
        const saved_rec = open_pass.rec;
        open_pass.rec = null;
        RdmaState.encodeSignal(&open_pass, env.rdma_cfg, env.use_input_coherent, rdma_src, rdma_sig, had_work);
        if (env.rdma_cfg != null and rdma_sig.isSome()) noteTestEvent(.encode_signal);
        open_pass.memoryBarrier();
        open_pass.rec = saved_rec;
        self.rdma.pass_rdma_ops += 1;
        return open_pass;
    }

    pub fn commitPassWithSignal(self: *Scheduler, open: metal.Pass, env: ExecEnv, rdma_src: ?*const Tensor, rdma_sig: RdmaSeq, ext_sig: ?metal.EventPoint) Error!void {
        if (fill_marks.liveCount() != 0) try self.refuseFillingReads(open, env.refused_fill, env.rdma_cfg, env.ext_abort);
        const was_committing = self.committing_open;
        defer self.committing_open = was_committing;
        errdefer self.discardOpenPassInner(open, env.rdma_cfg, env.ext_abort);
        self.committing_open = true;
        // At most `passes` committed and unfinished once this one is: the open pass is not one of them, so no wait commits it.
        // Keep flying command buffers strictly below `newCommandQueueWithMaxCommandBufferCount: 256` across all modes.
        // Raise `pass_cap` above `PassBounds.passes = 16` when RDMA or `KvOffload` (Metal 4 Split-CB) is active.
        const max_flying_cb: usize = 254;
        const raised_cap = env.rdma_cfg != null or env.kv_offload_active;
        const pass_cap = @min(if (raised_cap) @max(env.pass_bounds.passes, max_flying_cb) else env.pass_bounds.passes, max_flying_cb);
        if (self.flying.items.len >= max_flying_cb) {
            try self.waitFor(self.flying.items[self.flying.items.len - max_flying_cb].seq, env);
        } else if (env.narrow_mode and self.flying.items.len >= pass_cap) {
            try self.waitFor(self.flying.items[self.flying.items.len - pass_cap].seq, env);
        }
        const fence = try self.acquireFence(env.dev);
        errdefer self.returnFreeFence(fence);
        self.writers.ensureUnusedCapacity(gpa, self.pass_writes.count()) catch return error.OutOfMemory;
        self.flying.ensureUnusedCapacity(gpa, 1) catch return error.OutOfMemory;
        var open_pass = open;
        // Each pass waits for the one before it (and any still-flying writer of a bound store) BEFORE encoding
        // RDMA `fence_wait`, replaying dispatches, or encoding RDMA signals, because Metal's `waitForFence:` /
        // `barrierAfterQueueStages:` only stalls commands encoded after it.
        self.encodePassWaitFences(&open_pass);
        const waited_rdma = self.rdma.flushWait(&open_pass, env.rdma_cfg);
        const had_work = self.rec.cmds.items.len > 0 or waited_rdma;
        env.stats.barriers += open_pass.replay();
        noteTestEvent(.replay);
        open_pass.rec = null;
        RdmaState.encodeSignal(&open_pass, env.rdma_cfg, env.use_input_coherent, rdma_src, rdma_sig, had_work);
        if (env.rdma_cfg != null and rdma_sig.isSome()) noteTestEvent(.encode_signal);
        self.clearHazards();
        const t0 = nowNs();
        const flying: Flying = .{ .cmd = undefined, .fence = fence, .seq = self.seq };
        const kernels = self.pass_kernels;
        self.pass_kernels = .{};
        var writes = self.pass_writes.keyIterator();
        while (writes.next()) |store| self.writers.putAssumeCapacity(store.*, flying);
        open_pass.updateFence(fence);
        noteTestEvent(.update_fence);
        self.clearPassBinds();
        const want_timing = kernels.n > 0 or metal.metal4TimingEnabled() or timeline.enabled();
        const committed = if (ext_sig) |sig|
            open_pass.commitSignalWithTiming(sig, want_timing)
        else
            open_pass.commitWithTiming(want_timing);
        self.flying.appendAssumeCapacity(.{ .cmd = committed, .fence = fence, .seq = self.seq, .phase = env.phase, .pass_phase = env.pass_phase, .kernels = kernels });
        if (ext_sig != null or self.pass_has_ext_wait) {
            self.ext_event_seq = self.ext_event_seq.max(self.seq);
        }
        self.pass_has_ext_wait = false;
        self.pass_wait_event_n = 0;
        env.stats.commit_ns += nowNs() - t0;
        env.stats.longest_pass = @max(env.stats.longest_pass, self.pass_dispatches);
        self.seq = self.seq.next();
        self.pass_dispatches = 0;
        self.pass_level_hi = 0;
        self.pass_freed = 0;
        self.rdma.pass_rdma_ops = 0;
        self.pass_waited_fences = false;
        self.pass_waited_n = 0;
        env.stats.submits += 1;
        env.stats.most_flying = @max(env.stats.most_flying, self.flying.items.len);
    }

    /// Commits the open pass (opening one if needed) signaling `ev` at `val` once the pass finishes
    /// on the GPU queue, waking CPU-side offload workers with full `MTLStorageModeShared` visibility.
    pub fn encodeExternalSignal(self: *Scheduler, ev: metal.SharedEvent, val: u64, env: ExecEnv, kernel_prof_on: bool) Error!void {
        if (self.pass == null) _ = try self.openPass(env, kernel_prof_on);
        const open = self.pass.?;
        self.pass = null;
        try self.commitPassWithSignal(open, env, null, .none, .{ .ev = ev, .val = val });
        env.stats.handovers += 1;
    }

    /// Dual-path GPU wait for `ev >= val` preserving Encoder 1 GPU overlap with CPU offload I/O:
    /// - **Metal 4 (`p.m4 != null`, default):** commits Encoder 1 (`CB_a`) immediately so Encoder 1
    ///   never stalls behind `ev`, then opens `CB_b` with queue-level `waitSharedEvent(ev, val)`.
    /// - **Metal 3 (`p.m4 == null`):** flushes `self.rec` into Encoder 1, updates an intra-CB
    ///   `mid_fence`, ends Encoder 1, encodes `encodeWaitForEvent(ev, val)` on the SAME `MTLCommandBuffer`,
    ///   and leaves the pass open for Encoder 2 inside 1 CB.
    pub fn flushEncoderAndWaitEvent(self: *Scheduler, ev: metal.SharedEvent, val: u64, env: ExecEnv, kernel_prof_on: bool) Error!void {
        if (env.dev.metal4Active()) {
            if (self.pass) |open| {
                const has_work = self.pass_dispatches > 0 or
                    self.rec.cmds.items.len > 0 or
                    open.encoder != null or
                    self.rdma.pass_wait_rdma.gt(self.rdma.gpu_waited_rdma);
                const full = !self.passHasWaitEventRoom(ev);
                if (has_work or full) {
                    self.pass = null;
                    try self.commitPassWithSignal(open, env, null, .none, null);
                    env.stats.handovers += 1;
                }
            }
            const next = if (self.pass) |o| o else try self.openPass(env, kernel_prof_on);
            next.waitSharedEvent(ev, val);
            self.notePassWaitEvent(ev);
            self.pass_has_ext_wait = true;
            self.ext_event_seq = self.ext_event_seq.max(self.seq);
            return;
        }

        // Metal 3: Two-Encoder Same-CB.
        if (self.pass == null) {
            const fresh = try self.openPass(env, kernel_prof_on);
            fresh.waitSharedEvent(ev, val);
            self.pass_has_ext_wait = true;
            self.ext_event_seq = self.ext_event_seq.max(self.seq);
            return;
        }

        var open_pass = self.pass.?;
        const has_work = self.pass_dispatches > 0 or
            self.rec.cmds.items.len > 0 or
            open_pass.encoder != null or
            self.rdma.pass_wait_rdma.gt(self.rdma.gpu_waited_rdma);
        if (!has_work and open_pass.encoder == null) {
            open_pass.waitSharedEvent(ev, val);
            self.pass_has_ext_wait = true;
            self.ext_event_seq = self.ext_event_seq.max(self.seq);
            return;
        }

        self.pass = null;
        if (fill_marks.liveCount() != 0) try self.refuseFillingReads(open_pass, env.refused_fill, env.rdma_cfg, env.ext_abort);
        errdefer self.discardOpenPassInner(open_pass, env.rdma_cfg, env.ext_abort);

        const mid_fence = try self.acquireFence(env.dev);
        errdefer self.returnFreeFence(mid_fence);

        self.encodePassWaitFences(&open_pass);
        _ = self.rdma.flushWait(&open_pass, env.rdma_cfg);
        env.stats.barriers += open_pass.replay();
        noteTestEvent(.replay);
        open_pass.ensureEncoder();
        open_pass.updateFence(mid_fence);
        noteTestEvent(.update_fence);
        open_pass.endEncoder();
        open_pass.waitSharedEvent(ev, val);

        self.pass_mid_fence = mid_fence;
        self.pass_waited_fences = false;
        self.pass_waited_n = 0;
        self.pass_has_ext_wait = true;
        self.ext_event_seq = self.ext_event_seq.max(self.seq);
        self.pass = open_pass;
    }

    /// Hands the open pass to the GPU without waiting for it.
    pub fn submit(self: *Scheduler, env: ExecEnv) Error!void {
        const open = self.pass orelse return;
        self.pass = null;
        try self.commitPass(open, env);
        env.stats.handovers += 1;
    }

    /// Hands the open pass to the GPU signaling `gpu_done_buf` at `rdma_seq` after making `src` coherent,
    /// and records RDMA read/write watermarks so subsequent GPU passes and host reads synchronize without draining the host thread.
    pub fn submitForRdma(self: *Scheduler, src: *const Tensor, dst: *Tensor, rdma_seq: RdmaSeq, env: ExecEnv, kernel_prof_on: bool, refusal: Refusal) Error!void {
        if (env.rdma_cfg == null) return self.submit(env);
        if (self.pass == null) _ = try self.openPass(env, kernel_prof_on);
        const open = self.pass.?;
        const staged = if (env.rdma_cfg) |rs| rs.stageSlice(src, rdma_seq) else null;
        if (staged == null and !env.use_input_coherent) {
            if (env.rdma_cfg) |rs| {
                if (rs.stage_buf != null or rs.stage_copy != null)
                    return refusal.refusing("submitForRdma without staging or input_coherent", error.TensorUnsupported);
            }
        }
        // `stage_copy` / `input_coherent` read `src` on the GPU from `encodeSignal`, bypassing `bindBuffer`: give that read the
        // same fence and buffer-lifetime tracking a bound operand gets. All fallible work runs BEFORE `self.pass = null`, so an
        // allocation failure leaves the open pass owned by the scheduler instead of orphaning it.
        const gpu_reads_src = staged != null or env.use_input_coherent;
        if (gpu_reads_src) {
            if (src.store.bind_seq != self.seq) self.pass_binds.ensureUnusedCapacity(gpa, 1) catch return error.OutOfMemory;
            // A chained collective's `src` may still be written by an earlier RDMA job: the staging read waits for it.
            const src_written = src.store.rdma.get().write_seq;
            if (src_written.gt(self.rdma.gpu_waited_rdma)) {
                self.rdma.pass_wait_rdma = self.rdma.pass_wait_rdma.max(src_written);
            }
            src.store.seq = self.seq;
            if (src.store.bind_seq != self.seq) {
                src.store.bind_seq = self.seq;
                self.pass_binds.appendAssumeCapacity(src.store);
            }
            if (src.store.origin == .mapped) self.appendPassMapped(@intFromPtr(src.store.ptr) + src.offset, src.reach());
        }
        self.pass = null;
        const src_gpu_seq = if (src.store.seq == self.seq or src.store.bind_seq == self.seq) self.seq else src.store.seq;
        if (staged) |st| {
            // Ensure the RDMA worker finished reading the prior job that used this staging slot
            // before `stage_copy` overwrites it on GPU.
            const prev_slot_seq = self.rdma.stage_slot_seq[st.slot];
            if (prev_slot_seq.gt(self.rdma.gpu_waited_rdma)) {
                self.rdma.pass_wait_rdma = self.rdma.pass_wait_rdma.max(prev_slot_seq);
            }
        }
        const dispatch_bound = if (env.narrow_mode) env.pass_bounds.dispatches else wide_max_dispatches;
        if (env.rdma_cb_stride > 1 and self.rdma.pass_rdma_ops + 1 < env.rdma_cb_stride and
            self.pass_dispatches < dispatch_bound and self.pass_freed < pass_freed_cap)
        {
            self.pass = try self.flushPassForRdma(open, env, src, rdma_seq);
        } else {
            try self.commitPassWithSignal(open, env, src, rdma_seq, null);
        }
        if (staged) |st| {
            self.rdma.stage_slot_seq[st.slot] = rdma_seq;
        }
        const src_marks = src.store.rdma.update();
        const dst_marks = dst.store.rdma.update();
        src_marks.read_seq = src_marks.read_seq.max(rdma_seq);
        dst_marks.write_seq = dst_marks.write_seq.max(rdma_seq);
        self.rdma.rdma_seq_submitted = self.rdma.rdma_seq_submitted.max(rdma_seq);
        self.rdma.rdma_pending_src_seq = self.rdma.rdma_pending_src_seq.max(src_gpu_seq);
        self.rdma.rdma_pending_src_rdma_seq = self.rdma.rdma_pending_src_rdma_seq.max(rdma_seq);
        env.stats.handovers += 1;
    }

    /// Records RDMA read/write watermarks for a collective whose source was already synchronized on
    /// the host (`hostRead`, e.g. wide prefill tensors larger than `stage_slot_bytes`) so GPU
    /// consumers of `dst` and scratch reuse of `src` still synchronize via `fence_wait`.
    pub fn recordHostSyncedRdma(self: *Scheduler, src: *const Tensor, dst: *Tensor, rdma_seq: RdmaSeq) void {
        self.rdma_active = true;
        const src_marks = src.store.rdma.update();
        const dst_marks = dst.store.rdma.update();
        src_marks.read_seq = src_marks.read_seq.max(rdma_seq);
        dst_marks.write_seq = dst_marks.write_seq.max(rdma_seq);
        self.rdma.rdma_seq_submitted = self.rdma.rdma_seq_submitted.max(rdma_seq);
        self.rdma.rdma_pending_src_rdma_seq = self.rdma.rdma_pending_src_rdma_seq.max(rdma_seq);
    }

    /// Reads the times of the finished command buffers in order, stopping at one Metal has not timed yet unless more
    /// than `backlog` wait behind it.
    pub fn readGpuSpans(self: *Scheduler, stats: *Stats, profiler: *KernelProfiler, backlog: usize) void {
        var n: usize = 0;
        for (self.untimed.items) |done| {
            if (done.cmd.hadFeedbackError()) {
                self.gpu_last_end = 0;
                done.cmd.release();
                n += 1;
                continue;
            }
            const span = done.cmd.gpuSpan();
            if ((span[0] <= 0 or span[1] < span[0]) and self.untimed.items.len - n <= backlog) break;
            // An op's time starts where the buffer before it ended: a buffer begun early waits there for its fence.
            const from = @max(span[0], self.gpu_last_end);
            const dropped = done.cmd.droppedDispatches();
            self.noteGpuSpanWithPhase(stats, span, done.phase, done.pass_phase, dropped);
            if (timeline.dispatchEnabled()) done.cmd.emitDispatchTimelineWithPhase(span, done.phase, done.pass_phase);
            if (done.kernels.n > 0 and span[0] > 0 and span[1] >= span[0])
                profiler.noteKernels(done.kernels, if (span[1] > from) @intFromFloat((span[1] - from) * 1e9) else 0);
            done.cmd.release();
            n += 1;
        }
        self.untimed.replaceRangeAssumeCapacity(0, n, &.{});
    }

    pub fn noteGpuSpan(self: *Scheduler, stats: *Stats, span: [2]f64, before: u8) void {
        self.noteGpuSpanWithPhase(stats, span, before, .{}, 0);
    }

    fn noteGpuSpanWithPhase(self: *Scheduler, stats: *Stats, span: [2]f64, before: u8, pp: timeline.PassPhase, dropped_dispatches: u32) void {
        if (span[0] <= 0 or span[1] < span[0]) {
            stats.gpu_untimed += 1;
            self.gpu_last_end = 0;
            return;
        }
        const from = @max(span[0], self.gpu_last_end);
        timeline.recordGpuPassWithPhase(span[0], span[1], before, pp, dropped_dispatches);
        if (span[1] > from) stats.gpu_busy_ns += @intFromFloat((span[1] - from) * 1e9);
        if (self.gpu_last_end > 0 and span[0] > self.gpu_last_end and span[0] - self.gpu_last_end < gap_limit_s) {
            const gap: u64 = @intFromFloat((span[0] - self.gpu_last_end) * 1e9);
            stats.gpu_gap_ns += gap;
            const bin: usize = if (gap < 20_000) 0 else if (gap < 100_000) 1 else if (gap < 1_000_000) 2 else 3;
            stats.gpu_gap_count[bin] += 1;
            stats.gpu_gap_sum[bin] += gap;
            stats.gpu_gap_phase[@min(before, phases - 1)] += gap;
        }
        self.gpu_last_end = @max(self.gpu_last_end, span[1]);
    }

    /// Reads the times of every finished command buffer, waiting a moment for the ones Metal has not timed yet.
    pub fn flushSpans(self: *Scheduler, stats: *Stats, profiler: *KernelProfiler) void {
        const nap: std.c.timespec = .{ .sec = 0, .nsec = 50 * std.time.ns_per_us };
        var tries: u32 = 0;
        while (true) {
            self.readGpuSpans(stats, profiler, if (tries < 2000) std.math.maxInt(usize) else 0);
            if (self.untimed.items.len == 0 or tries >= 2000) {
                timeline.flush();
                return;
            }
            tries += 1;
            _ = std.c.nanosleep(&nap, null);
        }
    }

    const DoneAdvance = struct {
        done: PassSeq,
        timeout_cap: ?PassSeq,
        has_uncompleted_timeout: bool,
    };

    /// Computes how far `self.done` may safely advance after `waitUpto`:
    /// - When a Metal 4 pass timed out and its GPU `done_event` has not yet signaled (`first_uncompleted_timeout_seq`),
    ///   `done` is capped at `first_uncompleted_timeout_seq - 1` and latched in `timeout_cap` so neither `drainRetired`
    ///   nor `Pool.evictFor` can free/unmap buffers still bound by the in-flight GPU pass.
    /// - Once `!metal.hasInFlightTimeout()`, the caller clears `timeout_cap` before invoking this helper.
    fn computeDoneAdvance(
        cur_done: PassSeq,
        cur_timeout_cap: ?PassSeq,
        seq: PassSeq,
        done_to: PassSeq,
        failed: bool,
        first_uncompleted_timeout_seq: ?PassSeq,
    ) DoneAdvance {
        const has_uncompleted_timeout = failed and first_uncompleted_timeout_seq != null;
        const raw_done: PassSeq = if (!failed)
            done_to
        else if (first_uncompleted_timeout_seq) |tseq|
            cur_done.max(tseq.prevSat())
        else
            cur_done.max(seq.prev());
        const next_cap: ?PassSeq = if (has_uncompleted_timeout)
            (if (cur_timeout_cap) |cap| cap.min(raw_done) else raw_done)
        else
            cur_timeout_cap;
        const capped_done = if (next_cap) |cap| raw_done.min(cap) else raw_done;
        return .{
            .done = cur_done.max(capped_done),
            .timeout_cap = next_cap,
            .has_uncompleted_timeout = has_uncompleted_timeout,
        };
    }

    fn drainRetired(self: *Scheduler, env: ExecEnv) void {
        if (env.retired.items.len == 0) return;
        const WriterRemover = struct {
            writers: *std.AutoHashMapUnmanaged(*Store, Flying),
            release_tail_borrow_fn: ?*const fn (*storage.ArenaHandle) void,
            done_seq: PassSeq,
            pub fn removeWriter(r: @This(), st: *Store) void {
                _ = r.writers.remove(st);
            }
            pub fn releaseTailBorrow(r: @This(), owner: *storage.ArenaHandle) void {
                (r.release_tail_borrow_fn orelse unreachable)(owner);
            }
            pub fn schedDone(r: @This()) PassSeq {
                return r.done_seq;
            }
        };
        const remover: WriterRemover = .{ .writers = &self.writers, .release_tail_borrow_fn = env.release_tail_borrow_fn, .done_seq = self.done };
        while (env.retired.items.len > 0) {
            var kept: usize = 0;
            var batch: [64]storage.MappedStorage.PendingUnmap = undefined;
            var batch_len: usize = 0;
            var released_any = false;
            var detached_any = false;
            const rdma_done = RdmaState.doneCachedSeq(env.rdma_cfg);
            for (env.retired.items) |store| {
                const pending = store.rdma.get().last();
                if (batch_len == batch.len or store.seq.gt(self.done) or (pending.isSome() and pending.gt(rdma_done))) {
                    env.retired.items[kept] = store;
                    kept += 1;
                    continue;
                }
                env.mapped_counters.subRetired(store.len);
                const detached = storage.MappedStorage.detachAlias(env.mapped_counters, env.stats, store, remover);
                detached_any = true;
                if (detached.released_buffer) released_any = true;
                if (detached.unmap) |u| {
                    batch[batch_len] = u;
                    batch_len += 1;
                }
            }
            // Compact BEFORE committing residency removals or calling host unmap callbacks so
            // re-entrant appends or nested `drainRetired` calls see a consistent queue.
            env.retired.shrinkRetainingCapacity(kept);
            // Commit residency removals BEFORE invoking host unmap callbacks so `IOGPUMetalResidencySet`
            // drops every `NoCopy` `MTLBuffer` strong reference before its pages are unmapped.
            if (released_any) metal.commitResident();
            if (!detached_any) break;
            for (batch[0..batch_len]) |p| p.invoke(@returnAddress());
        }
    }

    pub fn syncState(self: *Scheduler, env: ExecEnv) Error!void {
        try self.waitFor(self.seq, env);
        if (self.rdma.rdma_seq_submitted.isSome()) if (env.rdma_cfg) |rs| try rs.wait(self.rdma.rdma_seq_submitted);
        self.drainRetired(env);
    }

    /// The cold-start and steady-state choice every wait makes: a mid-forward wait whose forward still has work queued
    /// behind it (`keep_warm` and `has_work_behind`) stays in the burst's steady state; a wait that drains the queue to
    /// idle (or recovers from a GPU command failure) starts again from cold.
    fn afterWait(self: *Scheduler, keep_warm: bool, has_work_behind: bool) void {
        if (!keep_warm or !has_work_behind) self.resetKickAfter();
    }

    /// Back to a cold start: the next early hand-over waits for 4 dispatches, then doubles.
    fn resetKickAfter(self: *Scheduler) void {
        self.kick_after = kick_first;
        self.burst = false;
    }

    /// Waits until pass `upto` and every pass before it have run; the open pass is submitted first when it is one of
    /// them. Later passes keep running. Even if committing the open pass fails (e.g. OOM or `ReadsFillingSlab`, which
    /// discards the open pass), every already-committed pass up to `upto` is still waited on so callers releasing a
    /// buffer on an OOM fallback never free memory still bound by live GPU passes.
    pub fn waitFor(self: *Scheduler, upto_in: PassSeq, env: ExecEnv) Error!void {
        return self.waitUpto(upto_in, env, false);
    }

    /// `waitFor` of the pass that last wrote a tensor mid-forward (`waitWritten`): the host waits on the oldest passes
    /// but the forward is still queuing layers behind it, so the burst's steady state is kept rather than reset.
    pub fn waitForKeepWarm(self: *Scheduler, upto_in: PassSeq, env: ExecEnv) Error!void {
        return self.waitUpto(upto_in, env, true);
    }

    fn waitUpto(self: *Scheduler, upto_in: PassSeq, env: ExecEnv, keep_warm: bool) Error!void {
        std.debug.assert(!self.committing_open or upto_in.lt(self.seq));
        var commit_err: ?Error = null;
        if (self.pass) |open| {
            if (upto_in.ge(self.seq)) {
                self.pass = null;
                self.commitPass(open, env) catch |e| {
                    commit_err = e;
                };
            }
        }
        const upto = upto_in.min(self.seq.prev());
        if (self.timeout_done_cap != null and !metal.hasInFlightTimeout()) {
            self.timeout_done_cap = null;
        }
        if (upto.le(self.done)) {
            if (!keep_warm and self.idle()) self.resetKickAfter();
            self.drainRetired(env);
            if (!self.committing_open) metal.commitResident();
            if (commit_err) |e| return e;
            return;
        }
        env.stats.waits += 1;
        // A mid-forward `waitWritten` that leaves later passes open or in flight keeps the burst's steady state instead
        // of shattering the layers after it into 4-dispatch micro-command buffers. Any wait that drains the queue to
        // idle (including end-of-forward `waitWritten(logits)` or `waitFor`) starts the next burst cold.
        const has_work_behind = self.pass != null or upto.next().lt(self.seq);
        self.afterWait(keep_warm, has_work_behind);
        var failed: ?Error = null;
        const t0 = nowNs();
        // Oldest first: the passes behind one that failed may never run, and it is found before they are waited for.
        for (self.flying.items) |f| {
            if (f.seq.gt(upto)) break;
            f.cmd.waitDone();
            if (f.cmd.failed()) {
                failed = error.MetalCommand;
                break;
            }
        }
        // Passes end in the order of their numbers: check any piggybacked ended passes behind `upto`
        // BEFORE running the recovery block so a failed piggybacked pass triggers full recovery
        // (RDMA cancel, flying drain, counter zeroing, cold kick reset) without re-polling `failed()`.
        var done_to = upto;
        if (failed == null) for (self.flying.items) |f| {
            if (f.seq.le(upto)) continue;
            if (!f.cmd.ended()) break;
            done_to = f.seq;
            if (f.cmd.failed()) {
                failed = error.MetalCommand;
                break;
            }
        };
        // A failed pass ends the rest for the caller, not for the GPU: the passes behind it run on, and each still binds
        // its buffers until it ends.
        if (failed != null) {
            if (env.ext_abort orelse self.ext_abort) |ea| {
                ea.abort_fn(ea.ctx, self.seq.raw());
            }
            const rdma_tok: ?u32 = if (env.rdma_cfg) |rs| blk: {
                // Latch RDMA cancellation BEFORE publishing completion fences so any queued job
                // from an uncommitted open pass (e.g. under CB stride > 1) never transmits bytes.
                if (rs.discard_fn) |dfn| dfn(rs.ctx, self.rdma.rdma_seq_submitted.raw());
                if (self.rdma.rdma_seq_submitted.gt(rs.epochBase())) {
                    const tok = rs.fenceTokenSeq(self.rdma.rdma_seq_submitted);
                    // Unblock any flying GPU `fence_wait` spin-loop before draining `self.flying.items`
                    // (the GPU never writes `rdma_done_ptr`).
                    rs.rdma_done_ptr.store(tok, .release);
                    break :blk tok;
                }
                break :blk null;
            } else null;
            for (self.flying.items) |f| f.cmd.waitDone();
            // Advance `gpu_done_ptr` ONLY after all flying passes finish so a flying `fence_update`
            // cannot overwrite `gpu_done_ptr` backwards and the RDMA worker never reads a buffer
            // still being written on GPU.
            if (rdma_tok) |tok| {
                if (env.rdma_cfg) |rs| rs.gpu_done_ptr.store(tok, .release);
            }
            if (env.rdma_cfg) |rs| if (self.rdma.rdma_seq_submitted.isSome()) {
                rs.wait(self.rdma.rdma_seq_submitted) catch {};
            };
        }
        // A pass that failed may have stopped a counted launch part way: its counters start again from zero,
        // and all flying passes were drained so the burst resets to cold.
        if (failed != null) {
            self.resetKickAfter();
            if (env.counters) |c| @memset(c.store.ptr[0 .. storage.counter_words * 4], 0);
        }
        env.stats.wait_ns += nowNs() - t0;
        var first_uncompleted_timeout_seq: ?PassSeq = null;
        if (failed != null) {
            for (self.flying.items) |f| {
                if (f.cmd.timedOut() and !f.cmd.gpuCompleted()) {
                    first_uncompleted_timeout_seq = f.seq;
                    break;
                }
            }
        }
        const adv = computeDoneAdvance(
            self.done,
            self.timeout_done_cap,
            self.seq,
            done_to,
            failed != null,
            first_uncompleted_timeout_seq,
        );
        self.done = adv.done;
        self.timeout_done_cap = adv.timeout_cap;
        // Reclaim previously retired fences before retiring this batch so peak retiring_len stays <= 254.
        self.reclaimRetiringFences();
        const release_to = if (failed == null) done_to else self.seq.prev();
        const still_flying = (failed == null and self.flying.items.len > 0 and self.flying.items[self.flying.items.len - 1].seq.gt(release_to)) or adv.has_uncompleted_timeout;
        var kept: usize = 0;
        for (self.flying.items) |f| {
            if (failed == null and f.seq.gt(release_to)) {
                self.flying.items[kept] = f;
                kept += 1;
                continue;
            }
            if (failed == null and f.cmd.hasTiming()) {
                self.untimed.append(gpa, .{ .cmd = f.cmd, .phase = f.phase, .pass_phase = f.pass_phase, .kernels = f.kernels }) catch {
                    env.stats.gpu_untimed += 1;
                    self.gpu_last_end = 0;
                    f.cmd.release();
                };
            } else {
                f.cmd.release();
            }
            self.retireFence(f.fence, still_flying);
        }
        self.flying.shrinkRetainingCapacity(kept);
        self.reclaimRetiringFences();
        self.readGpuSpans(env.stats, env.profiler, if (failed != null) 0 else 64);
        // Roll back the old encoder before drainRetired can recycle any of its stores.
        if (failed != null) {
            if (self.pass) |open| {
                self.pass = null;
                self.discardOpenPassInner(open, env.rdma_cfg, env.ext_abort);
            }
        }
        if (kept == 0) self.writers.clearRetainingCapacity();
        self.drainRetired(env);
        metal.commitResident();
        if (failed) |e| {
            if (e == error.MetalCommand) metal.recoverStalledQueue();
        }
        if (commit_err) |e| return e;
        if (failed) |e| return e;
    }

    /// Hands over an open pass holding uncommitted RDMA fence signals (`rdma_cb_stride > 1`)
    /// so a subsequent `rs.wait_fn(...)` on this thread cannot deadlock waiting on itself.
    pub fn commitOpenRdmaPass(self: *Scheduler, env: ExecEnv) Error!void {
        if (self.rdma.pass_rdma_ops == 0) return;
        const open = self.pass orelse return;
        self.pass = null;
        try self.commitPass(open, env);
        env.stats.handovers += 1;
    }

    pub fn waitRdmaForStore(self: *Scheduler, store: *const Store, env: ExecEnv) Error!void {
        const rseq = store.rdma.get().last();
        if (rseq.isNone()) return;
        const rs = env.rdma_cfg orelse return;
        // When rdma_cb_stride > 1, flushPassForRdma may hold an uncommitted GPU->RDMA fence update in self.pass.
        // Hand it over before blocking on the RDMA worker so wait_fn can observe completion.
        if (self.pass) |open| {
            self.pass = null;
            try self.commitPass(open, env);
            env.stats.handovers += 1;
        }
        try rs.wait(rseq);
    }

    /// `t`'s bytes for the host to read once the pass that last wrote them has run: a queued pass that only reads them
    /// may still be running. Row-contiguous tensors only. A host write takes `hostBytes`.
    pub fn hostRead(self: *Scheduler, t: *const Tensor, dry_on: bool, refusal: Refusal, env: ExecEnv) Error![]u8 {
        // In a dry recording this is a wait (`mlx_array_eval`) and reads nothing.
        if (!dry_on and (t.store.origin == .dry or t.store.dry_written))
            return refusal.refusing("a host read of a store a dry recording made or wrote: reset the state it ran on", error.DryStore);
        if (t.store.escaped) return refusal.refusing("a host read of an arena store its execution left alive", error.PlanEscape);
        if (!t.rowContiguous()) return error.NotRowContiguous;
        if (t.store.seq.gt(self.done)) {
            if (self.pass != null and self.pass_writes.contains(t.store)) {
                try self.waitFor(self.seq, env);
            } else if (self.writers.get(t.store)) |w| {
                if (w.seq.gt(self.done)) try self.waitFor(w.seq, env);
            }
        }
        try self.waitRdmaForStore(t.store, env);
        return (t.store.ptr + t.offset)[0..t.nbytes()];
    }

    /// Waits only until the submitted pass that last wrote `t` finishes on the GPU, leaving later submitted passes
    /// in flight and skipping `evalPoint`.
    pub fn waitWritten(self: *Scheduler, t: *const Tensor, env: ExecEnv) Error!void {
        if (t.store.seq.gt(self.done)) {
            if (self.pass != null and self.pass_writes.contains(t.store)) {
                try self.waitFor(self.seq, env);
            } else if (self.writers.get(t.store)) |w| {
                if (w.seq.gt(self.done)) try self.waitForKeepWarm(w.seq, env);
            }
        }
        try self.waitRdmaForStore(t.store, env);
    }

    /// `t`'s bytes on the host once every pass that binds them has run, for the host to write. Row-contiguous tensors only.
    pub fn hostBytes(self: *Scheduler, t: *const Tensor, dry_on: bool, refusal: Refusal, env: ExecEnv) Error![]u8 {
        if (!t.rowContiguous()) return error.NotRowContiguous;
        if (dry_on) {
            if (t.store.origin != .dry or t.store.origin.dry == null)
                return refusal.refusing("a host write in a dry recording into a tensor that is no host ask", error.DryHostWrite);
            return (t.store.ptr + t.offset)[0..t.nbytes()];
        }
        // The host writes only what it filled: arena scratch is reused under the GPU's own order, which no host write follows.
        if (t.store.origin == .arena and !t.store.origin.arena.host)
            return refusal.refusing("a host write into an arena execution's scratch", error.TensorUnsupported);
        if (t.store.escaped) return refusal.refusing("a host write into an arena store its execution left alive", error.PlanEscape);
        if (t.store.seq.gt(self.done)) try self.waitFor(t.store.seq, env);
        t.store.known_zero = false;
        try self.waitRdmaForStore(t.store, env);
        return (t.store.ptr + t.offset)[0..t.nbytes()];
    }
};

test "a kernel profile names its top 40 kernels, and every kernel where the switch reads all" {
    try std.testing.expectEqual(@as(usize, 40), KernelProfiler.profileTop(null));
    try std.testing.expectEqual(@as(usize, 40), KernelProfiler.profileTop("1"));
    try std.testing.expectEqual(@as(usize, std.math.maxInt(usize)), KernelProfiler.profileTop("all"));
}

test "the double switch is off at 0, off or empty, names a kernel by its text, and refuses a number or other characters" {
    for ([_]?[*:0]const u8{ null, "", "0", "off" }) |v| try std.testing.expectEqual(@as(?[]const u8, null), try KernelProfiler.doubleSwitch(v));
    try std.testing.expectEqualStrings("exl3_k4_gemm", (try KernelProfiler.doubleSwitch("exl3_k4_gemm")).?);
    try std.testing.expectEqualStrings("k4", (try KernelProfiler.doubleSwitch("k4")).?);
    for ([_][*:0]const u8{ "1", "00", "gemm,rms", "rms ", "gemm*" }) |v| try std.testing.expectError(error.EnvUnparsed, KernelProfiler.doubleSwitch(v));
}

test "pass Scheduler: mid-forward waitWritten with work behind keeps kick_after/burst; drain-to-idle and waitFor reset them" {
    const t = std.testing;
    // Cold start: the next early hand-over waits for 4 dispatches, then each one after takes twice as many.
    var sched: Scheduler = .{};
    try t.expectEqual(kick_first, sched.kick_after);
    try t.expect(!sched.burst);
    // Mid-forward waitWritten while later passes are open or in flight keeps the burst warm.
    sched.kick_after = 32;
    sched.burst = true;
    sched.afterWait(true, true);
    try t.expectEqual(@as(u32, 32), sched.kick_after);
    try t.expect(sched.burst);
    // A waitWritten that drains the queue to idle (nothing queued behind it, e.g. end-of-prefill logits) resets cold.
    sched.afterWait(true, false);
    try t.expectEqual(kick_first, sched.kick_after);
    try t.expect(!sched.burst);
    // A waitFor always resets cold, even when later passes remain in flight.
    sched.kick_after = 64;
    sched.burst = true;
    sched.afterWait(false, true);
    try t.expectEqual(kick_first, sched.kick_after);
    try t.expect(!sched.burst);
}

test "pass Scheduler: earlyKickCondition preserves cold ramp while stopping burst shatter once >= 2 CBs fly" {
    const t = std.testing;
    // GPU idle always kicks regardless of burst/flying count (cold start or drained queue).
    try t.expect(Scheduler.earlyKickCondition(false, true, 0));
    try t.expect(Scheduler.earlyKickCondition(true, true, 0));
    try t.expect(Scheduler.earlyKickCondition(true, true, 1));
    try t.expect(Scheduler.earlyKickCondition(true, true, 2));
    try t.expect(Scheduler.earlyKickCondition(true, true, 8));
    // Cold-start burst ramp (4 -> 8) keeps kicking while fewer than 2 CBs are flying.
    try t.expect(Scheduler.earlyKickCondition(true, false, 0));
    try t.expect(Scheduler.earlyKickCondition(true, false, 1));
    // Once >= 2 CBs are already flying on a busy GPU, burst must NOT shatter coalesced multi-layer CBs.
    try t.expect(!Scheduler.earlyKickCondition(true, false, 2));
    try t.expect(!Scheduler.earlyKickCondition(true, false, 3));
    try t.expect(!Scheduler.earlyKickCondition(true, false, 16));
    // Outside burst, a busy GPU never kicks early.
    try t.expect(!Scheduler.earlyKickCondition(false, false, 0));
    try t.expect(!Scheduler.earlyKickCondition(false, false, 1));
    try t.expect(!Scheduler.earlyKickCondition(false, false, 2));
}

/// Next pass number a dispatch of the level probe opens: the probe never dispatches, so it walks `seq` alone.
var probe_seq: PassSeq = PassSeq.from(1);

test "pass Scheduler: dispatchLevel counts a store bound and written once, and skips the cross-product scan" {
    const t = std.testing;
    var sched: Scheduler = .{};
    var stores: [4]Store = undefined;
    for (&stores) |*s| s.* = .{ .buffer = .{ .raw = null }, .at = 0, .ptr = undefined, .len = 1, .origin = .held };
    const in: []const *Store = &.{ &stores[0], &stores[1] };
    const out: []const *Store = &.{ &stores[1], &stores[2] };

    probe_seq = probe_seq.next();
    sched.seq = probe_seq;
    sched.pass_level_hi = 0;
    const lev = Scheduler.dispatchLevelOf(&sched, in, out);
    // Nothing was written before this dispatch, so it is the first level; the store bound and written is whole there,
    // while the one only written is not whole (it keeps whatever it held before).
    try t.expectEqual(@as(u32, 1), lev);
    try t.expectEqual(@as(u32, 1), sched.pass_level_hi);
    try t.expectEqual(lev, stores[1].lev_write);
    try t.expectEqual(lev, stores[1].lev_whole);
    try t.expectEqual(lev, stores[2].lev_write);
    try t.expectEqual(@as(u32, 0), stores[2].lev_whole);
    // A store only bound keeps the read at the level and stays unwritten.
    try t.expectEqual(@as(u32, 0), stores[0].lev_write);
    try t.expectEqual(lev, stores[0].lev_read);

    // A second dispatch of the same pass reads what the first wrote and writes a store it only read: it goes above.
    const in2: []const *Store = &.{ &stores[1], &stores[2] };
    const out2: []const *Store = &.{ &stores[0], &stores[2] };
    const lev2 = Scheduler.dispatchLevelOf(&sched, in2, out2);
    // The first dispatch wrote `stores[1]` and `stores[2]` at level 1: reading them goes one above, and `stores[0]` was
    // read at 1, so writing it goes above that read too. `stores[2]` is bound and written here, so it is whole now.
    try t.expectEqual(@as(u32, 2), lev2);
    try t.expectEqual(lev2, stores[2].lev_write);
    try t.expectEqual(lev2, stores[2].lev_whole);
    try t.expectEqual(lev2, stores[0].lev_write);
}

test "pass Scheduler: dispatchLevel marks the sets past one 64-bit word, with no cross-product scan" {
    const t = std.testing;
    var sched: Scheduler = .{};
    // 65 stores bound and written: more than one mask holds, so the marks carry the overlap and no scan runs.
    var stores: [65]Store = undefined;
    for (&stores) |*s| s.* = .{ .buffer = .{ .raw = null }, .at = 0, .ptr = undefined, .len = 1, .origin = .held };
    var in: [65]*Store = undefined;
    for (&in, 0..) |*p, i| p.* = &stores[i];
    probe_seq = probe_seq.next();
    sched.seq = probe_seq;
    sched.pass_level_hi = 0;
    const lev = Scheduler.dispatchLevelOf(&sched, &in, &in);
    try t.expectEqual(@as(u32, 1), lev);
    for (&stores) |*s| {
        try t.expectEqual(lev, s.lev_write);
        try t.expectEqual(lev, s.lev_whole);
        try t.expectEqual(@as(u32, 0), s.lev_read);
    }

    // 64 bound and 64 written, overlapping in the middle: the store bound only keeps its read, the one written only
    // is not whole, and the overlap is found by the stack sets, not by a scan per store.
    probe_seq = probe_seq.next();
    sched.seq = probe_seq;
    var stores2: [65]Store = undefined;
    for (&stores2) |*s| s.* = .{ .buffer = .{ .raw = null }, .at = 0, .ptr = undefined, .len = 1, .origin = .held };
    var in2: [64]*Store = undefined;
    for (&in2, 0..) |*p, i| p.* = &stores2[i];
    var out2: [64]*Store = undefined;
    for (&out2, 0..) |*p, i| p.* = &stores2[i + 1];
    const lev2 = Scheduler.dispatchLevelOf(&sched, &in2, &out2);
    try t.expectEqual(@as(u32, 1), lev2);
    try t.expectEqual(@as(u32, 0), stores2[0].lev_write);
    try t.expectEqual(lev2, stores2[0].lev_read);
    for (1..64) |i| {
        try t.expectEqual(lev2, stores2[i].lev_write);
        try t.expectEqual(lev2, stores2[i].lev_whole);
        try t.expectEqual(@as(u32, 0), stores2[i].lev_read);
    }
    try t.expectEqual(lev2, stores2[64].lev_write);
    try t.expectEqual(@as(u32, 0), stores2[64].lev_whole);
    try t.expectEqual(@as(u32, 0), stores2[64].lev_read);
}

test "pass Scheduler: dispatchLevel puts a dispatch above the write of a store it binds and writes" {
    const t = std.testing;
    var sched: Scheduler = .{};
    var stores: [3]Store = undefined;
    for (&stores) |*s| s.* = .{ .buffer = .{ .raw = null }, .at = 0, .ptr = undefined, .len = 1, .origin = .held };
    probe_seq = probe_seq.next();
    sched.seq = probe_seq;
    // A dispatch wrote `stores[0]` at level 5: the next one that binds and writes it goes above.
    stores[0].lev_seq = sched.seq;
    stores[0].lev_write = 5;
    stores[0].lev_whole = 5;
    const in: []const *Store = &.{&stores[0]};
    const out: []const *Store = &.{ &stores[0], &stores[1] };
    sched.pass_level_hi = 0;
    const lev = Scheduler.dispatchLevelOf(&sched, in, out);
    try t.expectEqual(@as(u32, 6), lev);
    try t.expectEqual(lev, stores[0].lev_write);
    try t.expectEqual(lev, stores[1].lev_write);
}

test "GPU time is the union of the command buffers' spans, and a short pause between two is idle time" {
    const t = std.testing;
    var sched: Scheduler = .{};
    var stats: Stats = .{};
    sched.noteGpuSpan(&stats, .{ 1.000, 1.002 }, 0);
    sched.noteGpuSpan(&stats, .{ 1.003, 1.004 }, 2);
    // A buffer that began before the last one ended adds only what runs past it.
    sched.noteGpuSpan(&stats, .{ 1.0035, 1.005 }, 0);
    try t.expectEqual(@as(u64, 4_000_000), (stats.gpu_busy_ns + 500) / 1000 * 1000);
    try t.expectEqual(@as(u64, 1_000_000), (stats.gpu_gap_ns + 500) / 1000 * 1000);
    try t.expectEqual(stats.gpu_gap_ns, stats.gpu_gap_phase[2]);
    // The host between forwards is not the GPU waiting for a pass.
    sched.noteGpuSpan(&stats, .{ 2.000, 2.001 }, 0);
    try t.expectEqual(@as(u64, 1_000_000), (stats.gpu_gap_ns + 500) / 1000 * 1000);
    // A buffer Metal has not timed yet says nothing, and neither does the pause after it.
    sched.noteGpuSpan(&stats, .{ 0, 0 }, 0);
    sched.noteGpuSpan(&stats, .{ 2.002, 2.003 }, 0);
    try t.expectEqual(@as(u64, 1), stats.gpu_untimed);
    try t.expectEqual(@as(u64, 1_000_000), (stats.gpu_gap_ns + 500) / 1000 * 1000);
    try t.expectEqual(@as(u64, 6_000_000), (stats.gpu_busy_ns + 500) / 1000 * 1000);
}

test "GPU time taken is what ran since the last take" {
    const t = std.testing;
    var sched: Scheduler = .{};
    var stats: Stats = .{};
    sched.noteGpuSpan(&stats, .{ 1.000, 1.002 }, 0);
    sched.noteGpuSpan(&stats, .{ 1.003, 1.004 }, 0);
    const first = sched.takeGpuTime(&stats);
    try t.expectEqual(@as(u64, 3_000_000), (first[0] + 500) / 1000 * 1000);
    try t.expectEqual(@as(u64, 1_000_000), (first[1] + 500) / 1000 * 1000);
    try t.expectEqual([2]u64{ 0, 0 }, sched.takeGpuTime(&stats));
    sched.noteGpuSpan(&stats, .{ 1.006, 1.007 }, 0);
    const second = sched.takeGpuTime(&stats);
    try t.expectEqual(@as(u64, 1_000_000), (second[0] + 500) / 1000 * 1000);
    try t.expectEqual(@as(u64, 2_000_000), (second[1] + 500) / 1000 * 1000);
}

fn makeTestStore(idx: usize, origin: Store.Origin) Store {
    return .{
        .buffer = .{ .raw = null },
        .at = idx * 64,
        .ptr = @ptrFromInt(0x10000 + idx * 64),
        .len = 64,
        .origin = origin,
    };
}

test "pass InlineStoreSet handles inline inserts, deduplication, spill past 16, remove, and clear reuse" {
    const t = std.testing;
    var stores: [24]Store = undefined;
    for (&stores, 0..) |*s, i| s.* = makeTestStore(i, .held);

    var set: InlineStoreSet = .empty;
    defer set.deinit(t.allocator);

    // Inline path (<= 16 stores): never allocates even with failing_allocator.
    for (0..InlineStoreSet.inline_cap) |i| {
        try t.expect(try set.add(t.failing_allocator, &stores[i]));
        try t.expectEqual(i + 1, set.count());
        try t.expect(set.contains(&stores[i]));
    }
    try t.expectEqual(@as(usize, 0), set.spill.capacity);

    // Duplicate insertion at inline capacity (16) does NOT trigger spill or allocation.
    for (0..InlineStoreSet.inline_cap) |i| {
        try t.expect(!try set.add(t.failing_allocator, &stores[i]));
    }
    try t.expectEqual(@as(usize, InlineStoreSet.inline_cap), set.count());
    try t.expectEqual(@as(usize, 0), set.spill.capacity);

    // OOM on spill preserves all 16 inline entries intact.
    try t.expectError(error.OutOfMemory, set.add(t.failing_allocator, &stores[16]));
    try t.expectEqual(@as(usize, InlineStoreSet.inline_cap), set.count());
    for (0..InlineStoreSet.inline_cap) |i| try t.expect(set.contains(&stores[i]));

    // Spill past 16 stores preserves all prior + newly added entries and deduplicates.
    for (InlineStoreSet.inline_cap..stores.len) |i| {
        try t.expect(try set.add(t.allocator, &stores[i]));
        try t.expectEqual(i + 1, set.count());
    }
    for (&stores) |*s| {
        try t.expect(set.contains(s));
        try t.expect(!try set.add(t.allocator, s));
    }
    try t.expectEqual(stores.len, set.slice().len);

    // Remove works in spilled mode, including emptying a spilled set back to 0 and re-inserting inline.
    try t.expect(set.remove(&stores[20]));
    try t.expect(!set.remove(&stores[20]));
    try t.expect(!set.contains(&stores[20]));
    try t.expectEqual(stores.len - 1, set.count());
    for (&stores) |*s| _ = set.remove(s);
    try t.expectEqual(@as(usize, 0), set.count());
    try t.expectEqual(@as(usize, 0), set.spill.items.len);
    try t.expect(try set.add(t.failing_allocator, &stores[2]));
    try t.expectEqual(@as(usize, 1), set.count());
    try t.expectEqual(@as(usize, 0), set.spill.items.len);
    for (0..stores.len) |i| _ = try set.add(t.allocator, &stores[i]);
    try t.expectEqual(stores.len, set.count());

    // Clear resets in O(1) and returns to the inline fast path while retaining spill capacity.
    const cap_before = set.spill.capacity;
    try t.expect(cap_before >= stores.len);
    set.clearRetainingCapacity();
    try t.expectEqual(@as(usize, 0), set.count());
    try t.expectEqual(@as(usize, 0), set.slice().len);
    try t.expectEqual(@as(usize, 0), set.spill.items.len);
    try t.expectEqual(cap_before, set.spill.capacity);

    // Subsequent dispatch uses inline buffer with zero allocation, and supports put/remove.
    try set.put(t.failing_allocator, &stores[3], {});
    try set.put(t.failing_allocator, &stores[3], {});
    try set.put(t.failing_allocator, &stores[7], {});
    try t.expectEqual(@as(usize, 2), set.count());
    try t.expectEqual(@as(usize, 0), set.spill.items.len);
    try t.expect(set.remove(&stores[3]));
    try t.expect(!set.contains(&stores[3]));
    try t.expect(set.contains(&stores[7]));
    try t.expectEqual(@as(usize, 1), set.count());

    // Re-spilling up to previously retained capacity needs zero new heap allocations.
    set.clearRetainingCapacity();
    for (0..20) |i| {
        try t.expect(try set.add(t.failing_allocator, &stores[i]));
    }
    try t.expectEqual(@as(usize, 20), set.count());
    for (0..20) |i| try t.expect(set.contains(&stores[i]));
    for (20..stores.len) |i| try t.expect(!set.contains(&stores[i]));
}

test "pass Scheduler.dispatchLevel matches RAW, WAR, WAW, disjoint write, and spill (>16) hazard rules" {
    const t = std.testing;
    var arena_dummy: usize = 0;
    const arena_handle: *storage.ArenaHandle = @ptrCast(&arena_dummy);

    var stores: [24]Store = undefined;
    for (&stores, 0..) |*s, i| {
        s.* = makeTestStore(i, if (i < 4) .{ .arena = .{ .owner = arena_handle, .at = i * 64, .len = 64, .host = false } } else .held);
    }

    var sched: Scheduler = .{};
    defer {
        sched.next_in.deinit(t.allocator);
        sched.next_out.deinit(t.allocator);
    }

    // Dispatch 1: reads stores[0], writes stores[1] (whole write => in next_in + next_out).
    try sched.next_in.put(t.allocator, &stores[0], {});
    try sched.next_in.put(t.allocator, &stores[1], {});
    try sched.next_out.put(t.allocator, &stores[1], {});
    try t.expectEqual(@as(u32, 1), sched.dispatchLevel());
    try t.expectEqual(@as(u32, 1), stores[0].lev_read);
    try t.expectEqual(@as(u32, 0), stores[0].lev_write);
    try t.expectEqual(@as(u32, 1), stores[1].lev_write);
    try t.expectEqual(@as(u32, 1), stores[1].lev_whole);
    try t.expectEqual(@as(u32, 0), stores[1].lev_read);
    try t.expectEqual(@as(u32, 1), stores[0].level_hi);
    try t.expectEqual(@as(u32, 1), stores[1].level_hi);
    sched.clearHazards();

    // Dispatch 2 (RAW on stores[1]): reads stores[1], disjoint-writes stores[2] (only in next_out).
    try sched.next_in.put(t.allocator, &stores[1], {});
    try sched.next_out.put(t.allocator, &stores[2], {});
    try t.expectEqual(@as(u32, 2), sched.dispatchLevel());
    try t.expectEqual(@as(u32, 2), stores[1].lev_read);
    try t.expectEqual(@as(u32, 2), stores[2].lev_write);
    try t.expectEqual(@as(u32, 0), stores[2].lev_whole);
    sched.clearHazards();

    // Dispatch 3 (disjoint write on stores[2]): does NOT wait for Dispatch 2's disjoint write (level 1).
    try sched.next_out.put(t.allocator, &stores[2], {});
    try t.expectEqual(@as(u32, 1), sched.dispatchLevel());
    try t.expectEqual(@as(u32, 2), stores[2].lev_write);
    try t.expectEqual(@as(u32, 0), stores[2].lev_whole);
    sched.clearHazards();

    // Dispatch 4 (WAR on stores[1] which was read at level 2, plus WAW on stores[2] whole write):
    // must wait for max(stores[1].lev_read=2, stores[2].lev_write=2) => level 3.
    try sched.next_in.put(t.allocator, &stores[1], {});
    try sched.next_out.put(t.allocator, &stores[1], {});
    try sched.next_in.put(t.allocator, &stores[2], {});
    try sched.next_out.put(t.allocator, &stores[2], {});
    try t.expectEqual(@as(u32, 3), sched.dispatchLevel());
    try t.expectEqual(@as(u32, 3), stores[1].lev_whole);
    try t.expectEqual(@as(u32, 0), stores[1].lev_read);
    try t.expectEqual(@as(u32, 3), stores[2].lev_whole);
    try t.expectEqual(@as(u32, 3), sched.pass_level_hi);
    sched.clearHazards();

    // Dispatch 5 (spill > 16 stores in next_in and > 16 stores in next_out):
    // reads stores[0..18], whole-writes stores[1..18], disjoint-writes stores[18..22].
    // Max incoming write level is 3 (from stores[1] and stores[2]), so level must be 4.
    for (0..18) |i| try sched.next_in.put(t.allocator, &stores[i], {});
    for (1..22) |i| try sched.next_out.put(t.allocator, &stores[i], {});
    try t.expect(sched.next_in.count() > InlineStoreSet.inline_cap);
    try t.expect(sched.next_out.count() > InlineStoreSet.inline_cap);
    try t.expectEqual(@as(u32, 4), sched.dispatchLevel());
    try t.expectEqual(@as(u32, 4), sched.pass_level_hi);
    try t.expectEqual(@as(u32, 4), stores[0].lev_read);
    // stores[1..18] are in both next_in and next_out => whole write at level 4.
    for (1..18) |i| {
        try t.expectEqual(@as(u32, 4), stores[i].lev_write);
        try t.expectEqual(@as(u32, 4), stores[i].lev_whole);
    }
    // stores[18..22] are ONLY in next_out (including index >= 16!) => disjoint write at level 4 (lev_whole stays 0).
    for (18..22) |i| {
        try t.expectEqual(@as(u32, 4), stores[i].lev_write);
        try t.expectEqual(@as(u32, 0), stores[i].lev_whole);
    }
    sched.clearHazards();
    try t.expectEqual(@as(usize, 0), sched.next_in.count());
    try t.expectEqual(@as(usize, 0), sched.next_out.count());
}

test "pass Scheduler bind/bindOut/beforeDispatch deduplicates pass_binds, tracks levels, and spills past 16" {
    const t = std.testing;
    var stores: [20]Store = undefined;
    var tensors: [20]Tensor = undefined;
    for (&stores, &tensors, 0..) |*s, *ten, i| {
        s.* = makeTestStore(i, .held);
        ten.* = .{
            .store = s,
            .offset = 0,
            .dtype = .float32,
            .ndim = 1,
            .shape = .{ 16, 0, 0, 0, 0, 0, 0, 0 },
            .strides = .{ 1, 0, 0, 0, 0, 0, 0, 0 },
        };
    }

    var sched: Scheduler = .{};
    defer {
        sched.next_in.deinit(gpa);
        sched.next_out.deinit(gpa);
        sched.pass_binds.deinit(gpa);
        sched.pass_writes.deinit(gpa);
    }
    var stats: Stats = .{};
    var profiler: KernelProfiler = .{};
    var dry_rec: metal.Recorder = .{};
    const p: metal.Pass = .{ .cmd = null, .encoder = null, .rec = &sched.rec };

    // Dispatch 1: bind duplicate input + whole output (stores[0] read twice, stores[1] written twice).
    sched.bind(p, &tensors[0], 0, false, false, null);
    sched.bind(p, &tensors[0], 1, false, false, null);
    sched.bindOut(p, &tensors[1], 2, false, false, null);
    sched.bindOut(p, &tensors[1], 3, false, false, null);
    try t.expectEqual(@as(usize, 2), sched.next_in.count());
    try t.expectEqual(@as(usize, 1), sched.next_out.count());
    try t.expectEqual(@as(usize, 2), sched.pass_binds.items.len);
    try t.expectEqual(@as(usize, 1), sched.pass_writes.count());
    sched.beforeDispatch(&stats, false, &dry_rec, null, false, 0, false, &profiler);
    try t.expectEqual(@as(u32, 2), sched.rec.next_level);
    try t.expectEqual(@as(usize, 0), sched.next_in.count());
    try t.expectEqual(@as(usize, 0), sched.next_out.count());

    // Dispatch 2: 18 distinct inputs (spills > 16) + 2 disjoint outputs, reusing stores[0..2] already in pass_binds.
    for (0..18) |i| sched.bind(p, &tensors[i], i, false, false, null);
    sched.bindOutDisjoint(p, &tensors[18], 18, false, false, null);
    sched.bindOutDisjoint(p, &tensors[19], 19, false, false, null);
    try t.expectEqual(@as(usize, 18), sched.next_in.count());
    try t.expectEqual(@as(usize, 2), sched.next_out.count());
    try t.expectEqual(@as(usize, 20), sched.pass_binds.items.len);
    try t.expectEqual(@as(usize, 3), sched.pass_writes.count());
    sched.beforeDispatch(&stats, false, &dry_rec, null, true, 7, false, &profiler);
    // Depends on Dispatch 1's write to stores[1] (lev 1) => lev 2 => next_level = 4.
    try t.expectEqual(@as(u32, 4), sched.rec.next_level);
    try t.expectEqual(@as(u32, 7), stores[18].wrote_gen);
    try t.expectEqual(@as(u32, 7), stores[19].wrote_gen);
    try t.expectEqual(@as(usize, 0), sched.next_in.count());
    try t.expectEqual(@as(usize, 0), sched.next_out.count());
    try t.expectEqual(@as(u64, 2), stats.dispatches);

    // An indirect read alone orders this dispatch above the gate writer.
    var gate: metal.Recorder.DispatchGate = .{ .args = stores[19].buffer, .base_offset = 0, .full = &.{}, .max_slots = 0, .store = &stores[19] };
    sched.rec.gate = &gate;
    sched.no_kick_depth = 1;
    sched.rec.grids = .pending;
    sched.beforeDispatch(&stats, false, &dry_rec, null, false, 0, false, &profiler);
    try t.expectEqual(@as(u32, 6), sched.rec.next_level);
    sched.rec.gate = null;

    // Dispatch 3: back on inline fast path after spill + clear.
    sched.bind(p, &tensors[18], 0, false, false, null);
    sched.bindOut(p, &tensors[0], 1, false, false, null);
    try t.expectEqual(@as(usize, 0), sched.next_in.spill.items.len);
    try t.expectEqual(@as(usize, 2), sched.next_in.count());
    try t.expectEqual(@as(usize, 20), sched.pass_binds.items.len);
    sched.beforeDispatch(&stats, false, &dry_rec, null, false, 0, false, &profiler);
    // RAW on stores[18] (lev 2) and WAR on stores[0] (read at lev 2) => lev 3 => next_level = 6.
    try t.expectEqual(@as(u32, 6), sched.rec.next_level);
    sched.rec.gate = &gate;
    sched.discardOpenPass(p, null);
    try t.expect(sched.rec.gate == null and sched.rec.grids == .idle and sched.no_kick_depth == 0);
}

test "pass Scheduler preserves bind_seq dedup across arena spare reuse, discardOpenPass rollback, and disjoint-to-whole upgrade" {
    const t = std.testing;
    var stores: [24]Store = undefined;
    var tensors: [24]Tensor = undefined;
    for (&stores, &tensors, 0..) |*s, *ten, i| {
        s.* = makeTestStore(i, .held);
        ten.* = .{
            .store = s,
            .offset = 0,
            .dtype = .float32,
            .ndim = 1,
            .shape = .{ 16, 0, 0, 0, 0, 0, 0, 0 },
            .strides = .{ 1, 0, 0, 0, 0, 0, 0, 0 },
        };
    }

    var sched: Scheduler = .{};
    defer {
        sched.next_in.deinit(gpa);
        sched.next_out.deinit(gpa);
        sched.pass_binds.deinit(gpa);
        sched.pass_writes.deinit(gpa);
    }
    var stats: Stats = .{};
    var profiler: KernelProfiler = .{};
    var dry_rec: metal.Recorder = .{};
    const p: metal.Pass = .{ .cmd = null, .encoder = null, .rec = &sched.rec };

    // (a) ar.spare-style reuse within one open pass: seq resets to 0 while bind_seq stays sched.seq.
    sched.bind(p, &tensors[0], 0, false, false, null);
    try t.expectEqual(@as(usize, 1), sched.pass_binds.items.len);
    try t.expectEqual(sched.seq, stores[0].seq);
    try t.expectEqual(sched.seq, stores[0].bind_seq);
    sched.beforeDispatch(&stats, false, &dry_rec, null, false, 0, false, &profiler);

    // Simulate arenaStore() popping stores[0] from ar.spare: seq resets to 0, bind_seq is preserved.
    const saved_bind_seq = stores[0].bind_seq;
    stores[0] = makeTestStore(0, .held);
    stores[0].bind_seq = saved_bind_seq;
    try t.expectEqual(PassSeq.none, stores[0].seq);
    try t.expectEqual(sched.seq, stores[0].bind_seq);

    // Re-binding recycled stores[0] in the same pass updates seq without appending a duplicate to pass_binds.
    sched.bind(p, &tensors[0], 0, false, false, null);
    try t.expectEqual(sched.seq, stores[0].seq);
    try t.expectEqual(@as(usize, 1), sched.pass_binds.items.len);
    sched.beforeDispatch(&stats, false, &dry_rec, null, false, 0, false, &profiler);

    // discardOpenPass rollback resets bind_seq=0, seq=seq-|1, and levels so re-binding on the same sched.seq re-adds cleanly.
    sched.resetDiscardedPassBinds();
    try t.expectEqual(@as(usize, 0), sched.pass_binds.items.len);
    try t.expectEqual(PassSeq.none, stores[0].seq);
    try t.expectEqual(PassSeq.none, stores[0].bind_seq);
    try t.expectEqual(PassSeq.none, stores[0].lev_seq);
    sched.bind(p, &tensors[0], 0, false, false, null);
    try t.expectEqual(@as(usize, 1), sched.pass_binds.items.len);
    try t.expectEqual(sched.seq, stores[0].bind_seq);
    sched.beforeDispatch(&stats, false, &dry_rec, null, false, 0, false, &profiler);

    // (b) Same store bound bindOutDisjoint FIRST, then bindOut SECOND in the SAME dispatch:
    // must upgrade to a whole write (lev_whole == lev, lev_read == 0) with no duplicate pass_binds/pass_writes.
    sched.bindOutDisjoint(p, &tensors[1], 0, false, false, null);
    try t.expectEqual(@as(usize, 0), sched.next_in.count());
    try t.expectEqual(@as(usize, 1), sched.next_out.count());
    try t.expect(sched.pass_writes.contains(&stores[1]));
    sched.bindOut(p, &tensors[1], 1, false, false, null);
    try t.expectEqual(@as(usize, 1), sched.next_in.count());
    try t.expectEqual(@as(usize, 1), sched.next_out.count());
    try t.expectEqual(@as(usize, 2), sched.pass_binds.items.len);
    try t.expectEqual(@as(usize, 1), sched.pass_writes.count());
    sched.beforeDispatch(&stats, false, &dry_rec, null, false, 0, false, &profiler);
    try t.expectEqual(@as(u32, 1), stores[1].lev_write);
    try t.expectEqual(@as(u32, 1), stores[1].lev_whole);
    try t.expectEqual(@as(u32, 0), stores[1].lev_read);

    // (c) Mixed interleaved whole/disjoint outputs across out_is_whole bits 0..15 AND spilled indices >= 16:
    // even output indices (0, 2, ..., 20) are whole writes (bindOut); odd indices (1, 3, ..., 21) are disjoint (bindOutDisjoint).
    for (0..22) |idx| {
        const s_idx = idx + 2;
        if ((idx & 1) == 0) {
            sched.bindOut(p, &tensors[s_idx], idx, false, false, null);
        } else {
            sched.bindOutDisjoint(p, &tensors[s_idx], idx, false, false, null);
        }
    }
    try t.expectEqual(@as(usize, 11), sched.next_in.count());
    try t.expectEqual(@as(usize, 22), sched.next_out.count());
    sched.beforeDispatch(&stats, false, &dry_rec, null, false, 0, false, &profiler);
    for (0..22) |idx| {
        const s_idx = idx + 2;
        try t.expectEqual(@as(u32, 1), stores[s_idx].lev_write);
        if ((idx & 1) == 0) {
            try t.expectEqual(@as(u32, 1), stores[s_idx].lev_whole);
            try t.expectEqual(@as(u32, 0), stores[s_idx].lev_read);
        } else {
            try t.expectEqual(@as(u32, 0), stores[s_idx].lev_whole);
        }
    }
}

test "pass Scheduler pools Metal 3 fences safely across overlapping passes and elides MTLFence on Metal 4" {
    const t = std.testing;
    const dev = metal.device() catch return error.SkipZigTest;

    var sched: Scheduler = .{};
    var stats: Stats = .{};
    var profiler: KernelProfiler = .{};
    var refused_fill: RefusedFill = .{};
    var retired: std.ArrayList(*Store) = .empty;
    var mapped_counters: storage.MappedCounters = .{};
    const env: ExecEnv = .{
        .dev = dev,
        .stats = &stats,
        .narrow_mode = false,
        .pass_bounds = .{},
        .phase = 0,
        .rdma_cfg = null,
        .use_input_coherent = false,
        .rdma_cb_stride = 0,
        .refused_fill = &refused_fill,
        .counters = null,
        .profiler = &profiler,
        .retired = &retired,
        .mapped_counters = &mapped_counters,
    };
    defer {
        sched.syncState(env) catch {};
        sched.releaseFencePool();
        for (sched.untimed.items) |u| u.cmd.release();
        sched.untimed.deinit(gpa);
        sched.flying.deinit(gpa);
        sched.next_in.deinit(gpa);
        sched.next_out.deinit(gpa);
        sched.pass_binds.deinit(gpa);
        sched.pass_writes.deinit(gpa);
        sched.pass_mapped.deinit(gpa);
        sched.writers.deinit(gpa);
        sched.rec.cmds.deinit(std.heap.c_allocator);
        sched.rec.binds.deinit(std.heap.c_allocator);
        sched.rec.byte_recs.deinit(std.heap.c_allocator);
        sched.rec.arena.deinit(std.heap.c_allocator);
        sched.rec.order.deinit(std.heap.c_allocator);
        sched.rec.counts.deinit(std.heap.c_allocator);
        retired.deinit(gpa);
    }

    // Two flying passes suppress the cold ramp. Even with the ramp disabled,
    // the wide bound must hand over the third pass before another dispatch.
    for (0..2) |_| {
        _ = try sched.openPass(env, false);
        try sched.submit(env);
    }
    _ = try sched.openPass(env, false);
    sched.kick_after = std.math.maxInt(u32);
    sched.pass_dispatches = 512;
    _ = try sched.openPass(env, false);
    try t.expectEqual(@as(usize, 3), sched.flying.items.len);
    try t.expectEqual(@as(u32, 0), sched.pass_dispatches);
    try sched.submit(env);
    try t.expectEqual(@as(usize, 4), sched.flying.items.len);

    if (dev.metal4Active()) {
        // Metal 4 uses queue-stage barriers: zero MTLFence handles allocated or pooled.
        for (sched.flying.items) |f| try t.expectEqual(@as(metal.id, null), f.fence.raw);
        try sched.syncState(env);
        try t.expectEqual(@as(usize, 0), sched.free_fences_n);
        try t.expectEqual(@as(usize, 0), sched.retiring_len);
        // Untimed Metal 4 passes are recycled immediately instead of queuing in `untimed`.
        try t.expectEqual(@as(usize, 0), sched.untimed.items.len);
        return;
    }

    // Metal 3: waiting on pass 1 while passes 2..4 still fly must hold pass 1's fence in retiring_fences
    // (or move it to free_fences once all 4 complete) — never prematurely releasing while newer CBs may wait on it.
    try sched.waitFor(PassSeq.from(1), env);
    try t.expect(sched.free_fences_n + sched.retiring_len >= 1);
    try sched.syncState(env);
    try t.expectEqual(@as(usize, 0), sched.retiring_len);
    const pooled_after_drain = sched.free_fences_n;
    try t.expectEqual(@as(usize, 4), pooled_after_drain);

    // Subsequent 4 passes must reuse the 4 pooled fences (no pool growth).
    for (0..4) |_| {
        _ = try sched.openPass(env, false);
        try sched.submit(env);
    }
    try t.expectEqual(@as(usize, 0), sched.free_fences_n);
    try sched.syncState(env);
    try t.expectEqual(@as(usize, 0), sched.retiring_len);
    try t.expectEqual(pooled_after_drain, sched.free_fences_n);
}

test "pass Scheduler readGpuSpans immediately releases errored zero-span Metal 4 feedback without wedging untimed" {
    const t = std.testing;
    const dev = metal.device() catch return error.SkipZigTest;
    if (!dev.metal4Active()) return error.SkipZigTest;

    var sched: Scheduler = .{};
    var stats: Stats = .{};
    var profiler: KernelProfiler = .{};
    defer {
        for (sched.untimed.items) |u| u.cmd.release();
        sched.untimed.deinit(gpa);
    }

    // Commit two profiled Metal 4 passes: mark the first as having a feedback error with zero timestamps,
    // and leave the second healthy with real GPU timestamps.
    var rec: metal.Recorder = .{};
    defer {
        rec.cmds.deinit(std.heap.c_allocator);
        rec.binds.deinit(std.heap.c_allocator);
        rec.byte_recs.deinit(std.heap.c_allocator);
        rec.arena.deinit(std.heap.c_allocator);
        rec.order.deinit(std.heap.c_allocator);
        rec.counts.deinit(std.heap.c_allocator);
    }
    var p1 = dev.beginConcurrent(&rec);
    p1.ensureEncoder();
    const c1 = p1.commitWithTiming(true);
    {
        errdefer c1.release();
        c1.waitDone();
        c1.setTestFeedbackError("simulated MTL4 commit error");
        try sched.untimed.append(gpa, .{ .cmd = c1, .phase = 0, .kernels = .{} });
    }

    var p2 = dev.beginConcurrent(&rec);
    p2.ensureEncoder();
    const c2 = p2.commitWithTiming(true);
    {
        errdefer c2.release();
        c2.waitDone();
        // Synchronize c2's FeedbackBox so its timestamps are populated.
        try t.expect(!c2.failed());
        try sched.untimed.append(gpa, .{ .cmd = c2, .phase = 0, .kernels = .{} });
    }

    // Seed a prior gpu_last_end before c2 to confirm the errored pass resets gpu_last_end
    // instead of attributing the faulted pass's duration as a GPU idle gap before c2.
    const c2_span = c2.gpuSpan();
    if (c2_span[0] > 0.01) sched.gpu_last_end = c2_span[0] - 0.01;

    // Even with a large backlog (64), the errored zero-span pass must be released immediately instead of
    // wedging at index 0 and blocking the healthy pass behind it.
    sched.readGpuSpans(&stats, &profiler, 64);
    try t.expectEqual(@as(usize, 0), sched.untimed.items.len);
    try t.expectEqual(@as(u64, 0), stats.gpu_untimed);
    try t.expectEqual(@as(u64, 0), stats.gpu_gap_ns);
}

test "pass Scheduler.waitUpto runs full recovery when a piggybacked ended pass fails and keeps untimed clean" {
    const t = std.testing;
    const dev = metal.device() catch return error.SkipZigTest;
    if (!dev.metal4Active()) return error.SkipZigTest;

    var sched: Scheduler = .{};
    var stats: Stats = .{};
    var profiler: KernelProfiler = .{};
    var refused_fill: RefusedFill = .{};
    var retired: std.ArrayList(*Store) = .empty;
    var mapped_counters: storage.MappedCounters = .{};
    var gpu_done_word: std.atomic.Value(u32) = .init(0);
    var rdma_done_word: std.atomic.Value(u32) = .init(0);
    var rdma_tail_seq: std.atomic.Value(u64) = .init(0);
    var epoch_base: std.atomic.Value(u64) = .init(0);
    var counter_bytes: [storage.counter_words * 4]u8 = @splat(0xA5);
    var counter_store: Store = .{
        .buffer = .{ .raw = null },
        .at = 0,
        .ptr = &counter_bytes,
        .len = counter_bytes.len,
        .origin = .held,
    };
    var counter_ten: Tensor = .{
        .store = &counter_store,
        .offset = 0,
        .dtype = .uint32,
        .ndim = 1,
        .shape = .{ storage.counter_words, 0, 0, 0, 0, 0, 0, 0 },
        .strides = .{ 1, 0, 0, 0, 0, 0, 0, 0 },
    };
    const Ctx = struct {
        discard_calls: usize = 0,
        wait_calls: usize = 0,
        fn discard(raw: *anyopaque, _: u64) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            self.discard_calls += 1;
        }
        fn wait(raw: *anyopaque, _: u64) err_name.Result(void) {
            const self: *@This() = @ptrCast(@alignCast(raw));
            self.wait_calls += 1;
            return .of({});
        }
    };
    var ctx: Ctx = .{};
    const rdma_cfg: RdmaSync = .{
        .gpu_done_buf = .{ .raw = null },
        .rdma_done_buf = .{ .raw = null },
        .gpu_done_ptr = &gpu_done_word,
        .rdma_done_ptr = &rdma_done_word,
        .rdma_done_seq = &rdma_tail_seq,
        .fence_epoch_base = &epoch_base,
        .fence_wait = .{ .raw = null, .max_threads = 1 },
        .input_coherent = .{ .raw = null, .max_threads = 1 },
        .fence_update = .{ .raw = null, .max_threads = 1 },
        .wait_fn = Ctx.wait,
        .discard_fn = Ctx.discard,
        .ctx = &ctx,
    };
    const env: ExecEnv = .{
        .dev = dev,
        .stats = &stats,
        .narrow_mode = false,
        .pass_bounds = .{},
        .phase = 0,
        .rdma_cfg = rdma_cfg,
        .use_input_coherent = false,
        .rdma_cb_stride = 0,
        .refused_fill = &refused_fill,
        .counters = &counter_ten,
        .profiler = &profiler,
        .retired = &retired,
        .mapped_counters = &mapped_counters,
    };
    defer {
        sched.syncState(env) catch {};
        sched.releaseFencePool();
        for (sched.untimed.items) |u| u.cmd.release();
        sched.untimed.deinit(gpa);
        sched.flying.deinit(gpa);
        sched.next_in.deinit(gpa);
        sched.next_out.deinit(gpa);
        sched.pass_binds.deinit(gpa);
        sched.pass_writes.deinit(gpa);
        sched.pass_mapped.deinit(gpa);
        sched.writers.deinit(gpa);
        sched.rec.cmds.deinit(std.heap.c_allocator);
        sched.rec.binds.deinit(std.heap.c_allocator);
        sched.rec.byte_recs.deinit(std.heap.c_allocator);
        sched.rec.arena.deinit(std.heap.c_allocator);
        sched.rec.order.deinit(std.heap.c_allocator);
        sched.rec.counts.deinit(std.heap.c_allocator);
        retired.deinit(gpa);
    }

    // Commit 3 profiled passes (seq 1, 2, 3), wait for GPU completion, then mark piggybacked pass 2
    // as timed_out (simulating a failure on f.seq > upto) before calling waitForKeepWarm(1).
    for (0..3) |_| {
        _ = try sched.openPass(env, false);
        sched.pass_kernels.n = 1; // forces want_timing = true so slot.fb != null
        try sched.submit(env);
    }
    try t.expectEqual(@as(usize, 3), sched.flying.items.len);
    for (sched.flying.items) |f| f.cmd.waitDone();
    _ = try sched.openPass(env, false);
    // Simulate a failed/timed-out piggybacked pass (seq 2 > upto=1) while pass 3 is also flying.
    sched.flying.items[1].cmd.m4.?.timed_out = true;
    sched.kick_after = 64;
    sched.burst = true;
    sched.rdma.rdma_seq_submitted = RdmaSeq.from(5);

    try t.expectError(error.MetalCommand, sched.waitForKeepWarm(PassSeq.from(1), env));
    try t.expect(sched.pass == null);
    // Full recovery MUST have run: RDMA cancel + wait, all 3 flying drained, counters zeroed, cold kick reset,
    // and zero timed-out/failed passes appended to `untimed`.
    try t.expectEqual(@as(usize, 1), ctx.discard_calls);
    try t.expectEqual(@as(usize, 1), ctx.wait_calls);
    try t.expectEqual(@as(u32, 5), gpu_done_word.load(.acquire));
    try t.expectEqual(@as(u32, 5), rdma_done_word.load(.acquire));
    try t.expectEqual(@as(usize, 0), sched.flying.items.len);
    try t.expectEqual(PassSeq.from(3), sched.done);
    try t.expectEqual(kick_first, sched.kick_after);
    try t.expect(!sched.burst);
    try t.expectEqual(@as(usize, 0), sched.untimed.items.len);
    for (counter_bytes) |b| try t.expectEqual(@as(u8, 0), b);
}

test "RdmaSync.stageSlice enforces size/alignment bounds and Scheduler.recordHostSyncedRdma tracks watermarks" {
    const t = std.testing;
    var stage_mem: [4 * 64]u8 align(16) = @splat(0);
    var dummy_gpu: std.atomic.Value(u32) = .init(0);
    var dummy_rdma: std.atomic.Value(u32) = .init(0);
    const noopWait = struct {
        fn f(_: *anyopaque, _: u64) err_name.Result(void) {
            return .of({});
        }
    }.f;
    var dummy_ctx: u8 = 0;

    const rs: RdmaSync = .{
        .gpu_done_buf = .{ .raw = null },
        .rdma_done_buf = .{ .raw = null },
        .gpu_done_ptr = &dummy_gpu,
        .rdma_done_ptr = &dummy_rdma,
        .fence_wait = .{ .raw = null, .max_threads = 1 },
        .input_coherent = .{ .raw = null, .max_threads = 1 },
        .fence_update = .{ .raw = null, .max_threads = 1 },
        .stage_copy = .{ .raw = null, .max_threads = 256 },
        .stage_buf = .{ .raw = null },
        .stage_ptr = &stage_mem,
        .stage_slots = 4,
        .stage_slot_bytes = 64,
        .wait_fn = noopWait,
        .ctx = &dummy_ctx,
    };

    var src_store = makeTestStore(0, .held);
    var dst_store = makeTestStore(1, .held);
    var src_t: Tensor = .{
        .store = &src_store,
        .offset = 0,
        .dtype = .uint8,
        .ndim = 1,
        .shape = .{ 31, 0, 0, 0, 0, 0, 0, 0 },
        .strides = .{ 1, 0, 0, 0, 0, 0, 0, 0 },
    };
    var dst_t = src_t;
    dst_t.store = &dst_store;

    // Aligned non-multiple-of-4 size fits and maps to seq % 4.
    const sl1 = rs.stageSlice(&src_t, RdmaSeq.from(5)).?;
    try t.expectEqual(@as(usize, 1), sl1.slot);
    try t.expectEqual(@as(usize, 64), sl1.offset);
    try t.expectEqual(@intFromPtr(&stage_mem) + 64, @intFromPtr(sl1.ptr));

    // Unaligned source byte offset is rejected (falls back to host-synced path).
    src_t.offset = 2;
    try t.expectEqual(@as(?RdmaSync.StageSlice, null), rs.stageSlice(&src_t, RdmaSeq.from(5)));
    src_t.offset = 0;

    // Non-contiguous tensors are rejected: the staging kernel copies one flat byte run.
    var strided_t = src_t;
    strided_t.shape[0] = 16;
    strided_t.strides[0] = 2;
    strided_t.refreshRowContiguous();
    try t.expectEqual(@as(?RdmaSync.StageSlice, null), rs.stageSlice(&strided_t, RdmaSeq.from(5)));
    var rows_t = src_t;
    rows_t.ndim = 2;
    rows_t.shape[0] = 4;
    rows_t.shape[1] = 4;
    rows_t.strides[0] = 8; // row stride wider than the inner dim
    rows_t.strides[1] = 1;
    rows_t.refreshRowContiguous();
    try t.expectEqual(@as(?RdmaSync.StageSlice, null), rs.stageSlice(&rows_t, RdmaSeq.from(5)));
    rows_t.strides[0] = 4; // dense rows are fine
    rows_t.refreshRowContiguous();
    try t.expect(rs.stageSlice(&rows_t, RdmaSeq.from(5)) != null);

    // A slot size that is not a multiple of 4 or a misaligned staging base is rejected.
    var odd_slot = rs;
    odd_slot.stage_slot_bytes = 62;
    try t.expectEqual(@as(?RdmaSync.StageSlice, null), odd_slot.stageSlice(&src_t, RdmaSeq.from(5)));
    var odd_ptr = rs;
    odd_ptr.stage_ptr = @as([*]u8, &stage_mem) + 2;
    try t.expectEqual(@as(?RdmaSync.StageSlice, null), odd_ptr.stageSlice(&src_t, RdmaSeq.from(5)));

    // Oversized tensor (> stage_slot_bytes) is rejected.
    src_t.shape[0] = 65;
    try t.expectEqual(@as(?RdmaSync.StageSlice, null), rs.stageSlice(&src_t, RdmaSeq.from(5)));

    // Zero-length tensor is rejected.
    src_t.shape[0] = 0;
    try t.expectEqual(@as(?RdmaSync.StageSlice, null), rs.stageSlice(&src_t, RdmaSeq.from(5)));

    // recordHostSyncedRdma records both store RDMA fences and scheduler watermarks.
    var sched: Scheduler = .{};
    sched.recordHostSyncedRdma(&src_t, &dst_t, RdmaSeq.from(9));
    try t.expectEqual(RdmaSeq.from(9), src_store.rdma.get().read_seq);
    try t.expectEqual(RdmaSeq.from(9), dst_store.rdma.get().write_seq);
    try t.expectEqual(RdmaSeq.from(9), sched.rdma.rdma_seq_submitted);
    try t.expectEqual(RdmaSeq.from(9), sched.rdma.rdma_pending_src_rdma_seq);
}

test "pass Scheduler recovers a stalled wait, drains timing, and switches to Metal 3 fences" {
    const t = std.testing;
    const dev = metal.device() catch return error.SkipZigTest;

    const queues = try metal.TestQueues.install();
    defer queues.restore();
    var sched: Scheduler = .{};
    var stats: Stats = .{};
    var profiler: KernelProfiler = .{};
    var refused_fill: RefusedFill = .{};
    var retired: std.ArrayList(*Store) = .empty;
    var mapped_counters: storage.MappedCounters = .{};
    const env: ExecEnv = .{
        .dev = dev,
        .stats = &stats,
        .narrow_mode = false,
        .pass_bounds = .{},
        .phase = 0,
        .rdma_cfg = null,
        .use_input_coherent = false,
        .rdma_cb_stride = 0,
        .refused_fill = &refused_fill,
        .counters = null,
        .profiler = &profiler,
        .retired = &retired,
        .mapped_counters = &mapped_counters,
    };
    defer {
        sched.syncState(env) catch {};
        sched.releaseFencePool();
        for (sched.untimed.items) |u| u.cmd.release();
        sched.untimed.deinit(gpa);
        sched.flying.deinit(gpa);
        sched.next_in.deinit(gpa);
        sched.next_out.deinit(gpa);
        sched.pass_binds.deinit(gpa);
        sched.pass_writes.deinit(gpa);
        sched.pass_mapped.deinit(gpa);
        sched.writers.deinit(gpa);
        sched.rec.cmds.deinit(std.heap.c_allocator);
        sched.rec.binds.deinit(std.heap.c_allocator);
        sched.rec.byte_recs.deinit(std.heap.c_allocator);
        sched.rec.arena.deinit(std.heap.c_allocator);
        sched.rec.order.deinit(std.heap.c_allocator);
        sched.rec.counts.deinit(std.heap.c_allocator);
        retired.deinit(gpa);
    }

    metal.TestQueues.unhealthy(true);
    defer metal.TestQueues.unhealthy(false);
    try t.expectError(error.MetalCommand, sched.openPass(env, false));
    try t.expect(sched.pass == null);
    metal.TestQueues.unhealthy(false);

    // A real unprofiled command has a zero span. Backlog 64 would keep it.
    const pending = dev.begin().commit();
    pending.waitDone();
    try sched.untimed.append(gpa, .{ .cmd = pending, .phase = 0, .kernels = .{} });
    sched.readGpuSpans(&stats, &profiler, 64);
    try t.expectEqual(@as(usize, 1), sched.untimed.items.len);

    _ = try sched.openPass(env, false);
    try sched.submit(env);
    const failed = sched.flying.items[0];
    try t.expect(failed.fence.raw == null);
    failed.cmd.waitDone();
    _ = try sched.openPass(env, false);
    failed.cmd.m4.?.timed_out = true;
    metal.TestQueues.stall();
    try t.expectEqualStrings("metal_queue_stalled", metal.healthFault().?);
    try t.expectError(error.MetalCommand, sched.waitFor(failed.seq, env));
    try t.expect(sched.pass == null and sched.flying.items.len == 0);
    try t.expectEqual(@as(usize, 0), sched.untimed.items.len);
    try t.expectEqual(@as(u64, 1), stats.gpu_untimed);
    try t.expect(metal.healthFault() == null);

    try metal.TestQueues.fallback();
    _ = try sched.openPass(env, false);
    try sched.submit(env);
    try t.expect(sched.flying.items[0].fence.raw != null);
    try sched.syncState(env);
    try t.expectEqual(@as(usize, 1), sched.free_fences_n);
}

test "NoCopy commit-before-unmap: freeAlias, releaseMappedSlab, and batched drainRetired commit residency before unmap" {
    const t = std.testing;
    const Ev = enum { commit, unmap };
    const Log = struct {
        var events: [16]Ev = undefined;
        var len: usize = 0;
        fn reset() void {
            len = 0;
        }
        fn onCommit() void {
            if (len < events.len) {
                events[len] = .commit;
                len += 1;
            }
        }
        fn onUnmap(_: ?*anyopaque) callconv(.c) void {
            if (len < events.len) {
                events[len] = .unmap;
                len += 1;
            }
        }
    };
    const prev_hook = metal.setCommitResidentHookForTest(&Log.onCommit);
    defer _ = metal.setCommitResidentHookForTest(prev_hook);

    const NoopHooks = struct {
        pub fn removeWriter(_: @This(), _: *Store) void {}
        pub fn releaseTailBorrow(_: @This(), _: *storage.ArenaHandle) void {}
    };

    var counters: storage.MappedCounters = .{};
    var stats: Stats = .{};
    var dummy_byte: u8 = 0;

    // 1. Direct `freeAlias`: must commit residency removal BEFORE calling unmap.
    Log.reset();
    stats.mapped_bytes = 4096;
    const st1 = try gpa.create(Store);
    st1.* = .{
        .buffer = .{ .raw = null },
        .at = 0,
        .ptr = @ptrCast(&dummy_byte),
        .len = 4096,
        .origin = .{ .mapped = .{ .payload = null, .release = &Log.onUnmap } },
    };
    storage.MappedStorage.freeAlias(&counters, &stats, st1, NoopHooks{});
    try t.expectEqualSlices(Ev, &.{ .commit, .unmap }, Log.events[0..Log.len]);
    try t.expectEqual(@as(u64, 0), stats.mapped_bytes);

    // 2. `releaseMappedSlab`: non-final ref does nothing; final ref commits BEFORE unmap.
    Log.reset();
    stats.mapped_bytes = 8192;
    const slab = try gpa.create(storage.MappedSlab);
    slab.* = .{
        .buffer = .{ .raw = null },
        .ptr = @ptrCast(&dummy_byte),
        .len = 8192,
        .payload = null,
        .release_fn = &Log.onUnmap,
        .refs = .init(2),
    };
    storage.MappedStorage.releaseMappedSlab(slab, &counters, &stats);
    try t.expectEqual(@as(usize, 0), Log.len);
    storage.MappedStorage.releaseMappedSlab(slab, &counters, &stats);
    try t.expectEqualSlices(Ev, &.{ .commit, .unmap }, Log.events[0..Log.len]);
    try t.expectEqual(@as(u64, 0), stats.mapped_bytes);

    // 3. `Scheduler.drainRetired`: batches 3 ready aliases into ONE `commitResident()` BEFORE all 3 unmaps,
    // while keeping 1 still-live alias (`seq > sched.done`) retired and un-freed.
    Log.reset();
    var sched: Scheduler = .{ .done = PassSeq.from(5), .seq = PassSeq.from(7) };
    var profiler: KernelProfiler = .{};
    var refused_fill: RefusedFill = .{};
    var retired: std.ArrayList(*Store) = .empty;
    defer {
        for (retired.items) |st| gpa.destroy(st);
        retired.deinit(gpa);
        sched.writers.deinit(gpa);
    }
    var fake_dev: metal.Device = .{ .raw = null, .queue = null };
    const env: ExecEnv = .{
        .dev = &fake_dev,
        .stats = &stats,
        .narrow_mode = false,
        .pass_bounds = .{},
        .phase = 0,
        .rdma_cfg = null,
        .use_input_coherent = false,
        .rdma_cb_stride = 0,
        .refused_fill = &refused_fill,
        .counters = null,
        .profiler = &profiler,
        .retired = &retired,
        .mapped_counters = &counters,
    };
    stats.mapped_bytes = 4 * 4096;
    for ([_]u64{ 3, 4, 6, 5 }) |seq_val| {
        const st = try gpa.create(Store);
        st.* = .{
            .buffer = .{ .raw = null },
            .at = 0,
            .ptr = @ptrCast(&dummy_byte),
            .len = 4096,
            .seq = PassSeq.from(seq_val),
            .origin = .{ .mapped = .{ .payload = null, .release = &Log.onUnmap } },
        };
        try retired.append(gpa, st);
    }
    sched.drainRetired(env);
    try t.expectEqualSlices(Ev, &.{ .commit, .unmap, .unmap, .unmap }, Log.events[0..Log.len]);
    try t.expectEqual(@as(usize, 1), retired.items.len);
    try t.expectEqual(PassSeq.from(6), retired.items[0].seq);
    try t.expectEqual(@as(u64, 4096), stats.mapped_bytes);
}

test "waitUpto timeout safety: computeDoneAdvance never advances done past uncompleted timed-out pass" {
    const t = std.testing;
    // 1. Normal completion advances `done` to `done_to`.
    const ok = Scheduler.computeDoneAdvance(.none, null, PassSeq.from(4), PassSeq.from(3), false, null);
    try t.expectEqual(PassSeq.from(3), ok.done);
    try t.expectEqual(@as(?PassSeq, null), ok.timeout_cap);
    try t.expect(!ok.has_uncompleted_timeout);

    // 2. GPU error where all flying passes actually completed advances `done` to `seq - 1`.
    const err_completed = Scheduler.computeDoneAdvance(.none, null, PassSeq.from(4), PassSeq.from(1), true, null);
    try t.expectEqual(PassSeq.from(3), err_completed.done);
    try t.expectEqual(@as(?PassSeq, null), err_completed.timeout_cap);
    try t.expect(!err_completed.has_uncompleted_timeout);

    // 3. Uncompleted Metal 4 timeout on pass 2 (passes 1..3 flying): `done` MUST stop at 1 and latch `timeout_cap = 1`.
    const timed_out = Scheduler.computeDoneAdvance(.none, null, PassSeq.from(4), PassSeq.from(1), true, PassSeq.from(2));
    try t.expectEqual(PassSeq.from(1), timed_out.done);
    try t.expectEqual(@as(?PassSeq, PassSeq.from(1)), timed_out.timeout_cap);
    try t.expect(timed_out.has_uncompleted_timeout);

    // 4. Subsequent sync/wait while `timeout_cap = 1` is still active MUST keep `done` clamped at 1.
    const still_wedged = Scheduler.computeDoneAdvance(timed_out.done, timed_out.timeout_cap, PassSeq.from(6), PassSeq.from(5), false, null);
    try t.expectEqual(PassSeq.from(1), still_wedged.done);
    try t.expectEqual(@as(?PassSeq, PassSeq.from(1)), still_wedged.timeout_cap);
    try t.expect(!still_wedged.has_uncompleted_timeout);

    // 5. Once `timeout_cap` clears (`!metal.hasInFlightTimeout()`), `done` advances normally.
    const cleared = Scheduler.computeDoneAdvance(still_wedged.done, null, PassSeq.from(6), PassSeq.from(5), false, null);
    try t.expectEqual(PassSeq.from(5), cleared.done);
    try t.expectEqual(@as(?PassSeq, null), cleared.timeout_cap);
}

test "pass Scheduler: repeat protects inputs and outputs through last replay" {
    var sched: Scheduler = .{};
    var src = makeTestStore(0, .held);
    var dst = makeTestStore(1, .held);
    sched.setRepeat(64);
    sched.rec.next_level = 2 * sched.dispatchLevelOf(&.{&src}, &.{&dst});
    for (1..64) |_| sched.doubledLevel();
    sched.setRepeat(1);
    const next = 2 * sched.dispatchLevelOf(&.{ &dst, &src }, &.{&src});
    try std.testing.expect(next > sched.rec.next_level);
}

test "pass Scheduler: repeat charges physical dispatches to pass limits and telemetry" {
    var sched: Scheduler = .{};
    var stats: Stats = .{};
    var profiler: KernelProfiler = .{};
    var dry: metal.Recorder = .{};
    sched.setRepeat(64);
    sched.beforeDispatch(&stats, false, &dry, null, false, 0, false, &profiler);
    try std.testing.expectEqual(64, sched.pass_dispatches);
    sched.setRepeat(1);
    sched.beforeDispatch(&stats, false, &dry, null, false, 0, false, &profiler);
    try std.testing.expectEqual(65, stats.dispatches);
}

test "pass Scheduler: drainRetired preserves live stores appended by re-entrant MappedRelease during >64 batch flush" {
    const t = std.testing;
    const Hook = struct {
        var retired_ptr: *std.ArrayList(*Store) = undefined;
        var live_store: *Store = undefined;
        var injected: bool = false;
        var unmap_calls: usize = 0;

        fn onUnmap(payload: ?*anyopaque) callconv(.c) void {
            unmap_calls += 1;
            if (payload != null and !injected) {
                injected = true;
                // Re-entrant release drops another mapped store still bound by a newer GPU pass (`seq > done`).
                retired_ptr.appendAssumeCapacity(live_store);
            }
        }
    };
    Hook.injected = false;
    Hook.unmap_calls = 0;

    var counters: storage.MappedCounters = .{};
    var stats: Stats = .{};
    var sched: Scheduler = .{ .done = PassSeq.from(5), .seq = PassSeq.from(10) };
    var profiler: KernelProfiler = .{};
    var refused_fill: RefusedFill = .{};
    var retired: std.ArrayList(*Store) = .empty;
    try retired.ensureTotalCapacity(gpa, 128);
    var dummy_byte: u8 = 0;
    const live_st = try gpa.create(Store);
    live_st.* = .{
        .buffer = .{ .raw = null },
        .at = 0,
        .ptr = @ptrCast(&dummy_byte),
        .len = 4096,
        .seq = PassSeq.from(9),
        .origin = .{ .mapped = .{ .payload = null, .release = &Hook.onUnmap } },
    };
    defer {
        var found_live = false;
        for (retired.items) |st| {
            if (st == live_st) found_live = true;
            gpa.destroy(st);
        }
        if (!found_live) gpa.destroy(live_st);
        retired.deinit(gpa);
        sched.writers.deinit(gpa);
    }

    Hook.retired_ptr = &retired;
    Hook.live_store = live_st;

    const prev_hook = metal.setCommitResidentHookForTest(null);
    defer _ = metal.setCommitResidentHookForTest(prev_hook);

    var fake_dev: metal.Device = .{ .raw = null, .queue = null };
    const env: ExecEnv = .{
        .dev = &fake_dev,
        .stats = &stats,
        .narrow_mode = false,
        .pass_bounds = .{},
        .phase = 0,
        .rdma_cfg = null,
        .use_input_coherent = false,
        .rdma_cb_stride = 0,
        .refused_fill = &refused_fill,
        .counters = null,
        .profiler = &profiler,
        .retired = &retired,
        .mapped_counters = &counters,
    };

    stats.mapped_bytes = 66 * 4096;
    for (0..65) |i| {
        const st = try gpa.create(Store);
        st.* = .{
            .buffer = .{ .raw = null },
            .at = 0,
            .ptr = @ptrCast(&dummy_byte),
            .len = 4096,
            .seq = PassSeq.from(3),
            .origin = .{ .mapped = .{
                .payload = if (i == 0) @ptrCast(&dummy_byte) else null,
                .release = &Hook.onUnmap,
            } },
        };
        retired.appendAssumeCapacity(st);
    }

    sched.drainRetired(env);

    try t.expect(Hook.injected);
    try t.expectEqual(@as(usize, 65), Hook.unmap_calls);
    try t.expectEqual(@as(usize, 1), retired.items.len);
    try t.expectEqual(live_st, retired.items[0]);
}

test "pass Scheduler: active dispatch gate suppresses repeat dispatch accounting and level reservation" {
    var sched: Scheduler = .{};
    var stats: Stats = .{};
    var profiler: KernelProfiler = .{};
    var dry: metal.Recorder = .{};
    var gate_store = makeTestStore(0, .held);
    var src = makeTestStore(1, .held);
    var dst = makeTestStore(2, .held);
    var full: [3]u32 = @splat(0);
    var gate: metal.Recorder.DispatchGate = .{
        .args = gate_store.buffer,
        .base_offset = 0,
        .full = &full,
        .max_slots = 1,
        .store = &gate_store,
    };
    sched.rec.gate = &gate;
    sched.setRepeat(4);
    sched.beforeDispatch(&stats, false, &dry, null, false, 0, false, &profiler);
    try std.testing.expectEqual(@as(u64, 1), stats.dispatches);
    try std.testing.expectEqual(@as(u32, 1), sched.pass_dispatches);
    try std.testing.expectEqual(@as(u32, 1), sched.pass_level_hi);
    try std.testing.expectEqual(@as(u32, 1), sched.dispatchLevelOf(&.{&src}, &.{&dst}));
    try std.testing.expectEqual(@as(u32, 1), sched.pass_level_hi);
}

test "UBUG-071: RdmaState.hasPendingRdma, drainBeforeRdmaChange, and encodeSignal guard" {
    const t = std.testing;
    var rdma: RdmaState = .{};
    try t.expect(!rdma.hasPendingRdma());
    rdma.pass_wait_rdma = RdmaSeq.from(2);
    try t.expect(rdma.hasPendingRdma());
    rdma.gpu_waited_rdma = RdmaSeq.from(2);
    try t.expect(!rdma.hasPendingRdma());
    rdma.pass_rdma_ops = 1;
    try t.expect(rdma.hasPendingRdma());
    rdma.pass_rdma_ops = 0;
    rdma.stage_slot_seq[0] = RdmaSeq.from(5);
    try t.expect(rdma.hasPendingRdma());
    rdma.reset();
    try t.expect(!rdma.hasPendingRdma());

    // drainBeforeRdmaChange returns false and discards an open pass when syncState fails.
    const FailWait = struct {
        calls: usize = 0,
        discarded: u64 = 0,
        fn waitFn(ctx: *anyopaque, _: u64) err_name.Result(void) {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.calls += 1;
            return .fail(error.MetalCommand);
        }
        fn discardFn(ctx: *anyopaque, seq: u64) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.discarded = seq;
        }
    };
    var fw: FailWait = .{};
    var gpu_word = std.atomic.Value(u32).init(0);
    var rdma_word = std.atomic.Value(u32).init(0);
    const rs: RdmaSync = .{
        .gpu_done_buf = .{ .raw = null },
        .rdma_done_buf = .{ .raw = null },
        .gpu_done_ptr = &gpu_word,
        .rdma_done_ptr = &rdma_word,
        .fence_wait = .{ .raw = null, .max_threads = 1 },
        .input_coherent = .{ .raw = null, .max_threads = 1 },
        .fence_update = .{ .raw = null, .max_threads = 1 },
        .stage_buf = .{ .raw = null },
        .wait_fn = FailWait.waitFn,
        .discard_fn = FailWait.discardFn,
        .ctx = &fw,
    };
    var dev: metal.Device = .{ .raw = null, .queue = null };
    var stats: Stats = .{};
    var refused_fill: RefusedFill = .{};
    var profiler: KernelProfiler = .{};
    var retired: std.ArrayList(*Store) = .empty;
    defer retired.deinit(gpa);
    var mapped_counters: storage.MappedCounters = .{};
    const env: ExecEnv = .{
        .dev = &dev,
        .stats = &stats,
        .narrow_mode = false,
        .pass_bounds = .{},
        .phase = 0,
        .rdma_cfg = rs,
        .use_input_coherent = false,
        .rdma_cb_stride = 0,
        .refused_fill = &refused_fill,
        .counters = null,
        .profiler = &profiler,
        .retired = &retired,
        .mapped_counters = &mapped_counters,
    };
    var sched: Scheduler = .{};
    defer sched.writers.deinit(gpa);
    defer sched.pass_binds.deinit(gpa);
    defer sched.pass_writes.deinit(gpa);
    // Case A: rs.wait fails with no open pass -> returns false after invoking wait_fn.
    sched.rdma.rdma_seq_submitted = RdmaSeq.from(3);
    try t.expect(!sched.drainBeforeRdmaChange(env));
    try t.expectEqual(@as(usize, 1), fw.calls);

    // Case B: open pass fails commit/wait during drainBeforeRdmaChange -> discards & cancels RDMA.
    sched.pass = .{ .cmd = null, .encoder = null };
    sched.rdma.pass_rdma_ops = 1;
    sched.rdma.rdma_seq_submitted = RdmaSeq.from(3);
    try t.expect(!sched.drainBeforeRdmaChange(env));
    try t.expectEqual(@as(u64, 3), fw.discarded);
    try t.expect(sched.pass == null);
    try t.expectEqual(@as(u32, 0), sched.rdma.pass_rdma_ops);
    sched.flying.deinit(gpa);
    sched.flying = .empty;
    sched.untimed.deinit(gpa);
    sched.untimed = .empty;

    // submitForRdma refuses un-staged / un-flushed source when staging is configured and !use_input_coherent.
    var src_store = makeTestStore(1, .held);
    var dst_store = makeTestStore(2, .held);
    var src_t: Tensor = .{ .store = &src_store, .offset = 0, .dtype = .float32, .ndim = 1, .shape = .{ 4, 0, 0, 0, 0, 0, 0, 0 }, .strides = .{ 1, 0, 0, 0, 0, 0, 0, 0 } };
    var dst_t: Tensor = .{ .store = &dst_store, .offset = 0, .dtype = .float32, .ndim = 1, .shape = .{ 4, 0, 0, 0, 0, 0, 0, 0 }, .strides = .{ 1, 0, 0, 0, 0, 0, 0, 0 } };
    sched.pass = .{ .cmd = null, .encoder = null };
    var why: ?[]const u8 = null;
    if (sched.submitForRdma(&src_t, &dst_t, RdmaSeq.from(4), env, false, .{ .why = &why })) |_|
        return error.TestExpectedError
    else |e|
        try t.expectEqual(error.TensorUnsupported, e);
    try t.expect(sched.pass != null);
    sched.discardOpenPass(sched.pass.?, rs);
    sched.pass = null;

    // encodeSignal skips fence_update (does not call ensureEncoder/pipeline on null encoder/rec) when stage_buf is set and !use_input_coherent.
    var rec: metal.Recorder = .{};
    var open_pass: metal.Pass = .{ .cmd = null, .encoder = null, .rec = &rec };
    RdmaState.encodeSignal(&open_pass, rs, false, &src_t, RdmaSeq.from(4), false);
    try t.expectEqual(@as(usize, 0), rec.cmds.items.len);
}

test "UBUG-132: Scheduler wait-event tracking deduplicates same handle and caps at metal.m4_max_wait_events" {
    const t = std.testing;
    var sched: Scheduler = .{};
    var dummy: [metal.m4_max_wait_events + 1]u8 = @splat(0);
    for (0..metal.m4_max_wait_events) |i| {
        const ev: metal.SharedEvent = .{ .raw = @ptrCast(&dummy[i]) };
        try t.expect(sched.passHasWaitEventRoom(ev));
        sched.notePassWaitEvent(ev);
        // Re-waiting the same event deduplicates and still fits even when at capacity.
        try t.expect(sched.passHasWaitEventRoom(ev));
        sched.notePassWaitEvent(ev);
        try t.expectEqual(@as(u8, @intCast(i + 1)), sched.pass_wait_event_n);
    }
    const extra: metal.SharedEvent = .{ .raw = @ptrCast(&dummy[metal.m4_max_wait_events]) };
    try t.expect(!sched.passHasWaitEventRoom(extra));
    // Existing event still fits.
    try t.expect(sched.passHasWaitEventRoom(.{ .raw = @ptrCast(&dummy[0]) }));
}

test "ZIG-A04-S3: Scheduler.waitUpto waits on flying passes before advancing gpu_done_ptr" {
    const t = std.testing;
    var gpu_word = std.atomic.Value(u32).init(0);
    var rdma_word = std.atomic.Value(u32).init(0);
    const Hooks = struct {
        gpu_ptr: *std.atomic.Value(u32),
        rdma_ptr: *std.atomic.Value(u32),
        discard_saw_gpu: u32 = 999,
        wait_saw_gpu: u32 = 0,
        wait_saw_rdma: u32 = 0,
        fn discardFn(ctx: *anyopaque, _: u64) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.discard_saw_gpu = self.gpu_ptr.load(.acquire);
        }
        fn waitFn(ctx: *anyopaque, _: u64) err_name.Result(void) {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.wait_saw_gpu = self.gpu_ptr.load(.acquire);
            self.wait_saw_rdma = self.rdma_ptr.load(.acquire);
            return .of({});
        }
    };
    var hooks: Hooks = .{ .gpu_ptr = &gpu_word, .rdma_ptr = &rdma_word };
    const rs: RdmaSync = .{
        .gpu_done_buf = .{ .raw = null },
        .rdma_done_buf = .{ .raw = null },
        .gpu_done_ptr = &gpu_word,
        .rdma_done_ptr = &rdma_word,
        .fence_wait = .{ .raw = null, .max_threads = 1 },
        .input_coherent = .{ .raw = null, .max_threads = 1 },
        .fence_update = .{ .raw = null, .max_threads = 1 },
        .wait_fn = Hooks.waitFn,
        .discard_fn = Hooks.discardFn,
        .ctx = &hooks,
    };
    var dev: metal.Device = .{ .raw = null, .queue = null };
    var stats: Stats = .{};
    var refused_fill: RefusedFill = .{};
    var profiler: KernelProfiler = .{};
    var retired: std.ArrayList(*Store) = .empty;
    defer retired.deinit(gpa);
    var mapped_counters: storage.MappedCounters = .{};
    const env: ExecEnv = .{
        .dev = &dev,
        .stats = &stats,
        .narrow_mode = false,
        .pass_bounds = .{},
        .phase = 0,
        .rdma_cfg = rs,
        .use_input_coherent = false,
        .rdma_cb_stride = 0,
        .refused_fill = &refused_fill,
        .counters = null,
        .profiler = &profiler,
        .retired = &retired,
        .mapped_counters = &mapped_counters,
    };
    var sched: Scheduler = .{};
    defer sched.flying.deinit(gpa);
    defer sched.writers.deinit(gpa);
    defer sched.untimed.deinit(gpa);
    sched.seq = PassSeq.from(2);
    sched.done = .none;
    sched.rdma.rdma_seq_submitted = RdmaSeq.from(7);
    try sched.flying.append(gpa, .{
        .cmd = .{ .cmd = null, .m4 = null },
        .fence = .{ .raw = null },
        .seq = PassSeq.from(1),
    });
    if (sched.waitUpto(PassSeq.from(1), env, false)) |_|
        return error.TestExpectedError
    else |e|
        try t.expectEqual(error.MetalCommand, e);
    try t.expectEqual(@as(u32, 0), hooks.discard_saw_gpu);
    try t.expectEqual(@as(u32, 7), hooks.wait_saw_gpu);
    try t.expectEqual(@as(u32, 7), hooks.wait_saw_rdma);
    try t.expectEqual(@as(u32, 7), gpu_word.load(.acquire));
    try t.expectEqual(@as(u32, 7), rdma_word.load(.acquire));
}
