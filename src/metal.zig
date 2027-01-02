//! Metal from Zig through the Objective-C runtime: the GPU MLX runs on, a command queue of our own, pipelines compiled
//! once and held, and buffers over memory someone else maps. Nothing here calls MLX.
//!
//! What a caller owns that MLX did for it: a buffer outlives every command buffer that binds it (wait before the
//! release), a dispatch that reads what an earlier one wrote relies on encode order (the encoder is serial), and a
//! failed command buffer is reported at its `wait`.

const std = @import("std");
const builtin = @import("builtin");
const build_options = @import("build_options");
const log = @import("log.zig");
const timeline = @import("timeline_trace.zig");
const expectError = @import("test_expect.zig").expectError;
const split = @import("unit_split.zig");
const cooler_call = @import("cooler_call.zig");
pub const abi = @import("metal_abi.zig");

pub const id = ?*anyopaque;
const SEL = ?*anyopaque;
const NonNullSEL = *anyopaque;

extern fn sel_registerName(name: [*:0]const u8) SEL;
extern fn objc_getClass(name: [*:0]const u8) id;
extern fn object_getClass(obj: id) id;
extern fn class_getInstanceMethod(cls: id, sel: SEL) ?*anyopaque;
extern fn class_getClassMethod(cls: id, sel: SEL) ?*anyopaque;
extern fn method_getTypeEncoding(m: ?*anyopaque) ?[*:0]const u8;
extern fn objc_msgSend() void;
extern fn objc_autoreleasePoolPush() ?*anyopaque;
extern fn objc_autoreleasePoolPop(pool: ?*anyopaque) void;
extern fn MTLCreateSystemDefaultDevice() id;
extern const _NSConcreteStackBlock: [32]?*anyopaque;

const mtl_gpu_family_metal4: isize = 5002;
const mtl_stage_dispatch: usize = 1 << 27;
const mtl4_visibility_device: usize = 1 << 0;
const mtl4_counter_heap_type_timestamp: isize = 1;
// AGX allows 32 live heaps per process and 4096 timestamps per heap. Share
// disjoint ranges across queues until each owning command buffer retires.
const m4_heap_count = 32;
const m4_heap_size = 4096;
const m4_counter_heap_chunk: u32 = m4_heap_size / @bitSizeOf(u64);
var counter_mu: std.c.pthread_mutex_t = .{};
var counter_heaps: [m4_heap_count]CounterHeap = @splat(.{});

const CounterHeap = struct {
    dev: id = null,
    raw: id = null,
    used: u64 = 0,
};

const CounterChunk = struct {
    heap: *CounterHeap,
    index: u6,

    fn offset(self: CounterChunk) usize {
        return @as(usize, self.index) * m4_counter_heap_chunk;
    }

    fn acquire(dev: id) ?CounterChunk {
        _ = std.c.pthread_mutex_lock(&counter_mu);
        defer _ = std.c.pthread_mutex_unlock(&counter_mu);
        var empty: ?*CounterHeap = null;
        for (&counter_heaps) |*heap| {
            if (heap.raw == null) {
                empty = heap;
            } else if (heap.dev == dev and heap.used != std.math.maxInt(u64)) {
                const index: u6 = @intCast(@ctz(~heap.used));
                heap.used |= @as(u64, 1) << index;
                return .{ .heap = heap, .index = index };
            }
        }
        const heap = empty orelse return null;
        const pool = objc_autoreleasePoolPush();
        defer objc_autoreleasePoolPop(pool);
        const desc = send(id, send(id, objc_getClass("MTL4CounterHeapDescriptor"), "alloc", .{}), "init", .{}) orelse return null;
        defer send(void, desc, "release", .{});
        send(void, desc, "setType:", .{mtl4_counter_heap_type_timestamp});
        send(void, desc, "setCount:", .{@as(usize, m4_heap_size)});
        var ns_error: id = null;
        const raw = send(id, dev, "newCounterHeapWithDescriptor:error:", .{ desc, &ns_error }) orelse return null;
        heap.* = .{ .dev = dev, .raw = raw, .used = 1 };
        return .{ .heap = heap, .index = 0 };
    }

    fn releaseAll(chunks: []const CounterChunk) void {
        if (chunks.len == 0) return;
        _ = std.c.pthread_mutex_lock(&counter_mu);
        defer _ = std.c.pthread_mutex_unlock(&counter_mu);
        for (chunks) |chunk| {
            const heap = chunk.heap;
            heap.used &= ~(@as(u64, 1) << chunk.index);
            if (heap.used == 0) {
                send(void, heap.raw, "release", .{});
                heap.* = .{};
            }
        }
    }
};

const m4_param_align: usize = 16;
const m4_param_init_cap: usize = 64 * 1024;
/// Cached free Metal 4 command slots per queue (`M-07` cap). Must comfortably cover TP2/TP4/TP8
/// per-layer RDMA pass concurrency (DS4.1 ~81 passes, Mistral-5 ~105+ passes, plus up to 64
/// `untimed` passes under GPU tracing) so steady-state decode/verify steps never thrash
/// `createSlot()` / `slot.destroy()` / `-[MTLResidencySet commit]`. Slots are allocated lazily
/// on demand (TP1 stays at 2..8 slots), and `shrinkOversized()` caps steady-state `param_buf`
/// at `64 KiB` (`256 * 64 KiB = 16 MiB` ceiling).
const m4_max_cached_slots: usize = 256;
const m4_small_pass_shrink_streak: u8 = 8;
const m4_param_shrink_threshold: usize = 1024 * 1024;
const m4_dispatches_shrink_cap: usize = 4096;
const m4_ext_bufs_shrink_cap: usize = 256;
const m4_dispatch_batch_shrink_cap: usize = 64 * 1024;
const m4_wait_timeout_ms: u64 = 60_000;
const block_has_copy_dispose: c_int = 1 << 25;
const block_has_signature: c_int = 1 << 30;

/// Strips ObjC frame/argument byte offsets (`0`..`9`) and parameter qualifiers (`rnNoORV`) outside struct
/// names (`{...}`) from a runtime `method_getTypeEncoding` string and matches it against `expected`
/// (for example `@32@0:8@16^@24` -> `@@:@^@`).
fn canonicalEncodingMatches(raw: [*:0]const u8, expected: []const u8) bool {
    var out_i: usize = 0;
    var i: usize = 0;
    var brace_depth: usize = 0;
    while (raw[i] != 0) : (i += 1) {
        const c = raw[i];
        if (c == '{') {
            brace_depth += 1;
        } else if (c == '}') {
            brace_depth -|= 1;
        } else if (brace_depth == 0) {
            switch (c) {
                '0'...'9', 'r', 'n', 'N', 'o', 'O', 'R', 'V' => continue,
                else => {},
            }
        }
        if (out_i >= expected.len or expected[out_i] != c) return false;
        out_i += 1;
    }
    return out_i == expected.len;
}

/// Verifies that `target` implements `selector` with canonical type encoding `expected` before `objc_msgSend`
/// is invoked, preventing uncaught Objective-C `NSInvalidArgumentException` across `callconv(.c)`.
fn verifyObjcMethod(target: id, selector: SEL, expected: []const u8, is_class: bool) bool {
    const obj = target orelse return false;
    const s = selector orelse return false;
    const method = (if (is_class)
        class_getClassMethod(obj, s)
    else
        class_getInstanceMethod(object_getClass(obj) orelse return false, s)) orelse return false;
    const enc = method_getTypeEncoding(method) orelse return false;
    return canonicalEncodingMatches(enc, expected);
}

/// MTLSize, also the grid and the threadgroup of a dispatch.
pub const Size = extern struct { x: usize, y: usize = 1, z: usize = 1 };

/// One selector per name, registered at its first use.
fn sel(comptime name: [:0]const u8) SEL {
    const S = struct {
        // Naming `name` makes this struct, and so its variable, one per selector.
        const of = name;
        var cached: std.atomic.Value(SEL) = .init(null);
    };
    if (S.cached.load(.monotonic)) |s| return s;
    const s = sel_registerName(S.of);
    S.cached.store(s, .monotonic);
    return s;
}

/// `[target name:args...]` with the argument types taken from `args` and the result type `R`.
fn send(comptime R: type, target: id, comptime name: [:0]const u8, args: anytype) R {
    const T = @typeInfo(@TypeOf(args)).@"struct".field_types;
    const F = switch (T.len) {
        0 => *const fn (id, SEL) callconv(.c) R,
        1 => *const fn (id, SEL, T[0]) callconv(.c) R,
        2 => *const fn (id, SEL, T[0], T[1]) callconv(.c) R,
        3 => *const fn (id, SEL, T[0], T[1], T[2]) callconv(.c) R,
        4 => *const fn (id, SEL, T[0], T[1], T[2], T[3]) callconv(.c) R,
        else => @compileError("metal.send: more arguments than a Metal call here takes"),
    };
    const f: F = @ptrCast(&objc_msgSend);
    return @call(.auto, f, .{ target, sel(name) } ++ args);
}

/// `[target selector:args...]` with an already-registered non-null selector (no per-call atomic load or null check).
inline fn sendSel(comptime R: type, target: id, selector: NonNullSEL, args: anytype) R {
    const T = @typeInfo(@TypeOf(args)).@"struct".field_types;
    const F = switch (T.len) {
        0 => *const fn (id, NonNullSEL) callconv(.c) R,
        1 => *const fn (id, NonNullSEL, T[0]) callconv(.c) R,
        2 => *const fn (id, NonNullSEL, T[0], T[1]) callconv(.c) R,
        3 => *const fn (id, NonNullSEL, T[0], T[1], T[2]) callconv(.c) R,
        4 => *const fn (id, NonNullSEL, T[0], T[1], T[2], T[3]) callconv(.c) R,
        else => @compileError("metal.sendSel: more arguments than a Metal call here takes"),
    };
    const f: F = @ptrCast(&objc_msgSend);
    return @call(.auto, f, .{ target, selector } ++ args);
}

/// Process-lifetime selectors used on the hot command replay and direct pass encoding loops.
/// Registered once in `Device.open()` before any `Pass` or `Recorder.replay` can run.
const ReplaySels = struct {
    memory_barrier: NonNullSEL,
    set_pipeline: NonNullSEL,
    set_buffer_offset: NonNullSEL,
    set_buffer: NonNullSEL,
    set_bytes: NonNullSEL,
    dispatch_groups: NonNullSEL,
    dispatch_threads: NonNullSEL,
    dispatch_groups_indirect: NonNullSEL,
    dispatch_groups_indirect_m3: NonNullSEL,
    m4_barrier_encoder: NonNullSEL,
    gpu_address: NonNullSEL,
    m4_set_address: NonNullSEL,
    m4_write_timestamp: ?NonNullSEL,

    fn init() Error!ReplaySels {
        return .{
            .memory_barrier = sel_registerName("memoryBarrierWithScope:") orelse return error.MetalUnavailable,
            .set_pipeline = sel_registerName("setComputePipelineState:") orelse return error.MetalUnavailable,
            .set_buffer_offset = sel_registerName("setBufferOffset:atIndex:") orelse return error.MetalUnavailable,
            .set_buffer = sel_registerName("setBuffer:offset:atIndex:") orelse return error.MetalUnavailable,
            .set_bytes = sel_registerName("setBytes:length:atIndex:") orelse return error.MetalUnavailable,
            .dispatch_groups = sel_registerName("dispatchThreadgroups:threadsPerThreadgroup:") orelse return error.MetalUnavailable,
            .dispatch_threads = sel_registerName("dispatchThreads:threadsPerThreadgroup:") orelse return error.MetalUnavailable,
            .dispatch_groups_indirect = sel_registerName("dispatchThreadgroupsWithIndirectBuffer:threadsPerThreadgroup:") orelse return error.MetalUnavailable,
            .dispatch_groups_indirect_m3 = sel_registerName("dispatchThreadgroupsWithIndirectBuffer:indirectBufferOffset:threadsPerThreadgroup:") orelse return error.MetalUnavailable,
            .m4_barrier_encoder = sel_registerName("barrierAfterEncoderStages:beforeEncoderStages:visibilityOptions:") orelse return error.MetalUnavailable,
            .gpu_address = sel_registerName("gpuAddress") orelse return error.MetalUnavailable,
            .m4_set_address = sel_registerName("setAddress:atIndex:") orelse return error.MetalUnavailable,
            .m4_write_timestamp = sel_registerName("writeTimestampWithGranularity:intoHeap:atIndex:"),
        };
    }
};

var replay_sels: ReplaySels = undefined;
var replay_sels_ready: bool = false;

pub const Error = error{ MetalUnavailable, MetalCompile, MetalBuffer, MetalCommand };

threadlocal var error_text: [2048]u8 = undefined;
threadlocal var error_len: usize = 0;

/// What Metal said about the last `Error` on this thread's device calls; empty when it said nothing.
pub fn lastError() []const u8 {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_lastError", @TypeOf(lastError), .{});
    return error_text[0..error_len];
}

/// Records a human-readable error message for `lastError()` when a cooler refusal occurs outside a Metal API call.
pub fn setError(what: []const u8) void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_setError", @TypeOf(setError), .{what});
    noteError(null, what);
}

fn nsStringText(str_obj: id) []const u8 {
    const s = str_obj orelse return "";
    if (!verifyObjcMethod(s, sel("UTF8String"), "*@:", false)) return "";
    const ptr = send(?[*:0]const u8, s, "UTF8String", .{}) orelse return "";
    return std.mem.trim(u8, std.mem.span(ptr), " \t\r\n");
}

fn noteError(ns_error: id, what: []const u8) void {
    error_len = 0;
    if (ns_error) |first| {
        const pool = objc_autoreleasePoolPush();
        defer objc_autoreleasePoolPop(pool);
        var w = std.Io.Writer.fixed(&error_text);
        const under_key = if (objc_getClass("NSString")) |cls|
            if (verifyObjcMethod(cls, sel("stringWithUTF8String:"), "@@:*", true))
                send(id, cls, "stringWithUTF8String:", .{@as([*:0]const u8, "NSUnderlyingError")})
            else
                null
        else
            null;

        var cur: id = first;
        var depth: usize = 0;
        while (cur != null and depth < 4) : (depth += 1) {
            const e = cur.?;
            if (!verifyObjcMethod(e, sel("localizedDescription"), "@@:", false)) break;
            const desc = nsStringText(send(id, e, "localizedDescription", .{}));
            const reason = if (verifyObjcMethod(e, sel("localizedFailureReason"), "@@:", false))
                nsStringText(send(id, e, "localizedFailureReason", .{}))
            else
                "";
            const domain = if (verifyObjcMethod(e, sel("domain"), "@@:", false))
                nsStringText(send(id, e, "domain", .{}))
            else
                "";
            const has_code = verifyObjcMethod(e, sel("code"), "q@:", false);
            const code: isize = if (has_code) send(isize, e, "code", .{}) else 0;

            if (desc.len == 0 and domain.len == 0) break;
            if (w.end > 0) w.writeAll(" <- ") catch break;
            if (desc.len > 0) w.writeAll(desc) catch break;
            if (reason.len > 0 and !std.mem.eql(u8, reason, desc) and std.mem.indexOf(u8, desc, reason) == null) {
                w.print("{s}({s})", .{ if (desc.len > 0) " " else "", reason }) catch break;
            }
            if (std.mem.indexOf(u8, desc, "OutOfMemory") != null or std.mem.indexOf(u8, reason, "OutOfMemory") != null or
                (std.mem.eql(u8, domain, "MTLCommandBufferErrorDomain") and code == 8) or
                (std.mem.eql(u8, domain, "MTL4CommandQueueErrorDomain") and code == 3))
                w.writeAll(" (out of memory)") catch break;
            if (domain.len > 0 and has_code) {
                w.print("{s}[{s}:{d}]", .{ if (desc.len > 0 or reason.len > 0) " " else "", domain, code }) catch break;
            }

            const k = under_key orelse break;
            if (!verifyObjcMethod(e, sel("userInfo"), "@@:", false)) break;
            const info = send(id, e, "userInfo", .{}) orelse break;
            if (!verifyObjcMethod(info, sel("objectForKey:"), "@@:@", false)) break;
            const next = send(id, info, "objectForKey:", .{k});
            if (next == null or next == cur) break;
            cur = next;
        }
        if (w.end > 0) {
            error_len = w.end;
            return;
        }
    }
    error_len = @min(what.len, error_text.len);
    @memcpy(error_text[0..error_len], what[0..error_len]);
}

/// A buffer over memory someone else owns takes MLX's options: shared storage, no hazard tracking. A pass of ours
/// reads such a buffer or writes it in the order its dispatches are encoded, and MLX's queue is idle meanwhile.
const alias_options: usize = 1 << 8;

var raw_device_mu: std.c.pthread_mutex_t = .{};
var raw_device_cached = std.atomic.Value(id).init(null);

/// Thread-safe, lightweight raw `MTLDevice` handle for read-only queries (`currentAllocatedSize`).
/// Unlike `device()`, this never creates Cooler's `MTLCommandQueue` or residency sets, so HTTP
/// connection threads (e.g. `/props` in headless or pure-MLX mode) never touch Cooler device state.
fn rawDevice() id {
    if (raw_device_cached.load(.acquire)) |raw| return raw;
    _ = std.c.pthread_mutex_lock(&raw_device_mu);
    defer _ = std.c.pthread_mutex_unlock(&raw_device_mu);
    if (raw_device_cached.load(.monotonic)) |raw| return raw;
    const raw = MTLCreateSystemDefaultDevice() orelse return null;
    if (!verifyObjcMethod(raw, sel("currentAllocatedSize"), "Q@:", false) or
        !verifyObjcMethod(raw, sel("registryID"), "Q@:", false))
    {
        send(void, raw, "release", .{});
        return null;
    }
    raw_device_cached.store(raw, .release);
    return raw;
}

/// What Metal has allocated for this process on the system default device, without initializing
/// Cooler's command queue or residency sets. Safe to call concurrently from any thread (e.g. HTTP `/props`).
/// Returns 0 if no Metal device is available.
pub fn allocatedBytes() u64 {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_allocatedBytes", @TypeOf(allocatedBytes), .{});
    const raw = rawDevice() orelse return 0;
    return send(usize, raw, "currentAllocatedSize", .{});
}

/// IOKit `MTLDevice.registryID` queried via `rawDevice()` without initializing Cooler's queue or residency sets.
pub fn rawRegistryId() ?u64 {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_rawRegistryId", @TypeOf(rawRegistryId), .{});
    const raw = rawDevice() orelse return null;
    return send(u64, raw, "registryID", .{});
}

var shared_mu: std.c.pthread_mutex_t = .{};
var shared_ready = std.atomic.Value(bool).init(false);
var shared: Device = undefined;
var gpu_unhealthy = std.atomic.Value(bool).init(false);

// Connection threads never borrow a queue pointer across replacement.
pub fn healthFault() ?[]const u8 {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_healthFault", @TypeOf(healthFault), .{});
    if (isMetal4Stalled() or gpu_unhealthy.load(.acquire)) return "metal_queue_stalled";
    return null;
}

/// True while any retired Metal 4 queue state is still awaiting completion before destruction.
pub fn hasRetiredQueues() bool {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_hasRetiredQueues", @TypeOf(hasRetiredQueues), .{});
    return has_retired.load(.acquire);
}

/// True while any timed-out Metal 4 command buffer may still be executing on the GPU
/// (either quarantined on the active queue or held on a retired queue awaiting `reapRetired`).
pub fn hasInFlightTimeout() bool {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_hasInFlightTimeout", @TypeOf(hasInFlightTimeout), .{});
    if (!deviceInitialized()) return false;
    if (has_retired.load(.acquire)) reapRetired();
    if (has_retired.load(.acquire)) return true;
    _ = std.c.pthread_mutex_lock(&shared_mu);
    defer _ = std.c.pthread_mutex_unlock(&shared_mu);
    const state = shared.m4 orelse return false;
    state.reclaimSignaled();
    return state.hasQuarantined();
}

pub fn isMetal4Stalled() bool {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_isMetal4Stalled", @TypeOf(isMetal4Stalled), .{});
    if (!deviceInitialized()) return false;
    _ = std.c.pthread_mutex_lock(&shared_mu);
    defer _ = std.c.pthread_mutex_unlock(&shared_mu);
    const state = shared.m4 orelse return false;
    return state.stalled_val.load(.acquire) != 0;
}

pub fn recoverStalledQueue() void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_recoverStalledQueue", @TypeOf(recoverStalledQueue), .{});
    if (isMetal4Stalled()) _ = shared.recoverAfterStall();
}

/// True once Cooler's `device()` (command queue + residency sets) has been initialized.
pub fn deviceInitialized() bool {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_deviceInitialized", @TypeOf(deviceInitialized), .{});
    return shared_ready.load(.acquire);
}

/// The system GPU, which is the one MLX opens, and our queue on it. Opened once and kept for the process.
/// Thread-safe via double-checked atomic load + pthread mutex.
pub fn device() Error!*const Device {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_device", @TypeOf(device), .{});
    if (shared_ready.load(.acquire)) return &shared;
    _ = std.c.pthread_mutex_lock(&shared_mu);
    defer _ = std.c.pthread_mutex_unlock(&shared_mu);
    if (shared_ready.load(.monotonic)) return &shared;
    shared = try Device.open();
    shared_ready.store(true, .release);
    return &shared;
}

/// Residency sets attached to our command queues (`addResidencySet:`): buffers are spread over sets of at most
/// `set_cap` bytes, separated by `Kind` so ephemeral `.pool` scratch never churns static `.mapped`/`.arena` sets.
///
/// Safety against macOS `IOGPUGroupMemory::remove_memory_object()` kernel panics (#1383):
/// `-[IOGPUMetalResidencySet commit]` ignores kernel failure (`kIOReturnNoMemory`) when persistent `requestResidency`
/// wiring crosses `iogpu.wired_limit_mb`, leaving `committed = 1` in userspace for objects absent from the kernel
/// group. Therefore:
/// - `.pool` sets (including `sets[0]` and Metal 4 internal staging buffers) NEVER call `requestResidency`; they
///   stay queue-attached (`addResidencySet:`), which guarantees command-buffer residency on both Metal 3 and Metal 4.
/// - `.mapped` and `.arena` sets only call `requestResidency` while total wired bytes stay strictly below
///   `wired_cap_bytes` (with headroom under `recommendedMaxWorkingSetSize` and `iogpu.wired_limit_mb`); overflow
///   buffers spill cleanly into queue-attached non-`requestResidency` sets.
const max_sets = 32;
const no_set: u8 = 255;
/// What a set holds. The pool's buffers come and go with every forward and a wrapped mapping stays for a load: kept
/// apart, a scratch buffer never changes a set that lists gigabytes of weights. The plan's arena stays for a load too.
const Kind = enum { pool, mapped, arena };
const Set = struct {
    raw: id,
    kind: Kind,
    /// True iff `requestResidency` was called on `raw`. Immutable for the set's lifetime so a non-wired `.pool` or
    /// overflow buffer can never enter a `requestResidency`-active set and wired byte accounting stays exact.
    wired: bool = false,
    bytes: usize = 0,
    /// Buffers were added to or taken from it since its last commit.
    dirty: bool = false,
};
var sets_mu: std.c.pthread_mutex_t = .{};
var sets: [max_sets]Set = undefined;
var n_sets: u8 = 0;
var n_sets_atomic: std.atomic.Value(u8) = .init(0);
/// MLX's share of the working set for one set (`MLX_RESIDENCY_SET_MAX_PCT`'s default) and its floor.
const set_percent = 5;
const set_floor: usize = 64 << 20;
var set_cap: usize = set_floor;
/// Ceiling on persistently wired (`requestResidency`) bytes across all `wired = true` sets.
var wired_cap_bytes: usize = 0;
/// Current total `allocatedSize` bytes in `wired = true` sets (protected by `sets_mu`).
var wired_bytes: usize = 0;
var any_dirty: std.atomic.Value(bool) = .init(false);
const CommitTestHook = if (build_options.test_seams) struct {
    var hook: ?*const fn () void = null;
} else struct {};

/// Computes a safe ceiling on persistent `requestResidency` wired bytes below macOS's IOGPU wired limit
/// (`@min(recommendedMaxWorkingSetSize, iogpu.wired_limit_mb)` when both are known), reserving at least
/// `max(10%, 1 GiB)` headroom for WindowServer, Metal driver overhead, and transient command-buffer residency.
fn computeWiredCapBytes(recommended_ws: usize, sysctl_wired_bytes: usize) usize {
    const effective: usize = if (recommended_ws > 0 and sysctl_wired_bytes > 0)
        @min(recommended_ws, sysctl_wired_bytes)
    else
        @max(recommended_ws, sysctl_wired_bytes);
    if (effective == 0) return 0;
    const headroom: usize = @max(effective / 10, @as(usize, 1) << 30);
    return effective -| headroom;
}

fn sysctlIogpuWiredLimitBytes() usize {
    if (comptime builtin.os.tag != .macos) return 0;
    var mb: u32 = 0;
    var len: usize = @sizeOf(u32);
    if (std.c.sysctlbyname("iogpu.wired_limit_mb", @ptrCast(&mb), &len, null, 0) != 0 or len != @sizeOf(u32)) return 0;
    return @as(usize, mb) *| (1024 * 1024);
}

fn shouldWireBuffer(
    kind: Kind,
    wired_len: usize,
    cur_wired: usize,
    cap: usize,
    cur_allocated: usize,
    check_allocated: bool,
) bool {
    if (kind == .pool) return false;
    if (cap == 0) return false;
    if (cur_wired +| wired_len > cap) return false;
    if (check_allocated and cur_allocated > cap) return false;
    return true;
}

/// How many residency sets hold the engine's buffers, and the bytes in them.
pub fn residentSets() struct { count: usize, bytes: usize } {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_residentSets", @TypeOf(residentSets), .{});
    _ = std.c.pthread_mutex_lock(&sets_mu);
    defer _ = std.c.pthread_mutex_unlock(&sets_mu);
    var bytes: usize = 0;
    for (sets[0..n_sets]) |set| bytes += set.bytes;
    return .{ .count = n_sets, .bytes = bytes };
}

/// TEST-ONLY: the cap of a set for the buffers added from now on; returns the cap it replaces.
pub fn setResidentCapForTest(bytes: usize) usize {
    _ = std.c.pthread_mutex_lock(&sets_mu);
    defer _ = std.c.pthread_mutex_unlock(&sets_mu);
    defer set_cap = bytes;
    return set_cap;
}

/// TEST-ONLY: installs or clears a callback invoked at the start of `commitResident()` / `commitSets()`
/// to verify commit-before-unmap ordering without GPU work.
pub fn setCommitResidentHookForTest(hook: ?*const fn () void) ?*const fn () void {
    if (comptime !build_options.test_seams) @compileError("test-only");
    const prev = CommitTestHook.hook;
    CommitTestHook.hook = hook;
    return prev;
}

/// Tells the driver of every buffer added to or taken from a set since the last time. A pass does it as it is handed
/// over; a release that no pass follows (an unload, a trim while idle) needs it said, or the set keeps the pages.
pub fn commitResident() void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_commitResident", @TypeOf(commitResident), .{});
    commitSets();
}

/// Whether a set holds a change the driver has not been told of.
pub fn residentDirty() bool {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_residentDirty", @TypeOf(residentDirty), .{});
    return any_dirty.load(.acquire);
}

const GuardResidencyState = enum(u8) { resident, removed_uncommitted };
var guard_res_mu: std.c.pthread_mutex_t = .{};
var guard_res_map: std.AutoHashMapUnmanaged(usize, GuardResidencyState) = .empty;

fn guardResidencyPut(buf: id, state: GuardResidencyState) void {
    const raw = buf orelse return;
    const key = @intFromPtr(raw);
    _ = std.c.pthread_mutex_lock(&guard_res_mu);
    defer _ = std.c.pthread_mutex_unlock(&guard_res_mu);
    guard_res_map.put(std.heap.c_allocator, key, state) catch {};
}

fn guardResidencySweepCommitted() void {
    _ = std.c.pthread_mutex_lock(&guard_res_mu);
    defer _ = std.c.pthread_mutex_unlock(&guard_res_mu);
    var to_remove: [64]usize = undefined;
    while (true) {
        var n: usize = 0;
        var it = guard_res_map.iterator();
        while (it.next()) |e| {
            if (e.value_ptr.* == .removed_uncommitted) {
                to_remove[n] = e.key_ptr.*;
                n += 1;
                if (n == to_remove.len) break;
            }
        }
        for (to_remove[0..n]) |k| _ = guard_res_map.remove(k);
        if (n < to_remove.len) break;
    }
}

fn emitGuardResidencyLife(op: []const u8, buf: id, ptr: usize, bytes: usize, pc: usize) void {
    const raw = buf orelse return;
    const key = @intFromPtr(raw);
    timeline.recordMemLifeDeep(.{
        .op = op,
        .id = key,
        .ptr = if (ptr != 0) ptr else key,
        .bytes = bytes,
        .tag = "residency",
        .pc = pc,
    });
}

fn bufferHostPtrForGuard(buf: id) usize {
    const raw = buf orelse return 0;
    if (send(?*anyopaque, raw, "contents", .{})) |p| return @intFromPtr(p);
    return @intFromPtr(raw);
}

fn emitGuardCommitResidentLife(committed_sets: usize, pc: usize) void {
    timeline.recordMemLifeDeep(.{
        .op = "commit_resident",
        .id = 0,
        .ptr = 0,
        .bytes = committed_sets,
        .tag = "residency",
        .pc = pc,
    });
}

/// Tracks a residency-set addition and emits `mem.life` `op="residency_add"` under `SUSHI_MEM_GUARD=2`.
pub fn noteGuardResidencyAdd(buf: id, bytes: usize, pc: usize) void {
    guardResidencyPut(buf, .resident);
    emitGuardResidencyLife("residency_add", buf, 0, bytes, pc);
}

/// Marks a residency-set removal as uncommitted and emits `mem.life` `op="residency_remove"` under `SUSHI_MEM_GUARD=2`.
pub fn noteGuardResidencyRemove(buf: id, bytes: usize, pc: usize) void {
    guardResidencyPut(buf, .removed_uncommitted);
    emitGuardResidencyLife("residency_remove", buf, 0, bytes, pc);
}

/// Finalizes all uncommitted residency removals and emits `mem.life` `op="commit_resident"` under `SUSHI_MEM_GUARD=2`.
pub fn noteGuardCommitResident(committed_sets: usize, pc: usize) void {
    guardResidencySweepCommitted();
    emitGuardCommitResidentLife(committed_sets, pc);
}

/// Returns true iff `SUSHI_MEM_GUARD>=2` is active and `buf` is still registered in a Metal
/// residency set or removed without a subsequent `commitResident()`. Zero cost when OFF.
pub fn isBufferResidentOrUncommitted(buf: id) bool {
    if (!timeline.memGuardDeepEnabled()) return false;
    const raw = buf orelse return false;
    _ = std.c.pthread_mutex_lock(&guard_res_mu);
    defer _ = std.c.pthread_mutex_unlock(&guard_res_mu);
    return guard_res_map.contains(@intFromPtr(raw));
}

pub fn resetGuardResidencyForTest() void {
    _ = std.c.pthread_mutex_lock(&guard_res_mu);
    defer _ = std.c.pthread_mutex_unlock(&guard_res_mu);
    guard_res_map.clearRetainingCapacity();
}

fn commitSets() void {
    if (comptime build_options.test_seams) {
        if (CommitTestHook.hook) |hook| hook();
    }
    if (!any_dirty.load(.acquire)) return;
    const guard_deep = timeline.memGuardDeepEnabled();
    var committed_sets: usize = 0;
    {
        _ = std.c.pthread_mutex_lock(&sets_mu);
        defer _ = std.c.pthread_mutex_unlock(&sets_mu);
        if (!any_dirty.load(.monotonic)) return;
        for (sets[0..n_sets]) |*set| if (set.dirty) {
            set.dirty = false;
            send(void, set.raw, "commit", .{});
            committed_sets += 1;
        };
        // Sweep uncommitted removals BEFORE clearing `any_dirty` under `sets_mu` so no concurrent
        // `Buffer.release` -> `commitResident` fast-path can observe `!any_dirty` with a stale entry.
        if (guard_deep) {
            @branchHint(.unlikely);
            guardResidencySweepCommitted();
        }
        any_dirty.store(false, .release);
    }
    if (guard_deep) {
        @branchHint(.unlikely);
        emitGuardCommitResidentLife(committed_sets, @returnAddress());
    }
}

var touch_scratch: ?Buffer = null;
/// Passes `Device.touch` has handed over.
pub var touches: u64 = 0;

pub fn touchesCount() u64 {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_touchesCount", @TypeOf(touchesCount), .{});
    return @atomicLoad(u64, &touches, .acquire);
}

fn addSetLocked(dev: *const Device, kind: Kind, wired: bool) ?u8 {
    if (n_sets == max_sets) return null;
    const pool = objc_autoreleasePoolPush();
    defer objc_autoreleasePoolPop(pool);
    var ns_error: id = null;
    const descriptor = send(id, send(id, objc_getClass("MTLResidencySetDescriptor"), "alloc", .{}), "init", .{});
    defer send(void, descriptor, "release", .{});
    const raw = send(id, dev.raw, "newResidencySetWithDescriptor:error:", .{ descriptor, &ns_error }) orelse {
        noteError(ns_error, "Metal refused a residency set");
        return null;
    };
    if (wired) send(void, raw, "requestResidency", .{});
    if (dev.m4) |m4| {
        send(void, m4.queue, "addResidencySet:", .{raw});
    } else {
        send(void, dev.queue, "addResidencySet:", .{raw});
    }
    sets[n_sets] = .{ .raw = raw, .kind = kind, .wired = wired };
    n_sets += 1;
    n_sets_atomic.store(n_sets, .release);
    return n_sets - 1;
}

fn addSet(dev: *const Device, kind: Kind, wired: bool) ?u8 {
    _ = std.c.pthread_mutex_lock(&sets_mu);
    defer _ = std.c.pthread_mutex_unlock(&sets_mu);
    return addSetLocked(dev, kind, wired);
}

const SetDecision = union(enum) {
    existing: struct { idx: u8, rekind: bool = false },
    create: struct { wired: bool, fallback: u8, fallback_rekind: bool = false },
};

/// Pure set-selection decision over `live_sets[0..]` (index 0 is always the permanent unwired `.pool` set).
/// Guarantees:
/// - When `want_wired == false`, NEVER returns or falls back to a `wired == true` set.
/// - When `want_wired == true`, prefers matching `wired == true` sets / empty `wired == true` sets / creating a new
///   `wired == true` set; when `max_sets` is full and no wired set exists, safely spills to an unwired set.
fn planSetIndex(live_sets: []const Set, kind: Kind, bytes: usize, cap: usize, want_wired: bool) SetDecision {
    std.debug.assert(live_sets.len > 0 and !live_sets[0].wired);
    if (!want_wired) {
        var empty_unwired: u8 = no_set;
        var emptiest_match: u8 = no_set;
        var emptiest_unwired: u8 = 0;
        for (live_sets, 0..) |set, i| {
            if (set.wired) continue;
            if (set.bytes < live_sets[emptiest_unwired].bytes) emptiest_unwired = @intCast(i);
            // The first set is the pool's for good: the device makes it before any buffer.
            if (i != 0 and set.bytes == 0 and empty_unwired == no_set) empty_unwired = @intCast(i);
            if (set.kind != kind) continue;
            if (set.bytes +| bytes <= cap) return .{ .existing = .{ .idx = @intCast(i) } };
            if (emptiest_match == no_set or set.bytes < live_sets[emptiest_match].bytes) emptiest_match = @intCast(i);
        }
        if (empty_unwired != no_set) return .{ .existing = .{ .idx = empty_unwired, .rekind = true } };
        const fb = if (emptiest_match != no_set) emptiest_match else emptiest_unwired;
        return .{ .create = .{ .wired = false, .fallback = fb } };
    }

    var empty_wired: u8 = no_set;
    var empty_unwired: u8 = no_set;
    var emptiest_match_wired: u8 = no_set;
    var emptiest_match_unwired: u8 = no_set;
    var emptiest_wired: u8 = no_set;
    var emptiest_unwired: u8 = 0;
    for (live_sets, 0..) |set, i| {
        if (set.wired) {
            if (i != 0 and set.bytes == 0 and empty_wired == no_set) empty_wired = @intCast(i);
            if (emptiest_wired == no_set or set.bytes < live_sets[emptiest_wired].bytes) emptiest_wired = @intCast(i);
            if (set.kind != kind) continue;
            if (set.bytes +| bytes <= cap) return .{ .existing = .{ .idx = @intCast(i) } };
            if (emptiest_match_wired == no_set or set.bytes < live_sets[emptiest_match_wired].bytes) emptiest_match_wired = @intCast(i);
        } else {
            if (set.bytes < live_sets[emptiest_unwired].bytes) emptiest_unwired = @intCast(i);
            if (i != 0 and set.bytes == 0 and empty_unwired == no_set) empty_unwired = @intCast(i);
            if (set.kind == kind and (emptiest_match_unwired == no_set or set.bytes < live_sets[emptiest_match_unwired].bytes))
                emptiest_match_unwired = @intCast(i);
        }
    }
    if (empty_wired != no_set) return .{ .existing = .{ .idx = empty_wired, .rekind = true } };
    const fb_idx: u8, const fb_rekind: bool = if (emptiest_match_wired != no_set)
        .{ emptiest_match_wired, false }
    else if (empty_unwired != no_set)
        .{ empty_unwired, true }
    else if (emptiest_wired != no_set)
        .{ emptiest_wired, false }
    else if (emptiest_match_unwired != no_set)
        .{ emptiest_match_unwired, false }
    else
        .{ emptiest_unwired, false };
    return .{ .create = .{ .wired = true, .fallback = fb_idx, .fallback_rekind = fb_rekind } };
}

fn chooseSetLocked(dev: *const Device, kind: Kind, bytes: usize, want_wired: bool) u8 {
    switch (planSetIndex(sets[0..n_sets], kind, bytes, set_cap, want_wired)) {
        .existing => |e| {
            if (e.rekind) sets[e.idx].kind = kind;
            return e.idx;
        },
        .create => |c| {
            if (addSetLocked(dev, kind, c.wired)) |made| return made;
            if (c.fallback_rekind) sets[c.fallback].kind = kind;
            return c.fallback;
        },
    }
}

/// A boolean function constant of a compiled kernel, by its index.
pub const Flag = struct { index: usize, value: bool };

/// An int function constant of a compiled kernel, by its index.
pub const IntConstant = struct { index: usize, value: i32 };

/// `MTLPipelineOptionFailOnBinaryArchiveMiss`: fail instead of compiling AIR when a pipeline is absent from the archive.
pub const pipeline_opt_fail_on_archive_miss: usize = 1 << 2;

/// A serialized GPU binary archive (`MTLBinaryArchive`) holding compiled machine code for one device and OS build.
pub const BinaryArchive = struct {
    raw: id,

    pub fn release(a: BinaryArchive) void {
        if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_BinaryArchive_release", @TypeOf(release), .{a});
        send(void, a.raw, "release", .{});
    }

    /// Writes the archive's compiled binaries to `path`.
    pub fn serialize(a: BinaryArchive, path: [:0]const u8) Error!void {
        if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_BinaryArchive_serialize", @TypeOf(serialize), .{ a, path });
        const pool = objc_autoreleasePoolPush();
        defer objc_autoreleasePoolPop(pool);
        var ns_error: id = null;
        const text = send(id, objc_getClass("NSString"), "stringWithUTF8String:", .{path.ptr});
        const url = send(id, objc_getClass("NSURL"), "fileURLWithPath:", .{text});
        if (send(u8, a.raw, "serializeToURL:error:", .{ url, &ns_error }) == 0) {
            noteError(ns_error, "the binary archive did not serialize");
            return error.MetalCompile;
        }
    }
};

fn functionOf(lib: Library, function: [:0]const u8, flags: []const Flag, ints: []const IntConstant) Error!id {
    var ns_error: id = null;
    const name = send(id, objc_getClass("NSString"), "stringWithUTF8String:", .{function.ptr});
    if (flags.len == 0 and ints.len == 0) {
        const entry = send(id, lib.raw, "newFunctionWithName:", .{name}) orelse {
            noteError(null, function);
            return error.MetalCompile;
        };
        // Metal's newFunctionWithName: succeeds on kernels with [[function_constant]]s but returns
        // an unspecialized MTLFunction that aborts with SIGABRT (`validateWithDevice`) if passed to
        // newComputePipelineStateWithFunction:. When any function constant is declared, release the
        // unspecialized handle and fall through to newFunctionWithName:constantValues:error: so
        // optional constants specialize cleanly and missing required constants (e.g. a stale
        // pre-upgrade manifest `.stock` recipe) return error.MetalCompile instead of aborting.
        const fc_dict = send(id, entry, "functionConstantsDictionary", .{});
        if (fc_dict == null or send(usize, fc_dict, "count", .{}) == 0) return entry;
        // Reject missing required function constants (`fc.required == YES`) explicitly:
        // macOS Metal's `newFunctionWithName:constantValues:error:` can silently zero-fill
        // missing required scalar constants instead of returning an error, which would let a
        // stale 0-constant `.stock` recipe compile a mis-specialized kernel instead of failing.
        const fc_vals = send(id, fc_dict, "allValues", .{});
        const fc_count = send(usize, fc_vals, "count", .{});
        for (0..fc_count) |i| {
            const fc = send(id, fc_vals, "objectAtIndex:", .{i});
            if (send(u8, fc, "required", .{}) != 0) {
                send(void, entry, "release", .{});
                noteError(null, function);
                return error.MetalCompile;
            }
        }
        send(void, entry, "release", .{});
    }
    const values = send(id, send(id, objc_getClass("MTLFunctionConstantValues"), "alloc", .{}), "init", .{});
    defer send(void, values, "release", .{});
    const mtl_data_type_int: usize = 29;
    const mtl_data_type_bool: usize = 53;
    for (flags) |f| {
        var v = f.value;
        send(void, values, "setConstantValue:type:atIndex:", .{ @as(*const anyopaque, &v), mtl_data_type_bool, f.index });
    }
    for (ints) |c| {
        var v = c.value;
        send(void, values, "setConstantValue:type:atIndex:", .{ @as(*const anyopaque, &v), mtl_data_type_int, c.index });
    }
    return send(id, lib.raw, "newFunctionWithName:constantValues:error:", .{ name, values, &ns_error }) orelse {
        noteError(ns_error, function);
        return error.MetalCompile;
    };
}

/// Env override parsed from `SUSHI_METAL4`: `0`/`off`/`false`/`no` forces Metal 3, `1`/`on`/`true`/`yes`
/// requests Metal 4 (falling back to Metal 3 if the GPU/OS lacks Metal 4), and unset/`auto` auto-enables
/// Metal 4 when `[device supportsFamily:MTLGPUFamilyMetal4]` and runtime ABI checks pass.
pub const Metal4Env = enum { auto, force_on, force_off };

pub fn parseMetal4Env(raw: ?[*:0]const u8) Metal4Env {
    const v = std.mem.span(raw orelse return .auto);
    if (v.len == 0 or std.ascii.eqlIgnoreCase(v, "auto")) return .auto;
    if (std.mem.eql(u8, v, "0") or std.ascii.eqlIgnoreCase(v, "off") or std.ascii.eqlIgnoreCase(v, "false") or std.ascii.eqlIgnoreCase(v, "no")) return .force_off;
    if (std.mem.eql(u8, v, "1") or std.ascii.eqlIgnoreCase(v, "on") or std.ascii.eqlIgnoreCase(v, "true") or std.ascii.eqlIgnoreCase(v, "yes")) return .force_on;
    return .auto;
}

var metal4_timing_env_cached: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off, 2=on

/// Whether `SUSHI_METAL4_TIMING=1` forces per-commit `MTL4CommitOptions` feedback timing even when
/// `SUSHI_ENGINE_KERNEL_PROF` is off. Default is `false` so the hot non-profiling path omits `MTL4CommitOptions`.
pub fn metal4TimingEnabled() bool {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_metal4TimingEnabled", @TypeOf(metal4TimingEnabled), .{});
    const cur = metal4_timing_env_cached.load(.acquire);
    if (cur != 0) return cur == 2;
    const on = parseMetal4Env(std.c.getenv("SUSHI_METAL4_TIMING")) == .force_on;
    metal4_timing_env_cached.store(if (on) 2 else 1, .release);
    return on;
}

var metal4_err_feedback_cached: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off, 2=on

/// Whether untimed Metal 4 commits attach a lightweight zero-allocation error-only `MTL4CommitOptions`
/// feedback handler so non-hanging GPU faults (OOM, page fault, internal error) are latched into
/// `M4State` and surfaced by `Committed.failed()` / `Committed.wait()`. Enabled by default; set
/// `SUSHI_METAL4_ERR_FEEDBACK=0` to disable for A/B overhead measurement.
pub fn metal4ErrorFeedbackEnabled() bool {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_metal4ErrorFeedbackEnabled", @TypeOf(metal4ErrorFeedbackEnabled), .{});
    const cur = metal4_err_feedback_cached.load(.acquire);
    if (cur != 0) return cur == 2;
    const on = parseMetal4Env(std.c.getenv("SUSHI_METAL4_ERR_FEEDBACK")) != .force_off;
    metal4_err_feedback_cached.store(if (on) 2 else 1, .release);
    return on;
}

/// True when Cooler's initialized `device()` is running on the Metal 4 (`MTL4*`) backend.
pub fn isMetal4Active() bool {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_isMetal4Active", @TypeOf(isMetal4Active), .{});
    if (!deviceInitialized()) return false;
    _ = std.c.pthread_mutex_lock(&shared_mu);
    defer _ = std.c.pthread_mutex_unlock(&shared_mu);
    return shared.m4 != null;
}

inline fn alignParamLen(len: usize) usize {
    return (@max(len, 1) + (m4_param_align - 1)) & ~@as(usize, m4_param_align - 1);
}

inline fn alignUp(val: usize, alignment: usize) usize {
    return (val + (alignment - 1)) & ~@as(usize, alignment - 1);
}

var fb_abi_state: std.atomic.Value(u8) = .init(0); // 0=unchecked, 1=invalid, 2=verified

fn verifyCommitFeedbackAbi(fb: id) bool {
    const cur = fb_abi_state.load(.acquire);
    if (cur != 0) return cur == 2;
    const ok = verifyObjcMethod(fb, sel("GPUStartTime"), "d@:", false) and
        verifyObjcMethod(fb, sel("GPUEndTime"), "d@:", false) and
        verifyObjcMethod(fb, sel("error"), "@@:", false);
    fb_abi_state.store(if (ok) 2 else 1, .release);
    return ok;
}

const FeedbackBox = struct {
    refs: std.atomic.Value(u32) = .init(1),
    ready: std.atomic.Value(bool) = .init(false),
    mu: std.c.pthread_mutex_t = .{},
    cond: std.c.pthread_cond_t = .{},
    start_s: f64 = 0,
    end_s: f64 = 0,
    had_error: bool = false,
    err_len: usize = 0,
    err_buf: [2048]u8 = undefined,
    state: ?*M4State = null,
    ev_val: u64 = 0,

    fn retain(self: *FeedbackBox) void {
        _ = self.refs.fetchAdd(1, .monotonic);
    }

    fn release(self: *FeedbackBox) void {
        if (self.refs.fetchSub(1, .acq_rel) == 1) {
            _ = std.c.pthread_cond_destroy(&self.cond);
            _ = std.c.pthread_mutex_destroy(&self.mu);
            std.heap.c_allocator.destroy(self);
        }
    }

    fn waitReady(self: *FeedbackBox, timeout_ns: u64) bool {
        if (self.ready.load(.acquire)) return true;
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        if (self.ready.load(.acquire)) return true;
        var ts: std.c.timespec = undefined;
        _ = std.c.clock_gettime(.REALTIME, &ts);
        const add_sec: isize = @intCast(timeout_ns / std.time.ns_per_s);
        const add_ns: isize = @intCast(timeout_ns % std.time.ns_per_s);
        ts.sec += add_sec;
        ts.nsec += add_ns;
        if (ts.nsec >= std.time.ns_per_s) {
            ts.sec += 1;
            ts.nsec -= std.time.ns_per_s;
        }
        while (!self.ready.load(.acquire)) {
            if (std.c.pthread_cond_timedwait(&self.cond, &self.mu, &ts) == .TIMEDOUT) break;
        }
        return self.ready.load(.acquire);
    }

    fn signalReady(self: *FeedbackBox) void {
        _ = std.c.pthread_mutex_lock(&self.mu);
        self.ready.store(true, .release);
        _ = std.c.pthread_cond_broadcast(&self.cond);
        _ = std.c.pthread_mutex_unlock(&self.mu);
    }

    fn recordError(self: *FeedbackBox, err_obj: id) void {
        self.had_error = true;
        // Recovery can outlive the timing handle. Preserve a late error on its queue.
        if (self.state) |state| state.noteFeedbackDone(self.ev_val, true);
        noteError(err_obj, "the Metal 4 command buffer failed");
        self.err_len = lastError().len;
        @memcpy(self.err_buf[0..self.err_len], lastError());
    }

    fn errSlice(self: *const FeedbackBox) []const u8 {
        if (self.err_len == 0) return "the Metal 4 command buffer failed";
        return self.err_buf[0..self.err_len];
    }
};

const BlockDescriptor = extern struct {
    reserved: usize = 0,
    size: usize,
    copy: *const fn (*anyopaque, *const anyopaque) callconv(.c) void,
    dispose: *const fn (*const anyopaque) callconv(.c) void,
    signature: [*:0]const u8,
};

const FeedbackBlock = extern struct {
    isa: *const anyopaque,
    flags: c_int,
    reserved: c_int = 0,
    invoke: *const fn (*const FeedbackBlock, id) callconv(.c) void,
    descriptor: *const BlockDescriptor,
    box: *FeedbackBox,
};

fn feedbackBlockCopy(dst_raw: *anyopaque, src_raw: *const anyopaque) callconv(.c) void {
    const dst: *FeedbackBlock = @ptrCast(@alignCast(dst_raw));
    const src: *const FeedbackBlock = @ptrCast(@alignCast(src_raw));
    dst.box = src.box;
    src.box.retain();
    if (src.box.state) |st| _ = st.in_flight_fb.fetchAdd(1, .monotonic);
}

fn feedbackBlockDispose(src_raw: *const anyopaque) callconv(.c) void {
    const src: *const FeedbackBlock = @ptrCast(@alignCast(src_raw));
    const st_opt = src.box.state;
    src.box.release();
    if (st_opt) |st| _ = st.in_flight_fb.fetchSub(1, .acq_rel);
}

fn feedbackBlockInvoke(blk: *const FeedbackBlock, fb: id) callconv(.c) void {
    const box = blk.box;
    if (fb) |f| {
        if (verifyCommitFeedbackAbi(f)) {
            const pool = objc_autoreleasePoolPush();
            defer objc_autoreleasePoolPop(pool);
            box.start_s = send(f64, f, "GPUStartTime", .{});
            box.end_s = send(f64, f, "GPUEndTime", .{});
            if (send(id, f, "error", .{})) |err_obj| box.recordError(err_obj);
        }
    }
    box.signalReady();
}

const feedback_block_descriptor: BlockDescriptor = .{
    .size = @sizeOf(FeedbackBlock),
    .copy = &feedbackBlockCopy,
    .dispose = &feedbackBlockDispose,
    .signature = "v16@?0@8",
};

/// Error-only commit feedback block used on untimed Metal 4 commits.
/// Happy path checks `fb.error` and records `(ev_val << 1) | had_error` in `M4State.fb_ring` without locking
/// or allocating, so `Committed.failed()` / `Committed.wait()` catches GPU faults without racing `done_event`,
/// misattributing out-of-order completions, or poisoning unrelated passes.
const ErrorFeedbackBlock = extern struct {
    isa: *const anyopaque,
    flags: c_int,
    reserved: c_int = 0,
    invoke: *const fn (*const ErrorFeedbackBlock, id) callconv(.c) void,
    descriptor: *const BlockDescriptor,
    state: *M4State,
    ev_val: u64,
};

fn errorBlockCopy(dst_raw: *anyopaque, src_raw: *const anyopaque) callconv(.c) void {
    const dst: *ErrorFeedbackBlock = @ptrCast(@alignCast(dst_raw));
    const src: *const ErrorFeedbackBlock = @ptrCast(@alignCast(src_raw));
    dst.state = src.state;
    dst.ev_val = src.ev_val;
    _ = src.state.in_flight_fb.fetchAdd(1, .monotonic);
}

fn errorBlockDispose(src_raw: *const anyopaque) callconv(.c) void {
    const src: *const ErrorFeedbackBlock = @ptrCast(@alignCast(src_raw));
    _ = src.state.in_flight_fb.fetchSub(1, .acq_rel);
}

fn errorBlockInvoke(blk: *const ErrorFeedbackBlock, fb: id) callconv(.c) void {
    var had_error = false;
    if (fb) |f| {
        const pool = objc_autoreleasePoolPush();
        defer objc_autoreleasePoolPop(pool);
        if (verifyCommitFeedbackAbi(f)) {
            if (send(id, f, "error", .{})) |err_obj| {
                had_error = true;
                noteError(err_obj, "the Metal 4 command buffer failed");
                blk.state.recordErrorSlice(blk.ev_val, lastError());
            }
        }
    }
    blk.state.noteFeedbackDone(blk.ev_val, had_error);
}

const error_block_descriptor: BlockDescriptor = .{
    .size = @sizeOf(ErrorFeedbackBlock),
    .copy = &errorBlockCopy,
    .dispose = &errorBlockDispose,
    .signature = "v16@?0@8",
};

/// Records `buf` in `bufs` once, keyed by its address in `seen`: a pass binds the same external buffer (a weight, a
/// mapping) many times, and the linear scan that deduped them made tracking O(B*E).
fn trackExternalDedup(
    bufs: *std.ArrayList(id),
    seen: *std.AutoHashMapUnmanaged(usize, void),
    buf: id,
) !void {
    const key = @intFromPtr(buf);
    if (seen.contains(key)) return;
    try seen.put(std.heap.c_allocator, key, {});
    bufs.append(std.heap.c_allocator, buf) catch {
        _ = seen.remove(key);
        @panic("metal: out of memory tracking external buffer");
    };
}

var next_pso_id: std.atomic.Value(u32) = .init(1);

fn registerPsoDef(
    function: []const u8,
    flags: []const Flag,
    ints: []const IntConstant,
    max_threads: usize,
    static_tg_mem: usize,
) u32 {
    if (!timeline.dispatchEnabled()) return 0;
    const pso_id = next_pso_id.fetchAdd(1, .monotonic);
    var fbuf: [32]timeline.DispatchFlag = undefined;
    var ibuf: [32]timeline.DispatchInt = undefined;
    const nf = @min(flags.len, fbuf.len);
    for (flags[0..nf], fbuf[0..nf]) |f, *d| d.* = .{ .index = @intCast(f.index), .value = f.value };
    const ni = @min(ints.len, ibuf.len);
    for (ints[0..ni], ibuf[0..ni]) |ci, *d| d.* = .{ .index = @intCast(ci.index), .value = ci.value };
    timeline.recordPsoDef(pso_id, function, max_threads, static_tg_mem, fbuf[0..nf], ibuf[0..ni]);
    return pso_id;
}

pub const BindRw = enum(u8) {
    r = 0,
    w = 1,
    rw = 2,

    pub fn label(self: BindRw) []const u8 {
        return switch (self) {
            .r => "r",
            .w => "w",
            .rw => "rw",
        };
    }
};

const M4BindRec = struct {
    level: u32,
    dispatch: u32,
    slot: u8,
    pipe: id,
    gpu_addr: u64,
    bytes: u64,
    rw: BindRw,
    inplace: bool,
};

var pipe_name_mu: std.c.pthread_mutex_t = .{};
var pipe_names: std.AutoHashMapUnmanaged(usize, []u8) = .empty;

fn registerPipeName(pipe: id, name: []const u8) void {
    const raw = pipe orelse return;
    if (name.len == 0) return;
    const duped = std.heap.c_allocator.dupe(u8, name) catch return;
    _ = std.c.pthread_mutex_lock(&pipe_name_mu);
    defer _ = std.c.pthread_mutex_unlock(&pipe_name_mu);
    const gop = pipe_names.getOrPut(std.heap.c_allocator, @intFromPtr(raw)) catch {
        std.heap.c_allocator.free(duped);
        return;
    };
    if (gop.found_existing) std.heap.c_allocator.free(gop.value_ptr.*);
    gop.value_ptr.* = duped;
}

fn unregisterPipeName(pipe: id) void {
    const raw = pipe orelse return;
    _ = std.c.pthread_mutex_lock(&pipe_name_mu);
    defer _ = std.c.pthread_mutex_unlock(&pipe_name_mu);
    if (pipe_names.fetchRemove(@intFromPtr(raw))) |kv| {
        std.heap.c_allocator.free(kv.value);
    }
}

fn lookupPipeName(pipe: id, buf: *[128]u8) []const u8 {
    const raw = pipe orelse return "";
    _ = std.c.pthread_mutex_lock(&pipe_name_mu);
    defer _ = std.c.pthread_mutex_unlock(&pipe_name_mu);
    const name = pipe_names.get(@intFromPtr(raw)) orelse return "";
    const n = @min(name.len, buf.len);
    @memcpy(buf[0..n], name[0..n]);
    return buf[0..n];
}

const M4DispatchRec = struct {
    pso_id: u32,
    dag_level: u32,
    grid: Size,
    group: Size,
    groups: bool,
    ts_idx: u32,
};

const BufferSlot = u5;

inline fn checkedBufferSlot(index: usize) BufferSlot {
    if (index >= max_buffer_slots) @panic("metal: buffer slot index out of range");
    return @intCast(index);
}

inline fn tryBufferSlot(index: usize) ?BufferSlot {
    if (index >= max_buffer_slots) return null;
    return @intCast(index);
}

pub const m4_max_wait_events = 16;

/// Appends a Metal 4 queue-level wait for `ev >= val` into `events[0..count.*]`,
/// deduplicating by `ev.raw` (keeping `@max(existing, val)`). Returns `false` if full
/// with distinct events.
pub fn recordWaitEvent(events: []EventPoint, count: *u8, ev: SharedEvent, val: u64) bool {
    for (events[0..count.*]) |*entry| {
        if (entry.ev.raw == ev.raw) {
            entry.val = @max(entry.val, val);
            return true;
        }
    }
    if (count.* >= events.len) return false;
    events[count.*] = .{ .ev = ev, .val = val };
    count.* += 1;
    return true;
}

const M4Slot = struct {
    const FeedbackState = union(enum) {
        none,
        /// Per-commit `MTL4CommitOptions` timing/error feedback box (owned until `releaseFeedback()`).
        armed: *FeedbackBox,
        /// Shared `M4State.fb_ring` error feedback armed for `ev_val` (no heap `FeedbackBox`).
        err_fb,
        /// Error feedback already observed and latched from `M4State.fb_ring` (idempotent across ring wrap).
        latched_err,
    };

    const Timing = union(enum) {
        off,
        active: struct {
            gran: u8,
            next: u32 = 0,
            dropped: u32 = 0,
        },
    };

    const Ordering = union(enum) {
        concurrent,
        serial: struct {
            dispatched: bool = false,
        },
    };

    allocator: id,
    cmd: id,
    arg_table: id,
    param_buf: id,
    param_ptr: [*]u8,
    param_addr: u64,
    param_cap: usize,
    param_used: usize = 0,
    param_grew: bool = false,
    small_pass_streak: u8 = 0,
    stale_bufs: std.ArrayList(id) = .empty,
    ext_res_set: id = null,
    has_ext_res: bool = false,
    ext_bufs: std.ArrayList(id) = .empty,
    /// O(1) dedup of `ext_bufs` by raw buffer address: a dispatch binds the same external buffer many times
    /// (weights, mappings), so the linear scan over `ext_bufs` was O(B*E) per pass. Cleared wherever
    /// `ext_bufs` is cleared, so the two always hold the same set.
    ext_seen: std.AutoHashMapUnmanaged(usize, void) = .empty,
    wait_events: [m4_max_wait_events]EventPoint = undefined,
    wait_event_n: u8 = 0,
    cur_pipe: id = null,
    cur_pso_id: u32 = 0,
    cur_addr: [max_buffer_slots]u64 = @splat(std.math.maxInt(u64)),
    queue_barrier_done: bool = false,
    ordering: Ordering = .concurrent,
    ev_val: u64 = 0,
    timed_out: bool = false,
    checked_out: bool = false,
    fb_state: FeedbackState = .none,
    counter_chunks: std.ArrayList(CounterChunk) = .empty,
    dispatches: std.ArrayListUnmanaged(M4DispatchRec) = .empty,
    dispatch_batch_buf: std.ArrayListUnmanaged(u8) = .empty,
    bind_recs: std.ArrayListUnmanaged(M4BindRec) = .empty,
    serial_bind_meta: [max_buffer_slots]Recorder.BindMeta = @splat(.{}),
    serial_buf_len: [max_buffer_slots]u64 = @splat(0),
    serial_buf_mask: u32 = 0,
    serial_bound_this_dispatch: u32 = 0,
    serial_meta_valid: u32 = 0,
    serial_meta_pending: u32 = 0,
    serial_dispatch_idx: u32 = 0,
    timing: Timing = .off,
    state: *M4State,
    next_free: ?*M4Slot = null,

    inline fn feedbackBox(self: *const M4Slot) ?*FeedbackBox {
        return switch (self.fb_state) {
            .armed => |box| box,
            .none, .err_fb, .latched_err => null,
        };
    }

    fn releaseFeedback(self: *M4Slot) void {
        switch (self.fb_state) {
            .armed => |box| box.release(),
            .none, .err_fb, .latched_err => {},
        }
        self.fb_state = .none;
    }

    inline fn timingNext(self: *const M4Slot) u32 {
        return switch (self.timing) {
            .off => 0,
            .active => |a| a.next,
        };
    }

    inline fn droppedDispatches(self: *const M4Slot) u32 {
        return switch (self.timing) {
            .off => 0,
            .active => |a| a.dropped,
        };
    }

    /// For serial passes, returns true if a prior dispatch already ran (caller must emit an encoder barrier),
    /// and marks this pass as having dispatched. Always returns false on concurrent passes.
    inline fn noteDispatchNeedBarrier(self: *M4Slot) bool {
        return switch (self.ordering) {
            .concurrent => false,
            .serial => |*s| {
                const need = s.dispatched;
                s.dispatched = true;
                return need;
            },
        };
    }

    /// Binds a GPU address to argument-table `slot`, deduplicating redundant writes against `cur_addr` when `dedup` is true.
    inline fn setBufferSlot(self: *M4Slot, slot: BufferSlot, addr: u64, comptime dedup: bool) void {
        const idx: usize = slot;
        if (!dedup or self.cur_addr[idx] != addr) {
            sendSel(void, self.arg_table, replay_sels.m4_set_address, .{ addr, idx });
            self.cur_addr[idx] = addr;
        }
    }

    inline fn clearSerialSlotMeta(self: *M4Slot, slot: BufferSlot) void {
        if (self.serial_buf_mask != 0 or self.serial_bound_this_dispatch != 0 or self.serial_meta_valid != 0) {
            @branchHint(.unlikely);
            const bbit = @as(u32, 1) << slot;
            self.serial_buf_mask &= ~bbit;
            self.serial_bound_this_dispatch &= ~bbit;
            self.serial_meta_valid &= ~bbit;
            self.serial_meta_pending &= ~bbit;
            self.serial_bind_meta[slot] = .{};
        }
    }

    fn ensureCounterHeapChunk(self: *M4Slot, chunk_idx: u32) ?CounterChunk {
        if (chunk_idx < self.counter_chunks.items.len) return self.counter_chunks.items[chunk_idx];
        std.debug.assert(chunk_idx == self.counter_chunks.items.len);
        self.counter_chunks.ensureUnusedCapacity(std.heap.c_allocator, 1) catch return null;
        const chunk = CounterChunk.acquire(self.state.dev_raw) orelse return null;
        self.counter_chunks.appendAssumeCapacity(chunk);
        return chunk;
    }

    inline fn beginDispatchTimestamp(self: *M4Slot, enc: id) ?u32 {
        const t = switch (self.timing) {
            .off => return null,
            .active => |*a| a,
        };
        const write_sel = replay_sels.m4_write_timestamp orelse return null;
        const idx0 = t.next;
        const chunk_idx = idx0 / m4_counter_heap_chunk;
        const local_idx = idx0 % m4_counter_heap_chunk;
        const chunk = self.ensureCounterHeapChunk(chunk_idx) orelse {
            t.dropped += 1;
            return null;
        };
        sendSel(void, enc, write_sel, .{ @as(isize, t.gran), chunk.heap.raw, chunk.offset() + local_idx });
        return idx0;
    }

    inline fn endDispatchTimestamp(self: *M4Slot, enc: id, idx0_opt: ?u32, pso_id: u32, dag_level: u32, grid: Size, group: Size, groups: bool) void {
        const idx0 = idx0_opt orelse return;
        const t = switch (self.timing) {
            .off => return,
            .active => |*a| a,
        };
        const write_sel = replay_sels.m4_write_timestamp orelse return;
        const chunk_idx = idx0 / m4_counter_heap_chunk;
        const local_idx = idx0 % m4_counter_heap_chunk;
        const chunk = self.counter_chunks.items[chunk_idx];
        sendSel(void, enc, write_sel, .{ @as(isize, t.gran), chunk.heap.raw, chunk.offset() + local_idx + 1 });
        t.next = idx0 + 2;
        self.dispatches.append(std.heap.c_allocator, .{
            .pso_id = pso_id,
            .dag_level = dag_level,
            .grid = grid,
            .group = group,
            .groups = groups,
            .ts_idx = idx0,
        }) catch {
            t.dropped += 1;
        };
    }

    fn trackExternal(self: *M4Slot, raw: id) void {
        const buf = raw orelse return;
        trackExternalDedup(&self.ext_bufs, &self.ext_seen, buf) catch
            @panic("metal: out of memory tracking external buffer");
    }

    fn ensureParamRoom(self: *M4Slot, needed: usize) void {
        if (self.param_used + needed <= self.param_cap) return;
        const new_cap = @max(self.param_cap * 2, alignUp(needed, m4_param_init_cap));
        const new_buf = send(id, self.state.dev_raw, "newBufferWithLength:options:", .{ new_cap, alias_options }) orelse
            @panic("metal: out of memory growing Metal 4 parameter staging buffer");
        M4State.addInternalBuffer(new_buf);
        if (self.param_used > 0) {
            self.stale_bufs.append(std.heap.c_allocator, self.param_buf) catch
                @panic("metal: out of memory tracking stale Metal 4 staging buffer");
        } else {
            M4State.removeInternalBuffer(self.param_buf);
            send(void, self.param_buf, "release", .{});
        }
        self.param_buf = new_buf;
        self.param_ptr = send([*]u8, new_buf, "contents", .{});
        self.param_addr = send(u64, new_buf, "gpuAddress", .{});
        self.param_cap = new_cap;
        self.param_used = 0;
        self.param_grew = true;
    }

    fn isSmallPass(self: *const M4Slot) bool {
        return !self.param_grew and
            self.stale_bufs.items.len == 0 and
            self.param_used <= m4_param_init_cap and
            self.dispatches.items.len <= m4_dispatches_shrink_cap and
            self.ext_bufs.items.len <= m4_ext_bufs_shrink_cap and
            (self.dispatches.items.len == 0 or self.dispatch_batch_buf.items.len <= m4_dispatch_batch_shrink_cap);
    }

    fn updateSmallPassStreak(streak: u8, small_pass: bool) struct { streak: u8, should_shrink: bool } {
        if (small_pass) {
            const next = streak +| 1;
            if (next >= m4_small_pass_shrink_streak) return .{ .streak = 0, .should_shrink = true };
            return .{ .streak = next, .should_shrink = false };
        }
        return .{ .streak = 0, .should_shrink = false };
    }

    fn hasOversizedStorage(self: *const M4Slot) bool {
        return self.param_cap > m4_param_shrink_threshold or
            self.dispatches.capacity > m4_dispatches_shrink_cap or
            self.bind_recs.capacity > m4_dispatches_shrink_cap or
            self.ext_bufs.capacity > m4_ext_bufs_shrink_cap or
            self.ext_seen.capacity() > m4_ext_bufs_shrink_cap or
            self.dispatch_batch_buf.capacity > m4_dispatch_batch_shrink_cap;
    }

    fn shrinkOversized(self: *M4Slot) void {
        if (!self.hasOversizedStorage()) return;
        if (self.param_cap > m4_param_shrink_threshold) {
            const pool = objc_autoreleasePoolPush();
            defer objc_autoreleasePoolPop(pool);
            if (send(id, self.state.dev_raw, "newBufferWithLength:options:", .{ m4_param_init_cap, alias_options })) |new_buf| {
                M4State.addInternalBuffer(new_buf);
                M4State.removeInternalBuffer(self.param_buf);
                send(void, self.param_buf, "release", .{});
                commitSets();
                self.param_buf = new_buf;
                self.param_ptr = send([*]u8, new_buf, "contents", .{});
                self.param_addr = send(u64, new_buf, "gpuAddress", .{});
                self.param_cap = m4_param_init_cap;
                self.param_used = 0;
            }
        }
        if (self.dispatches.capacity > m4_dispatches_shrink_cap) {
            self.dispatches.clearAndFree(std.heap.c_allocator);
        }
        if (self.ext_bufs.capacity > m4_ext_bufs_shrink_cap) {
            self.ext_bufs.clearAndFree(std.heap.c_allocator);
        }
        if (self.ext_seen.capacity() > m4_ext_bufs_shrink_cap) {
            self.ext_seen.deinit(std.heap.c_allocator);
            self.ext_seen = .empty;
        }
        if (self.dispatch_batch_buf.capacity > m4_dispatch_batch_shrink_cap) {
            self.dispatch_batch_buf.clearAndFree(std.heap.c_allocator);
        }
        if (self.bind_recs.capacity > m4_dispatches_shrink_cap) {
            self.bind_recs.clearAndFree(std.heap.c_allocator);
        }
    }

    inline fn stageBytesAssumeCapacity(self: *M4Slot, data: []const u8) u64 {
        const off = self.param_used;
        if (data.len > 0) @memcpy(self.param_ptr[off..][0..data.len], data);
        self.param_used = off + alignParamLen(data.len);
        return self.param_addr + off;
    }

    fn stageBytes(self: *M4Slot, data: []const u8) u64 {
        self.ensureParamRoom(alignParamLen(data.len));
        return self.stageBytesAssumeCapacity(data);
    }

    fn attachExternalResidency(self: *M4Slot) void {
        if (self.ext_bufs.items.len == 0) return;
        if (self.ext_res_set == null) {
            var ns_error: id = null;
            const desc = send(id, send(id, objc_getClass("MTLResidencySetDescriptor"), "alloc", .{}), "init", .{});
            defer send(void, desc, "release", .{});
            self.ext_res_set = send(id, self.state.dev_raw, "newResidencySetWithDescriptor:error:", .{ desc, &ns_error }) orelse
                @panic("metal: failed to create external residency set for Metal 4 pass");
        } else {
            send(void, self.ext_res_set, "removeAllAllocations", .{});
        }
        for (self.ext_bufs.items) |buf| {
            send(void, self.ext_res_set, "addAllocation:", .{buf});
        }
        send(void, self.ext_res_set, "commit", .{});
        send(void, self.cmd, "useResidencySet:", .{self.ext_res_set});
        self.has_ext_res = true;
    }

    fn clearExternalResidency(self: *M4Slot) void {
        self.ext_bufs.clearRetainingCapacity();
        self.ext_seen.clearRetainingCapacity();
        if (self.has_ext_res) {
            send(void, self.ext_res_set, "removeAllAllocations", .{});
            send(void, self.ext_res_set, "commit", .{});
            self.has_ext_res = false;
        }
    }

    fn freeStaleBuffers(self: *M4Slot) void {
        if (self.stale_bufs.items.len == 0) return;
        for (self.stale_bufs.items) |buf| {
            M4State.removeInternalBuffer(buf);
            send(void, buf, "release", .{});
        }
        self.stale_bufs.clearRetainingCapacity();
    }

    fn recordSerialBinds(self: *M4Slot) void {
        const disp_idx = self.serial_dispatch_idx;
        self.serial_dispatch_idx += 1;
        // Emit only slots explicitly bound for THIS dispatch (not stale slots carried over in
        // `serial_buf_mask` from prior dispatches). On serial passes every dispatch is separated by
        // an encoder barrier, so each dispatch occupies its own level (`disp_idx`).
        var mask = self.serial_bound_this_dispatch;
        while (mask != 0) {
            const slot: BufferSlot = @intCast(@ctz(mask));
            mask &= mask - 1;
            const addr = self.cur_addr[slot];
            if (addr == std.math.maxInt(u64) or addr == 0) continue;
            const bbit = @as(u32, 1) << slot;
            const has_meta = (self.serial_meta_valid & bbit) != 0 and self.serial_bind_meta[slot].valid;
            const meta = self.serial_bind_meta[slot];
            const bytes: u64 = if (has_meta) meta.bytes else self.serial_buf_len[slot];
            self.bind_recs.append(std.heap.c_allocator, .{
                .level = disp_idx,
                .dispatch = disp_idx,
                .slot = slot,
                .pipe = self.cur_pipe,
                .gpu_addr = addr,
                .bytes = bytes,
                .rw = if (has_meta) meta.rw else .rw,
                .inplace = if (has_meta) meta.inplace else false,
            }) catch {};
        }
        self.serial_bound_this_dispatch = 0;
        self.serial_meta_pending = 0;
    }

    fn flushBindTelemetry(self: *M4Slot, ev_val: u64) void {
        if (self.bind_recs.items.len == 0) return;
        var name_buf: [128]u8 = undefined;
        for (self.bind_recs.items) |rec| {
            const kernel = lookupPipeName(rec.pipe, &name_buf);
            timeline.recordMemBind(.{
                .cb_seq = ev_val,
                .level = rec.level,
                .dispatch = rec.dispatch,
                .slot = rec.slot,
                .kernel = kernel,
                .gpu_addr = rec.gpu_addr,
                .bytes = rec.bytes,
                .rw = rec.rw.label(),
                .inplace = rec.inplace,
            });
        }
        self.bind_recs.clearRetainingCapacity();
    }

    fn destroy(self: *M4Slot) void {
        self.releaseFeedback();
        self.clearExternalResidency();
        self.ext_bufs.deinit(std.heap.c_allocator);
        self.ext_seen.deinit(std.heap.c_allocator);
        if (self.ext_res_set) |rs| send(void, rs, "release", .{});
        self.freeStaleBuffers();
        self.stale_bufs.deinit(std.heap.c_allocator);
        CounterChunk.releaseAll(self.counter_chunks.items);
        self.counter_chunks.deinit(std.heap.c_allocator);
        self.dispatches.deinit(std.heap.c_allocator);
        self.dispatch_batch_buf.deinit(std.heap.c_allocator);
        self.bind_recs.deinit(std.heap.c_allocator);
        M4State.removeInternalBuffer(self.param_buf);
        send(void, self.param_buf, "release", .{});
        send(void, self.arg_table, "release", .{});
        send(void, self.cmd, "release", .{});
        send(void, self.allocator, "release", .{});
        std.heap.c_allocator.destroy(self);
    }
};

const M4State = struct {
    dev_raw: id,
    queue: id,
    done_event: SharedEvent,
    /// Inference-thread residency mutation guard for `sets[0]` staging buffers (same single-thread contract
    /// as `keepResident` / `Buffer.release` / `commitSets`, mutex protects lazy slot creation).
    res_mu: std.c.pthread_mutex_t = .{},
    slot_mu: std.c.pthread_mutex_t = .{},
    commit_mu: std.c.pthread_mutex_t = .{},
    touch_mu: std.c.pthread_mutex_t = .{},
    err_mu: std.c.pthread_mutex_t = .{},
    fb_mu: std.c.pthread_mutex_t = .{},
    fb_cond: std.c.pthread_cond_t = .{},
    ev_val: u64 = 0,
    /// Per-commit completion + error ring indexed by `ev_val & fb_ring_mask`, storing
    /// `(ev_val << 1) | @intFromBool(had_error)` (0 = unseen). Zero heap alloc, out-of-order safe,
    /// and immune to overflow or out-of-order `Committed.release()` clobbering.
    fb_ring: [fb_ring_len]std.atomic.Value(u64) = @splat(.init(0)),
    fb_waiters: std.atomic.Value(u32) = .init(0),
    /// Earliest timed-out `ev_val` on this FIFO queue (0 when healthy) so commits behind a wedged CB
    /// fail fast instead of stacking `(N + 1) * m4_wait_timeout_ms`.
    stalled_val: std.atomic.Value(u64) = .init(0),
    /// In-flight feedback blocks holding a pointer to this `M4State` (drained in `deinit`).
    in_flight_fb: std.atomic.Value(u32) = .init(0),
    // Error text follows the same event as the feedback bit. A later
    // cancellation must not replace the original out-of-memory diagnosis.
    errors: [fb_ring_len]?[]u8 = @splat(null),
    touch_alloc: id,
    touch_cb: id,
    touch_ev_val: u64 = 0,
    counter_heap_ok: bool = false,
    has_sample_timestamps: bool = false,
    ts_freq: u64 = std.time.ns_per_s,
    cal_cpu_ns: u64 = 0,
    cal_gpu_ticks: u64 = 0,
    cal_last_ns: u64 = 0,
    free_slots: ?*M4Slot = null,
    free_slots_count: usize = 0,
    all_slots: std.ArrayList(*M4Slot) = .empty,
    next_retired: ?*M4State = null,
    quarantined: ?*M4Slot = null,

    const fb_ring_len: usize = 1024;
    const fb_ring_mask: usize = fb_ring_len - 1;

    fn commitWithErrorFeedback(self: *M4State, cmd: id, ev_val: u64) void {
        var raw_cb = cmd;
        const co = send(id, send(id, objc_getClass("MTL4CommitOptions"), "alloc", .{}), "init", .{});
        var blk: ErrorFeedbackBlock = .{
            .isa = @ptrCast(&_NSConcreteStackBlock),
            .flags = block_has_copy_dispose | block_has_signature,
            .invoke = &errorBlockInvoke,
            .descriptor = &error_block_descriptor,
            .state = self,
            .ev_val = ev_val,
        };
        send(void, co, "addFeedbackHandler:", .{@as(id, @ptrCast(&blk))});
        send(void, self.queue, "commit:count:options:", .{ @as(*const id, &raw_cb), @as(usize, 1), co });
        send(void, co, "release", .{});
    }

    fn waitEvent(self: *M4State, ev: u64, box: ?*FeedbackBox, timeout_ms: u64) bool {
        return self.waitEventInner(ev, box, timeout_ms, false);
    }

    fn waitEventInner(self: *M4State, ev: u64, box: ?*FeedbackBox, timeout_ms: u64, probe: bool) bool {
        if (self.done_event.signaledValue() >= ev) return true;
        var remaining = timeout_ms;
        while (remaining != 0 and (probe or !self.isStalled(ev))) {
            if (box) |fb| {
                if (fb.ready.load(.acquire) and fb.had_error) break;
            } else if (self.feedbackHadError(ev)) break;
            const slice: u64 = @min(remaining, 250);
            if (self.done_event.waitUntilSignaledValue(ev, slice)) return true;
            remaining -= slice;
        }
        if (self.done_event.signaledValue() >= ev) return true;
        self.noteStalled(ev);
        return false;
    }

    fn noteStalled(self: *M4State, ev_val: u64) void {
        if (ev_val == 0) return;
        var cur = self.stalled_val.load(.acquire);
        while (cur == 0 or ev_val < cur) {
            cur = self.stalled_val.cmpxchgWeak(cur, ev_val, .acq_rel, .acquire) orelse break;
        }
    }

    fn isStalled(self: *M4State, ev_val: u64) bool {
        const s = self.stalled_val.load(.acquire);
        return s != 0 and ev_val >= s;
    }

    fn lastSubmitted(self: *M4State) u64 {
        _ = std.c.pthread_mutex_lock(&self.commit_mu);
        defer _ = std.c.pthread_mutex_unlock(&self.commit_mu);
        return self.ev_val;
    }

    fn noteFeedbackDone(self: *M4State, ev_val: u64, had_error: bool) void {
        if (ev_val == 0) return;
        const entry: u64 = (ev_val << 1) | @as(u64, @intFromBool(had_error));
        const slot_atom = &self.fb_ring[@intCast(ev_val & fb_ring_mask)];
        var cur = slot_atom.load(.monotonic);
        while ((cur >> 1) < ev_val) {
            cur = slot_atom.cmpxchgWeak(cur, entry, .seq_cst, .monotonic) orelse break;
        }
        if (self.fb_waiters.load(.seq_cst) != 0) {
            _ = std.c.pthread_mutex_lock(&self.fb_mu);
            _ = std.c.pthread_cond_broadcast(&self.fb_cond);
            _ = std.c.pthread_mutex_unlock(&self.fb_mu);
        }
    }

    fn waitFeedback(self: *M4State, target_ev: u64, timeout_ns: u64) u64 {
        if (target_ev == 0) return 0;
        const slot_atom = &self.fb_ring[@intCast(target_ev & fb_ring_mask)];
        var cur = slot_atom.load(.acquire);
        if ((cur >> 1) >= target_ev) return cur;
        var spins: usize = 0;
        while (spins < 128) : (spins += 1) {
            cur = slot_atom.load(.acquire);
            if ((cur >> 1) >= target_ev) return cur;
            std.atomic.spinLoopHint();
        }
        _ = self.fb_waiters.fetchAdd(1, .seq_cst);
        defer _ = self.fb_waiters.fetchSub(1, .seq_cst);
        // Dekker SC check: `.seq_cst` load strictly after `fb_waiters.fetchAdd(1, .seq_cst)` pairs
        // with `noteFeedbackDone`'s `.seq_cst` CAS + `fb_waiters.load(.seq_cst)`.
        cur = slot_atom.load(.seq_cst);
        if ((cur >> 1) >= target_ev) return cur;
        _ = std.c.pthread_mutex_lock(&self.fb_mu);
        defer _ = std.c.pthread_mutex_unlock(&self.fb_mu);
        cur = slot_atom.load(.seq_cst);
        if ((cur >> 1) >= target_ev) return cur;
        var ts: std.c.timespec = undefined;
        _ = std.c.clock_gettime(.REALTIME, &ts);
        const add_sec: isize = @intCast(timeout_ns / std.time.ns_per_s);
        const add_ns: isize = @intCast(timeout_ns % std.time.ns_per_s);
        ts.sec += add_sec;
        ts.nsec += add_ns;
        if (ts.nsec >= std.time.ns_per_s) {
            ts.sec += 1;
            ts.nsec -= std.time.ns_per_s;
        }
        while ((cur >> 1) < target_ev) {
            if (std.c.pthread_cond_timedwait(&self.fb_cond, &self.fb_mu, &ts) != .SUCCESS) break;
            cur = slot_atom.load(.seq_cst);
        }
        return slot_atom.load(.seq_cst);
    }

    fn recordErrorSlice(self: *M4State, ev: u64, msg: []const u8) void {
        _ = std.c.pthread_mutex_lock(&self.err_mu);
        defer _ = std.c.pthread_mutex_unlock(&self.err_mu);
        const idx = ev & fb_ring_mask;
        if (self.fb_ring[idx].load(.acquire) >> 1 > ev) return;
        const allocator = std.heap.c_allocator;
        if (self.errors[idx]) |prior| allocator.free(prior);
        self.errors[idx] = allocator.dupe(u8, msg) catch null;
    }

    fn noteLastError(self: *M4State, ev: u64) void {
        _ = std.c.pthread_mutex_lock(&self.err_mu);
        defer _ = std.c.pthread_mutex_unlock(&self.err_mu);
        const text: []const u8 = if (self.errors[ev & fb_ring_mask]) |msg| msg else "the Metal 4 command buffer failed";
        noteError(null, text);
    }

    fn feedbackHadError(self: *M4State, ev_val: u64) bool {
        if (ev_val == 0) return false;
        const entry = self.fb_ring[@intCast(ev_val & fb_ring_mask)].load(.acquire);
        return (entry >> 1) == ev_val and (entry & 1) != 0;
    }

    /// Adds an internal Metal 4 parameter staging buffer to `sets[0]` (the permanent pool residency set,
    /// without altering `sets[0].bytes`) so `q4` never exceeds Apple's 32-residency-set queue limit.
    fn addInternalBuffer(buf: id) void {
        const guard_deep = timeline.memGuardDeepEnabled();
        var added = false;
        {
            _ = std.c.pthread_mutex_lock(&sets_mu);
            defer _ = std.c.pthread_mutex_unlock(&sets_mu);
            if (n_sets > 0) {
                send(void, sets[0].raw, "addAllocation:", .{buf});
                sets[0].dirty = true;
                any_dirty.store(true, .release);
                added = true;
                if (guard_deep) {
                    @branchHint(.unlikely);
                    guardResidencyPut(buf, .resident);
                }
            }
        }
        if (added and guard_deep) {
            @branchHint(.unlikely);
            emitGuardResidencyLife("residency_add", buf, bufferHostPtrForGuard(buf), 0, @returnAddress());
        }
    }

    fn removeInternalBuffer(buf: id) void {
        const guard_deep = timeline.memGuardDeepEnabled();
        var removed = false;
        {
            _ = std.c.pthread_mutex_lock(&sets_mu);
            defer _ = std.c.pthread_mutex_unlock(&sets_mu);
            if (n_sets > 0) {
                send(void, sets[0].raw, "removeAllocation:", .{buf});
                sets[0].dirty = true;
                any_dirty.store(true, .release);
                removed = true;
                if (guard_deep) {
                    @branchHint(.unlikely);
                    guardResidencyPut(buf, .removed_uncommitted);
                }
            }
        }
        if (removed and guard_deep) {
            @branchHint(.unlikely);
            emitGuardResidencyLife("residency_remove", buf, bufferHostPtrForGuard(buf), 0, @returnAddress());
        }
    }

    fn createSlot(self: *M4State) error{ MetalUnavailable, OutOfMemory }!*M4Slot {
        const pool = objc_autoreleasePoolPush();
        defer objc_autoreleasePoolPop(pool);

        const allocator = send(id, self.dev_raw, "newCommandAllocator", .{}) orelse return error.MetalUnavailable;
        errdefer send(void, allocator, "release", .{});

        const cmd = send(id, self.dev_raw, "newCommandBuffer", .{}) orelse return error.MetalUnavailable;
        errdefer send(void, cmd, "release", .{});

        const at_desc = send(id, send(id, objc_getClass("MTL4ArgumentTableDescriptor"), "alloc", .{}), "init", .{}) orelse return error.MetalUnavailable;
        defer send(void, at_desc, "release", .{});
        send(void, at_desc, "setMaxBufferBindCount:", .{@as(usize, max_buffer_slots)});
        send(void, at_desc, "setMaxTextureBindCount:", .{@as(usize, 0)});
        send(void, at_desc, "setMaxSamplerStateBindCount:", .{@as(usize, 0)});
        send(void, at_desc, "setInitializeBindings:", .{@as(u8, 0)});
        var ns_error: id = null;
        const arg_table = send(id, self.dev_raw, "newArgumentTableWithDescriptor:error:", .{ at_desc, &ns_error }) orelse return error.MetalUnavailable;
        errdefer send(void, arg_table, "release", .{});

        const param_buf = send(id, self.dev_raw, "newBufferWithLength:options:", .{ m4_param_init_cap, alias_options }) orelse return error.MetalUnavailable;
        errdefer send(void, param_buf, "release", .{});

        const slot = try std.heap.c_allocator.create(M4Slot);
        M4State.addInternalBuffer(param_buf);
        slot.* = .{
            .allocator = allocator,
            .cmd = cmd,
            .arg_table = arg_table,
            .param_buf = param_buf,
            .param_ptr = send([*]u8, param_buf, "contents", .{}),
            .param_addr = send(u64, param_buf, "gpuAddress", .{}),
            .param_cap = m4_param_init_cap,
            .state = self,
        };
        return slot;
    }

    fn acquireSlot(self: *M4State) *M4Slot {
        self.reclaimSignaled();
        const slot: *M4Slot = blk: {
            _ = std.c.pthread_mutex_lock(&self.slot_mu);
            defer _ = std.c.pthread_mutex_unlock(&self.slot_mu);
            if (self.free_slots) |s| {
                self.free_slots = s.next_free;
                s.next_free = null;
                self.free_slots_count -= 1;
                s.checked_out = true;
                break :blk s;
            }
            const fresh = self.createSlot() catch @panic("metal: failed to allocate Metal 4 command slot");
            fresh.checked_out = true;
            self.all_slots.append(std.heap.c_allocator, fresh) catch @panic("metal: out of memory tracking Metal 4 slots");
            break :blk fresh;
        };
        send(void, slot.allocator, "reset", .{});
        send(void, slot.cmd, "beginCommandBufferWithAllocator:", .{slot.allocator});
        slot.param_used = 0;
        slot.param_grew = false;
        slot.wait_event_n = 0;
        slot.cur_pipe = null;
        slot.cur_pso_id = 0;
        slot.cur_addr = @splat(std.math.maxInt(u64));
        slot.queue_barrier_done = false;
        slot.ordering = .concurrent;
        slot.ev_val = 0;
        slot.timed_out = false;
        slot.fb_state = .none;
        slot.dispatches.clearRetainingCapacity();
        slot.bind_recs.clearRetainingCapacity();
        slot.serial_buf_mask = 0;
        slot.serial_bound_this_dispatch = 0;
        slot.serial_meta_valid = 0;
        slot.serial_meta_pending = 0;
        slot.serial_dispatch_idx = 0;
        slot.timing = if (self.counter_heap_ok)
            if (timeline.dispatchGranularity()) |gran| .{ .active = .{ .gran = gran } } else .off
        else
            .off;
        if (slot.timing == .active and self.has_sample_timestamps) {
            const now = timeline.nowNs();
            if (self.cal_cpu_ns == 0 or now -| self.cal_last_ns >= 2 * std.time.ns_per_s) {
                var cpu_ts: u64 = 0;
                var gpu_ts: u64 = 0;
                send(void, self.dev_raw, "sampleTimestamps:gpuTimestamp:", .{ &cpu_ts, &gpu_ts });
                if (cpu_ts > 0 and gpu_ts > 0) {
                    self.cal_cpu_ns = cpu_ts;
                    self.cal_gpu_ticks = gpu_ts;
                    self.cal_last_ns = now;
                }
            }
        }
        slot.ext_bufs.clearRetainingCapacity();
        slot.ext_seen.clearRetainingCapacity();
        return slot;
    }

    fn recycleSlot(self: *M4State, slot: *M4Slot) void {
        if (slot.timed_out and self.done_event.signaledValue() < slot.ev_val) {
            _ = std.c.pthread_mutex_lock(&self.slot_mu);
            defer _ = std.c.pthread_mutex_unlock(&self.slot_mu);
            slot.checked_out = false;
            slot.next_free = self.quarantined;
            self.quarantined = slot;
            return;
        }
        slot.releaseFeedback();
        const small_pass = slot.isSmallPass();
        const streak_step = M4Slot.updateSmallPassStreak(slot.small_pass_streak, small_pass);
        slot.small_pass_streak = streak_step.streak;
        slot.clearExternalResidency();
        slot.freeStaleBuffers();
        CounterChunk.releaseAll(slot.counter_chunks.items);
        slot.counter_chunks.clearRetainingCapacity();
        if (streak_step.should_shrink) slot.shrinkOversized();
        var destroy_excess = false;
        {
            _ = std.c.pthread_mutex_lock(&self.slot_mu);
            defer _ = std.c.pthread_mutex_unlock(&self.slot_mu);
            if (self.free_slots_count >= m4_max_cached_slots) {
                if (std.mem.indexOfScalar(*M4Slot, self.all_slots.items, slot)) |idx| {
                    _ = self.all_slots.swapRemove(idx);
                }
                destroy_excess = true;
            } else {
                slot.checked_out = false;
                slot.next_free = self.free_slots;
                self.free_slots = slot;
                self.free_slots_count += 1;
            }
        }
        if (destroy_excess) {
            // `slot.destroy()` marks `sets[0]` dirty via `removeInternalBuffer`; leave residency
            // commit batched to the caller (`Scheduler.waitUpto`'s single `metal.commitResident()`,
            // the next `Pass.commit*`, or `M4State.destroy()`) so releasing a burst of excess
            // slots never storms `-[MTLResidencySet commit]` once per slot.
            slot.destroy();
        }
    }

    fn reclaimSignaled(self: *M4State) void {
        var ready_head: ?*M4Slot = null;
        {
            _ = std.c.pthread_mutex_lock(&self.slot_mu);
            defer _ = std.c.pthread_mutex_unlock(&self.slot_mu);
            if (self.quarantined == null) return;
            const done = self.done_event.signaledValue();
            var link = &self.quarantined;
            while (link.*) |slot| {
                if (slot.ev_val <= done) {
                    link.* = slot.next_free;
                    slot.timed_out = false;
                    slot.checked_out = true;
                    slot.next_free = ready_head;
                    ready_head = slot;
                } else link = &slot.next_free;
            }
        }
        while (ready_head) |slot| {
            ready_head = slot.next_free;
            slot.next_free = null;
            self.recycleSlot(slot);
        }
    }

    fn hasQuarantined(self: *M4State) bool {
        _ = std.c.pthread_mutex_lock(&self.slot_mu);
        defer _ = std.c.pthread_mutex_unlock(&self.slot_mu);
        return self.quarantined != null;
    }

    // A late timing read or an open encoder may still own a slot even after
    // the last ObjC block has been disposed. A timeout alone proves neither
    // GPU completion nor cancellation.
    fn canDestroy(self: *M4State) bool {
        if (self.in_flight_fb.load(.acquire) != 0) return false;
        const done = self.done_event.signaledValue();
        if (self.touch_ev_val > done and
            self.fb_ring[self.touch_ev_val & fb_ring_mask].load(.acquire) >> 1 != self.touch_ev_val) return false;
        _ = std.c.pthread_mutex_lock(&self.slot_mu);
        defer _ = std.c.pthread_mutex_unlock(&self.slot_mu);
        for (self.all_slots.items) |slot| {
            if (slot.checked_out) return false;
            if (slot.ev_val <= done) continue;
            switch (slot.fb_state) {
                .armed => |box| if (!box.ready.load(.acquire)) return false,
                .none, .err_fb, .latched_err => if (self.fb_ring[slot.ev_val & fb_ring_mask].load(.acquire) >> 1 != slot.ev_val) return false,
            }
        }
        return true;
    }

    fn deinit(self: *M4State) void {
        self.retireState();
    }

    // Retire with residency intact. Only destroy releases the queue and its sets.
    fn retireState(self: *M4State) void {
        {
            _ = std.c.pthread_mutex_lock(&retired_mu);
            defer _ = std.c.pthread_mutex_unlock(&retired_mu);
            self.next_retired = retired_states;
            retired_states = self;
            has_retired.store(true, .release);
        }
        reapRetired();
    }

    fn destroy(self: *M4State) void {
        for (self.all_slots.items) |slot| slot.destroy();
        self.all_slots.deinit(std.heap.c_allocator);
        for (self.errors) |msg| if (msg) |bytes| std.heap.c_allocator.free(bytes);
        commitSets();
        send(void, self.touch_cb, "release", .{});
        send(void, self.touch_alloc, "release", .{});
        self.done_event.release();
        send(void, self.queue, "release", .{});
        _ = std.c.pthread_cond_destroy(&self.fb_cond);
        _ = std.c.pthread_mutex_destroy(&self.fb_mu);
        _ = std.c.pthread_mutex_destroy(&self.err_mu);
        _ = std.c.pthread_mutex_destroy(&self.touch_mu);
        _ = std.c.pthread_mutex_destroy(&self.commit_mu);
        _ = std.c.pthread_mutex_destroy(&self.slot_mu);
        _ = std.c.pthread_mutex_destroy(&self.res_mu);
        std.heap.c_allocator.destroy(self);
    }
};

// Synchronized retired Metal 4 states across primary and secondary queues.
// Block disposal just drops its reference, even if the driver calls it much later.
var retired_mu: std.c.pthread_mutex_t = .{};
var has_retired: std.atomic.Value(bool) = .init(false);
var retired_states: ?*M4State = null;

fn reapRetired() void {
    var ready: ?*M4State = null;
    {
        _ = std.c.pthread_mutex_lock(&retired_mu);
        defer _ = std.c.pthread_mutex_unlock(&retired_mu);
        var link = &retired_states;
        while (link.*) |state| {
            if (state.canDestroy()) {
                link.* = state.next_retired;
                state.next_retired = ready;
                ready = state;
            } else link = &state.next_retired;
        }
        has_retired.store(retired_states != null, .release);
    }
    while (ready) |state| {
        const next = state.next_retired;
        state.destroy();
        ready = next;
    }
}

/// Probes Metal 4 (`MTL4*`) availability strictly at runtime via `supportsFamily:MTLGPUFamilyMetal4` and
/// verified ObjC classes/method type encodings. `MTLGPUFamilyMetal4` (`5002`) is supported on Apple Silicon
/// running macOS 26+; returns `null` on macOS < 26, older GPUs, or any ABI mismatch so Sushi falls back
/// cleanly to Metal 3 with zero compile-time Metal 4 dependency.
fn probeMetal4(raw: id) ?*M4State {
    return probeMetal4Inner(raw) catch null;
}

fn probeMetal4Inner(raw: id) error{ MetalUnavailable, OutOfMemory }!*M4State {
    const pool = objc_autoreleasePoolPush();
    defer objc_autoreleasePoolPop(pool);

    if (!verifyObjcMethod(raw, sel("supportsFamily:"), "B@:q", false)) return error.MetalUnavailable;
    if (send(u8, raw, "supportsFamily:", .{mtl_gpu_family_metal4}) == 0) return error.MetalUnavailable;

    const req_classes = .{
        "MTL4CommandQueueDescriptor",
        "MTL4ArgumentTableDescriptor",
        "MTL4CommitOptions",
    };
    inline for (req_classes) |cls_name| {
        if (!verifyObjcMethod(objc_getClass(cls_name), sel("alloc"), "@@:", true)) return error.MetalUnavailable;
    }

    const dev_methods = .{
        .{ "newMTL4CommandQueueWithDescriptor:error:", "@@:@^@" },
        .{ "newCommandAllocator", "@@:" },
        .{ "newCommandBuffer", "@@:" },
        .{ "newArgumentTableWithDescriptor:error:", "@@:@^@" },
    };
    inline for (dev_methods) |m| {
        if (!verifyObjcMethod(raw, sel(m[0]), m[1], false)) return error.MetalUnavailable;
    }

    // Leave `feedbackQueue` nil so Metal allocates and owns its internal serial feedback queue
    // (on macOS 27.2, `MTL4CommandQueueDescriptor.setFeedbackQueue:` does not retain the queue yet
    // `-[MTL4CommandQueueDescriptor dealloc]` releases it, causing an over-release trap on caller-owned queues).
    const qdesc = send(id, send(id, objc_getClass("MTL4CommandQueueDescriptor"), "alloc", .{}), "init", .{}) orelse return error.MetalUnavailable;
    defer send(void, qdesc, "release", .{});

    var ns_error: id = null;
    const q4 = send(id, raw, "newMTL4CommandQueueWithDescriptor:error:", .{ qdesc, &ns_error }) orelse return error.MetalUnavailable;
    errdefer send(void, q4, "release", .{});

    const q4_methods = .{
        .{ "commit:count:", "v@:^@Q" },
        .{ "commit:count:options:", "v@:^@Q@" },
        .{ "signalEvent:value:", "v@:@Q" },
        .{ "waitForEvent:value:", "v@:@Q" },
        .{ "addResidencySet:", "v@:@" },
        .{ "removeResidencySet:", "v@:@" },
    };
    inline for (q4_methods) |m| {
        if (!verifyObjcMethod(q4, sel(m[0]), m[1], false)) return error.MetalUnavailable;
    }

    const done_ev_raw = send(id, raw, "newSharedEvent", .{}) orelse return error.MetalUnavailable;
    errdefer send(void, done_ev_raw, "release", .{});
    const ev_methods = .{
        .{ "signaledValue", "Q@:" },
        .{ "setSignaledValue:", "v@:Q" },
        .{ "waitUntilSignaledValue:timeoutMS:", "B@:QQ" },
    };
    inline for (ev_methods) |m| {
        if (!verifyObjcMethod(done_ev_raw, sel(m[0]), m[1], false)) return error.MetalUnavailable;
    }

    const rdesc = send(id, send(id, objc_getClass("MTLResidencySetDescriptor"), "alloc", .{}), "init", .{}) orelse return error.MetalUnavailable;
    defer send(void, rdesc, "release", .{});
    const probe_res = send(id, raw, "newResidencySetWithDescriptor:error:", .{ rdesc, &ns_error }) orelse return error.MetalUnavailable;
    defer send(void, probe_res, "release", .{});
    if (!verifyObjcMethod(probe_res, sel("removeAllAllocations"), "v@:", false)) return error.MetalUnavailable;

    const touch_alloc = send(id, raw, "newCommandAllocator", .{}) orelse return error.MetalUnavailable;
    errdefer send(void, touch_alloc, "release", .{});
    if (!verifyObjcMethod(touch_alloc, sel("reset"), "v@:", false)) return error.MetalUnavailable;

    const touch_cb = send(id, raw, "newCommandBuffer", .{}) orelse return error.MetalUnavailable;
    errdefer send(void, touch_cb, "release", .{});
    const cb_methods = .{
        .{ "beginCommandBufferWithAllocator:", "v@:@" },
        .{ "endCommandBuffer", "v@:" },
        .{ "computeCommandEncoder", "@@:" },
        .{ "useResidencySet:", "v@:@" },
    };
    inline for (cb_methods) |m| {
        if (!verifyObjcMethod(touch_cb, sel(m[0]), m[1], false)) return error.MetalUnavailable;
    }

    const at_desc = send(id, send(id, objc_getClass("MTL4ArgumentTableDescriptor"), "alloc", .{}), "init", .{}) orelse return error.MetalUnavailable;
    defer send(void, at_desc, "release", .{});
    const atd_methods = .{
        .{ "setMaxBufferBindCount:", "v@:Q" },
        .{ "setMaxTextureBindCount:", "v@:Q" },
        .{ "setMaxSamplerStateBindCount:", "v@:Q" },
        .{ "setInitializeBindings:", "v@:B" },
    };
    inline for (atd_methods) |m| {
        if (!verifyObjcMethod(at_desc, sel(m[0]), m[1], false)) return error.MetalUnavailable;
    }
    send(void, at_desc, "setMaxBufferBindCount:", .{@as(usize, max_buffer_slots)});
    send(void, at_desc, "setMaxTextureBindCount:", .{@as(usize, 0)});
    send(void, at_desc, "setMaxSamplerStateBindCount:", .{@as(usize, 0)});
    send(void, at_desc, "setInitializeBindings:", .{@as(u8, 0)});
    const probe_at = send(id, raw, "newArgumentTableWithDescriptor:error:", .{ at_desc, &ns_error }) orelse return error.MetalUnavailable;
    defer send(void, probe_at, "release", .{});
    if (!verifyObjcMethod(probe_at, sel("setAddress:atIndex:"), "v@:QQ", false)) return error.MetalUnavailable;

    const probe_co = send(id, send(id, objc_getClass("MTL4CommitOptions"), "alloc", .{}), "init", .{}) orelse return error.MetalUnavailable;
    defer send(void, probe_co, "release", .{});
    if (!verifyObjcMethod(probe_co, sel("addFeedbackHandler:"), "v@:@?", false)) return error.MetalUnavailable;

    const probe_buf = send(id, raw, "newBufferWithLength:options:", .{ @as(usize, 64), alias_options }) orelse return error.MetalUnavailable;
    defer send(void, probe_buf, "release", .{});
    if (!verifyObjcMethod(probe_buf, sel("gpuAddress"), "Q@:", false)) return error.MetalUnavailable;

    // Verify MTL4ComputeCommandEncoder selector encodings before committing to Metal 4.
    send(void, touch_cb, "beginCommandBufferWithAllocator:", .{touch_alloc});
    const probe_enc = send(id, touch_cb, "computeCommandEncoder", .{}) orelse {
        send(void, touch_cb, "endCommandBuffer", .{});
        return error.MetalUnavailable;
    };
    const has_end_encoding = verifyObjcMethod(probe_enc, sel("endEncoding"), "v@:", false);
    const enc_ok = blk: {
        if (!has_end_encoding) break :blk false;
        const enc_methods = .{
            .{ "setComputePipelineState:", "v@:@" },
            .{ "setArgumentTable:", "v@:@" },
            .{ "dispatchThreads:threadsPerThreadgroup:", "v@:{?=QQQ}{?=QQQ}" },
            .{ "dispatchThreadgroups:threadsPerThreadgroup:", "v@:{?=QQQ}{?=QQQ}" },
            .{ "dispatchThreadgroupsWithIndirectBuffer:threadsPerThreadgroup:", "v@:Q{?=QQQ}" },
            .{ "barrierAfterQueueStages:beforeStages:visibilityOptions:", "v@:QQQ" },
            .{ "barrierAfterEncoderStages:beforeEncoderStages:visibilityOptions:", "v@:QQQ" },
            .{ "waitForFence:beforeEncoderStages:", "v@:@Q" },
            .{ "updateFence:afterEncoderStages:", "v@:@Q" },
        };
        inline for (enc_methods) |m| {
            if (!verifyObjcMethod(probe_enc, sel(m[0]), m[1], false)) break :blk false;
        }
        const fill_ok = verifyObjcMethod(probe_enc, sel("fillBuffer:range:value:"), "v@:@{_NSRange=QQ}C", false) or
            verifyObjcMethod(probe_enc, sel("fillBuffer:range:value:"), "v@:@{?=QQ}C", false);
        break :blk fill_ok;
    };
    const counter_heap_ok = blk: {
        if (!verifyObjcMethod(objc_getClass("MTL4CounterHeapDescriptor"), sel("alloc"), "@@:", true)) break :blk false;
        if (!verifyObjcMethod(raw, sel("newCounterHeapWithDescriptor:error:"), "@@:@^@", false)) break :blk false;
        if (!verifyObjcMethod(raw, sel("queryTimestampFrequency"), "Q@:", false)) break :blk false;
        if (!verifyObjcMethod(probe_enc, sel("writeTimestampWithGranularity:intoHeap:atIndex:"), "v@:q@Q", false)) break :blk false;
        const ch_desc = send(id, send(id, objc_getClass("MTL4CounterHeapDescriptor"), "alloc", .{}), "init", .{}) orelse break :blk false;
        defer send(void, ch_desc, "release", .{});
        if (!verifyObjcMethod(ch_desc, sel("setType:"), "v@:q", false)) break :blk false;
        if (!verifyObjcMethod(ch_desc, sel("setCount:"), "v@:Q", false)) break :blk false;
        send(void, ch_desc, "setType:", .{mtl4_counter_heap_type_timestamp});
        send(void, ch_desc, "setCount:", .{@as(usize, 2)});
        _ = std.c.pthread_mutex_lock(&counter_mu);
        defer _ = std.c.pthread_mutex_unlock(&counter_mu);
        for (&counter_heaps) |*heap| {
            if (heap.raw == null) break;
        } else break :blk false;
        const probe_heap = send(id, raw, "newCounterHeapWithDescriptor:error:", .{ ch_desc, &ns_error }) orelse break :blk false;
        defer send(void, probe_heap, "release", .{});
        const resolve_ok = verifyObjcMethod(probe_heap, sel("resolveCounterRange:"), "@@:{_NSRange=QQ}", false) or
            verifyObjcMethod(probe_heap, sel("resolveCounterRange:"), "@@:{?=QQ}", false);
        break :blk resolve_ok;
    };
    const ts_freq: u64 = if (counter_heap_ok) blk: {
        const f = send(u64, raw, "queryTimestampFrequency", .{});
        break :blk if (f > 0) f else std.time.ns_per_s;
    } else std.time.ns_per_s;
    const has_sample_timestamps = verifyObjcMethod(raw, sel("sampleTimestamps:gpuTimestamp:"), "v@:^Q^Q", false);

    if (has_end_encoding) send(void, probe_enc, "endEncoding", .{});
    send(void, touch_cb, "endCommandBuffer", .{});
    send(void, touch_alloc, "reset", .{});
    if (!enc_ok) return error.MetalUnavailable;

    const m4 = try std.heap.c_allocator.create(M4State);
    m4.* = .{
        .dev_raw = raw,
        .queue = q4,
        .done_event = .{ .raw = done_ev_raw },
        .touch_alloc = touch_alloc,
        .touch_cb = touch_cb,
        .counter_heap_ok = counter_heap_ok,
        .has_sample_timestamps = has_sample_timestamps,
        .ts_freq = ts_freq,
    };
    return m4;
}

pub const Device = struct {
    raw: id,
    queue: id,
    has_unretained: bool = false,
    m4: ?*M4State = null,

    // Inference thread only. Check before opening a pass or acquiring a slot.
    pub fn unavailable(dev: *const Device) bool {
        if (gpu_unhealthy.load(.acquire)) return true;
        const state = dev.m4 orelse return false;
        return state.stalled_val.load(.acquire) != 0;
    }

    pub fn metal4Active(dev: *const Device) bool {
        return dev.m4 != null;
    }

    fn checkAbi(raw: id) Error!void {
        const dev_methods = .{
            .{ "name", "@@:" },
            .{ "registryID", "Q@:" },
            .{ "currentAllocatedSize", "Q@:" },
            .{ "recommendedMaxWorkingSetSize", "Q@:" },
            .{ "maxBufferLength", "Q@:" },
            .{ "newCommandQueueWithMaxCommandBufferCount:", "@@:Q" },
            .{ "newResidencySetWithDescriptor:error:", "@@:@^@" },
            .{ "newBinaryArchiveWithDescriptor:error:", "@@:@^@" },
            .{ "newLibraryWithURL:error:", "@@:@^@" },
            .{ "newLibraryWithSource:options:error:", "@@:@@^@" },
            .{ "newComputePipelineStateWithFunction:error:", "@@:@^@" },
            .{ "newComputePipelineStateWithDescriptor:options:reflection:error:", "@@:@Q^@^@" },
            .{ "newSharedEvent", "@@:" },
            .{ "newFence", "@@:" },
        };
        inline for (dev_methods) |m| {
            if (!verifyObjcMethod(raw, sel(m[0]), m[1], false)) {
                noteError(null, "Metal selector ABI mismatch on MTLDevice: " ++ m[0]);
                return error.MetalUnavailable;
            }
        }
        const classes = .{
            "MTLResidencySetDescriptor",
            "MTLBinaryArchiveDescriptor",
            "MTLComputePipelineDescriptor",
            "MTLFunctionConstantValues",
            "MTLCompileOptions",
        };
        inline for (classes) |cls_name| {
            if (!verifyObjcMethod(objc_getClass(cls_name), sel("alloc"), "@@:", true)) {
                noteError(null, "Metal class ABI mismatch: " ++ cls_name);
                return error.MetalUnavailable;
            }
        }
    }

    fn newM3CommandBuffer(dev: *const Device) id {
        if (dev.has_unretained) return send(id, dev.queue, "commandBufferWithUnretainedReferences", .{});
        return send(id, dev.queue, "commandBuffer", .{});
    }

    fn open() Error!Device {
        const raw = rawDevice() orelse return error.MetalUnavailable;
        try checkAbi(raw);
        replay_sels = try ReplaySels.init();
        replay_sels_ready = true;
        const m4_env = parseMetal4Env(std.c.getenv("SUSHI_METAL4"));
        const m4: ?*M4State = if (m4_env != .force_off) probeMetal4(raw) else null;
        errdefer if (m4) |s| s.deinit();
        const queue: id = if (m4 == null)
            (send(id, raw, "newCommandQueueWithMaxCommandBufferCount:", .{@as(usize, 256)}) orelse return error.MetalUnavailable)
        else
            null;
        errdefer if (queue != null) send(void, queue, "release", .{});
        const has_unretained = if (queue != null)
            verifyObjcMethod(queue, sel("commandBufferWithUnretainedReferences"), "@@:", false)
        else
            false;
        const dev: Device = .{ .raw = raw, .queue = queue, .has_unretained = has_unretained, .m4 = m4 };
        // Every buffer of ours is in a queue-attached residency set: a command buffer then finds its buffers resident
        // without per-resource tracking. The first set (`sets[0]`, `.pool`, non-wired) is made now so a refusal is the
        // open's. Persistent `requestResidency` wiring is reserved for static `.mapped`/`.arena` sets within
        // `wired_cap_bytes`.
        const rec_ws = send(usize, raw, "recommendedMaxWorkingSetSize", .{});
        set_cap = @max(rec_ws / 100 * set_percent, set_floor);
        wired_cap_bytes = computeWiredCapBytes(rec_ws, sysctlIogpuWiredLimitBytes());
        _ = addSet(&dev, .pool, false) orelse return error.MetalUnavailable;
        return dev;
    }

    /// What Metal has allocated for this process on the device: every buffer, heap and resource, MLX's included.
    pub fn currentAllocatedSize(dev: *const Device) usize {
        if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_Device_currentAllocatedSize", @TypeOf(currentAllocatedSize), .{dev});
        return send(usize, dev.raw, "currentAllocatedSize", .{});
    }

    /// Metal's `MTLDevice.recommendedMaxWorkingSetSize` queried directly without opening Cooler's command queue.
    pub fn recommendedMaxWorkingSetSize() usize {
        if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_Device_recommendedMaxWorkingSetSize", @TypeOf(recommendedMaxWorkingSetSize), .{});
        if (comptime builtin.os.tag != .macos) return 0;
        const raw = rawDevice() orelse return 0;
        return send(usize, raw, "recommendedMaxWorkingSetSize", .{});
    }

    /// Maximum single `MTLBuffer` allocation length in bytes supported by this device (`MTLDevice.maxBufferLength`).
    pub fn maxBufferLength(dev: *const Device) usize {
        if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_Device_maxBufferLength", @TypeOf(maxBufferLength), .{dev});
        return send(usize, dev.raw, "maxBufferLength", .{});
    }

    /// The IOKit registry identifier (`MTLDevice.registryID`) for per-device variant caches.
    pub fn registryId(dev: *const Device) u64 {
        if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_Device_registryId", @TypeOf(registryId), .{dev});
        return send(u64, dev.raw, "registryID", .{});
    }

    /// The compiled library at `path` (a `.metallib`).
    pub fn load(dev: *const Device, path: [:0]const u8) Error!Library {
        if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_Device_load", @TypeOf(load), .{ dev, path });
        const pool = objc_autoreleasePoolPush();
        defer objc_autoreleasePoolPop(pool);
        var ns_error: id = null;
        const text = send(id, objc_getClass("NSString"), "stringWithUTF8String:", .{path.ptr});
        const url = send(id, objc_getClass("NSURL"), "fileURLWithPath:", .{text});
        const raw = send(id, dev.raw, "newLibraryWithURL:error:", .{ url, &ns_error }) orelse {
            noteError(ns_error, "the library did not load");
            return error.MetalCompile;
        };
        return .{ .raw = raw };
    }

    /// Compiles Metal Shading Language source at runtime into a `Library`.
    /// When `safe_math` is true, requests strict IEEE-754 `MTLMathModeSafe` (`0`) and
    /// `MTLMathFloatingPointFunctionsPrecise` (`1`) on macOS 15+, falling back to
    /// `fastMathEnabled = NO` on older SDKs.
    pub fn compileSource(dev: *const Device, source: [:0]const u8, safe_math: bool) Error!Library {
        if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_Device_compileSource", @TypeOf(compileSource), .{ dev, source, safe_math });
        return dev.compileSourceVersion(source, safe_math, false);
    }

    pub fn supportsNax(dev: *const Device) bool {
        if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_Device_supportsNax", @TypeOf(supportsNax), .{dev});
        return send(u8, dev.raw, "supportsFamily:", .{@as(isize, 1010)}) != 0 and
            send(u8, dev.raw, "supportsFamily:", .{mtl_gpu_family_metal4}) != 0;
    }

    pub fn compileSourceVersion(dev: *const Device, source: [:0]const u8, safe_math: bool, metal4: bool) Error!Library {
        if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_Device_compileSourceVersion", @TypeOf(compileSourceVersion), .{ dev, source, safe_math, metal4 });
        const pool = objc_autoreleasePoolPush();
        defer objc_autoreleasePoolPop(pool);
        var ns_error: id = null;
        const ns_src = send(id, objc_getClass("NSString"), "stringWithUTF8String:", .{source.ptr}) orelse {
            noteError(null, "failed to create NSString for MSL source");
            return error.MetalCompile;
        };
        const opts = send(id, send(id, objc_getClass("MTLCompileOptions"), "alloc", .{}), "init", .{}) orelse {
            noteError(null, "failed to allocate MTLCompileOptions");
            return error.MetalCompile;
        };
        defer send(void, opts, "release", .{});
        if (metal4) send(void, opts, "setLanguageVersion:", .{@as(usize, 4 << 16)});
        if (verifyObjcMethod(opts, sel("setMathMode:"), "v@:q", false)) {
            // MTLMathModeSafe = 0, MTLMathModeFast = 2
            const mode: isize = if (safe_math) 0 else 2;
            send(void, opts, "setMathMode:", .{mode});
            if (safe_math and verifyObjcMethod(opts, sel("setMathFloatingPointFunctions:"), "v@:q", false)) {
                // MTLMathFloatingPointFunctionsPrecise = 1
                send(void, opts, "setMathFloatingPointFunctions:", .{@as(isize, 1)});
            }
        } else if (verifyObjcMethod(opts, sel("setFastMathEnabled:"), "v@:B", false)) {
            send(void, opts, "setFastMathEnabled:", .{@as(u8, if (safe_math) 0 else 1)});
        }
        const raw = send(id, dev.raw, "newLibraryWithSource:options:error:", .{ ns_src, opts, &ns_error }) orelse {
            noteError(ns_error, "Metal shader compilation failed");
            return error.MetalCompile;
        };
        return .{ .raw = raw };
    }

    /// Creates an independent secondary command queue on `dev`, sharing the device's residency sets
    /// so secondary compute work (e.g. encoder search/factor or concurrent Hessian Grams) can overlap
    /// without serializing behind `dev`'s primary queue.
    pub fn newQueue(dev: *const Device) Error!Queue {
        if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_Device_newQueue", @TypeOf(newQueue), .{dev});
        const m4: ?*M4State = if (dev.m4 != null) probeMetal4(dev.raw) else null;
        errdefer if (m4) |s| s.deinit();
        const queue: id = if (m4 == null)
            (send(id, dev.raw, "newCommandQueueWithMaxCommandBufferCount:", .{@as(usize, 256)}) orelse return error.MetalUnavailable)
        else
            null;
        errdefer if (queue != null) send(void, queue, "release", .{});
        const has_unretained = if (queue != null)
            verifyObjcMethod(queue, sel("commandBufferWithUnretainedReferences"), "@@:", false)
        else
            false;
        var q: Queue = .{
            .raw_dev = dev.raw,
            .queue = queue,
            .has_unretained = has_unretained,
            .m4 = m4,
        };
        // `q` is not yet shared and will be returned by value: never touch `q.mu` here.
        q.syncSetsLocked();
        return q;
    }

    /// The compute pipeline of `function`, a kernel `lib` holds.
    pub fn pipelineOf(dev: *const Device, lib: Library, function: [:0]const u8) Error!Pipeline {
        if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_Device_pipelineOf", @TypeOf(pipelineOf), .{ dev, lib, function });
        return dev.pipelineOfConstants(lib, function, &.{}, &.{});
    }

    /// `pipelineOf` for a function specialized by boolean function constants, as MLX builds its matmul kernels.
    pub fn pipelineOfFlags(dev: *const Device, lib: Library, function: [:0]const u8, flags: []const Flag) Error!Pipeline {
        if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_Device_pipelineOfFlags", @TypeOf(pipelineOfFlags), .{ dev, lib, function, flags });
        return dev.pipelineOfConstants(lib, function, flags, &.{});
    }

    /// `pipelineOfFlags` with int function constants as well.
    pub fn pipelineOfConstants(dev: *const Device, lib: Library, function: [:0]const u8, flags: []const Flag, ints: []const IntConstant) Error!Pipeline {
        if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_Device_pipelineOfConstants", @TypeOf(pipelineOfConstants), .{ dev, lib, function, flags, ints });
        const pool = objc_autoreleasePoolPush();
        defer objc_autoreleasePoolPop(pool);
        var ns_error: id = null;
        const entry = try functionOf(lib, function, flags, ints);
        defer send(void, entry, "release", .{});
        const state = send(id, dev.raw, "newComputePipelineStateWithFunction:error:", .{ entry, &ns_error }) orelse {
            noteError(ns_error, "the pipeline did not build");
            return error.MetalCompile;
        };
        const max_threads = send(usize, state, "maxTotalThreadsPerThreadgroup", .{});
        const static_tg_mem = send(usize, state, "staticThreadgroupMemoryLength", .{});
        const pso_id = registerPsoDef(function, flags, ints, max_threads, static_tg_mem);
        if (timeline.memGuardDeepEnabled()) {
            @branchHint(.unlikely);
            registerPipeName(state, function);
        }
        return .{
            .raw = state,
            .max_threads = max_threads,
            .static_tg_mem = static_tg_mem,
            .pso_id = pso_id,
        };
    }

    /// Opens an existing `MTLBinaryArchive` from `path`, or creates an empty one when `path` is null.
    pub fn newBinaryArchive(dev: *const Device, path: ?[:0]const u8) Error!BinaryArchive {
        if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_Device_newBinaryArchive", @TypeOf(newBinaryArchive), .{ dev, path });
        const pool = objc_autoreleasePoolPush();
        defer objc_autoreleasePoolPop(pool);
        var ns_error: id = null;
        const desc = send(id, send(id, objc_getClass("MTLBinaryArchiveDescriptor"), "alloc", .{}), "init", .{});
        defer send(void, desc, "release", .{});
        if (path) |p| {
            const text = send(id, objc_getClass("NSString"), "stringWithUTF8String:", .{p.ptr});
            const url = send(id, objc_getClass("NSURL"), "fileURLWithPath:", .{text});
            send(void, desc, "setUrl:", .{url});
        }
        const raw = send(id, dev.raw, "newBinaryArchiveWithDescriptor:error:", .{ desc, &ns_error }) orelse {
            noteError(ns_error, "the binary archive did not open");
            return error.MetalCompile;
        };
        return .{ .raw = raw };
    }

    /// Adds a compute pipeline function (with optional specialization constants) from `lib` into `archive`.
    pub fn addComputeToArchive(dev: *const Device, archive: BinaryArchive, lib: Library, function: [:0]const u8, flags: []const Flag, ints: []const IntConstant) Error!void {
        if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_Device_addComputeToArchive", @TypeOf(addComputeToArchive), .{ dev, archive, lib, function, flags, ints });
        const pool = objc_autoreleasePoolPush();
        defer objc_autoreleasePoolPop(pool);
        var ns_error: id = null;
        const entry = try functionOf(lib, function, flags, ints);
        defer send(void, entry, "release", .{});
        const desc = send(id, send(id, objc_getClass("MTLComputePipelineDescriptor"), "alloc", .{}), "init", .{});
        defer send(void, desc, "release", .{});
        send(void, desc, "setComputeFunction:", .{entry});
        if (send(u8, archive.raw, "addComputePipelineFunctionsWithDescriptor:error:", .{ desc, &ns_error }) == 0) {
            noteError(ns_error, function);
            return error.MetalCompile;
        }
    }

    /// Builds a compute pipeline using `archive` for precompiled GPU binaries; when `fail_on_miss` is true, refuses
    /// any kernel absent from `archive` instead of compiling AIR from `lib`.
    pub fn pipelineFromArchive(
        dev: *const Device,
        archive: BinaryArchive,
        lib: Library,
        function: [:0]const u8,
        flags: []const Flag,
        ints: []const IntConstant,
        fail_on_miss: bool,
    ) Error!Pipeline {
        if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_Device_pipelineFromArchive", @TypeOf(pipelineFromArchive), .{ dev, archive, lib, function, flags, ints, fail_on_miss });
        const pool = objc_autoreleasePoolPush();
        defer objc_autoreleasePoolPop(pool);
        var ns_error: id = null;
        const entry = try functionOf(lib, function, flags, ints);
        defer send(void, entry, "release", .{});
        const desc = send(id, send(id, objc_getClass("MTLComputePipelineDescriptor"), "alloc", .{}), "init", .{});
        defer send(void, desc, "release", .{});
        send(void, desc, "setComputeFunction:", .{entry});
        const arr = send(id, objc_getClass("NSArray"), "arrayWithObject:", .{archive.raw});
        send(void, desc, "setBinaryArchives:", .{arr});
        const opts: usize = if (fail_on_miss) pipeline_opt_fail_on_archive_miss else 0;
        const state = send(id, dev.raw, "newComputePipelineStateWithDescriptor:options:reflection:error:", .{ desc, opts, @as(id, null), &ns_error }) orelse {
            noteError(ns_error, "the pipeline did not build from archive");
            return error.MetalCompile;
        };
        const max_threads = send(usize, state, "maxTotalThreadsPerThreadgroup", .{});
        const static_tg_mem = send(usize, state, "staticThreadgroupMemoryLength", .{});
        const pso_id = registerPsoDef(function, flags, ints, max_threads, static_tg_mem);
        if (timeline.memGuardDeepEnabled()) {
            @branchHint(.unlikely);
            registerPipeName(state, function);
        }
        return .{
            .raw = state,
            .max_threads = max_threads,
            .static_tg_mem = static_tg_mem,
            .pso_id = pso_id,
        };
    }

    /// A zeroed buffer of `len` bytes that Metal allocates.
    pub fn alloc(dev: *const Device, len: usize) Error!Buffer {
        if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_Device_alloc", @TypeOf(alloc), .{ dev, len });
        const raw = send(id, dev.raw, "newBufferWithLength:options:", .{ @max(len, 1), alias_options }) orelse {
            noteError(null, "Metal refused a buffer");
            return error.MetalBuffer;
        };
        const gpu_addr: u64 = if (dev.m4 != null) send(u64, raw, "gpuAddress", .{}) else 0;
        return .{ .raw = raw, .gpu_addr = gpu_addr, .set = dev.keepResident(raw, .pool) };
    }

    /// A zeroed buffer of `len` bytes for the plan's arena, in residency sets of its own.
    pub fn allocArena(dev: *const Device, len: usize) Error!Buffer {
        if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_Device_allocArena", @TypeOf(allocArena), .{ dev, len });
        const raw = send(id, dev.raw, "newBufferWithLength:options:", .{ @max(len, 1), alias_options }) orelse {
            noteError(null, "Metal refused the arena's buffer");
            return error.MetalBuffer;
        };
        const gpu_addr: u64 = if (dev.m4 != null) send(u64, raw, "gpuAddress", .{}) else 0;
        return .{ .raw = raw, .gpu_addr = gpu_addr, .set = dev.keepResident(raw, .arena) };
    }

    /// A buffer over `len` bytes at the page-aligned `ptr`, which the caller keeps mapped until the buffer is released
    /// and every pass that binds it has run. No copy: the pages are wired once, under this buffer.
    pub fn wrap(dev: *const Device, ptr: [*]u8, len: usize) Error!Buffer {
        if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_Device_wrap", @TypeOf(wrap), .{ dev, ptr, len });
        const raw = send(id, dev.raw, "newBufferWithBytesNoCopy:length:options:deallocator:", .{ ptr, len, alias_options, @as(id, null) }) orelse {
            noteError(null, "Metal refused a buffer over mapped memory");
            return error.MetalBuffer;
        };
        const gpu_addr: u64 = if (dev.m4 != null) send(u64, raw, "gpuAddress", .{}) else 0;
        return .{ .raw = raw, .gpu_addr = gpu_addr, .set = dev.keepResident(raw, .mapped) };
    }

    fn attachSets(dev: *const Device) void {
        _ = std.c.pthread_mutex_lock(&sets_mu);
        const queue = if (dev.m4) |state| state.queue else dev.queue;
        for (sets[0..n_sets]) |set| send(void, queue, "addResidencySet:", .{set.raw});
        _ = std.c.pthread_mutex_unlock(&sets_mu);
        commitSets();
    }

    fn canary(dev: *const Device) bool {
        return dev.submitTouch(true, 2000, true);
    }

    // Inference thread only. The failing request still receives the original
    // NSError, even when the replacement queue or its scratch allocation fails.
    pub fn recoverAfterStall(dev: *Device) bool {
        if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_Device_recoverAfterStall", @TypeOf(recoverAfterStall), .{dev});
        return dev.recoverWithCanary(canary);
    }

    fn recoverWithCanary(dev: *Device, comptime check: fn (*const Device) bool) bool {
        if (gpu_unhealthy.load(.acquire)) return false;
        const old = dev.m4 orelse return true;
        const stalled = old.stalled_val.load(.acquire);
        if (stalled == 0) return true;
        const saved_len = error_len;
        var saved: [2048]u8 = undefined;
        @memcpy(saved[0..saved_len], lastError());
        defer setError(saved[0..saved_len]);

        // Keep the stall visible throughout the probes. A late signal for
        // the first timeout says nothing about subsequent submissions.
        if (old.done_event.signaledValue() >= old.lastSubmitted()) {
            old.reclaimSignaled();
            if (!old.hasQuarantined() and !old.feedbackHadError(stalled) and check(dev) and
                !old.feedbackHadError(stalled) and old.stalled_val.cmpxchgStrong(stalled, 0, .acq_rel, .acquire) == null)
                return true;
        }

        // Share sets across generations until the old queue is safe to release.
        var candidate: Device = .{ .raw = dev.raw, .queue = null, .m4 = probeMetal4(dev.raw) };
        if (candidate.m4) |fresh| {
            candidate.attachSets();
            if (!check(&candidate)) {
                fresh.retireState();
                candidate.m4 = null;
            }
        }
        if (candidate.m4 == null) {
            candidate.queue = send(id, dev.raw, "newCommandQueueWithMaxCommandBufferCount:", .{@as(usize, 256)});
            if (candidate.queue) |queue| {
                candidate.has_unretained = verifyObjcMethod(queue, sel("commandBufferWithUnretainedReferences"), "@@:", false);
                candidate.attachSets();
                if (!check(&candidate)) {
                    send(void, queue, "release", .{});
                    candidate.queue = null;
                    candidate.has_unretained = false;
                }
            }
            if (candidate.queue == null) gpu_unhealthy.store(true, .release);
        }
        _ = std.c.pthread_mutex_lock(&shared_mu);
        _ = std.c.pthread_mutex_lock(&sets_mu);
        dev.m4 = candidate.m4;
        dev.queue = candidate.queue;
        dev.has_unretained = candidate.has_unretained;
        _ = std.c.pthread_mutex_unlock(&sets_mu);
        _ = std.c.pthread_mutex_unlock(&shared_mu);
        old.retireState();
        if (gpu_unhealthy.load(.acquire)) {
            log.err("[metal] queue recovery failed on both Metal 4 and Metal 3\n", .{});
            return false;
        }
        if (dev.m4 != null) {
            log.info("[metal] recovered Metal 4 command queue after timeout/fault\n", .{});
        } else {
            log.warn("[metal] recovered with Metal 3 after Metal 4 timeout/fault\n", .{});
        }
        return true;
    }

    /// Keep the attached sets resident during idle periods.
    pub fn touch(dev: *const Device) void {
        if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_Device_touch", @TypeOf(touch), .{dev});
        if (!dev.touchInner(false, m4_wait_timeout_ms) and isMetal4Stalled()) recoverStalledQueue();
    }

    pub fn touchSync(dev: *const Device) void {
        if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_Device_touchSync", @TypeOf(touchSync), .{dev});
        if (!dev.touchInner(true, m4_wait_timeout_ms) and isMetal4Stalled()) recoverStalledQueue();
    }

    pub fn touchAfterEviction(dev: *const Device) void {
        if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_Device_touchAfterEviction", @TypeOf(touchAfterEviction), .{dev});
        if (!dev.canary()) recoverStalledQueue();
    }

    fn touchInner(dev: *const Device, wait: bool, timeout_ms: u64) bool {
        return dev.submitTouch(wait, timeout_ms, false);
    }

    fn submitTouch(dev: *const Device, wait: bool, timeout_ms: u64, probe: bool) bool {
        if (gpu_unhealthy.load(.acquire)) return false;
        if (has_retired.load(.acquire)) reapRetired();
        const pool = objc_autoreleasePoolPush();
        defer objc_autoreleasePoolPop(pool);
        if (touch_scratch == null) touch_scratch = dev.alloc(4) catch return false;
        const Range = extern struct { location: usize, length: usize };
        if (dev.m4) |m4| {
            _ = std.c.pthread_mutex_lock(&m4.touch_mu);
            defer _ = std.c.pthread_mutex_unlock(&m4.touch_mu);
            if (!probe and m4.stalled_val.load(.acquire) != 0) return false;
            const prior = m4.touch_ev_val;
            if (prior != 0) {
                if (!m4.waitEvent(prior, null, timeout_ms)) return false;
                // An asynchronous warm tick checks its feedback on the next tick.
                const prior_feedback = m4.waitFeedback(prior, 100 * std.time.ns_per_ms);
                // A newer entry means the ring has already wrapped.
                if (prior_feedback >> 1 <= prior and prior_feedback != prior << 1) {
                    m4.noteStalled(prior);
                    return false;
                }
            }
            send(void, m4.touch_alloc, "reset", .{});
            send(void, m4.touch_cb, "beginCommandBufferWithAllocator:", .{m4.touch_alloc});
            const enc = send(id, m4.touch_cb, "computeCommandEncoder", .{}) orelse {
                send(void, m4.touch_cb, "endCommandBuffer", .{});
                m4.noteStalled(@max(m4.lastSubmitted(), 1));
                return false;
            };
            send(void, enc, "fillBuffer:range:value:", .{ touch_scratch.?.raw, Range{ .location = 0, .length = 4 }, @as(u8, 0) });
            send(void, enc, "endEncoding", .{});
            send(void, m4.touch_cb, "endCommandBuffer", .{});
            commitSets();
            _ = std.c.pthread_mutex_lock(&m4.commit_mu);
            if (!probe and m4.stalled_val.load(.acquire) != 0) {
                _ = std.c.pthread_mutex_unlock(&m4.commit_mu);
                return false;
            }
            m4.ev_val += 1;
            const ev = m4.ev_val;
            m4.commitWithErrorFeedback(m4.touch_cb, ev);
            send(void, m4.queue, "signalEvent:value:", .{ m4.done_event.raw, ev });
            m4.touch_ev_val = ev;
            _ = std.c.pthread_mutex_unlock(&m4.commit_mu);
            _ = @atomicRmw(u64, &touches, .Add, 1, .release);
            if (!wait) return true;
            // Only recovery may submit past the still-visible stall watermark.
            if (!m4.waitEventInner(ev, null, timeout_ms, probe)) return false;
            const feedback = m4.waitFeedback(ev, 100 * std.time.ns_per_ms);
            if (feedback == ev << 1) return true;
            m4.noteStalled(ev);
            return false;
        }
        const cmd = dev.newM3CommandBuffer() orelse return false;
        const blit = send(id, cmd, "blitCommandEncoder", .{}) orelse return false;
        send(void, blit, "fillBuffer:range:value:", .{ touch_scratch.?.raw, Range{ .location = 0, .length = 4 }, @as(u8, 0) });
        send(void, blit, "endEncoding", .{});
        commitSets();
        send(void, cmd, "commit", .{});
        _ = @atomicRmw(u64, &touches, .Add, 1, .release);
        if (!wait) return true;
        const deadline = timeline.nowNs() + timeout_ms * std.time.ns_per_ms;
        while (timeline.nowNs() < deadline) {
            const status = send(usize, cmd, "status", .{});
            if (status >= 4) return status == 4;
            const nap: std.c.timespec = .{ .sec = 0, .nsec = std.time.ns_per_ms };
            _ = std.c.nanosleep(&nap, null);
        }
        return false;
    }

    pub fn fence(dev: *const Device) Error!Fence {
        if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_Device_fence", @TypeOf(fence), .{dev});
        return .{ .raw = send(id, dev.raw, "newFence", .{}) orelse return error.MetalUnavailable };
    }

    pub fn sharedEvent(dev: *const Device) Error!SharedEvent {
        if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_Device_sharedEvent", @TypeOf(sharedEvent), .{dev});
        return .{ .raw = send(id, dev.raw, "newSharedEvent", .{}) orelse return error.MetalUnavailable };
    }

    fn keepResident(dev: *const Device, buffer: id, kind: Kind) u8 {
        const len = send(usize, buffer, "length", .{});
        const wired_len: usize = if (kind != .pool) send(usize, buffer, "allocatedSize", .{}) else 0;
        const cur_alloc: usize = if (kind != .pool) send(usize, dev.raw, "currentAllocatedSize", .{}) else 0;
        const guard_deep = timeline.memGuardDeepEnabled();
        const at: u8 = blk: {
            _ = std.c.pthread_mutex_lock(&sets_mu);
            defer _ = std.c.pthread_mutex_unlock(&sets_mu);
            const want_wired = shouldWireBuffer(kind, wired_len, wired_bytes, wired_cap_bytes, cur_alloc, true);
            const idx = chooseSetLocked(dev, kind, len, want_wired);
            send(void, sets[idx].raw, "addAllocation:", .{buffer});
            sets[idx].bytes += len;
            if (sets[idx].wired) {
                wired_bytes += wired_len;
            }
            sets[idx].dirty = true;
            any_dirty.store(true, .release);
            if (guard_deep) {
                @branchHint(.unlikely);
                guardResidencyPut(buffer, .resident);
            }
            break :blk idx;
        };
        if (guard_deep) {
            @branchHint(.unlikely);
            emitGuardResidencyLife("residency_add", buffer, bufferHostPtrForGuard(buffer), len, @returnAddress());
        }
        return at;
    }

    /// A command buffer with one compute encoder whose dispatches run in the order they are encoded.
    pub fn begin(dev: *const Device) Pass {
        if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_Device_begin", @TypeOf(begin), .{dev});
        const pool = objc_autoreleasePoolPush();
        defer objc_autoreleasePoolPop(pool);
        if (has_retired.load(.acquire)) reapRetired();
        if (dev.unavailable()) return .{ .cmd = null, .encoder = null };
        if (dev.m4) |m4| {
            const slot = m4.acquireSlot();
            slot.ordering = .{ .serial = .{} };
            const enc = send(id, slot.cmd, "computeCommandEncoder", .{});
            if (enc) |e| {
                _ = send(id, e, "retain", .{});
                send(void, e, "setArgumentTable:", .{slot.arg_table});
            }
            return .{ .cmd = slot.cmd, .encoder = enc, .m4 = slot };
        }
        const cmd = dev.newM3CommandBuffer();
        if (cmd) |c| _ = send(id, c, "retain", .{});
        const enc = send(id, cmd, "computeCommandEncoder", .{});
        if (enc) |e| _ = send(id, e, "retain", .{});
        return .{ .cmd = cmd, .encoder = enc };
    }

    /// A command buffer with one compute encoder whose dispatches may overlap, held in `rec` until `Pass.replay`
    /// encodes them by level. The encoder is opened lazily in `replay` so `waitSharedEvent` can be encoded beforehand.
    pub fn beginConcurrent(dev: *const Device, rec: *Recorder) Pass {
        if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_Device_beginConcurrent", @TypeOf(beginConcurrent), .{ dev, rec });
        const pool = objc_autoreleasePoolPush();
        defer objc_autoreleasePoolPop(pool);
        rec.clear();
        if (has_retired.load(.acquire)) reapRetired();
        if (dev.unavailable()) return .{ .cmd = null, .encoder = null };
        if (dev.m4) |m4| {
            const slot = m4.acquireSlot();
            return .{ .cmd = slot.cmd, .encoder = null, .rec = rec, .m4 = slot };
        }
        const cmd = dev.newM3CommandBuffer();
        if (cmd) |c| _ = send(id, c, "retain", .{});
        return .{ .cmd = cmd, .encoder = null, .rec = rec };
    }
};

/// An independent command queue on `Device`, sharing its residency sets so secondary compute
/// workloads can submit and wait concurrently with the primary queue.
pub const Queue = struct {
    raw_dev: id,
    /// Protects `(m4, queue, has_unretained, sets_attached)` and prevents `old.retireState()`
    /// from racing with concurrent `begin()` callers. Lock order: `q.mu -> sets_mu`.
    mu: std.c.pthread_mutex_t = .{},
    queue: id = null,
    has_unretained: bool = false,
    m4: ?*M4State = null,
    sets_attached: std.atomic.Value(u8) = .init(0),

    fn syncSets(q: *Queue) void {
        _ = std.c.pthread_mutex_lock(&q.mu);
        defer _ = std.c.pthread_mutex_unlock(&q.mu);
        q.syncSetsLocked();
    }

    fn syncSetsLocked(q: *Queue) void {
        if (q.sets_attached.load(.acquire) >= n_sets_atomic.load(.acquire)) return;
        _ = std.c.pthread_mutex_lock(&sets_mu);
        defer _ = std.c.pthread_mutex_unlock(&sets_mu);
        q.syncSetsWithSetsMuHeld();
    }

    fn syncSetsWithSetsMuHeld(q: *Queue) void {
        const target = if (q.m4) |m4| m4.queue else q.queue;
        if (target == null) return;
        var attached = q.sets_attached.load(.monotonic);
        while (attached < n_sets) : (attached += 1) {
            send(void, target, "addResidencySet:", .{sets[attached].raw});
        }
        q.sets_attached.store(attached, .release);
    }

    /// Atomically swaps `(m4, queue, has_unretained, sets_attached)` under `q.mu -> sets_mu`
    /// and re-attaches residency sets before releasing either lock, if `q.m4 == expected_old`.
    fn installReplacement(q: *Queue, expected_old: ?*M4State, next_m4: ?*M4State, next_q: id, next_unretained: bool) bool {
        _ = std.c.pthread_mutex_lock(&q.mu);
        defer _ = std.c.pthread_mutex_unlock(&q.mu);
        if (q.m4 != expected_old) return false;
        _ = std.c.pthread_mutex_lock(&sets_mu);
        q.m4 = next_m4;
        q.queue = next_q;
        q.has_unretained = next_unretained;
        q.sets_attached.store(0, .release);
        q.syncSetsWithSetsMuHeld();
        _ = std.c.pthread_mutex_unlock(&sets_mu);
        return true;
    }

    pub fn metal4Active(q: *Queue) bool {
        _ = std.c.pthread_mutex_lock(&q.mu);
        defer _ = std.c.pthread_mutex_unlock(&q.mu);
        return q.m4 != null;
    }

    pub fn isStalled(q: *Queue) bool {
        if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_Queue_isStalled", @TypeOf(isStalled), .{q});
        _ = std.c.pthread_mutex_lock(&q.mu);
        defer _ = std.c.pthread_mutex_unlock(&q.mu);
        const m4 = q.m4 orelse return false;
        return m4.stalled_val.load(.acquire) != 0;
    }

    /// Recovers a stalled Metal 4 secondary `Queue` (mirroring `Device.recoverAfterStall`).
    /// Returns true if the queue is healthy or recovered, false if both Metal 4 and Metal 3 failed.
    pub fn recoverAfterStall(q: *Queue) bool {
        if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_Queue_recoverAfterStall", @TypeOf(recoverAfterStall), .{q});
        const old: *M4State = blk: {
            _ = std.c.pthread_mutex_lock(&q.mu);
            defer _ = std.c.pthread_mutex_unlock(&q.mu);
            const cur = q.m4 orelse return !gpu_unhealthy.load(.acquire);
            const stalled = cur.stalled_val.load(.acquire);
            if (stalled == 0) return true;
            if (cur.done_event.signaledValue() >= cur.lastSubmitted()) {
                cur.reclaimSignaled();
                if (!cur.hasQuarantined() and !cur.feedbackHadError(stalled) and
                    cur.stalled_val.cmpxchgStrong(stalled, 0, .acq_rel, .acquire) == null)
                    return true;
            }
            break :blk cur;
        };
        const pool = objc_autoreleasePoolPush();
        defer objc_autoreleasePoolPop(pool);
        const next_m4 = probeMetal4(q.raw_dev);
        var next_q: id = null;
        var next_unretained: bool = false;
        if (next_m4 == null) {
            next_q = send(id, q.raw_dev, "newCommandQueueWithMaxCommandBufferCount:", .{@as(usize, 256)});
            if (next_q) |nq| {
                next_unretained = verifyObjcMethod(nq, sel("commandBufferWithUnretainedReferences"), "@@:", false);
            } else {
                gpu_unhealthy.store(true, .release);
                return false;
            }
        }
        if (!q.installReplacement(old, next_m4, next_q, next_unretained)) {
            if (next_m4) |m4| m4.retireState();
            if (next_q) |nq| send(void, nq, "release", .{});
            _ = std.c.pthread_mutex_lock(&q.mu);
            defer _ = std.c.pthread_mutex_unlock(&q.mu);
            return q.m4 != null or q.queue != null;
        }
        old.retireState();
        if (next_m4 != null) {
            log.info("[metal] recovered secondary Metal 4 command queue after timeout/fault\n", .{});
        } else {
            log.warn("[metal] recovered secondary queue with Metal 3 after Metal 4 timeout/fault\n", .{});
        }
        return true;
    }

    /// A command buffer on this queue with one serial compute encoder.
    pub fn begin(q: *Queue) Pass {
        if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_Queue_begin", @TypeOf(begin), .{q});
        const pool = objc_autoreleasePoolPush();
        defer objc_autoreleasePoolPop(pool);
        if (has_retired.load(.acquire)) reapRetired();
        if (gpu_unhealthy.load(.acquire)) return .{ .cmd = null, .encoder = null };
        _ = std.c.pthread_mutex_lock(&q.mu);
        defer _ = std.c.pthread_mutex_unlock(&q.mu);
        q.syncSetsLocked();
        if (q.m4) |m4| {
            if (m4.stalled_val.load(.acquire) != 0) return .{ .cmd = null, .encoder = null };
            const slot = m4.acquireSlot();
            slot.ordering = .{ .serial = .{} };
            const enc = send(id, slot.cmd, "computeCommandEncoder", .{});
            if (enc) |e| {
                _ = send(id, e, "retain", .{});
                send(void, e, "setArgumentTable:", .{slot.arg_table});
            }
            return .{ .cmd = slot.cmd, .encoder = enc, .m4 = slot, .queue = q };
        }
        const cmd = if (q.has_unretained)
            send(id, q.queue, "commandBufferWithUnretainedReferences", .{})
        else
            send(id, q.queue, "commandBuffer", .{});
        if (cmd) |c| _ = send(id, c, "retain", .{});
        const enc = send(id, cmd, "computeCommandEncoder", .{});
        if (enc) |e| _ = send(id, e, "retain", .{});
        return .{ .cmd = cmd, .encoder = enc, .queue = q };
    }

    pub fn deinit(q: *Queue) void {
        if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_Queue_deinit", @TypeOf(deinit), .{q});
        var old_m4: ?*M4State = null;
        var old_q: id = null;
        {
            _ = std.c.pthread_mutex_lock(&q.mu);
            defer _ = std.c.pthread_mutex_unlock(&q.mu);
            old_m4 = q.m4;
            old_q = q.queue;
            q.m4 = null;
            q.queue = null;
            q.has_unretained = false;
            q.sets_attached.store(0, .release);
        }
        if (old_m4) |m4| {
            const done = m4.lastSubmitted();
            if (done > 0) _ = m4.waitEvent(done, null, m4_wait_timeout_ms);
            m4.retireState();
        }
        if (old_q) |raw_q| {
            send(void, raw_q, "release", .{});
        }
    }
};

pub const Library = struct {
    raw: id,

    pub fn release(l: Library) void {
        if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_Library_release", @TypeOf(release), .{l});
        send(void, l.raw, "release", .{});
    }

    /// Names of every kernel function compiled into `l`, owned by the caller.
    pub fn functionNames(l: Library, a: std.mem.Allocator) error{OutOfMemory}![][]u8 {
        if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_Library_functionNames", @TypeOf(functionNames), .{ l, a });
        const pool = objc_autoreleasePoolPush();
        defer objc_autoreleasePoolPop(pool);
        const arr = send(id, l.raw, "functionNames", .{});
        const count = send(usize, arr, "count", .{});
        const out = try a.alloc([]u8, count);
        var made: usize = 0;
        errdefer {
            for (out[0..made]) |s| a.free(s);
            a.free(out);
        }
        for (0..count) |i| {
            const ns = send(id, arr, "objectAtIndex:", .{i});
            const ptr = send([*:0]const u8, ns, "UTF8String", .{});
            out[i] = try a.dupe(u8, std.mem.span(ptr));
            made += 1;
        }
        return out;
    }
};

/// Orders two passes whose buffers Metal does not track: one updates it, a later one waits for it.
pub const Fence = struct {
    raw: id,

    pub fn release(f: Fence) void {
        if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_Fence_release", @TypeOf(release), .{f});
        send(void, f.raw, "release", .{});
    }
};

pub const WaitOutcome = enum(u8) {
    signaled,
    aborted,
    timed_out,
};

fn monotonicNs() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * std.time.ns_per_s + @as(u64, @intCast(ts.nsec));
}

/// Incremented before every `SharedEvent.release()` so a freed `MTLSharedEvent` pointer reused before
/// its async listener block dispose executes can never collide with a stale `ArmedNotify` entry.
var shared_event_release_gen: std.atomic.Value(u64) = .init(0);

const ArmedNotify = struct {
    ev_raw: usize = 0,
    val: u64 = 0,
    release_gen: u64 = 0,
};

const SharedEventWaitBox = struct {
    refs: std.atomic.Value(u32) = .init(1),
    aborted: std.atomic.Value(bool) = .init(false),
    mu: std.c.pthread_mutex_t = .{},
    cond: std.c.pthread_cond_t = .{},
    /// Zero-ABA dedup table of pending `notifyListener:atValue:block:` registrations.
    /// Entries are cleared in `sharedEventBlockDispose` and tagged with `shared_event_release_gen`
    /// (bumped before `[MTLSharedEvent release]`), so pointer reuse before async listener disposal
    /// cannot false-hit or mis-disarm a newly created `MTLSharedEvent`.
    armed: [4]ArmedNotify = @splat(.{}),
    notify_registrations: std.atomic.Value(u64) = .init(0),

    const ArmResult = enum { already_armed, armed, table_full };

    fn armNotify(self: *SharedEventWaitBox, ev_raw: usize, val: u64, release_gen: u64) ArmResult {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        var free_slot: ?*ArmedNotify = null;
        for (&self.armed) |*slot| {
            if (slot.ev_raw == ev_raw and slot.val == val and slot.release_gen == release_gen) return .already_armed;
            if (slot.ev_raw == 0 and free_slot == null) free_slot = slot;
        }
        if (free_slot) |slot| {
            slot.* = .{ .ev_raw = ev_raw, .val = val, .release_gen = release_gen };
            return .armed;
        }
        return .table_full;
    }

    fn disarmNotify(self: *SharedEventWaitBox, ev_raw: usize, val: u64, release_gen: u64) void {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        for (&self.armed) |*slot| {
            if (slot.ev_raw == ev_raw and slot.val == val and slot.release_gen == release_gen) {
                slot.* = .{};
                return;
            }
        }
    }

    fn armedCount(self: *SharedEventWaitBox) usize {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        var n: usize = 0;
        for (self.armed) |slot| {
            if (slot.ev_raw != 0) n += 1;
        }
        return n;
    }

    fn retain(self: *SharedEventWaitBox) void {
        _ = self.refs.fetchAdd(1, .monotonic);
    }

    fn release(self: *SharedEventWaitBox) void {
        if (self.refs.fetchSub(1, .acq_rel) == 1) {
            _ = std.c.pthread_cond_destroy(&self.cond);
            _ = std.c.pthread_mutex_destroy(&self.mu);
            std.heap.c_allocator.destroy(self);
        }
    }

    fn signalWake(self: *SharedEventWaitBox) void {
        _ = std.c.pthread_mutex_lock(&self.mu);
        _ = std.c.pthread_cond_broadcast(&self.cond);
        _ = std.c.pthread_mutex_unlock(&self.mu);
    }

    fn setAborted(self: *SharedEventWaitBox, on: bool) void {
        _ = std.c.pthread_mutex_lock(&self.mu);
        self.aborted.store(on, .release);
        if (on) _ = std.c.pthread_cond_broadcast(&self.cond);
        _ = std.c.pthread_mutex_unlock(&self.mu);
    }
};

const SharedEventNotifyBlock = extern struct {
    isa: *const anyopaque,
    flags: c_int,
    reserved: c_int = 0,
    invoke: *const fn (*const SharedEventNotifyBlock, id, u64) callconv(.c) void,
    descriptor: *const BlockDescriptor,
    box: *SharedEventWaitBox,
    ev_raw: usize,
    val: u64,
    release_gen: u64,
    tracked: u8,
    copied_flag: ?*anyopaque,
};

fn sharedEventBlockCopy(dst_raw: *anyopaque, src_raw: *const anyopaque) callconv(.c) void {
    const dst: *SharedEventNotifyBlock = @ptrCast(@alignCast(dst_raw));
    const src: *const SharedEventNotifyBlock = @ptrCast(@alignCast(src_raw));
    dst.box = src.box;
    dst.ev_raw = src.ev_raw;
    dst.val = src.val;
    dst.release_gen = src.release_gen;
    dst.tracked = src.tracked;
    dst.copied_flag = null;
    if (src.copied_flag) |p| {
        const flag: *std.atomic.Value(u8) = @ptrCast(@alignCast(p));
        flag.store(1, .release);
    }
    src.box.retain();
}

fn sharedEventBlockDispose(src_raw: *const anyopaque) callconv(.c) void {
    const src: *const SharedEventNotifyBlock = @ptrCast(@alignCast(src_raw));
    if (src.tracked != 0) src.box.disarmNotify(src.ev_raw, src.val, src.release_gen);
    src.box.release();
}

fn sharedEventBlockInvoke(blk: *const SharedEventNotifyBlock, _: id, _: u64) callconv(.c) void {
    blk.box.signalWake();
}

const shared_event_block_descriptor: BlockDescriptor = .{
    .size = @sizeOf(SharedEventNotifyBlock),
    .copy = &sharedEventBlockCopy,
    .dispose = &sharedEventBlockDispose,
    .signature = "v24@?0@8Q16",
};

var shared_event_notify_abi: std.atomic.Value(u8) = .init(0); // 0=unchecked, 1=invalid, 2=valid

fn hasSharedEventNotifyAbi(ev_raw: id) bool {
    const cur = shared_event_notify_abi.load(.acquire);
    if (cur != 0) return cur == 2;
    const ok = verifyObjcMethod(ev_raw, sel("notifyListener:atValue:block:"), "v@:@Q@?", false);
    shared_event_notify_abi.store(if (ok) 2 else 1, .release);
    return ok;
}

/// Reusable `MTLSharedEventListener` + condition variable supporting hybrid spin + blocking
/// waits with instant abort wakeup (zero polling delay on abort/poison).
pub const SharedEventListener = struct {
    raw: id,
    box: *SharedEventWaitBox,

    pub fn init() error{OutOfMemory}!SharedEventListener {
        if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_SharedEventListener_init", @TypeOf(init), .{});
        const box = try std.heap.c_allocator.create(SharedEventWaitBox);
        box.* = .{};
        var raw: id = null;
        const pool = objc_autoreleasePoolPush();
        defer objc_autoreleasePoolPop(pool);
        if (objc_getClass("MTLSharedEventListener")) |cls| {
            if (verifyObjcMethod(cls, sel("alloc"), "@@:", true)) {
                if (send(id, cls, "alloc", .{})) |allocated| {
                    if (verifyObjcMethod(allocated, sel("init"), "@@:", false)) {
                        raw = send(id, allocated, "init", .{});
                    } else {
                        send(void, allocated, "release", .{});
                    }
                }
            }
        }
        return .{ .raw = raw, .box = box };
    }

    pub fn deinit(self: *SharedEventListener) void {
        if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_SharedEventListener_deinit", @TypeOf(deinit), .{self});
        self.abort();
        if (self.raw) |r| {
            send(void, r, "release", .{});
            self.raw = null;
        }
        self.box.release();
    }

    /// Marks the listener aborted and immediately wakes any thread blocked in `waitHybrid`.
    pub fn abort(self: *SharedEventListener) void {
        if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_SharedEventListener_abort", @TypeOf(abort), .{self});
        self.box.setAborted(true);
    }

    /// Clears a previous abort state so the listener can be reused after recovery.
    pub fn resetAbort(self: *SharedEventListener) void {
        if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_SharedEventListener_resetAbort", @TypeOf(resetAbort), .{self});
        self.box.setAborted(false);
    }

    pub fn isAborted(self: *const SharedEventListener) bool {
        if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_SharedEventListener_isAborted", @TypeOf(isAborted), .{self});
        return self.box.aborted.load(.acquire);
    }

    /// Waits for `ev.signaledValue() >= val` using a `spin_us` hybrid spin (default 50 us)
    /// followed by a zero-CPU `MTLSharedEventListener` blocking wait (with instant abort wakeup).
    pub fn waitHybrid(self: *SharedEventListener, ev: SharedEvent, val: u64, spin_us: u64, timeout_ms: u64) WaitOutcome {
        if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_SharedEventListener_waitHybrid", @TypeOf(waitHybrid), .{ self, ev, val, spin_us, timeout_ms });
        if (ev.signaledValue() >= val) return .signaled;
        if (self.box.aborted.load(.acquire)) return .aborted;

        if (spin_us > 0) {
            const spin_deadline = monotonicNs() +| (spin_us *| std.time.ns_per_us);
            while (monotonicNs() < spin_deadline) {
                if (ev.signaledValue() >= val) return .signaled;
                if (self.box.aborted.load(.acquire)) return .aborted;
                std.atomic.spinLoopHint();
            }
            if (ev.signaledValue() >= val) return .signaled;
            if (self.box.aborted.load(.acquire)) return .aborted;
        }

        if (timeout_ms == 0) return .timed_out;

        if (self.raw != null and hasSharedEventNotifyAbi(ev.raw)) {
            const ev_key: usize = @intFromPtr(ev.raw);
            const release_gen = shared_event_release_gen.load(.acquire);
            const arm_res = self.box.armNotify(ev_key, val, release_gen);
            if (arm_res != .already_armed) {
                const tracked: u8 = if (arm_res == .armed) 1 else 0;
                var block_copied = std.atomic.Value(u8).init(0);
                const pool = objc_autoreleasePoolPush();
                var blk: SharedEventNotifyBlock = .{
                    .isa = @ptrCast(&_NSConcreteStackBlock),
                    .flags = block_has_copy_dispose | block_has_signature,
                    .invoke = &sharedEventBlockInvoke,
                    .descriptor = &shared_event_block_descriptor,
                    .box = self.box,
                    .ev_raw = ev_key,
                    .val = val,
                    .release_gen = release_gen,
                    .tracked = tracked,
                    .copied_flag = @ptrCast(&block_copied),
                };
                _ = self.box.notify_registrations.fetchAdd(1, .monotonic);
                send(void, ev.raw, "notifyListener:atValue:block:", .{ self.raw, val, @as(id, @ptrCast(&blk)) });
                objc_autoreleasePoolPop(pool);
                if (tracked != 0 and block_copied.load(.acquire) == 0) {
                    self.box.disarmNotify(ev_key, val, release_gen);
                }
            }

            var ts: std.c.timespec = undefined;
            _ = std.c.clock_gettime(.REALTIME, &ts);
            const timeout_ns = timeout_ms *| std.time.ns_per_ms;
            ts.sec += @intCast(timeout_ns / std.time.ns_per_s);
            ts.nsec += @intCast(timeout_ns % std.time.ns_per_s);
            if (ts.nsec >= std.time.ns_per_s) {
                ts.sec += 1;
                ts.nsec -= std.time.ns_per_s;
            }

            _ = std.c.pthread_mutex_lock(&self.box.mu);
            defer _ = std.c.pthread_mutex_unlock(&self.box.mu);
            while (ev.signaledValue() < val and !self.box.aborted.load(.acquire)) {
                if (std.c.pthread_cond_timedwait(&self.box.cond, &self.box.mu, &ts) == .TIMEDOUT) break;
            }
            if (ev.signaledValue() >= val) return .signaled;
            if (self.box.aborted.load(.acquire)) return .aborted;
            return .timed_out;
        }

        return ev.waitHybrid(val, 0, timeout_ms, &self.box.aborted);
    }
};

/// GPU <-> CPU shared counter event (`MTLSharedEvent`), supporting direct polling, native
/// timed waits, and hybrid 50 us spin + blocking waits with abort wakeup.
pub const SharedEvent = struct {
    raw: id,

    pub const default_spin_us: u64 = 50;

    pub fn release(e: SharedEvent) void {
        if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_SharedEvent_release", @TypeOf(release), .{e});
        _ = shared_event_release_gen.fetchAdd(1, .acq_rel);
        send(void, e.raw, "release", .{});
    }

    pub fn signaledValue(e: SharedEvent) u64 {
        if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_SharedEvent_signaledValue", @TypeOf(signaledValue), .{e});
        return send(u64, e.raw, "signaledValue", .{});
    }

    pub fn setSignaledValue(e: SharedEvent, val: u64) void {
        if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_SharedEvent_setSignaledValue", @TypeOf(setSignaledValue), .{ e, val });
        send(void, e.raw, "setSignaledValue:", .{val});
    }

    pub fn waitUntilSignaledValue(e: SharedEvent, val: u64, timeout_ms: u64) bool {
        if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_SharedEvent_waitUntilSignaledValue", @TypeOf(waitUntilSignaledValue), .{ e, val, timeout_ms });
        return send(u8, e.raw, "waitUntilSignaledValue:timeoutMS:", .{ val, timeout_ms }) != 0;
    }

    /// Hybrid `spin_us` spin followed by bounded `waitUntilSignaledValue:timeoutMS:` slices
    /// checking `abort_flag` so abort never hangs. Prefer `SharedEventListener.waitHybrid` for
    /// instant condition-variable abort wakeups on dedicated worker threads.
    pub fn waitHybrid(e: SharedEvent, val: u64, spin_us: u64, timeout_ms: u64, abort_flag: ?*const std.atomic.Value(bool)) WaitOutcome {
        if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_SharedEvent_waitHybrid", @TypeOf(waitHybrid), .{ e, val, spin_us, timeout_ms, abort_flag });
        if (e.signaledValue() >= val) return .signaled;
        if (abort_flag) |ab| if (ab.load(.acquire)) return .aborted;

        if (spin_us > 0) {
            const spin_deadline = monotonicNs() +| (spin_us *| std.time.ns_per_us);
            while (monotonicNs() < spin_deadline) {
                if (e.signaledValue() >= val) return .signaled;
                if (abort_flag) |ab| if (ab.load(.acquire)) return .aborted;
                std.atomic.spinLoopHint();
            }
            if (e.signaledValue() >= val) return .signaled;
            if (abort_flag) |ab| if (ab.load(.acquire)) return .aborted;
        }

        if (timeout_ms == 0) return .timed_out;
        if (abort_flag == null) {
            return if (e.waitUntilSignaledValue(val, timeout_ms)) .signaled else .timed_out;
        }

        const slice_ms: u64 = 5;
        var remaining = timeout_ms;
        while (remaining > 0) {
            if (e.signaledValue() >= val) return .signaled;
            if (abort_flag.?.load(.acquire)) return .aborted;
            const step = @min(remaining, slice_ms);
            if (e.waitUntilSignaledValue(val, step)) return .signaled;
            remaining -= step;
        }
        if (e.signaledValue() >= val) return .signaled;
        if (abort_flag.?.load(.acquire)) return .aborted;
        return .timed_out;
    }
};

pub const EventPoint = struct { ev: SharedEvent, val: u64 };

pub const Pipeline = struct {
    raw: id,
    /// The most threads a threadgroup of this pipeline may hold.
    max_threads: usize,
    /// Static `threadgroup` memory bytes allocated by the specialized pipeline (`staticThreadgroupMemoryLength`),
    /// populated by all `Device` compute-pipeline constructors (`0` on synthetic/dry-run `Pipeline` literals).
    static_tg_mem: usize = 0,
    /// Immutable timeline dictionary ID emitted once via `gpu.pso_def` when `SUSHI_TIMELINE_DISPATCH` is active (`0` when off).
    pso_id: u32 = 0,

    pub fn release(p: Pipeline) void {
        if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_Pipeline_release", @TypeOf(release), .{p});
        if (timeline.memGuardDeepEnabled()) {
            @branchHint(.unlikely);
            unregisterPipeName(p.raw);
        }
        send(void, p.raw, "release", .{});
    }
};

pub const Buffer = struct {
    raw: id,
    /// Cached `MTLBuffer.gpuAddress` (0 when Metal 4 is inactive or buffer is null).
    gpu_addr: u64 = 0,
    /// The residency set it is in; none for a buffer someone else made (an MLX array's).
    set: u8 = no_set,

    /// Wraps an externally-owned `MTLBuffer` (e.g. an MLX array's buffer) with `set = no_set`, caching
    /// its `gpuAddress` when Metal 4 is active so `Recorder.replay` makes zero `gpuAddress` ObjC calls.
    pub fn fromExternal(raw: id) Buffer {
        if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_Buffer_fromExternal", @TypeOf(fromExternal), .{raw});
        const addr: u64 = if (raw != null and isMetal4Active()) send(u64, raw, "gpuAddress", .{}) else 0;
        return .{ .raw = raw, .gpu_addr = addr, .set = no_set };
    }

    pub inline fn gpuAddress(b: Buffer) u64 {
        if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_Buffer_gpuAddress", @TypeOf(gpuAddress), .{b});
        if (b.gpu_addr != 0) return b.gpu_addr;
        if (b.raw) |raw| return send(u64, raw, "gpuAddress", .{});
        return 0;
    }

    pub fn length(b: Buffer) usize {
        if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_Buffer_length", @TypeOf(length), .{b});
        return send(usize, b.raw, "length", .{});
    }

    pub fn bytes(b: Buffer) []u8 {
        if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_Buffer_bytes", @TypeOf(bytes), .{b});
        return send([*]u8, b.raw, "contents", .{})[0..b.length()];
    }

    /// The bytes Metal holds for it: its length rounded to the device's pages.
    pub fn allocatedSize(b: Buffer) usize {
        if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_Buffer_allocatedSize", @TypeOf(allocatedSize), .{b});
        return send(usize, b.raw, "allocatedSize", .{});
    }

    /// The owner's release: the buffer leaves its residency set.
    pub fn release(b: Buffer) void {
        if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_Buffer_release", @TypeOf(release), .{b});
        if (b.set != no_set) {
            const guard_deep = timeline.memGuardDeepEnabled();
            var removed_len: usize = 0;
            {
                _ = std.c.pthread_mutex_lock(&sets_mu);
                const set = &sets[b.set];
                send(void, set.raw, "removeAllocation:", .{b.raw});
                const len = send(usize, b.raw, "length", .{});
                removed_len = len;
                std.debug.assert(set.bytes >= len);
                set.bytes -|= len;
                if (set.wired) {
                    const alloc_len = send(usize, b.raw, "allocatedSize", .{});
                    std.debug.assert(wired_bytes >= alloc_len);
                    wired_bytes -|= alloc_len;
                }
                set.dirty = true;
                any_dirty.store(true, .release);
                if (guard_deep) {
                    @branchHint(.unlikely);
                    guardResidencyPut(b.raw, .removed_uncommitted);
                }
                _ = std.c.pthread_mutex_unlock(&sets_mu);
            }
            if (guard_deep) {
                @branchHint(.unlikely);
                emitGuardResidencyLife("residency_remove", b.raw, bufferHostPtrForGuard(b.raw), removed_len, @returnAddress());
            }
        }
        if (b.raw) |raw| send(void, raw, "release", .{});
    }
};

/// A buffer and the byte in it where a tensor's data starts.
pub const Bound = struct { buffer: Buffer, offset: usize };

/// The pipeline the latest `Pass.pipeline` set, whichever pass: the one thread that encodes asks it at a dispatch.
pub var bound_pipeline: id = null;

/// Apple Metal compute command encoder buffer argument table limit (indices 0..30).
pub const max_buffer_slots: usize = 31;

/// A concurrent pass's dispatches, held instead of encoded: each keeps the pipeline, buffers and bytes bound when it
/// was made and its level in the pass's dependency order (`next_level`, set by the engine before it), so `replay`
/// encodes them level by level with one barrier between levels.
pub const Recorder = struct {
    pub const slots = max_buffer_slots;
    pub const no_indirect: u32 = std.math.maxInt(u32);
    pub const Indirect = struct { set: u8 = no_set, raw: id = null, gpu_addr: u64 = 0, offset: usize = 0 };
    pub const DispatchGate = struct {
        args: Buffer,
        base_offset: usize,
        full: []u32,
        slot: u32 = 0,
        max_slots: u32,
        bad: u32 = 0,
        maintenance: bool = false,
        /// Optional Cooler `*storage.Store` backing `args`, read by `core.beforeDispatch`
        /// so the pass scheduler orders every gated dispatch after the gate writer.
        store: ?*anyopaque = null,
    };
    pub const BindMeta = struct {
        bytes: u64 = 0,
        rw: BindRw = .rw,
        inplace: bool = false,
        valid: bool = false,
        /// True iff this slot was explicitly bound for the dispatch that snapshotted it
        /// (false for stale slots carried over in `Recorder.buf_set` from earlier dispatches).
        active: bool = false,
    };
    const Bind = struct { index: u8, set: u8 = no_set, raw: id, gpu_addr: u64 = 0, offset: usize };
    const Bytes = struct { index: u8, at: u32, len: u32 };
    const Cmd = struct {
        pipe: id,
        pso_id: u32 = 0,
        binds: [2]u32,
        bytes: [2]u32,
        grid: Size,
        group: Size,
        groups: bool,
        level: u32,
        indirect: u32 = no_indirect,
        gated: bool = false,
    };

    pipe: id = null,
    pipe_pso_id: u32 = 0,
    buf: [slots]Bind = undefined,
    buf_meta: [slots]BindMeta = @splat(.{}),
    buf_bound_this_dispatch: u32 = 0,
    buf_meta_valid: u32 = 0,
    buf_meta_pending: u32 = 0,
    bytes_at: [slots]Bytes = undefined,
    buf_set: u32 = 0,
    bytes_set: u32 = 0,
    /// The level `dispatch` gives the next dispatch, set by the engine before it.
    next_level: u32 = 0,
    /// Active scoped indirect-dispatch gate (persists across `clear`/`replay` until caller ends it).
    gate: ?*DispatchGate = null,
    grids: enum { idle, pending, direct } = .idle,

    cmds: std.ArrayList(Cmd) = .empty,
    binds: std.ArrayList(Bind) = .empty,
    bind_meta: std.ArrayListUnmanaged(BindMeta) = .empty,
    byte_recs: std.ArrayList(Bytes) = .empty,
    indirects: std.ArrayList(Indirect) = .empty,
    arena: std.ArrayList(u8) = .empty,
    order: std.ArrayList(u32) = .empty,
    counts: std.ArrayList(u32) = .empty,

    pub fn trySetBuffer(r: *Recorder, raw: id, offset: usize, index: usize) error{SlotOutOfRange}!void {
        if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_Recorder_trySetBuffer", @TypeOf(trySetBuffer), .{ r, raw, offset, index });
        return r.trySetBoundBuffer(.{ .raw = raw }, offset, index);
    }

    pub fn trySetBoundBuffer(r: *Recorder, b: Buffer, offset: usize, index: usize) error{SlotOutOfRange}!void {
        if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_Recorder_trySetBoundBuffer", @TypeOf(trySetBoundBuffer), .{ r, b, offset, index });
        if (index >= slots) return error.SlotOutOfRange;
        const bit: u5 = @intCast(index);
        const bbit = @as(u32, 1) << bit;
        r.buf[index] = .{ .index = @intCast(index), .set = b.set, .raw = b.raw, .gpu_addr = b.gpu_addr, .offset = offset };
        r.buf_set |= bbit;
        r.bytes_set &= ~bbit;
        if (timeline.memGuardDeepEnabled() and timeline.enabled()) {
            @branchHint(.unlikely);
            r.buf_bound_this_dispatch |= bbit;
        }
        if (r.buf_meta_valid != 0) {
            @branchHint(.unlikely);
            if ((r.buf_meta_pending & bbit) != 0) {
                r.buf_meta_pending &= ~bbit;
            } else {
                r.buf_meta_valid &= ~bbit;
                r.buf_meta[index] = .{};
            }
        }
    }

    pub fn trySetBytes(r: *Recorder, data: []const u8, index: usize) error{SlotOutOfRange}!void {
        if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_Recorder_trySetBytes", @TypeOf(trySetBytes), .{ r, data, index });
        if (index >= slots) return error.SlotOutOfRange;
        const bit: u5 = @intCast(index);
        const bbit = @as(u32, 1) << bit;
        const at: u32 = @intCast(r.arena.items.len);
        r.arena.appendSlice(std.heap.c_allocator, data) catch @panic("engine: out of memory recording a pass");
        r.bytes_at[index] = .{ .index = @intCast(index), .at = at, .len = @intCast(data.len) };
        r.bytes_set |= bbit;
        r.buf_set &= ~bbit;
        if (r.buf_bound_this_dispatch != 0 or r.buf_meta_valid != 0) {
            @branchHint(.unlikely);
            r.buf_bound_this_dispatch &= ~bbit;
            r.buf_meta_valid &= ~bbit;
            r.buf_meta_pending &= ~bbit;
            r.buf_meta[index] = .{};
        }
    }

    fn setBoundBuffer(r: *Recorder, b: Buffer, offset: usize, index: usize) void {
        r.trySetBoundBuffer(b, offset, index) catch @panic("metal: buffer slot index out of range");
    }

    fn setBytes(r: *Recorder, data: []const u8, index: usize) void {
        r.trySetBytes(data, index) catch @panic("metal: buffer slot index out of range");
    }

    // Grow the list once per snapshot. Only active slots are initialized.
    inline fn snapshot(comptime T: type, dst: *std.ArrayList(T), src: *const [slots]T, mask: u32) [2]u32 {
        const start: u32 = @intCast(dst.items.len);
        if (mask == 0) return .{ start, start };
        const out = dst.addManyAsSlice(std.heap.c_allocator, @popCount(mask)) catch
            @panic("engine: out of memory recording a pass");
        // Buffers commonly occupy slots 0..N before the inline constants.
        if (T == Bind and mask & (mask +% 1) == 0) {
            @memcpy(out, src[0..out.len]);
        } else {
            var remaining = mask;
            for (out) |*entry| {
                entry.* = src[@ctz(remaining)];
                remaining &= remaining - 1;
            }
        }
        return .{ start, @intCast(dst.items.len) };
    }

    /// Converts `(grid, group, groups)` into `[3]u32` threadgroup counts when exact.
    /// Returns `null` when a thread dispatch is not evenly divisible by `group` or overflows `u32`.
    pub fn exactThreadgroups(grid: Size, group: Size, groups: bool) ?[3]u32 {
        if (group.x == 0 or group.y == 0 or group.z == 0) return null;
        if (groups) {
            if (grid.x > std.math.maxInt(u32) or grid.y > std.math.maxInt(u32) or grid.z > std.math.maxInt(u32)) return null;
            return .{ @intCast(grid.x), @intCast(grid.y), @intCast(grid.z) };
        }
        if (grid.x % group.x != 0 or grid.y % group.y != 0 or grid.z % group.z != 0) return null;
        const gx = grid.x / group.x;
        const gy = grid.y / group.y;
        const gz = grid.z / group.z;
        if (gx > std.math.maxInt(u32) or gy > std.math.maxInt(u32) or gz > std.math.maxInt(u32)) return null;
        return .{ @intCast(gx), @intCast(gy), @intCast(gz) };
    }

    pub fn noteBindMeta(r: *Recorder, index: usize, nbytes: u64, rw: BindRw, inplace: bool) void {
        if (index >= slots) return;
        const bbit = @as(u32, 1) << @intCast(index);
        r.buf_meta[index] = .{ .bytes = nbytes, .rw = rw, .inplace = inplace, .valid = true, .active = true };
        r.buf_bound_this_dispatch |= bbit;
        r.buf_meta_valid |= bbit;
        r.buf_meta_pending |= bbit;
    }

    fn appendCmd(r: *Recorder, grid: Size, group: Size, groups: bool, indirect: u32) void {
        const a = std.heap.c_allocator;
        const binds = snapshot(Bind, &r.binds, &r.buf, r.buf_set);
        if (timeline.memGuardDeepEnabled() and timeline.enabled()) {
            @branchHint(.unlikely);
            const n = binds[1] - binds[0];
            if (r.bind_meta.items.len < binds[0]) {
                r.bind_meta.appendNTimes(a, .{}, binds[0] - r.bind_meta.items.len) catch {};
            }
            if (r.bind_meta.addManyAsSlice(a, n)) |out| {
                for (r.binds.items[binds[0]..binds[1]], out) |b, *m| {
                    const bbit = @as(u32, 1) << @intCast(b.index);
                    m.* = if ((r.buf_meta_valid & bbit) != 0) r.buf_meta[b.index] else .{};
                    m.active = (r.buf_bound_this_dispatch & bbit) != 0;
                }
            } else |_| {}
            r.buf_bound_this_dispatch = 0;
            r.buf_meta_pending = 0;
        }
        const bytes = snapshot(Bytes, &r.byte_recs, &r.bytes_at, r.bytes_set);
        r.cmds.append(a, .{
            .pipe = r.pipe,
            .pso_id = r.pipe_pso_id,
            .binds = binds,
            .bytes = bytes,
            .grid = grid,
            .group = group,
            .groups = groups,
            .level = r.next_level,
            .indirect = indirect,
        }) catch @panic("engine: out of memory recording a pass");
    }

    /// If a host wait forces replay before grid publication, execute the whole
    /// speculative tail directly. Never mix skipped producers and live consumers.
    pub fn cancelPendingGrids(r: *Recorder) void {
        for (r.cmds.items) |*cmd| {
            if (cmd.gated) cmd.indirect = no_indirect;
        }
        r.grids = .direct;
    }

    fn record(r: *Recorder, grid: Size, group: Size, groups: bool) void {
        if (r.gate) |g| {
            if (g.maintenance or r.grids == .direct) return r.appendCmd(grid, group, groups, no_indirect);
            const tg = exactThreadgroups(grid, group, groups) orelse {
                g.bad += 1;
                r.appendCmd(grid, group, groups, no_indirect);
                return;
            };
            const needed = (@as(usize, g.slot) + 1) * 3;
            const off = g.base_offset + @as(usize, g.slot) * 12;
            if (g.slot >= g.max_slots or needed > g.full.len or off % 4 != 0) {
                g.bad += 1;
                r.appendCmd(grid, group, groups, no_indirect);
                return;
            }
            g.full[g.slot * 3] = tg[0];
            g.full[g.slot * 3 + 1] = tg[1];
            g.full[g.slot * 3 + 2] = tg[2];
            g.slot += 1;
            const ind_idx: u32 = @intCast(r.indirects.items.len);
            r.indirects.append(std.heap.c_allocator, .{
                .set = g.args.set,
                .raw = g.args.raw,
                .gpu_addr = g.args.gpu_addr,
                .offset = off,
            }) catch @panic("engine: out of memory recording indirect dispatch");
            r.appendCmd(grid, group, groups, ind_idx);
            r.cmds.items[r.cmds.items.len - 1].gated = true;
            return;
        }
        r.appendCmd(grid, group, groups, no_indirect);
    }

    pub fn recordIndirect(r: *Recorder, args: Buffer, offset: usize, group: Size) void {
        if (r.gate) |g| g.bad += 1;
        const ind_idx: u32 = @intCast(r.indirects.items.len);
        r.indirects.append(std.heap.c_allocator, .{
            .set = args.set,
            .raw = args.raw,
            .gpu_addr = args.gpu_addr,
            .offset = offset,
        }) catch @panic("engine: out of memory recording indirect dispatch");
        r.appendCmd(.{ .x = 0, .y = 0, .z = 0 }, group, true, ind_idx);
    }

    /// Drops what is held: the pass's encoder starts with nothing bound.
    /// Does not clear `r.gate`, which spans `clear`/`replay` until the caller closes the gate.
    pub fn clear(r: *Recorder) void {
        if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_Recorder_clear", @TypeOf(clear), .{r});
        r.pipe = null;
        r.pipe_pso_id = 0;
        r.buf_set = 0;
        r.buf_bound_this_dispatch = 0;
        r.buf_meta_valid = 0;
        r.buf_meta_pending = 0;
        r.bytes_set = 0;
        r.cmds.clearRetainingCapacity();
        r.binds.clearRetainingCapacity();
        r.bind_meta.clearRetainingCapacity();
        r.byte_recs.clearRetainingCapacity();
        r.indirects.clearRetainingCapacity();
        r.arena.clearRetainingCapacity();
    }

    /// Encodes the held dispatches into `p` in the order of their levels (the order made within one), a barrier
    /// between levels; returns the barriers.
    pub fn replay(r: *Recorder, p: Pass) u64 {
        if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_Recorder_replay", @TypeOf(replay), .{ r, p });
        const a = std.heap.c_allocator;
        if (r.grids == .pending) r.cancelPendingGrids();
        // A counting sort by level: stable, so a level keeps the order its dispatches were made in.
        var top: u32 = 0;
        for (r.cmds.items) |*c| top = @max(top, c.level);
        r.counts.clearRetainingCapacity();
        r.counts.appendNTimes(a, 0, top + 2) catch @panic("engine: out of memory recording a pass");
        for (r.cmds.items) |*c| r.counts.items[c.level + 1] += 1;
        for (1..r.counts.items.len) |i| r.counts.items[i] += r.counts.items[i - 1];
        r.order.resize(a, r.cmds.items.len) catch @panic("engine: out of memory recording a pass");
        for (r.cmds.items, 0..) |*c, i| {
            r.order.items[r.counts.items[c.level]] = @intCast(i);
            r.counts.items[c.level] += 1;
        }
        if (p.m4) |slot| return r.replayMetal4(p.encoder, slot);
        std.debug.assert(replay_sels_ready);
        const sels = replay_sels;
        var barriers: u64 = 0;
        var pipe: id = null;
        var level: ?u32 = null;
        // Cache bound buffer + offset per encoder slot across dispatches in this compute encoder:
        // Metal's argument table persists across pipeline switches, barriers, and dispatches.
        // Same (buffer, offset) -> skip completely; same buffer with new offset -> setBufferOffset:atIndex:
        // (avoids redundant MTLResourceListAddResource / IOGPUResourceListAddResource work in AGX).
        var cur_raw: [slots]id = @splat(null);
        var cur_off: [slots]usize = @splat(0);
        for (r.order.items) |i| {
            const c = &r.cmds.items[i];
            if (level) |l| if (l != c.level) {
                sendSel(void, p.encoder, sels.memory_barrier, .{@as(usize, 1)});
                barriers += 1;
            };
            level = c.level;
            if (c.pipe != pipe) sendSel(void, p.encoder, sels.set_pipeline, .{c.pipe});
            pipe = c.pipe;
            for (r.binds.items[c.binds[0]..c.binds[1]]) |b| {
                const idx: usize = b.index;
                if (cur_raw[idx] == b.raw and b.raw != null) {
                    if (cur_off[idx] != b.offset) {
                        sendSel(void, p.encoder, sels.set_buffer_offset, .{ b.offset, idx });
                        cur_off[idx] = b.offset;
                    }
                } else {
                    sendSel(void, p.encoder, sels.set_buffer, .{ b.raw, b.offset, idx });
                    cur_raw[idx] = b.raw;
                    cur_off[idx] = b.offset;
                }
            }
            for (r.byte_recs.items[c.bytes[0]..c.bytes[1]]) |y| {
                const idx: usize = y.index;
                cur_raw[idx] = null;
                sendSel(void, p.encoder, sels.set_bytes, .{ @as(*const anyopaque, r.arena.items[y.at..].ptr), @as(usize, y.len), idx });
            }
            if (c.indirect != no_indirect) {
                const ind = r.indirects.items[c.indirect];
                sendSel(void, p.encoder, sels.dispatch_groups_indirect_m3, .{ ind.raw, ind.offset, c.group });
            } else if (c.groups)
                sendSel(void, p.encoder, sels.dispatch_groups, .{ c.grid, c.group })
            else
                sendSel(void, p.encoder, sels.dispatch_threads, .{ c.grid, c.group });
        }
        r.clear();
        return barriers;
    }

    fn replayMetal4(r: *Recorder, enc: id, slot: *M4Slot) u64 {
        var total_bytes: usize = 0;
        for (r.byte_recs.items) |y| total_bytes += alignParamLen(y.len);
        if (total_bytes > 0) slot.ensureParamRoom(total_bytes);

        std.debug.assert(replay_sels_ready);
        const sels = replay_sels;
        const emit_binds = timeline.memGuardDeepEnabled() and timeline.enabled();
        var disp_idx: u32 = 0;
        var barriers: u64 = 0;
        var level: ?u32 = null;
        for (r.order.items) |i| {
            const c = &r.cmds.items[i];
            if (level) |l| if (l != c.level) {
                sendSel(void, enc, sels.m4_barrier_encoder, .{
                    mtl_stage_dispatch,
                    mtl_stage_dispatch,
                    mtl4_visibility_device,
                });
                barriers += 1;
            };
            level = c.level;
            if (c.pipe != slot.cur_pipe) {
                sendSel(void, enc, sels.set_pipeline, .{c.pipe});
                slot.cur_pipe = c.pipe;
            }
            for (r.binds.items[c.binds[0]..c.binds[1]], c.binds[0]..) |b, bind_pos| {
                const slot_idx: BufferSlot = @intCast(b.index);
                if (b.set == no_set and b.raw != null) {
                    @branchHint(.unlikely);
                    slot.trackExternal(b.raw);
                }
                const base_addr: u64 = if (b.gpu_addr != 0)
                    b.gpu_addr
                else if (b.raw) |raw|
                    sendSel(u64, raw, sels.gpu_address, .{})
                else
                    0;
                const addr = base_addr + b.offset;
                slot.setBufferSlot(slot_idx, addr, true);
                if (emit_binds and addr != 0) {
                    @branchHint(.unlikely);
                    const meta: BindMeta = if (bind_pos < r.bind_meta.items.len) r.bind_meta.items[bind_pos] else .{};
                    if (meta.active) {
                        const bytes: u64 = if (meta.valid)
                            meta.bytes
                        else if (b.raw) |raw|
                            send(usize, raw, "length", .{}) -| b.offset
                        else
                            0;
                        slot.bind_recs.append(std.heap.c_allocator, .{
                            .level = c.level,
                            .dispatch = disp_idx,
                            .slot = b.index,
                            .pipe = c.pipe,
                            .gpu_addr = addr,
                            .bytes = bytes,
                            .rw = if (meta.valid) meta.rw else .rw,
                            .inplace = if (meta.valid) meta.inplace else false,
                        }) catch {};
                    }
                }
            }
            if (emit_binds) {
                @branchHint(.unlikely);
                disp_idx += 1;
            }
            for (r.byte_recs.items[c.bytes[0]..c.bytes[1]]) |y| {
                const slot_idx: BufferSlot = @intCast(y.index);
                const addr = slot.stageBytesAssumeCapacity(r.arena.items[y.at..][0..y.len]);
                slot.setBufferSlot(slot_idx, addr, false);
            }
            const ts_idx0 = slot.beginDispatchTimestamp(enc);
            if (c.indirect != no_indirect) {
                const ind = r.indirects.items[c.indirect];
                if (ind.set == no_set and ind.raw != null) {
                    @branchHint(.unlikely);
                    slot.trackExternal(ind.raw);
                }
                const base_addr: u64 = if (ind.gpu_addr != 0)
                    ind.gpu_addr
                else if (ind.raw) |raw|
                    sendSel(u64, raw, sels.gpu_address, .{})
                else
                    0;
                const addr = std.math.add(u64, base_addr, ind.offset) catch @panic("metal: indirect address overflow");
                if (addr % 4 != 0) @panic("metal: misaligned indirect address");
                sendSel(void, enc, sels.dispatch_groups_indirect, .{ addr, c.group });
                slot.endDispatchTimestamp(enc, ts_idx0, c.pso_id, c.level, .{ .x = 0 }, c.group, true);
            } else {
                if (c.groups)
                    sendSel(void, enc, sels.dispatch_groups, .{ c.grid, c.group })
                else
                    sendSel(void, enc, sels.dispatch_threads, .{ c.grid, c.group });
                slot.endDispatchTimestamp(enc, ts_idx0, c.pso_id, c.level, c.grid, c.group, c.groups);
            }
        }
        r.clear();
        return barriers;
    }
};

pub const Pass = struct {
    cmd: id,
    encoder: id,
    /// Set on a concurrent pass: its dispatches are held until `replay`.
    rec: ?*Recorder = null,
    /// Set on a Metal 4 pass; null on Metal 3 or dry recording passes.
    m4: ?*M4Slot = null,
    /// Set on passes created from a secondary `Queue`; null on primary `Device` passes.
    queue: ?*Queue = null,

    const BackendView = union(enum) {
        recorder: *Recorder,
        metal4: *M4Slot,
        metal3,
    };

    inline fn backendView(p: Pass) BackendView {
        if (p.rec) |r| return .{ .recorder = r };
        if (p.m4) |slot| return .{ .metal4 = slot };
        return .metal3;
    }

    pub fn pipeline(p: Pass, state: Pipeline) void {
        if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_Pass_pipeline", @TypeOf(pipeline), .{ p, state });
        if (p.queue == null) @atomicStore(id, &bound_pipeline, state.raw, .monotonic);
        switch (p.backendView()) {
            .recorder => |r| {
                r.pipe = state.raw;
                r.pipe_pso_id = state.pso_id;
            },
            .metal4 => |slot| {
                std.debug.assert(replay_sels_ready);
                slot.cur_pso_id = state.pso_id;
                if (slot.cur_pipe != state.raw) {
                    sendSel(void, p.encoder, replay_sels.set_pipeline, .{state.raw});
                    slot.cur_pipe = state.raw;
                }
            },
            .metal3 => {
                std.debug.assert(replay_sels_ready);
                sendSel(void, p.encoder, replay_sels.set_pipeline, .{state.raw});
            },
        }
    }

    pub fn noteBindMeta(p: Pass, index: usize, nbytes: u64, rw: BindRw, inplace: bool) void {
        const slot_idx = tryBufferSlot(index) orelse return;
        switch (p.backendView()) {
            .recorder => |r| r.noteBindMeta(slot_idx, nbytes, rw, inplace),
            .metal4 => |slot| {
                const bbit = @as(u32, 1) << slot_idx;
                slot.serial_bind_meta[slot_idx] = .{ .bytes = nbytes, .rw = rw, .inplace = inplace, .valid = true, .active = true };
                slot.serial_bound_this_dispatch |= bbit;
                slot.serial_meta_valid |= bbit;
                slot.serial_meta_pending |= bbit;
            },
            .metal3 => {},
        }
    }

    pub fn buffer(p: Pass, b: Buffer, offset: usize, index: usize) void {
        if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_Pass_buffer", @TypeOf(buffer), .{ p, b, offset, index });
        const slot_idx = checkedBufferSlot(index);
        switch (p.backendView()) {
            .recorder => |r| r.setBoundBuffer(b, offset, slot_idx),
            .metal4 => |slot| {
                std.debug.assert(replay_sels_ready);
                if (b.set == no_set and b.raw != null) slot.trackExternal(b.raw);
                const addr = b.gpuAddress() + offset;
                slot.setBufferSlot(slot_idx, addr, true);
                if (timeline.memGuardDeepEnabled() and timeline.enabled()) {
                    @branchHint(.unlikely);
                    const bbit = @as(u32, 1) << slot_idx;
                    slot.serial_buf_len[slot_idx] = if (b.raw) |raw| send(usize, raw, "length", .{}) -| offset else 0;
                    slot.serial_buf_mask |= bbit;
                    slot.serial_bound_this_dispatch |= bbit;
                    if ((slot.serial_meta_pending & bbit) != 0) {
                        slot.serial_meta_pending &= ~bbit;
                    } else {
                        slot.serial_meta_valid &= ~bbit;
                        slot.serial_bind_meta[slot_idx] = .{};
                    }
                }
            },
            .metal3 => {
                std.debug.assert(replay_sels_ready);
                sendSel(void, p.encoder, replay_sels.set_buffer, .{ b.raw, offset, @as(usize, slot_idx) });
            },
        }
    }

    /// A small constant copied into the command buffer.
    pub fn constant(p: Pass, value: anytype, index: usize) void {
        comptime {
            if (!abi.isAllowedConstantType(@TypeOf(value))) {
                @compileError(abi.constantTypeError(@TypeOf(value)) orelse "metal.Pass.constant: disallowed constant buffer type");
            }
        }
        if (comptime split.call_cooler_extern) {
            const v = value;
            return p.bytes(std.mem.asBytes(&v), index);
        }
        const slot_idx = checkedBufferSlot(index);
        const v = value;
        switch (p.backendView()) {
            .recorder => |r| r.setBytes(std.mem.asBytes(&v), slot_idx),
            .metal4 => |slot| {
                std.debug.assert(replay_sels_ready);
                const addr = slot.stageBytes(std.mem.asBytes(&v));
                slot.setBufferSlot(slot_idx, addr, false);
                slot.clearSerialSlotMeta(slot_idx);
            },
            .metal3 => {
                std.debug.assert(replay_sels_ready);
                sendSel(void, p.encoder, replay_sels.set_bytes, .{ @as(*const anyopaque, &v), @as(usize, @sizeOf(@TypeOf(v))), @as(usize, slot_idx) });
            },
        }
    }

    /// A few constant bytes copied into the command buffer.
    pub fn bytes(p: Pass, data: []const u8, index: usize) void {
        if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_Pass_bytes", @TypeOf(bytes), .{ p, data, index });
        const slot_idx = checkedBufferSlot(index);
        switch (p.backendView()) {
            .recorder => |r| r.setBytes(data, slot_idx),
            .metal4 => |slot| {
                std.debug.assert(replay_sels_ready);
                const addr = slot.stageBytes(data);
                slot.setBufferSlot(slot_idx, addr, false);
                slot.clearSerialSlotMeta(slot_idx);
            },
            .metal3 => {
                std.debug.assert(replay_sels_ready);
                sendSel(void, p.encoder, replay_sels.set_bytes, .{ @as(*const anyopaque, data.ptr), data.len, @as(usize, slot_idx) });
            },
        }
    }

    pub fn dispatch(p: Pass, grid: Size, group: Size) void {
        if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_Pass_dispatch", @TypeOf(dispatch), .{ p, grid, group });
        switch (p.backendView()) {
            .recorder => |r| r.record(grid, group, false),
            .metal4 => |slot| {
                std.debug.assert(replay_sels_ready);
                if (slot.noteDispatchNeedBarrier()) {
                    sendSel(void, p.encoder, replay_sels.m4_barrier_encoder, .{
                        mtl_stage_dispatch,
                        mtl_stage_dispatch,
                        mtl4_visibility_device,
                    });
                }
                const ts_idx0 = slot.beginDispatchTimestamp(p.encoder);
                if (timeline.memGuardDeepEnabled() and timeline.enabled()) {
                    @branchHint(.unlikely);
                    slot.recordSerialBinds();
                }
                sendSel(void, p.encoder, replay_sels.dispatch_threads, .{ grid, group });
                slot.endDispatchTimestamp(p.encoder, ts_idx0, slot.cur_pso_id, 0, grid, group, false);
            },
            .metal3 => {
                std.debug.assert(replay_sels_ready);
                sendSel(void, p.encoder, replay_sels.dispatch_threads, .{ grid, group });
            },
        }
    }

    /// True when this pass runs on Metal 4 (`MTL4CommandBuffer`, queue-level events only).
    pub fn isMetal4(p: Pass) bool {
        return p.m4 != null;
    }

    /// Ends the open compute encoder without committing the command buffer.
    /// On Metal 3 (`!isMetal4()`), allows encoding `waitSharedEvent` between Encoder 1 and
    /// Encoder 2 in a single command buffer without stalling Encoder 1.
    pub fn endEncoder(p: *Pass) void {
        if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_Pass_endEncoder", @TypeOf(endEncoder), .{p});
        if (p.encoder) |enc| {
            const pool = objc_autoreleasePoolPush();
            defer objc_autoreleasePoolPop(pool);
            send(void, enc, "endEncoding", .{});
            send(void, enc, "release", .{});
            p.encoder = null;
            if (p.m4) |slot| {
                slot.cur_pipe = null;
                slot.cur_addr = @splat(std.math.maxInt(u64));
            }
        }
    }

    /// Opens the compute encoder if it was deferred (e.g. `beginConcurrent`).
    pub fn ensureEncoder(p: *Pass) void {
        if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_Pass_ensureEncoder", @TypeOf(ensureEncoder), .{p});
        if (p.encoder == null) {
            const pool = objc_autoreleasePoolPush();
            defer objc_autoreleasePoolPop(pool);
            if (p.m4) |slot| {
                const enc = send(id, p.cmd, "computeCommandEncoder", .{});
                if (enc) |e| {
                    _ = send(id, e, "retain", .{});
                    send(void, e, "setArgumentTable:", .{slot.arg_table});
                }
                p.encoder = enc;
                return;
            }
            const enc = if (p.rec != null)
                send(id, p.cmd, "computeCommandEncoderWithDispatchType:", .{@as(usize, 1)})
            else
                send(id, p.cmd, "computeCommandEncoder", .{});
            if (enc) |e| _ = send(id, e, "retain", .{});
            p.encoder = enc;
        }
    }

    /// Encodes a command-buffer wait for `ev >= val`; must be called before an encoder is opened (`p.encoder == null`).
    pub fn waitSharedEvent(p: *const Pass, ev: SharedEvent, val: u64) void {
        if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_Pass_waitSharedEvent", @TypeOf(waitSharedEvent), .{ p, ev, val });
        std.debug.assert(p.encoder == null);
        if (p.m4) |slot| {
            if (!recordWaitEvent(&slot.wait_events, &slot.wait_event_n, ev, val)) {
                @panic("metal: too many shared event waits on one Metal 4 pass");
            }
            return;
        }
        send(void, p.cmd, "encodeWaitForEvent:value:", .{ ev.raw, val });
    }

    /// The pass does not start before the pass that updates `fence` has run.
    pub fn waitFence(p: Pass, fence: Fence) void {
        if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_Pass_waitFence", @TypeOf(waitFence), .{ p, fence });
        if (p.m4) |slot| {
            if (fence.raw) |raw| {
                send(void, p.encoder, "waitForFence:beforeEncoderStages:", .{ raw, mtl_stage_dispatch });
            } else if (!slot.queue_barrier_done) {
                slot.queue_barrier_done = true;
                send(void, p.encoder, "barrierAfterQueueStages:beforeStages:visibilityOptions:", .{
                    mtl_stage_dispatch,
                    mtl_stage_dispatch,
                    mtl4_visibility_device,
                });
            }
            return;
        }
        send(void, p.encoder, "waitForFence:", .{fence.raw});
    }

    /// Inserts a device-buffer memory barrier inside the open compute encoder.
    pub fn memoryBarrier(p: Pass) void {
        if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_Pass_memoryBarrier", @TypeOf(memoryBarrier), .{p});
        std.debug.assert(replay_sels_ready);
        if (p.m4 != null) {
            sendSel(void, p.encoder, replay_sels.m4_barrier_encoder, .{
                mtl_stage_dispatch,
                mtl_stage_dispatch,
                mtl4_visibility_device,
            });
            return;
        }
        sendSel(void, p.encoder, replay_sels.memory_barrier, .{@as(usize, 1)});
    }

    /// `fence` is reached when this pass has run.
    pub fn updateFence(p: Pass, fence: Fence) void {
        if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_Pass_updateFence", @TypeOf(updateFence), .{ p, fence });
        if (p.m4 != null) {
            if (fence.raw) |raw| {
                send(void, p.encoder, "updateFence:afterEncoderStages:", .{ raw, mtl_stage_dispatch });
            }
            return;
        }
        send(void, p.encoder, "updateFence:", .{fence.raw});
    }

    /// Encodes the held dispatches by level (`Recorder.replay`); returns the barriers put between levels.
    pub fn replay(p: *Pass) u64 {
        if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_Pass_replay", @TypeOf(replay), .{p});
        const r = p.rec orelse return 0;
        p.ensureEncoder();
        return r.replay(p.*);
    }

    /// `grid` counts threadgroups, not threads.
    pub fn dispatchGroups(p: Pass, grid: Size, group: Size) void {
        if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_Pass_dispatchGroups", @TypeOf(dispatchGroups), .{ p, grid, group });
        switch (p.backendView()) {
            .recorder => |r| r.record(grid, group, true),
            .metal4 => |slot| {
                std.debug.assert(replay_sels_ready);
                if (slot.noteDispatchNeedBarrier()) {
                    sendSel(void, p.encoder, replay_sels.m4_barrier_encoder, .{
                        mtl_stage_dispatch,
                        mtl_stage_dispatch,
                        mtl4_visibility_device,
                    });
                }
                const ts_idx0 = slot.beginDispatchTimestamp(p.encoder);
                if (timeline.memGuardDeepEnabled() and timeline.enabled()) {
                    @branchHint(.unlikely);
                    slot.recordSerialBinds();
                }
                sendSel(void, p.encoder, replay_sels.dispatch_groups, .{ grid, group });
                slot.endDispatchTimestamp(p.encoder, ts_idx0, slot.cur_pso_id, 0, grid, group, true);
            },
            .metal3 => {
                std.debug.assert(replay_sels_ready);
                sendSel(void, p.encoder, replay_sels.dispatch_groups, .{ grid, group });
            },
        }
    }

    /// The GPU supplies three consecutive u32 threadgroup counts from `args` at `offset`.
    /// Works on both direct encoders and concurrent `Recorder` passes (Metal 3 & Metal 4).
    pub fn dispatchGroupsIndirect(p: Pass, args: Buffer, offset: usize, group: Size) void {
        if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_Pass_dispatchGroupsIndirect", @TypeOf(dispatchGroupsIndirect), .{ p, args, offset, group });
        if (args.raw == null or offset % 4 != 0 or args.length() -| offset < 12 or group.x == 0 or group.y == 0 or group.z == 0) @panic("metal: invalid indirect dispatch range");
        switch (p.backendView()) {
            .recorder => |r| r.recordIndirect(args, offset, group),
            .metal4 => |slot| {
                const address = std.math.add(u64, args.gpuAddress(), offset) catch @panic("metal: indirect address overflow");
                if (address % 4 != 0) @panic("metal: misaligned indirect address");
                if (args.set == no_set and args.raw != null) slot.trackExternal(args.raw);
                if (slot.noteDispatchNeedBarrier()) p.memoryBarrier();
                const ts = slot.beginDispatchTimestamp(p.encoder);
                if (timeline.memGuardDeepEnabled() and timeline.enabled()) {
                    @branchHint(.unlikely);
                    slot.recordSerialBinds();
                }
                send(void, p.encoder, "dispatchThreadgroupsWithIndirectBuffer:threadsPerThreadgroup:", .{ address, group });
                // Grid is unknown on the CPU.
                slot.endDispatchTimestamp(p.encoder, ts, slot.cur_pso_id, 0, .{ .x = 0 }, group, true);
            },
            .metal3 => {
                const address = std.math.add(u64, args.gpuAddress(), offset) catch @panic("metal: indirect address overflow");
                if (address % 4 != 0) @panic("metal: misaligned indirect address");
                send(void, p.encoder, "dispatchThreadgroupsWithIndirectBuffer:indirectBufferOffset:threadsPerThreadgroup:", .{ args.raw, offset, group });
            },
        }
    }

    /// Ends the encoding and drops the command buffer without running it.
    pub fn discard(p: Pass) void {
        if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_Pass_discard", @TypeOf(discard), .{p});
        const pool = objc_autoreleasePoolPush();
        defer objc_autoreleasePoolPop(pool);
        if (p.rec) |r| r.clear();
        if (p.encoder) |enc| {
            send(void, enc, "endEncoding", .{});
            send(void, enc, "release", .{});
        }
        if (p.m4) |slot| {
            send(void, slot.cmd, "endCommandBuffer", .{});
            slot.state.recycleSlot(slot);
        } else if (p.cmd) |cmd| {
            send(void, cmd, "release", .{});
        }
    }

    /// Hands the command buffer to the GPU. Every buffer it binds lives until the pass has run (`Committed.wait`,
    /// `waitDone`).
    pub fn commit(p: Pass) Committed {
        if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_Pass_commit", @TypeOf(commit), .{p});
        return p.commitSignalWithTiming(null, false);
    }

    /// Hands the command buffer to the GPU; on Metal 4, attaches a fresh per-commit `MTL4CommitOptions`
    /// feedback handler only when `want_timing` is true (never on the hot non-profiling path).
    pub fn commitWithTiming(p: Pass, want_timing: bool) Committed {
        if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_Pass_commitWithTiming", @TypeOf(commitWithTiming), .{ p, want_timing });
        return p.commitSignalWithTiming(null, want_timing);
    }

    /// Hands the command buffer to the GPU, optionally signaling `sig` after encoding ends.
    pub fn commitSignal(p: Pass, sig: ?EventPoint) Committed {
        if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_Pass_commitSignal", @TypeOf(commitSignal), .{ p, sig });
        return p.commitSignalWithTiming(sig, false);
    }

    /// Hands the command buffer to the GPU, optionally signaling `sig` and/or requesting GPU timing feedback.
    pub fn commitSignalWithTiming(p: Pass, sig: ?EventPoint, want_timing: bool) Committed {
        if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_Pass_commitSignalWithTiming", @TypeOf(commitSignalWithTiming), .{ p, sig, want_timing });
        const pool = objc_autoreleasePoolPush();
        defer objc_autoreleasePoolPop(pool);
        if (p.queue) |q| q.syncSets();
        if (p.m4) |slot| {
            if (p.encoder) |enc| {
                send(void, enc, "endEncoding", .{});
                send(void, enc, "release", .{});
            }
            slot.attachExternalResidency();
            send(void, slot.cmd, "endCommandBuffer", .{});
            commitSets();

            const m4 = slot.state;
            _ = std.c.pthread_mutex_lock(&m4.commit_mu);
            if (slot.wait_event_n > 0) {
                if (m4.ev_val > 0) {
                    send(void, m4.queue, "waitForEvent:value:", .{ m4.done_event.raw, m4.ev_val });
                }
                for (slot.wait_events[0..slot.wait_event_n]) |we| {
                    send(void, m4.queue, "waitForEvent:value:", .{ we.ev.raw, we.val });
                }
            }
            m4.ev_val += 1;
            const ev_val = m4.ev_val;
            slot.ev_val = ev_val;
            var raw_cb: id = slot.cmd;
            // CRITICAL: Always commit each CB individually (count=1) to preserve host-GPU overlap,
            // and never reuse an MTL4CommitOptions across commits (macOS 27.2 drops feedback on commit #2+).
            if (want_timing) {
                const box = std.heap.c_allocator.create(FeedbackBox) catch @panic("metal: out of memory allocating Metal 4 feedback box");
                box.* = .{ .state = m4, .ev_val = ev_val };
                const co = send(id, send(id, objc_getClass("MTL4CommitOptions"), "alloc", .{}), "init", .{});
                var blk: FeedbackBlock = .{
                    .isa = @ptrCast(&_NSConcreteStackBlock),
                    .flags = block_has_copy_dispose | block_has_signature,
                    .invoke = &feedbackBlockInvoke,
                    .descriptor = &feedback_block_descriptor,
                    .box = box,
                };
                send(void, co, "addFeedbackHandler:", .{@as(id, @ptrCast(&blk))});
                slot.fb_state = .{ .armed = box };
                send(void, m4.queue, "commit:count:options:", .{ @as(*const id, &raw_cb), @as(usize, 1), co });
                send(void, co, "release", .{});
            } else if (metal4ErrorFeedbackEnabled()) {
                slot.fb_state = .err_fb;
                m4.commitWithErrorFeedback(raw_cb, ev_val);
            } else {
                send(void, m4.queue, "commit:count:", .{ @as(*const id, &raw_cb), @as(usize, 1) });
            }
            if (sig) |s| send(void, m4.queue, "signalEvent:value:", .{ s.ev.raw, s.val });
            send(void, m4.queue, "signalEvent:value:", .{ m4.done_event.raw, ev_val });
            _ = std.c.pthread_mutex_unlock(&m4.commit_mu);
            if (slot.bind_recs.items.len > 0) {
                @branchHint(.unlikely);
                slot.flushBindTelemetry(ev_val);
            }

            return .{ .cmd = slot.cmd, .m4 = slot };
        }
        if (p.encoder) |enc| {
            send(void, enc, "endEncoding", .{});
            send(void, enc, "release", .{});
        }
        if (sig) |s| send(void, p.cmd, "encodeSignalEvent:value:", .{ s.ev.raw, s.val });
        commitSets();
        // Ownership of `p.cmd` (retained in `begin`/`beginConcurrent`/`Queue.begin`) transfers to `Committed`.
        send(void, p.cmd, "commit", .{});
        return .{ .cmd = p.cmd };
    }
};

pub const Committed = struct {
    cmd: id,
    m4: ?*M4Slot = null,

    /// Whether this committed pass can report hardware GPU start/end timestamps (`gpuSpan`).
    /// True for a submitted Metal 3 command; true on Metal 4 only when committed with `want_timing = true`
    /// and the command buffer did not time out.
    pub fn hasTiming(c: Committed) bool {
        if (c.m4) |slot| return slot.fb_state == .armed and !slot.timed_out;
        return c.cmd != null;
    }

    /// Non-blocking check whether a profiled Metal 4 feedback handler reported a GPU error.
    pub fn hadFeedbackError(c: Committed) bool {
        if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_Committed_hadFeedbackError", @TypeOf(hadFeedbackError), .{c});
        if (c.m4) |slot| {
            if (slot.feedbackBox()) |box| {
                return box.ready.load(.acquire) and box.had_error;
            }
        }
        return false;
    }

    /// Whether the command buffer failed; Metal's text is then in `lastError`.
    /// Idempotent and non-destructive across repeated calls on the same `Committed`.
    pub fn failed(c: Committed) bool {
        if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_Committed_failed", @TypeOf(failed), .{c});
        if (c.m4) |slot| {
            switch (slot.fb_state) {
                .armed => |box| {
                    if (!slot.timed_out) _ = box.waitReady(100 * std.time.ns_per_ms);
                    if (box.ready.load(.acquire) and box.had_error) {
                        noteError(null, box.errSlice());
                        return true;
                    }
                },
                .err_fb => {
                    if (!slot.timed_out and slot.state.done_event.signaledValue() >= slot.ev_val)
                        _ = slot.state.waitFeedback(slot.ev_val, 100 * std.time.ns_per_ms);
                    if (slot.state.feedbackHadError(slot.ev_val)) {
                        slot.fb_state = .latched_err;
                        slot.state.noteLastError(slot.ev_val);
                        return true;
                    }
                },
                .latched_err => {
                    slot.state.noteLastError(slot.ev_val);
                    return true;
                },
                .none => {},
            }
            if (slot.timed_out) noteError(null, "the Metal 4 command buffer timed out");
            return slot.timed_out;
        }
        if (c.cmd == null) {
            setError("metal_queue_stalled");
            return true;
        }
        const errored = 5;
        if (send(usize, c.cmd, "status", .{}) != errored) return false;
        const pool = objc_autoreleasePoolPush();
        defer objc_autoreleasePoolPop(pool);
        noteError(send(id, c.cmd, "error", .{}), "the command buffer failed");
        return true;
    }

    /// True when this Metal 4 command buffer timed out on `wait` / `waitDone` (the GPU may still be executing it).
    pub fn timedOut(c: Committed) bool {
        if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_Committed_timedOut", @TypeOf(timedOut), .{c});
        return if (c.m4) |slot| slot.timed_out else false;
    }

    /// True when the GPU has actually signaled completion of this command buffer (false for a timed-out
    /// Metal 4 command buffer whose `done_event` has not yet reached `ev_val`).
    pub fn gpuCompleted(c: Committed) bool {
        if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_Committed_gpuCompleted", @TypeOf(gpuCompleted), .{c});
        if (c.m4) |slot| return slot.state.done_event.signaledValue() >= slot.ev_val;
        if (c.cmd == null) return true;
        const completed = 4;
        return send(usize, c.cmd, "status", .{}) >= completed;
    }

    /// Whether the command buffer has run, or failed.
    pub fn ended(c: Committed) bool {
        if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_Committed_ended", @TypeOf(ended), .{c});
        if (c.m4) |slot| {
            return slot.timed_out or slot.state.done_event.signaledValue() >= slot.ev_val;
        }
        if (c.cmd == null) return true;
        const completed = 4;
        return send(usize, c.cmd, "status", .{}) >= completed;
    }

    /// Blocks until the command buffer has run, or failed; the caller still holds it.
    pub fn waitDone(c: Committed) void {
        if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_Committed_waitDone", @TypeOf(waitDone), .{c});
        if (c.m4) |slot| {
            if (!slot.timed_out) slot.timed_out = !slot.state.waitEvent(slot.ev_val, slot.feedbackBox(), m4_wait_timeout_ms);
            return;
        }
        send(void, c.cmd, "waitUntilCompleted", .{});
    }

    pub fn release(c: Committed) void {
        if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_Committed_release", @TypeOf(release), .{c});
        if (c.m4) |slot| {
            if (!slot.timed_out and slot.state.done_event.signaledValue() < slot.ev_val) {
                c.waitDone();
            }
            slot.state.recycleSlot(slot);
            return;
        }
        send(void, c.cmd, "release", .{});
    }

    /// When the GPU began and ended the command buffer, seconds on Metal's clock; zeros until it has completed.
    pub fn gpuSpan(c: Committed) [2]f64 {
        if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_Committed_gpuSpan", @TypeOf(gpuSpan), .{c});
        if (c.m4) |slot| {
            if (slot.feedbackBox()) |box| {
                if (box.ready.load(.acquire)) return .{ box.start_s, box.end_s };
            }
            return .{ 0, 0 };
        }
        return .{ send(f64, c.cmd, "GPUStartTime", .{}), send(f64, c.cmd, "GPUEndTime", .{}) };
    }

    /// Number of Metal 4 dispatches dropped due to `MTL4CounterHeap` saturation or OOM on this pass.
    pub fn droppedDispatches(c: Committed) u32 {
        if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_Committed_droppedDispatches", @TypeOf(droppedDispatches), .{c});
        if (c.m4) |slot| return slot.droppedDispatches();
        return 0;
    }

    /// Resolves per-dispatch Metal 4 `MTL4CounterHeap` timestamps and emits a batched sequence of compact
    /// `gpu.dispatch` timeline events referencing `gpu.pso_def` dictionary entries (`pso_id`). Uses
    /// `MTLDevice.sampleTimestamps:gpuTimestamp:` calibration (or back-anchors to `span[1]`) so queued CBs
    /// waiting on fences never shift backward onto prior CBs. Call after GPU completion and before `release()`.
    pub fn emitDispatchTimeline(c: Committed, span: [2]f64, phase: u8) void {
        if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_Committed_emitDispatchTimeline", @TypeOf(emitDispatchTimeline), .{ c, span, phase });
        c.emitDispatchTimelineWithPhase(span, phase, .{});
    }

    pub fn emitDispatchTimelineWithPhase(c: Committed, span: [2]f64, phase: u8, pass_phase: timeline.PassPhase) void {
        if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_Committed_emitDispatchTimelineWithPhase", @TypeOf(emitDispatchTimelineWithPhase), .{ c, span, phase, pass_phase });
        const slot = c.m4 orelse return;
        if (slot.timed_out or slot.dispatches.items.len == 0) return;
        if (!std.math.isFinite(span[0]) or !std.math.isFinite(span[1]) or span[0] <= 0 or span[1] < span[0] or span[1] >= 1e10) return;
        const timing = switch (slot.timing) {
            .off => return,
            .active => |a| a,
        };
        const count: usize = timing.next;
        if (count < 2) return;

        const pool = objc_autoreleasePoolPush();
        defer objc_autoreleasePoolPop(pool);
        const Range = extern struct { location: usize, length: usize };
        var chunk_ptrs: [m4_heap_count * @bitSizeOf(u64)][*]const u64 = undefined;
        for (slot.counter_chunks.items, 0..) |chunk, ci| {
            const remaining = count - ci * m4_counter_heap_chunk;
            const chunk_len: usize = @min(remaining, m4_counter_heap_chunk);
            const data = send(id, chunk.heap.raw, "resolveCounterRange:", .{Range{ .location = chunk.offset(), .length = chunk_len }}) orelse return;
            const byte_len = send(usize, data, "length", .{});
            if (byte_len < chunk_len * @sizeOf(u64)) return;
            const raw_ptr = send(?*const anyopaque, data, "bytes", .{}) orelse return;
            chunk_ptrs[ci] = @ptrCast(@alignCast(raw_ptr));
        }

        const freq: i128 = @max(@as(i128, slot.state.ts_freq), 1);
        const cal_offset_ns: i128 = if (slot.state.cal_cpu_ns > 0 and slot.state.cal_gpu_ticks > 0)
            @as(i128, slot.state.cal_cpu_ns) - @as(i128, slot.state.cal_gpu_ticks)
        else
            0;
        const pass_end_ns: u64 = @intFromFloat(span[1] * 1e9);

        const alloc = std.heap.c_allocator;
        slot.dispatch_batch_buf.clearRetainingCapacity();
        slot.dispatch_batch_buf.ensureUnusedCapacity(alloc, slot.dispatches.items.len * 256) catch {};
        var line_buf: [448]u8 = undefined;

        for (slot.dispatches.items) |rec| {
            const ci = rec.ts_idx / m4_counter_heap_chunk;
            const li = rec.ts_idx % m4_counter_heap_chunk;
            const entries = chunk_ptrs[ci];
            const t0 = entries[li];
            const t1 = entries[li + 1];
            const dt_ticks: u64 = if (t1 >= t0 and t0 > 0) t1 - t0 else 0;
            const dur_ns: u64 = @intCast(@divTrunc(@as(i128, dt_ticks) * std.time.ns_per_s, freq));

            // On Apple Silicon, `MTL4CounterHeap` entries are hardware ticks at `queryTimestampFrequency`
            // (24 MHz = mach_absolute_time) and `sampleTimestamps:gpuTimestamp:` returns both CPU and GPU
            // timestamps in nanoseconds, so `(t0 * 1e9 / freq) + (cal_cpu_ns - cal_gpu_ns)` yields exact
            // `CLOCK_UPTIME_RAW` nanoseconds immune to pre-dispatch fence waits.
            const ts_ns: u64 = if (t0 > 0) blk: {
                const raw_ns: i128 = @divTrunc(@as(i128, t0) * std.time.ns_per_s, freq) + cal_offset_ns;
                break :blk if (raw_ns > 0) @intCast(raw_ns) else pass_end_ns -| dur_ns;
            } else pass_end_ns -| dur_ns;

            if (timeline.formatGpuDispatchRefWithPhase(
                &line_buf,
                ts_ns,
                dur_ns,
                phase,
                pass_phase,
                rec.pso_id,
                rec.dag_level,
                timing.gran,
                .{ rec.grid.x, rec.grid.y, rec.grid.z },
                .{ rec.group.x, rec.group.y, rec.group.z },
                rec.groups,
            )) |line| {
                slot.dispatch_batch_buf.appendSlice(alloc, line) catch {
                    timeline.appendBatch(line);
                };
            }
        }
        if (slot.dispatch_batch_buf.items.len > 0) {
            timeline.appendBatch(slot.dispatch_batch_buf.items);
        }
    }

    /// Blocks until the GPU has run the command buffer; its failure is this call's error, with Metal's text in
    /// `lastError`.
    pub fn wait(c: Committed) Error!void {
        if (comptime split.call_cooler_extern) return cooler_call.callTyped("metal_Committed_wait", @TypeOf(wait), .{c});
        if (c.m4 != null or c.cmd == null) {
            defer c.release();
            c.waitDone();
            if (c.failed()) return error.MetalCommand;
            return;
        }
        defer send(void, c.cmd, "release", .{});
        send(void, c.cmd, "waitUntilCompleted", .{});
        const completed = 4;
        if (send(usize, c.cmd, "status", .{}) == completed) return;
        const pool = objc_autoreleasePoolPush();
        defer objc_autoreleasePoolPop(pool);
        noteError(send(id, c.cmd, "error", .{}), "the command buffer failed");
        return error.MetalCommand;
    }

    /// TEST-ONLY: marks a profiled Metal 4 `Committed`'s `FeedbackBox` as ready with an error and zero GPU timestamps
    /// (matching a GPU fault reported by `MTL4CommitFeedback`).
    pub fn setTestFeedbackError(c: Committed, msg: []const u8) void {
        if (comptime !build_options.test_seams) @compileError("test-only");
        const slot = c.m4 orelse return;
        const box = slot.feedbackBox() orelse return;
        if (!box.waitReady(5000 * std.time.ns_per_ms)) return;
        box.start_s = 0;
        box.end_s = 0;
        box.had_error = true;
        const n = @min(msg.len, box.err_buf.len);
        @memcpy(box.err_buf[0..n], msg[0..n]);
        box.err_len = n;
        box.signalReady();
    }
};

/// Zero-GPU host self-test verifying `Recorder` stale-slot suppression and `M4Slot.recordSerialBinds`
/// per-dispatch level assignment (`level = disp_idx`) + exact sub-allocation offset/length propagation.
pub fn runBindTelemetrySelfTest() u32 {
    if (comptime !build_options.test_seams) return 0;
    // 1. Concurrent `Recorder`: Dispatch 0 binds slots 0 and 4; Dispatch 1 (same level 2) binds only slots 0 and 1.
    // Slot 4 MUST be marked `active == false` on Dispatch 1 so stale slots never emit phantom write aliases!
    var rec: Recorder = .{};
    defer {
        rec.cmds.deinit(std.heap.c_allocator);
        rec.binds.deinit(std.heap.c_allocator);
        rec.bind_meta.deinit(std.heap.c_allocator);
        rec.byte_recs.deinit(std.heap.c_allocator);
        rec.indirects.deinit(std.heap.c_allocator);
        rec.arena.deinit(std.heap.c_allocator);
        rec.order.deinit(std.heap.c_allocator);
        rec.counts.deinit(std.heap.c_allocator);
    }
    rec.next_level = 2;
    const b0: Buffer = .{ .raw = null, .gpu_addr = 0x1000_0000 };
    const b1: Buffer = .{ .raw = null, .gpu_addr = 0x2000_0000 };
    rec.noteBindMeta(0, 0x200, .r, false);
    rec.trySetBoundBuffer(b0, 0x100, 0) catch return 1;
    rec.noteBindMeta(4, 0x100, .w, false);
    rec.trySetBoundBuffer(b1, 0x400, 4) catch return 2;
    rec.appendCmd(.{ .x = 1 }, .{ .x = 1 }, true, Recorder.no_indirect);

    rec.noteBindMeta(0, 0x200, .r, false);
    rec.trySetBoundBuffer(b0, 0x300, 0) catch return 3;
    rec.noteBindMeta(1, 0x100, .w, false);
    rec.trySetBoundBuffer(b1, 0x600, 1) catch return 4;
    rec.appendCmd(.{ .x = 1 }, .{ .x = 1 }, true, Recorder.no_indirect);

    if (rec.cmds.items.len != 2) return 5;
    const c1 = rec.cmds.items[1];
    var saw_s0 = false;
    var saw_s1 = false;
    for (rec.binds.items[c1.binds[0]..c1.binds[1]], c1.binds[0]..) |b, pos| {
        const m = rec.bind_meta.items[pos];
        if (b.index == 4) {
            if (m.active) return 6; // stale slot 4 MUST NOT be active on dispatch 1!
        } else if (b.index == 0) {
            if (!m.active or !m.valid or m.bytes != 0x200 or m.rw != .r or b.offset != 0x300) return 7;
            saw_s0 = true;
        } else if (b.index == 1) {
            if (!m.active or !m.valid or m.bytes != 0x100 or m.rw != .w or b.offset != 0x600) return 8;
            saw_s1 = true;
        }
    }
    if (!saw_s0 or !saw_s1) return 9;

    // 2. Serial `M4Slot.recordSerialBinds`: sequential dispatches must get distinct levels (`0`, `1`)
    // and never carry stale slots from dispatch 0 into dispatch 1.
    var dummy_state: M4State = undefined;
    var dummy_param: [16]u8 = @splat(0);
    var slot: M4Slot = .{
        .allocator = null,
        .cmd = null,
        .arg_table = null,
        .param_buf = null,
        .param_ptr = &dummy_param,
        .param_addr = 0,
        .param_cap = 16,
        .ordering = .{ .serial = .{} },
        .state = &dummy_state,
    };
    defer slot.bind_recs.deinit(std.heap.c_allocator);

    slot.cur_addr[0] = 0x5000_0100;
    slot.serial_bind_meta[0] = .{ .bytes = 256, .rw = .w, .inplace = false, .valid = true, .active = true };
    slot.serial_bound_this_dispatch |= (@as(u32, 1) << 0);
    slot.serial_meta_valid |= (@as(u32, 1) << 0);
    slot.cur_addr[3] = 0x6000_0000;
    slot.serial_bind_meta[3] = .{ .bytes = 128, .rw = .w, .inplace = false, .valid = true, .active = true };
    slot.serial_bound_this_dispatch |= (@as(u32, 1) << 3);
    slot.serial_meta_valid |= (@as(u32, 1) << 3);
    slot.recordSerialBinds();

    slot.cur_addr[0] = 0x5000_0100;
    slot.serial_bind_meta[0] = .{ .bytes = 256, .rw = .r, .inplace = false, .valid = true, .active = true };
    slot.serial_bound_this_dispatch |= (@as(u32, 1) << 0);
    slot.serial_meta_valid |= (@as(u32, 1) << 0);
    slot.recordSerialBinds();

    if (slot.bind_recs.items.len != 3) return 10;
    const r0 = slot.bind_recs.items[0];
    const r1 = slot.bind_recs.items[1];
    const r2 = slot.bind_recs.items[2];
    if (r0.level != 0 or r0.dispatch != 0 or r0.slot != 0 or r0.gpu_addr != 0x5000_0100 or r0.bytes != 256 or r0.rw != .w) return 11;
    if (r1.level != 0 or r1.dispatch != 0 or r1.slot != 3 or r1.gpu_addr != 0x6000_0000 or r1.bytes != 128 or r1.rw != .w) return 12;
    if (r2.level != 1 or r2.dispatch != 1 or r2.slot != 0 or r2.gpu_addr != 0x5000_0100 or r2.bytes != 256 or r2.rw != .r) return 13;
    return 0;
}

const test_scale_fn = "sushi_ops_bin_same_v_f32";

fn loadTestLibrary(dev: *const Device) !Library {
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = @import("metallib_path.zig").forThisProcess(&buf) catch return error.MetalUnavailable;
    return dev.load(path);
}

fn loadTestScale(dev: *const Device) !Pipeline {
    const spec = @import("tensor/metallib_spec.zig");
    const lib = try loadTestLibrary(dev);
    defer lib.release();
    return dev.pipelineOfConstants(
        lib,
        test_scale_fn,
        &.{ .{ .index = spec.fc_bool_base, .value = false }, .{ .index = spec.fc_bool_base + 1, .value = true } },
        &.{.{ .index = spec.fc_op, .value = @backingInt(spec.BinSameOp.multiply) }},
    );
}

test "allocatedBytes is thread-safe and does not initialize Cooler Device, and device() concurrent init is unique" {
    const was_init = deviceInitialized();
    const Worker = struct {
        fn query() void {
            for (0..200) |_| {
                _ = allocatedBytes();
            }
        }
    };
    var threads: [8]std.Thread = undefined;
    var spawned: usize = 0;
    errdefer for (threads[0..spawned]) |th| th.join();
    for (&threads) |*th| {
        th.* = try std.Thread.spawn(.{}, Worker.query, .{});
        spawned += 1;
    }
    for (threads[0..spawned]) |th| th.join();
    // Querying allocatedBytes() from concurrent threads must never trigger Cooler's Device.open().
    try std.testing.expectEqual(was_init, deviceInitialized());

    // Concurrent calls to device() must initialize at most once and return the exact same pointer.
    var ptrs: [4]?*const Device = @splat(null);
    const DevWorker = struct {
        fn open(out: *?*const Device) void {
            out.* = device() catch null;
        }
    };
    var dthreads: [4]std.Thread = undefined;
    var dspawned: usize = 0;
    errdefer for (dthreads[0..dspawned]) |th| th.join();
    for (&dthreads, &ptrs) |*th, *out| {
        th.* = try std.Thread.spawn(.{}, DevWorker.open, .{out});
        dspawned += 1;
    }
    for (dthreads[0..dspawned]) |th| th.join();
    if (ptrs[0]) |first| {
        for (ptrs[1..]) |p| try std.testing.expectEqual(first, p.?);
        try std.testing.expect(deviceInitialized());
    }
}

test "buffers are spread over residency sets of a capped size, a buffer over the cap takes a set of its own, and a release gives the bytes back" {
    const dev = device() catch return error.SkipZigTest;
    const page = std.heap.pageSize();
    const was = setResidentCapForTest(3 * page);
    defer _ = setResidentCapForTest(was);
    const before = residentSets();
    var held: [5]Buffer = undefined;
    for (held[0..4]) |*b| b.* = try dev.alloc(page);
    held[4] = try dev.alloc(8 * page);
    const filled = residentSets();
    try std.testing.expectEqual(before.bytes + 12 * page, filled.bytes);
    // Whatever the sets held before, none takes more than three of the four pages, and the buffer over the cap is
    // alone in its set.
    var beside_first: usize = 0;
    for (held[1..4]) |b| beside_first += @intFromBool(b.set == held[0].set);
    try std.testing.expect(beside_first < 3);
    try std.testing.expectEqual(8 * page, sets[held[4].set].bytes);
    for (held) |b| b.release();
    try std.testing.expectEqual(before.bytes, residentSets().bytes);
    // An emptied set is used again before another is made.
    const again = try dev.alloc(8 * page);
    defer again.release();
    try std.testing.expectEqual(filled.count, residentSets().count);
}

test "past the most sets a queue takes, a buffer joins the emptiest set, and every release is still counted" {
    const dev = device() catch return error.SkipZigTest;
    const page = std.heap.pageSize();
    const was = setResidentCapForTest(page);
    defer _ = setResidentCapForTest(was);
    const before = residentSets();
    var held: [max_sets + 8]Buffer = undefined;
    for (&held) |*b| b.* = try dev.alloc(page);
    try std.testing.expectEqual(@as(usize, max_sets), residentSets().count);
    try std.testing.expectEqual(before.bytes + held.len * page, residentSets().bytes);
    for (held) |b| b.release();
    try std.testing.expectEqual(before.bytes, residentSets().bytes);
    commitResident();
    try std.testing.expect(!residentDirty());
}

test "external buffer tracking dedups by address in O(1) and keeps the order the pass bound them in" {
    const t = std.testing;
    var bufs: std.ArrayList(id) = .empty;
    defer bufs.deinit(std.heap.c_allocator);
    var seen: std.AutoHashMapUnmanaged(usize, void) = .empty;
    defer seen.deinit(std.heap.c_allocator);
    // Three distinct buffers, each bound several times, as a pass binds weights and mappings.
    var dummy: [3]u64 = .{ 0, 0, 0 };
    const raws = [_]id{ @ptrCast(&dummy[0]), @ptrCast(&dummy[1]), @ptrCast(&dummy[2]) };
    for (raws) |raw| {
        trackExternalDedup(&bufs, &seen, raw) catch @panic("test: out of memory");
        trackExternalDedup(&bufs, &seen, raw) catch @panic("test: out of memory");
        trackExternalDedup(&bufs, &seen, raw) catch @panic("test: out of memory");
    }
    try t.expectEqual(@as(usize, 3), bufs.items.len);
    try t.expectEqual(@as(usize, 3), seen.count());
    for (bufs.items, 0..) |buf, i| try t.expectEqual(raws[i], buf);
    // Clearing both keeps the capacity and starts a fresh pass's set.
    bufs.clearRetainingCapacity();
    seen.clearRetainingCapacity();
    try t.expectEqual(@as(usize, 0), seen.count());
    trackExternalDedup(&bufs, &seen, raws[1]) catch @panic("test: out of memory");
    try t.expectEqual(@as(usize, 1), bufs.items.len);
    try t.expectEqual(raws[1], bufs.items[0]);
}

test "a wrapped mapping never shares a residency set with a buffer of the pool" {
    const dev = device() catch return error.SkipZigTest;
    const page = std.heap.pageSize();
    const mapped = std.c.mmap(null, page, .{ .READ = true, .WRITE = true }, .{ .TYPE = .PRIVATE, .ANONYMOUS = true }, -1, 0);
    try std.testing.expect(mapped != std.c.MAP_FAILED);
    defer _ = std.c.munmap(@alignCast(mapped), page);
    const scratch = try dev.alloc(page);
    defer scratch.release();
    const weight = try dev.wrap(@ptrCast(mapped), page);
    defer {
        weight.release();
        commitResident();
    }
    const later = try dev.alloc(page);
    defer later.release();
    try std.testing.expect(weight.set != scratch.set);
    try std.testing.expect(weight.set != later.set);
}

test "a buffer over mapped memory is the memory itself, and a kernel reads it" {
    const dev = device() catch return error.SkipZigTest;
    const page = std.heap.pageSize();
    const mapped = std.c.mmap(null, page, .{ .READ = true, .WRITE = true }, .{ .TYPE = .PRIVATE, .ANONYMOUS = true }, -1, 0);
    try std.testing.expect(mapped != std.c.MAP_FAILED);
    defer _ = std.c.munmap(@alignCast(mapped), page);
    const ptr: [*]u8 = @ptrCast(mapped);
    const values: []f32 = @alignCast(std.mem.bytesAsSlice(f32, ptr[0 .. 16 * 4]));
    for (values, 0..) |*v, k| v.* = @floatFromInt(k);
    const dst = try dev.alloc(16 * 4);
    defer dst.release();
    const before = residentSets().bytes;
    const src = try dev.wrap(ptr, 16 * 4);
    try std.testing.expectEqual(@intFromPtr(ptr), @intFromPtr(src.bytes().ptr));
    try std.testing.expectEqual(before + 16 * 4, residentSets().bytes);
    const state = try loadTestScale(dev);
    defer state.release();
    const pass = dev.begin();
    pass.pipeline(state);
    pass.buffer(src, 0, 0);
    pass.constant(@as(f32, 2), 1);
    pass.buffer(dst, 0, 2);
    pass.constant(@as(u32, 16), 3);
    pass.dispatch(.{ .x = 4 }, .{ .x = 4 });
    try pass.commit().wait();
    const got: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, dst.bytes()[0 .. 16 * 4]));
    for (got, 0..) |v, k| try std.testing.expectEqual(@as(f32, @floatFromInt(2 * k)), v);
    src.release();
    commitResident();
    try std.testing.expectEqual(before, residentSets().bytes);
}

test "a precompiled kernel dispatched from Zig reads one buffer and writes another" {
    const t = std.testing;
    const dev = device() catch return error.SkipZigTest;
    const state = try loadTestScale(dev);
    defer state.release();
    try t.expect(state.max_threads >= 64);

    const n = 1000;
    const x = try dev.alloc(n * 4);
    defer x.release();
    const out = try dev.alloc(n * 4);
    defer out.release();
    const xs: []f32 = @alignCast(std.mem.bytesAsSlice(f32, x.bytes()[0 .. n * 4]));
    for (xs, 0..) |*v, i| v.* = @floatFromInt(i);

    const pass = dev.begin();
    pass.pipeline(state);
    pass.buffer(x, 0, 0);
    pass.constant(@as(f32, 1.5), 1);
    pass.buffer(out, 0, 2);
    pass.constant(@as(u32, n), 3);
    pass.dispatch(.{ .x = (n + 3) / 4 }, .{ .x = 64 });
    try pass.commit().wait();

    const got: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, out.bytes()[0 .. n * 4]));
    for (got, 0..) |v, i| try t.expectEqual(@as(f32, @floatFromInt(i)) * 1.5, v);
}

test "a dispatch reads what the dispatch before it wrote" {
    const t = std.testing;
    const dev = device() catch return error.SkipZigTest;
    const state = try loadTestScale(dev);
    defer state.release();
    const n = 4096;
    const a = try dev.alloc(n * 4);
    defer a.release();
    const b = try dev.alloc(n * 4);
    defer b.release();
    const as: []f32 = @alignCast(std.mem.bytesAsSlice(f32, a.bytes()[0 .. n * 4]));
    for (as, 0..) |*v, i| v.* = @floatFromInt(i % 97);

    // a -> b, b -> a, a -> b in one command buffer: 2 * 3 * 5 times the start.
    const pass = dev.begin();
    pass.pipeline(state);
    for ([_]f32{ 2, 3, 5 }, 0..) |scale, step| {
        pass.buffer(if (step % 2 == 0) a else b, 0, 0);
        pass.constant(scale, 1);
        pass.buffer(if (step % 2 == 0) b else a, 0, 2);
        pass.constant(@as(u32, n), 3);
        pass.dispatch(.{ .x = (n + 3) / 4 }, .{ .x = 256 });
    }
    try pass.commit().wait();
    const got: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, b.bytes()[0 .. n * 4]));
    for (got, 0..) |v, i| try t.expectEqual(@as(f32, @floatFromInt(i % 97)) * 30, v);
}

test "a missing metallib function is an error that names the function" {
    const t = std.testing;
    const dev = device() catch return error.SkipZigTest;
    const lib = try loadTestLibrary(dev);
    try expectError(error.MetalCompile, dev.pipelineOf(lib, "no_such_function"));
    try t.expect(std.mem.indexOf(u8, lastError(), "no_such_function") != null);
}

test "a binary archive serializes compiled GPU pipelines and serves them with fail_on_miss" {
    const t = std.testing;
    const dev = device() catch return error.SkipZigTest;
    const lib = try loadTestLibrary(dev);
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(t.io, &dir_buf);
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const archive_path = try std.fmt.bufPrintSentinel(&path_buf, "{s}/archive.bin", .{dir_buf[0..dir_len]}, 0);

    const flags = [_]Flag{ .{ .index = 1, .value = true }, .{ .index = 2, .value = false }, .{ .index = 3, .value = false } };
    const writer = try dev.newBinaryArchive(null);
    defer writer.release();
    try dev.addComputeToArchive(writer, lib, "rms_loopedbfloat16", &.{}, &.{});
    try dev.addComputeToArchive(writer, lib, "rope_float32", &flags, &.{});
    try writer.serialize(archive_path);

    const reader = try dev.newBinaryArchive(archive_path);
    defer reader.release();
    const p1 = try dev.pipelineFromArchive(reader, lib, "rms_loopedbfloat16", &.{}, &.{}, true);
    defer p1.release();
    try t.expect(p1.max_threads > 0);
    const p2 = try dev.pipelineFromArchive(reader, lib, "rope_float32", &flags, &.{}, true);
    defer p2.release();
    try t.expect(p2.max_threads > 0);
    // A function not added to the archive fails when fail_on_miss is enforced.
    try expectError(error.MetalCompile, dev.pipelineFromArchive(reader, lib, "rms_loopedfloat16", &.{}, &.{}, true));
}

test "metal recorder snapshots dense and sparse bindings across slot replacement" {
    const t = std.testing;
    const a = std.heap.c_allocator;
    var r: Recorder = .{};
    defer r.cmds.deinit(a);
    defer r.binds.deinit(a);
    defer r.byte_recs.deinit(a);
    defer r.arena.deinit(a);

    for (0..4) |i| try r.trySetBuffer(null, 16 * i, i);
    r.record(.{ .x = 1 }, .{ .x = 1 }, false);
    try r.trySetBytes(&.{42}, 1);
    try r.trySetBuffer(null, 512, Recorder.slots - 1);
    r.record(.{ .x = 2 }, .{ .x = 1 }, true);

    try t.expectEqual([2]u32{ 0, 4 }, r.cmds.items[0].binds);
    try t.expectEqual([2]u32{ 4, 8 }, r.cmds.items[1].binds);
    try t.expectEqual([2]u32{ 0, 0 }, r.cmds.items[0].bytes);
    try t.expectEqual([2]u32{ 0, 1 }, r.cmds.items[1].bytes);
    for (r.binds.items, [_]u8{ 0, 1, 2, 3, 0, 2, 3, Recorder.slots - 1 }) |b, idx|
        try t.expectEqual(idx, b.index);
    try t.expectEqual(16, r.binds.items[1].offset);
    try t.expectEqual(1, r.byte_recs.items[0].index);
}

test "Recorder rejects buffer and bytes indices at or past max_buffer_slots without OOB or shift UB" {
    const t = std.testing;
    var r: Recorder = .{};
    defer r.arena.deinit(std.heap.c_allocator);

    const last = max_buffer_slots - 1;
    try r.trySetBuffer(null, 16, last);
    try t.expectEqual(@as(u32, 1) << @intCast(last), r.buf_set);
    try t.expectEqual(@as(u32, 0), r.bytes_set);
    try r.trySetBytes(&.{ 1, 2, 3, 4 }, last);
    try t.expectEqual(@as(u32, 0), r.buf_set);
    try t.expectEqual(@as(u32, 1) << @intCast(last), r.bytes_set);

    const arena_before = r.arena.items.len;
    for ([_]usize{ max_buffer_slots, 32, 64, 136 }) |bad| {
        try expectError(error.SlotOutOfRange, r.trySetBuffer(null, 0, bad));
        try expectError(error.SlotOutOfRange, r.trySetBytes(&.{ 9, 9 }, bad));
    }
    try t.expectEqual(arena_before, r.arena.items.len);
    try t.expectEqual(@as(u32, 0), r.buf_set);
    try t.expectEqual(@as(u32, 1) << @intCast(last), r.bytes_set);
}

test "shared event signals from a concurrent pass and gates a dependent pass without a host drain" {
    const t = std.testing;
    const dev = device() catch return error.SkipZigTest;
    const state = try loadTestScale(dev);
    defer state.release();
    const gpu_done = try dev.sharedEvent();
    defer gpu_done.release();
    const cpu_done = try dev.sharedEvent();
    defer cpu_done.release();

    const n = 64;
    const a = try dev.alloc(n * 4);
    defer a.release();
    const b = try dev.alloc(n * 4);
    defer b.release();
    const c = try dev.alloc(n * 4);
    defer c.release();
    const as: []f32 = @alignCast(std.mem.bytesAsSlice(f32, a.bytes()[0 .. n * 4]));
    for (as, 0..) |*v, i| v.* = @floatFromInt(i + 1);

    var rec: Recorder = .{};
    defer {
        rec.cmds.deinit(std.heap.c_allocator);
        rec.binds.deinit(std.heap.c_allocator);
        rec.byte_recs.deinit(std.heap.c_allocator);
        rec.arena.deinit(std.heap.c_allocator);
        rec.order.deinit(std.heap.c_allocator);
        rec.counts.deinit(std.heap.c_allocator);
    }

    var p1 = dev.beginConcurrent(&rec);
    p1.pipeline(state);
    p1.buffer(a, 0, 0);
    p1.constant(@as(f32, 3), 1);
    p1.buffer(b, 0, 2);
    p1.constant(@as(u32, n), 3);
    p1.dispatch(.{ .x = (n + 3) / 4 }, .{ .x = 16 });
    _ = p1.replay();
    const c1 = p1.commitSignal(.{ .ev = gpu_done, .val = 1 });

    var p2 = dev.beginConcurrent(&rec);
    p2.waitSharedEvent(cpu_done, 1);
    p2.pipeline(state);
    p2.buffer(b, 0, 0);
    p2.constant(@as(f32, 2), 1);
    p2.buffer(c, 0, 2);
    p2.constant(@as(u32, n), 3);
    p2.dispatch(.{ .x = (n + 3) / 4 }, .{ .x = 16 });
    _ = p2.replay();
    const c2 = p2.commit();

    try t.expect(gpu_done.waitUntilSignaledValue(1, 5000));
    const bs: []f32 = @alignCast(std.mem.bytesAsSlice(f32, b.bytes()[0 .. n * 4]));
    for (bs) |*v| v.* += 1.0;
    cpu_done.setSignaledValue(1);

    try c1.wait();
    try c2.wait();
    const cs: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, c.bytes()[0 .. n * 4]));
    for (cs, 0..) |v, i| try t.expectEqual((@as(f32, @floatFromInt(i + 1)) * 3.0 + 1.0) * 2.0, v);
}

test "Metal 4 external waitSharedEvent on already-signaled event preserves prior commit ordering without host drain" {
    const t = std.testing;
    const dev = device() catch return error.SkipZigTest;
    const state = try loadTestScale(dev);
    defer state.release();
    const ext_ev = try dev.sharedEvent();
    defer ext_ev.release();
    ext_ev.setSignaledValue(1);

    const n = 65536;
    const a = try dev.alloc(n * 4);
    defer a.release();
    const b = try dev.alloc(n * 4);
    defer b.release();
    const c = try dev.alloc(n * 4);
    defer c.release();
    const as: []f32 = @alignCast(std.mem.bytesAsSlice(f32, a.bytes()[0 .. n * 4]));
    for (as, 0..) |*v, i| v.* = @floatFromInt((i % 97) + 1);

    var rec: Recorder = .{};
    defer {
        rec.cmds.deinit(std.heap.c_allocator);
        rec.binds.deinit(std.heap.c_allocator);
        rec.byte_recs.deinit(std.heap.c_allocator);
        rec.arena.deinit(std.heap.c_allocator);
        rec.order.deinit(std.heap.c_allocator);
        rec.counts.deinit(std.heap.c_allocator);
    }

    for (0..32) |round| {
        const s_a: f32 = @floatFromInt(round + 2);
        const s_b: f32 = 3.0;

        // CB_a writes B (first zeroing B, then writing s_a * A) and commits with no host drain.
        const p_a = dev.begin();
        p_a.pipeline(state);
        p_a.buffer(a, 0, 0);
        p_a.constant(@as(f32, 0.0), 1);
        p_a.buffer(b, 0, 2);
        p_a.constant(@as(u32, n), 3);
        p_a.dispatch(.{ .x = (n + 3) / 4 }, .{ .x = 256 });
        p_a.buffer(a, 0, 0);
        p_a.constant(s_a, 1);
        p_a.buffer(b, 0, 2);
        p_a.constant(@as(u32, n), 3);
        p_a.dispatch(.{ .x = (n + 3) / 4 }, .{ .x = 256 });
        const c_a = p_a.commit();

        // CB_b carries an already-signaled waitSharedEvent(ext_ev, 1) and reads B -> C immediately.
        var p_b = dev.beginConcurrent(&rec);
        p_b.waitSharedEvent(ext_ev, 1);
        if (p_b.isMetal4()) {
            p_b.ensureEncoder();
            p_b.waitFence(.{ .raw = null });
        }
        p_b.pipeline(state);
        p_b.buffer(b, 0, 0);
        p_b.constant(s_b, 1);
        p_b.buffer(c, 0, 2);
        p_b.constant(@as(u32, n), 3);
        p_b.dispatch(.{ .x = (n + 3) / 4 }, .{ .x = 256 });
        _ = p_b.replay();
        const c_b = p_b.commit();

        try c_a.wait();
        try c_b.wait();
        const cs: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, c.bytes()[0 .. n * 4]));
        for (cs, 0..) |v, i| try t.expectEqual(@as(f32, @floatFromInt((i % 97) + 1)) * s_a * s_b, v);
    }
}

test "selector ABI gate: canonicalEncodingMatches strips frame offsets and parameter qualifiers and verifyObjcMethod refuses missing or mistyped selectors" {
    const t = std.testing;
    try t.expect(canonicalEncodingMatches("@32@0:8@16^@24", "@@:@^@"));
    try t.expect(canonicalEncodingMatches("Q16@0:8", "Q@:"));
    try t.expect(canonicalEncodingMatches("@48@0:8@16Q24r^@32o^@40", "@@:@Q^@^@"));
    try t.expect(canonicalEncodingMatches("v16@0:8", "v@:"));
    try t.expect(!canonicalEncodingMatches("Q16@0:8", "@@:"));
    try t.expect(!canonicalEncodingMatches("@24@0:8@16", "@@:@^@"));
    try t.expect(!canonicalEncodingMatches("", "@@:"));

    const pool = objc_autoreleasePoolPush();
    defer objc_autoreleasePoolPop(pool);
    const ns_str_cls = objc_getClass("NSString");
    try t.expect(verifyObjcMethod(ns_str_cls, sel("stringWithUTF8String:"), "@@:*", true));
    const s = send(id, ns_str_cls, "stringWithUTF8String:", .{@as([*:0]const u8, "hello")});
    try t.expect(verifyObjcMethod(s, sel("UTF8String"), "*@:", false));
    try t.expect(verifyObjcMethod(s, sel("length"), "Q@:", false));
    try t.expect(!verifyObjcMethod(s, sel("sushiNonExistentSelector999:"), "@@:", false));
    try t.expect(!verifyObjcMethod(s, sel("UTF8String"), "@@:@^@", false));
    try t.expect(!verifyObjcMethod(null, sel("UTF8String"), "*@:", false));
    if (rawDevice()) |raw| try Device.checkAbi(raw);
}

test "noteError unwraps NSUnderlyingError chains with [domain:code] and non-duplicate localizedFailureReason" {
    const t = std.testing;
    const pool = objc_autoreleasePoolPush();
    defer objc_autoreleasePoolPop(pool);

    const ns_str = objc_getClass("NSString");
    const ns_dict = objc_getClass("NSMutableDictionary");
    const ns_err = objc_getClass("NSError");
    const k_desc = send(id, ns_str, "stringWithUTF8String:", .{@as([*:0]const u8, "NSLocalizedDescription")});
    const k_reason = send(id, ns_str, "stringWithUTF8String:", .{@as([*:0]const u8, "NSLocalizedFailureReason")});
    const k_under = send(id, ns_str, "stringWithUTF8String:", .{@as([*:0]const u8, "NSUnderlyingError")});

    const d_root = send(id, ns_dict, "dictionary", .{});
    send(void, d_root, "setObject:forKey:", .{ send(id, ns_str, "stringWithUTF8String:", .{@as([*:0]const u8, "  metallib page fault\n")}), k_desc });
    send(void, d_root, "setObject:forKey:", .{ send(id, ns_str, "stringWithUTF8String:", .{@as([*:0]const u8, "corrupt header")}), k_reason });
    const e_root = send(id, ns_err, "errorWithDomain:code:userInfo:", .{
        send(id, ns_str, "stringWithUTF8String:", .{@as([*:0]const u8, "SushiTestRoot")}),
        @as(isize, -42),
        d_root,
    });

    const d_mid = send(id, ns_dict, "dictionary", .{});
    const mid_msg = send(id, ns_str, "stringWithUTF8String:", .{@as([*:0]const u8, "archive load failed")});
    send(void, d_mid, "setObject:forKey:", .{ mid_msg, k_desc });
    send(void, d_mid, "setObject:forKey:", .{ mid_msg, k_reason });
    send(void, d_mid, "setObject:forKey:", .{ e_root, k_under });
    const e_mid = send(id, ns_err, "errorWithDomain:code:userInfo:", .{
        send(id, ns_str, "stringWithUTF8String:", .{@as([*:0]const u8, "SushiTestMid")}),
        @as(isize, 7),
        d_mid,
    });

    const d_top = send(id, ns_dict, "dictionary", .{});
    send(void, d_top, "setObject:forKey:", .{ send(id, ns_str, "stringWithUTF8String:", .{@as([*:0]const u8, "pipeline compile failed")}), k_desc });
    send(void, d_top, "setObject:forKey:", .{ e_mid, k_under });
    const e_top = send(id, ns_err, "errorWithDomain:code:userInfo:", .{
        send(id, ns_str, "stringWithUTF8String:", .{@as([*:0]const u8, "SushiTestTop")}),
        @as(isize, 1),
        d_top,
    });

    noteError(e_top, "fallback");
    try t.expectEqualStrings(
        "pipeline compile failed [SushiTestTop:1] <- archive load failed [SushiTestMid:7] <- metallib page fault (corrupt header) [SushiTestRoot:-42]",
        lastError(),
    );

    noteError(null, "plain fallback");
    try t.expectEqualStrings("plain fallback", lastError());
}

test "Metal 4 env parser and struct-preserving canonicalEncodingMatches" {
    const t = std.testing;
    try t.expectEqual(Metal4Env.auto, parseMetal4Env(null));
    try t.expectEqual(Metal4Env.auto, parseMetal4Env(""));
    try t.expectEqual(Metal4Env.auto, parseMetal4Env("auto"));
    try t.expectEqual(Metal4Env.auto, parseMetal4Env("AUTO"));
    try t.expectEqual(Metal4Env.force_off, parseMetal4Env("0"));
    try t.expectEqual(Metal4Env.force_off, parseMetal4Env("off"));
    try t.expectEqual(Metal4Env.force_off, parseMetal4Env("FALSE"));
    try t.expectEqual(Metal4Env.force_off, parseMetal4Env("no"));
    try t.expectEqual(Metal4Env.force_on, parseMetal4Env("1"));
    try t.expectEqual(Metal4Env.force_on, parseMetal4Env("on"));
    try t.expectEqual(Metal4Env.force_on, parseMetal4Env("TRUE"));
    try t.expectEqual(Metal4Env.force_on, parseMetal4Env("yes"));
    try t.expectEqual(Metal4Env.auto, parseMetal4Env("invalid"));

    // Qualifiers/digits outside structs are stripped; struct tag letters inside {...} (like _NSRange) are preserved.
    try t.expect(canonicalEncodingMatches("v44@0:8@16{_NSRange=QQ}24C40", "v@:@{_NSRange=QQ}C"));
    try t.expect(canonicalEncodingMatches("v64@0:8{?=QQQ}16{?=QQQ}40", "v@:{?=QQQ}{?=QQQ}"));
    try t.expect(canonicalEncodingMatches("v32@0:8r^@16Q24", "v@:^@Q"));
    try t.expect(canonicalEncodingMatches("v40@0:8r^@16Q24@32", "v@:^@Q@"));
}

test "Metal backend honors SUSHI_METAL4, runs multi-commit timing feedback without commit #2 hang, and grows staging buffers" {
    const t = std.testing;
    const dev = device() catch return error.SkipZigTest;
    const env_mode = parseMetal4Env(std.c.getenv("SUSHI_METAL4"));
    const hw_metal4 = verifyObjcMethod(dev.raw, sel("supportsFamily:"), "B@:q", false) and
        send(u8, dev.raw, "supportsFamily:", .{mtl_gpu_family_metal4}) != 0;

    if (env_mode == .force_off) {
        try t.expect(!dev.metal4Active());
        try t.expect(dev.has_unretained);
    } else if (hw_metal4) {
        try t.expect(dev.metal4Active());
    }

    // Isolated probe + teardown + stall-watermark & async-error propagation test
    // (runs even when singleton uses SUSHI_METAL4=0).
    if (hw_metal4) {
        const isolated = probeMetal4(dev.raw) orelse return error.MetalUnavailable;
        defer isolated.deinit();
        try t.expect(!isolated.isStalled(1));
        isolated.noteStalled(5);
        try t.expect(!isolated.isStalled(4));
        try t.expect(isolated.isStalled(5));
        try t.expect(isolated.isStalled(99));
        isolated.noteStalled(3);
        try t.expect(isolated.isStalled(3));
        // A signal alone must never hide a stall from recovery.
        isolated.done_event.setSignaledValue(5);
        try t.expect(isolated.isStalled(99));
        try t.expectEqual(@as(u64, 3), isolated.stalled_val.load(.acquire));

        // Per-commit `fb_ring` isolation, ring wraparound, and >32 concurrent fault records.
        try t.expect(!isolated.feedbackHadError(1));
        isolated.recordErrorSlice(2, "simulated MTL4 page fault");
        isolated.noteFeedbackDone(2, true);
        isolated.noteFeedbackDone(4, true);
        // Recording an error on ev_val=2 must NOT poison ev_val=1 or ev_val=3.
        try t.expect(!isolated.feedbackHadError(1));
        try t.expect(isolated.feedbackHadError(2));
        try t.expect(!isolated.feedbackHadError(3));
        try t.expect(isolated.feedbackHadError(4));
        try t.expect(!isolated.feedbackHadError(5));
        // Ring wraparound: a later healthy commit at `ev_val = 2 + fb_ring_len` overwrites slot 2 cleanly.
        const wrapped_ev = 2 + M4State.fb_ring_len;
        isolated.noteFeedbackDone(wrapped_ev, false);
        try t.expect(!isolated.feedbackHadError(wrapped_ev));

        // >32 concurrent fault records (64 interleaved faulty/healthy commits): zero overflow, exact attribution.
        for (100..164) |ev| {
            const is_err = (ev % 2) == 0;
            isolated.noteFeedbackDone(ev, is_err);
        }
        for (100..164) |ev| {
            try t.expectEqual((ev % 2) == 0, isolated.feedbackHadError(ev));
        }

        // Verify idempotent fb_state error latching, F5 hasTiming() == false on timed-out profiled slots,
        // and out-of-order `c2.release()` never clobbering `c1.failed()`.
        var fake_box: FeedbackBox = .{ .state = isolated };
        var fake_slot: M4Slot = .{
            .allocator = null,
            .cmd = null,
            .arg_table = null,
            .param_buf = null,
            .param_ptr = undefined,
            .param_addr = 0,
            .param_cap = 0,
            .ev_val = 7,
            .timed_out = false,
            .fb_state = .{ .armed = &fake_box },
            .state = isolated,
        };
        const fake_cmd: Committed = .{ .cmd = null, .m4 = &fake_slot };
        try t.expect(fake_cmd.hasTiming());
        fake_slot.timed_out = true;
        try t.expect(!fake_cmd.hasTiming());
        try t.expect(fake_cmd.failed());
        try t.expect(fake_cmd.failed()); // non-destructive / idempotent
        fake_slot.timed_out = false;
        fake_slot.fb_state = .err_fb;
        fake_slot.ev_val = 9;
        isolated.done_event.setSignaledValue(10);
        isolated.recordErrorSlice(9, "discardOpenPass error survives to waitUpto");
        isolated.noteFeedbackDone(9, true);
        isolated.noteFeedbackDone(10, false);
        // Simulate releasing a newer commit `c2` (ev=10) before checking `c1` (ev=9): `c1`'s error stays intact.
        const c2_slot = isolated.acquireSlot();
        send(void, c2_slot.cmd, "endCommandBuffer", .{});
        c2_slot.ev_val = 10;
        c2_slot.fb_state = .err_fb;
        const c2_cmd: Committed = .{ .cmd = c2_slot.cmd, .m4 = c2_slot };
        c2_cmd.release();
        try t.expect(fake_cmd.failed()); // simulates discardOpenPass check
        try t.expect(fake_cmd.failed()); // simulates subsequent waitUpto check
        try t.expectEqualStrings("discardOpenPass error survives to waitUpto", lastError());

        // Out-of-order feedback completion: ev=13 completes healthy BEFORE ev=12 completes with fault.
        // `waitFeedback(12)` MUST still wait for ev=12 (never bypassed by ev=13) and observe ev=12's fault.
        isolated.noteFeedbackDone(13, false);
        const Waker = struct {
            st: *M4State,
            fn run(self: @This()) void {
                var req: std.c.timespec = .{ .sec = 0, .nsec = 200 * std.time.ns_per_us };
                _ = std.c.nanosleep(&req, null);
                self.st.recordErrorSlice(12, "out-of-order async feedback fault");
                self.st.noteFeedbackDone(12, true);
            }
        };
        const w_thr = try std.Thread.spawn(.{}, Waker.run, .{Waker{ .st = isolated }});
        const entry12 = isolated.waitFeedback(12, 2 * std.time.ns_per_s);
        w_thr.join();
        try t.expectEqual(@as(u64, (12 << 1) | 1), entry12);
        fake_slot.fb_state = .err_fb;
        fake_slot.ev_val = 12;
        isolated.done_event.setSignaledValue(13);
        try t.expect(fake_cmd.failed());
        try t.expectEqualStrings("out-of-order async feedback fault", lastError());
    }

    // Exercise touchSync on the active backend (Metal 3 unretained blit or Metal 4 compute fillBuffer).
    const before_touches = touchesCount();
    dev.touchSync();
    try t.expectEqual(before_touches + 1, touchesCount());

    const state = try loadTestScale(dev);
    defer state.release();

    const n = 256;
    const a = try dev.alloc(n * 4);
    defer a.release();
    const b = try dev.alloc(n * 4);
    defer b.release();
    const as: []f32 = @alignCast(std.mem.bytesAsSlice(f32, a.bytes()[0 .. n * 4]));
    for (as, 0..) |*v, i| v.* = @floatFromInt(i + 1);

    var rec: Recorder = .{};
    defer {
        rec.cmds.deinit(std.heap.c_allocator);
        rec.binds.deinit(std.heap.c_allocator);
        rec.byte_recs.deinit(std.heap.c_allocator);
        rec.arena.deinit(std.heap.c_allocator);
        rec.order.deinit(std.heap.c_allocator);
        rec.counts.deinit(std.heap.c_allocator);
    }

    // Verify 4 consecutive profiled commits all deliver hardware GPU timestamps (proving fresh MTL4CommitOptions
    // per commit avoids the macOS 27.2 commit #2 feedback drop).
    for (0..4) |rep| {
        var p = dev.beginConcurrent(&rec);
        p.pipeline(state);
        p.buffer(a, 0, 0);
        p.constant(@as(f32, @floatFromInt(rep + 2)), 1);
        p.buffer(b, 0, 2);
        p.constant(@as(u32, n), 3);
        rec.next_level = 0;
        p.dispatch(.{ .x = n / 4 }, .{ .x = 64 });
        _ = p.replay();
        const c = p.commitWithTiming(true);
        try t.expect(c.hasTiming());
        c.waitDone();
        try t.expect(!c.failed());
        // On Metal 4, `c.failed()` synchronizes `FeedbackBox` via condvar so `gpuSpan()` is already ready
        // without sleep-polling; on Metal 3, poll briefly if Metal populates GPU timestamps lazily.
        var span = c.gpuSpan();
        if (dev.metal4Active()) {
            try t.expect(span[0] > 0 and span[1] >= span[0]);
        } else {
            const nap: std.c.timespec = .{ .sec = 0, .nsec = 50 * std.time.ns_per_us };
            var tries: usize = 0;
            while ((span[0] <= 0 or span[1] < span[0]) and tries < 2000) : (tries += 1) {
                _ = std.c.nanosleep(&nap, null);
                span = c.gpuSpan();
            }
            try t.expect(span[0] > 0 and span[1] >= span[0]);
        }
        c.release();
        const bs: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, b.bytes()[0 .. n * 4]));
        for (bs, 0..) |v, i| try t.expectEqual(@as(f32, @floatFromInt((i + 1) * (rep + 2))), v);
    }

    // Exercise Metal 4 parameter staging buffer growth past m4_param_init_cap (64 KiB) in a single recorded pass:
    // 2500 dispatches x 2 constants x 16B aligned = 80 KiB > 64 KiB.
    {
        for (as, 0..) |*v, i| v.* = @floatFromInt((i % 13) + 1);
        var p = dev.beginConcurrent(&rec);
        p.pipeline(state);
        const iters: usize = 2500;
        for (0..iters) |k| {
            rec.next_level = @intCast(k);
            p.buffer(a, 0, 0);
            p.constant(@as(f32, 1.0), 1);
            p.buffer(b, 0, 2);
            p.constant(@as(u32, n), 3);
            p.dispatch(.{ .x = n / 4 }, .{ .x = 64 });
        }
        const barriers = p.replay();
        try t.expectEqual(@as(u64, iters - 1), barriers);
        try p.commit().wait();
        const bs: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, b.bytes()[0 .. n * 4]));
        for (bs, 0..) |v, i| try t.expectEqual(@as(f32, @floatFromInt((i % 13) + 1)), v);
    }
}

test "metal: ReplaySels pre-registered non-null in Device.open and matches sel()" {
    const t = std.testing;
    _ = try device();
    try t.expect(replay_sels_ready);
    try t.expectEqual(sel("memoryBarrierWithScope:").?, replay_sels.memory_barrier);
    try t.expectEqual(sel("setComputePipelineState:").?, replay_sels.set_pipeline);
    try t.expectEqual(sel("setBufferOffset:atIndex:").?, replay_sels.set_buffer_offset);
    try t.expectEqual(sel("setBuffer:offset:atIndex:").?, replay_sels.set_buffer);
    try t.expectEqual(sel("setBytes:length:atIndex:").?, replay_sels.set_bytes);
    try t.expectEqual(sel("dispatchThreadgroups:threadsPerThreadgroup:").?, replay_sels.dispatch_groups);
    try t.expectEqual(sel("dispatchThreads:threadsPerThreadgroup:").?, replay_sels.dispatch_threads);
    try t.expectEqual(sel("barrierAfterEncoderStages:beforeEncoderStages:visibilityOptions:").?, replay_sels.m4_barrier_encoder);
    try t.expectEqual(sel("gpuAddress").?, replay_sels.gpu_address);
    try t.expectEqual(sel("setAddress:atIndex:").?, replay_sels.m4_set_address);
}

test "metal: Metal 4 MTL4CounterHeap emits per-dispatch timestamps with live function constants" {
    const t = std.testing;
    const dev = try device();
    if (!dev.metal4Active()) return;
    const m4 = dev.m4.?;
    try t.expect(m4.counter_heap_ok);

    var tmp_dir = t.tmpDir(.{});
    defer tmp_dir.cleanup();
    var path_buf: [512]u8 = undefined;
    const io = std.Io.Threaded.global_single_threaded.io();
    const dir_path = try tmp_dir.dir.realPathFileAlloc(io, ".", t.allocator);
    defer t.allocator.free(dir_path);
    const slice = try std.fmt.bufPrint(path_buf[0 .. path_buf.len - 1], "{s}/m4_dispatch.jsonl", .{dir_path});
    path_buf[slice.len] = 0;
    const full: [*:0]const u8 = path_buf[0..slice.len :0];

    try timeline.openPathForTest(full);
    timeline.setDispatchForTest(1); // precise
    defer timeline.closeForTest();

    const pso = try loadTestScale(dev);
    defer pso.release();

    const n: usize = 4096;
    const a = try dev.alloc(n * 4);
    defer a.release();
    const b = try dev.alloc(n * 4);
    defer b.release();
    const as: []f32 = @alignCast(std.mem.bytesAsSlice(f32, a.bytes()[0 .. n * 4]));
    for (as, 0..) |*v, i| v.* = @floatFromInt((i % 17) + 1);

    var p = dev.begin();
    p.pipeline(pso);
    p.buffer(a, 0, 0);
    p.constant(@as(f32, 3.0), 1);
    p.buffer(b, 0, 2);
    p.constant(@as(u32, n), 3);
    const dispatch_count = m4_counter_heap_chunk / 2 + 1;
    for (0..dispatch_count) |_| p.dispatch(.{ .x = n / 4 }, .{ .x = 64 });
    const c = p.commitWithTiming(true);
    c.waitDone();
    try t.expect(!c.failed());
    const span = c.gpuSpan();
    try t.expect(span[0] > 0 and span[1] >= span[0]);
    c.emitDispatchTimeline(span, 2);
    c.release();
    timeline.flush();

    const bs: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, b.bytes()[0 .. n * 4]));
    for (bs, 0..) |v, i| try t.expectEqual(@as(f32, @floatFromInt(((i % 17) + 1) * 3)), v);

    const data = try tmp_dir.dir.readFileAlloc(io, "m4_dispatch.jsonl", t.allocator, .limited(64 * 1024));
    defer t.allocator.free(data);
    try t.expectEqual(@as(u64, 0), timeline.droppedCount());
    try t.expect(std.mem.indexOf(u8, data, "\"event\":\"gpu.pso_def\"") != null);
    try t.expectEqual(dispatch_count, std.mem.count(u8, data, "\"event\":\"gpu.dispatch\""));
    try t.expect(std.mem.indexOf(u8, data, test_scale_fn) != null);
    try t.expect(std.mem.indexOf(u8, data, "\"phase\":2") != null);
    try t.expect(std.mem.indexOf(u8, data, "\"fc_flags\":{") != null);
    try t.expect(std.mem.indexOf(u8, data, "\"fc_ints\":{\"0\":") != null);
    try t.expect(std.mem.indexOf(u8, data, "\"dag_level\":0") != null);
    try t.expect(std.mem.indexOf(u8, data, "\"granularity\":1") != null);

    // Verify gpu.pso_def + gpu.dispatch link cleanly via pso_id and calibrated ts_ns aligns with CLOCK_UPTIME_RAW!
    var pso_def_id: ?i64 = null;
    var disp_pso_id: ?i64 = null;
    var disp_dur_ns: i64 = 0;
    var disp_ts_ns: i64 = 0;
    var it = std.mem.tokenizeScalar(u8, data, '\n');
    while (it.next()) |line| {
        const parsed = try std.json.parseFromSlice(std.json.Value, t.allocator, line, .{});
        defer parsed.deinit();
        const ev = parsed.value.object.get("event").?.string;
        const meta = parsed.value.object.get("meta").?.object;
        if (std.mem.eql(u8, ev, "gpu.pso_def")) {
            pso_def_id = meta.get("pso_id").?.integer;
            try t.expect(meta.get("pso_max_threads").?.integer > 0);
        } else if (std.mem.eql(u8, ev, "gpu.dispatch")) {
            disp_pso_id = meta.get("pso_id").?.integer;
            disp_dur_ns = parsed.value.object.get("dur_ns").?.integer;
            disp_ts_ns = parsed.value.object.get("ts_ns").?.integer;
        }
    }
    try t.expect(pso_def_id != null and disp_pso_id != null);
    try t.expectEqual(pso_def_id.?, disp_pso_id.?);
    try t.expect(disp_dur_ns > 0);
    // Calibrated timestamp must be within 100ms of span[0]..span[1] (proving CLOCK_UPTIME_RAW alignment!)
    const span0_ns: i64 = @intFromFloat(span[0] * 1e9);
    const diff_abs: i64 = @intCast(@abs(disp_ts_ns - span0_ns));
    try t.expect(diff_abs < 100 * std.time.ns_per_ms);
}

test "Metal 4 feedback without an event recovers the queue and quarantines late blocks" {
    const t = std.testing;
    const live = device() catch return error.SkipZigTest;
    const old = probeMetal4(live.raw) orelse return error.SkipZigTest;
    var dev: Device = .{ .raw = live.raw, .queue = null, .m4 = old };
    dev.attachSets();
    defer {
        gpu_unhealthy.store(false, .release);
        if (dev.m4) |state| state.deinit();
        if (dev.queue) |q| send(void, q, "release", .{});
        reapRetired();
    }
    const slot = old.acquireSlot();
    send(void, slot.cmd, "endCommandBuffer", .{});
    old.ev_val = 1;
    slot.ev_val = 1;
    slot.fb_state = .err_fb;
    const fault = "Insufficient Memory [IOGPU:8]";
    old.recordErrorSlice(1, fault);
    old.recordErrorSlice(2, "cancelled");
    old.noteFeedbackDone(1, true);
    const cmd: Committed = .{ .cmd = slot.cmd, .m4 = slot };
    const start = timeline.nowNs();
    cmd.waitDone();
    try t.expect(timeline.nowNs() - start < 2 * std.time.ns_per_s);
    try t.expect(cmd.failed());
    try t.expectEqualStrings(fault, lastError());
    try t.expect(old.isStalled(1));
    try t.expect(!dev.touchInner(true, 1));
    try t.expectEqual(@as(u64, 1), old.ev_val);
    cmd.release();

    // Model a retained ObjC block whose dispose arrives after the canary.
    var block: ErrorFeedbackBlock = .{
        .isa = @ptrCast(&_NSConcreteStackBlock),
        .flags = block_has_copy_dispose | block_has_signature,
        .invoke = &errorBlockInvoke,
        .descriptor = &error_block_descriptor,
        .state = old,
        .ev_val = 1,
    };
    var copy: ErrorFeedbackBlock = undefined;
    errorBlockCopy(&copy, &block);
    try t.expect(dev.recoverAfterStall());
    try t.expect(dev.m4 != null and dev.m4.? != old);
    try t.expect(dev.m4.?.done_event.raw != old.done_event.raw);
    try t.expectEqual(@as(usize, 0), dev.m4.?.all_slots.items.len);
    try t.expectEqual(@as(u32, 1), old.in_flight_fb.load(.acquire));
    try t.expect(retired_states == old);
    try t.expectEqualStrings(fault, lastError());
    errorBlockDispose(&copy);
    reapRetired();
    try t.expect(retired_states != old);
    try dev.begin().commit().wait();
    try t.expectEqual(@as(usize, 1), dev.m4.?.all_slots.items.len);
    try t.expect(dev.m4.?.free_slots != null);

    // A timed commit whose NSError arrives without a signal takes the same
    // fast path. Force the replacement probe to fail, then run a real M3 blit.
    const state = dev.m4.?;
    const timed = state.acquireSlot();
    send(void, timed.cmd, "endCommandBuffer", .{});
    state.ev_val += 1;
    timed.ev_val = state.ev_val;
    const box = try std.heap.c_allocator.create(FeedbackBox);
    box.* = .{ .state = state, .ev_val = timed.ev_val };
    timed.fb_state = .{ .armed = box };
    const pool = objc_autoreleasePoolPush();
    defer objc_autoreleasePoolPop(pool);
    const domain = send(id, objc_getClass("NSString"), "stringWithUTF8String:", .{@as([*:0]const u8, "MTLCommandBufferErrorDomain")});
    box.recordError(send(id, objc_getClass("NSError"), "errorWithDomain:code:userInfo:", .{ domain, @as(isize, 8), @as(id, null) }));
    box.signalReady();
    setError("");
    const timed_cmd: Committed = .{ .cmd = timed.cmd, .m4 = timed };
    timed_cmd.waitDone();
    try t.expect(timed_cmd.failed());
    try t.expect(std.mem.indexOf(u8, lastError(), "out of memory") != null);
    try t.expect(std.mem.indexOf(u8, lastError(), "[MTLCommandBufferErrorDomain:8]") != null);
    timed_cmd.release();
    const domain4 = send(id, objc_getClass("NSString"), "stringWithUTF8String:", .{@as([*:0]const u8, "MTL4CommandQueueErrorDomain")});
    noteError(send(id, objc_getClass("NSError"), "errorWithDomain:code:userInfo:", .{ domain4, @as(isize, 3), @as(id, null) }), "queue error");
    try t.expect(std.mem.indexOf(u8, lastError(), "out of memory") != null);
    try t.expect(std.mem.indexOf(u8, lastError(), "[MTL4CommandQueueErrorDomain:3]") != null);
    try t.expect(dev.recoverWithCanary(struct {
        fn onlyM3(candidate: *const Device) bool {
            return candidate.m4 == null and candidate.canary();
        }
    }.onlyM3));
    try t.expect(dev.m4 == null and dev.queue != null);
    try t.expect(dev.has_unretained);
    try dev.begin().commit().wait();
}

test "Metal 4 failed canaries latch unhealthy and refuse new passes" {
    const t = std.testing;
    const live = device() catch return error.SkipZigTest;
    const old = probeMetal4(live.raw) orelse return error.SkipZigTest;
    var dev: Device = .{ .raw = live.raw, .queue = null, .m4 = old };
    dev.attachSets();
    defer {
        gpu_unhealthy.store(false, .release);
        if (dev.m4) |state| state.deinit();
        if (dev.queue) |q| send(void, q, "release", .{});
        reapRetired();
    }
    if (live.m4) |active| {
        const previous = active.stalled_val.swap(1, .acq_rel);
        defer active.stalled_val.store(previous, .release);
        try t.expectEqualStrings("metal_queue_stalled", healthFault().?);
    }
    // A late signal clears a transient timeout without changing generations.
    old.ev_val = 1;
    try t.expect(!old.waitEvent(1, null, 0));
    old.done_event.setSignaledValue(1);
    try t.expect(dev.recoverAfterStall());
    try t.expect(dev.m4 == old and old.stalled_val.load(.acquire) == 0);
    const next = old.lastSubmitted() + 1;
    old.ev_val = next;
    try t.expect(!old.waitEvent(next, null, 0));
    const Probes = struct {
        var pending: ?*M4State = null;
        fn fail(candidate: *const Device) bool {
            if (candidate.m4) |fresh| {
                // Simulate a canary whose signal and feedback are both outstanding.
                fresh.ev_val = 1;
                fresh.touch_ev_val = 1;
                fresh.noteStalled(1);
                pending = fresh;
            }
            return false;
        }
    };
    defer if (Probes.pending) |fresh| {
        fresh.done_event.setSignaledValue(1);
        Probes.pending = null;
        reapRetired();
    };
    try t.expect(!dev.recoverWithCanary(Probes.fail));
    const pending = Probes.pending orelse return error.MissingCanary;
    var retired = retired_states;
    while (retired) |state| : (retired = state.next_retired) {
        if (state == pending) break;
    }
    try t.expect(retired == pending);
    try t.expect(dev.m4 == null and dev.queue == null and !dev.has_unretained);
    try t.expectEqualStrings("metal_queue_stalled", healthFault().?);
    const refused = dev.begin().commit();
    try t.expect(!refused.hasTiming());
    try expectError(error.MetalCommand, refused.wait());
}

test "Metal 4 partial progress keeps a later slot quarantined through replacement" {
    const t = std.testing;
    const live = device() catch return error.SkipZigTest;
    const old = probeMetal4(live.raw) orelse return error.SkipZigTest;
    var dev: Device = .{ .raw = live.raw, .queue = null, .m4 = old };
    dev.attachSets();
    defer {
        gpu_unhealthy.store(false, .release);
        if (dev.m4) |state| state.deinit();
        if (dev.queue) |q| send(void, q, "release", .{});
    }
    for (1..3) |ev| {
        const slot = old.acquireSlot();
        send(void, slot.cmd, "endCommandBuffer", .{});
        old.ev_val = ev;
        slot.ev_val = ev;
        slot.timed_out = true;
        old.noteStalled(ev);
        old.recycleSlot(slot);
    }
    old.done_event.setSignaledValue(1);
    defer {
        old.done_event.setSignaledValue(2);
        reapRetired();
    }
    try t.expect(dev.recoverAfterStall());
    try t.expect(dev.m4 != old);
    try t.expectEqual(@as(u64, 1), old.stalled_val.load(.acquire));
    try t.expectEqual(@as(u64, 2), old.quarantined.?.ev_val);
    try t.expect(!old.canDestroy());
}

/// Isolate destructive scheduler recovery tests from the process queue.
pub const TestQueues = if (build_options.test_seams) struct {
    saved: Device,

    pub fn installRaw(out: *TestQueues) u8 {
        const res = install() catch |err| return switch (err) {
            error.SkipZigTest => 1,
            else => 2,
        };
        out.* = res;
        return 0;
    }

    pub fn restoreRaw(self: *const TestQueues) void {
        self.*.restore();
    }

    pub fn install() !TestQueues {
        if (comptime split.call_cooler_extern) {
            const uc = @import("unit_call.zig");
            const Fn = @TypeOf(installRaw);
            var out: TestQueues = undefined;
            return switch (uc.callTyped("sushi_cooler_test_metal_queues_install_" ++ uc.abiSigHex(Fn), Fn, .{&out})) {
                0 => out,
                1 => error.SkipZigTest,
                else => error.MetalUnavailable,
            };
        }
        const live = try device();
        if (!live.metal4Active()) return error.SkipZigTest;
        const state = probeMetal4(live.raw) orelse return error.SkipZigTest;
        const saved = shared;
        shared = .{ .raw = saved.raw, .queue = null, .m4 = state };
        shared.attachSets();
        return .{ .saved = saved };
    }

    pub fn restore(self: TestQueues) void {
        if (comptime split.call_cooler_extern) {
            const uc = @import("unit_call.zig");
            const Fn = @TypeOf(restoreRaw);
            return uc.callTyped("sushi_cooler_test_metal_queues_restore_" ++ uc.abiSigHex(Fn), Fn, .{&self});
        }
        const used = shared;
        shared = self.saved;
        unhealthy(false);
        if (used.m4) |state| state.deinit();
        if (used.queue) |queue| send(void, queue, "release", .{});
    }

    pub fn unhealthy(value: bool) void {
        if (comptime split.call_cooler_extern) {
            const uc = @import("unit_call.zig");
            const Fn = @TypeOf(unhealthy);
            return uc.callTyped("sushi_cooler_test_metal_queues_unhealthy_" ++ uc.abiSigHex(Fn), Fn, .{value});
        }
        gpu_unhealthy.store(value, .release);
    }

    pub fn stall() void {
        if (comptime split.call_cooler_extern) {
            const uc = @import("unit_call.zig");
            const Fn = @TypeOf(stall);
            return uc.callTyped("sushi_cooler_test_metal_queues_stall_" ++ uc.abiSigHex(Fn), Fn, .{});
        }
        const state = shared.m4.?;
        state.noteStalled(@max(state.lastSubmitted(), 1));
    }

    pub fn fallback() !void {
        stall();
        try std.testing.expect(shared.recoverWithCanary(struct {
            fn onlyM3(candidate: *const Device) bool {
                return candidate.m4 == null and candidate.canary();
            }
        }.onlyM3));
        try std.testing.expect(!shared.metal4Active());
    }
} else void;

test "Metal 4 idle and synchronous touches recover without hiding feedback errors" {
    const t = std.testing;
    const queues = try TestQueues.install();
    defer queues.restore();
    const old = shared.m4.?;
    // A late signal does not override a failed asynchronous touch.
    old.ev_val = 1;
    old.touch_ev_val = 1;
    old.noteFeedbackDone(1, true);
    old.done_event.setSignaledValue(1);
    const before = touchesCount();
    shared.touch();
    try t.expect(shared.m4 != old and shared.m4 != null);
    try t.expectEqual(before + 1, touchesCount());
    try t.expect(healthFault() == null);

    // A signaled timeout with successful feedback needs a probe on the same queue.
    const recovered = shared.m4.?;
    TestQueues.stall();
    try t.expect(healthFault() != null);
    shared.touchSync();
    try t.expect(shared.m4 == recovered);
    try t.expectEqual(before + 2, touchesCount());
    try t.expect(healthFault() == null);
}

test "Device.compileSource compiles safe-math MSL and executes on secondary Queue" {
    const t = std.testing;
    const dev = device() catch return error.SkipZigTest;
    const src: [:0]const u8 =
        \\#include <metal_stdlib>
        \\using namespace metal;
        \\kernel void add_const(
        \\    device const float* inp [[buffer(0)]],
        \\    device float* out [[buffer(1)]],
        \\    constant float& bias [[buffer(2)]],
        \\    uint gid [[thread_position_in_grid]]) {
        \\    out[gid] = inp[gid] + bias;
        \\}
    ;
    const lib = try dev.compileSource(src, true);
    defer lib.release();
    const pipe = try dev.pipelineOf(lib, "add_const");
    defer pipe.release();
    try t.expect(pipe.max_threads >= 64);

    var q = try dev.newQueue();
    defer q.deinit();

    const n: usize = 64;
    const in_buf = try dev.alloc(n * @sizeOf(f32));
    defer in_buf.release();
    const out_buf = try dev.alloc(n * @sizeOf(f32));
    defer out_buf.release();
    const in_f32: []f32 = @alignCast(std.mem.bytesAsSlice(f32, in_buf.bytes()));
    for (in_f32, 0..) |*v, i| v.* = @floatFromInt(i);

    const bias: f32 = 3.5;
    const pass = q.begin();
    pass.pipeline(pipe);
    pass.buffer(in_buf, 0, 0);
    pass.buffer(out_buf, 0, 1);
    pass.constant(bias, 2);
    pass.dispatch(.{ .x = n }, .{ .x = n });
    try pass.commit().wait();

    const out_f32: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, out_buf.bytes()));
    for (out_f32, 0..) |v, i| {
        try t.expectEqual(@as(f32, @floatFromInt(i)) + bias, v);
    }
}

test "metal: MTL4CounterHeap shares capacity across live slots and resets on reuse" {
    const t = std.testing;
    const dev = try device();
    const state = dev.m4 orelse return;
    var slots: [40]*M4Slot = undefined;
    var live: usize = 0;
    defer for (slots[0..live]) |slot| state.recycleSlot(slot);
    for (&slots) |*entry| {
        const slot = state.acquireSlot();
        send(void, slot.cmd, "endCommandBuffer", .{});
        entry.* = slot;
        live += 1;
        try t.expect(slot.ensureCounterHeapChunk(0) != null);
    }
    const last = slots[live - 1];
    const first = slots[0].counter_chunks.items[0];
    const tail = last.counter_chunks.items[0];
    try t.expectEqual(first.heap, tail.heap);
    try t.expect(first.offset() + m4_counter_heap_chunk <= tail.offset());
    try t.expectEqual(0, m4_counter_heap_chunk % 2);
    try t.expectEqual(4096, m4_heap_size);
    last.timing = .{ .active = .{ .gran = 0, .next = 2, .dropped = 1 } };
    state.recycleSlot(last);
    live -= 1;
    const reused = state.acquireSlot();
    send(void, reused.cmd, "endCommandBuffer", .{});
    defer state.recycleSlot(reused);
    try t.expectEqual(last, reused);
    try t.expectEqual(0, reused.counter_chunks.items.len);
    try t.expectEqual(tail, reused.ensureCounterHeapChunk(0).?);
    try t.expectEqual(@as(u32, 0), reused.timingNext());
    try t.expectEqual(@as(u32, 0), reused.droppedDispatches());
}

test "Pass opened on one thread commits and discards safely on another thread without cross-thread autorelease crash" {
    const dev = device() catch return error.SkipZigTest;
    var rec: Recorder = .{};

    // 1. Serial pass opened on main thread, committed on worker thread.
    {
        const p = dev.begin();
        const Worker = struct {
            fn run(pass: Pass) void {
                pass.commit().wait() catch {};
            }
        };
        const th = try std.Thread.spawn(.{}, Worker.run, .{p});
        th.join();
    }
    // 2. Concurrent pass opened on main thread, replayed + committed on worker thread.
    {
        var p = dev.beginConcurrent(&rec);
        const Worker = struct {
            fn run(pass: *Pass) void {
                _ = pass.replay();
                pass.commit().wait() catch {};
            }
        };
        const th = try std.Thread.spawn(.{}, Worker.run, .{&p});
        th.join();
    }
    // 3. Serial pass opened on main thread, discarded on worker thread.
    {
        const p = dev.begin();
        const Worker = struct {
            fn run(pass: Pass) void {
                pass.discard();
            }
        };
        const th = try std.Thread.spawn(.{}, Worker.run, .{p});
        th.join();
    }
}

test "residency wired cap: computeWiredCapBytes enforces headroom below min(working set, iogpu.wired_limit_mb)" {
    const t = std.testing;
    const GiB: usize = 1 << 30;
    try t.expectEqual(@as(usize, 0), computeWiredCapBytes(0, 0));
    try t.expectEqual(@as(usize, 0), computeWiredCapBytes(GiB, 0));
    // 64 GB Mac default (48 GiB working set, sysctl=0): 10% headroom -> 43.2 GiB.
    try t.expectEqual(48 * GiB - (48 * GiB) / 10, computeWiredCapBytes(48 * GiB, 0));
    // Explicit lower sysctl binds over working set.
    try t.expectEqual(30 * GiB - (30 * GiB) / 10, computeWiredCapBytes(48 * GiB, 30 * GiB));
    // Explicit higher sysctl clamps to working set.
    try t.expectEqual(48 * GiB - (48 * GiB) / 10, computeWiredCapBytes(48 * GiB, 80 * GiB));
    // Small effective limit (4 GiB) keeps at least 1 GiB headroom.
    try t.expectEqual(3 * GiB, computeWiredCapBytes(4 * GiB, 0));
}

test "residency wired cap: pool never wires, mapped/arena spill cleanly to unwired sets, and byte accounting never underflows" {
    const t = std.testing;
    const page: usize = 16 * 1024;
    const cap_set: usize = 2 * page;
    const cap_wired: usize = 3 * page;

    const Sim = struct {
        sets_arr: [max_sets]Set = undefined,
        n: u8 = 1,
        wired_total: usize = 0,

        fn init() @This() {
            var s: @This() = .{};
            s.sets_arr[0] = .{ .raw = null, .kind = .pool, .wired = false, .bytes = 0 };
            return s;
        }

        const Alloc = struct { set_idx: u8, len: usize, alloc_len: usize };

        fn add(self: *@This(), kind: Kind, len: usize, alloc_len: usize, cur_allocated: usize, check_alloc: bool) Alloc {
            const want_wired = shouldWireBuffer(kind, alloc_len, self.wired_total, cap_wired, cur_allocated, check_alloc);
            const idx: u8 = switch (planSetIndex(self.sets_arr[0..self.n], kind, len, cap_set, want_wired)) {
                .existing => |e| blk: {
                    if (e.rekind) self.sets_arr[e.idx].kind = kind;
                    break :blk e.idx;
                },
                .create => |c| blk: {
                    if (self.n < max_sets) {
                        const made = self.n;
                        self.sets_arr[made] = .{ .raw = null, .kind = kind, .wired = c.wired, .bytes = 0 };
                        self.n += 1;
                        break :blk made;
                    }
                    if (c.fallback_rekind) self.sets_arr[c.fallback].kind = kind;
                    break :blk c.fallback;
                },
            };
            self.sets_arr[idx].bytes += len;
            if (self.sets_arr[idx].wired) self.wired_total += alloc_len;
            return .{ .set_idx = idx, .len = len, .alloc_len = alloc_len };
        }

        fn release(self: *@This(), a: Alloc) void {
            self.sets_arr[a.set_idx].bytes -= a.len;
            if (self.sets_arr[a.set_idx].wired) self.wired_total -= a.alloc_len;
        }
    };

    var sim = Sim.init();
    // 1. `.pool` allocations NEVER enter a wired set, even when wired headroom is completely free.
    const p1 = sim.add(.pool, page, page, page, false);
    const p2 = sim.add(.pool, 4 * page, 4 * page, 5 * page, false);
    try t.expect(!sim.sets_arr[p1.set_idx].wired);
    try t.expect(!sim.sets_arr[p2.set_idx].wired);
    try t.expectEqual(@as(usize, 0), sim.wired_total);

    // 2. `.mapped` and `.arena` wire up to `cap_wired` (3 pages), then spill cleanly to unwired sets.
    const m1 = sim.add(.mapped, 2 * page, 2 * page, 2 * page, false);
    try t.expect(sim.sets_arr[m1.set_idx].wired);
    try t.expectEqual(2 * page, sim.wired_total);

    const a1 = sim.add(.arena, page, page, 3 * page, false);
    try t.expect(sim.sets_arr[a1.set_idx].wired);
    try t.expectEqual(3 * page, sim.wired_total);

    // Next mapped buffer would cross cap_wired (3 + 1 > 3): must spill to a queue-attached unwired set!
    const m_spill = sim.add(.mapped, page, page, 4 * page, false);
    try t.expect(!sim.sets_arr[m_spill.set_idx].wired);
    try t.expectEqual(Kind.mapped, sim.sets_arr[m_spill.set_idx].kind);
    try t.expect(m_spill.set_idx != p1.set_idx);
    try t.expectEqual(3 * page, sim.wired_total);

    // 3. External/process currentAllocatedSize > cap_wired also forces spill even when Cooler's own wired_total has room.
    sim.release(a1);
    try t.expectEqual(2 * page, sim.wired_total);
    const m_ext_pressure = sim.add(.mapped, page, page, cap_wired + page, true);
    try t.expect(!sim.sets_arr[m_ext_pressure.set_idx].wired);
    try t.expectEqual(2 * page, sim.wired_total);

    // 4. Releasing every allocation restores exact zero bytes and zero wired_total with no underflow.
    sim.release(m_ext_pressure);
    sim.release(m_spill);
    sim.release(m1);
    sim.release(p2);
    sim.release(p1);
    try t.expectEqual(@as(usize, 0), sim.wired_total);
    for (sim.sets_arr[0..sim.n]) |set| try t.expectEqual(@as(usize, 0), set.bytes);

    // 5. Saturation test: fill all 31 remaining sets with wired `.mapped` sets, then verify `.pool` and overflow
    // `.mapped` NEVER fall back into any wired set (must land in unwired `sets[0]`).
    var sat = Sim.init();
    var wired_allocs: [max_sets - 1]Sim.Alloc = undefined;
    for (&wired_allocs) |*slot| {
        // Force a new set per allocation (len > cap_set) while keeping alloc_len = 0 so cap_wired doesn't trigger.
        slot.* = sat.add(.mapped, cap_set + 1, 0, 0, false);
        try t.expect(sat.sets_arr[slot.set_idx].wired);
    }
    try t.expectEqual(@as(u8, max_sets), sat.n);
    const sat_pool = sat.add(.pool, cap_set + 1, page, 0, false);
    try t.expect(!sat.sets_arr[sat_pool.set_idx].wired);
    try t.expectEqual(@as(u8, 0), sat_pool.set_idx);
    const sat_overflow = sat.add(.mapped, page, cap_wired + page, 0, false);
    try t.expect(!sat.sets_arr[sat_overflow.set_idx].wired);
    try t.expectEqual(@as(u8, 0), sat_overflow.set_idx);
}

test "Recorder dispatch gate records exact threadgroups, flags non-divisible/overflow, and survives clear" {
    const t = std.testing;
    const a = std.heap.c_allocator;
    var rec: Recorder = .{};
    defer {
        rec.cmds.deinit(a);
        rec.binds.deinit(a);
        rec.byte_recs.deinit(a);
        rec.indirects.deinit(a);
        rec.arena.deinit(a);
        rec.order.deinit(a);
        rec.counts.deinit(a);
    }

    // exactThreadgroups checks
    try t.expectEqual([3]u32{ 4, 2, 1 }, Recorder.exactThreadgroups(.{ .x = 4, .y = 2, .z = 1 }, .{ .x = 32, .y = 1, .z = 1 }, true).?);
    try t.expectEqual([3]u32{ 3, 2, 1 }, Recorder.exactThreadgroups(.{ .x = 96, .y = 8, .z = 1 }, .{ .x = 32, .y = 4, .z = 1 }, false).?);
    try t.expect(Recorder.exactThreadgroups(.{ .x = 97, .y = 1, .z = 1 }, .{ .x = 32, .y = 1, .z = 1 }, false) == null);
    try t.expect(Recorder.exactThreadgroups(.{ .x = 32, .y = 1, .z = 1 }, .{ .x = 0, .y = 1, .z = 1 }, false) == null);

    try t.expect(Recorder.exactThreadgroups(.{ .x = 1 }, .{ .x = 0 }, true) == null);
    try t.expect(Recorder.exactThreadgroups(.{ .x = 1 << 32 }, .{ .x = 32 }, true) == null);
    var full: [6]u32 = @splat(0);
    var gate: Recorder.DispatchGate = .{
        .args = .{ .raw = null, .set = no_set, .gpu_addr = 0x1000 },
        .base_offset = 16,
        .full = &full,
        .max_slots = 2,
    };
    rec.gate = &gate;

    // 1. Divisible dispatchThreads -> indirect slot 0
    rec.record(.{ .x = 128, .y = 2, .z = 1 }, .{ .x = 64, .y = 1, .z = 1 }, false);
    try t.expectEqual(@as(u32, 1), gate.slot);
    try t.expectEqual(@as(u32, 0), gate.bad);
    try t.expectEqualSlices(u32, &.{ 2, 2, 1 }, full[0..3]);
    try t.expectEqual(@as(u32, 0), rec.cmds.items[0].indirect);
    try t.expectEqual(@as(usize, 16), rec.indirects.items[0].offset);

    // 2. Non-divisible dispatchThreads -> bad += 1, direct fallback
    rec.record(.{ .x = 33, .y = 1, .z = 1 }, .{ .x = 32, .y = 1, .z = 1 }, false);
    try t.expectEqual(@as(u32, 1), gate.slot);
    try t.expectEqual(@as(u32, 1), gate.bad);
    try t.expectEqual(Recorder.no_indirect, rec.cmds.items[1].indirect);

    // 3. dispatchGroups -> indirect slot 1
    rec.record(.{ .x = 5, .y = 1, .z = 1 }, .{ .x = 32, .y = 1, .z = 1 }, true);
    try t.expectEqual(@as(u32, 2), gate.slot);
    try t.expectEqual(@as(u32, 1), gate.bad);
    try t.expectEqualSlices(u32, &.{ 5, 1, 1 }, full[3..6]);
    try t.expectEqual(@as(usize, 28), rec.indirects.items[1].offset);

    // 4. Overflow -> bad += 1, direct fallback
    rec.record(.{ .x = 1, .y = 1, .z = 1 }, .{ .x = 1, .y = 1, .z = 1 }, true);
    try t.expectEqual(@as(u32, 2), gate.slot);
    try t.expectEqual(@as(u32, 2), gate.bad);
    try t.expectEqual(Recorder.no_indirect, rec.cmds.items[3].indirect);

    gate.maintenance = true;
    rec.record(.{ .x = 1 }, .{ .x = 1 }, true);
    try t.expectEqual(Recorder.no_indirect, rec.cmds.items[4].indirect);
    try t.expectEqual(@as(u32, 2), gate.bad);
    try t.expectEqual(@as(u32, 2), gate.slot);

    // An incomplete sequence must never replay a direct consumer of a skipped producer.
    rec.cancelPendingGrids();
    for (rec.cmds.items) |cmd| try t.expectEqual(Recorder.no_indirect, cmd.indirect);
    try t.expectEqual(@as(usize, 128), rec.cmds.items[0].grid.x);
    // 5. clear() drops held commands/indirects but preserves active gate
    rec.clear();
    try t.expectEqual(@as(usize, 0), rec.cmds.items.len);
    try t.expectEqual(@as(usize, 0), rec.indirects.items.len);
    try t.expect(rec.gate != null);
}

test "metal: M4Slot small-pass hysteresis streak resets on large passes and triggers after 8 small passes" {
    const t = std.testing;
    // TP2/TP4/TP8 concurrency ceiling (DS4.1 ~81, Mistral-5 ~105, plus traced `untimed` <= 64)
    // with bounded steady-state `param_buf` memory (`<= 32 MiB`).
    try t.expect(m4_max_cached_slots >= 256);
    try t.expect(m4_max_cached_slots * m4_param_init_cap <= 32 * 1024 * 1024);
    var streak: u8 = 0;
    for (0..7) |i| {
        const step = M4Slot.updateSmallPassStreak(streak, true);
        try t.expect(!step.should_shrink);
        try t.expectEqual(@as(u8, @intCast(i + 1)), step.streak);
        streak = step.streak;
    }
    // A large pass breaks the streak before 8.
    const reset = M4Slot.updateSmallPassStreak(streak, false);
    try t.expect(!reset.should_shrink);
    try t.expectEqual(@as(u8, 0), reset.streak);
    streak = reset.streak;

    // 8 consecutive small passes trigger a shrink and reset streak to 0.
    for (0..7) |_| {
        const step = M4Slot.updateSmallPassStreak(streak, true);
        try t.expect(!step.should_shrink);
        streak = step.streak;
    }
    const fire = M4Slot.updateSmallPassStreak(streak, true);
    try t.expect(fire.should_shrink);
    try t.expectEqual(@as(u8, 0), fire.streak);
}

test "metal: M4Slot.isSmallPass treats large dispatch/ext/batch passes as non-small" {
    const t = std.testing;
    var dummy_state: M4State = undefined;
    var slot: M4Slot = .{
        .allocator = null,
        .cmd = null,
        .arg_table = null,
        .param_buf = null,
        .param_ptr = undefined,
        .param_addr = 0,
        .param_cap = m4_param_init_cap,
        .state = &dummy_state,
    };
    defer {
        slot.dispatches.deinit(std.heap.c_allocator);
        slot.ext_bufs.deinit(std.heap.c_allocator);
        slot.dispatch_batch_buf.deinit(std.heap.c_allocator);
    }
    try t.expect(slot.isSmallPass());

    // Large dispatch count breaks small-pass streak even with tiny param_used.
    try slot.dispatches.resize(std.heap.c_allocator, m4_dispatches_shrink_cap + 1);
    try t.expect(!slot.isSmallPass());
    slot.dispatches.clearRetainingCapacity();
    try t.expect(slot.isSmallPass());

    // Large external buffer count breaks small-pass streak.
    try slot.ext_bufs.resize(std.heap.c_allocator, m4_ext_bufs_shrink_cap + 1);
    try t.expect(!slot.isSmallPass());
    slot.ext_bufs.clearRetainingCapacity();
    try t.expect(slot.isSmallPass());

    // Stale dispatch_batch_buf when tracing is off (dispatches.len == 0) still counts as small so it shrinks.
    try slot.dispatch_batch_buf.resize(std.heap.c_allocator, m4_dispatch_batch_shrink_cap + 1);
    try t.expect(slot.isSmallPass());
    // Active tracing pass using >64 KiB batch buffer counts as non-small.
    try slot.dispatches.resize(std.heap.c_allocator, 1);
    try t.expect(!slot.isSmallPass());
}

test "metal: SharedEventWaitBox zero-ABA notify dedup table tracks, deduplicates, overflows, guards release_gen ABA, and clears on dispose" {
    const t = std.testing;
    const box = try std.heap.c_allocator.create(SharedEventWaitBox);
    box.* = .{};
    defer box.release();

    const ev1: usize = 0x1000;
    const ev2: usize = 0x2000;
    const gen0: u64 = 7;
    try t.expectEqual(SharedEventWaitBox.ArmResult.armed, box.armNotify(ev1, 10, gen0));
    try t.expectEqual(SharedEventWaitBox.ArmResult.already_armed, box.armNotify(ev1, 10, gen0));
    try t.expectEqual(@as(usize, 1), box.armedCount());

    // Different value on same event or different event occupy separate slots up to capacity 4.
    try t.expectEqual(SharedEventWaitBox.ArmResult.armed, box.armNotify(ev1, 11, gen0));
    try t.expectEqual(SharedEventWaitBox.ArmResult.armed, box.armNotify(ev2, 10, gen0));
    try t.expectEqual(SharedEventWaitBox.ArmResult.armed, box.armNotify(ev2, 11, gen0));
    try t.expectEqual(@as(usize, 4), box.armedCount());
    try t.expectEqual(SharedEventWaitBox.ArmResult.table_full, box.armNotify(0x3000, 1, gen0));
    try t.expectEqual(SharedEventWaitBox.ArmResult.already_armed, box.armNotify(ev2, 11, gen0));

    // Simulate Block_copy + dispose clearing the armed slot and balancing refs.
    var copied_flag = std.atomic.Value(u8).init(0);
    var src: SharedEventNotifyBlock = .{
        .isa = undefined,
        .flags = block_has_copy_dispose | block_has_signature,
        .invoke = &sharedEventBlockInvoke,
        .descriptor = &shared_event_block_descriptor,
        .box = box,
        .ev_raw = ev1,
        .val = 10,
        .release_gen = gen0,
        .tracked = 1,
        .copied_flag = @ptrCast(&copied_flag),
    };
    var dst: SharedEventNotifyBlock = undefined;
    sharedEventBlockCopy(&dst, &src);
    try t.expectEqual(@as(u8, 1), copied_flag.load(.acquire));
    try t.expect(dst.copied_flag == null);
    try t.expectEqual(@as(u32, 2), box.refs.load(.acquire));

    // ABA check: if ev1 is released (bumping release_gen -> gen0 + 1) and a new event reuses address ev1
    // BEFORE dst's async dispose runs, armNotify MUST NOT false-hit dst's entry, and dst's late dispose
    // MUST clear only gen0 without disturbing gen0 + 1.
    box.disarmNotify(ev2, 11, gen0);
    try t.expectEqual(SharedEventWaitBox.ArmResult.armed, box.armNotify(ev1, 10, gen0 + 1));
    try t.expectEqual(@as(usize, 4), box.armedCount());

    sharedEventBlockDispose(&dst);
    try t.expectEqual(@as(u32, 1), box.refs.load(.acquire));
    try t.expectEqual(@as(usize, 3), box.armedCount());
    // gen0 + 1 entry is still armed (not disturbed by gen0's late dispose); gen0 can be re-armed cleanly.
    try t.expectEqual(SharedEventWaitBox.ArmResult.already_armed, box.armNotify(ev1, 10, gen0 + 1));
    try t.expectEqual(SharedEventWaitBox.ArmResult.armed, box.armNotify(ev1, 10, gen0));
    try t.expectEqual(@as(usize, 4), box.armedCount());
    box.disarmNotify(ev1, 10, gen0);
    box.disarmNotify(ev1, 10, gen0 + 1);
    box.disarmNotify(ev1, 11, gen0);
    box.disarmNotify(ev2, 10, gen0);
    try t.expectEqual(@as(usize, 0), box.armedCount());
}

test "metal: M4Slot caches TP-depth bursts without residency-commit storms, caps free_slots, and shrinks oversized buffers" {
    const t = std.testing;
    // Pure-host invariant check: cached slot ceiling must comfortably exceed TP2/TP4/TP8
    // in-flight RDMA pass depth (DS4.1 ~81, Mistral-5 ~105, plus traced `untimed` lag <= 64).
    comptime std.debug.assert(m4_max_cached_slots >= 256);

    const live = device() catch return error.SkipZigTest;
    const state = probeMetal4(live.raw) orelse return error.SkipZigTest;
    defer {
        state.deinit();
        reapRetired();
    }

    const CommitCounter = struct {
        var calls: usize = 0;
        fn onCommit() void {
            calls += 1;
        }
    };

    // 1. A TP2-depth burst (128 concurrent slots) recycles completely into `free_slots` with
    //    zero slot destructions and zero `commitSets()` calls (regression test for #1512 5ms stall).
    var tp_slots: [128]*M4Slot = undefined;
    for (&tp_slots) |*entry| {
        const s = state.acquireSlot();
        send(void, s.cmd, "endCommandBuffer", .{});
        entry.* = s;
    }
    try t.expectEqual(@as(usize, tp_slots.len), state.all_slots.items.len);
    {
        CommitCounter.calls = 0;
        const prev_hook = if (comptime build_options.test_seams) setCommitResidentHookForTest(CommitCounter.onCommit) else null;
        defer if (comptime build_options.test_seams) {
            _ = setCommitResidentHookForTest(prev_hook);
        };
        for (tp_slots) |s| state.recycleSlot(s);
        if (comptime build_options.test_seams) try t.expectEqual(@as(usize, 0), CommitCounter.calls);
    }
    try t.expectEqual(@as(usize, tp_slots.len), state.free_slots_count);
    try t.expectEqual(@as(usize, tp_slots.len), state.all_slots.items.len);

    // 2. Exceeding `m4_max_cached_slots` (`+4`) destroys only the 4 excess slots on recycle without
    //    storming `commitSets()` per slot; `all_slots` and `free_slots_count` stay capped.
    var over_slots: [m4_max_cached_slots + 4]*M4Slot = undefined;
    for (&over_slots) |*entry| {
        const s = state.acquireSlot();
        send(void, s.cmd, "endCommandBuffer", .{});
        entry.* = s;
    }
    try t.expectEqual(@as(usize, m4_max_cached_slots + 4), state.all_slots.items.len);
    {
        CommitCounter.calls = 0;
        const prev_hook = if (comptime build_options.test_seams) setCommitResidentHookForTest(CommitCounter.onCommit) else null;
        defer if (comptime build_options.test_seams) {
            _ = setCommitResidentHookForTest(prev_hook);
        };
        for (over_slots) |s| state.recycleSlot(s);
        if (comptime build_options.test_seams) try t.expectEqual(@as(usize, 0), CommitCounter.calls);
    }
    try t.expectEqual(@as(usize, m4_max_cached_slots), state.free_slots_count);
    try t.expectEqual(@as(usize, m4_max_cached_slots), state.all_slots.items.len);
    commitResident();

    // 3. Grow a single slot's param_buf > 2 MiB and host vectors past thresholds,
    // then run 8 consecutive small passes -> param_cap shrinks back to 64 KiB and vectors shrink.
    const big = state.acquireSlot();
    big.ensureParamRoom(2 * 1024 * 1024 + 16);
    try t.expect(big.param_cap > 2 * 1024 * 1024);
    try big.dispatches.ensureTotalCapacity(std.heap.c_allocator, m4_dispatches_shrink_cap + 64);
    try big.ext_bufs.ensureTotalCapacity(std.heap.c_allocator, m4_ext_bufs_shrink_cap + 32);
    try big.ext_seen.ensureTotalCapacity(std.heap.c_allocator, m4_ext_bufs_shrink_cap + 32);
    send(void, big.cmd, "endCommandBuffer", .{});
    state.recycleSlot(big);

    // Passes 1..7 keep the large buffer (hysteresis prevents churn).
    for (0..m4_small_pass_shrink_streak - 1) |_| {
        const s = state.acquireSlot();
        try t.expectEqual(big, s);
        _ = s.stageBytes(&.{ 1, 2, 3, 4 });
        send(void, s.cmd, "endCommandBuffer", .{});
        state.recycleSlot(s);
        try t.expect(big.param_cap > 2 * 1024 * 1024);
    }
    // Pass 8 triggers shrink back to 64 KiB and frees oversized host vectors.
    {
        const s = state.acquireSlot();
        try t.expectEqual(big, s);
        _ = s.stageBytes(&.{ 5, 6, 7, 8 });
        send(void, s.cmd, "endCommandBuffer", .{});
        state.recycleSlot(s);
    }
    try t.expectEqual(m4_param_init_cap, big.param_cap);
    try t.expectEqual(@as(usize, 0), big.dispatches.capacity);
    try t.expectEqual(@as(usize, 0), big.ext_bufs.capacity);
    try t.expectEqual(@as(usize, 0), big.ext_seen.capacity());
}

test "metal: SharedEventListener.waitHybrid deduplicates timeout retry registrations and clears on release" {
    const t = std.testing;
    const dev = device() catch return error.SkipZigTest;
    var listener = try SharedEventListener.init();
    defer listener.deinit();
    if (listener.raw == null) return error.SkipZigTest;

    {
        const ev = try dev.sharedEvent();
        defer ev.release();
        for (0..50) |_| {
            try t.expectEqual(WaitOutcome.timed_out, listener.waitHybrid(ev, 1, 0, 1));
        }
        try t.expectEqual(@as(u64, 1), listener.box.notify_registrations.load(.acquire));
        try t.expectEqual(@as(usize, 1), listener.box.armedCount());
        try t.expectEqual(@as(u32, 2), listener.box.refs.load(.acquire));
        // On macOS Metal, `MTLSharedEvent.notifyListener:atValue:block:` retains the event and
        // block inside the listener's kernel notification port until `ev` reaches `val` or the
        // listener tears down; signal `ev` past `val` to verify the single deduplicated block
        // fires and disposes cleanly with zero leaked refs.
        ev.setSignaledValue(1);
    }
    var spins: usize = 0;
    const nap: std.c.timespec = .{ .sec = 0, .nsec = 1 * std.time.ns_per_ms };
    while (spins < 100 and listener.box.armedCount() != 0) : (spins += 1) {
        _ = std.c.nanosleep(&nap, null);
    }
    try t.expectEqual(@as(usize, 0), listener.box.armedCount());
    try t.expectEqual(@as(u32, 1), listener.box.refs.load(.acquire));
}

test "metal: Recorder sticky BindMeta survives repeat dispatches and clears on bytes or raw overwrite" {
    const t = std.testing;
    const prev_level = timeline.memGuardLevel();
    var tmp_dir = t.tmpDir(.{});
    defer tmp_dir.cleanup();
    const io = std.Io.Threaded.global_single_threaded.io();
    const dir_path = try tmp_dir.dir.realPathFileAlloc(io, ".", t.allocator);
    defer t.allocator.free(dir_path);
    var path_buf: [512]u8 = undefined;
    const slice = try std.fmt.bufPrint(path_buf[0 .. path_buf.len - 1], "{s}/rec_meta.jsonl", .{dir_path});
    path_buf[slice.len] = 0;
    try timeline.openPathForTest(path_buf[0..slice.len :0]);
    defer {
        timeline.setMemGuardLevelForTest(prev_level);
        timeline.closeForTest();
    }
    timeline.setMemGuardLevelForTest(2);

    var rec: Recorder = .{};
    defer {
        const a = std.heap.c_allocator;
        rec.cmds.deinit(a);
        rec.binds.deinit(a);
        rec.bind_meta.deinit(a);
        rec.byte_recs.deinit(a);
        rec.indirects.deinit(a);
        rec.arena.deinit(a);
        rec.order.deinit(a);
        rec.counts.deinit(a);
    }

    const buf0: Buffer = .{ .raw = null, .gpu_addr = 0x1000 };
    const buf1: Buffer = .{ .raw = null, .gpu_addr = 0x2000 };
    const buf2: Buffer = .{ .raw = null, .gpu_addr = 0x3000 };

    // Dispatch 0: slots 0 (.r, 4096) and 1 (.w, 2048) via noteBindMeta + trySetBoundBuffer.
    rec.noteBindMeta(0, 4096, .r, false);
    try rec.trySetBoundBuffer(buf0, 0, 0);
    rec.noteBindMeta(1, 2048, .w, false);
    try rec.trySetBoundBuffer(buf1, 0, 1);
    rec.appendCmd(.{ .x = 1 }, .{ .x = 1 }, true, Recorder.no_indirect);

    // Dispatch 1: slot 0 stays sticky (must remain .r, 4096); slot 1 overwritten raw (must clear valid);
    // slot 2 gets bytes after noteBindMeta (must clear both buf_set and buf_meta_valid).
    try rec.trySetBoundBuffer(buf2, 0, 1);
    rec.noteBindMeta(2, 512, .w, false);
    try rec.trySetBytes(&.{ 1, 2, 3, 4 }, 2);
    rec.appendCmd(.{ .x = 1 }, .{ .x = 1 }, true, Recorder.no_indirect);

    try t.expectEqual(@as(usize, 4), rec.bind_meta.items.len);
    // Dispatch 0 binds: slot 0 (.r, 4096, active), slot 1 (.w, 2048, active).
    try t.expect(rec.bind_meta.items[0].valid);
    try t.expect(rec.bind_meta.items[0].active);
    try t.expectEqual(BindRw.r, rec.bind_meta.items[0].rw);
    try t.expectEqual(@as(u64, 4096), rec.bind_meta.items[0].bytes);
    try t.expect(rec.bind_meta.items[1].valid);
    try t.expect(rec.bind_meta.items[1].active);
    try t.expectEqual(BindRw.w, rec.bind_meta.items[1].rw);
    // Dispatch 1 binds: sticky slot 0 STILL valid (.r, 4096) but inactive (not re-bound this dispatch);
    // raw-overwritten slot 1 active with valid cleared.
    try t.expect(rec.bind_meta.items[2].valid);
    try t.expect(!rec.bind_meta.items[2].active);
    try t.expectEqual(BindRw.r, rec.bind_meta.items[2].rw);
    try t.expectEqual(@as(u64, 4096), rec.bind_meta.items[2].bytes);
    try t.expect(!rec.bind_meta.items[3].valid);
    try t.expect(rec.bind_meta.items[3].active);
    try t.expectEqual(@as(u32, 0), rec.buf_meta_valid & (@as(u32, 1) << 2));

    rec.clear();
    try t.expectEqual(@as(u32, 0), rec.buf_meta_valid);
    try t.expectEqual(@as(u32, 0), rec.buf_meta_pending);
}

test "metal: pipelineOf rejects unspecialized function_constant kernel with error.MetalCompile instead of SIGABRT" {
    const dev = device() catch return error.SkipZigTest;
    const src =
        \\#include <metal_stdlib>
        \\using namespace metal;
        \\constant int K_OFFSET [[function_constant(0)]];
        \\constant bool HAS_K_OFFSET = is_function_constant_defined(K_OFFSET);
        \\kernel void fc_req_probe(device float* out [[buffer(0)]], uint gid [[thread_position_in_grid]]) {
        \\    out[gid] = float(K_OFFSET);
        \\}
        \\kernel void fc_opt_probe(device float* out [[buffer(0)]], uint gid [[thread_position_in_grid]]) {
        \\    out[gid] = HAS_K_OFFSET ? float(K_OFFSET) : 0.0f;
        \\}
    ;
    const lib = try dev.compileSource(src, true);
    defer lib.release();

    // Unspecialized lookup (stale `.stock` manifest recipe with 0 flags / 0 ints) must return
    // error.MetalCompile cleanly rather than crashing in Metal compute pipeline validation or
    // silently zero-filling required function constants.
    try expectError(error.MetalCompile, dev.pipelineOf(lib, "fc_req_probe"));

    // Explicit specialization succeeds cleanly.
    const spec_pipe = try dev.pipelineOfConstants(lib, "fc_req_probe", &.{}, &.{.{ .index = 0, .value = 0 }});
    defer spec_pipe.release();

    // Optional function constant specializes cleanly even with 0 supplied constants.
    const opt_pipe = try dev.pipelineOf(lib, "fc_opt_probe");
    defer opt_pipe.release();
}

test "metal: M4Slot fb_state, timing, ordering, BufferSlot, and Pass.backendView pure-CPU transitions" {
    const t = std.testing;
    defer setError("");

    // 1. C-ABI Pass layout invariant (5 pointer-sized fields, unchanged across 18 metal_Pass_* exports).
    comptime {
        std.debug.assert(@sizeOf(Pass) == 5 * @sizeOf(usize));
        const names = @typeInfo(Pass).@"struct".field_names;
        std.debug.assert(names.len == 5);
        std.debug.assert(std.mem.eql(u8, names[0], "cmd"));
        std.debug.assert(std.mem.eql(u8, names[1], "encoder"));
        std.debug.assert(std.mem.eql(u8, names[2], "rec"));
        std.debug.assert(std.mem.eql(u8, names[3], "m4"));
        std.debug.assert(std.mem.eql(u8, names[4], "queue"));
    }

    // 2. BufferSlot bounds (`0..max_buffer_slots-1` accepted; `>= max_buffer_slots` rejected).
    try t.expectEqual(@as(?BufferSlot, 0), tryBufferSlot(0));
    try t.expectEqual(@as(?BufferSlot, @intCast(max_buffer_slots - 1)), tryBufferSlot(max_buffer_slots - 1));
    try t.expectEqual(@as(?BufferSlot, null), tryBufferSlot(max_buffer_slots));
    try t.expectEqual(@as(?BufferSlot, null), tryBufferSlot(32));
    try t.expectEqual(@as(?BufferSlot, null), tryBufferSlot(128));

    // 3. M4Slot.Ordering transitions: concurrent never requests barriers; serial requests barriers on dispatch #2+.
    var state: M4State = .{
        .dev_raw = null,
        .queue = null,
        .done_event = .{ .raw = null },
        .touch_alloc = null,
        .touch_cb = null,
    };
    defer for (&state.errors) |*slot_err| {
        if (slot_err.*) |s| {
            std.heap.c_allocator.free(s);
            slot_err.* = null;
        }
    };
    var dummy_param: [16]u8 = @splat(0);
    var slot: M4Slot = .{
        .allocator = null,
        .cmd = null,
        .arg_table = null,
        .param_buf = null,
        .param_ptr = &dummy_param,
        .param_addr = 0,
        .param_cap = 16,
        .state = &state,
    };
    try t.expect(!slot.noteDispatchNeedBarrier());
    try t.expect(!slot.noteDispatchNeedBarrier());
    slot.ordering = .{ .serial = .{} };
    try t.expect(!slot.noteDispatchNeedBarrier());
    try t.expect(slot.noteDispatchNeedBarrier());
    try t.expect(slot.noteDispatchNeedBarrier());

    // 4. M4Slot.Timing transitions (.off vs .active).
    const cmd: Committed = .{ .cmd = null, .m4 = &slot };
    try t.expectEqual(@as(u32, 0), slot.timingNext());
    try t.expectEqual(@as(u32, 0), cmd.droppedDispatches());
    slot.timing = .{ .active = .{ .gran = 1, .next = 6, .dropped = 2 } };
    try t.expectEqual(@as(u32, 6), slot.timingNext());
    try t.expectEqual(@as(u32, 2), cmd.droppedDispatches());
    slot.timing = .off;
    try t.expectEqual(@as(u32, 0), slot.timingNext());
    try t.expectEqual(@as(u32, 0), cmd.droppedDispatches());

    // 5. M4Slot.FeedbackState transitions (.none -> .armed -> release -> .err_fb -> .latched_err).
    try t.expect(!cmd.hasTiming());
    try t.expect(!cmd.hadFeedbackError());
    try t.expect(!cmd.failed());

    const box = try std.heap.c_allocator.create(FeedbackBox);
    box.* = .{ .state = &state, .ev_val = 5, .start_s = 1.25, .end_s = 2.5, .had_error = true };
    const fault_msg = "pure-cpu armed feedback fault";
    @memcpy(box.err_buf[0..fault_msg.len], fault_msg);
    box.err_len = fault_msg.len;
    box.ready.store(true, .release);
    slot.ev_val = 5;
    slot.fb_state = .{ .armed = box };
    try t.expect(cmd.hasTiming());
    try t.expect(cmd.hadFeedbackError());
    try t.expectEqual([2]f64{ 1.25, 2.5 }, cmd.gpuSpan());
    try t.expect(cmd.failed());
    try t.expect(cmd.failed()); // idempotent; box remains owned until releaseFeedback()
    try t.expectEqualStrings(fault_msg, lastError());
    slot.timed_out = true;
    try t.expect(!cmd.hasTiming());
    slot.timed_out = false;
    slot.releaseFeedback();
    try t.expect(slot.fb_state == .none);
    try t.expect(!cmd.hasTiming());

    // `.err_fb` latches to `.latched_err` on first observed fault and survives subsequent ring overwrite.
    slot.ev_val = 11;
    slot.fb_state = .err_fb;
    state.recordErrorSlice(11, "ring fault 11");
    state.noteFeedbackDone(11, true);
    try t.expect(cmd.failed());
    try t.expect(slot.fb_state == .latched_err);
    try t.expectEqualStrings("ring fault 11", lastError());
    // Overwrite ring entry with a newer healthy event; `.latched_err` must stay latched!
    state.noteFeedbackDone(11 + M4State.fb_ring_len, false);
    try t.expect(cmd.failed());

    // 6. Pass.backendView() dispatch precedence: recorder > metal4 > metal3.
    var rec: Recorder = .{};
    const p_m3: Pass = .{ .cmd = null, .encoder = null };
    const p_m4: Pass = .{ .cmd = null, .encoder = null, .m4 = &slot };
    const p_rec_m3: Pass = .{ .cmd = null, .encoder = null, .rec = &rec };
    const p_rec_m4: Pass = .{ .cmd = null, .encoder = null, .rec = &rec, .m4 = &slot };
    try t.expect(p_m3.backendView() == .metal3);
    try t.expectEqual(&slot, p_m4.backendView().metal4);
    try t.expectEqual(&rec, p_rec_m3.backendView().recorder);
    try t.expectEqual(&rec, p_rec_m4.backendView().recorder);
}

test "SH-08: M4Slot.hasOversizedStorage and shrinkOversized must free oversized bind_recs when other vectors are small" {
    const t = std.testing;
    var dummy_state: M4State = .{
        .dev_raw = null,
        .queue = null,
        .done_event = .{ .raw = null },
        .touch_alloc = null,
        .touch_cb = null,
    };
    var dummy_param: [16]u8 = @splat(0);
    var slot: M4Slot = .{
        .allocator = null,
        .cmd = null,
        .arg_table = null,
        .param_buf = null,
        .param_ptr = &dummy_param,
        .param_addr = 0,
        .param_cap = m4_param_init_cap,
        .state = &dummy_state,
    };
    defer slot.bind_recs.deinit(std.heap.c_allocator);

    try slot.bind_recs.ensureTotalCapacity(std.heap.c_allocator, m4_dispatches_shrink_cap + 64);
    try t.expect(slot.bind_recs.capacity > m4_dispatches_shrink_cap);

    // Under SUSHI_MEM_GUARD=2 without SUSHI_TIMELINE_DISPATCH=1, bind_recs is the only oversized vector.
    // hasOversizedStorage() must count bind_recs.capacity so shrinkOversized() frees it.
    try t.expect(slot.hasOversizedStorage());
    slot.shrinkOversized();
    try t.expectEqual(@as(usize, 0), slot.bind_recs.capacity);
}

test "UBUG-132: recordWaitEvent deduplicates same SharedEvent keeping max value and rejects 17th distinct" {
    const t = std.testing;
    var events: [m4_max_wait_events]EventPoint = undefined;
    var count: u8 = 0;
    var dummy: [m4_max_wait_events + 1]u8 = @splat(0);

    const ev0: SharedEvent = .{ .raw = @ptrCast(&dummy[0]) };
    try t.expect(recordWaitEvent(&events, &count, ev0, 5));
    try t.expect(recordWaitEvent(&events, &count, ev0, 3));
    try t.expect(recordWaitEvent(&events, &count, ev0, 9));
    try t.expectEqual(@as(u8, 1), count);
    try t.expectEqual(@as(u64, 9), events[0].val);

    for (1..m4_max_wait_events) |i| {
        try t.expect(recordWaitEvent(&events, &count, .{ .raw = @ptrCast(&dummy[i]) }, @intCast(i + 1)));
    }
    try t.expectEqual(@as(u8, m4_max_wait_events), count);

    // 17th distinct event is rejected without mutating existing entries.
    try t.expect(!recordWaitEvent(&events, &count, .{ .raw = @ptrCast(&dummy[m4_max_wait_events]) }, 99));
    try t.expectEqual(@as(u8, m4_max_wait_events), count);

    // Existing event still updates in place to max value when full.
    try t.expect(recordWaitEvent(&events, &count, ev0, 42));
    try t.expectEqual(@as(u8, m4_max_wait_events), count);
    try t.expectEqual(@as(u64, 42), events[0].val);
}

test "UBUG-131 + ZIG-A04-S2: Queue installReplacement swaps state atomically under q.mu without stale sets_attached" {
    const t = std.testing;
    const dev = try device();
    const pool = objc_autoreleasePoolPush();
    defer objc_autoreleasePoolPop(pool);
    const real_q = send(id, dev.raw, "newCommandQueueWithMaxCommandBufferCount:", .{@as(usize, 16)}) orelse return error.MetalInitFailed;
    defer send(void, real_q, "release", .{});

    const cur_n_sets: u8 = blk: {
        _ = std.c.pthread_mutex_lock(&sets_mu);
        defer _ = std.c.pthread_mutex_unlock(&sets_mu);
        break :blk n_sets;
    };
    const stale_sets: u8 = cur_n_sets +| 3;

    var m4_a: M4State = .{
        .dev_raw = null,
        .queue = null,
        .done_event = .{ .raw = null },
        .touch_alloc = null,
        .touch_cb = null,
    };
    var m4_b: M4State = .{
        .dev_raw = null,
        .queue = null,
        .done_event = .{ .raw = null },
        .touch_alloc = null,
        .touch_cb = null,
    };
    var q: Queue = .{
        .raw_dev = null,
        .m4 = &m4_a,
        .queue = null,
        .has_unretained = false,
        .sets_attached = .init(stale_sets),
    };

    // Stale expected_old is rejected without disturbing current state.
    try t.expect(!q.installReplacement(&m4_b, null, null, true));
    try t.expectEqual(@as(?*M4State, &m4_a), q.m4);
    try t.expectEqual(@as(bool, false), q.has_unretained);
    try t.expectEqual(stale_sets, q.sets_attached.load(.acquire));

    // Matching expected_old swaps all fields atomically, resets stale sets_attached, and re-attaches live sets.
    try t.expect(q.installReplacement(&m4_a, null, real_q, true));
    try t.expectEqual(@as(?*M4State, null), q.m4);
    try t.expectEqual(real_q, q.queue);
    try t.expect(q.has_unretained);
    try t.expect(!q.metal4Active());
    try t.expect(!q.isStalled());
    try t.expectEqual(cur_n_sets, q.sets_attached.load(.acquire));

    // Swap concurrently with readers calling syncSets/metal4Active/isStalled.
    const Shared = struct {
        q: *Queue,
        stop: std.atomic.Value(bool) = .init(false),
        torn: std.atomic.Value(bool) = .init(false),
        fn reader(s: *@This()) void {
            while (!s.stop.load(.acquire)) {
                s.q.syncSets();
                _ = s.q.isStalled();
                // Verify (m4, queue, has_unretained) invariant under q.mu.
                _ = std.c.pthread_mutex_lock(&s.q.mu);
                const ok = if (s.q.m4 != null)
                    (s.q.queue == null and !s.q.has_unretained)
                else
                    (s.q.queue != null and s.q.has_unretained);
                _ = std.c.pthread_mutex_unlock(&s.q.mu);
                if (!ok) s.torn.store(true, .release);
            }
        }
    };
    var shared_ctx: Shared = .{ .q = &q };
    const th = try std.Thread.spawn(.{}, Shared.reader, .{&shared_ctx});
    var cur_m4: ?*M4State = null;
    for (0..200) |i| {
        if (i % 2 == 0) {
            try t.expect(q.installReplacement(cur_m4, &m4_b, null, false));
            cur_m4 = &m4_b;
        } else {
            try t.expect(q.installReplacement(cur_m4, null, real_q, true));
            cur_m4 = null;
        }
    }
    shared_ctx.stop.store(true, .release);
    th.join();
    try t.expect(!shared_ctx.torn.load(.acquire));
}
