//! Speculative Engram projection. The worker receives copied rows only.
//! No GPU fetch, request pointer or KV state crosses into the side channel.
//! Active only while a prefill unit runs beside decode; GPU is the sole path otherwise.
const std = @import("std");
const eng = @import("../engram_types.zig");
const api = @import("../tensor/api.zig");
const plan = @import("../tensor/plan/plan_api.zig");
const log = @import("../log.zig");
const Open = *const fn ([*:0]const u8, [*:0]const u8) callconv(.c) u64;
const TakeF16Wait = *const fn (u64, usize, [*]const u32, usize, u32) callconv(.c) ?[*]u16;
const Close = *const fn (u64) callconv(.c) void;
const Api = struct { open: Open, offer: eng.RawObserver.Push, take_f16: TakeF16Wait, close: Close };

// Keep executable code resident. A cancelled SSD worker may finish after the
// model was destroyed. The bridge drops its stale numeric session ID.
var resident: ?Api = null;
var guard: std.atomic.Mutex = .unlocked;

fn offerSkipFirst(id: u64, module: usize, ids: [*]const u32, count: usize, raw: [*]const u8, len: usize) callconv(.c) void {
    // Module 0 (layer 1) has zero lead time over the SSD read; skipping avoids
    // wasting ANE queue time that would head-of-line block modules 1..3.
    if (module == 0) return;
    if (resident) |a| a.offer(id, module, ids, count, raw, len);
}

fn load(dir: []const u8) ?Api {
    if (!guard.tryLock()) return null;
    defer guard.unlock();
    if (resident) |a| return a;
    var path: [4096]u8 = undefined;
    const full = std.fmt.bufPrintSentinel(&path, "{s}/libhyane.dylib", .{dir}, 0) catch return null;
    var lib = std.DynLib.open(full) catch return null;
    resident = .{
        .open = lib.lookup(Open, "hyane_open_v1") orelse return null,
        .offer = lib.lookup(eng.RawObserver.Push, "hyane_offer_v1") orelse return null,
        .take_f16 = lib.lookup(TakeF16Wait, "hyane_take_f16_v2") orelse return null,
        .close = lib.lookup(Close, "hyane_close_v1") orelse return null,
    };
    return resident;
}

pub const Session = struct {
    id: u64,
    ops: Api,
    pass_active: bool = false,
    standalone: bool = false,
    marker: ?[*:0]const u8 = null,
    trace: bool = false,
    wait_ms: u32 = 12,
    hits: usize = 0,
    misses: usize = 0,

    pub fn init(m: anytype, dir: []const u8) ?Session {
        const root = std.c.getenv("SUSHI_HY4_ANE_DIR") orelse return null;
        if (root[0] != '/' or m.config.hc_mult != 4 or m.config.dim != 3072 or
            m.engram_store.len != 4 or m.config.engram.head_dim != 96 or m.hash.?.cols() != 16) return null;
        for (m.engram_store, 0..) |*e, i| {
            const d = if (e.disk) |*table| table else return null;
            if (e.module != i or m.config.engram.layers[i] != i * 10 + 1 or d.encoding() != .sym_i8_row or d.w_row != 98) return null;
        }
        const ops = load(std.mem.span(root)) orelse return null;
        var buf: [4096]u8 = undefined;
        const pack = std.fmt.bufPrintSentinel(&buf, "{s}", .{dir}, 0) catch return null;
        const id = ops.open(root, pack);
        if (id == 0) return null;
        const wait_ms: u32 = if (std.c.getenv("SUSHI_HY4_ANE_WAIT_MS")) |v|
            @intCast(@min(std.fmt.parseInt(u32, std.mem.span(v), 10) catch 12, 200))
        else
            12;
        const standalone = std.c.getenv("SUSHI_HY4_ANE_STANDALONE") != null;
        log.info("[hy4-ane] ready: {s} (wait={d}ms, f16)\n", .{ if (standalone) "all prefills (standalone test)" else "prefill alongside decode only", wait_ms });
        return .{ .id = id, .ops = ops, .standalone = standalone, .marker = std.c.getenv("SUSHI_HY4_ANE_MARKER"), .trace = std.c.getenv("SUSHI_HY4_ANE_TRACE") != null, .wait_ms = wait_ms };
    }

    fn eligible(self: *const Session) bool {
        // Real prefills run in `.wide` planned mode; only dry probes and narrow (decode) plans are excluded.
        const mode = plan.current().mode;
        return (self.pass_active or self.standalone) and !api.engine.dryOn() and mode != .dry and mode != .narrow and
            (if (self.marker) |file| std.c.access(file, 0) == 0 else true);
    }

    pub fn willTake(self: *const Session, n: usize) bool {
        return self.eligible() and n >= 64 and n <= 1024;
    }

    pub fn observer(self: *const Session, n: usize) ?eng.RawObserver {
        if (!self.willTake(n)) return null;
        if (self.trace) log.info("[hy4-ane] observer attached n={d}\n", .{n});
        return .{ .id = self.id, .push = offerSkipFirst };
    }

    /// Ahead observer for the next chunk: includes module 0 (layer 1) because the
    /// current chunk's remaining GPU layers provide plenty of lead time.
    pub fn observerAhead(self: *const Session, n: usize) ?eng.RawObserver {
        if (!self.willTake(n)) return null;
        if (self.trace) log.info("[hy4-ane] ahead observer attached n={d}\n", .{n});
        return .{ .id = self.id, .push = self.ops.offer };
    }

    pub fn take(self: *Session, module: usize, mine: []const u32, t: usize) ?[*]u16 {
        if (module >= 4 or !self.willTake(t) or mine.len != t * 16) return null;
        // Module 0 uses wait=0 so it only hits when precomputed by the previous chunk's ahead prefetch.
        const wait: u32 = if (module == 0) 0 else self.wait_ms;
        const result = self.ops.take_f16(self.id, module, mine.ptr, mine.len, wait);
        if (result != null) self.hits += 1 else self.misses += 1;
        if (self.trace or (result != null and self.hits == 1))
            log.info("[hy4-ane] {s} bank={d} tokens={d} hits={d} misses={d}\n", .{ if (result != null) "consume" else "gpu", module, t, self.hits, self.misses });
        return result;
    }

    pub fn deinit(self: *Session) void {
        self.ops.close(self.id);
        log.info("[hy4-ane] closed: hits={d} misses={d}\n", .{ self.hits, self.misses });
    }
};
