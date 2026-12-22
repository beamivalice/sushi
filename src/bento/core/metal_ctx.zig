//! Lightweight direct-Metal runtime for `src/bento/` built directly over `src/metal.zig`.
//!
//! Provides a dedicated Metal command queue (with an optional lazily-created secondary queue),
//! a thread-safe runtime MSL pipeline cache (`MTLMathModeSafe`), a reusable unified-memory
//! `MTLBuffer` pool + peak-byte tracking, and zero MLX dependencies.
const std = @import("std");
const host = @import("tensor_host");
pub const metal = host.metal;
const use_shared = @hasDecl(host, "shared_cell") and @hasDecl(host, "unit_split") and host.unit_split.units_enabled;

/// Returns true when GPU execution is disabled (`SUSHI_NO_GPU=1`) or Metal is unavailable.
pub fn noGpuBackend() bool {
    if (std.c.getenv("SUSHI_NO_GPU")) |v| {
        const s = std.mem.span(v);
        if (s.len > 0 and !std.mem.eql(u8, s, "0") and !std.ascii.eqlIgnoreCase(s, "false")) return true;
    }
    _ = metal.device() catch return true;
    return false;
}

/// Test helper: skips the test cleanly when no Metal GPU backend is available.
pub fn requireGpu() error{SkipZigTest}!void {
    if (noGpuBackend()) return error.SkipZigTest;
}

/// Grow-only unified-memory `MTLBuffer` handle reused across steps (zero per-step alloc/free).
pub const ReusableBuf = struct {
    buf: ?metal.Buffer = null,
    cap: usize = 0,

    pub fn ensure(self: *ReusableBuf, ctx: *Ctx, min_bytes: usize) metal.Error!metal.Buffer {
        const need = @max(min_bytes, 16);
        if (self.buf) |b| {
            if (self.cap >= need) return b;
            ctx.releaseTracked(b, self.cap);
            self.buf = null;
            self.cap = 0;
        }
        const b = try ctx.allocTracked(need);
        self.buf = b;
        self.cap = need;
        return b;
    }

    pub fn bytes(self: *const ReusableBuf) []u8 {
        return self.buf.?.bytes();
    }

    pub fn slice(self: *const ReusableBuf, comptime T: type, count: usize) []T {
        const raw = self.buf.?.bytes();
        const aligned: []align(@alignOf(T)) u8 = @alignCast(raw[0 .. count * @sizeOf(T)]);
        return std.mem.bytesAsSlice(T, aligned);
    }

    pub fn deinit(self: *ReusableBuf, ctx: *Ctx) void {
        if (self.buf) |b| {
            ctx.releaseTracked(b, self.cap);
            self.buf = null;
            self.cap = 0;
        }
    }
};

pub const PoolEntry = struct {
    buf: metal.Buffer,
    cap: usize,
};

const QuarantinedEntry = struct {
    buf: metal.Buffer,
    mapped: ?[]align(std.heap.page_size_min) u8 = null,
};

/// Simple power-of-two / exact-fit freelist of unified-memory `MTLBuffer`s so transient
/// scratch buffers avoid Metal page-table allocation churn while keeping memory bounded.
pub const BufferPool = struct {
    mu: std.c.pthread_mutex_t = .{},
    free_list: std.ArrayListUnmanaged(PoolEntry) = .empty,
    /// Buffers (and any zero-copy `mmap` backings) released while a Metal 4 queue was stalled
    /// or retired (a timed-out CB may still reference their `gpuAddress`).
    quarantined: std.ArrayListUnmanaged(QuarantinedEntry) = .empty,
    live_bytes: usize = 0,
    peak_bytes: usize = 0,
    cached_bytes: usize = 0,
    max_cached_bytes: usize = 512 << 20, // 512 MiB cap for pooled idle buffers

    fn bucketSize(min_bytes: usize) usize {
        const floored = @max(min_bytes, 4096);
        const ceil_p2 = std.math.ceilPowerOfTwo(usize, floored) catch return floored;
        if (ceil_p2 <= (16 << 20)) return ceil_p2;
        // Quarter-power-of-two sub-buckets above 16 MiB cap rounding overhead at <=25%
        // (avoids 264 MiB -> 512 MiB cliffs while preserving high pool reuse).
        const step = ceil_p2 >> 3;
        return std.mem.alignForward(usize, floored, step);
    }

    pub fn acquire(self: *BufferPool, allocator: std.mem.Allocator, dev: *const metal.Device, min_bytes: usize) metal.Error!PoolEntry {
        _ = allocator;
        const need = bucketSize(min_bytes);
        _ = std.c.pthread_mutex_lock(&self.mu);
        var best_idx: ?usize = null;
        var best_cap: usize = std.math.maxInt(usize);
        for (self.free_list.items, 0..) |entry, i| {
            if (entry.cap >= need and entry.cap <= need *| 2 and entry.cap < best_cap) {
                best_idx = i;
                best_cap = entry.cap;
                if (entry.cap == need) break;
            }
        }
        if (best_idx) |idx| {
            const entry = self.free_list.orderedRemove(idx);
            self.cached_bytes -= entry.cap;
            self.live_bytes += entry.cap;
            const total = self.live_bytes + self.cached_bytes;
            if (total > self.peak_bytes) self.peak_bytes = total;
            _ = std.c.pthread_mutex_unlock(&self.mu);
            return entry;
        }
        _ = std.c.pthread_mutex_unlock(&self.mu);

        const buf = try dev.alloc(need);
        _ = std.c.pthread_mutex_lock(&self.mu);
        self.live_bytes += need;
        const total = self.live_bytes + self.cached_bytes;
        if (total > self.peak_bytes) self.peak_bytes = total;
        _ = std.c.pthread_mutex_unlock(&self.mu);
        return .{ .buf = buf, .cap = need };
    }

    pub fn quarantine(self: *BufferPool, allocator: std.mem.Allocator, buf: metal.Buffer, cap: usize) void {
        self.quarantineMapped(allocator, buf, cap, null);
    }

    pub fn quarantineMapped(self: *BufferPool, allocator: std.mem.Allocator, buf: metal.Buffer, cap: usize, mapped: ?[]align(std.heap.page_size_min) u8) void {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        self.live_bytes -|= cap;
        self.quarantined.append(allocator, .{ .buf = buf, .mapped = mapped }) catch {};
    }

    pub fn release(self: *BufferPool, allocator: std.mem.Allocator, entry: PoolEntry) void {
        var evicted_bufs: [32]metal.Buffer = undefined;
        var evicted_n: usize = 0;
        var extra_evicted: std.ArrayListUnmanaged(metal.Buffer) = .empty;
        defer {
            for (evicted_bufs[0..evicted_n]) |b| b.release();
            for (extra_evicted.items) |b| b.release();
            extra_evicted.deinit(allocator);
        }

        _ = std.c.pthread_mutex_lock(&self.mu);
        self.live_bytes -|= entry.cap;
        if (entry.cap <= self.max_cached_bytes) {
            while (self.cached_bytes + entry.cap > self.max_cached_bytes and self.free_list.items.len > 0) {
                const old = self.free_list.orderedRemove(0);
                self.cached_bytes -= old.cap;
                if (evicted_n < evicted_bufs.len) {
                    evicted_bufs[evicted_n] = old.buf;
                    evicted_n += 1;
                } else {
                    extra_evicted.append(allocator, old.buf) catch old.buf.release();
                }
            }
            if (self.free_list.append(allocator, entry)) |_| {
                self.cached_bytes += entry.cap;
                const total = self.live_bytes + self.cached_bytes;
                if (total > self.peak_bytes) self.peak_bytes = total;
                _ = std.c.pthread_mutex_unlock(&self.mu);
                return;
            } else |_| {}
        }
        _ = std.c.pthread_mutex_unlock(&self.mu);
        entry.buf.release();
    }

    pub fn noteAlloc(self: *BufferPool, bytes_n: usize) void {
        _ = std.c.pthread_mutex_lock(&self.mu);
        self.live_bytes += bytes_n;
        const total = self.live_bytes + self.cached_bytes;
        if (total > self.peak_bytes) self.peak_bytes = total;
        _ = std.c.pthread_mutex_unlock(&self.mu);
    }

    pub fn noteFree(self: *BufferPool, bytes_n: usize) void {
        _ = std.c.pthread_mutex_lock(&self.mu);
        self.live_bytes -|= bytes_n;
        _ = std.c.pthread_mutex_unlock(&self.mu);
    }

    pub const Snapshot = struct {
        live_bytes: u64,
        peak_bytes: u64,
        cached_bytes: u64,
        quarantined_count: u64,
    };

    pub fn snapshot(self: *BufferPool) Snapshot {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        return .{
            .live_bytes = self.live_bytes,
            .peak_bytes = self.peak_bytes,
            .cached_bytes = self.cached_bytes,
            .quarantined_count = self.quarantined.items.len,
        };
    }

    pub fn peakBytes(self: *BufferPool) usize {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        return self.peak_bytes;
    }

    pub fn drain(self: *BufferPool, allocator: std.mem.Allocator) void {
        _ = std.c.pthread_mutex_lock(&self.mu);
        var to_free = self.free_list;
        self.free_list = .empty;
        self.cached_bytes = 0;
        _ = std.c.pthread_mutex_unlock(&self.mu);
        for (to_free.items) |entry| entry.buf.release();
        to_free.deinit(allocator);
    }

    pub fn drainQuarantine(self: *BufferPool, allocator: std.mem.Allocator) void {
        _ = std.c.pthread_mutex_lock(&self.mu);
        var to_free = self.quarantined;
        self.quarantined = .empty;
        _ = std.c.pthread_mutex_unlock(&self.mu);
        var any_mapped = false;
        for (to_free.items) |entry| {
            entry.buf.release();
            if (entry.mapped != null) any_mapped = true;
        }
        if (any_mapped) {
            metal.commitResident();
            for (to_free.items) |entry| {
                if (entry.mapped) |m| _ = std.c.munmap(m.ptr, m.len);
            }
        }
        to_free.deinit(allocator);
    }
};

/// Persistent Metal-backed bump allocator for zero-copy unified-memory activations.
/// Slabs live in `.arena` residency sets and are reused across layers via `reset()`
/// with zero `mmap`/free/page-fault churn; `lookupBound` resolves any aligned slice
/// inside a slab to a zero-copy `metal.Bound` handle.
pub const UnifiedArena = struct {
    pub const Slab = struct {
        buf: metal.Buffer,
        ptr: [*]u8,
        cap: usize,
        used: usize = 0,
    };

    ctx: *Ctx,
    slabs: std.ArrayListUnmanaged(Slab) = .empty,
    default_slab_bytes: usize = 512 << 20,
    active_slab: usize = 0,

    pub fn init(ctx: *Ctx, default_slab_bytes: usize) UnifiedArena {
        return .{ .ctx = ctx, .default_slab_bytes = @max(default_slab_bytes, 1 << 20) };
    }

    pub fn deinit(self: *UnifiedArena) void {
        for (self.slabs.items) |s| self.ctx.releaseTracked(s.buf, s.cap);
        self.slabs.deinit(self.ctx.allocator);
        self.active_slab = 0;
    }

    /// Rewinds bump cursors across all slabs (keeps Metal buffers resident; zero syscalls).
    pub fn reset(self: *UnifiedArena) void {
        for (self.slabs.items) |*s| s.used = 0;
        self.active_slab = 0;
    }

    /// Rewinds all slabs and releases excess slabs beyond `max_keep_bytes` back to Metal.
    /// Must only be called when no allocations from this arena are live.
    pub fn trimTo(self: *UnifiedArena, max_keep_bytes: usize) void {
        self.reset();
        var kept: usize = 0;
        var keep_n: usize = 0;
        for (self.slabs.items) |s| {
            if (kept + s.cap <= max_keep_bytes) {
                kept += s.cap;
                keep_n += 1;
            } else break;
        }
        if (keep_n < self.slabs.items.len) {
            for (self.slabs.items[keep_n..]) |s| self.ctx.releaseTracked(s.buf, s.cap);
            self.slabs.shrinkRetainingCapacity(keep_n);
            metal.commitResident();
        }
    }

    pub fn allocBytesAligned(self: *UnifiedArena, byte_len: usize, align_n: usize) (metal.Error || error{OutOfMemory})![]u8 {
        if (byte_len == 0) return &.{};
        const a = @max(align_n, 16);
        // Best-fit scan across resident slabs prevents small allocations from fragmenting
        // large 512 MiB slabs across layer resets.
        var best_idx: ?usize = null;
        var best_rem: usize = std.math.maxInt(usize);
        var best_off: usize = 0;
        for (self.slabs.items, 0..) |s, i| {
            const off = std.mem.alignForward(usize, s.used, a);
            if (off <= s.cap and byte_len <= s.cap - off) {
                const rem = (s.cap - off) - byte_len;
                if (rem < best_rem) {
                    best_rem = rem;
                    best_idx = i;
                    best_off = off;
                    if (rem == 0) break;
                }
            }
        }
        if (best_idx) |idx| {
            const s = &self.slabs.items[idx];
            s.used = best_off + byte_len;
            self.active_slab = idx;
            return s.ptr[best_off..][0..byte_len];
        }
        const cap = @max(self.default_slab_bytes, std.mem.alignForward(usize, byte_len, 1 << 20));
        const buf = try self.ctx.allocArenaTracked(cap);
        errdefer self.ctx.releaseTracked(buf, cap);
        const raw = buf.bytes();
        try self.slabs.append(self.ctx.allocator, .{
            .buf = buf,
            .ptr = raw.ptr,
            .cap = cap,
            .used = byte_len,
        });
        self.active_slab = self.slabs.items.len - 1;
        return raw[0..byte_len];
    }

    pub fn allocBytes(self: *UnifiedArena, byte_len: usize) (metal.Error || error{OutOfMemory})![]u8 {
        return self.allocBytesAligned(byte_len, 256);
    }

    pub fn alloc(self: *UnifiedArena, comptime T: type, count: usize) (metal.Error || error{OutOfMemory})![]T {
        if (count == 0) return &.{};
        const byte_len = std.math.mul(usize, count, @sizeOf(T)) catch return error.OutOfMemory;
        const raw = try self.allocBytesAligned(byte_len, @max(@alignOf(T), 256));
        const aligned: []align(@alignOf(T)) u8 = @alignCast(raw);
        return std.mem.bytesAsSlice(T, aligned);
    }

    pub fn allocZeroed(self: *UnifiedArena, comptime T: type, count: usize) (metal.Error || error{OutOfMemory})![]T {
        const slice = try self.alloc(T, count);
        if (slice.len > 0) @memset(slice, 0);
        return slice;
    }

    /// Returns a zero-copy `metal.Bound` if `[ptr, ptr + byte_len)` lies inside any slab of this arena
    /// with 16-byte-aligned offset.
    pub fn lookupBound(self: *const UnifiedArena, ptr: [*]const u8, byte_len: usize) ?metal.Bound {
        if (byte_len == 0) return null;
        const addr = @intFromPtr(ptr);
        for (self.slabs.items) |s| {
            const base = @intFromPtr(s.ptr);
            if (addr >= base and addr - base <= s.cap and byte_len <= s.cap - (addr - base)) {
                const off = addr - base;
                if (off % 16 == 0) return .{ .buffer = s.buf, .offset = off };
                return null;
            }
        }
        return null;
    }

    pub fn allocator(self: *UnifiedArena) std.mem.Allocator {
        return .{ .ptr = self, .vtable = &vtable };
    }

    const vtable: std.mem.Allocator.VTable = .{
        .alloc = vtAlloc,
        .resize = vtResize,
        .remap = vtRemap,
        .free = vtFree,
    };

    fn vtAlloc(ctx_ptr: *anyopaque, len: usize, alignment: std.mem.Alignment, _: usize) ?[*]u8 {
        const self: *UnifiedArena = @ptrCast(@alignCast(ctx_ptr));
        const min_align: usize = if (len >= 64) 256 else 16;
        const al = @max(alignment.toByteUnits(), min_align);
        const bytes = self.allocBytesAligned(len, al) catch return null;
        return bytes.ptr;
    }

    fn vtResize(ctx_ptr: *anyopaque, mem: []u8, _: std.mem.Alignment, new_len: usize, _: usize) bool {
        const self: *UnifiedArena = @ptrCast(@alignCast(ctx_ptr));
        if (self.active_slab >= self.slabs.items.len) return false;
        const s = &self.slabs.items[self.active_slab];
        const base = @intFromPtr(s.ptr);
        const addr = @intFromPtr(mem.ptr);
        if (addr >= base and addr - base + mem.len == s.used) {
            const off = addr - base;
            if (new_len <= s.cap - off) {
                s.used = off + new_len;
                return true;
            }
        }
        return false;
    }

    fn vtRemap(_: *anyopaque, _: []u8, _: std.mem.Alignment, _: usize, _: usize) ?[*]u8 {
        return null;
    }

    fn vtFree(_: *anyopaque, _: []u8, _: std.mem.Alignment, _: usize) void {}
};

pub const Ctx = struct {
    allocator: std.mem.Allocator,
    dev: *const metal.Device,
    queue: metal.Queue,
    secondary_queue: ?metal.Queue = null,
    mu: std.c.pthread_mutex_t = .{},
    pipelines: std.StringHashMapUnmanaged(metal.Pipeline) = .empty,
    pool: BufferPool = .{},

    pub fn init(allocator: std.mem.Allocator) metal.Error!Ctx {
        const dev = try metal.device();
        const q = try dev.newQueue();
        var pool: BufferPool = .{};
        const ws = metal.Device.recommendedMaxWorkingSetSize();
        if (ws >= 256 << 30) {
            pool.max_cached_bytes = 6 << 30; // 6 GiB cap on >=384 GiB unified-memory hosts
        } else if (ws >= 48 << 30) {
            pool.max_cached_bytes = 2560 << 20; // 2.5 GiB cap on 64-256 GiB unified-memory hosts (keeps 14k-row expert scratch + wq_b hot)
        } else if (ws >= 16 << 30) {
            pool.max_cached_bytes = 1 << 30; // 1 GiB cap on >=24 GiB hosts
        }
        return .{
            .allocator = allocator,
            .dev = dev,
            .queue = q,
            .pool = pool,
        };
    }

    pub fn deinit(self: *Ctx) void {
        if (self.secondary_queue) |*sq| {
            sq.deinit();
            self.secondary_queue = null;
        }
        self.queue.deinit();
        self.pool.drain(self.allocator);
        self.pool.drainQuarantine(self.allocator);
        _ = std.c.pthread_mutex_lock(&self.mu);
        var it = self.pipelines.iterator();
        while (it.next()) |kv| {
            self.allocator.free(kv.key_ptr.*);
            kv.value_ptr.release();
        }
        self.pipelines.deinit(self.allocator);
        _ = std.c.pthread_mutex_unlock(&self.mu);
    }

    /// Returns a cached compute pipeline by `key`, compiling `source` -> `entry` once on first use.
    pub fn getOrCompile(
        self: *Ctx,
        key: []const u8,
        source: [:0]const u8,
        entry: [:0]const u8,
        safe_math: bool,
    ) (metal.Error || error{OutOfMemory})!metal.Pipeline {
        {
            _ = std.c.pthread_mutex_lock(&self.mu);
            defer _ = std.c.pthread_mutex_unlock(&self.mu);
            if (self.pipelines.get(key)) |p| return p;
        }

        const lib = try self.dev.compileSource(source, safe_math);
        defer lib.release();
        const pipe = try self.dev.pipelineOf(lib, entry);
        errdefer pipe.release();

        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        if (self.pipelines.get(key)) |existing| {
            pipe.release();
            return existing;
        }
        const key_owned = try self.allocator.dupe(u8, key);
        errdefer self.allocator.free(key_owned);
        try self.pipelines.put(self.allocator, key_owned, pipe);
        return pipe;
    }

    /// Compiles a multi-kernel MSL library once and caches every named entry under `<prefix>:<entry>`.
    pub fn compileEntries(
        self: *Ctx,
        prefix: []const u8,
        source: [:0]const u8,
        entries: []const [:0]const u8,
        safe_math: bool,
    ) (metal.Error || error{OutOfMemory})!void {
        return self.compileEntriesVersion(prefix, source, entries, safe_math, false);
    }

    pub fn compileEntriesVersion(
        self: *Ctx,
        prefix: []const u8,
        source: [:0]const u8,
        entries: []const [:0]const u8,
        safe_math: bool,
        metal4: bool,
    ) (metal.Error || error{OutOfMemory})!void {
        var all_cached = true;
        {
            _ = std.c.pthread_mutex_lock(&self.mu);
            defer _ = std.c.pthread_mutex_unlock(&self.mu);
            for (entries) |entry| {
                var kbuf: [256]u8 = undefined;
                const k = std.fmt.bufPrint(&kbuf, "{s}:{s}", .{ prefix, entry }) catch return error.OutOfMemory;
                if (!self.pipelines.contains(k)) {
                    all_cached = false;
                    break;
                }
            }
        }
        if (all_cached) return;

        const lib = try self.dev.compileSourceVersion(source, safe_math, metal4);
        defer lib.release();
        for (entries) |entry| {
            var kbuf: [256]u8 = undefined;
            const k = std.fmt.bufPrint(&kbuf, "{s}:{s}", .{ prefix, entry }) catch return error.OutOfMemory;
            const pipe = try self.dev.pipelineOf(lib, entry);
            errdefer pipe.release();
            _ = std.c.pthread_mutex_lock(&self.mu);
            defer _ = std.c.pthread_mutex_unlock(&self.mu);
            if (self.pipelines.contains(k)) {
                pipe.release();
                continue;
            }
            const key_owned = try self.allocator.dupe(u8, k);
            errdefer self.allocator.free(key_owned);
            try self.pipelines.put(self.allocator, key_owned, pipe);
        }
    }

    pub fn getCached(self: *Ctx, key: []const u8) ?metal.Pipeline {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        return self.pipelines.get(key);
    }

    pub fn allocTracked(self: *Ctx, min_bytes: usize) metal.Error!metal.Buffer {
        const b = try self.dev.alloc(min_bytes);
        self.pool.noteAlloc(min_bytes);
        return b;
    }

    pub fn allocArenaTracked(self: *Ctx, min_bytes: usize) metal.Error!metal.Buffer {
        const b = try self.dev.allocArena(min_bytes);
        self.pool.noteAlloc(min_bytes);
        return b;
    }

    fn anyQueueStalled(self: *Ctx) bool {
        if (self.queue.isStalled()) return true;
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        return if (self.secondary_queue) |*sq| sq.isStalled() else false;
    }

    fn mustQuarantine(self: *Ctx) bool {
        return self.anyQueueStalled() or metal.hasRetiredQueues();
    }

    pub fn releaseTracked(self: *Ctx, buf: metal.Buffer, cap: usize) void {
        if (self.mustQuarantine()) {
            self.pool.quarantine(self.allocator, buf, cap);
            return;
        }
        buf.release();
        self.pool.noteFree(cap);
    }

    pub fn releaseMapped(self: *Ctx, buf: metal.Buffer, tracked_cap: usize, mapped: ?[]align(std.heap.page_size_min) u8) void {
        if (self.mustQuarantine()) {
            self.pool.quarantineMapped(self.allocator, buf, tracked_cap, mapped);
            return;
        }
        buf.release();
        if (tracked_cap > 0) self.pool.noteFree(tracked_cap);
        if (mapped) |m| {
            metal.commitResident();
            _ = std.c.munmap(m.ptr, m.len);
        }
    }

    pub fn acquirePooled(self: *Ctx, min_bytes: usize) metal.Error!PoolEntry {
        return self.pool.acquire(self.allocator, self.dev, min_bytes);
    }

    pub fn releasePooled(self: *Ctx, entry: PoolEntry) void {
        if (self.mustQuarantine()) {
            self.pool.quarantine(self.allocator, entry.buf, entry.cap);
            return;
        }
        self.pool.release(self.allocator, entry);
    }

    /// Releases idle pooled buffers and commits residency changes (safe at layer boundaries).
    pub fn drainPool(self: *Ctx) void {
        self.pool.drain(self.allocator);
        if (!self.anyQueueStalled() and !metal.hasRetiredQueues()) self.pool.drainQuarantine(self.allocator);
        metal.commitResident();
    }

    /// Attempts recovery of any stalled Metal 4 encoder queue (`queue` and `secondary_queue`).
    pub fn recoverStalledQueues(self: *Ctx) bool {
        var ok = self.queue.recoverAfterStall();
        const maybe_sq: ?*metal.Queue = blk: {
            _ = std.c.pthread_mutex_lock(&self.mu);
            defer _ = std.c.pthread_mutex_unlock(&self.mu);
            break :blk if (self.secondary_queue != null) &self.secondary_queue.? else null;
        };
        if (maybe_sq) |sq| ok = sq.recoverAfterStall() and ok;
        return ok;
    }

    pub fn begin(self: *Ctx) metal.Pass {
        return self.queue.begin();
    }

    pub fn beginSecondary(self: *Ctx) metal.Error!metal.Pass {
        const sq = blk: {
            _ = std.c.pthread_mutex_lock(&self.mu);
            defer _ = std.c.pthread_mutex_unlock(&self.mu);
            if (self.secondary_queue == null) {
                self.secondary_queue = try self.dev.newQueue();
            }
            break :blk &self.secondary_queue.?;
        };
        return sq.begin();
    }

    /// Waits for all work previously committed to both encoder queues to complete.
    pub fn sync(self: *Ctx) metal.Error!void {
        const pass = self.queue.begin();
        try pass.commit().wait();
        const maybe_sq: ?*metal.Queue = blk: {
            _ = std.c.pthread_mutex_lock(&self.mu);
            defer _ = std.c.pthread_mutex_unlock(&self.mu);
            break :blk if (self.secondary_queue != null) &self.secondary_queue.? else null;
        };
        if (maybe_sq) |sq| {
            const spass = sq.begin();
            try spass.commit().wait();
        }
        if (!self.anyQueueStalled() and !metal.hasRetiredQueues()) self.pool.drainQuarantine(self.allocator);
    }

    pub fn peakAllocatedBytes(self: *Ctx) usize {
        return @max(self.pool.peakBytes(), self.dev.currentAllocatedSize());
    }
};

pub const DefaultState = struct {
    mu: std.c.pthread_mutex_t = .{},
    ctx: std.atomic.Value(?*Ctx) = .init(null),
};

pub const default_state_cell = if (use_shared)
    host.shared_cell.SharedOwned(.bento_codecs, DefaultState, "bento_metal_ctx_default", .{})
else
    struct {
        var storage: DefaultState = .{};
        pub inline fn get() *DefaultState {
            return &storage;
        }
        pub inline fn keep() void {}
    };

/// Process-lifetime shared encoder Metal context (dedicated encoder queue + shared PSO cache).
/// Thread-safe via double-checked atomic load + mutex, shared across all bento `.o` units.
pub fn default() metal.Error!*Ctx {
    const state = default_state_cell.get();
    if (state.ctx.load(.acquire)) |c| return c;
    _ = std.c.pthread_mutex_lock(&state.mu);
    defer _ = std.c.pthread_mutex_unlock(&state.mu);
    if (state.ctx.load(.monotonic)) |c| return c;
    const allocated = std.heap.c_allocator.create(Ctx) catch return error.MetalBuffer;
    errdefer std.heap.c_allocator.destroy(allocated);
    allocated.* = try Ctx.init(std.heap.c_allocator);
    state.ctx.store(allocated, .release);
    return allocated;
}

const testing = std.testing;

test "metal_ctx: getOrCompile caches PSO and ReusableBuf runs zero-copy compute" {
    try requireGpu();
    var ctx = try Ctx.init(testing.allocator);
    defer ctx.deinit();

    const src: [:0]const u8 =
        \\#include <metal_stdlib>
        \\using namespace metal;
        \\kernel void double_vals(
        \\    device float* buf [[buffer(0)]],
        \\    uint gid [[thread_position_in_grid]]) {
        \\    buf[gid] = buf[gid] * 2.0f + 1.0f;
        \\}
    ;
    const p1 = try ctx.getOrCompile("test_double_vals", src, "double_vals", true);
    const p2 = try ctx.getOrCompile("test_double_vals", src, "double_vals", true);
    try testing.expectEqual(p1.raw, p2.raw);
    try testing.expect(p1.max_threads >= 64);

    var rbuf: ReusableBuf = .{};
    defer rbuf.deinit(&ctx);
    const n: usize = 32;
    const mb = try rbuf.ensure(&ctx, n * @sizeOf(f32));
    const vals = rbuf.slice(f32, n);
    for (vals, 0..) |*v, i| v.* = @floatFromInt(i);

    const pass = ctx.begin();
    pass.pipeline(p1);
    pass.buffer(mb, 0, 0);
    pass.dispatch(.{ .x = n }, .{ .x = n });
    try pass.commit().wait();

    for (vals, 0..) |v, i| {
        try testing.expectEqual(@as(f32, @floatFromInt(i)) * 2.0 + 1.0, v);
    }

    // Secondary queue execution on the same unified buffer.
    const pass2 = try ctx.beginSecondary();
    pass2.pipeline(p1);
    pass2.buffer(mb, 0, 0);
    pass2.dispatch(.{ .x = n }, .{ .x = n });
    try pass2.commit().wait();
    for (vals, 0..) |v, i| {
        const once = @as(f32, @floatFromInt(i)) * 2.0 + 1.0;
        try testing.expectEqual(once * 2.0 + 1.0, v);
    }
}
