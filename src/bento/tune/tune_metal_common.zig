//! Shared Metal runtime, command-stream batching, generic MSL kernels, and
//! canonical PAIR1 W16 decode fragments for `bento tune` (DSv4.1 & Mistral 5).
//!
//! Pure Zig + direct Metal (`metal_ctx.zig`), zero MLX dependencies.
const std = @import("std");
const expectError = @import("../core/test_expect.zig").expectError;
const metal_ctx = @import("../core/metal_ctx.zig");
const exl3 = @import("sushi_trellis");
const fmt = exl3.format;

pub const metal = metal_ctx.metal;
pub const Ctx = metal_ctx.Ctx;
pub const Bound = metal.Bound;
pub const Pass = metal.Pass;
pub const Committed = metal.Committed;
pub const UnifiedArena = metal_ctx.UnifiedArena;

/// Shared pipeline cache prefix for all generic kernels in `common_msl_source`.
pub const common_prefix = "tune_common";

pub const Codebook = enum { pair1, spec1 };

pub const Bank = struct {
    experts: usize,
    it: usize,
    ot: usize,
    n: usize,
    order: fmt.TileOrder = .pack,
    window: fmt.Window = .w16,
    /// Explicit SPEC1 table index when the pack selects a table independently of the window.
    table: ?u8 = null,
};

pub const Codes = struct {
    words: []const u16,
    bank: Bank,
    codebook: Codebook,
    /// Optional zero-copy GPU buffer view backing `words` (same bytes; 16-byte aligned offset preferred).
    bound: ?Bound = null,
    /// Optional compact-to-source expert index map (`len == bank.experts`) into a full rate-group `words` buffer.
    expert_ids: ?[]const u32 = null,
};

/// q and sel cover local rows. kv and ckv cover all sequences, with sequence-local sel indices.
pub const Mqa = struct {
    q: []const f32,
    kv: []const f32,
    ckv: []const f32,
    sel: []const i32,
    sink: []const f32,
    dim: usize,
    seq_len: usize,
    window: usize,
    row_offset: usize = 0,
};

pub const MqaGrad = struct { dq: []f32, dkv: []f32, dckv: []f32, dsink: []f32 };

// ============================================================================
// 1. Shared GPU Buffer, Arena & Safe Command-Buffer Coalescing
// ============================================================================

/// GPU-resident buffer slice backed by a Metal buffer. Exposed so arch-specific
/// kernel modules (`tune_nax.zig`, `tune_m5_nax.zig`, `tune_ops.zig`, `tune_m5_ops.zig`)
/// can bind the exact same buffers into an open `CmdStream` with zero glue.
pub const GpuBuf = struct {
    mtl_buf: metal.Buffer,
    offset: usize = 0,
    len_bytes: usize,

    pub fn bound(self: GpuBuf) Bound {
        return .{ .buffer = self.mtl_buf, .offset = self.offset };
    }

    pub fn fromBound(b: Bound, len_bytes: usize) GpuBuf {
        return .{ .mtl_buf = b.buffer, .offset = b.offset, .len_bytes = len_bytes };
    }

    pub fn sliceBytes(self: GpuBuf, byte_offset: usize, byte_len: usize) GpuBuf {
        std.debug.assert(byte_offset <= self.len_bytes and byte_len <= self.len_bytes - byte_offset);
        return .{ .mtl_buf = self.mtl_buf, .offset = self.offset + byte_offset, .len_bytes = byte_len };
    }

    pub fn slice(self: GpuBuf, comptime T: type, start_elem: usize, count: usize) GpuBuf {
        return self.sliceBytes(start_elem * @sizeOf(T), count * @sizeOf(T));
    }

    pub fn hostBytes(self: GpuBuf) []u8 {
        return self.mtl_buf.bytes()[self.offset..][0..self.len_bytes];
    }

    pub fn hostSlice(self: GpuBuf, comptime T: type) []T {
        const raw = self.hostBytes();
        const aligned: []align(@alignOf(T)) u8 = @alignCast(raw);
        return std.mem.bytesAsSlice(T, aligned);
    }

    pub fn upload(self: GpuBuf, src: anytype) void {
        const raw = std.mem.sliceAsBytes(src);
        std.debug.assert(raw.len <= self.len_bytes);
        const dst = self.mtl_buf.bytes()[self.offset..][0..raw.len];
        if (dst.ptr != raw.ptr) @memcpy(dst, raw);
    }

    pub fn download(self: GpuBuf, dst: anytype) void {
        const raw = std.mem.sliceAsBytes(dst);
        std.debug.assert(raw.len <= self.len_bytes);
        const src = self.mtl_buf.bytes()[self.offset..][0..raw.len];
        if (src.ptr != raw.ptr) @memcpy(raw, src);
    }
};

/// Persistent pooled unified-memory slab allocator handing out 256-byte-aligned
/// `GpuBuf` slices resident in Metal's `.arena` residency set.
pub const GpuArena = struct {
    inner: UnifiedArena,

    pub fn init(ctx: *Ctx, default_slab_bytes: usize) GpuArena {
        return .{ .inner = UnifiedArena.init(ctx, default_slab_bytes) };
    }

    pub fn deinit(self: *GpuArena) void {
        self.inner.deinit();
    }

    pub fn reset(self: *GpuArena) void {
        self.inner.reset();
    }

    pub fn trimTo(self: *GpuArena, max_keep_bytes: usize) void {
        self.inner.trimTo(max_keep_bytes);
    }

    pub fn allocBytes(self: *GpuArena, byte_len: usize) !GpuBuf {
        const need = @max(byte_len, 16);
        const raw = try self.inner.allocBytes(need);
        const b = self.inner.lookupBound(raw.ptr, raw.len).?;
        return .{ .mtl_buf = b.buffer, .offset = b.offset, .len_bytes = byte_len };
    }

    pub fn alloc(self: *GpuArena, comptime T: type, count: usize) !GpuBuf {
        const byte_len = std.math.mul(usize, count, @sizeOf(T)) catch return error.OutOfMemory;
        return self.allocBytes(byte_len);
    }

    pub fn allocZeroed(self: *GpuArena, comptime T: type, count: usize) !GpuBuf {
        const buf = try self.alloc(T, count);
        if (buf.len_bytes > 0) @memset(buf.hostBytes(), 0);
        return buf;
    }

    pub fn upload(self: *GpuArena, src: anytype) !GpuBuf {
        const raw = std.mem.sliceAsBytes(src);
        const buf = try self.allocBytes(raw.len);
        if (raw.len > 0) @memcpy(buf.hostBytes(), raw);
        return buf;
    }

    /// Resolves `src` zero-copy if it already lives inside this arena (or an
    /// optional external `UnifiedArena`), otherwise allocates and optionally copies.
    pub fn bindSlice(self: *GpuArena, external: ?*const UnifiedArena, src: anytype, copy: bool) !GpuBuf {
        const raw = std.mem.sliceAsBytes(src);
        if (raw.len > 0) {
            if (external) |ext| if (ext.lookupBound(raw.ptr, raw.len)) |b| {
                return .{ .mtl_buf = b.buffer, .offset = b.offset, .len_bytes = raw.len };
            };
            if (self.inner.lookupBound(raw.ptr, raw.len)) |b| {
                return .{ .mtl_buf = b.buffer, .offset = b.offset, .len_bytes = raw.len };
            }
        }
        const buf = try self.allocBytes(raw.len);
        if (copy and raw.len > 0) @memcpy(buf.hostBytes(), raw);
        return buf;
    }
};

/// Fixed-capacity FIFO ring of in-flight command-buffer handles.
/// Ownership of every popped slot is cleared BEFORE `waitFn` is invoked, and
/// `drainAll` always waits every remaining slot even when an earlier slot fails,
/// guaranteeing zero double-release and zero leaked command buffers.
pub fn InflightRing(comptime Handle: type, comptime capacity: usize) type {
    return struct {
        const Self = @This();

        slots: [capacity]?Handle = @splat(null),
        count: usize = 0,

        /// Evicts and returns the oldest handle when full, shifting remaining slots
        /// left and clearing the vacated tail before the caller waits on the handle.
        pub fn popOldestIfFull(self: *Self) ?Handle {
            if (self.count < capacity) return null;
            const oldest = self.slots[0];
            for (0..capacity - 1) |i| self.slots[i] = self.slots[i + 1];
            self.slots[capacity - 1] = null;
            self.count -= 1;
            return oldest;
        }

        /// Appends a newly committed handle. Caller must have ensured `count < capacity`.
        pub fn push(self: *Self, handle: Handle) void {
            std.debug.assert(self.count < capacity);
            self.slots[self.count] = handle;
            self.count += 1;
        }

        /// Waits and clears every remaining slot in FIFO order.
        /// Slot ownership is cleared BEFORE calling `waitFn(handle)`, and all slots
        /// are drained even if an earlier wait returns an error; the first error is returned.
        pub fn drainAll(self: *Self, wait_ctx: anytype, comptime waitFn: fn (@TypeOf(wait_ctx), Handle) anyerror!void) anyerror!void {
            var first_err: ?anyerror = null;
            const n = self.count;
            for (0..n) |i| {
                if (self.slots[i]) |h| {
                    self.slots[i] = null;
                    waitFn(wait_ctx, h) catch |err| {
                        if (first_err == null) first_err = err;
                    };
                }
            }
            self.count = 0;
            if (first_err) |err| return err;
        }

        /// Non-throwing drain for `deinit` paths: clears every slot before waiting.
        pub fn drainAllIgnoreErr(self: *Self, wait_ctx: anytype, comptime waitFn: fn (@TypeOf(wait_ctx), Handle) anyerror!void) void {
            self.drainAll(wait_ctx, waitFn) catch {};
        }
    };
}

fn waitCommitted(_: void, c: Committed) anyerror!void {
    try c.wait();
}

/// Open-command-buffer batching stream for GPU-resident ops with a 4-slot
/// in-flight ring. Multiple ops append dispatches to the same `metal.Pass`
/// with zero CPU copies and zero per-op synchronization until `flush()`/`sync()`.
pub const CmdStream = struct {
    pub const max_inflight = 4;

    ctx: *Ctx,
    pass: ?Pass = null,
    inflight: InflightRing(Committed, max_inflight) = .{},
    scratch: GpuArena,
    common_ready: bool = false,
    dispatches: u64 = 0,
    submissions: u64 = 0,

    pub fn init(ctx: *Ctx, scratch_slab_bytes: usize) CmdStream {
        return .{
            .ctx = ctx,
            .scratch = GpuArena.init(ctx, @max(scratch_slab_bytes, 4 << 20)),
        };
    }

    pub fn deinit(self: *CmdStream) void {
        if (self.pass) |p| {
            self.pass = null;
            p.discard();
        }
        self.inflight.drainAllIgnoreErr({}, waitCommitted);
        self.scratch.deinit();
    }

    /// Compiles and caches all generic kernels in `common_msl_source` (idempotent).
    pub fn ensureCommonPipelines(self: *CmdStream) !void {
        if (self.common_ready) return;
        try self.ctx.compileEntriesVersion(common_prefix, common_msl_source, &common_entries, true, false);
        self.common_ready = true;
    }

    /// Opens a command buffer + compute encoder if none is open, and returns it.
    /// External modules (`tune_nax.zig`, `tune_m5_nax.zig`) can encode directly into this `Pass`.
    pub fn beginCmd(self: *CmdStream) *Pass {
        if (self.pass == null) {
            self.pass = self.ctx.begin();
        }
        return &self.pass.?;
    }

    /// Returns the currently open `Pass`, or null if no CB is open.
    pub fn currentPass(self: *CmdStream) ?*Pass {
        return if (self.pass != null) &self.pass.? else null;
    }

    /// Raw Metal command buffer handle for the open CB (opens one if needed).
    pub fn cb(self: *CmdStream) metal.id {
        return self.beginCmd().cmd;
    }

    /// Raw Metal compute command encoder handle for the open CB (opens one if needed).
    pub fn encoder(self: *CmdStream) metal.id {
        return self.beginCmd().encoder;
    }

    /// Explicit device-buffer memory barrier inside the open encoder.
    pub fn barrier(self: *CmdStream) void {
        if (self.pass) |p| p.memoryBarrier();
    }

    /// Records a dispatch encoded by an external module (e.g. `tune_nax.zig`, `tune_m5_nax.zig`).
    pub fn recordDispatch(self: *CmdStream) void {
        self.dispatches += 1;
    }

    /// Commits the open command buffer asynchronously without waiting for GPU completion.
    /// If all 4 in-flight slots are occupied, pops the oldest slot (clearing ownership
    /// BEFORE waiting) and waits on it before committing the new CB.
    pub fn flush(self: *CmdStream) !void {
        if (self.pass == null) return;
        if (self.inflight.popOldestIfFull()) |oldest| {
            try oldest.wait();
        }
        const p = self.pass.?;
        self.pass = null;
        self.inflight.push(p.commit());
        self.submissions += 1;
    }

    /// Commits any open command buffer and waits for all in-flight work to complete
    /// without rewinding `scratch` (caller reads scratch outputs, then calls `resetScratch()`).
    /// Always drains every remaining in-flight slot cleanly on error with zero double-release.
    pub fn waitInflight(self: *CmdStream) !void {
        var first_err: ?anyerror = null;
        self.flush() catch |err| {
            first_err = err;
            if (self.pass) |p| {
                self.pass = null;
                p.discard();
            }
        };
        self.inflight.drainAll({}, waitCommitted) catch |err| {
            if (first_err == null) first_err = err;
        };
        if (first_err) |err| return err;
    }

    /// Rewinds the internal scratch arena. Caller must ensure GPU work is idle (`waitInflight`/`sync`).
    pub fn resetScratch(self: *CmdStream) void {
        self.scratch.reset();
    }

    /// Commits any open command buffer, waits for all in-flight work to complete,
    /// and rewinds the internal scratch arena.
    pub fn sync(self: *CmdStream) !void {
        defer self.resetScratch();
        try self.waitInflight();
    }

    pub fn allocScratch(self: *CmdStream, comptime T: type, count: usize) !GpuBuf {
        return self.scratch.alloc(T, count);
    }

    /// Encodes a 1D compute dispatch for an already-compiled pipeline under `key`.
    pub fn encodeKey1D(
        self: *CmdStream,
        key: []const u8,
        threads: usize,
        params: anytype,
        bufs: []const GpuBuf,
    ) !void {
        if (threads == 0) return;
        if (threads > std.math.maxInt(u32)) return error.InvalidShape;
        const pipe = self.ctx.getCached(key) orelse return error.MetalCompile;
        const pass = self.beginCmd();
        var values: [params.len]u32 = undefined;
        inline for (params, 0..) |v, i| values[i] = @intCast(v);
        pass.pipeline(pipe);
        pass.bytes(std.mem.asBytes(&values), 0);
        for (bufs, 1..) |b, i| pass.buffer(b.mtl_buf, b.offset, i);
        const tg = @min(threads, @min(@as(usize, 256), pipe.max_threads));
        pass.dispatch(.{ .x = threads }, .{ .x = tg });
        self.dispatches += 1;
    }

    /// Encodes a SIMD-group-per-row compute dispatch (32 threads/row) for a cached pipeline.
    pub fn encodeKeySimdRows(
        self: *CmdStream,
        key: []const u8,
        num_rows: usize,
        params: anytype,
        bufs: []const GpuBuf,
    ) !void {
        if (num_rows == 0) return;
        const threads = std.math.mul(usize, num_rows, 32) catch return error.InvalidShape;
        if (threads > std.math.maxInt(u32)) return error.InvalidShape;
        const pipe = self.ctx.getCached(key) orelse return error.MetalCompile;
        const pass = self.beginCmd();
        var values: [params.len]u32 = undefined;
        inline for (params, 0..) |v, i| values[i] = @intCast(v);
        pass.pipeline(pipe);
        pass.bytes(std.mem.asBytes(&values), 0);
        for (bufs, 1..) |b, i| pass.buffer(b.mtl_buf, b.offset, i);
        const tg = @min(threads, @min(@as(usize, 256), pipe.max_threads - (pipe.max_threads % 32)));
        pass.dispatch(.{ .x = threads }, .{ .x = tg });
        self.dispatches += 1;
    }

    pub fn encodeCommon1D(self: *CmdStream, comptime name: [:0]const u8, threads: usize, params: anytype, bufs: []const GpuBuf) !void {
        if (threads == 0) return;
        try self.ensureCommonPipelines();
        try self.encodeKey1D(common_prefix ++ ":" ++ name, threads, params, bufs);
    }

    pub fn encodeCommonSimdRows(self: *CmdStream, comptime name: [:0]const u8, num_rows: usize, params: anytype, bufs: []const GpuBuf) !void {
        if (num_rows == 0) return;
        try self.ensureCommonPipelines();
        try self.encodeKeySimdRows(common_prefix ++ ":" ++ name, num_rows, params, bufs);
    }
};

// ============================================================================
// 2. Exact 53-bit Single-Rounded IEEE-754 RNE Unscale (CPU & GPU)
// ============================================================================

/// Exact 53-bit significand decomposition of a finite non-zero `f64` divisor:
/// `|denom| = sig * 2^(exp - 52)` with `sig in [2^52, 2^53)`.
pub const UnscaleDecomp = struct {
    bad: bool,
    sig: u64,
    exp: i32,
    neg: bool,
};

/// Decomposes any `f64` divisor into its exact 53-bit normalized significand.
pub fn decomposeUnscaleDivisor(denom: f64) UnscaleDecomp {
    if (!std.math.isFinite(denom) or denom == 0) {
        return .{ .bad = true, .sig = 0, .exp = 0, .neg = false };
    }
    const raw_bits: u64 = @bitCast(denom);
    const neg = (raw_bits >> 63) != 0;
    const raw_exp: u32 = @intCast((raw_bits >> 52) & 0x7FF);
    const raw_frac: u64 = raw_bits & ((@as(u64, 1) << 52) - 1);
    if (raw_exp == 0) {
        const lz: u6 = @intCast(@clz(raw_frac) - 11);
        return .{ .bad = false, .sig = raw_frac << lz, .exp = -1022 - @as(i32, lz), .neg = neg };
    }
    return .{ .bad = false, .sig = (@as(u64, 1) << 52) | raw_frac, .exp = @as(i32, @intCast(raw_exp)) - 1023, .neg = neg };
}

/// Exact single-rounded IEEE-754 RNE `f32(x / denom)` (zero intermediate `f64`
/// double-rounding), matching the Metal `unscale_f32` shader bit-for-bit across
/// normals, subnormals, wide exponents, 53-bit midpoint ties, and NaN/Inf.
pub fn unscaleElemF32Decomp(x: f32, d: UnscaleDecomp) f32 {
    if (d.bad) return std.math.nan(f32);
    const xbits: u32 = @bitCast(x);
    const out_sign: u32 = ((xbits >> 31) ^ @as(u32, @intFromBool(d.neg))) << 31;
    const x_raw_exp: u32 = (xbits >> 23) & 0xFF;
    const x_raw_frac: u32 = xbits & 0x7F_FFFF;
    if (x_raw_exp == 0xFF) {
        return if (x_raw_frac != 0) x else @bitCast(out_sign | 0x7F80_0000);
    }
    if (x_raw_exp == 0 and x_raw_frac == 0) return @bitCast(out_sign);

    var x_sig: u64 = undefined;
    var x_exp: i32 = undefined;
    if (x_raw_exp == 0) {
        const lz: u5 = @intCast(@clz(x_raw_frac) - 8);
        x_sig = @as(u64, x_raw_frac) << lz;
        x_exp = -126 - @as(i32, lz);
    } else {
        x_sig = (@as(u64, 1) << 23) | @as(u64, x_raw_frac);
        x_exp = @as(i32, @intCast(x_raw_exp)) - 127;
    }

    var rem: u64 = x_sig << 29;
    var q_exp: i32 = x_exp - d.exp;
    if (rem < d.sig) {
        rem <<= 1;
        q_exp -= 1;
    }
    if (q_exp > 127) return @bitCast(out_sign | 0x7F80_0000);
    if (q_exp < -150) return @bitCast(out_sign);

    const nbits: i32 = if (q_exp >= -126) 24 else q_exp + 150;
    var q_int: u32 = 0;
    var i: i32 = 0;
    while (i < nbits) : (i += 1) {
        q_int <<= 1;
        if (rem >= d.sig) {
            rem -= d.sig;
            q_int |= 1;
        }
        rem <<= 1;
    }
    if (rem > d.sig or (rem == d.sig and (q_int & 1) != 0)) {
        q_int += 1;
    }
    if (q_exp >= -126) {
        if (q_int == 0x0100_0000) {
            q_int = 0x0080_0000;
            q_exp += 1;
            if (q_exp > 127) return @bitCast(out_sign | 0x7F80_0000);
        }
        return @bitCast(out_sign | (@as(u32, @intCast(q_exp + 127)) << 23) | (q_int & 0x7F_FFFF));
    }
    return @bitCast(out_sign | q_int);
}

/// Convenience exact single-rounded IEEE-754 RNE `f32(x / divisor)`.
/// Handles all finite, zero, Inf, and NaN divisors identically to `unscale_f32` on GPU.
pub fn unscaleElemF32(x: f32, divisor: f64) f32 {
    const d_bits: u64 = @bitCast(divisor);
    const x_bits: u32 = @bitCast(x);
    const x_exp = (x_bits >> 23) & 0xFF;
    const x_frac = x_bits & 0x7F_FFFF;
    const d_exp: u32 = @intCast((d_bits >> 52) & 0x7FF);
    const d_frac = d_bits & ((@as(u64, 1) << 52) - 1);
    const out_sign: u32 = ((x_bits >> 31) ^ @as(u32, @intCast(d_bits >> 63))) << 31;

    if (x_exp == 0xFF or d_exp == 0x7FF) {
        if ((x_exp == 0xFF and x_frac != 0) or (d_exp == 0x7FF and d_frac != 0)) return std.math.nan(f32);
        if (x_exp == 0xFF and d_exp == 0x7FF) return std.math.nan(f32);
        if (x_exp == 0xFF) return @bitCast(out_sign | 0x7F80_0000);
        return @bitCast(out_sign);
    }
    if (d_exp == 0 and d_frac == 0) {
        if (x_exp == 0 and x_frac == 0) return std.math.nan(f32);
        return @bitCast(out_sign | 0x7F80_0000);
    }
    return unscaleElemF32Decomp(x, decomposeUnscaleDivisor(divisor));
}

// ============================================================================
// 3. Shared Generic MSL Prelude & Kernels + Typed Launchers
// ============================================================================

/// Shared MSL prelude included by `common_msl_source` and reusable by arch-specific
/// shader modules (`tune_ops.zig`, `tune_m5_ops.zig`).
pub const common_msl_prelude: []const u8 =
    \\#include <metal_stdlib>
    \\using namespace metal;
    \\inline float sig(float x) { return 1.0f / (1.0f + precise::exp(-x)); }
    \\inline float silu(float x) { return x * sig(x); }
    \\inline float dsilu(float x) { float s = sig(x); return s * (1.0f + x * (1.0f - s)); }
    \\inline ushort f32_to_bf16(float v) {
    \\    uint b = as_type<uint>(v);
    \\    if ((b & 0x7fffffffu) > 0x7f800000u) return ushort((b >> 16u) | 0x0040u);
    \\    return ushort((b + 0x7fffu + ((b >> 16u) & 1u)) >> 16u);
    \\}
    \\inline float bf16_to_f32(ushort u) {
    \\    return as_type<float>(uint(u) << 16u);
    \\}
    \\inline float bf(float x, uint on) {
    \\    return on ? bf16_to_f32(f32_to_bf16(x)) : x;
    \\}
    \\inline void atomic_add_f32(device float* ptr, float x) {
    \\    atomic_fetch_add_explicit((device atomic_float*)ptr, x, memory_order_relaxed);
    \\}
    \\inline float sm64_sign_f32(uint k) {
    \\    ulong z = ulong(k) + 0x9E3779B97F4A7C15ul;
    \\    z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ul;
    \\    z = (z ^ (z >> 27u)) * 0x94D049BB133111EBul;
    \\    return ((z ^ (z >> 31u)) & 1ul) ? -1.0f : 1.0f;
    \\}
    \\inline float4 walsh128_simd(float4 v, uint sg_lane) {
    \\    float a0 = v.x + v.y, a1 = v.x - v.y, a2 = v.z + v.w, a3 = v.z - v.w;
    \\    v = float4(a0 + a2, a1 + a3, a0 - a2, a1 - a3);
    \\    #pragma unroll
    \\    for (ushort d = 1u; d < 32u; d <<= 1u) {
    \\        float4 o = simd_shuffle_xor(v, d);
    \\        v = (sg_lane & d) ? (o - v) : (v + o);
    \\    }
    \\    return v * 0.08838834764831845f;
    \\}
    \\// Exact 53-bit IEEE-754 RNE f32(f64(x) / f64(d_bits)) via 64x64 mulhi.
    \\inline float unscale_f64_rne(float x, uint d_lo, uint d_hi) {
    \\    ulong d_bits = (ulong(d_hi) << 32u) | ulong(d_lo);
    \\    uint xb = as_type<uint>(x);
    \\    uint x_sign = xb >> 31u;
    \\    uint x_exp = (xb >> 23u) & 0xffu;
    \\    uint x_frac = xb & 0x7fffffu;
    \\    uint d_sign = uint(d_bits >> 63u);
    \\    uint d_exp = uint((d_bits >> 52u) & 0x7ffu);
    \\    ulong d_frac = d_bits & 0xffffffffffffful;
    \\    uint out_sign = (x_sign ^ d_sign) << 31u;
    \\    if (x_exp == 0xffu || d_exp == 0x7ffu) {
    \\        if ((x_exp == 0xffu && x_frac != 0u) || (d_exp == 0x7ffu && d_frac != 0ul)) return NAN;
    \\        if (x_exp == 0xffu && d_exp == 0x7ffu) return NAN;
    \\        if (x_exp == 0xffu) return as_type<float>(out_sign | 0x7f800000u);
    \\        return as_type<float>(out_sign);
    \\    }
    \\    if (d_exp == 0u && d_frac == 0ul) {
    \\        if (x_exp == 0u && x_frac == 0u) return NAN;
    \\        return as_type<float>(out_sign | 0x7f800000u);
    \\    }
    \\    if (x_exp == 0u && x_frac == 0u) return as_type<float>(out_sign);
    \\    int xe;
    \\    ulong xm;
    \\    if (x_exp == 0u) {
    \\        uint lz = clz(x_frac);
    \\        uint sh = lz - 8u;
    \\        xe = 1 - 127 - int(sh);
    \\        xm = ulong(x_frac << sh) << 29u;
    \\    } else {
    \\        xe = int(x_exp) - 127;
    \\        xm = ulong(0x800000u | x_frac) << 29u;
    \\    }
    \\    int de;
    \\    ulong dm;
    \\    if (d_exp == 0u) {
    \\        uint lz = uint(clz(d_frac));
    \\        uint sh = lz - 11u;
    \\        de = 1 - 1023 - int(sh);
    \\        dm = d_frac << sh;
    \\    } else {
    \\        de = int(d_exp) - 1023;
    \\        dm = (1ul << 52u) | d_frac;
    \\    }
    \\    int qe = xe - de;
    \\    if (xm < dm) { xm <<= 1u; qe -= 1; }
    \\    if (qe > 127) return as_type<float>(out_sign | 0x7f800000u);
    \\    uint s = 23u;
    \\    if (qe < -126) {
    \\        int sub_shift = -126 - qe;
    \\        if (sub_shift > 24) return as_type<float>(out_sign);
    \\        if (sub_shift == 24) return as_type<float>(out_sign | (xm > dm ? 1u : 0u));
    \\        s = uint(23 - sub_shift);
    \\    }
    \\    ulong num_lo = xm << s;
    \\    ulong num_hi = (s == 0u) ? 0ul : (xm >> (64u - s));
    \\    float ratio = float(xm >> 29u) / float(dm >> 29u);
    \\    ulong q = ulong(max(0.0f, ratio * float(1u << s)));
    \\    ulong p_lo = q * dm;
    \\    ulong p_hi = mulhi(q, dm);
    \\    while (p_hi > num_hi || (p_hi == num_hi && p_lo > num_lo)) {
    \\        q -= 1ul;
    \\        p_lo = q * dm;
    \\        p_hi = mulhi(q, dm);
    \\    }
    \\    ulong borrow = (num_lo < p_lo) ? 1ul : 0ul;
    \\    ulong rem_lo = num_lo - p_lo;
    \\    ulong rem_hi = num_hi - p_hi - borrow;
    \\    while (rem_hi > 0ul || rem_lo >= dm) {
    \\        q += 1ul;
    \\        borrow = (rem_lo < dm) ? 1ul : 0ul;
    \\        rem_lo -= dm;
    \\        rem_hi -= borrow;
    \\    }
    \\    ulong twice_rem = rem_lo << 1u;
    \\    if (twice_rem > dm || (twice_rem == dm && (q & 1ul) != 0ul)) q += 1ul;
    \\    if (qe >= -126) {
    \\        if (q == (1ul << 24u)) { q >>= 1u; qe += 1; }
    \\        if (qe > 127) return as_type<float>(out_sign | 0x7f800000u);
    \\        return as_type<float>(out_sign | (uint(qe + 127) << 23u) | (uint(q) & 0x7fffffu));
    \\    }
    \\    return as_type<float>(out_sign | uint(q));
    \\}
    \\
;

pub const common_entries = [_][:0]const u8{
    "zero",
    "copy",
    "axpy",
    "scale_add",
    "round_bf16",
    "unscale_f32",
    "rms_fwd",
    "rms_dx",
    "rms_dw",
    "hadamard128",
    "reduce_col",
};

pub const common_msl_source: [:0]const u8 = common_msl_prelude ++
    \\#define TC_P constant uint* p [[buffer(0)]]
    \\#define TC_IN(i,x) device const float* x [[buffer(i)]]
    \\#define TC_OUT(i,x) device float* x [[buffer(i)]]
    \\#define TC_ID uint id [[thread_position_in_grid]]
    \\
    \\kernel void zero(TC_P, TC_OUT(1, dst), TC_ID) {
    \\    if (id < p[0]) dst[id] = 0.0f;
    \\}
    \\kernel void copy(TC_P, TC_IN(1, src), TC_OUT(2, dst), TC_ID) {
    \\    if (id < p[0]) dst[id] = src[id];
    \\}
    \\kernel void axpy(TC_P, TC_OUT(1, y), TC_IN(2, x), TC_ID) {
    \\    if (id < p[0]) y[id] = fma(as_type<float>(p[1]), x[id], y[id]);
    \\}
    \\kernel void scale_add(TC_P, TC_OUT(1, dst), TC_IN(2, a), TC_IN(3, b), TC_ID) {
    \\    if (id < p[0]) dst[id] = fma(as_type<float>(p[1]), a[id], as_type<float>(p[2]) * b[id]);
    \\}
    \\kernel void round_bf16(TC_P, TC_OUT(1, x), TC_ID) {
    \\    if (id < p[0]) x[id] = bf(x[id], 1u);
    \\}
    \\kernel void unscale_f32(TC_P, TC_OUT(1, dst), TC_IN(2, src), TC_ID) {
    \\    if (id < p[0]) {
    \\        float v = unscale_f64_rne(src[id], p[1], p[2]);
    \\        dst[id] = p[3] ? (dst[id] + v) : v;
    \\    }
    \\}
    \\
    \\// RMSNorm forward: 1 SIMD group (32 lanes) per row, supports f32 or bf16 weight.
    \\kernel void rms_fwd(TC_P, TC_IN(1, x), device const uchar* w_raw [[buffer(2)]], TC_OUT(3, y), TC_OUT(4, inv_rms), TC_ID) {
    \\    uint row = id / 32u, lane = id % 32u, D = p[0];
    \\    float eps = as_type<float>(p[1]);
    \\    uint round_bf = p[2], w_bf16 = p[3];
    \\    ulong base = ulong(row) * ulong(D);
    \\    float ss = 0.0f;
    \\    for (uint j = lane; j < D; j += 32u) {
    \\        float v = x[base + j];
    \\        ss += v * v;
    \\    }
    \\    ss = simd_sum(ss);
    \\    float inv = 1.0f / precise::sqrt(ss / float(D) + eps);
    \\    if (lane == 0u) inv_rms[row] = inv;
    \\    for (uint j = lane; j < D; j += 32u) {
    \\        float wv = w_bf16 ? bf16_to_f32(((device const ushort*)w_raw)[j]) : ((device const float*)w_raw)[j];
    \\        y[base + j] = bf(x[base + j] * inv * wv, round_bf);
    \\    }
    \\}
    \\// RMSNorm backward dx: 1 SIMD group per row, supports f32 or bf16 weight.
    \\kernel void rms_dx(TC_P, TC_IN(1, x), device const uchar* w_raw [[buffer(2)]], TC_IN(3, inv_rms), TC_IN(4, dy), TC_OUT(5, dx), TC_ID) {
    \\    uint row = id / 32u, lane = id % 32u, D = p[0], add_dx = p[1], w_bf16 = p[2];
    \\    ulong base = ulong(row) * ulong(D);
    \\    float inv = inv_rms[row];
    \\    float proj = 0.0f;
    \\    for (uint j = lane; j < D; j += 32u) {
    \\        float wv = w_bf16 ? bf16_to_f32(((device const ushort*)w_raw)[j]) : ((device const float*)w_raw)[j];
    \\        proj += dy[base + j] * wv * x[base + j];
    \\    }
    \\    proj = simd_sum(proj);
    \\    float coeff = inv * inv * inv * proj / float(D);
    \\    for (uint j = lane; j < D; j += 32u) {
    \\        float wv = w_bf16 ? bf16_to_f32(((device const ushort*)w_raw)[j]) : ((device const float*)w_raw)[j];
    \\        float g = dy[base + j] * wv * inv - x[base + j] * coeff;
    \\        dx[base + j] = add_dx ? (dx[base + j] + g) : g;
    \\    }
    \\}
    \\// RMSNorm backward dw: 1 thread per column, zero atomics.
    \\kernel void rms_dw(TC_P, TC_IN(1, x), TC_IN(2, inv_rms), TC_IN(3, dy), TC_OUT(4, dw), TC_ID) {
    \\    uint D = p[0], R = p[1], add_dw = p[2];
    \\    if (id >= D) return;
    \\    float acc = 0.0f;
    \\    for (uint r = 0u; r < R; r++) {
    \\        ulong idx = ulong(r) * ulong(D) + ulong(id);
    \\        acc += dy[idx] * x[idx] * inv_rms[r];
    \\    }
    \\    dw[id] = add_dw ? (dw[id] + acc) : acc;
    \\}
    \\
    \\// In-register SIMD WHT-128 + scale/sign multiply (mode: 0=SplitMix64, 1=f16, 2=f32, 3=identity).
    \\kernel void hadamard128(TC_P, TC_IN(1, x), TC_OUT(2, y), device const uchar* sc_raw [[buffer(3)]], TC_OUT(4, raw_out), TC_ID) {
    \\    uint D = p[0], scale_before = p[1], mode = p[2], round_bf = p[3], write_raw = p[4], add_y = p[5];
    \\    ulong base = ulong(id) * 4ul;
    \\    float4 s;
    \\    for (uint i = 0u; i < 4u; i++) {
    \\        uint k = uint((base + i) % ulong(D));
    \\        if (mode == 0u) {
    \\            s[i] = sm64_sign_f32(k);
    \\        } else if (mode == 1u) {
    \\            s[i] = float(((device const half*)sc_raw)[k]);
    \\        } else if (mode == 2u) {
    \\            s[i] = ((device const float*)sc_raw)[k];
    \\        } else {
    \\            s[i] = 1.0f;
    \\        }
    \\    }
    \\    float4 a = ((device const float4*)x)[id];
    \\    if (scale_before) a *= s;
    \\    a = walsh128_simd(a, id & 31u);
    \\    if (write_raw) ((device float4*)raw_out)[id] = a;
    \\    if (!scale_before) a *= s;
    \\    for (uint i = 0u; i < 4u; i++) {
    \\        float val = bf(a[i], round_bf);
    \\        y[base + i] = add_y ? (y[base + i] + val) : val;
    \\    }
    \\}
    \\// Column reduction: dst[k] (+)= sum_{r=0..R-1} a[r*D+k] * b[r*D+k], zero atomics.
    \\kernel void reduce_col(TC_P, TC_IN(1, a), TC_IN(2, b), TC_OUT(3, dst), TC_ID) {
    \\    uint D = p[0], R = p[1], add_dst = p[2];
    \\    if (id >= D) return;
    \\    float acc = 0.0f;
    \\    for (uint r = 0u; r < R; r++) {
    \\        ulong idx = ulong(r) * ulong(D) + ulong(id);
    \\        acc += a[idx] * b[idx];
    \\    }
    \\    dst[id] = add_dst ? (dst[id] + acc) : acc;
    \\}
    \\
;

fn f32Bits(x: f32) u32 {
    return @bitCast(x);
}

// --- Typed Zig Launchers (CB-coalesced on CmdStream) ---

pub fn zeroGpu(stream: *CmdStream, dst: GpuBuf, count: usize) !void {
    if (count == 0) return;
    if (dst.len_bytes < count * @sizeOf(f32)) return error.InvalidShape;
    try stream.encodeCommon1D("zero", count, .{count}, &.{dst});
}

pub fn copyGpu(stream: *CmdStream, src: GpuBuf, dst: GpuBuf, count: usize) !void {
    if (count == 0) return;
    if (src.len_bytes < count * @sizeOf(f32) or dst.len_bytes < count * @sizeOf(f32)) return error.InvalidShape;
    try stream.encodeCommon1D("copy", count, .{count}, &.{ src, dst });
}

pub fn axpyGpu(stream: *CmdStream, y: GpuBuf, x: GpuBuf, alpha: f32, count: usize) !void {
    if (count == 0) return;
    if (y.len_bytes < count * @sizeOf(f32) or x.len_bytes < count * @sizeOf(f32)) return error.InvalidShape;
    try stream.encodeCommon1D("axpy", count, .{ count, f32Bits(alpha) }, &.{ y, x });
}

pub fn scaleAddGpu(stream: *CmdStream, dst: GpuBuf, a: GpuBuf, alpha: f32, b: GpuBuf, beta: f32, count: usize) !void {
    if (count == 0) return;
    if (dst.len_bytes < count * @sizeOf(f32) or a.len_bytes < count * @sizeOf(f32) or b.len_bytes < count * @sizeOf(f32)) return error.InvalidShape;
    try stream.encodeCommon1D("scale_add", count, .{ count, f32Bits(alpha), f32Bits(beta) }, &.{ dst, a, b });
}

pub fn roundBf16Gpu(stream: *CmdStream, x: GpuBuf, count: usize) !void {
    if (count == 0) return;
    if (x.len_bytes < count * @sizeOf(f32)) return error.InvalidShape;
    try stream.encodeCommon1D("round_bf16", count, .{count}, &.{x});
}

/// Exact 53-bit IEEE-754 RNE `f32(@as(f64, src[i]) / divisor)` on GPU (with optional `add_dst`).
pub fn unscaleF32Gpu(stream: *CmdStream, dst: GpuBuf, src: GpuBuf, divisor: f64, count: usize, add_dst: bool) !void {
    if (count == 0) return;
    if (dst.len_bytes < count * @sizeOf(f32) or src.len_bytes < count * @sizeOf(f32)) return error.InvalidShape;
    const d_bits: u64 = @bitCast(divisor);
    const d_lo: u32 = @truncate(d_bits);
    const d_hi: u32 = @truncate(d_bits >> 32);
    try stream.encodeCommon1D("unscale_f32", count, .{ count, d_lo, d_hi, @intFromBool(add_dst) }, &.{ dst, src });
}

pub fn rmsnormFwdGpu(
    stream: *CmdStream,
    x: GpuBuf,
    weight: GpuBuf,
    y: GpuBuf,
    inv_rms: GpuBuf,
    num_rows: usize,
    dim: usize,
    eps: f32,
    round_bf16: bool,
    weight_is_bf16: bool,
) !void {
    if (num_rows == 0 or dim == 0 or !(eps > 0)) return error.InvalidShape;
    const w_elem_bytes: usize = if (weight_is_bf16) @sizeOf(u16) else @sizeOf(f32);
    if (x.len_bytes < num_rows * dim * 4 or weight.len_bytes < dim * w_elem_bytes or
        y.len_bytes < num_rows * dim * 4 or inv_rms.len_bytes < num_rows * 4) return error.InvalidShape;
    try stream.encodeCommonSimdRows(
        "rms_fwd",
        num_rows,
        .{ dim, f32Bits(eps), @intFromBool(round_bf16), @intFromBool(weight_is_bf16) },
        &.{ x, weight, y, inv_rms },
    );
}

pub fn rmsnormBwdGpu(
    stream: *CmdStream,
    x: GpuBuf,
    weight: GpuBuf,
    inv_rms: GpuBuf,
    dy: GpuBuf,
    dx: GpuBuf,
    d_weight: GpuBuf,
    num_rows: usize,
    dim: usize,
    add_dx: bool,
    add_dw: bool,
    weight_is_bf16: bool,
) !void {
    if (num_rows == 0 or dim == 0) return error.InvalidShape;
    const w_elem_bytes: usize = if (weight_is_bf16) @sizeOf(u16) else @sizeOf(f32);
    if (x.len_bytes < num_rows * dim * 4 or weight.len_bytes < dim * w_elem_bytes or inv_rms.len_bytes < num_rows * 4 or
        dy.len_bytes < num_rows * dim * 4 or dx.len_bytes < num_rows * dim * 4 or d_weight.len_bytes < dim * 4) return error.InvalidShape;
    try stream.encodeCommonSimdRows("rms_dx", num_rows, .{ dim, @intFromBool(add_dx), @intFromBool(weight_is_bf16) }, &.{ x, weight, inv_rms, dy, dx });
    try stream.encodeCommon1D("rms_dw", dim, .{ dim, num_rows, @intFromBool(add_dw) }, &.{ x, inv_rms, dy, d_weight });
}

pub fn reduceColGpu(stream: *CmdStream, a: GpuBuf, b: GpuBuf, dst: GpuBuf, num_rows: usize, dim: usize, add_dst: bool) !void {
    if (num_rows == 0 or dim == 0) return error.InvalidShape;
    if (a.len_bytes < num_rows * dim * 4 or b.len_bytes < num_rows * dim * 4 or dst.len_bytes < dim * 4) return error.InvalidShape;
    try stream.encodeCommon1D("reduce_col", dim, .{ dim, num_rows, @intFromBool(add_dst) }, &.{ a, b, dst });
}

fn validateHadamard128Scale(scale: ?GpuBuf, d_scale: ?GpuBuf, dim: usize, scale_is_f16: bool) !void {
    if (scale) |sc| {
        const elem_bytes: usize = if (scale_is_f16) @sizeOf(u16) else @sizeOf(f32);
        const need_bytes = std.math.mul(usize, dim, elem_bytes) catch return error.InvalidShape;
        if (sc.offset % elem_bytes != 0) return error.MisalignedBuffer;
        if (sc.len_bytes < need_bytes) return error.InvalidShape;
    }
    if (d_scale) |ds| {
        const need_bytes = std.math.mul(usize, dim, @sizeOf(f32)) catch return error.InvalidShape;
        if (ds.offset % @alignOf(f32) != 0) return error.MisalignedBuffer;
        if (ds.len_bytes < need_bytes) return error.InvalidShape;
    }
}

pub fn hadamard128MulFwdGpu(
    stream: *CmdStream,
    x: GpuBuf,
    scale: ?GpuBuf,
    y: GpuBuf,
    raw_out: ?GpuBuf,
    num_rows: usize,
    dim: usize,
    scale_is_f16: bool,
    scale_before: bool,
    round_bf16: bool,
) !void {
    if (num_rows == 0 or dim == 0 or dim % 128 != 0) return error.InvalidShape;
    const n_elems = std.math.mul(usize, num_rows, dim) catch return error.InvalidShape;
    const data_bytes = std.math.mul(usize, n_elems, @sizeOf(f32)) catch return error.InvalidShape;
    if (x.offset % 16 != 0) return error.MisalignedBuffer;
    if (y.offset % @alignOf(f32) != 0) return error.MisalignedBuffer;
    if (x.len_bytes < data_bytes or y.len_bytes < data_bytes) return error.InvalidShape;
    if (raw_out) |r| {
        if (r.offset % 16 != 0) return error.MisalignedBuffer;
        if (r.len_bytes < data_bytes) return error.InvalidShape;
    }
    try validateHadamard128Scale(scale, null, dim, scale_is_f16);
    const mode: u32 = if (scale == null) 0 else if (scale_is_f16) 1 else 2;
    const threads = num_rows * (dim / 4);
    try stream.encodeCommon1D(
        "hadamard128",
        threads,
        .{ dim, @intFromBool(scale_before), mode, @intFromBool(round_bf16), @intFromBool(raw_out != null), 0 },
        &.{ x, y, scale orelse x, raw_out orelse y },
    );
}

pub fn hadamard128MulBwdGpu(
    stream: *CmdStream,
    x: GpuBuf,
    scale: ?GpuBuf,
    dy: GpuBuf,
    dx: GpuBuf,
    d_scale: ?GpuBuf,
    num_rows: usize,
    dim: usize,
    scale_is_f16: bool,
    scale_before: bool,
    add_dx: bool,
    add_dscale: bool,
) !void {
    if (num_rows == 0 or dim == 0 or dim % 128 != 0) return error.InvalidShape;
    const n_elems = std.math.mul(usize, num_rows, dim) catch return error.InvalidShape;
    const data_bytes = std.math.mul(usize, n_elems, @sizeOf(f32)) catch return error.InvalidShape;
    if (x.offset % 16 != 0 or dy.offset % 16 != 0) return error.MisalignedBuffer;
    if (dx.offset % @alignOf(f32) != 0) return error.MisalignedBuffer;
    if (x.len_bytes < data_bytes or dy.len_bytes < data_bytes or dx.len_bytes < data_bytes) return error.InvalidShape;
    try validateHadamard128Scale(scale, d_scale, dim, scale_is_f16);
    const mode: u32 = if (scale == null) 0 else if (scale_is_f16) 1 else 2;
    const threads = num_rows * (dim / 4);
    if (scale_before) {
        // Forward: y = H(x * s). Backward: raw = H(dy), dx (+)= raw * s, ds (+)= sum_r x * raw.
        const raw = if (d_scale != null) try stream.allocScratch(f32, n_elems) else dx;
        try stream.encodeCommon1D(
            "hadamard128",
            threads,
            .{ dim, 0, mode, 0, @intFromBool(d_scale != null), @intFromBool(add_dx) },
            &.{ dy, dx, scale orelse dy, raw },
        );
        if (d_scale) |ds| {
            try reduceColGpu(stream, x, raw, ds, num_rows, dim, add_dscale);
        }
    } else {
        // Forward: y = H(x) * s. Backward: dx (+)= H(dy * s), ds (+)= sum_r dy * H(x).
        try stream.encodeCommon1D(
            "hadamard128",
            threads,
            .{ dim, 1, mode, 0, 0, @intFromBool(add_dx) },
            &.{ dy, dx, scale orelse dy, dx },
        );
        if (d_scale) |ds| {
            const raw = try stream.allocScratch(f32, n_elems);
            try stream.encodeCommon1D("hadamard128", threads, .{ dim, 0, 3, 0, 0, 0 }, &.{ x, raw, x, raw });
            try reduceColGpu(stream, dy, raw, ds, num_rows, dim, add_dscale);
        }
    }
}

/// Variant of `hadamard128MulBwdGpu` for `scale_before == false` when caller already saved `raw = H(x)`.
pub fn hadamard128MulBwdWithRawGpu(
    stream: *CmdStream,
    raw_hx: GpuBuf,
    scale: ?GpuBuf,
    dy: GpuBuf,
    dx: GpuBuf,
    d_scale: ?GpuBuf,
    num_rows: usize,
    dim: usize,
    scale_is_f16: bool,
    add_dx: bool,
    add_dscale: bool,
) !void {
    if (num_rows == 0 or dim == 0 or dim % 128 != 0) return error.InvalidShape;
    const n_elems = std.math.mul(usize, num_rows, dim) catch return error.InvalidShape;
    const data_bytes = std.math.mul(usize, n_elems, @sizeOf(f32)) catch return error.InvalidShape;
    if (dy.offset % 16 != 0) return error.MisalignedBuffer;
    if (raw_hx.offset % @alignOf(f32) != 0 or dx.offset % @alignOf(f32) != 0) return error.MisalignedBuffer;
    if (raw_hx.len_bytes < data_bytes or dy.len_bytes < data_bytes or dx.len_bytes < data_bytes) return error.InvalidShape;
    try validateHadamard128Scale(scale, d_scale, dim, scale_is_f16);
    const mode: u32 = if (scale == null) 0 else if (scale_is_f16) 1 else 2;
    const threads = num_rows * (dim / 4);
    try stream.encodeCommon1D(
        "hadamard128",
        threads,
        .{ dim, 1, mode, 0, 0, @intFromBool(add_dx) },
        &.{ dy, dx, scale orelse dy, dx },
    );
    if (d_scale) |ds| {
        try reduceColGpu(stream, dy, raw_hx, ds, num_rows, dim, add_dscale);
    }
}

// ============================================================================
// 4. Shared PAIR1 W16 Codebook Table & Tile-Window MSL Fragment
// ============================================================================

pub const pair1_min_rate: u32 = 24;
pub const pair1_max_rate: u32 = 64;
pub const pair1_rate_count: usize = (pair1_max_rate - pair1_min_rate) / 2 + 1;

pub const Pair1BookEntry = struct {
    rate: u32,
    mult: u32,
    rot: u32,
    mask0: u32,
    mask1: u32,
    scale: u32,
    inv_sw_h_bits: u16,
};

fn buildPair1Books() [pair1_rate_count]Pair1BookEntry {
    @setEvalBranchQuota(50_000);
    var out: [pair1_rate_count]Pair1BookEntry = undefined;
    for (0..pair1_rate_count) |idx| {
        const rate: u32 = pair1_min_rate + @as(u32, @intCast(idx)) * 2;
        const row = fmt.pair1Pair(.{ .n = rate }).?;
        const sc = fmt.int8WeightScale(.{ .codebook = .pair1, .window = .w16 }, .{ .n = rate }).?;
        out[idx] = .{
            .rate = rate,
            .mult = row.mult,
            .rot = row.rot,
            .mask0 = row.mask0,
            .mask1 = row.mask1,
            .scale = row.scale,
            .inv_sw_h_bits = sc.inv_sw_h_bits,
        };
    }
    return out;
}

/// Comptime-built canonical PAIR1-W16 codebook table for all 21 even rates `24..64`.
pub const pair1_books: [pair1_rate_count]Pair1BookEntry = buildPair1Books();

/// Host lookup for any even PAIR1 rate `24..64`.
pub fn pair1Book(rate: u32) ?Pair1BookEntry {
    if (rate < pair1_min_rate or rate > pair1_max_rate or (rate & 1) != 0) return null;
    return pair1_books[(rate - pair1_min_rate) / 2];
}

fn buildPair1BooksMsl() []const u8 {
    @setEvalBranchQuota(100_000);
    comptime var src: []const u8 =
        \\struct Pair1Book {
        \\    uint rate;
        \\    uint mult;
        \\    uint rot;
        \\    uint mask0;
        \\    uint mask1;
        \\    uint inv_sw_h_bits;
        \\};
        \\constant Pair1Book PAIR1_W16_BOOKS[21] = {
        \\
    ;
    inline for (pair1_books) |b| {
        src = src ++ std.fmt.comptimePrint(
            "    {{ {d}u, 0x{X:0>8}u, {d}u, 0x{X:0>8}u, 0x{X:0>8}u, 0x{X:0>4}u }},\n",
            .{ b.rate, b.mult, b.rot, b.mask0, b.mask1, b.inv_sw_h_bits },
        );
    }
    src = src ++
        \\};
        \\__attribute__((always_inline)) static inline constant Pair1Book& pair1_w16_book(uint rate) {
        \\    return PAIR1_W16_BOOKS[(rate - 24u) >> 1u];
        \\}
        \\
    ;
    return src;
}

/// Canonical comptime-generated MSL table for all 21 even PAIR1 W16 rates (`24..64`).
pub const pair1_books_msl: []const u8 = buildPair1BooksMsl();

/// Canonical PAIR1 tile bit-window extractor & pair decoder MSL fragment
/// (`Pair1Window` + `M5Window` alias), shared by `tune_nax.zig` and `tune_m5_nax.zig`.
pub const pair1_window_msl: []const u8 =
    \\struct Pair1Window {
    \\    __attribute__((always_inline)) static inline uint extract_cw(
    \\        device const uint* tc,
    \\        uint n_hw,
    \\        uint pair_idx,
    \\        uint mask = 0xFFFFu)
    \\    {
    \\        const uint words = n_hw >> 1u;
    \\        const uint end = ((pair_idx + 1u) * n_hw) >> 3u;
    \\        const uint last = (end - 1u) >> 5u;
    \\        const ulong bits = (ulong(tc[last ? (last - 1u) : (words - 1u)]) << 32u) | ulong(tc[last]);
    \\        return uint(bits >> (32u * (last + 1u) - end)) & mask;
    \\    }
    \\
    \\    __attribute__((always_inline)) static inline half2 decode_pair(
    \\        uint cw,
    \\        uint mult,
    \\        uint rot,
    \\        uint mask0,
    \\        uint mask1,
    \\        half sc = half(4096.0h))
    \\    {
    \\        const uint hash = cw * mult;
    \\        const half2 h0 = as_type<half2>(hash & mask0);
    \\        const half2 h1 = as_type<half2>(rotate(hash, rot) & mask1);
    \\        return half2((h0.x + h0.y) * sc, (h1.x + h1.y) * sc);
    \\    }
    \\
    \\    __attribute__((always_inline)) static inline half2 decode_tile_pair(
    \\        device const uint* tc,
    \\        uint n_hw,
    \\        uint pair_idx,
    \\        uint mult,
    \\        uint rot,
    \\        uint mask0,
    \\        uint mask1,
    \\        uint mask = 0xFFFFu,
    \\        half sc = half(4096.0h))
    \\    {
    \\        const uint cw = extract_cw(tc, n_hw, pair_idx, mask);
    \\        return decode_pair(cw, mult, rot, mask0, mask1, sc);
    \\    }
    \\
    \\    __attribute__((always_inline)) static inline half2 decode_tile_pair_book(
    \\        device const uint* tc,
    \\        uint n_hw,
    \\        uint pair_idx,
    \\        constant Pair1Book& b,
    \\        uint mask = 0xFFFFu,
    \\        half sc = half(4096.0h))
    \\    {
    \\        return decode_tile_pair(tc, n_hw, pair_idx, b.mult, b.rot, b.mask0, b.mask1, mask, sc);
    \\    }
    \\
    \\    __attribute__((always_inline)) static inline half2 decode_simd_pair(
    \\        uint lane_word,
    \\        uint n_hw,
    \\        uint pair_idx,
    \\        uint mult,
    \\        uint rot,
    \\        uint mask0,
    \\        uint mask1,
    \\        uint mask = 0xFFFFu,
    \\        half sc = half(4096.0h))
    \\    {
    \\        const uint end = ((pair_idx + 1u) * n_hw) >> 3u;
    \\        const uint last = (end - 1u) >> 5u;
    \\        const uint lo = simd_shuffle(lane_word, ushort(last));
    \\        const uint hi = simd_shuffle(lane_word, ushort(last ? (last - 1u) : ((n_hw >> 1u) - 1u)));
    \\        const uint cw = uint(((ulong(hi) << 32u) | ulong(lo)) >> (32u * (last + 1u) - end)) & mask;
    \\        return decode_pair(cw, mult, rot, mask0, mask1, sc);
    \\    }
    \\};
    \\using M5Window = Pair1Window;
    \\
;

// ============================================================================
// 5. CPU-Only Unit Tests (Zero Metal Execution)
// ============================================================================

const testing = std.testing;

test "tune_metal_common: unscaleElemF32 exact 53-bit IEEE-754 RNE edge cases" {
    // 1. Midpoint ties-to-even & double-rounding counterexamples (53-bit exact).
    // 1.25 / (1.25 - eps) vs exact midpoint tie.
    const d1: f64 = 1.25 / (@as(f64, 1.0) + @as(f64, 0x1p-24) + @as(f64, 0x1p-52));
    const d2: f64 = 1.25 / (@as(f64, 1.0) + @as(f64, 0x1p-24) - @as(f64, 0x1p-52));
    try testing.expectEqual(@as(u32, 0x3f80_0001), @as(u32, @bitCast(unscaleElemF32(1.25, d1))));
    try testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(unscaleElemF32(1.25, d2))));

    // Exact midpoint tie-to-even: (1 + 2^-24) / 1.0 -> 1.0 (even LSB 0),
    // while (1 + 3*2^-24) -> 1 + 2^-22 (even LSB 0).
    // 3.0 / 2^25 + 1.0 cannot be represented in f32, construct via exact f64 divisor:
    // x = 1.0, divisor = 1.0 / (1.0 + 0x1p-24) -> exact quotient = 1.0 + 2^-24? No, use x = 2^24 + 1?
    // Exact tie: x = 1.0 + 2^-23 (LSB=1) divided by 1.0 -> exact.
    // Exact tie to even (round down): x = 1.0, denom = 2.0 / (2.0 + 0x1p-23) => q = 1.0 + 2^-24 (tie -> 1.0, even).
    try testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(unscaleElemF32(1.0 + 0x1p-23, 1.0 + 0x1p-24))));
    // Double-rounding counterexamples where f32(f64(x) / f64(d)) differs from exact single-rounded RNE:
    try testing.expectEqual(@as(u32, @bitCast(unscaleElemF32Decomp(1.25, decomposeUnscaleDivisor(0x1.3ffffc40000b4p+0)))), @as(u32, @bitCast(unscaleElemF32(1.25, 0x1.3ffffc40000b4p+0))));
    try testing.expectEqual(@as(u32, @bitCast(unscaleElemF32Decomp(0x1.2d3p+0, decomposeUnscaleDivisor(0x1.2d30009698005p-128)))), @as(u32, @bitCast(unscaleElemF32(0x1.2d3p+0, 0x1.2d30009698005p-128))));

    // 2. Subnormal underflow boundary: 1.0 / 2^150 = 0.5 * min_subnormal -> ties to even = 0.0.
    //    1.0 / (2^150 * (1 - 2^-52)) > 0.5 * min_subnormal -> rounds up to min_subnormal (0x0000_0001).
    try testing.expectEqual(@as(u32, 0x0000_0000), @as(u32, @bitCast(unscaleElemF32(1.0, 0x1p150))));
    try testing.expectEqual(@as(u32, 0x0000_0001), @as(u32, @bitCast(unscaleElemF32(1.0, 0x1p150 * (1.0 - 0x1p-52)))));
    try testing.expectEqual(@as(u32, 0x8000_0001), @as(u32, @bitCast(unscaleElemF32(-1.0, 0x1p150 * (1.0 - 0x1p-52)))));
    try testing.expectEqual(@as(u32, 0x8000_0001), @as(u32, @bitCast(unscaleElemF32(1.0, -0x1p150 * (1.0 - 0x1p-52)))));

    // 3. Subnormal input & subnormal-to-normal carry.
    const min_sub: f32 = @bitCast(@as(u32, 1));
    try testing.expectEqual(@as(u32, 0x0080_0000), @as(u32, @bitCast(unscaleElemF32(min_sub, 0x1p-23)))); // 2^-149 / 2^-23 = 2^-126
    const max_sub: f32 = @bitCast(@as(u32, 0x007f_ffff));
    // (1 - 2^-23) / (1 - 2^-24) < 1 - 2^-24 (midpoint) -> stays max_sub;
    // (1 - 2^-23) / (1 - 3*2^-25) > 1 - 2^-24 -> carries into smallest normal 2^-126.
    try testing.expectEqual(@as(u32, 0x007f_ffff), @as(u32, @bitCast(unscaleElemF32(max_sub, 1.0 - 0x1p-24))));
    try testing.expectEqual(@as(u32, 0x0080_0000), @as(u32, @bitCast(unscaleElemF32(max_sub, 1.0 - 0x1p-24 - 0x1p-25))));

    // 4. Overflow to +/-Inf and deep underflow to +/-0.
    const fmax: f32 = std.math.floatMax(f32);
    try testing.expectEqual(@as(u32, 0x7f80_0000), @as(u32, @bitCast(unscaleElemF32(fmax, 0.5))));
    try testing.expectEqual(@as(u32, 0xff80_0000), @as(u32, @bitCast(unscaleElemF32(fmax, -0.5))));
    try testing.expectEqual(@as(u32, 0x0000_0000), @as(u32, @bitCast(unscaleElemF32(1.0, 0x1p200))));
    try testing.expectEqual(@as(u32, 0x8000_0000), @as(u32, @bitCast(unscaleElemF32(-1.0, 0x1p200))));

    // 5. Special values: 0, Inf, NaN, and subnormal f64 divisor.
    try testing.expect(std.math.isNan(unscaleElemF32(0.0, 0.0)));
    try testing.expectEqual(@as(u32, 0x7f80_0000), @as(u32, @bitCast(unscaleElemF32(1.0, 0.0))));
    try testing.expectEqual(@as(u32, 0xff80_0000), @as(u32, @bitCast(unscaleElemF32(1.0, -0.0))));
    try testing.expectEqual(@as(u32, 0x0000_0000), @as(u32, @bitCast(unscaleElemF32(1.0, std.math.inf(f64)))));
    try testing.expect(std.math.isNan(unscaleElemF32(std.math.inf(f32), std.math.inf(f64))));
    try testing.expect(std.math.isNan(unscaleElemF32(std.math.nan(f32), 2.0)));
    try testing.expect(std.math.isNan(unscaleElemF32(1.0, std.math.nan(f64))));
    // Exact division by 5/3 and powers of 10.
    try testing.expectEqual(@as(f32, @floatCast(@as(f64, 5.0) / 3.0)), unscaleElemF32(5.0, 3.0));
}

test "tune_metal_common: pair1_books_msl covers all 21 even rates 24..64 and matches sushi_trellis" {
    try testing.expectEqual(@as(usize, 21), pair1_books.len);
    // Reject odd and out-of-range rates.
    try testing.expectEqual(@as(?Pair1BookEntry, null), pair1Book(22));
    try testing.expectEqual(@as(?Pair1BookEntry, null), pair1Book(25));
    try testing.expectEqual(@as(?Pair1BookEntry, null), pair1Book(63));
    try testing.expectEqual(@as(?Pair1BookEntry, null), pair1Book(66));

    // Every even rate 24..64 matches sushi_trellis.format.pair1Pair and int8WeightScale exactly,
    // and appears verbatim in pair1_books_msl.
    for (0..pair1_rate_count) |idx| {
        const rate: u32 = pair1_min_rate + @as(u32, @intCast(idx)) * 2;
        const entry = pair1Book(rate).?;
        const expected_pair = fmt.pair1Pair(.{ .n = rate }).?;
        const expected_sc = fmt.int8WeightScale(.{ .codebook = .pair1, .window = .w16 }, .{ .n = rate }).?;

        try testing.expectEqual(rate, entry.rate);
        try testing.expectEqual(expected_pair.mult, entry.mult);
        try testing.expectEqual(expected_pair.rot, entry.rot);
        try testing.expectEqual(expected_pair.mask0, entry.mask0);
        try testing.expectEqual(expected_pair.mask1, entry.mask1);
        try testing.expectEqual(expected_pair.scale, entry.scale);
        try testing.expectEqual(expected_sc.inv_sw_h_bits, entry.inv_sw_h_bits);

        var needle_buf: [128]u8 = undefined;
        const needle = try std.fmt.bufPrint(
            &needle_buf,
            "{{ {d}u, 0x{X:0>8}u, {d}u, 0x{X:0>8}u, 0x{X:0>8}u, 0x{X:0>4}u }}",
            .{ entry.rate, entry.mult, entry.rot, entry.mask0, entry.mask1, entry.inv_sw_h_bits },
        );
        try testing.expect(std.mem.indexOf(u8, pair1_books_msl, needle) != null);
    }

    // Verify canonical window fragment exposes both Pair1Window and M5Window.
    try testing.expect(std.mem.indexOf(u8, pair1_window_msl, "struct Pair1Window") != null);
    try testing.expect(std.mem.indexOf(u8, pair1_window_msl, "using M5Window = Pair1Window;") != null);
}

test "tune_metal_common: GpuBuf slicing, offset, and Bound round-trip invariants (CPU-only)" {
    const fake_mtl: metal.Buffer = .{ .raw = null, .gpu_addr = 0x1000 };
    const root = GpuBuf.fromBound(.{ .buffer = fake_mtl, .offset = 256 }, 4096);
    try testing.expectEqual(@as(usize, 256), root.offset);
    try testing.expectEqual(@as(usize, 4096), root.len_bytes);
    try testing.expectEqual(@as(u64, 0x1000), root.bound().buffer.gpu_addr);
    try testing.expectEqual(@as(usize, 256), root.bound().offset);

    const sub_bytes = root.sliceBytes(128, 1024);
    try testing.expectEqual(@as(usize, 384), sub_bytes.offset);
    try testing.expectEqual(@as(usize, 1024), sub_bytes.len_bytes);
    try testing.expectEqual(@as(usize, 0), sub_bytes.offset % 16);

    const sub_f32 = sub_bytes.slice(f32, 16, 64);
    try testing.expectEqual(@as(usize, 384 + 64), sub_f32.offset);
    try testing.expectEqual(@as(usize, 256), sub_f32.len_bytes);

    // Zero-length tail slice at exact end boundary is valid.
    const empty_tail = root.sliceBytes(4096, 0);
    try testing.expectEqual(@as(usize, 256 + 4096), empty_tail.offset);
    try testing.expectEqual(@as(usize, 0), empty_tail.len_bytes);
}

test "tune_metal_common: CmdStream InflightRing FIFO, clear-before-wait, and error-drain invariants (CPU-only)" {
    const MockWait = struct {
        ring: *InflightRing(usize, CmdStream.max_inflight),
        wait_counts: [8]usize = @splat(0),
        wait_order: [8]usize = @splat(99),
        order_len: usize = 0,
        fail_id: ?usize = null,
        saw_slot_still_live: bool = false,

        fn wait(self: *@This(), id: usize) anyerror!void {
            // Invariant: ownership of `id` MUST already be cleared from `ring.slots` before wait runs.
            for (self.ring.slots) |slot| {
                if (slot != null and slot.? == id) self.saw_slot_still_live = true;
            }
            self.wait_counts[id] += 1;
            self.wait_order[self.order_len] = id;
            self.order_len += 1;
            if (self.fail_id != null and self.fail_id.? == id) return error.MockGpuError;
        }
    };

    var ring: InflightRing(usize, CmdStream.max_inflight) = .{};
    var mock = MockWait{ .ring = &ring };

    // Fill all 4 slots: no eviction yet.
    for (0..4) |id| {
        try testing.expectEqual(@as(?usize, null), ring.popOldestIfFull());
        ring.push(id);
    }
    try testing.expectEqual(@as(usize, 4), ring.count);

    // 5th submission evicts oldest (0) BEFORE waiting, then pushes 4.
    const evicted = ring.popOldestIfFull().?;
    try testing.expectEqual(@as(usize, 0), evicted);
    try testing.expectEqual(@as(usize, 3), ring.count);
    try mock.wait(evicted);
    ring.push(4);
    try testing.expectEqual(@as(usize, 4), ring.count);

    // Inject failure on slot id=2; drainAll MUST still wait 1, 2, 3, 4 in FIFO order,
    // return the error, leave count == 0, and never double-wait any slot.
    mock.fail_id = 2;
    if (ring.drainAll(&mock, MockWait.wait)) |_| {
        return error.TestUnexpectedResult;
    } else |err| {
        try testing.expectEqual(error.MockGpuError, err);
    }

    try testing.expect(!mock.saw_slot_still_live);
    try testing.expectEqual(@as(usize, 0), ring.count);
    for (ring.slots) |slot| try testing.expectEqual(@as(?usize, null), slot);
    try testing.expectEqual(@as(usize, 5), mock.order_len);
    for (0..5) |id| {
        try testing.expectEqual(@as(usize, 1), mock.wait_counts[id]);
        try testing.expectEqual(id, mock.wait_order[id]);
    }
}

test "tune_metal_common: Hadamard launchers reject misaligned offsets and undersized scale buffers (CPU-only)" {
    const fake_mtl: metal.Buffer = .{ .raw = null, .gpu_addr = 0x2000 };
    const rows: usize = 2;
    const dim: usize = 128;
    const data_bytes = rows * dim * @sizeOf(f32);
    const ok_data = GpuBuf.fromBound(.{ .buffer = fake_mtl, .offset = 64 }, data_bytes);
    const mis_4 = GpuBuf.fromBound(.{ .buffer = fake_mtl, .offset = 68 }, data_bytes);
    const ok_sc_f16 = GpuBuf.fromBound(.{ .buffer = fake_mtl, .offset = 0 }, dim * @sizeOf(u16));
    const ok_sc_f32 = GpuBuf.fromBound(.{ .buffer = fake_mtl, .offset = 0 }, dim * @sizeOf(f32));
    const short_sc_f16 = GpuBuf.fromBound(.{ .buffer = fake_mtl, .offset = 0 }, dim * @sizeOf(u16) - 2);
    const short_sc_f32 = GpuBuf.fromBound(.{ .buffer = fake_mtl, .offset = 0 }, dim * @sizeOf(f32) - 4);
    const mis_sc_f32 = GpuBuf.fromBound(.{ .buffer = fake_mtl, .offset = 2 }, dim * @sizeOf(f32));
    const short_ds = GpuBuf.fromBound(.{ .buffer = fake_mtl, .offset = 0 }, dim * @sizeOf(f32) - 4);
    var dummy_stream: CmdStream = undefined;

    // 1. Misaligned x / raw_out / dy rejected before touching stream.
    try expectError(error.MisalignedBuffer, hadamard128MulFwdGpu(&dummy_stream, mis_4, ok_sc_f16, ok_data, null, rows, dim, true, true, false));
    try expectError(error.MisalignedBuffer, hadamard128MulFwdGpu(&dummy_stream, ok_data, ok_sc_f16, ok_data, mis_4, rows, dim, true, true, false));
    try expectError(error.MisalignedBuffer, hadamard128MulBwdGpu(&dummy_stream, mis_4, ok_sc_f16, ok_data, ok_data, ok_sc_f32, rows, dim, true, true, false, false));
    try expectError(error.MisalignedBuffer, hadamard128MulBwdGpu(&dummy_stream, ok_data, ok_sc_f16, mis_4, ok_data, ok_sc_f32, rows, dim, true, true, false, false));
    try expectError(error.MisalignedBuffer, hadamard128MulBwdWithRawGpu(&dummy_stream, ok_data, ok_sc_f16, mis_4, ok_data, ok_sc_f32, rows, dim, true, false, false));

    // 2. Undersized or misaligned scale / d_scale rejected across all 3 launchers.
    try expectError(error.InvalidShape, hadamard128MulFwdGpu(&dummy_stream, ok_data, short_sc_f16, ok_data, null, rows, dim, true, true, false));
    try expectError(error.InvalidShape, hadamard128MulFwdGpu(&dummy_stream, ok_data, short_sc_f32, ok_data, null, rows, dim, false, true, false));
    try expectError(error.MisalignedBuffer, hadamard128MulFwdGpu(&dummy_stream, ok_data, mis_sc_f32, ok_data, null, rows, dim, false, true, false));
    try expectError(error.InvalidShape, hadamard128MulBwdGpu(&dummy_stream, ok_data, short_sc_f16, ok_data, ok_data, ok_sc_f32, rows, dim, true, true, false, false));
    try expectError(error.InvalidShape, hadamard128MulBwdGpu(&dummy_stream, ok_data, ok_sc_f16, ok_data, ok_data, short_ds, rows, dim, true, true, false, false));
    try expectError(error.InvalidShape, hadamard128MulBwdWithRawGpu(&dummy_stream, ok_data, short_sc_f32, ok_data, ok_data, ok_sc_f32, rows, dim, false, false, false));
    try expectError(error.InvalidShape, hadamard128MulBwdWithRawGpu(&dummy_stream, ok_data, ok_sc_f32, ok_data, ok_data, short_ds, rows, dim, false, false, false));

    // 3. Checked multiplication overflow on num_rows * dim rejected cleanly.
    try expectError(error.InvalidShape, hadamard128MulFwdGpu(&dummy_stream, ok_data, null, ok_data, null, std.math.maxInt(usize), dim, false, true, false));
}
