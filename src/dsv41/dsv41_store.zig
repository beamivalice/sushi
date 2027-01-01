//! DeepSeek-V4.1 persistent request state, row stores, fixed owners, point slots, and zero-pool restore targets.
//! Separated from forward orchestration (`dsv41_model.zig`) so state layout, reservation, eager in-place landing, and
//! point slot ownership live in one place.
const std = @import("std");
const shared_cell = @import("../shared_cell.zig");
const mlx = @import("../tensor.zig");
const mlx_pages = @import("../tensor_pages.zig");
const plan_api = @import("../tensor/plan/plan_api.zig");
const plan_host = @import("../tensor/plan/plan_host.zig");
const fixed_ring = plan_host.fixed_ring;
const retention = @import("dsv41_retention.zig");
const cfg_mod = @import("dsv41_config.zig");
const sc_mod = @import("dsv41_scope.zig");
const qat_mod = @import("dsv41_qat.zig");
const dsv41_offload = @import("dsv41_offload.zig");
const exl3 = @import("sushi_trellis");
const expectError = @import("../test_expect.zig").expectError;

pub const A = sc_mod.A;
pub const S = sc_mod.S;
pub const Scope = sc_mod.Scope;
pub const none = sc_mod.none;
pub const dim = sc_mod.dim;
pub const ci = sc_mod.ci;

/// Appends that had to grow a store: none while a request that reserved/bound its stores runs.
pub const SharedState = struct {
    store_grows: u64 = 0,
};
pub const state_cell = shared_cell.SharedOwned(.dsv41_forward, SharedState, "dsv41_store_state", .{});
pub inline fn shared() *SharedState {
    return state_cell.get();
}

/// The arrays one slot of a restore point keeps; the prefix cache stores them in an SSM snapshot's four fields.
pub const Slot = [4]A;
pub const nil_slot: Slot = @splat(none);

/// Point slots a state owns: a live record's points (`dsv41_prefix.live_point_cap`) and a prefill's
/// (`dsv41_prefix.checkpoint_cap`), at one row and on a seat alike.
pub const point_slots: usize = 12;
/// Compile-time capacity of per-slot fixed owners (`PassFixed` slot arrays); the live admission is
/// `joinedSlotsCap()` (hardware-gated), so the arrays are sized for the widest future joined tick
/// without letting a non-NAX GPU admit more than its row ceiling.
pub const max_joined_slots: usize = cfg_mod.max_joined_slots;

pub const SampleState = plan_host.sample_arena.State;
pub const ArenaHost = plan_host.arena_host.ArenaHost;

pub const UnaliasedKey = struct {
    rows: usize,
    p0: usize,
    ced_skip: bool,
    bos_kind: cfg_mod.BosKind,
};

pub const Plans = struct {
    gpa: std.mem.Allocator,
    alignment: u64 = plan_api.region.default_alignment,
    guard: u64 = plan_api.region.test_guard,
    reach: usize,
    joined: usize = 0,
    narrow: plan_api.region.Need = .{},
    encode: plan_api.region.Need = .{},
    region: plan_api.region.Need = .{},
    region_rows: usize = 0,
    wide_cache: plan_api.probe.WideCache = .empty,
    unaliased_cache: std.AutoHashMapUnmanaged(UnaliasedKey, plan_api.region.Need) = .empty,
    unaliased_logged: bool = false,
    follower_media: ?mlx.mlx_array = null,
    sample: SampleState = .{},
    host: ArenaHost = .{},
    envelope_key: ?[32]u8 = null,
    envelope_dirty: bool = false,

    pub fn deinit(p: *Plans) void {
        if (p.follower_media) |a| _ = mlx.mlx_array_free(a);
        p.host.deinit();
        p.sample.deinit();
        p.unaliased_cache.deinit(p.gpa);
        p.wide_cache.deinit(p.gpa);
    }

    pub fn layout(p: *const Plans) plan_api.region.Layout {
        return p.layoutWith(p.region);
    }

    pub fn layoutWith(p: *const Plans, wide_need: plan_api.region.Need) plan_api.region.Layout {
        return p.host.layoutFor(p.narrow, wide_need.max(p.encode), p.alignment, p.guard);
    }

    pub fn billedArenaBytesWith(p: *const Plans, wide_need: plan_api.region.Need) u64 {
        return p.host.billedArenaBytes(p.narrow, wide_need.max(p.encode), p.alignment, p.guard);
    }

    pub fn acquireAliasLease(p: *const Plans) !void {
        try p.host.acquireAliasLease();
    }

    pub fn releaseAliasLease(p: *const Plans) !void {
        try p.host.releaseAliasLease();
    }
};

/// Compile-time ceiling of one narrow/joined forward pass's fixed owners (`x`, `cpre`, `targets`,
/// `engram_rows`): sized from `exl3.policy.NAX_WIDE_JOINED_MAX` (192); live per-pass sizes come from `narrowCap()`.
pub const narrow_cap: usize = @max(cfg_mod.verify_rows, @as(usize, @intCast(exl3.policy.NAX_WIDE_JOINED_MAX)));

/// SIMD-ceiling slots (16) on hardware without matrix units, where the joined tick stays narrow.
pub const simd_joined_slots: usize = 16;

/// The live hardware ceiling on one joined forward's rows AND concurrent slots on this GPU:
/// `NAX_ROWS_MAX` (64) with matrix units, `ROWS_SMAT_MAX` (16) on the SIMD arm. This is the runtime
/// gate that keeps `B=17..64` joined decode NAX-only while every fixed array above stays sized at the
/// compile-time ceiling, so no slot index, stack array, or scratch buffer can clip or OOB at 17..64.
pub fn joinedSlotsCap() usize {
    return @intCast(exl3.project_rows.rowsMax(.{ .exact = true, .wide = true }));
}

/// Rows of one narrow/joined pass the fixed owners are actually sized for on this GPU: the live joined
/// ceiling, floored at one slot's verify width so solo verify never needs the wide owners.
pub fn narrowCap() usize {
    const wide: usize = if (exl3.kernels.gemmNaxOn()) @intCast(exl3.policy.NAX_WIDE_JOINED_MAX) else joinedSlotsCap();
    return @max(@as(usize, @intCast(cfg_mod.verify_rows)), wide);
}

/// Maximum rows of one speculative-routed pass (`specOn` / `specOnRows` disable route-spec past `DECODE_ROWS_MAX`).
pub const spec_cap: usize = @max(cfg_mod.verify_rows, exl3.kernels.DECODE_ROWS_MAX);

pub const initialReach = retention.initialReach;
pub const ring_slack: usize = cfg_mod.ring_slack;
pub const max_verify_slack: usize = cfg_mod.max_verify_slack;
pub const isValidVerifySlackCap = cfg_mod.isValidVerifySlackCap;
pub const isValidWindowCap = cfg_mod.isValidWindowCap;
pub const packed_slack_footer_magic = cfg_mod.packed_slack_footer_magic;
pub const packed_slack_footer_bytes = cfg_mod.packed_slack_footer_bytes;
pub const resolvePackedStateLayout = cfg_mod.resolvePackedStateLayout;
/// Maximum rows of a single request's attention segment (`<= ring_slack` joined, `<= verify_rows` solo).
pub const slot_row_cap: usize = @max(cfg_mod.verify_rows, cfg_mod.ring_slack);

/// A compressed or index plane with a physical reservation independent of the reply limit.
pub const Rows = struct {
    /// The rows `[cap, width]` in `dtype`, or packed: E2M1 codes `[cap, width/2]` u8 or `sym_i8` codes `[cap, width]` u8.
    buf: mlx_pages.InPlace = .none,
    /// Packed: scale bytes `[cap, width/group]` u8 (FP4) or f16 scales `[cap, width/group]` f16 (`sym_i8`).
    sbuf: mlx_pages.InPlace = .none,
    used: usize = 0,
    cap: usize = 0,
    /// Physical row target including verify slack, or zero for unbound growth.
    goal: usize = 0,
    width: usize,
    dtype: mlx.mlx_dtype,
    /// The rows are an FP4 round trip's output, stored in its own format (`qat_mod.packFp4`).
    pack: ?Pack = null,

    pub const Pack = struct { mode: qat_mod.Qat, group: usize };

    pub fn deinit(self: *Rows) void {
        self.buf.deinit();
        self.sbuf.deinit();
    }

    /// A new buffer of `cap` rows of `cols` (`cap` from `pagedCap`) holding `buf`'s first `@min(used, cap)` rows; `buf`
    /// is left as it was, so `growTo` builds every part before it frees any old one.
    fn grown(buf: mlx_pages.InPlace, used: usize, cap: usize, cols: usize, dt: mlx.mlx_dtype, s: S) !mlx_pages.InPlace {
        var z = try mlx_pages.reserveBuffer(&.{ ci(cap), ci(cols) }, dt, s);
        errdefer z.deinit();
        const keep = @min(used, cap);
        if (keep > 0) {
            var old = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(old);
            try mlx.check(mlx.mlx_slice(&old, buf.array, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ ci(keep), ci(cols) }, 2, &[_]c_int{ 1, 1 }, 2, s));
            var up = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(up);
            const next = try z.write(&up, old, &.{ 0, 0 }, &.{ ci(keep), ci(cols) }, s);
            z.deinit();
            z = next;
        }
        return z;
    }

    /// Every part made `cap` rows long with the rows held kept, all or none: each part's new buffer is built (and, with
    /// `written`, evaluated) before any old one is freed, so a failure at any part frees what was built and leaves every
    /// part and `cap` as they were, never a part and `cap` that disagree.
    pub fn growTo(self: *Rows, cap: usize, s: S, written: bool) !void {
        if (mlx.engine.arenaActive()) {
            mlx.engine.setRefusal("dsv41_store.Rows.growTo: persistent row store growth refused during an active arena execution");
            return error.FixedBlocksHeld;
        }
        const owned = mlx.engine.widePhase();
        defer owned.end();
        const Shape = struct { cols: usize, dtype: mlx.mlx_dtype };
        const olds = [2]*mlx_pages.InPlace{ &self.buf, &self.sbuf };
        var shapes: [2]Shape = undefined;
        var n: usize = 1;
        shapes[0] = .{ .cols = self.width, .dtype = self.dtype };
        if (self.pack) |pk| {
            n = 2;
            shapes = if (pk.mode == .sym_i8)
                .{ .{ .cols = self.width, .dtype = .uint8 }, .{ .cols = self.width / pk.group, .dtype = .float16 } }
            else
                .{ .{ .cols = self.width / 2, .dtype = .uint8 }, .{ .cols = self.width / pk.group, .dtype = .uint8 } };
        }
        var next: [2]mlx_pages.InPlace = @splat(.none);
        errdefer for (&next) |*b| b.deinit();
        for (olds[0..n], shapes[0..n], next[0..n]) |old, sh, *dst| dst.* = try grown(old.*, self.used, cap, sh.cols, sh.dtype, s);
        if (written) {
            // A grow left pending would take its buffer inside the forward that first reads it.
            var i = n;
            while (i > 0) : (i -= 1) try mlx.check(mlx.mlx_array_eval(next[i - 1].array));
        }
        for (olds[0..n], next[0..n]) |old, *z| {
            old.deinit();
            old.* = z.*;
            z.* = .none;
        }
        self.cap = cap;
    }

    pub fn put(buf: *mlx_pages.InPlace, x: A, at: usize, s: S) !void {
        if (mlx.engine.arenaActive()) {
            if (buf.array.ctx == null or !mlx.engine.isOurs(buf.array) or !(try mlx.engine.sole(buf.array))) {
                mlx.engine.setRefusal("dsv41_store.Rows.put: buffer missing or held by another live view during an active arena execution");
                return error.FixedBlocksHeld;
            }
        }
        const n = dim(x, 0);
        const cols = dim(x, 1);
        const next = blk: {
            var up = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(up);
            break :blk try buf.write(&up, x, &.{ ci(at), 0 }, &.{ ci(at + n), ci(cols) }, s);
        };
        _ = mlx.mlx_array_free(buf.array);
        buf.* = next;
        if (@import("../tensor/plan/plan_api.zig").planned()) {
            next.landed(s) catch |e| {
                if (mlx.engine.arenaActive()) mlx.engine.dropPending(next.array);
                return e;
            };
        }
    }

    /// The engine of our own appends in place at any row count.
    pub fn pagedCap(_: *const Rows, count: usize, _: S) usize {
        return count;
    }

    /// Whether this store is no larger than a request billed `billed` rows pays for.
    pub fn fitsBill(self: *const Rows, billed: usize, _: S) bool {
        return self.cap <= billed;
    }

    /// The grow the next append would make, made now: a buffer of this state's own with that append's slack.
    pub fn reserve(self: *Rows, s: S) !void {
        if (self.used == 0) return;
        try self.regrow(cfg_mod.reservedRows(self.used), s);
    }

    /// The store of a request that ends at `goal` rows: its buffers made that long now with the rows it holds kept.
    pub fn bind(self: *Rows, goal: usize, s: S) !void {
        self.goal = goal;
        const cap = @max(goal, self.used);
        if (cap != self.cap) try self.regrow(cap, s);
    }

    /// Cooler reservation: size the store to `cap` rows (growing or shrinking cleanly between requests), or free when 0.
    pub fn reserveFor(self: *Rows, cap: usize, s: S) !void {
        if (cap == 0 and self.used == 0) {
            self.deinit();
            self.cap = 0;
            self.goal = 0;
            return;
        }
        try retention.reserveRows(self, cap, try self.needsDetach(), s);
    }

    pub fn needsDetach(self: *const Rows) !bool {
        return (self.buf.array.ctx != null and !try mlx.engine.sole(self.buf.array)) or
            (self.sbuf.array.ctx != null and !try mlx.engine.sole(self.sbuf.array));
    }

    fn rowPlaneBytes(self: *const Rows) struct { codes: usize, scales: usize } {
        if (self.pack) |pk| {
            return if (pk.mode == .sym_i8)
                .{ .codes = self.width, .scales = (self.width / pk.group) * 2 }
            else
                .{ .codes = self.width / 2, .scales = self.width / pk.group };
        }
        return .{ .codes = self.width * @as(usize, mlx.dtypeBytes(self.dtype) orelse 0), .scales = 0 };
    }

    /// The buffers made `cap` rows long with the rows held kept, written now.
    pub fn regrow(self: *Rows, cap: usize, s: S) !void {
        try self.growTo(cap, s, true);
    }

    pub fn truncate(self: *Rows, used: usize) void {
        self.used = @min(self.used, used);
    }

    /// The buffer cut back to the rows it holds with `reserve`'s slack, or gone when it holds none.
    pub fn trim(self: *Rows, s: S) !void {
        self.goal = 0;
        if (self.used > 0) {
            if (self.cap == 0) return;
            const plane = self.rowPlaneBytes();
            if (retention.trimTarget(self.cap, self.used, plane.codes, plane.scales, try self.needsDetach())) |target| try self.regrow(target, s);
            return;
        }
        self.deinit();
        self.cap = 0;
    }

    pub fn append(self: *Rows, sc: *Scope, x: A) !void {
        const n = dim(x, 0);
        if (n == 0) return;
        const s = sc.s;
        if (self.used + n > self.cap) {
            shared().store_grows += 1;
            const cap = cfg_mod.grownRows(self.cap, self.used, n, self.goal);
            try self.growTo(cap, s, false);
        }
        if (self.pack) |pk| {
            const p = if (pk.mode == .sym_i8)
                try qat_mod.packSymI8(sc, try sc.astype(x, self.dtype), pk.group)
            else
                try qat_mod.packFp4(sc, try sc.astype(x, self.dtype), pk.mode, pk.group);
            try put(&self.buf, p.codes, self.used, s);
            try put(&self.sbuf, p.scales, self.used, s);
        } else try put(&self.buf, try sc.astype(x, self.dtype), self.used, s);
        self.used += n;
    }

    /// Rows [0, n) as values.
    pub fn rows(self: *const Rows, sc: *Scope, n: usize) !A {
        return self.rowsIn(sc, 0, n);
    }

    /// Rows [lo, hi) as values.
    pub fn rowsIn(self: *const Rows, sc: *Scope, lo: usize, hi: usize) !A {
        const head = try sc.slice(self.buf.array, 0, lo, hi);
        const pk = self.pack orelse return head;
        const sc_slice = try sc.slice(self.sbuf.array, 0, lo, hi);
        return if (pk.mode == .sym_i8)
            qat_mod.unpackSymI8(sc, .{ .codes = head, .scales = sc_slice }, pk.group, self.dtype)
        else
            qat_mod.unpackFp4(sc, .{ .codes = head, .scales = sc_slice }, pk.mode, pk.group, self.dtype);
    }

    /// Rows `idx` (flat ids below `used`) as values.
    pub fn gather(self: *const Rows, sc: *Scope, idx: A) !A {
        const pk = self.pack orelse return sc.take(self.buf.array, idx, 0);
        const codes = try sc.take(self.buf.array, idx, 0);
        const scales = try sc.take(self.sbuf.array, idx, 0);
        return if (pk.mode == .sym_i8)
            qat_mod.unpackSymI8(sc, .{ .codes = codes, .scales = scales }, pk.group, self.dtype)
        else
            qat_mod.unpackFp4(sc, .{ .codes = codes, .scales = scales }, pk.mode, pk.group, self.dtype);
    }
};

/// The window's rows by absolute position, in a ring of `cap` rows.
pub const Ring = struct {
    buf: mlx_pages.InPlace,
    cap: usize,
    width: usize,
    /// The buffer's dtype, so a launch that takes the ring reads nothing off it.
    dt: mlx.mlx_dtype,

    pub fn init(cap: usize, width: usize, dt: mlx.mlx_dtype, s: S) !Ring {
        return .{ .buf = try mlx_pages.ringBuffer(&.{ ci(cap), ci(width) }, dt, s), .cap = cap, .width = width, .dt = dt };
    }

    pub fn deinit(self: *Ring) void {
        self.buf.deinit();
    }

    pub fn landed(self: Ring, s: S) !void {
        try self.buf.landed(s);
    }

    /// Rows for positions [p0, p0 + n); only the last `cap` survive.
    pub fn write(self: *Ring, x: A, p0: usize, s: S) !void {
        const n = dim(x, 0);
        const keep_n = @min(n, self.cap);
        const first = p0 + n - keep_n;
        var done: usize = 0;
        while (done < keep_n) {
            const slot = (first + done) % self.cap;
            const run = @min(keep_n - done, self.cap - slot);
            var part = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(part);
            try mlx.check(mlx.mlx_slice(&part, x, &[_]c_int{ ci(n - keep_n + done), 0 }, 2, &[_]c_int{ ci(n - keep_n + done + run), ci(self.width) }, 2, &[_]c_int{ 1, 1 }, 2, s));
            var cast = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(cast);
            try mlx.check(mlx.mlx_astype(&cast, part, mlx.mlx_array_dtype(self.buf.array), s));
            const next = blk: {
                var up = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(up);
                break :blk try self.buf.write(&up, cast, &.{ ci(slot), 0 }, &.{ ci(slot + run), ci(self.width) }, s);
            };
            _ = mlx.mlx_array_free(self.buf.array);
            self.buf = next;
            if (@import("../tensor/plan/plan_api.zig").planned()) try next.landed(s);
            done += run;
        }
    }

    /// The ring as `write` of rows `x` at `p0` would leave it, made by another launch: `next` replaces the buffer.
    pub fn replace(self: *Ring, next: A) void {
        const kept = self.buf.replaced(next);
        _ = mlx.mlx_array_free(self.buf.array);
        self.buf = kept;
    }

    /// Writes `src` (`[cap, width]`) directly into the ring's buffer in place on Cooler (`landed`).
    pub fn writeAll(self: *Ring, src: A, s: S) !void {
        var arr: ?A = self.buf.array;
        defer self.buf = mlx_pages.InPlace.adopt(arr orelse none, .ring);
        try writeFixed(&arr, src, &.{ ci(self.cap), ci(self.width) }, s);
    }

    /// Copies rows for positions `[p0, p0 + n)` from `src` into `self` (modulo each ring's capacity)
    /// using in-place slice updates. Lands eagerly on Cooler so both `src` and `self` stay `sole`.
    pub fn copyRowsFrom(self: *Ring, src: *const Ring, p0: usize, n: usize, s: S) !void {
        if (n == 0 or self == src) return;
        if (self.width != src.width) return error.Dsv41RingBounds;
        const keep_n = @min(n, @min(self.cap, src.cap));
        const first = p0 + n - keep_n;
        var done: usize = 0;
        while (done < keep_n) {
            const src_slot = (first + done) % src.cap;
            const dst_slot = (first + done) % self.cap;
            const run = @min(keep_n - done, @min(src.cap - src_slot, self.cap - dst_slot));
            var part = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(part);
            try mlx.check(mlx.mlx_slice(
                &part,
                src.buf.array,
                &[_]c_int{ ci(src_slot), 0 },
                2,
                &[_]c_int{ ci(src_slot + run), ci(src.width) },
                2,
                &[_]c_int{ 1, 1 },
                2,
                s,
            ));
            var src_rows = part;
            var cast = mlx.mlx_array_new();
            defer if (cast.ctx != null) {
                _ = mlx.mlx_array_free(cast);
            };
            if (src.dt != self.dt) {
                try mlx.check(mlx.mlx_astype(&cast, part, self.dt, s));
                src_rows = cast;
            }
            const next = blk: {
                var up = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(up);
                break :blk try self.buf.write(&up, src_rows, &.{ ci(dst_slot), 0 }, &.{ ci(dst_slot + run), ci(self.width) }, s);
            };
            _ = mlx.mlx_array_free(self.buf.array);
            self.buf = next;
            try next.landed(s);
            done += run;
        }
    }

    /// Remaps live ring rows for positions `[pos - min(pos, min(src_cap, dst_cap)), pos)` from a
    /// host ring buffer of capacity `src_cap` into a host ring buffer of capacity `dst_cap`, zeroing unused rows.
    pub fn remapHostBytes(dst: []u8, dst_cap: usize, src: []const u8, src_cap: usize, pos: usize) void {
        if (dst_cap == 0 or src_cap == 0) return;
        const row_bytes = dst.len / dst_cap;
        std.debug.assert(dst.len == dst_cap * row_bytes);
        std.debug.assert(src.len == src_cap * row_bytes);
        if (dst_cap == src_cap) {
            @memcpy(dst, src);
            return;
        }
        @memset(dst, 0);
        const keep_n = @min(pos, @min(src_cap, dst_cap));
        const first = pos - keep_n;
        var done: usize = 0;
        while (done < keep_n) {
            const src_slot = (first + done) % src_cap;
            const dst_slot = (first + done) % dst_cap;
            const run = @min(keep_n - done, @min(src_cap - src_slot, dst_cap - dst_slot));
            @memcpy(
                dst[dst_slot * row_bytes ..][0 .. run * row_bytes],
                src[src_slot * row_bytes ..][0 .. run * row_bytes],
            );
            done += run;
        }
    }

    /// Rows for positions [lo, hi) in order; `hi - lo <= cap`.
    pub fn read(self: *const Ring, sc: *Scope, lo: usize, hi: usize) !A {
        if (lo > hi or hi - lo > self.cap) return error.Dsv41RingBounds;
        const len = hi - lo;
        if (len == 0) return sc.slice(self.buf.array, 0, 0, 0);
        var stack_idx: [512]i32 = undefined;
        const heap_idx = if (len > stack_idx.len) try std.heap.c_allocator.alloc(i32, len) else null;
        defer if (heap_idx) |h| std.heap.c_allocator.free(h);
        const idx = heap_idx orelse stack_idx[0..len];
        for (lo..hi, 0..) |p, k| idx[k] = @intCast(p % self.cap);
        return sc.take(self.buf.array, try sc.ints(idx, &.{ci(len)}), 0);
    }
};

pub const LState = struct {
    win: Ring,
    comp: ?Rows = null,
    idx_k: ?Rows = null,
    /// Ratio > 1 compressors: views (or dynamic MLX arrays) of the open group's kv and gate rows, f32.
    pend_kv: A = none,
    pend_gate: A = none,
    /// Fixed Cooler owner blocks `[r - 1, head_dim]` f32 for `pend_kv` / `pend_gate`.
    pend_kv_buf: ?A = null,
    pend_gate_buf: ?A = null,

    pub fn deinit(self: *LState) void {
        self.win.deinit();
        if (self.comp) |*r| r.deinit();
        if (self.idx_k) |*r| r.deinit();
        if (self.pend_kv.ctx != null) _ = mlx.mlx_array_free(self.pend_kv);
        if (self.pend_gate.ctx != null) _ = mlx.mlx_array_free(self.pend_gate);
        if (self.pend_kv_buf) |b| _ = mlx.mlx_array_free(b);
        if (self.pend_gate_buf) |b| _ = mlx.mlx_array_free(b);
    }
};

/// What a verify chunk keeps to give back its rejected rows: each compressor's row counts and open pooling group
/// as the chunk began, and the main rows the stages' windows take only for the rows that stay.
pub const Verify = struct {
    n0: usize,
    rows: usize,
    comp_used: []usize,
    idx_used: []usize,
    /// A pooling compressor's rows from its open group's first token on, as the chunk left them before it cut a new group.
    pend_kv: []A,
    pend_gate: []A,
    /// Matching snapshots for `State.extra_rings` when `extra_rings.len > 0` (empty = 0 extra allocs when loop is off).
    extra_rings: []LState = &.{},
    extra_comp_used: []usize = &.{},
    extra_idx_used: []usize = &.{},
    extra_pend_kv: []A = &.{},
    extra_pend_gate: []A = &.{},
    mh: A = none,
    /// True once `finishVerifyJoined` / `commitMain` has overwritten a wrapped slot in `st.ds` (which has cap `window`
    /// with no slack), so `abortVerifyReq` must fall back to `resetState` rather than returning stale stage rows.
    ds_dirty: bool = false,
};

/// Pre-allocated fixed restore-point slots on `State` (`point_slots`) so live points and rollbacks copy into pre-owned
/// buffers with zero pool allocations and keep live state buffers `sole`.
pub const Points = struct {
    cap: usize,
    gpa: ?std.mem.Allocator = null,
    slots: [point_slots]PointSlot = @splat(.{}),

    pub const PointSlot = struct {
        /// Per layer: `[win, pend_kv, pend_gate]`.
        layers: [cfg_mod.max_layers][3]?A = @splat(@splat(null)),
        /// Per extra pass ring (`State.extra_rings`): `[win, pend_kv, pend_gate]`, heap-allocated only when `extra_rings.len > 0`.
        extra_rings: [][3]?A = &.{},
        /// Per DSpark stage: stage window ring.
        ds: [cfg_mod.max_targets]?A = @splat(null),

        fn deinitExtra(self: *PointSlot, gpa: ?std.mem.Allocator) void {
            if (self.extra_rings.len == 0) return;
            for (self.extra_rings) |*row| fixed_ring.freeSlice(row);
            if (gpa) |a| a.free(self.extra_rings);
            self.extra_rings = &.{};
        }

        pub fn deinit(self: *PointSlot, gpa: ?std.mem.Allocator, n_layers: usize, n_ds: usize) void {
            for (self.layers[0..n_layers]) |*row| fixed_ring.freeSlice(row);
            self.deinitExtra(gpa);
            fixed_ring.freeSlice(self.ds[0..n_ds]);
        }

        pub fn isFree(self: *const PointSlot, n_layers: usize, n_ds: usize) !bool {
            for (self.layers[0..n_layers]) |row| for (row) |x| if (x) |a| {
                if (!try mlx.engine.sole(a)) return false;
            };
            for (self.extra_rings) |row| for (row) |x| if (x) |a| {
                if (!try mlx.engine.sole(a)) return false;
            };
            for (self.ds[0..n_ds]) |x| if (x) |a| {
                if (!try mlx.engine.sole(a)) return false;
            };
            return true;
        }
    };

    pub fn deinit(self: *Points, n_layers: usize, n_ds: usize) void {
        for (self.slots[0..self.cap]) |*sl| sl.deinit(self.gpa, n_layers, n_ds);
    }

    pub fn allocSlot(self: *Points, n_layers: usize, n_ds: usize) !usize {
        for (self.slots[0..self.cap], 0..) |*sl, i| {
            if (try sl.isFree(n_layers, n_ds)) return i;
        }
        return error.Dsv41PointsFull;
    }
};

pub const SpecUndo = struct {
    win: Ring = .{ .buf = .none, .cap = 0, .width = 0, .dt = .bfloat16 },
    /// Scratch ring for capped `extra_rings` when `SUSHI_LOOP_RING_WINDOW < cfg.window` (empty otherwise).
    win_extra: Ring = .{ .buf = .none, .cap = 0, .width = 0, .dt = .bfloat16 },
    pend_kv_buf: ?A = null,
    pend_gate_buf: ?A = null,
    verify_kv_buf: ?A = null,
    verify_gate_buf: ?A = null,
    max_ratio: usize = 0,

    pub fn deinit(self: *SpecUndo) void {
        self.win.deinit();
        self.win_extra.deinit();
        fixed_ring.freeOne(&self.pend_kv_buf);
        fixed_ring.freeOne(&self.pend_gate_buf);
        fixed_ring.freeOne(&self.verify_kv_buf);
        fixed_ring.freeOne(&self.verify_gate_buf);
        self.max_ratio = 0;
    }
};

pub const State = struct {
    ablation: ?@import("../ablation.zig").Active = null,
    gpa: std.mem.Allocator,
    /// Which state this is, for a record of it (`dsv41_prefix.Live`): a made state takes a new one, and the state keeps
    /// it as it rolls back or moves between its model and a request.
    id: u64 = 0,
    /// The KV cache of the request whose forward last moved this state; 0 once a rollback hands it to the next one.
    /// Only that request publishes a record of it (`ownedBy`).
    owner: usize = 0,
    n: usize = 0,
    end_tokens: usize = 0,
    reach: usize = 0,
    layers: []LState,
    /// Heap-allocated extra window rings for looped passes (q >= 1); empty when loop is off (0 extra allocs).
    extra_rings: []LState = &.{},
    /// Pre-allocated external verify snapshot rings for `extra_rings` (0 allocs when loop or DSpark is off),
    /// so `initVerifyExtra` inside a D97 narrow frame copies in place with zero `PlanEscape`.
    verify_extra_rings: []Ring = &.{},
    /// Per-extra-ring SSD restore row counts (`2 * extra_rings.len`), allocated only when `extra_rings.len > 0`.
    restore_extra_counts: [][2]usize = &.{},
    /// The request's compressed token ids (Engram look-back).
    hist: std.ArrayList(u32) = .empty,
    /// Per DSpark stage: the window of the main stream's keys for the committed positions.
    ds: []Ring = &.{},
    /// Backbone window rings carry verify rollback rows (true for both DSpark and head-less lookup verify).
    verify_slack: bool = false,
    /// Active verify rollback slack width (`16` default, `64` on resident single-node NAX GPU).
    verify_slack_rows: u32 = cfg_mod.ring_slack,
    /// The stage rings hold a commit no pass has submitted yet (`commitMain` lazy); `flushMain` submits it.
    main_lazy: bool = false,
    verify: ?Verify = null,
    /// Fixed Cooler verify buffers (`r - 1 + ring_slack` rows) and main hidden rows (`ring_slack` rows).
    verify_pend_kv: [cfg_mod.max_layers]?A = @splat(null),
    verify_pend_gate: [cfg_mod.max_layers]?A = @splat(null),
    verify_mh: ?A = null,
    /// Pre-allocated Cooler point slots for zero-pool live points & rollbacks.
    points: ?*Points = null,
    /// Pre-allocated single-layer undo scratch for zero-pool `specOn` rollbacks on Cooler.
    spec_undo: SpecUndo = .{},
    /// `bindRequest` made this state for a request that has not run yet: its first forward keeps it, where it would
    /// reset a state left by another (`takeBoundState`).
    bound_fresh: bool = false,
    /// Rank 0 restored/rolled back this state since its last forward; the next TP forward syncs Rank 1+.
    tp_sync_needed: bool = false,
    /// SSD KV-offload runtime (model-owned) and this state's lazy slot in it; null slot allocates on first use.
    offload_rt: ?*dsv41_offload.Runtime = null,
    offload_slot: ?u8 = null,

    pub fn ensureOffloadSlot(self: *State) !?u8 {
        const rt = self.offload_rt orelse return null;
        if (self.offload_slot == null) self.offload_slot = try rt.allocSlot();
        return self.offload_slot;
    }

    /// Rolls this state's SSD-offloaded `comp` rows for layer `li` back from `old_used` to `new_used`
    /// (DSpark verify rejection / restore rewind), releasing offload pages past the new end via
    /// `Runtime.truncateLayer`. No-ops when nothing shrinks (`new_used >= old_used`: full accepts pay
    /// zero flush), when the layer is not offload-backed (null runtime/slot, unpacked store, or not a
    /// KV source), or during dry plan recordings. In Direct-LUT mode an intra-page shrink to a
    /// non-zero end also skips the truncate: the boundary page stays pinned in `tails`/`page_lut` and
    /// the next `appendComp` overwrites the rejected sub-rows in place on the GPU stream, so the
    /// common c=1/c=4 DSpark rejection path pays no `flushEpoch`. Callers run this BEFORE rewinding
    /// `rows.used` so a failure leaves every layer's `rows.used` untouched for abort/reset handling.
    pub fn rollbackOffloadComp(self: *State, c: *const cfg_mod.Config, li: usize, old_used: usize, new_used: usize) !void {
        if (new_used >= old_used) return;
        const rt = self.offload_rt orelse return;
        const slot = self.offload_slot orelse return;
        if (plan_api.current().mode == .dry) return;
        if (li >= self.layers.len) return;
        const rows = self.layers[li].comp orelse return;
        if (rows.pack == null) return;
        const rps: usize = rt.layout.rows_per_slab;
        if (rt.direct_lut_enabled and new_used > 0 and (new_used - 1) / rps == (old_used - 1) / rps) return;
        const ord = dsv41_offload.kvSourceOrdinal(c, li) orelse return;
        try rt.truncateLayer(slot, ord, new_used);
    }

    /// Allocates `count` heap-owned pass window rings (`extra_rings`) for looped passes `q >= 1` using `self.gpa`.
    /// When `count == 0`, releases any existing extra rings and performs zero allocations.
    pub fn initExtraRings(self: *State, count: usize, cap: usize, width: usize, dt: mlx.mlx_dtype, s: S) !void {
        self.deinitExtraRings();
        if (count == 0) return;
        const owned = mlx.engine.widePhase();
        defer owned.end();
        const rings = try self.gpa.alloc(LState, count);
        var made: usize = 0;
        errdefer {
            for (rings[0..made]) |*l| l.deinit();
            self.gpa.free(rings);
        }
        const counts = try self.gpa.alloc([2]usize, 2 * count);
        errdefer self.gpa.free(counts);
        @memset(counts, .{ 0, 0 });
        for (rings) |*l| {
            l.* = .{ .win = try Ring.init(cap, width, dt, s) };
            made += 1;
        }
        if (self.ds.len > 0 or self.verify_slack) try self.ensureVerifyRings(rings, s);
        self.extra_rings = rings;
        self.restore_extra_counts = counts;
    }

    /// Frees `extra_rings` and any associated extra point/restore buffers cleanly using `self.gpa`.
    pub fn deinitExtraRings(self: *State) void {
        if (self.points) |pts| {
            const pa = pts.gpa orelse self.gpa;
            for (pts.slots[0..pts.cap]) |*sl| sl.deinitExtra(pa);
        }
        if (self.restore_extra_counts.len != 0) {
            self.gpa.free(self.restore_extra_counts);
            self.restore_extra_counts = &.{};
        }
        self.freeVerifyRings();
        if (self.extra_rings.len != 0) {
            for (self.extra_rings) |*l| l.deinit();
            self.gpa.free(self.extra_rings);
            self.extra_rings = &.{};
        }
    }

    /// Clears dynamic per-request fields on `extra_rings` while keeping their pre-allocated ring buffers.
    pub fn resetExtraRings(self: *State) void {
        for (self.extra_rings) |*ls| {
            if (ls.comp) |*r| r.truncate(0);
            if (ls.idx_k) |*r| r.truncate(0);
            if (ls.pend_kv.ctx != null) _ = mlx.mlx_array_free(ls.pend_kv);
            if (ls.pend_gate.ctx != null) _ = mlx.mlx_array_free(ls.pend_gate);
            ls.pend_kv = none;
            ls.pend_gate = none;
        }
        if (self.restore_extra_counts.len != 0) @memset(self.restore_extra_counts, .{ 0, 0 });
    }

    /// Resets per-request state fields in place (backbone layers and `extra_rings`), keeping buffer allocations.
    pub fn reset(self: *State) void {
        if (self.offload_slot) |slot| if (self.offload_rt) |rt| {
            if (plan_api.current().mode != .dry) {
                rt.freeSlot(slot);
                self.offload_slot = null;
            }
            for (self.layers) |*ls| if (ls.comp) |*r| {
                r.used = 0;
            };
        };
        self.dropVerify();
        self.n = 0;
        self.owner = 0;
        self.bound_fresh = false;
        self.hist.clearRetainingCapacity();
        for (self.layers) |*ls| {
            if (ls.comp) |*r| r.truncate(0);
            if (ls.idx_k) |*r| r.truncate(0);
            if (ls.pend_kv.ctx != null) _ = mlx.mlx_array_free(ls.pend_kv);
            if (ls.pend_gate.ctx != null) _ = mlx.mlx_array_free(ls.pend_gate);
            ls.pend_kv = none;
            ls.pend_gate = none;
        }
        self.resetExtraRings();
    }

    /// Swaps pass `q >= 1` window ring `extra_idx` into `self.layers[backbone_layer].win` (pair with `defer`
    /// swap-back so MLA attention never branches on `extra_rings` and backbone `comp`/`idx_k`/`pend_*` stay untouched).
    pub fn swapPassRing(self: *State, backbone_layer: usize, extra_idx: usize) void {
        std.debug.assert(backbone_layer < self.layers.len);
        std.debug.assert(extra_idx < self.extra_rings.len);
        std.mem.swap(Ring, &self.layers[backbone_layer].win, &self.extra_rings[extra_idx].win);
    }

    /// Snapshots `extra_rings` onto an open `Verify` handle so DSpark verify rollback restores pass `q >= 1`
    /// rings identically to backbone rings. No-op with 0 allocations when `extra_rings.len == 0`.
    pub fn initVerifyExtra(self: *State, s: S) !void {
        const v = &(self.verify orelse return error.Dsv41NoVerify);
        const n = self.extra_rings.len;
        if (n == 0 or v.extra_rings.len != 0) return;
        const use_fixed = self.verify_extra_rings.len == n;
        const owned = if (!use_fixed) mlx.engine.widePhase() else null;
        defer if (owned) |o| o.end();
        if (!use_fixed) {
            const lens = try self.gpa.alloc(usize, 3 * n);
            defer self.gpa.free(lens);
            for (self.extra_rings, 0..) |*ls, i| {
                const of = lens[3 * i ..][0..3];
                of[0] = rowBytes(ls.win.buf.array, ls.win.cap);
                of[1] = rowBytes(ls.pend_kv, rowsOf(ls.pend_kv));
                of[2] = rowBytes(ls.pend_gate, rowsOf(ls.pend_gate));
            }
            mlx.engine.room(lens);
        }
        const rings = try self.gpa.alloc(LState, n);
        var made: usize = 0;
        errdefer {
            for (rings[0..made]) |*l| l.deinit();
            self.gpa.free(rings);
        }
        const comp_used = try self.gpa.alloc(usize, n);
        errdefer self.gpa.free(comp_used);
        const idx_used = try self.gpa.alloc(usize, n);
        errdefer self.gpa.free(idx_used);
        const pend_kv = try self.gpa.alloc(A, n);
        errdefer self.gpa.free(pend_kv);
        const pend_gate = try self.gpa.alloc(A, n);
        errdefer self.gpa.free(pend_gate);
        @memset(pend_kv, none);
        @memset(pend_gate, none);
        var p_made: usize = 0;
        errdefer {
            for (pend_kv[0..p_made]) |a| if (a.ctx != null) {
                _ = mlx.mlx_array_free(a);
            };
            for (pend_gate[0..p_made]) |a| if (a.ctx != null) {
                _ = mlx.mlx_array_free(a);
            };
        }
        for (self.extra_rings, 0..) |*ls, i| {
            if (use_fixed) {
                var dst = &self.verify_extra_rings[i];
                try dst.writeAll(ls.win.buf.array, s);
                rings[i] = .{ .win = .{ .buf = dst.buf.share(), .cap = dst.cap, .width = dst.width, .dt = ls.win.dt } };
            } else {
                var snap = try Ring.init(ls.win.cap, ls.win.width, ls.win.dt, s);
                errdefer snap.deinit();
                try snap.writeAll(ls.win.buf.array, s);
                rings[i] = .{ .win = snap };
            }
            made += 1;
            comp_used[i] = if (ls.comp) |r| r.used else 0;
            idx_used[i] = if (ls.idx_k) |r| r.used else 0;
            pend_kv[i] = if (ls.pend_kv.ctx != null) try ownedRows(ls.pend_kv, rowsOf(ls.pend_kv), s) else none;
            pend_gate[i] = if (ls.pend_gate.ctx != null) try ownedRows(ls.pend_gate, rowsOf(ls.pend_gate), s) else none;
            p_made += 1;
        }
        v.extra_rings = rings;
        v.extra_comp_used = comp_used;
        v.extra_idx_used = idx_used;
        v.extra_pend_kv = pend_kv;
        v.extra_pend_gate = pend_gate;
    }

    /// Restores `extra_rings` from the open `Verify` snapshot (`initVerifyExtra`). No-op when `extra_rings.len == 0`.
    pub fn rollbackVerifyExtra(self: *State, s: S) !void {
        const v = &(self.verify orelse return error.Dsv41NoVerify);
        const n = self.extra_rings.len;
        if (n == 0) return;
        if (v.extra_rings.len != n or v.extra_comp_used.len != n or v.extra_idx_used.len != n or v.extra_pend_kv.len != n or v.extra_pend_gate.len != n) {
            return error.Dsv41CheckpointMismatch;
        }
        for (self.extra_rings, v.extra_rings, 0..) |*ls, *snap, i| {
            try ls.win.writeAll(snap.win.buf.array, s);
            ls.win.dt = snap.win.dt;
            if (ls.comp) |*r| r.used = v.extra_comp_used[i];
            if (ls.idx_k) |*r| r.used = v.extra_idx_used[i];
            if (ls.pend_kv.ctx != null) _ = mlx.mlx_array_free(ls.pend_kv);
            if (ls.pend_gate.ctx != null) _ = mlx.mlx_array_free(ls.pend_gate);
            ls.pend_kv = none;
            ls.pend_gate = none;
            if (present(v.extra_pend_kv[i])) {
                if (ls.pend_kv_buf != null) {
                    const bs = mlx.getShape(ls.pend_kv_buf.?);
                    try writeFixed(&ls.pend_kv_buf, v.extra_pend_kv[i], &.{ bs[0], bs[1] }, s);
                    ls.pend_kv = try headRows(ls.pend_kv_buf.?, rowsOf(v.extra_pend_kv[i]), s);
                } else {
                    try shareInto(&ls.pend_kv, v.extra_pend_kv[i]);
                }
            }
            if (present(v.extra_pend_gate[i])) {
                if (ls.pend_gate_buf != null) {
                    const bs = mlx.getShape(ls.pend_gate_buf.?);
                    try writeFixed(&ls.pend_gate_buf, v.extra_pend_gate[i], &.{ bs[0], bs[1] }, s);
                    ls.pend_gate = try headRows(ls.pend_gate_buf.?, rowsOf(v.extra_pend_gate[i]), s);
                } else {
                    try shareInto(&ls.pend_gate, v.extra_pend_gate[i]);
                }
            }
        }
    }

    pub fn verifySlackRows(self: *const State) u32 {
        return @max(self.verify_slack_rows, cfg_mod.ring_slack);
    }

    pub fn deinit(self: *State) void {
        const nl = self.layers.len;
        const n_ds = self.ds.len;
        self.dropVerify();
        if (self.points) |pts| {
            pts.deinit(nl, n_ds);
            self.gpa.destroy(pts);
            self.points = null;
        }
        self.deinitExtraRings();
        fixed_ring.freeSlice(self.verify_pend_kv[0..nl]);
        fixed_ring.freeSlice(self.verify_pend_gate[0..nl]);
        fixed_ring.freeOne(&self.verify_mh);
        self.spec_undo.deinit();
        if (self.offload_slot) |slot| {
            if (self.offload_rt) |rt| rt.freeSlot(slot);
            self.offload_slot = null;
        }
        for (self.layers) |*l| l.deinit();
        self.gpa.free(self.layers);
        for (self.ds) |*r| r.deinit();
        self.gpa.free(self.ds);
        self.hist.deinit(self.gpa);
    }

    pub fn forwardReach(self: *State, end: usize, rows: usize) usize {
        if (end != 0) self.end_tokens = end;
        return retention.nextReach(self.end_tokens, self.reach, self.n + rows);
    }

    pub fn compactForPark(self: *State) void {
        std.debug.assert(self.verify == null);
        self.end_tokens = 0;
        self.reach = 0;
        const nl = self.layers.len;
        if (self.points) |pts| retention.compactSlots(pts.slots[0..pts.cap], pts.gpa orelse self.gpa, nl, self.ds.len);
        self.spec_undo.deinit();
        self.spec_undo = .{};
        fixed_ring.freeSlice(self.verify_pend_kv[0..nl]);
        fixed_ring.freeSlice(self.verify_pend_gate[0..nl]);
        fixed_ring.freeOne(&self.verify_mh);
        self.freeVerifyRings();
    }

    pub fn hasFixedOwners(self: *const State, c: *const cfg_mod.Config, has_dspark: bool, has_verify_slack: bool) bool {
        const slack_on = has_dspark or has_verify_slack;
        const vslack = self.verifySlackRows();
        const nl = @min(self.layers.len, c.layers);
        for (self.layers[0..nl], 0..) |*ls, li| {
            const r = c.ratios[li];
            if (c.isKvSource(li) and r > 1) {
                if (ls.pend_kv_buf == null or ls.pend_gate_buf == null) return false;
                if (slack_on and (self.verify_pend_kv[li] == null or self.verify_pend_gate[li] == null)) return false;
            }
        }
        if (has_dspark and self.verify_mh == null) return false;
        const slack: usize = if (slack_on) vslack else 0;
        const win_cap = c.window + slack;
        if (self.spec_undo.win.cap != win_cap) return false;
        const extra_win_cap: usize = if (self.extra_rings.len > 0 and self.extra_rings[0].win.cap != win_cap) self.extra_rings[0].win.cap else 0;
        if (self.spec_undo.win_extra.cap != extra_win_cap) return false;
        var max_r: usize = 1;
        for (0..c.layers) |li| if (c.isKvSource(li)) {
            max_r = @max(max_r, c.ratios[li]);
        };
        if (max_r > 1) {
            if (self.spec_undo.pend_kv_buf == null or self.spec_undo.pend_gate_buf == null) return false;
            if (slack_on and (self.spec_undo.verify_kv_buf == null or self.spec_undo.verify_gate_buf == null)) return false;
        }
        if (slack_on and self.extra_rings.len > 0 and self.verify_extra_rings.len != self.extra_rings.len) return false;
        const pts = self.points orelse return false;
        for (pts.slots[0..pts.cap]) |*slot| {
            for (0..c.layers) |li| {
                if (slot.layers[li][0] == null) return false;
                const r = c.ratios[li];
                if (c.isKvSource(li) and r > 1 and (slot.layers[li][1] == null or slot.layers[li][2] == null)) return false;
            }
            for (slot.ds[0..self.ds.len]) |owner| if (owner == null) return false;
            if (self.extra_rings.len > 0) {
                if (slot.extra_rings.len != self.extra_rings.len) return false;
                for (slot.extra_rings) |row| if (row[0] == null) return false;
            }
        }
        return true;
    }

    pub fn needsReserve(self: *const State, c: *const cfg_mod.Config, has_dspark: bool, has_verify_slack: bool, need: usize) bool {
        if (need > self.reach) return true;
        if (!self.hasFixedOwners(c, has_dspark, has_verify_slack)) return true;
        for (self.layers, 0..) |*ls, li| {
            const want: usize = @intCast(c.storeRows(li, need));
            if (self.offload_rt == null) if (ls.comp) |r| if (r.cap < want) return true;
            if (ls.idx_k) |r| if (r.cap < want) return true;
        }
        return false;
    }

    fn ensureVerifyRings(self: *State, extra: []const LState, s: S) !void {
        if (extra.len == 0 or self.verify_extra_rings.len != 0) return;
        const rings = try self.gpa.alloc(Ring, extra.len);
        var made: usize = 0;
        errdefer {
            for (rings[0..made]) |*r| r.deinit();
            self.gpa.free(rings);
        }
        for (rings, extra) |*r, *ls| {
            r.* = try Ring.init(ls.win.cap, ls.win.width, ls.win.dt, s);
            made += 1;
        }
        self.verify_extra_rings = rings;
    }

    fn freeVerifyRings(self: *State) void {
        for (self.verify_extra_rings) |*r| r.deinit();
        if (self.verify_extra_rings.len != 0) self.gpa.free(self.verify_extra_rings);
        self.verify_extra_rings = &.{};
    }

    pub fn dropVerify(self: *State) void {
        const v = self.verify orelse return;
        for (v.pend_kv) |x| if (x.ctx != null) {
            _ = mlx.mlx_array_free(x);
        };
        for (v.pend_gate) |x| if (x.ctx != null) {
            _ = mlx.mlx_array_free(x);
        };
        for (v.extra_rings) |*l| l.deinit();
        if (v.extra_rings.len != 0) self.gpa.free(v.extra_rings);
        for (v.extra_pend_kv) |x| if (x.ctx != null) {
            _ = mlx.mlx_array_free(x);
        };
        for (v.extra_pend_gate) |x| if (x.ctx != null) {
            _ = mlx.mlx_array_free(x);
        };
        if (v.extra_comp_used.len != 0) self.gpa.free(v.extra_comp_used);
        if (v.extra_idx_used.len != 0) self.gpa.free(v.extra_idx_used);
        if (v.extra_pend_kv.len != 0) self.gpa.free(v.extra_pend_kv);
        if (v.extra_pend_gate.len != 0) self.gpa.free(v.extra_pend_gate);
        if (v.mh.ctx != null) _ = mlx.mlx_array_free(v.mh);
        self.gpa.free(v.comp_used);
        self.gpa.free(v.idx_used);
        self.gpa.free(v.pend_kv);
        self.gpa.free(v.pend_gate);
        self.verify = null;
    }
};

pub fn arrayBytes(a: A) u64 {
    if (a.ctx == null) return 0;
    return @as(u64, mlx.mlx_array_size(a)) * @as(u64, mlx.mlx_array_itemsize(a));
}

/// The state's resident bytes as allocated: every layer's window ring, compressed and index rows
/// (their capacity) and open pooling group.
pub fn stateBytes(st: *const State) u64 {
    var bytes: u64 = 0;
    for (st.layers) |*l| {
        bytes += arrayBytes(l.win.buf.array) + arrayBytes(l.pend_kv) + arrayBytes(l.pend_gate);
        if (l.comp) |r| bytes += arrayBytes(r.buf.array) + arrayBytes(r.sbuf.array);
        if (l.idx_k) |r| bytes += arrayBytes(r.buf.array) + arrayBytes(r.sbuf.array);
    }
    for (st.extra_rings) |*l| {
        bytes += arrayBytes(l.win.buf.array) + arrayBytes(l.pend_kv) + arrayBytes(l.pend_gate);
        if (l.comp) |r| bytes += arrayBytes(r.buf.array) + arrayBytes(r.sbuf.array);
        if (l.idx_k) |r| bytes += arrayBytes(r.buf.array) + arrayBytes(r.sbuf.array);
    }
    for (st.ds) |r| bytes += arrayBytes(r.buf.array);
    return bytes;
}

/// Every buffer a parked Cooler state holds, each once and as the pool holds it (`pool_class.poolBytes`, as the
/// request's bill counts them): `stateBytes`' rows and rings, and the fixed owners it leaves out (the open groups'
/// blocks, the verify and undo scratch, every point slot, in use or not).
pub fn heldBytes(st: *const State) u64 {
    var bytes: u64 = 0;
    for (st.layers) |*l| {
        bytes += held(l.win.buf.array);
        if (l.comp) |r| bytes += held(r.buf.array) + held(r.sbuf.array);
        if (l.idx_k) |r| bytes += held(r.buf.array) + held(r.sbuf.array);
        // On Cooler the open group's rows are views of its owner blocks.
        bytes += held(l.pend_kv_buf orelse l.pend_kv);
        bytes += held(l.pend_gate_buf orelse l.pend_gate);
    }
    for (st.extra_rings) |*l| {
        bytes += held(l.win.buf.array);
        if (l.comp) |r| bytes += held(r.buf.array) + held(r.sbuf.array);
        if (l.idx_k) |r| bytes += held(r.buf.array) + held(r.sbuf.array);
        bytes += held(l.pend_kv_buf orelse l.pend_kv);
        bytes += held(l.pend_gate_buf orelse l.pend_gate);
    }
    for (st.ds) |r| bytes += held(r.buf.array);
    for (st.verify_pend_kv[0..st.layers.len], st.verify_pend_gate[0..st.layers.len]) |kv, gate| {
        if (kv) |a| bytes += held(a);
        if (gate) |a| bytes += held(a);
    }
    if (st.verify_mh) |a| bytes += held(a);
    for (st.verify_extra_rings) |r| bytes += held(r.buf.array);
    bytes += held(st.spec_undo.win.buf.array);
    bytes += held(st.spec_undo.win_extra.buf.array);
    for ([_]?A{ st.spec_undo.pend_kv_buf, st.spec_undo.pend_gate_buf, st.spec_undo.verify_kv_buf, st.spec_undo.verify_gate_buf }) |x| if (x) |a| {
        bytes += held(a);
    };
    if (st.points) |pts| for (pts.slots[0..pts.cap]) |*slot| {
        for (slot.layers[0..st.layers.len]) |row| for (row) |x| if (x) |a| {
            bytes += held(a);
        };
        for (slot.extra_rings) |row| for (row) |x| if (x) |a| {
            bytes += held(a);
        };
        for (slot.ds[0..st.ds.len]) |x| if (x) |a| {
            bytes += held(a);
        };
    };
    return bytes;
}

/// The bytes the buffer behind `a` takes: a pool buffer's size class on the engine of our own, else its own bytes.
fn held(a: A) u64 {
    if (a.ctx == null) return 0;
    const n = arrayBytes(a);
    return if (mlx.engine.isOurs(a)) @import("../tensor/pool_class.zig").poolBytes(@intCast(n)) else n;
}

/// The first `n` rows of `x` as a view.
pub fn headRows(x: A, n: usize, s: S) !A {
    if (x.ctx == null or n == 0) return none;
    const sh = mlx.getShape(x);
    var head = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(head);
    try mlx.check(mlx.mlx_slice(&head, x, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ ci(n), sh[1] }, 2, &[_]c_int{ 1, 1 }, 2, s));
    return head;
}

pub fn rowsOf(x: A) usize {
    return if (x.ctx != null) dim(x, 0) else 0;
}

/// The bytes of rows [0, n) of `x`.
pub fn rowBytes(x: A, n: usize) usize {
    if (x.ctx == null or n == 0 or mlx.mlx_array_ndim(x) == 0) return 0;
    const rows = dim(x, 0);
    if (rows == 0) return 0;
    return n * (mlx.mlx_array_size(x) / rows) * mlx.mlx_array_itemsize(x);
}

/// An owned copy of rows [0, n) that keeps every bit (a float add of zero would turn -0.0 into +0.0).
pub fn ownedRows(x: A, n: usize, s: S) !A {
    if (x.ctx == null or n == 0) return none;
    const head = try headRows(x, n, s);
    defer _ = mlx.mlx_array_free(head);
    const dt = mlx.mlx_array_dtype(x);
    const raw_dt: mlx.mlx_dtype = switch (dt) {
        .bfloat16, .float16 => .uint16,
        .float32 => .uint32,
        else => dt,
    };
    var raw = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(raw);
    try mlx.check(mlx.mlx_view(&raw, head, raw_dt, s));
    var copy = mlx.mlx_array_new();
    {
        errdefer _ = mlx.mlx_array_free(copy);
        try mlx.check(mlx.engine.copyOwned(&copy, raw));
    }
    if (raw_dt == dt) return copy;
    defer _ = mlx.mlx_array_free(copy);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_view(&out, copy, dt, s));
    return out;
}

/// A copy of `src` in a buffer of its own, or null.
pub fn copyOf(src: ?A, s: S) !?A {
    const a = src orelse return null;
    if (a.ctx == null) return null;
    var c = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(c);
    try mlx.check(if (mlx.engine.isOurs(a)) mlx.engine.copyOwned(&c, a) else mlx.mlx_copy(&c, a, s));
    return c;
}

/// `value` written over the fixed block `buf` from its first element, in place; the block made zeros of `full` (and
/// `value`'s dtype) when it has none or another: it is the state's own, so the forward that writes it leaves nothing of
/// its own behind (docs/bill_redesign.md part 8).
pub fn writeFixed(buf: *?A, value: A, full: []const c_int, s: S) !void {
    if (value.ctx == null) return error.Dsv41CheckpointMismatch;
    return fixed_ring.writeFixed(buf, value, full, s) catch |e| switch (e) {
        error.TensorShape => error.Dsv41FixedOverflow,
        else => e,
    };
}

/// Copies `value` into the first `size(value)` elements of fixed 2-D owner `buf` (`[cap_elems, 1]` of `value`'s
/// dtype) and returns a zero-copy view reshaped to `value`'s exact shape. Callers must free any prior view referencing
/// `buf.*` before calling so the owner stays sole.
pub fn storeFixed(buf: *?A, value: A, cap_elems: c_int, s: S) !A {
    if (value.ctx == null) return error.Dsv41CheckpointMismatch;
    if (cap_elems < 0 or mlx.mlx_array_size(value) > @as(usize, @intCast(cap_elems))) return error.Dsv41FixedOverflow;
    return fixed_ring.storeFixed(buf, value, cap_elems, s) catch |e| switch (e) {
        error.TensorShape => error.Dsv41FixedOverflow,
        else => e,
    };
}

/// Whether `view` shares its backing Cooler store and dtype with fixed ring owner `owner`.
pub fn isViewOf(view: A, owner: ?A) bool {
    const b = owner orelse return false;
    if (view.ctx == null or !mlx.engine.isOurs(view) or !mlx.engine.isOurs(b)) return false;
    return mlx.mlx_array_dtype(view) == mlx.mlx_array_dtype(b) and
        mlx.engine.storeKey(view) == mlx.engine.storeKey(b);
}

/// Returns a zero-copy view of the first `prod(shape)` elements of flat `[>= n, 1]` fixed ring owner `owner`,
/// reshaped to `shape`. Used after writing directly into `owner` via `metal_def.launchInPlace`.
pub fn viewFixed(owner: A, shape: []const c_int, s: S) !A {
    if (owner.ctx == null) return error.Dsv41CheckpointMismatch;
    var n: usize = 1;
    for (shape) |d| {
        if (d < 0) return error.Dsv41FixedOverflow;
        n = std.math.mul(usize, n, @intCast(d)) catch return error.Dsv41FixedOverflow;
    }
    const osh = mlx.getShape(owner);
    if (osh.len != 2 or osh[1] != 1 or osh[0] < 0 or n > @as(usize, @intCast(osh[0]))) return error.Dsv41FixedOverflow;
    const head = blk: {
        var h = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(h);
        try mlx.check(mlx.mlx_slice(&h, owner, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ ci(n), 1 }, 2, &[_]c_int{ 1, 1 }, 2, s));
        break :blk h;
    };
    if (shape.len == 2 and shape[1] == 1) return head;
    defer _ = mlx.mlx_array_free(head);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_reshape(&out, head, shape.ptr, shape.len, s));
    return out;
}

/// Pins `live_view` into `pin_slot` with zero GPU copy when `live_view` is already backed by `live_slot` and
/// `pin_slot` holds a matching-shape, matching-dtype sole fixed ring owner: swaps the two backing owners so
/// `pin_slot` retains `live_view`'s immutable bytes and `live_slot` immediately receives a fresh sole owner.
/// Falls back to `storeFixed(pin_slot, live_view, cap, s)` whenever zero-copy pinning does not apply.
pub fn pinFixedSlot(live_slot: *?A, pin_slot: *?A, live_view: A, cap: c_int, s: S) !A {
    if (live_view.ctx == null) return error.Dsv41CheckpointMismatch;
    if (pin_slot.*) |pb| if (live_slot.*) |lb| {
        if (isViewOf(live_view, lb) and
            mlx.mlx_array_dtype(pb) == mlx.mlx_array_dtype(lb) and
            std.mem.eql(c_int, mlx.getShape(pb), mlx.getShape(lb)) and
            (mlx.engine.sole(pb) catch false))
        {
            var out = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(out);
            try mlx.check(mlx.mlx_array_set(&out, live_view));
            std.mem.swap(?A, live_slot, pin_slot);
            return out;
        }
    };
    return storeFixed(pin_slot, live_view, cap, s);
}

/// Picks a sole slot from a 2-slot logits ring (`blocks`), preferring `turn_ptr.*` and falling back to `turn_ptr.* ^ 1`
/// when `turn_ptr.*` is still referenced by a caller view (e.g. after `queuedHead` is discarded on a last-layer
/// speculative rollback). Advances `turn_ptr.*` past the chosen slot.
pub fn pickSolePair(blocks: *[2]?A, turn_ptr: *u1, s: S) !u1 {
    return fixed_ring.pickSolePair(blocks, turn_ptr, s, plan_api.planned()) catch |e| switch (e) {
        error.FixedBlocksHeld => error.Dsv41LogitsBlocksHeld,
        else => e,
    };
}

/// One request's logits block (`blocks[turn]`) written with rows `[start, stop)` of `joined` (`[rows, vocab]`) and
/// handed back as `[1, stop - start, vocab]` view.
pub fn writeGroupBlock(blocks: *[2]?A, turn_ptr: *u1, joined: A, start: c_int, stop: c_int, rows: c_int, s: S) !A {
    return fixed_ring.writeGroupBlock(blocks, turn_ptr, joined, start, stop, rows, s) catch |e| switch (e) {
        error.FixedBlocksHeld => error.Dsv41LogitsBlocksHeld,
        error.TensorShape => error.Dsv41FixedOverflow,
        else => e,
    };
}

/// A slot array the checkpoint holds; every real one is 2-D, and an absent one is stored as a one-byte placeholder.
pub fn present(a: A) bool {
    return a.ctx != null and mlx.mlx_array_ndim(a) == 2 and mlx.mlx_array_size(a) > 0;
}

pub fn shareInto(dst: *A, src: A) !void {
    if (dst.ctx != null) _ = mlx.mlx_array_free(dst.*);
    dst.* = none;
    if (!present(src)) return;
    dst.* = mlx.mlx_array_new();
    errdefer {
        _ = mlx.mlx_array_free(dst.*);
        dst.* = none;
    }
    try mlx.check(mlx.mlx_array_set(dst, src));
}

/// Tokens per row of layer `li`'s compressed rows and of its index keys; 0 where the layer keeps none. A restore
/// point at position `n` holds `n / ratio` rows of each.
pub fn rowRatios(c: *const cfg_mod.Config, li: usize) [2]u32 {
    const r: u32 = c.ratios[li];
    return .{ if (c.isKvSource(li)) r else 0, if (c.isOwner(li)) r else 0 };
}

/// `slotCount` for a config.
pub fn slotCountFor(c: *const cfg_mod.Config, dspark: bool) usize {
    return 2 * c.layers + (if (dspark) c.n_mtp else 0);
}

/// `slotCount` including `extra_layers` pass window rings (0 extra when loop is off).
pub fn slotCountWithExtra(c: *const cfg_mod.Config, dspark: bool, extra_layers: usize) usize {
    return slotCountFor(c, dspark) + extra_layers;
}

/// Ensures `st` has every fixed owner (`pend_kv_buf`, `pend_gate_buf`, `verify_*`, `Points` slots) and row stores
/// sized for a request reaching `reach` tokens. Enters `widePhase()` on Cooler so persistent owner allocations pass a
/// closed pool cleanly.
pub fn reserveState(st: *State, c: *const cfg_mod.Config, act: mlx.mlx_dtype, has_dspark: bool, reach: usize, s: S) !void {
    return reserveStateWith(st, c, act, has_dspark, has_dspark, reach, s);
}

pub fn reserveStateWith(st: *State, c: *const cfg_mod.Config, act: mlx.mlx_dtype, has_dspark: bool, has_verify_slack: bool, reach: usize, s: S) !void {
    const owned = mlx.engine.widePhase();
    defer owned.end();
    for (st.layers, 0..) |*ls, li| {
        const goal: usize = @intCast(c.storeRows(li, reach));
        if (ls.comp) |*rows| {
            if (st.offload_rt != null) {
                rows.buf = .none;
                rows.sbuf = .none;
                rows.cap = 0;
                rows.goal = 0;
            } else try rows.reserveFor(goal, s);
        }
        if (ls.idx_k) |*rows| try rows.reserveFor(goal, s);
    }
    try ensureFixedOwnersWith(st, c, act, has_dspark, has_verify_slack, s);
    st.reach = reach;
}

pub fn ensureFixedOwners(st: *State, c: *const cfg_mod.Config, act: mlx.mlx_dtype, has_dspark: bool, s: S) !void {
    return ensureFixedOwnersWith(st, c, act, has_dspark, has_dspark, s);
}

fn pointBuffer(rows: usize, width: usize, act: mlx.mlx_dtype, s: S) !A {
    return (try mlx_pages.ringBuffer(&.{ ci(rows), ci(width) }, act, s)).array;
}

pub fn ensureFixedOwnersWith(st: *State, c: *const cfg_mod.Config, act: mlx.mlx_dtype, has_dspark: bool, has_verify_slack: bool, s: S) !void {
    const slack_on = has_dspark or has_verify_slack;
    st.verify_slack = slack_on;
    const owned = mlx.engine.widePhase();
    defer owned.end();
    const vslack = st.verifySlackRows();
    for (st.layers, 0..) |*ls, li| {
        const r = c.ratios[li];
        if (c.isKvSource(li) and r > 1) {
            if (ls.pend_kv_buf == null) ls.pend_kv_buf = (try mlx_pages.ringBuffer(&.{ ci(r - 1), ci(c.head_dim) }, .float32, s)).array;
            if (ls.pend_gate_buf == null) ls.pend_gate_buf = (try mlx_pages.ringBuffer(&.{ ci(r - 1), ci(c.head_dim) }, .float32, s)).array;
            if (slack_on) {
                if (st.verify_pend_kv[li] == null) st.verify_pend_kv[li] = (try mlx_pages.ringBuffer(&.{ ci(r - 1 + vslack), ci(c.head_dim) }, .float32, s)).array;
                if (st.verify_pend_gate[li] == null) st.verify_pend_gate[li] = (try mlx_pages.ringBuffer(&.{ ci(r - 1 + vslack), ci(c.head_dim) }, .float32, s)).array;
            }
        }
    }
    if (has_dspark and st.verify_mh == null) {
        st.verify_mh = (try mlx_pages.ringBuffer(&.{ ci(vslack), ci(c.dspark.n_targets * c.dim) }, act, s)).array;
    }
    const slack: usize = if (slack_on) vslack else 0;
    const win_cap = c.window + slack;
    if (st.spec_undo.win.cap != win_cap) {
        if (st.spec_undo.win.cap > 0) st.spec_undo.win.deinit();
        st.spec_undo.win = try Ring.init(win_cap, c.head_dim, act, s);
    }
    const extra_win_cap: usize = if (st.extra_rings.len > 0 and st.extra_rings[0].win.cap != win_cap) st.extra_rings[0].win.cap else 0;
    if (st.spec_undo.win_extra.cap != extra_win_cap) {
        if (st.spec_undo.win_extra.cap > 0) st.spec_undo.win_extra.deinit();
        st.spec_undo.win_extra = if (extra_win_cap > 0)
            try Ring.init(extra_win_cap, c.head_dim, act, s)
        else
            .{ .buf = .none, .cap = 0, .width = 0, .dt = act };
    }
    var max_r: usize = 1;
    for (0..c.layers) |li| if (c.isKvSource(li)) {
        max_r = @max(max_r, c.ratios[li]);
    };
    st.spec_undo.max_ratio = max_r;
    if (max_r > 1) {
        if (st.spec_undo.pend_kv_buf == null) st.spec_undo.pend_kv_buf = (try mlx_pages.ringBuffer(&.{ ci(max_r - 1), ci(c.head_dim) }, .float32, s)).array;
        if (st.spec_undo.pend_gate_buf == null) st.spec_undo.pend_gate_buf = (try mlx_pages.ringBuffer(&.{ ci(max_r - 1), ci(c.head_dim) }, .float32, s)).array;
        if (slack_on) {
            if (st.spec_undo.verify_kv_buf == null) st.spec_undo.verify_kv_buf = (try mlx_pages.ringBuffer(&.{ ci(max_r - 1 + vslack), ci(c.head_dim) }, .float32, s)).array;
            if (st.spec_undo.verify_gate_buf == null) st.spec_undo.verify_gate_buf = (try mlx_pages.ringBuffer(&.{ ci(max_r - 1 + vslack), ci(c.head_dim) }, .float32, s)).array;
        }
    }
    if (slack_on) try st.ensureVerifyRings(st.extra_rings, s);
    if (st.points == null) {
        const pts = try st.gpa.create(Points);
        pts.* = .{ .cap = point_slots, .gpa = st.gpa };
        st.points = pts;
    }
    const points = st.points.?;
    for (points.slots[0..points.cap]) |*slot| {
        for (0..c.layers) |li| {
            try retention.fillOwner(&slot.layers[li][0], pointBuffer, .{ c.window + slack, c.head_dim, act, s });
            const r = c.ratios[li];
            if (c.isKvSource(li) and r > 1) {
                for (slot.layers[li][1..]) |*owner| try retention.fillOwner(owner, pointBuffer, .{ r - 1, c.head_dim, .float32, s });
            }
        }
        for (slot.ds[0..st.ds.len]) |*owner| try retention.fillOwner(owner, pointBuffer, .{ c.window, c.head_dim, act, s });
    }
    if (st.extra_rings.len > 0) if (st.points) |pts| {
        const pa = pts.gpa orelse st.gpa;
        pts.gpa = pa;
        for (pts.slots[0..pts.cap]) |*slot| {
            if (slot.extra_rings.len != st.extra_rings.len) {
                slot.deinitExtra(pa);
                const extra = try pa.alloc([3]?A, st.extra_rings.len);
                @memset(extra, .{ null, null, null });
                slot.extra_rings = extra;
            }
            for (st.extra_rings, 0..) |*ls, ei| {
                try retention.fillOwner(&slot.extra_rings[ei][0], pointBuffer, .{ ls.win.cap, ls.win.width, ls.win.dt, s });
            }
        }
    };
}

/// Copies the small state (`win`, `pend_kv`, `pend_gate`, `ds`, and `extra_rings` when present) of `st` into an
/// unused `Points` slot on `st` and returns refcounted handles in `out` (`slotCountWithExtra` slots, `nil_slot`-initialized).
pub fn captureFixedSlot(st: *State, c: *const cfg_mod.Config, s: S, out: []Slot) !void {
    const base = 2 * c.layers + st.ds.len;
    if (out.len < base + st.extra_rings.len) return error.Dsv41CheckpointMismatch;
    const pts = st.points orelse return error.Dsv41NoPointSlots;
    const slot_idx = try pts.allocSlot(c.layers, st.ds.len);
    const slot = &pts.slots[slot_idx];
    if (st.extra_rings.len > 0 and slot.extra_rings.len != st.extra_rings.len) return error.Dsv41CheckpointMismatch;
    errdefer for (out) |*sl| for (sl) |*x| {
        if (x.ctx != null) _ = mlx.mlx_array_free(x.*);
        x.* = none;
    };
    for (st.layers, 0..) |*ls, li| {
        const dst_a = &out[2 * li];
        try writeFixed(&slot.layers[li][0], ls.win.buf.array, &.{ ci(ls.win.cap), ci(ls.win.width) }, s);
        try shareInto(&dst_a[0], slot.layers[li][0].?);
        const r = c.ratios[li];
        if (c.isKvSource(li) and r > 1) {
            const pend_n = rowsOf(ls.pend_kv);
            if (pend_n > 0) {
                try writeFixed(&slot.layers[li][1], ls.pend_kv, &.{ ci(r - 1), ci(c.head_dim) }, s);
                dst_a[1] = try headRows(slot.layers[li][1].?, pend_n, s);
            }
            const gate_n = rowsOf(ls.pend_gate);
            if (gate_n > 0) {
                try writeFixed(&slot.layers[li][2], ls.pend_gate, &.{ ci(r - 1), ci(c.head_dim) }, s);
                dst_a[2] = try headRows(slot.layers[li][2].?, gate_n, s);
            }
        }
    }
    for (st.ds, 0..) |*ring, si| {
        try writeFixed(&slot.ds[si], ring.buf.array, &.{ ci(ring.cap), ci(ring.width) }, s);
        try shareInto(&out[2 * c.layers + si][0], slot.ds[si].?);
    }
    for (st.extra_rings, 0..) |*ls, ei| {
        try writeFixed(&slot.extra_rings[ei][0], ls.win.buf.array, &.{ ci(ls.win.cap), ci(ls.win.width) }, s);
        try shareInto(&out[base + ei][0], slot.extra_rings[ei][0].?);
    }
}

/// Copies `slots` (an SSM checkpoint's small arrays `[win, pend_kv, pend_gate, ds, extra_rings]`) into an unused
/// `Points` slot on `st`, returning refcounted views into that slot in `out` so the source arrays can be released immediately.
pub fn copyCheckpointIntoFixedSlot(st: *State, c: *const cfg_mod.Config, src_slots: []const Slot, s: S, out: []Slot) !void {
    const base = 2 * c.layers + st.ds.len;
    if (src_slots.len < base + st.extra_rings.len or out.len < base + st.extra_rings.len) return error.Dsv41CheckpointMismatch;
    const pts = st.points orelse return error.Dsv41NoPointSlots;
    const slot_idx = try pts.allocSlot(c.layers, st.ds.len);
    const slot = &pts.slots[slot_idx];
    if (st.extra_rings.len > 0 and slot.extra_rings.len != st.extra_rings.len) return error.Dsv41CheckpointMismatch;
    errdefer for (out) |*sl| for (sl) |*x| {
        if (x.ctx != null) _ = mlx.mlx_array_free(x.*);
        x.* = none;
    };
    for (0..c.layers) |li| {
        const src_a = src_slots[2 * li];
        const dst_a = &out[2 * li];
        if (!present(src_a[0])) return error.Dsv41CheckpointMismatch;
        const w = st.layers[li].win.cap;
        if (dim(src_a[0], 0) != w) return error.Dsv41CheckpointMismatch;
        try writeFixed(&slot.layers[li][0], src_a[0], &.{ ci(w), ci(c.head_dim) }, s);
        try shareInto(&dst_a[0], slot.layers[li][0].?);
        const r = c.ratios[li];
        if (c.isKvSource(li) and r > 1) {
            const pend_n = if (present(src_a[1])) rowsOf(src_a[1]) else 0;
            if (pend_n > 0) {
                try writeFixed(&slot.layers[li][1], src_a[1], &.{ ci(r - 1), ci(c.head_dim) }, s);
                dst_a[1] = try headRows(slot.layers[li][1].?, pend_n, s);
            }
            const gate_n = if (present(src_a[2])) rowsOf(src_a[2]) else 0;
            if (gate_n > 0) {
                try writeFixed(&slot.layers[li][2], src_a[2], &.{ ci(r - 1), ci(c.head_dim) }, s);
                dst_a[2] = try headRows(slot.layers[li][2].?, gate_n, s);
            }
        }
    }
    for (0..st.ds.len) |si| {
        const src_d = src_slots[2 * c.layers + si][0];
        if (!present(src_d)) return error.Dsv41CheckpointMismatch;
        try writeFixed(&slot.ds[si], src_d, &.{ ci(c.window), ci(c.head_dim) }, s);
        try shareInto(&out[2 * c.layers + si][0], slot.ds[si].?);
    }
    for (st.extra_rings, 0..) |*ls, ei| {
        const src_e = src_slots[base + ei][0];
        if (!present(src_e) or dim(src_e, 0) != ls.win.cap) return error.Dsv41CheckpointMismatch;
        try writeFixed(&slot.extra_rings[ei][0], src_e, &.{ ci(ls.win.cap), ci(ls.win.width) }, s);
        try shareInto(&out[base + ei][0], slot.extra_rings[ei][0].?);
    }
}

/// Captures `st.extra_rings` into `out_extra` (`nil_slot`-initialized, length `st.extra_rings.len`).
/// No-op with 0 allocations when `st.extra_rings.len == 0`.
pub fn captureExtraSlots(st: *const State, out_extra: []Slot, share: bool, s: S) !void {
    if (out_extra.len != st.extra_rings.len) return error.Dsv41CheckpointMismatch;
    if (st.extra_rings.len == 0) return;
    errdefer for (out_extra) |*sl| for (sl) |*x| {
        if (x.ctx != null) _ = mlx.mlx_array_free(x.*);
        x.* = none;
    };
    const host = mlx.engine.enter(s);
    defer host.end();
    const copy_small = !share;
    const owned = mlx.engine.widePhase();
    defer owned.end();
    if (!share) {
        const lens = try st.gpa.alloc(usize, 3 * st.extra_rings.len);
        defer st.gpa.free(lens);
        for (st.extra_rings, 0..) |*ls, i| {
            const of = lens[3 * i ..][0..3];
            of[0] = rowBytes(ls.win.buf.array, ls.win.cap);
            of[1] = rowBytes(ls.pend_kv, rowsOf(ls.pend_kv));
            of[2] = rowBytes(ls.pend_gate, rowsOf(ls.pend_gate));
        }
        mlx.engine.room(lens);
    }
    const evals = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(evals);
    for (st.extra_rings, out_extra) |*ls, *sl| {
        if (copy_small) {
            sl[0] = try ownedRows(ls.win.buf.array, ls.win.cap, s);
            sl[1] = try ownedRows(ls.pend_kv, rowsOf(ls.pend_kv), s);
            sl[2] = try ownedRows(ls.pend_gate, rowsOf(ls.pend_gate), s);
        } else {
            try shareInto(&sl[0], ls.win.buf.array);
            try shareInto(&sl[1], ls.pend_kv);
            try shareInto(&sl[2], ls.pend_gate);
        }
        for (sl.*) |x| if (x.ctx != null) try mlx.check(mlx.mlx_vector_array_append_value(evals, x));
    }
    try mlx.check(mlx.mlx_eval(evals));
}

/// Restores `st.extra_rings` from `src_extra` (length `st.extra_rings.len`). Atomic validation before mutating.
pub fn restoreExtraSlots(st: *State, src_extra: []const Slot, s: S) !void {
    if (src_extra.len != st.extra_rings.len) return error.Dsv41CheckpointMismatch;
    if (st.extra_rings.len == 0) return;
    for (st.extra_rings, src_extra) |*ls, sl| {
        if (!present(sl[0]) or dim(sl[0], 0) != ls.win.cap or dim(sl[0], 1) != ls.win.width) return error.Dsv41CheckpointMismatch;
    }
    for (st.extra_rings, src_extra) |*ls, sl| {
        try ls.win.writeAll(sl[0], s);
        ls.win.dt = mlx.mlx_array_dtype(sl[0]);
        if (ls.pend_kv.ctx != null) _ = mlx.mlx_array_free(ls.pend_kv);
        if (ls.pend_gate.ctx != null) _ = mlx.mlx_array_free(ls.pend_gate);
        ls.pend_kv = none;
        ls.pend_gate = none;
        if (present(sl[1])) try shareInto(&ls.pend_kv, sl[1]);
        if (present(sl[2])) try shareInto(&ls.pend_gate, sl[2]);
    }
}

/// Rolls back `st.extra_rings` to `src_extra` (a live restore point's extra window rings).
pub fn rollbackExtraSlots(st: *State, src_extra: []const Slot, s: S) !void {
    return restoreExtraSlots(st, src_extra, s);
}

/// Empties `st` in place for `restoreBegin`: keeps all ring/row/point/fixed allocations so a subsequent
/// `DiskTier.beginPoint` writes into `st`'s own buffers with zero pool asks.
pub fn emptyForRestore(st: *State, c: *const cfg_mod.Config, act: mlx.mlx_dtype, has_dspark: bool, pos: usize, s: S) !void {
    return emptyForRestoreWith(st, c, act, has_dspark, has_dspark, pos, s);
}

pub fn emptyForRestoreWith(st: *State, c: *const cfg_mod.Config, act: mlx.mlx_dtype, has_dspark: bool, has_verify_slack: bool, pos: usize, s: S) !void {
    st.reset();
    if (st.offload_rt != null) {
        for (st.layers) |*ls| if (ls.comp) |*r| {
            r.buf = .none;
            r.sbuf = .none;
            r.cap = 0;
            r.goal = 0;
            r.used = 0;
        };
    }
    const need_reach = @max(pos, st.reach);
    try reserveStateWith(st, c, act, has_dspark, has_verify_slack, need_reach, s);
    // Replace any shared live rings so hostWritable writes into sole buffers.
    const owned = mlx.engine.widePhase();
    defer owned.end();
    for (st.layers) |*ls| {
        if (!try mlx.engine.sole(ls.win.buf.array)) {
            const fresh = try mlx_pages.ringBuffer(&.{ ci(ls.win.cap), ci(ls.win.width) }, ls.win.dt, s);
            ls.win.deinit();
            ls.win.buf = fresh;
        }
    }
    for (st.extra_rings) |*ls| {
        if (!try mlx.engine.sole(ls.win.buf.array)) {
            const fresh = try mlx_pages.ringBuffer(&.{ ci(ls.win.cap), ci(ls.win.width) }, ls.win.dt, s);
            ls.win.deinit();
            ls.win.buf = fresh;
        }
    }
    for (st.ds) |*ring| {
        if (!try mlx.engine.sole(ring.buf.array)) {
            const fresh = try mlx_pages.ringBuffer(&.{ ci(ring.cap), ci(ring.width) }, ring.dt, s);
            ring.deinit();
            ring.buf = fresh;
        }
    }
}

/// Target slice inside `st` for `DiskTier.beginPoint` at snapshot layer `snap_li`, `field` (`0` conv / `1` ssm),
/// starting at `row`, with element `dtype` and `shape`. Zero pool asks.
pub fn restoreDest(st: *State, c: *const cfg_mod.Config, snap_li: usize, field: u1, row: usize, dtype: mlx.mlx_dtype, shape: []const c_int) ![]u8 {
    const base_slots = 2 * c.layers + st.ds.len;
    if (shape.len != 2 or shape[0] < 0 or shape[1] < 0 or snap_li >= 2 * (base_slots + st.extra_rings.len)) return error.Dsv41CheckpointMismatch;
    const slot_idx = snap_li / 2;
    const half = snap_li % 2;
    const k = 2 * half + @as(usize, field);
    var block: ?A = null;
    var whole = false;
    var exact_rows = false;
    if (slot_idx < 2 * c.layers) {
        const li = slot_idx / 2;
        const ls = &st.layers[li];
        if (slot_idx % 2 == 0) {
            whole = true;
            switch (k) {
                0 => {
                    block = ls.win.buf.array;
                    exact_rows = true;
                },
                1 => block = ls.pend_kv_buf,
                2 => block = ls.pend_gate_buf,
                else => return error.Dsv41CheckpointMismatch,
            }
        } else {
            switch (k) {
                0 => block = if (ls.comp) |r| r.buf.array else null,
                1 => block = if (ls.comp) |r| r.sbuf.array else null,
                2 => block = if (ls.idx_k) |r| r.buf.array else null,
                3 => block = if (ls.idx_k) |r| r.sbuf.array else null,
                else => unreachable,
            }
        }
    } else if (slot_idx < base_slots) {
        const si = slot_idx - 2 * c.layers;
        if (k != 0) return error.Dsv41CheckpointMismatch;
        whole = true;
        exact_rows = true;
        block = st.ds[si].buf.array;
    } else {
        const ei = slot_idx - base_slots;
        const ls = &st.extra_rings[ei];
        whole = true;
        switch (k) {
            0 => {
                block = ls.win.buf.array;
                exact_rows = true;
            },
            1 => block = ls.pend_kv_buf,
            2 => block = ls.pend_gate_buf,
            else => return error.Dsv41CheckpointMismatch,
        }
    }
    const b = block orelse return error.Dsv41CheckpointMismatch;
    if (b.ctx == null) return error.Dsv41CheckpointMismatch;
    const bs = mlx.getShape(b);
    const n: usize = @intCast(shape[0]);
    if (mlx.mlx_array_dtype(b) != dtype or bs.len != 2 or bs[0] < 0 or bs[1] != shape[1]) return error.Dsv41CheckpointMismatch;
    const rows_cap: usize = @intCast(bs[0]);
    const end = std.math.add(usize, row, n) catch return error.Dsv41CheckpointMismatch;
    if ((whole and row != 0) or (exact_rows and n != rows_cap) or end > rows_cap) return error.Dsv41CheckpointMismatch;
    if (n == 0) return &.{};
    if (rows_cap == 0) return error.Dsv41CheckpointMismatch;
    const bytes = try mlx.engine.hostWritable(b);
    const row_bytes = bytes.len / rows_cap;
    return bytes[row * row_bytes ..][0 .. n * row_bytes];
}

/// Validates every tensor field written by `DiskTier.beginPoint` and advances `st.n = pos`, populating `st.hist`
/// and setting open pooling group views (`pend_kv`/`pend_gate`) + row store `.used` counts.
pub fn restoreEnd(st: *State, c: *const cfg_mod.Config, has_hash: bool, compress_id_ctx: anytype, comptime compressFn: fn (@TypeOf(compress_id_ctx), u32) u32, pos: usize, ids: []const u32, counts: []const [2]usize, s: S) !void {
    const base_slots = 2 * c.layers + st.ds.len;
    const n_slots = base_slots + st.extra_rings.len;
    if (ids.len < pos or counts.len != 2 * n_slots) return error.Dsv41CheckpointMismatch;
    // Validate every layer, stage, and extra ring count before mutating any state so a mismatch leaves `st` untouched.
    for (st.layers, 0..) |*ls, li| {
        const a0 = counts[4 * li];
        const a1 = counts[4 * li + 1];
        const r = c.ratios[li];
        const open_want: usize = if (ls.comp != null and r > 1) pos % r else 0;
        if (a0[0] != ls.win.cap or a0[1] != open_want or a1[0] != open_want or a1[1] != 0) return error.Dsv41CheckpointMismatch;
        if (open_want > 0 and (ls.pend_kv_buf == null or ls.pend_gate_buf == null)) return error.Dsv41CheckpointMismatch;
        const b0 = counts[4 * li + 2];
        const b1 = counts[4 * li + 3];
        const want_rows = if (r > 0) pos / r else 0;
        if (ls.comp) |rows| {
            // Offloaded: the comp rows live in the .kvp sidecar, not c*.safetensors/g*.safetensors,
            // so both count fields stay zero (installDisk restores the sidecar right after restoreEnd).
            if (st.offload_rt != null) {
                if (b0[0] != 0 or b0[1] != 0) return error.Dsv41CheckpointMismatch;
            } else {
                const want_s = if (rows.pack != null) want_rows else 0;
                if (b0[0] != want_rows or b0[1] != want_s or want_rows > rows.cap) return error.Dsv41CheckpointMismatch;
            }
        } else if (b0[0] != 0 or b0[1] != 0) return error.Dsv41CheckpointMismatch;
        if (ls.idx_k) |rows| {
            const want_s = if (rows.pack != null) want_rows else 0;
            if (b1[0] != want_rows or b1[1] != want_s or want_rows > rows.cap) return error.Dsv41CheckpointMismatch;
        } else if (b1[0] != 0 or b1[1] != 0) return error.Dsv41CheckpointMismatch;
    }
    for (st.ds, 0..) |*ring, si| {
        const d0 = counts[2 * (2 * c.layers + si)];
        const d1 = counts[2 * (2 * c.layers + si) + 1];
        if (d0[0] != ring.cap or d0[1] != 0 or d1[0] != 0 or d1[1] != 0) return error.Dsv41CheckpointMismatch;
    }
    for (st.extra_rings, 0..) |*ls, ei| {
        const e0 = counts[2 * (base_slots + ei)];
        const e1 = counts[2 * (base_slots + ei) + 1];
        if (e0[0] != ls.win.cap or e0[1] != 0 or e1[0] != 0 or e1[1] != 0) return error.Dsv41CheckpointMismatch;
    }
    if (has_hash) try st.hist.ensureTotalCapacity(st.gpa, pos);
    var pend_kv: [cfg_mod.max_layers]A = @splat(none);
    var pend_gate: [cfg_mod.max_layers]A = @splat(none);
    errdefer {
        for (pend_kv[0..st.layers.len]) |a| if (a.ctx != null) {
            _ = mlx.mlx_array_free(a);
        };
        for (pend_gate[0..st.layers.len]) |a| if (a.ctx != null) {
            _ = mlx.mlx_array_free(a);
        };
    }
    for (st.layers, 0..) |*ls, li| {
        const r = c.ratios[li];
        const open_want: usize = if (ls.comp != null and r > 1) pos % r else 0;
        if (open_want > 0) {
            pend_kv[li] = try headRows(ls.pend_kv_buf.?, open_want, s);
            pend_gate[li] = try headRows(ls.pend_gate_buf.?, open_want, s);
        }
    }
    // Offload rewind first (per layer, before any `rows.used` moves): a failure here leaves every
    // layer's store counts untouched, so the errdefer reset in the caller stays clean. No-op when
    // `st` is not offload-backed or the restore grows/keeps rows (snapshot restores rewrite via
    // `writeRowsHost` before this point).
    for (st.layers, 0..) |*ls, li| {
        const r = c.ratios[li];
        const want_rows = if (r > 0) pos / r else 0;
        if (ls.comp) |rows| try st.rollbackOffloadComp(c, li, rows.used, want_rows);
    }
    for (st.layers, 0..) |*ls, li| {
        const r = c.ratios[li];
        const want_rows = if (r > 0) pos / r else 0;
        if (ls.pend_kv.ctx != null) _ = mlx.mlx_array_free(ls.pend_kv);
        if (ls.pend_gate.ctx != null) _ = mlx.mlx_array_free(ls.pend_gate);
        ls.pend_kv = pend_kv[li];
        ls.pend_gate = pend_gate[li];
        if (ls.comp) |*rows| rows.used = want_rows;
        if (ls.idx_k) |*rows| rows.used = want_rows;
    }
    st.hist.clearRetainingCapacity();
    if (has_hash) {
        for (ids[0..pos]) |t| st.hist.appendAssumeCapacity(compressFn(compress_id_ctx, t));
    }
    st.n = pos;
}

fn optBytes(buf: ?A) u64 {
    return if (buf) |a| arrayBytes(a) else 0;
}

/// Fixed owners for one speculative unresolved MoE layer (`Unresolved`) across all narrow widths.
pub const UnresFixed = struct {
    h: ?A = null,
    idx: ?A = null,
    wts: ?A = null,
    x1: ?A = null,
    post: ?A = null,
    comb: ?A = null,
    pre: ?A = null,
    pred: ?A = null,
    kept_down: ?A = null,
    kept_shared: ?A = null,
    kept_shared_f32: ?A = null,

    pub fn deinit(self: *UnresFixed) void {
        inline for (.{ "h", "idx", "wts", "x1", "post", "comb", "pre", "pred", "kept_down", "kept_shared", "kept_shared_f32" }) |f| {
            fixed_ring.freeOne(&@field(self, f));
        }
    }

    pub fn bytes(self: *const UnresFixed) u64 {
        var total: u64 = 0;
        inline for (.{ "h", "idx", "wts", "x1", "post", "comb", "pre", "pred", "kept_down", "kept_shared", "kept_shared_f32" }) |f| {
            total += optBytes(@field(self, f));
        }
        return total;
    }
};

/// Fixed Cooler owners for every cross-layer narrow tensor (`Pass.x`, `Pass.cpre`, `Pass.targets`,
/// `Pass.engram_rows`, `Unresolved`, and `Shared.{topk,uids,urows,cand}`) so narrow frames export zero arena
/// allocations across layers (`docs/bill_redesign.md`).
pub const PassFixed = struct {
    x: [2]?A = .{ null, null },
    cpre: [2]?A = .{ null, null },
    targets: [cfg_mod.max_targets]?A = @splat(null),
    engram_rows: [cfg_mod.max_engram]?A = @splat(null),
    unres: [2]UnresFixed = .{ .{}, .{} },
    topk: [max_joined_slots]?A = @splat(null),
    uids: [max_joined_slots]?A = @splat(null),
    urows: [max_joined_slots]?A = @splat(null),
    cand_i32: [max_joined_slots]?A = @splat(null),
    cand_bool: [max_joined_slots]?A = @splat(null),
    /// Loop-active (`loop_extra_layers > 0`) fixed owners for anchor stream, CD reference, and anchor selection.
    anchor_x: ?A = null,
    anchor_pre: ?A = null,
    cd_ref: ?A = null,
    sel_topk: [max_joined_slots]?A = @splat(null),
    sel_cand_i32: [max_joined_slots]?A = @splat(null),
    sel_cand_bool: [max_joined_slots]?A = @splat(null),
    x_cap: c_int = 0,
    cpre_cap: c_int = 0,
    target_cap: c_int = 0,
    engram_cap: c_int = 0,
    unres_h_cap: c_int = 0,
    unres_idx_cap: c_int = 0,
    unres_wts_cap: c_int = 0,
    unres_x1_cap: c_int = 0,
    unres_post_cap: c_int = 0,
    unres_comb_cap: c_int = 0,
    unres_pre_cap: c_int = 0,
    unres_pred_cap: c_int = 0,
    unres_kept_down_cap: c_int = 0,
    unres_kept_shared_cap: c_int = 0,
    unres_kept_shared_f32_cap: c_int = 0,
    topk_cap: c_int = 0,
    urows_cap: [max_joined_slots]c_int = @splat(0),
    cand_i32_cap: c_int = 0,
    cand_bool_cap: c_int = 0,
    slot_cap: usize = 0,

    /// Row capacity allocated per active joined slot in `PassFixed.urows`: every live slot (`0..joinedSlotsCap()`)
    /// gets `slot_row_cap` rows so multi-row grouped verify keeps `cache_unpacked` enabled across all slots,
    /// matching `topk`, `uids`, and `cand_*`.
    pub fn urowsSlotRows() usize {
        return slot_row_cap;
    }

    /// Element capacity of one `PassFixed.urows[slot]` buffer (`0` when `c.index_topk == 0`).
    pub fn urowsSlotElems(c: *const cfg_mod.Config) usize {
        if (c.index_topk == 0 or c.head_dim == 0) return 0;
        return urowsSlotRows() *| @as(usize, c.index_topk) *| @as(usize, c.head_dim);
    }

    /// Whether `PassFixed` can cache `rows` rows of unpacked compressed-KV (`urows` + `uids`) for `slot`
    /// without overflowing `urows_cap[slot]` or `topk_cap`.
    pub fn canCacheUnpacked(self: *const PassFixed, c: *const cfg_mod.Config, slot: usize, rows: usize) bool {
        if (rows == 0 or rows > slot_row_cap or slot >= max_joined_slots) return false;
        if (c.index_topk == 0 or c.head_dim == 0) return false;
        if (self.urows[slot] == null or self.uids[slot] == null) return false;
        if (self.urows_cap[slot] <= 0 or self.topk_cap <= 0) return false;
        const need_ids = rows *| @as(usize, c.index_topk);
        const need_rows = need_ids *| @as(usize, c.head_dim);
        return need_ids <= @as(usize, @intCast(self.topk_cap)) and
            need_rows <= @as(usize, @intCast(self.urows_cap[slot]));
    }

    pub fn init(c: *const cfg_mod.Config, act: mlx.mlx_dtype, has_dspark: bool, has_spec: bool, has_engram: bool, engram_cols: usize, serves_rows: bool, reach: usize, s: S) !PassFixed {
        return initWithSlots(c, act, has_dspark, has_spec, has_engram, engram_cols, if (serves_rows) joinedSlotsCap() else 1, reach, s);
    }

    pub fn initWithSlots(c: *const cfg_mod.Config, act: mlx.mlx_dtype, has_dspark: bool, has_spec: bool, has_engram: bool, engram_cols: usize, slot_cap: usize, reach: usize, s: S) !PassFixed {
        const owned = mlx.engine.widePhase();
        defer owned.end();
        var self: PassFixed = .{};
        errdefer self.deinit();

        const ncap = narrowCap();
        self.x_cap = ci(ncap * c.hc_mult * c.dim);
        self.cpre_cap = ci(ncap * c.hc_mult);
        try fixed_ring.ensureSlice(&self.x, self.x_cap, act, s);
        try fixed_ring.ensureSlice(&self.cpre, self.cpre_cap, .float32, s);

        if (has_dspark) {
            self.target_cap = ci(ncap * c.dim);
            try fixed_ring.ensureSlice(self.targets[0..c.dspark.n_targets], self.target_cap, act, s);
        }
        if (has_engram and engram_cols > 0) {
            self.engram_cap = ci(ncap * engram_cols * c.engram.head_dim);
            try fixed_ring.ensureSlice(self.engram_rows[0..c.engram.n], self.engram_cap, act, s);
        }
        if (has_spec) {
            self.unres_h_cap = ci(spec_cap * c.dim);
            self.unres_idx_cap = ci(spec_cap * c.top_k);
            self.unres_wts_cap = ci(spec_cap * c.top_k);
            self.unres_x1_cap = ci(spec_cap * c.hc_mult * c.dim);
            self.unres_post_cap = ci(spec_cap * c.hc_mult);
            self.unres_comb_cap = ci(spec_cap * c.hc_mult * c.hc_mult);
            self.unres_pre_cap = ci(spec_cap * c.hc_mult);
            self.unres_pred_cap = ci(spec_cap * c.experts);
            self.unres_kept_down_cap = ci(spec_cap * c.top_k * c.dim);
            self.unres_kept_shared_cap = ci(spec_cap * c.dim);
            const linear_rows = @min(spec_cap, @as(usize, @intCast(@max(exl3.project_rows.ROWS_NAX_BF16_MAX, exl3.project_rows.ROWS_SMAT_MAX))));
            const shared_nsplit: usize = @intCast(exl3.rate_groups.sharedDownNsplit(ci(c.moe_inter)));
            self.unres_kept_shared_f32_cap = ci(linear_rows * shared_nsplit * c.dim);
            for (&self.unres) |*u| {
                try fixed_ring.ensureCap(&u.h, self.unres_h_cap, act, s);
                try fixed_ring.ensureCap(&u.idx, self.unres_idx_cap, .int32, s);
                try fixed_ring.ensureCap(&u.wts, self.unres_wts_cap, .float32, s);
                try fixed_ring.ensureCap(&u.x1, self.unres_x1_cap, act, s);
                try fixed_ring.ensureCap(&u.post, self.unres_post_cap, .float32, s);
                try fixed_ring.ensureCap(&u.comb, self.unres_comb_cap, .float32, s);
                try fixed_ring.ensureCap(&u.pre, self.unres_pre_cap, .float32, s);
                try fixed_ring.ensureCap(&u.pred, self.unres_pred_cap, .float32, s);
                if (c.expert_dec != null) {
                    try fixed_ring.ensureCap(&u.kept_down, self.unres_kept_down_cap, .float16, s);
                    try fixed_ring.ensureCap(&u.kept_shared, self.unres_kept_shared_cap, .float16, s);
                    if (exl3.kernels.gemmNaxOn() or spec_cap > @as(usize, @intCast(exl3.project_rows.PROJECT_ROWS_MAX))) {
                        try fixed_ring.ensureCap(&u.kept_shared_f32, self.unres_kept_shared_f32_cap, .float32, s);
                    }
                }
            }
        }

        const n_slots: usize = std.math.clamp(slot_cap, 1, joinedSlotsCap());
        self.slot_cap = n_slots;
        if (c.index_topk > 0) {
            self.topk_cap = ci(slot_row_cap * c.index_topk);
            const ur_cap = ci(urowsSlotElems(c));
            for (0..n_slots) |slot| {
                self.urows_cap[slot] = ur_cap;
                try fixed_ring.ensureCap(&self.topk[slot], self.topk_cap, .int32, s);
                try fixed_ring.ensureCap(&self.uids[slot], self.topk_cap, .int32, s);
                try fixed_ring.ensureCap(&self.urows[slot], ur_cap, act, s);
            }
        }
        if (c.cand_source >= 0 and c.cand_blocks > 0 and c.cand_block_size > 0) {
            self.cand_i32_cap = ci(slot_row_cap * c.cand_blocks);
            const cs: usize = @intCast(c.cand_source);
            const r_cs = @max(@as(usize, c.ratios[cs]), 1);
            const max_cand_blocks = @max((reach / r_cs + c.cand_block_size - 1) / c.cand_block_size, 1);
            self.cand_bool_cap = ci(slot_row_cap * max_cand_blocks);
            try fixed_ring.ensureSlice(self.cand_i32[0..n_slots], self.cand_i32_cap, .int32, s);
            try fixed_ring.ensureSlice(self.cand_bool[0..n_slots], self.cand_bool_cap, .bool_, s);
        }
        if (c.loopExtraLayers() > 0) {
            try fixed_ring.ensureCap(&self.anchor_x, self.x_cap, act, s);
            try fixed_ring.ensureCap(&self.anchor_pre, self.cpre_cap, .float32, s);
            try fixed_ring.ensureCap(&self.cd_ref, self.x_cap, act, s);
            if (self.topk_cap > 0) try fixed_ring.ensureSlice(self.sel_topk[0..n_slots], self.topk_cap, .int32, s);
            if (self.cand_i32_cap > 0) try fixed_ring.ensureSlice(self.sel_cand_i32[0..n_slots], self.cand_i32_cap, .int32, s);
            if (self.cand_bool_cap > 0) try fixed_ring.ensureSlice(self.sel_cand_bool[0..n_slots], self.cand_bool_cap, .bool_, s);
        }
        return self;
    }

    pub fn deinit(self: *PassFixed) void {
        fixed_ring.freeSlice(&self.x);
        fixed_ring.freeSlice(&self.cpre);
        fixed_ring.freeSlice(&self.targets);
        fixed_ring.freeSlice(&self.engram_rows);
        for (&self.unres) |*u| u.deinit();
        fixed_ring.freeSlice(&self.topk);
        fixed_ring.freeSlice(&self.uids);
        fixed_ring.freeSlice(&self.urows);
        fixed_ring.freeSlice(&self.cand_i32);
        fixed_ring.freeSlice(&self.cand_bool);
        fixed_ring.freeOne(&self.anchor_x);
        fixed_ring.freeOne(&self.anchor_pre);
        fixed_ring.freeOne(&self.cd_ref);
        fixed_ring.freeSlice(&self.sel_topk);
        fixed_ring.freeSlice(&self.sel_cand_i32);
        fixed_ring.freeSlice(&self.sel_cand_bool);
        self.urows_cap = @splat(0);
        self.slot_cap = 0;
    }

    pub fn bytes(self: *const PassFixed) u64 {
        var total: u64 = 0;
        for (self.x) |b| total += optBytes(b);
        for (self.cpre) |b| total += optBytes(b);
        for (self.targets) |b| total += optBytes(b);
        for (self.engram_rows) |b| total += optBytes(b);
        for (self.unres) |*u| total += u.bytes();
        for (self.topk) |b| total += optBytes(b);
        for (self.uids) |b| total += optBytes(b);
        for (self.urows) |b| total += optBytes(b);
        for (self.cand_i32) |b| total += optBytes(b);
        for (self.cand_bool) |b| total += optBytes(b);
        total += optBytes(self.anchor_x);
        total += optBytes(self.anchor_pre);
        total += optBytes(self.cd_ref);
        for (self.sel_topk) |b| total += optBytes(b);
        for (self.sel_cand_i32) |b| total += optBytes(b);
        for (self.sel_cand_bool) |b| total += optBytes(b);
        return total;
    }
};

// ── Tests ──

const testing = std.testing;

test "dsv41 store: rowBytes handles 0-row arrays and Ring.read handles windows wider than 512 and invalid ranges" {
    try mlx.requireGpu();
    const s = mlx.engine.stream();
    const wide = mlx.engine.widePhase();
    defer wide.end();

    // 0-row array must not divide by zero in rowBytes.
    var empty = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(empty);
    try mlx.check(mlx.mlx_zeros(&empty, &[_]c_int{ 0, 4 }, 2, .float32, s));
    try testing.expectEqual(@as(usize, 0), rowBytes(empty, 1));

    // Ring wider than 512 (e.g. window 512 + ring_slack) must read all rows without OOB on stack idx[512].
    const cap: usize = 520;
    var ring = try Ring.init(cap, 2, .float32, s);
    defer ring.deinit();

    var data: [cap * 2]f32 = undefined;
    for (0..cap) |r| {
        data[2 * r] = @floatFromInt(r);
        data[2 * r + 1] = @floatFromInt(r + 1000);
    }
    const src = blk: {
        const host = mlx.engine.enter(s);
        defer host.end();
        break :blk try mlx.newData(&data, &[_]c_int{ @intCast(cap), 2 }, .float32);
    };
    defer _ = mlx.mlx_array_free(src);
    try ring.write(src, 13, s);

    var sc = Scope.plain(testing.allocator, s);
    defer sc.deinit();
    const out = try ring.read(&sc, 13, 13 + cap);
    const cont = try sc.contiguous(out);
    try mlx.check(mlx.mlx_array_eval(cont));
    const got = (mlx.mlx_array_data_float32(cont) orelse return error.HostRead)[0 .. cap * 2];
    try testing.expectEqualSlices(f32, &data, got);

    try expectError(error.Dsv41RingBounds, ring.read(&sc, 20, 10));
    try expectError(error.Dsv41RingBounds, ring.read(&sc, 0, cap + 1));
}

test "dsv41 store: restoreDest rejects null-ctx sbuf, negative shapes, and overflowing rows, and restoreEnd is atomic on mismatch" {
    try mlx.requireGpu();
    const s = mlx.engine.stream();
    const wide = mlx.engine.widePhase();
    defer wide.end();

    var c: cfg_mod.Config = .{
        .layers = 2,
        .window = 4,
        .head_dim = 4,
        .kv_sources = 0b11,
        .index_sources = 0,
    };
    c.ratios[0] = 4;
    c.ratios[1] = 4;

    const layers = try testing.allocator.alloc(LState, 2);
    for (layers) |*ls| {
        ls.* = .{
            .win = try Ring.init(c.window, c.head_dim, .float32, s),
            .comp = .{ .width = c.head_dim, .dtype = .float32, .pack = null },
            .idx_k = null,
        };
    }
    var st: State = .{ .gpa = testing.allocator, .layers = layers };
    defer st.deinit();
    try reserveState(&st, &c, .float32, false, 8, s);

    // Layer 0 comp has pack == null so sbuf.array.ctx == null; restoreDest must return mismatch, not crash.
    try expectError(error.Dsv41CheckpointMismatch, restoreDest(&st, &c, 2, 1, 0, .uint8, &.{ 1, 4 }));
    // Negative shape dims and overflowing row + n must return mismatch, not panic.
    try expectError(error.Dsv41CheckpointMismatch, restoreDest(&st, &c, 0, 0, 0, .float32, &.{ -1, 4 }));
    try expectError(error.Dsv41CheckpointMismatch, restoreDest(&st, &c, 2, 0, std.math.maxInt(usize) - 1, .float32, &.{ 2, 4 }));

    // Layer 0 counts valid for pos=5 (open_want=1, want_rows=1), layer 1 mismatched -> must leave layer 0 untouched!
    const ids = [_]u32{ 1, 2, 3, 4, 5 };
    const bad_counts = [_][2]usize{
        .{ c.window, 1 }, .{ 1, 0 }, .{ 1, 0 }, .{ 0, 0 }, // layer 0 valid
        .{ c.window, 1 }, .{ 1, 0 }, .{ 99, 0 }, .{ 0, 0 }, // layer 1 comp count mismatch
    };
    const idFn = struct {
        fn f(_: void, t: u32) u32 {
            return t;
        }
    }.f;
    try expectError(error.Dsv41CheckpointMismatch, restoreEnd(&st, &c, true, {}, idFn, 5, &ids, &bad_counts, s));
    try testing.expectEqual(@as(usize, 0), st.n);
    try testing.expectEqual(@as(usize, 0), st.layers[0].comp.?.used);
    try testing.expect(st.layers[0].pend_kv.ctx == null);
    try testing.expect(st.layers[0].pend_gate.ctx == null);
    try testing.expectEqual(@as(usize, 0), st.hist.items.len);
}

test "dsv41 store: writeFixed and storeFixed reject overflowing shapes and handle zero-element tensors, and copyCheckpointIntoFixedSlot rejects missing slots" {
    try mlx.requireGpu();
    const s = mlx.engine.stream();
    const wide = mlx.engine.widePhase();
    defer wide.end();

    var buf: ?A = null;
    defer fixed_ring.freeOne(&buf);

    var big = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(big);
    try mlx.check(mlx.mlx_zeros(&big, &[_]c_int{ 2, 4 }, 2, .float32, s));
    try expectError(error.Dsv41FixedOverflow, writeFixed(&buf, big, &.{ 1, 4 }, s));
    try expectError(error.Dsv41FixedOverflow, storeFixed(&buf, big, 4, s));

    // Zero-element tensor must not crash mlx_reshape on null headRows.
    var empty = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(empty);
    try mlx.check(mlx.mlx_zeros(&empty, &[_]c_int{ 0, 4 }, 2, .float32, s));
    const view = try storeFixed(&buf, empty, 8, s);
    defer _ = mlx.mlx_array_free(view);
    try testing.expectEqualSlices(c_int, &.{ 0, 4 }, mlx.getShape(view));

    // copyCheckpointIntoFixedSlot must reject missing window slot without crashing in writeFixed.
    var c: cfg_mod.Config = .{ .layers = 1, .window = 4, .head_dim = 4 };
    c.ratios[0] = 1;
    const layers = try testing.allocator.alloc(LState, 1);
    layers[0] = .{ .win = try Ring.init(c.window, c.head_dim, .float32, s) };
    var st: State = .{ .gpa = testing.allocator, .layers = layers };
    defer st.deinit();
    try ensureFixedOwners(&st, &c, .float32, false, s);
    var src_slots = [_]Slot{ nil_slot, nil_slot };
    var out_slots = [_]Slot{ nil_slot, nil_slot };
    try expectError(error.Dsv41CheckpointMismatch, copyCheckpointIntoFixedSlot(&st, &c, &src_slots, s, &out_slots));
}

test "dsv41 store: ensureFixedOwners sizes spec_undo.win to window without DSpark and skips pending buffers on non-KV-source layers" {
    try mlx.requireGpu();
    const s = mlx.engine.stream();
    const wide = mlx.engine.widePhase();
    defer wide.end();

    var c: cfg_mod.Config = .{ .layers = 2, .window = 8, .head_dim = 4, .kv_sources = 1 << 0 };
    c.ratios[0] = 2;
    c.ratios[1] = 2; // Layer 1 has r=2 but is NOT a KV source.
    const layers = try testing.allocator.alloc(LState, 2);
    layers[0] = .{ .win = try Ring.init(c.window, c.head_dim, .float32, s) };
    layers[1] = .{ .win = try Ring.init(c.window, c.head_dim, .float32, s) };
    var st: State = .{ .gpa = testing.allocator, .layers = layers };
    defer st.deinit();

    try ensureFixedOwners(&st, &c, .float32, false, s);
    try testing.expectEqual(@as(usize, c.window), st.spec_undo.win.cap);
    try testing.expect(st.layers[0].pend_kv_buf != null);
    try testing.expect(st.layers[0].pend_gate_buf != null);
    try testing.expect(st.layers[1].pend_kv_buf == null);
    try testing.expect(st.layers[1].pend_gate_buf == null);
    try testing.expect(st.points.?.slots[0].layers[0][1] != null);
    try testing.expect(st.points.?.slots[0].layers[1][1] == null);
}

test "dsv41 store: PassFixed decouples 64 joined slots from the live narrow ceiling" {
    try testing.expectEqual(@as(usize, 64), max_joined_slots);
    try testing.expectEqual(@as(usize, 16), simd_joined_slots);
    try testing.expectEqual(@max(@as(usize, 17), @as(usize, @intCast(exl3.policy.NAX_WIDE_JOINED_MAX))), narrow_cap);
    try testing.expectEqual(@as(usize, 17), spec_cap);
    try testing.expectEqual(@as(usize, 17), slot_row_cap);
    try testing.expectEqual(slot_row_cap, PassFixed.urowsSlotRows());
    const pf: PassFixed = .{};
    try testing.expectEqual(@as(usize, 64), pf.topk.len);
    try testing.expectEqual(@as(usize, 64), pf.uids.len);
    try testing.expectEqual(@as(usize, 64), pf.urows.len);
    try testing.expectEqual(@as(usize, 64), pf.cand_i32.len);
    try testing.expectEqual(@as(usize, 64), pf.cand_bool.len);
    try testing.expectEqual(@as(usize, 64), pf.sel_topk.len);
    try testing.expectEqual(@as(usize, 64), pf.urows_cap.len);
    // Live gate: NAX serves the full 64-slot capacity, SIMD stays at the 16-slot ceiling.
    try testing.expect(joinedSlotsCap() == @as(usize, @intCast(exl3.project_rows.NAX_ROWS_MAX)) or
        joinedSlotsCap() == simd_joined_slots);
    const want_narrow: usize = if (exl3.kernels.gemmNaxOn()) @intCast(exl3.policy.NAX_WIDE_JOINED_MAX) else joinedSlotsCap();
    try testing.expectEqual(@max(@as(usize, 17), want_narrow), narrowCap());
    try testing.expect(pf.canCacheUnpacked(&.{
        .index_topk = 512,
        .head_dim = 512,
    }, max_joined_slots, 1) == false);
}

test "dsv41 store: PassFixed.urows enables cache_unpacked on slots 1..63 at rows_slot=2..6 and rejects undersized slots" {
    var c: cfg_mod.Config = .{ .index_topk = 512, .head_dim = 512 };
    const want_elems = slot_row_cap * 512 * 512;
    try testing.expectEqual(want_elems, PassFixed.urowsSlotElems(&c));

    var sentinel: u8 = 0;
    const dummy: A = .{ .ctx = @ptrCast(&sentinel) };
    var pf: PassFixed = .{};
    pf.topk_cap = ci(slot_row_cap * c.index_topk);
    for (0..max_joined_slots) |slot| {
        pf.urows[slot] = dummy;
        pf.uids[slot] = dummy;
        pf.urows_cap[slot] = ci(PassFixed.urowsSlotElems(&c));
    }

    // All active joined slots (including 1..7 during grouped DSpark verify) cache rows_slot = 1..6..slot_row_cap.
    for (0..max_joined_slots) |slot| {
        try testing.expect(!pf.canCacheUnpacked(&c, slot, 0));
        for ([_]usize{ 1, 2, 3, 4, 5, 6, slot_row_cap }) |rows| {
            try testing.expect(pf.canCacheUnpacked(&c, slot, rows));
        }
        try testing.expect(!pf.canCacheUnpacked(&c, slot, slot_row_cap + 1));
    }
    try testing.expect(!pf.canCacheUnpacked(&c, max_joined_slots, 1));

    // Legacy 1-row secondary cap only fits rows_slot == 1 and rejects rows_slot >= 2 without overflowing.
    pf.urows_cap[3] = ci(1 * c.index_topk * c.head_dim);
    try testing.expect(pf.canCacheUnpacked(&c, 3, 1));
    for (2..7) |rows| try testing.expect(!pf.canCacheUnpacked(&c, 3, rows));

    // Missing urows/uids backing disables caching safely (e.g. serves_rows = false on secondary slots).
    pf.urows[2] = null;
    try testing.expect(!pf.canCacheUnpacked(&c, 2, 1));
    try testing.expect(!pf.canCacheUnpacked(&c, 2, 4));

    c.index_topk = 0;
    try testing.expectEqual(@as(usize, 0), PassFixed.urowsSlotElems(&c));
}

test "dsv41 store: PassFixed.init allocates full slot_row_cap urows across all joined slots" {
    try mlx.requireGpu();
    const s = mlx.engine.stream();

    const c: cfg_mod.Config = .{
        .dim = 32,
        .hc_mult = 4,
        .head_dim = 16,
        .index_topk = 8,
    };
    const want_cap = ci(PassFixed.urowsSlotElems(&c));

    var pf_joined = try PassFixed.init(&c, .bfloat16, false, false, false, 0, true, 64, s);
    defer pf_joined.deinit();
    try testing.expectEqual(joinedSlotsCap(), pf_joined.slot_cap);
    for (0..joinedSlotsCap()) |slot| {
        try testing.expect(pf_joined.urows[slot] != null);
        try testing.expect(pf_joined.uids[slot] != null);
        try testing.expectEqual(want_cap, pf_joined.urows_cap[slot]);
        for (2..7) |rows| try testing.expect(pf_joined.canCacheUnpacked(&c, slot, rows));
    }

    var pf_solo = try PassFixed.init(&c, .bfloat16, false, false, false, 0, false, 64, s);
    defer pf_solo.deinit();
    try testing.expectEqual(@as(usize, 1), pf_solo.slot_cap);
    try testing.expect(pf_solo.urows[0] != null);
    try testing.expectEqual(want_cap, pf_solo.urows_cap[0]);
    if (joinedSlotsCap() > 1 and joinedSlotsCap() < max_joined_slots) {
        // Joined owns slots `0..joinedSlotsCap()`; the rest of the 64-slot capacity stays empty (SIMD-safe).
        try testing.expect(pf_joined.urows[joinedSlotsCap() - 1] != null);
        try testing.expect(pf_joined.urows[joinedSlotsCap()] == null);
    }
    for (1..max_joined_slots) |slot| {
        try testing.expect(pf_solo.urows[slot] == null);
        try testing.expectEqual(@as(c_int, 0), pf_solo.urows_cap[slot]);
        try testing.expect(!pf_solo.canCacheUnpacked(&c, slot, 2));
    }

    // Bounded active slot ceiling (`initWithSlots`): allocates only `slot_cap` slots (clamped to `joinedSlotsCap()`)
    // so lower-concurrency loads do not allocate 64 full `urows` buffers needlessly.
    {
        var pf_20 = try PassFixed.initWithSlots(&c, .bfloat16, false, false, false, 0, 20, 64, s);
        errdefer pf_20.deinit();
        const want_n = @min(@as(usize, 20), joinedSlotsCap());
        try testing.expectEqual(want_n, pf_20.slot_cap);
        for (0..want_n) |slot| try testing.expect(pf_20.urows[slot] != null);
        for (want_n..max_joined_slots) |slot| try testing.expect(pf_20.urows[slot] == null);
        pf_20.deinit();
        try testing.expectEqual(@as(usize, 0), pf_20.slot_cap);
        try testing.expectEqual(@as(c_int, 0), pf_20.urows_cap[0]);
    }
    {
        const simd_scope = exl3.device.forceMatrix(false);
        defer simd_scope.end();
        var pf_simd = try PassFixed.initWithSlots(&c, .bfloat16, false, false, false, 0, 24, 64, s);
        defer pf_simd.deinit();
        try testing.expectEqual(simd_joined_slots, pf_simd.slot_cap);
        for (0..simd_joined_slots) |slot| try testing.expect(pf_simd.urows[slot] != null);
        for (simd_joined_slots..max_joined_slots) |slot| try testing.expect(pf_simd.urows[slot] == null);

        // Non-NAX `shared_smat` at `9..16` rows produces `[rows * shared_nsplit, dim]` f32 partials,
        // so `PassFixed` must allocate `kept_shared_f32` when `spec_cap > PROJECT_ROWS_MAX`.
        var c_spec = c;
        c_spec.moe_inter = 2304;
        c_spec.experts = 8;
        c_spec.top_k = 2;
        c_spec.expert_dec = .{ .codebook = .pair1, .window = .w16 };
        var pf_smat = try PassFixed.initWithSlots(&c_spec, .bfloat16, false, true, false, 0, 1, 64, s);
        defer pf_smat.deinit();
        const want_rows = @min(spec_cap, @as(usize, @intCast(@max(exl3.project_rows.ROWS_NAX_BF16_MAX, exl3.project_rows.ROWS_SMAT_MAX))));
        const want_nsplit: usize = @intCast(exl3.rate_groups.sharedDownNsplit(ci(c_spec.moe_inter)));
        try testing.expectEqual(ci(want_rows * want_nsplit * c_spec.dim), pf_smat.unres_kept_shared_f32_cap);
        for (&pf_smat.unres) |*u| {
            try testing.expect(u.kept_shared_f32 != null);
            var src = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(src);
            try mlx.check(mlx.mlx_zeros(&src, &[_]c_int{ ci(16 * want_nsplit), ci(c_spec.dim) }, 2, .float32, s));
            const out = try storeFixed(&u.kept_shared_f32, src, pf_smat.unres_kept_shared_f32_cap, s);
            defer _ = mlx.mlx_array_free(out);
            try testing.expectEqual(16 * want_nsplit, dim(out, 0));
        }
    }
}

fn readRingF32(sc: *Scope, ring: *const Ring, out: []f32) !void {
    const view = try ring.read(sc, 0, ring.cap);
    const cont = try sc.contiguous(view);
    try mlx.check(mlx.mlx_array_eval(cont));
    const got = (mlx.mlx_array_data_float32(cont) orelse return error.HostRead)[0..out.len];
    @memcpy(out, got);
}

fn writeRingConstF32(ring: *Ring, base: f32, s: S) !void {
    var vals: [16]f32 = undefined;
    const total = ring.cap * ring.width;
    for (0..total) |i| vals[i] = base + @as(f32, @floatFromInt(i));
    const src = blk: {
        const host = mlx.engine.enter(s);
        defer host.end();
        break :blk try mlx.newData(vals[0..total].ptr, &[_]c_int{ ci(ring.cap), ci(ring.width) }, .float32);
    };
    defer _ = mlx.mlx_array_free(src);
    try ring.writeAll(src, s);
}

test "dsv41 store: extra_rings init, swapPassRing, Verify rollback, Points snapshot/restore, and zero-alloc when off" {
    try mlx.requireGpu();
    const s = mlx.engine.stream();
    const wide = mlx.engine.widePhase();
    defer wide.end();

    var c: cfg_mod.Config = .{
        .layers = 2,
        .window = 4,
        .head_dim = 4,
        .kv_sources = 0,
        .index_sources = 0,
    };
    c.ratios[0] = 1;
    c.ratios[1] = 1;

    const layers = try testing.allocator.alloc(LState, 2);
    layers[0] = .{ .win = try Ring.init(c.window, c.head_dim, .float32, s) };
    layers[1] = .{ .win = try Ring.init(c.window, c.head_dim, .float32, s) };
    var st: State = .{ .gpa = testing.allocator, .layers = layers };
    defer st.deinit();

    // Loop OFF (extra_layers == 0): zero extra allocations and identical bytes.
    const bytes_before = stateBytes(&st);
    try st.initExtraRings(0, c.window, c.head_dim, .float32, s);
    try testing.expectEqual(@as(usize, 0), st.extra_rings.len);
    try testing.expectEqual(@as(usize, 0), st.restore_extra_counts.len);
    try testing.expectEqual(bytes_before, stateBytes(&st));
    try ensureFixedOwners(&st, &c, .float32, false, s);
    try testing.expectEqual(@as(usize, 0), st.points.?.slots[0].extra_rings.len);

    // Loop ON: allocate 2 extra pass rings and verify bytes accounting and Points extra_rings allocation.
    try st.initExtraRings(2, c.window, c.head_dim, .float32, s);
    try testing.expectEqual(@as(usize, 2), st.extra_rings.len);
    try testing.expect(stateBytes(&st) > bytes_before);
    try ensureFixedOwners(&st, &c, .float32, false, s);
    try testing.expectEqual(@as(usize, 2), st.points.?.slots[0].extra_rings.len);

    // Distinct payloads in backbone layer 1 and extra_rings[0], [1].
    try writeRingConstF32(&st.layers[0].win, 10.0, s);
    try writeRingConstF32(&st.layers[1].win, 100.0, s);
    try writeRingConstF32(&st.extra_rings[0].win, 200.0, s);
    try writeRingConstF32(&st.extra_rings[1].win, 300.0, s);

    // swapPassRing round-trip: pass 1 writes through st.layers[1] without branching, then swaps back cleanly.
    var got: [16]f32 = undefined;
    {
        st.swapPassRing(1, 0);
        defer st.swapPassRing(1, 0);
        var sc = Scope.plain(testing.allocator, s);
        defer sc.deinit();
        try readRingF32(&sc, &st.layers[1].win, &got);
        try testing.expectEqual(@as(f32, 200.0), got[0]);
        try writeRingConstF32(&st.layers[1].win, 250.0, s);
    }
    {
        var sc = Scope.plain(testing.allocator, s);
        defer sc.deinit();
        try readRingF32(&sc, &st.layers[1].win, &got);
        try testing.expectEqual(@as(f32, 100.0), got[0]);
        try readRingF32(&sc, &st.extra_rings[0].win, &got);
        try testing.expectEqual(@as(f32, 250.0), got[0]);
    }

    // Verify rollback preserves extra_rings[0..2] identically.
    st.verify = .{
        .n0 = 2,
        .rows = 2,
        .comp_used = try testing.allocator.alloc(usize, 2),
        .idx_used = try testing.allocator.alloc(usize, 2),
        .pend_kv = try testing.allocator.alloc(A, 2),
        .pend_gate = try testing.allocator.alloc(A, 2),
    };
    @memset(st.verify.?.comp_used, 0);
    @memset(st.verify.?.idx_used, 0);
    @memset(st.verify.?.pend_kv, none);
    @memset(st.verify.?.pend_gate, none);
    try st.initVerifyExtra(s);
    try writeRingConstF32(&st.extra_rings[0].win, 999.0, s);
    try writeRingConstF32(&st.extra_rings[1].win, 888.0, s);
    try st.rollbackVerifyExtra(s);
    st.dropVerify();
    {
        var sc = Scope.plain(testing.allocator, s);
        defer sc.deinit();
        try readRingF32(&sc, &st.extra_rings[0].win, &got);
        try testing.expectEqual(@as(f32, 250.0), got[0]);
        try readRingF32(&sc, &st.extra_rings[1].win, &got);
        try testing.expectEqual(@as(f32, 300.0), got[0]);
    }

    // Points snapshot & restore via captureFixedSlot + copyCheckpointIntoFixedSlot + restoreExtraSlots.
    const n_slots = slotCountWithExtra(&c, false, st.extra_rings.len);
    const snap = try testing.allocator.alloc(Slot, n_slots);
    defer {
        for (snap) |*sl| for (sl) |*x| if (x.ctx != null) {
            _ = mlx.mlx_array_free(x.*);
        };
        testing.allocator.free(snap);
    }
    @memset(snap, nil_slot);
    try captureFixedSlot(&st, &c, s, snap);

    const copied = try testing.allocator.alloc(Slot, n_slots);
    defer {
        for (copied) |*sl| for (sl) |*x| if (x.ctx != null) {
            _ = mlx.mlx_array_free(x.*);
        };
        testing.allocator.free(copied);
    }
    @memset(copied, nil_slot);
    try copyCheckpointIntoFixedSlot(&st, &c, snap, s, copied);

    // Mutate extra rings, then restore from the fixed point slot.
    try writeRingConstF32(&st.extra_rings[0].win, 777.0, s);
    try writeRingConstF32(&st.extra_rings[1].win, 666.0, s);
    try restoreExtraSlots(&st, copied[2 * c.layers ..], s);
    {
        var sc = Scope.plain(testing.allocator, s);
        defer sc.deinit();
        try readRingF32(&sc, &st.extra_rings[0].win, &got);
        try testing.expectEqual(@as(f32, 250.0), got[0]);
        try readRingF32(&sc, &st.extra_rings[1].win, &got);
        try testing.expectEqual(@as(f32, 300.0), got[0]);
    }

    // restoreDest & restoreEnd support extra_rings and reject mismatched extra counts atomically.
    const base_snap = 2 * (2 * c.layers);
    const dst_bytes = try restoreDest(&st, &c, base_snap, 0, 0, .float32, &.{ ci(c.window), ci(c.head_dim) });
    try testing.expectEqual(c.window * c.head_dim * @sizeOf(f32), dst_bytes.len);
    try expectError(error.Dsv41CheckpointMismatch, restoreDest(&st, &c, base_snap + 4, 0, 0, .float32, &.{ ci(c.window), ci(c.head_dim) }));

    const idFn = struct {
        fn f(_: void, t: u32) u32 {
            return t;
        }
    }.f;
    const ids = [_]u32{ 1, 2, 3 };
    var counts: [12][2]usize = @splat(.{ 0, 0 });
    counts[0][0] = c.window;
    counts[4][0] = c.window;
    counts[8][0] = c.window;
    counts[10][0] = c.window - 1; // mismatched extra ring 1 count
    try expectError(error.Dsv41CheckpointMismatch, restoreEnd(&st, &c, false, {}, idFn, 3, &ids, &counts, s));
    try testing.expectEqual(@as(usize, 0), st.n);
    counts[10][0] = c.window;
    try restoreEnd(&st, &c, false, {}, idFn, 3, &ids, &counts, s);
    try testing.expectEqual(@as(usize, 3), st.n);
    st.reset();
    try testing.expectEqual(@as(usize, 0), st.n);
}

test "dsv41 store: Ring.copyRowsFrom copies contiguous and wrapped slots in place while keeping both rings sole" {
    try mlx.requireGpu();
    const s = mlx.engine.stream();
    const wide = mlx.engine.widePhase();
    defer wide.end();

    const cap: usize = 6;
    const width: usize = 4;
    var src = try Ring.init(cap, width, .float32, s);
    defer src.deinit();
    var dst = try Ring.init(cap, width, .float32, s);
    defer dst.deinit();

    var src_vals: [cap * width]f32 = undefined;
    var dst_vals: [cap * width]f32 = undefined;
    for (0..cap) |row| {
        for (0..width) |col| {
            src_vals[row * width + col] = @floatFromInt(100 + row * 10 + col);
            dst_vals[row * width + col] = @floatFromInt(500 + row * 10 + col);
        }
    }
    const src_a = try mlx.newData(src_vals[0..].ptr, &.{ ci(cap), ci(width) }, .float32);
    defer _ = mlx.mlx_array_free(src_a);
    const dst_a = try mlx.newData(dst_vals[0..].ptr, &.{ ci(cap), ci(width) }, .float32);
    defer _ = mlx.mlx_array_free(dst_a);
    try src.writeAll(src_a, s);
    try dst.writeAll(dst_a, s);

    // Copy 3 rows wrapping across boundary: positions 4, 5, 6 -> slots 4, 5, 0.
    try dst.copyRowsFrom(&src, 4, 3, s);
    try testing.expect(try mlx.engine.sole(src.buf.array));
    try testing.expect(try mlx.engine.sole(dst.buf.array));

    var got: [cap * width]f32 = undefined;
    {
        var sc = Scope.plain(testing.allocator, s);
        defer sc.deinit();
        const flat = try sc.reshape(dst.buf.array, &.{ci(cap * width)});
        const sl = try sc_mod.hostF32(flat);
        @memcpy(&got, sl);
    }
    for (0..cap) |row| {
        const copied = (row == 0 or row == 4 or row == 5);
        for (0..width) |col| {
            const want: f32 = if (copied) src_vals[row * width + col] else dst_vals[row * width + col];
            try testing.expectEqual(want, got[row * width + col]);
        }
    }
}

test "dsv41 store: pinFixedSlot swaps matching sole owners zero-copy, viewFixed reshapes flat owners, and fallback copies safely" {
    try mlx.requireGpu();
    const s = mlx.engine.stream();
    const wide = mlx.engine.widePhase();
    defer wide.end();

    var live_slot: ?A = null;
    var pin_slot: ?A = null;
    defer fixed_ring.freeOne(&live_slot);
    defer fixed_ring.freeOne(&pin_slot);
    try fixed_ring.ensureCap(&live_slot, 64, .float32, s);
    try fixed_ring.ensureCap(&pin_slot, 64, .float32, s);

    const orig_live = mlx.engine.storePointer(live_slot.?);
    const orig_pin = mlx.engine.storePointer(pin_slot.?);
    try testing.expect(orig_live != orig_pin);

    var vals = [_]f32{ 1.5, -2.25, 3.75, 4.0, 5.5, -6.5, 7.25, 8.0 };
    const src = blk: {
        const host = mlx.engine.enter(s);
        defer host.end();
        break :blk try mlx.newData(&vals, &[_]c_int{ 2, 4 }, .float32);
    };
    defer _ = mlx.mlx_array_free(src);

    var live_view = try storeFixed(&live_slot, src, 64, s);
    defer if (live_view.ctx != null) {
        _ = mlx.mlx_array_free(live_view);
    };
    try testing.expect(isViewOf(live_view, live_slot));
    try testing.expect(!isViewOf(live_view, pin_slot));

    // Zero-copy pin swaps backing owners so live_slot immediately becomes sole for the next write.
    var pinned = try pinFixedSlot(&live_slot, &pin_slot, live_view, 64, s);
    defer if (pinned.ctx != null) {
        _ = mlx.mlx_array_free(pinned);
    };
    try testing.expectEqual(orig_live, mlx.engine.storePointer(pin_slot.?));
    try testing.expectEqual(orig_pin, mlx.engine.storePointer(live_slot.?));
    try testing.expectEqual(orig_live, mlx.engine.storePointer(pinned));
    try testing.expect(try mlx.engine.sole(live_slot.?));

    // viewFixed reshapes flat owner without copying, handles 0-element shapes, and rejects overflow.
    {
        const reshaped = try viewFixed(pin_slot.?, &.{ 2, 4 }, s);
        defer _ = mlx.mlx_array_free(reshaped);
        try testing.expectEqual(orig_live, mlx.engine.storePointer(reshaped));
        try mlx.check(mlx.mlx_array_eval(reshaped));
        try testing.expectEqualSlices(f32, &vals, (mlx.mlx_array_data_float32(reshaped) orelse return error.HostRead)[0..vals.len]);
    }

    {
        const empty_v = try viewFixed(live_slot.?, &.{ 0, 4 }, s);
        defer _ = mlx.mlx_array_free(empty_v);
        try testing.expectEqualSlices(c_int, &.{ 0, 4 }, mlx.getShape(empty_v));
    }
    try expectError(error.Dsv41FixedOverflow, viewFixed(live_slot.?, &.{ 17, 4 }, s));

    // Releasing views restores sole ownership on pin_slot.
    _ = mlx.mlx_array_free(live_view);
    live_view = none;
    _ = mlx.mlx_array_free(pinned);
    pinned = none;
    try testing.expect(try mlx.engine.sole(live_slot.?));
    try testing.expect(try mlx.engine.sole(pin_slot.?));

    // Fallback when live_view is not backed by live_slot: copies into pin_slot without swapping live_slot.
    var fb_slot: ?A = null;
    defer fixed_ring.freeOne(&fb_slot);
    try fixed_ring.ensureCap(&fb_slot, 64, .float32, s);
    const fb_ptr = mlx.engine.storePointer(fb_slot.?);
    const cur_live = mlx.engine.storePointer(live_slot.?);
    const fb_view = try pinFixedSlot(&live_slot, &fb_slot, src, 64, s);
    defer _ = mlx.mlx_array_free(fb_view);
    try testing.expectEqual(cur_live, mlx.engine.storePointer(live_slot.?));
    try testing.expectEqual(fb_ptr, mlx.engine.storePointer(fb_slot.?));
    try testing.expectEqual(fb_ptr, mlx.engine.storePointer(fb_view));
}

test "C2: Ring.remapHostBytes preserves bit-exact live window rows across window <-> window+ring_slack" {
    const row_bytes: usize = 8; // one u64 tag per row
    const win: usize = 16;
    const slack: usize = 6;
    const cap_lo = win;
    const cap_hi = win + slack;

    for ([_]usize{ 0, 1, 5, win - 1, win, win + 3, cap_hi, cap_hi + 7, 1000 }) |pos| {
        // Populate ring of cap_hi with position tag `p + 1` at `p % cap_hi`.
        var hi_buf: [cap_hi * row_bytes]u8 = @splat(0);
        var lo_buf: [cap_lo * row_bytes]u8 = @splat(0);
        const keep = @min(pos, win);
        const first = pos - keep;
        for (first..pos) |p| {
            const val: u64 = @intCast(p + 1);
            std.mem.writeInt(u64, hi_buf[(p % cap_hi) * row_bytes ..][0..8], val, .little);
        }
        // Remap cap_hi -> cap_lo (dspark=true -> dspark=false)
        Ring.remapHostBytes(&lo_buf, cap_lo, &hi_buf, cap_hi, pos);
        for (first..pos) |p| {
            const got = std.mem.readInt(u64, lo_buf[(p % cap_lo) * row_bytes ..][0..8], .little);
            try testing.expectEqual(@as(u64, @intCast(p + 1)), got);
        }
        // Remap back cap_lo -> cap_hi (dspark=false -> dspark=true)
        var hi_roundtrip: [cap_hi * row_bytes]u8 = @splat(0xAA);
        Ring.remapHostBytes(&hi_roundtrip, cap_hi, &lo_buf, cap_lo, pos);
        for (first..pos) |p| {
            const got = std.mem.readInt(u64, hi_roundtrip[(p % cap_hi) * row_bytes ..][0..8], .little);
            try testing.expectEqual(@as(u64, @intCast(p + 1)), got);
        }
    }
}
