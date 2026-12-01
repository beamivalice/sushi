//! Rate-grouped EXL3 layers (`.gN` groups, each with its own rates) served from one ragged bank per
//! projection. Decode rows run the served pair GEMV and fused-mid down in one dispatch each, the rate read
//! per threadgroup from a per-expert table; prefill runs each GEMM once per group. Every slot's planes are
//! the served kernels' bytes at its own rate.
const std = @import("std");
const mlx = @import("mlx_host").mlx;
const host_side = @import("host_side.zig");
const device = @import("device.zig");
const policy = @import("policy.zig");
const log = @import("mlx_host").log;
const exl3 = @import("expert_exl3.zig");
const codebook_tables = @import("codebook_tables.zig");
const kernels = @import("expert_exl3_kernels.zig");
const kernel_src = @import("kernel_source.zig");
const sorted_windows = @import("sorted_windows.zig");
const group_layout = @import("layout.zig");
const root = @import("root.zig");
const fuse = @import("fuse.zig");
const riders = @import("riders_gated.zig");
const shared_trellis = @import("shared_trellis.zig");
const project_rows = @import("project_rows.zig");
const linear = @import("linear.zig");
const trunk_gemm = @import("trunk_gemm.zig");

const max_groups = group_layout.max_groups;

/// u32 words per expert in `Ragged.meta`: the gate, up and down n, the group, the gate, up and down
/// offsets into the ragged trellis in u32 words, and the expert's index inside its group.
pub const META_WORDS: usize = 8;

/// One rate group's slots in a streamed layer: `slots` slots at the group's gate, up and down rates.
pub const Pool = struct { slots: u32, rates: [3]u32 };

/// A grouped layer's banks as one ragged trellis per projection (groups in order, each expert's
/// tiles contiguous) and scales concatenated over all experts, so every kernel indexes the router's
/// expert id. `views` are each group's banks over the same storage.
pub const Ragged = struct {
    trellis: [3]mlx.mlx_array = @splat(.{ .ctx = null }),
    suh: [3]mlx.mlx_array = @splat(.{ .ctx = null }),
    svh: [3]mlx.mlx_array = @splat(.{ .ctx = null }),
    meta: mlx.mlx_array = .{ .ctx = null },
    views: [max_groups]root.Bank = undefined,
    view_count: usize = 0,
    base: [max_groups]u32 = @splat(0),
    experts_of: [max_groups]u32 = @splat(0),
    /// n per projection per group.
    rates: [max_groups][3]u32 = @splat(@splat(0)),
    count: usize = 0,
    experts: u32 = 0,
    hidden: c_int = 0,
    inter: c_int = 0,
    /// Set by `initSplit`: its pools share no one trellis, which the decode kernels index.
    prefill_only: bool = false,
    /// Every projection's tiles are in `layout.tileMajor` order, which only the funnel decode kernels read.
    tile_major: bool = false,
    /// Each pool's first tile starts at a multiple of this many u16 elements of the flat trellis (`initPoolsAligned`).
    align_words: u64 = 1,
    /// The rate group each pool's experts belong to (`initSplit` serves a group as two pools).
    origin: [max_groups]u8 = blk: {
        var o: [max_groups]u8 = undefined;
        for (&o, 0..) |*v, i| v.* = @intCast(i);
        break :blk o;
    },

    /// Builds the ragged storage from per-group banks (lazy or evaluated); the banks stay the caller's.
    pub fn init(s: mlx.mlx_stream, banks: []const root.Bank) !Ragged {
        if (banks.len == 0 or banks.len > max_groups) return error.Exl3GroupMissing;
        var self: Ragged = .{};
        errdefer self.deinit();
        const g0 = mlx.getShape(banks[0].gate.trellis);
        if (g0.len != 4) return error.BadExl3Shape;
        self.hidden = g0[1] * 16;
        self.inter = g0[2] * 16;
        self.count = banks.len;
        var meta: std.ArrayList(u32) = .empty;
        defer meta.deinit(std.heap.page_allocator);
        var words: [3]u64 = @splat(0);
        for (banks, 0..) |bank, g| {
            const projs = [3]root.Proj{ bank.gate, bank.up, bank.down };
            const e = mlx.getShape(bank.gate.trellis)[0];
            for (projs, 0..) |p, pi| {
                const sh = mlx.getShape(p.trellis);
                const in_t = if (pi == 2) self.inter else self.hidden;
                const out_t = if (pi == 2) self.hidden else self.inter;
                if (sh.len != 4 or sh[0] != e or sh[1] * 16 != in_t or sh[2] * 16 != out_t) return error.BadExl3Shape;
                const rate = exl3.kFromPackedDim(@intCast(sh[3])) orelse return error.BadExl3Shape;
                self.rates[g][pi] = rate.n;
            }
            self.base[g] = self.experts;
            self.experts_of[g] = @intCast(e);
            for (0..@intCast(e)) |local| {
                try meta.appendSlice(std.heap.page_allocator, &.{ self.rates[g][0], self.rates[g][1], self.rates[g][2], @intCast(g) });
                for (0..3) |pi| {
                    const tiles: u64 = @intCast(@divExact(self.hidden, 16) * @divExact(self.inter, 16));
                    const at = words[pi] + local * tiles * self.rates[g][pi] / 2;
                    if (at > std.math.maxInt(u32)) return error.ResidentBytesOverflow;
                    try meta.append(std.heap.page_allocator, @intCast(at));
                }
                try meta.append(std.heap.page_allocator, @intCast(local));
            }
            const tiles: u64 = @intCast(@divExact(self.hidden, 16) * @divExact(self.inter, 16));
            for (0..3) |pi| words[pi] += @as(u64, @intCast(e)) * tiles * self.rates[g][pi] / 2;
            self.experts += @intCast(e);
        }
        for (0..3) |pi| {
            var flat: [max_groups]mlx.mlx_array = undefined;
            var made: usize = 0;
            defer for (flat[0..made]) |a| {
                _ = mlx.mlx_array_free(a);
            };
            var sv: [max_groups]mlx.mlx_array = undefined;
            var dv: [max_groups]mlx.mlx_array = undefined;
            for (banks, 0..) |bank, g| {
                const p = projOf(bank, pi);
                flat[g] = mlx.mlx_array_new();
                made += 1;
                const len = std.math.cast(c_int, mlx.mlx_array_size(p.trellis)) orelse return error.ResidentBytesOverflow;
                try mlx.check(mlx.mlx_reshape(&flat[g], p.trellis, &[_]c_int{len}, 1, s));
                sv[g] = p.suh;
                dv[g] = p.svh;
            }
            self.trellis[pi] = try concat(s, flat[0..made]);
            self.suh[pi] = try concat(s, sv[0..banks.len]);
            self.svh[pi] = try concat(s, dv[0..banks.len]);
        }
        self.meta = try metaTable(s, meta.items);
        var at: [3]u64 = @splat(0);
        for (banks, 0..) |bank, g| {
            const view = self.openView(g);
            for (0..3) |pi| {
                const p = projOf(bank, pi);
                const len: u64 = mlx.mlx_array_size(p.trellis);
                const lo = std.math.cast(c_int, at[pi]) orelse return error.ResidentBytesOverflow;
                const hi = std.math.cast(c_int, at[pi] + len) orelse return error.ResidentBytesOverflow;
                const dst = projPtr(view, pi);
                dst.trellis = try rowsView(s, self.trellis[pi], lo, hi, mlx.getShape(p.trellis));
                dst.suh = try rowsView(s, self.suh[pi], @intCast(self.base[g]), @intCast(self.base[g] + self.experts_of[g]), mlx.getShape(p.suh));
                dst.svh = try rowsView(s, self.svh[pi], @intCast(self.base[g]), @intCast(self.base[g] + self.experts_of[g]), mlx.getShape(p.svh));
                at[pi] += len;
            }
        }
        return self;
    }

    /// A ragged bank over storage the caller owns, for a streamed layer: each pool's slots are the experts of its
    /// group, so a router id remapped to a global slot id indexes the meta table the way an expert id does in
    /// `init`. `trellis[p]` is the flat U16 storage of projection p (pools back to back), `suh[p]` and `svh[p]` hold
    /// one row per slot over all pools. The handles are retained; the storage stays the caller's.
    pub fn initPools(s: mlx.mlx_stream, hidden: u32, inter: u32, pools: []const Pool, trellis: [3]mlx.mlx_array, suh: [3]mlx.mlx_array, svh: [3]mlx.mlx_array) !Ragged {
        return initPoolsAligned(s, hidden, inter, pools, 1, trellis, suh, svh);
    }

    /// `initPools` with every pool's trellis starting at a multiple of `align_words` u16 elements, so a pool's first slot
    /// can take a page-aligned read.
    pub fn initPoolsAligned(s: mlx.mlx_stream, hidden: u32, inter: u32, pools: []const Pool, align_words: u64, trellis: [3]mlx.mlx_array, suh: [3]mlx.mlx_array, svh: [3]mlx.mlx_array) !Ragged {
        if (pools.len == 0 or pools.len > max_groups or align_words == 0 or (align_words > 1 and (align_words & 1) != 0)) return error.Exl3GroupMissing;
        var self: Ragged = .{ .align_words = align_words };
        errdefer self.deinit();
        self.hidden = @intCast(hidden);
        self.inter = @intCast(inter);
        self.count = pools.len;
        for (0..3) |pi| {
            self.trellis[pi] = mlx.mlx_array_new();
            self.suh[pi] = mlx.mlx_array_new();
            self.svh[pi] = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_array_set(&self.trellis[pi], trellis[pi]));
            try mlx.check(mlx.mlx_array_set(&self.suh[pi], suh[pi]));
            try mlx.check(mlx.mlx_array_set(&self.svh[pi], svh[pi]));
        }
        const tiles: u64 = @as(u64, hidden / 16) * (inter / 16);
        var meta: std.ArrayList(u32) = .empty;
        defer meta.deinit(std.heap.page_allocator);
        var words: [3]u64 = @splat(0);
        for (pools, 0..) |pool, g| {
            self.rates[g] = pool.rates;
            self.base[g] = self.experts;
            self.experts_of[g] = pool.slots;
            // The meta table counts u32 words; the flat trellis array, u16 elements.
            for (&words) |*w| w.* = std.mem.alignForward(u64, w.*, @max(1, align_words / 2));
            for (0..pool.slots) |local| {
                try meta.appendSlice(std.heap.page_allocator, &.{ pool.rates[0], pool.rates[1], pool.rates[2], @intCast(g) });
                for (0..3) |pi| {
                    const at = words[pi] + local * tiles * pool.rates[pi] / 2;
                    if (at > std.math.maxInt(u32)) return error.ResidentBytesOverflow;
                    try meta.append(std.heap.page_allocator, @intCast(at));
                }
                try meta.append(std.heap.page_allocator, @intCast(local));
            }
            for (0..3) |pi| words[pi] += @as(u64, pool.slots) * tiles * pool.rates[pi] / 2;
            self.experts += pool.slots;
        }
        self.meta = try metaTable(s, meta.items);
        try self.poolViews(s);
        return self;
    }

    /// Pool `p`'s view, empty and counted before its first handle: a view that fails leaves `deinit` the ones made.
    fn openView(self: *Ragged, p: usize) *root.Bank {
        std.debug.assert(p == self.view_count);
        const view = &self.views[p];
        for (0..3) |pi| projPtr(view, pi).* = .{ .trellis = .{ .ctx = null }, .suh = .{ .ctx = null }, .svh = .{ .ctx = null } };
        self.view_count += 1;
        return view;
    }

    /// Each pool's bank over the flat storage, as a view: the prefill GEMMs read these.
    fn poolViews(self: *Ragged, s: mlx.mlx_stream) !void {
        var at: [3]u64 = @splat(0);
        for (0..self.count) |g| {
            const view = self.openView(g);
            const slots: c_int = @intCast(self.experts_of[g]);
            for (&at) |*a| a.* = std.mem.alignForward(u64, a.*, self.align_words);
            for (0..3) |pi| {
                const in_dim: c_int = if (pi == 2) self.inter else self.hidden;
                const out_dim: c_int = if (pi == 2) self.hidden else self.inter;
                const n: u64 = self.rates[g][pi];
                const len: u64 = @as(u64, self.experts_of[g]) * @as(u64, @intCast(@divExact(in_dim, 16))) * @as(u64, @intCast(@divExact(out_dim, 16))) * n;
                const lo = std.math.cast(c_int, at[pi]) orelse return error.ResidentBytesOverflow;
                const hi = std.math.cast(c_int, at[pi] + len) orelse return error.ResidentBytesOverflow;
                const dst = projPtr(view, pi);
                dst.trellis = try rowsView(s, self.trellis[pi], lo, hi, &[_]c_int{ slots, @divExact(in_dim, 16), @divExact(out_dim, 16), @intCast(n) });
                dst.suh = try rowsView(s, self.suh[pi], @intCast(self.base[g]), @intCast(self.base[g] + self.experts_of[g]), &[_]c_int{ slots, in_dim });
                dst.svh = try rowsView(s, self.svh[pi], @intCast(self.base[g]), @intCast(self.base[g] + self.experts_of[g]), &[_]c_int{ slots, out_dim });
                at[pi] += len;
            }
        }
    }

    /// A prefill bank over two streamed banks of one layer: each pool g of `cache` whole, then, where `overflow[g] > 0`,
    /// the first `overflow[g]` slots of `spill`'s pool g as a pool of its own. A route's slot ids follow the pools in
    /// that order. The scales are concatenated lazily, so they read the storage when the forward runs.
    pub fn initSplit(s: mlx.mlx_stream, cache: *const Ragged, spill: *const Ragged, overflow: []const u32) !Ragged {
        if (overflow.len != cache.count) return error.Exl3GroupMissing;
        // A route that spills nothing needs no spill bank, which a resident pack has not made.
        for (overflow) |count| if (count > 0 and (spill.count != cache.count or spill.tile_major != cache.tile_major)) return error.Exl3GroupMissing;
        var self: Ragged = .{ .hidden = cache.hidden, .inter = cache.inter, .prefill_only = true, .tile_major = cache.tile_major };
        errdefer self.deinit();
        var meta: std.ArrayList(u32) = .empty;
        defer meta.deinit(std.heap.page_allocator);
        var suh: [3][max_groups]mlx.mlx_array = undefined;
        var svh: [3][max_groups]mlx.mlx_array = undefined;
        var made: usize = 0;
        defer for (0..made) |p| for (0..3) |pi| {
            freeHandle(&suh[pi][p]);
            freeHandle(&svh[pi][p]);
        };
        for (0..cache.count) |g| {
            for ([_]struct { bank: *const Ragged, slots: u32 }{ .{ .bank = cache, .slots = cache.experts_of[g] }, .{ .bank = spill, .slots = overflow[g] } }) |part| {
                if (part.slots == 0) continue;
                if (self.count == max_groups) return error.Exl3GroupMissing;
                const p = self.count;
                const view = self.openView(p);
                for (0..3) |pi| {
                    suh[pi][p] = .{ .ctx = null };
                    svh[pi][p] = .{ .ctx = null };
                }
                made += 1;
                for (0..3) |pi| {
                    const src = projOf(part.bank.views[g], pi);
                    const sh = mlx.getShape(src.trellis);
                    const dst = projPtr(view, pi);
                    dst.trellis = try rowsView(s, src.trellis, 0, @intCast(part.slots), &[_]c_int{ @intCast(part.slots), sh[1], sh[2], sh[3] });
                    suh[pi][p] = try rowsView(s, src.suh, 0, @intCast(part.slots), &[_]c_int{ @intCast(part.slots), mlx.getShape(src.suh)[1] });
                    svh[pi][p] = try rowsView(s, src.svh, 0, @intCast(part.slots), &[_]c_int{ @intCast(part.slots), mlx.getShape(src.svh)[1] });
                }
                self.rates[p] = cache.rates[g];
                self.origin[p] = @intCast(g);
                self.base[p] = self.experts;
                self.experts_of[p] = part.slots;
                for (0..part.slots) |local| try meta.appendSlice(std.heap.page_allocator, &.{ self.rates[p][0], self.rates[p][1], self.rates[p][2], @intCast(p), 0, 0, 0, @intCast(local) });
                self.experts += part.slots;
                self.count += 1;
            }
        }
        for (0..3) |pi| {
            self.suh[pi] = try concat(s, suh[pi][0..made]);
            self.svh[pi] = try concat(s, svh[pi][0..made]);
        }
        self.meta = try metaTable(s, meta.items);
        for (self.views[0..self.view_count], 0..) |*view, p| {
            for (0..3) |pi| {
                const dst = projPtr(view, pi);
                const lo: c_int = @intCast(self.base[p]);
                const hi: c_int = @intCast(self.base[p] + self.experts_of[p]);
                dst.suh = try rowsView(s, self.suh[pi], lo, hi, mlx.getShape(suh[pi][p]));
                dst.svh = try rowsView(s, self.svh[pi], lo, hi, mlx.getShape(svh[pi][p]));
            }
        }
        return self;
    }

    pub fn deinit(self: *Ragged) void {
        for ([_][]mlx.mlx_array{ &self.trellis, &self.suh, &self.svh }) |set| {
            for (set) |*a| freeHandle(a);
        }
        freeHandle(&self.meta);
        for (self.views[0..self.view_count]) |*b| {
            for ([_]*root.Proj{ &b.gate, &b.up, &b.down }) |p| {
                freeHandle(&p.trellis);
                freeHandle(&p.suh);
                freeHandle(&p.svh);
            }
        }
        self.view_count = 0;
    }

    /// Moves every handle this bank owns onto `list`, whose owner frees them; the bank keeps borrowing.
    pub fn handOff(self: *const Ragged, alloc: std.mem.Allocator, list: *std.ArrayList(mlx.mlx_array)) !void {
        try list.ensureUnusedCapacity(alloc, 10 + 9 * self.view_count);
        for (self.storage()) |a| list.appendAssumeCapacity(a);
        for (self.views[0..self.view_count]) |b| {
            for ([_]root.Proj{ b.gate, b.up, b.down }) |p| list.appendSliceAssumeCapacity(&.{ p.trellis, p.suh, p.svh });
        }
    }

    /// The storage arrays an eval must materialize (the views share them).
    pub fn storage(self: *const Ragged) [10]mlx.mlx_array {
        return .{ self.trellis[0], self.trellis[1], self.trellis[2], self.suh[0], self.suh[1], self.suh[2], self.svh[0], self.svh[1], self.svh[2], self.meta };
    }

    /// Expert e's group (a host lookup: tests and the bench).
    pub fn groupOf(self: *const Ragged, e: u32) usize {
        var g: usize = 0;
        while (g + 1 < self.count and e >= self.base[g + 1]) g += 1;
        return g;
    }
};

/// `src` with every projection's trellis in tile-major order (host permute); the scales and meta are shared with `src`.
pub fn tileMajorCopy(s: mlx.mlx_stream, src: *const Ragged) !Ragged {
    if (src.tile_major or src.prefill_only) return error.Exl3GroupMissing;
    var out = src.*;
    out.view_count = 0;
    out.tile_major = true;
    out.trellis = @splat(.{ .ctx = null });
    out.suh = @splat(.{ .ctx = null });
    out.svh = @splat(.{ .ctx = null });
    out.meta = .{ .ctx = null };
    errdefer out.deinit();
    for (0..3) |pi| {
        out.suh[pi] = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_array_set(&out.suh[pi], src.suh[pi]));
        out.svh[pi] = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_array_set(&out.svh[pi], src.svh[pi]));
        const it: usize = @intCast(@divExact(if (pi == 2) src.inter else src.hidden, 16));
        const ot: usize = @intCast(@divExact(if (pi == 2) src.hidden else src.inter, 16));
        try mlx.check(mlx.mlx_array_eval(src.trellis[pi]));
        const from = (mlx.mlx_array_data_uint16(src.trellis[pi]) orelse return error.Unreadable)[0..mlx.mlx_array_size(src.trellis[pi])];
        const to = try std.heap.page_allocator.alloc(u16, from.len);
        defer std.heap.page_allocator.free(to);
        @memset(to, 0);
        var at: usize = 0;
        for (0..src.count) |g| {
            at = std.mem.alignForward(usize, at, @intCast(src.align_words));
            const n: usize = src.rates[g][pi];
            for (0..src.experts_of[g]) |_| {
                const len = it * ot * n;
                if (at + len > from.len) return error.ResidentBytesOverflow;
                group_layout.tileMajor(u16, to[at..][0..len], from[at..][0..len], it, ot, n);
                at += len;
            }
        }
        const total = std.math.cast(c_int, to.len) orelse return error.ResidentBytesOverflow;
        out.trellis[pi] = try host_side.made(mlx.mlx_array_new_data(to.ptr, &[_]c_int{total}, 1, .uint16));
    }
    out.meta = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_array_set(&out.meta, src.meta));
    try out.poolViews(s);
    return out;
}

fn bit(n: u32) u128 {
    return @as(u128, 1) << @intCast(n / 2);
}

fn freeHandle(a: *mlx.mlx_array) void {
    if (a.ctx != null) _ = mlx.mlx_array_free(a.*);
    a.* = .{ .ctx = null };
}

fn projOf(bank: root.Bank, pi: usize) root.Proj {
    return switch (pi) {
        0 => bank.gate,
        1 => bank.up,
        else => bank.down,
    };
}

fn projPtr(bank: *root.Bank, pi: usize) *root.Proj {
    return switch (pi) {
        0 => &bank.gate,
        1 => &bank.up,
        else => &bank.down,
    };
}

fn concat(s: mlx.mlx_stream, parts: []const mlx.mlx_array) !mlx.mlx_array {
    // The vector is of the stream that joins it: MLX's would take each part of the engine's as a lend.
    const scope = host_side.enter(s);
    defer scope.end();
    const vec = mlx.mlx_vector_array_new_data(parts.ptr, parts.len);
    defer _ = mlx.mlx_vector_array_free(vec);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_concatenate_axis(&out, vec, 0, s));
    return out;
}

/// Rows lo..hi of `a` along axis 0, reshaped to `shape`: a view, never a copy.
fn rowsView(s: mlx.mlx_stream, a: mlx.mlx_array, lo: c_int, hi: c_int, shape: []const c_int) !mlx.mlx_array {
    const sh = mlx.getShape(a);
    if (sh.len > 4) return error.BadExl3Shape;
    var start: [4]c_int = @splat(0);
    var stop: [4]c_int = @splat(0);
    const strides: [4]c_int = @splat(1);
    @memcpy(stop[0..sh.len], sh);
    start[0] = lo;
    stop[0] = hi;
    var part = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(part);
    try mlx.check(mlx.mlx_slice(&part, a, &start, sh.len, &stop, sh.len, &strides, sh.len, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_reshape(&out, part, shape.ptr, shape.len, s));
    return out;
}

// ---- Mixed-rate decode kernels ----

const N_DECL = "constexpr uint N = uint(NHW);\nconstexpr uint PACKED_HW = N;\nconstexpr uint PACKED_W = N / 2u;\n";
const PAIR_LOOP = "for (uint proj = 0u; proj < 2u; proj++) {\n";

/// The decode kernels: pair and fused-mid down that prepare their own inputs, pair_split (proj split across grid.z),
/// and the pair and down that read the inputs `pairPrepare` and `midMixed` made once per slot.
const Kind = enum {
    pair,
    down,
    pair_prepared,
    down_prepared,
    pair_split,

    fn isDown(self: Kind) bool {
        return self == .down or self == .down_prepared;
    }
};

/// One rate class of a layer: gate and up n of the pair kernel, or down n (`up` 0).
pub const RateClass = struct { gate: u32, up: u32 = 0 };

/// The distinct gate/up n pairs, or (`down`) the distinct down n, in ascending order.
fn classesOf(rb: *const Ragged, down: bool, out: *[max_groups]RateClass) []RateClass {
    var k: usize = 0;
    for (rb.rates[0..rb.count]) |r| {
        const c: RateClass = if (down) .{ .gate = r[2] } else .{ .gate = r[0], .up = r[1] };
        for (out[0..k]) |seen| {
            if (std.meta.eql(seen, c)) break;
        } else {
            out[k] = c;
            k += 1;
        }
    }
    std.mem.sort(RateClass, out[0..k], {}, struct {
        fn lt(_: void, x: RateClass, y: RateClass) bool {
            return x.gate < y.gate or (x.gate == y.gate and x.up < y.up);
        }
    }.lt);
    return out[0..k];
}

fn caseHead(out: *std.ArrayList(u8), alloc: std.mem.Allocator, n: u32) !void {
    try out.print(alloc, "constexpr uint N = {d}u;\nconstexpr uint PACKED_HW = N;\nconstexpr uint PACKED_W = N / 2u;\n", .{n});
}

/// A funnel decode source reading `layout.tileMajor` tiles: the first tile of a threadgroup's K range and the strides of
/// an iteration's k-tiles, in place of the pack order's. The non-funnel arms keep the pack order and never run.
fn retile(alloc: std.mem.Allocator, src: []const u8) ![]u8 {
    const stride = try replaceEvery(alloc, src, "SGS * OT * PACKED_W", "SGS * 2u * PACKED_W");
    defer alloc.free(stride);
    const head = "((((size_t)(ot >> 1u) * (size_t)IT + ";
    const tail = ") << 1u) + (ot & 1u)) * PACKED_W";
    return replaceEvery(alloc, stride, "((size_t)(tk0 + sg) * (size_t)OT + ot) * PACKED_W", head ++ "(tk0 + sg)" ++ tail) catch
        try replaceEvery(alloc, stride, "((size_t)sg * (size_t)OT + ot) * PACKED_W", head ++ "sg" ++ tail);
}

/// The served pair GEMV and fused-mid down with N a constant per case of ONE switch over the layer's
/// rate classes, read per threadgroup from `meta` (a threadgroup is one slot, so the switch never
/// diverges), and the trellis at the expert's ragged offset. The pair kernel's case holds both
/// projections unrolled: a switch inside its projection loop kept the loop rolled, +40% at 21 cases.
fn mixedSource(alloc: std.mem.Allocator, kind: Kind, classes: []const RateClass, limit: c_int, tile_major: bool) ![:0]u8 {
    const down = kind.isDown();
    const clamped = if (kind == .down and limit > 0) try clampSwiglu(alloc, kernels.DOWN_FUSED_SOURCE, limit) else null;
    defer if (clamped) |c| alloc.free(c);
    const base: []const u8 = clamped orelse switch (kind) {
        .pair, .pair_split => kernels.PAIR_GEMV_SOURCE,
        .down => kernels.DOWN_FUSED_SOURCE,
        .pair_prepared => kernels.PAIR_GEMV_PREPARED_SOURCE,
        .down_prepared => kernels.DOWN_PREPARED_SOURCE,
    };
    const d = std.mem.indexOf(u8, base, N_DECL) orelse return error.RateGroupSourceAnchor;
    const a = if (down) std.mem.indexOf(u8, base, "float acc[OTPT_CAP][4] = {};") orelse return error.RateGroupSourceAnchor else std.mem.indexOf(u8, base, PAIR_LOOP) orelse return error.RateGroupSourceAnchor;
    // The pair body ends with its projection loop; the down body runs to the end.
    const z = if (down) base.len else std.mem.lastIndexOfScalar(u8, base, '}') orelse return error.RateGroupSourceAnchor;
    if (!(d < a and a < z)) return error.RateGroupSourceAnchor;
    const old_t = if (down)
        "(const device uint*)(trellis + ((size_t)eid * (size_t)IT * (size_t)OT) * PACKED_HW)"
    else
        "(const device uint *)(trellis + ((size_t)eid * (size_t)IT * (size_t)OT) * PACKED_HW)";
    const new_t = if (down) "((const device uint *)trellis + (size_t)meta[eid * 8u + 6u])" else "((const device uint *)trellis + (size_t)meta[eid * 8u + 4u + proj])";
    const located_raw = try replaceOnce(alloc, base[if (down) a else a + PAIR_LOOP.len .. z], old_t, new_t);
    defer alloc.free(located_raw);
    const located = if (kind == .pair_split) blk: {
        const l0 = try replaceOnce(alloc, located_raw, "const uint xb = proj * KSPAN;", "const uint xb = 0u;");
        defer alloc.free(l0);
        const l1 = try replaceOnce(alloc, l0, "const float in0 = float(pp[u * SGS * TILE + row0]);\n        const float in1 = float(pp[u * SGS * TILE + row1]);\n        const float in2 = float(pp[u * SGS * TILE + row2]);\n        const float in3 = float(pp[u * SGS * TILE + row3]);", "const float4 in4 = float4(*((const threadgroup half4 *)(pp + u * SGS * TILE + (lane & 3u) * 4u)));\n        const float in0 = in4.x;\n        const float in1 = in4.y;\n        const float in2 = in4.z;\n        const float in3 = in4.w;");
        defer alloc.free(l1);
        break :blk try replaceOnce(alloc, l1, "const float in0 = float(prepared[xb + (tk - tk0) * TILE + row0]);\n      const float in1 = float(prepared[xb + (tk - tk0) * TILE + row1]);\n      const float in2 = float(prepared[xb + (tk - tk0) * TILE + row2]);\n      const float in3 = float(prepared[xb + (tk - tk0) * TILE + row3]);", "const float4 in4 = float4(*((const threadgroup half4 *)(prepared + xb + (tk - tk0) * TILE + (lane & 3u) * 4u)));\n      const float in0 = in4.x;\n      const float in1 = in4.y;\n      const float in2 = in4.z;\n      const float in3 = in4.w;");
    } else located_raw;
    defer if (kind == .pair_split) alloc.free(located);
    const body = if (tile_major) try retile(alloc, located) else located;
    defer if (tile_major) alloc.free(body);
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(alloc);
    if (kind == .pair_prepared or kind == .pair_split) {
        const pre = try replaceOnce(alloc, base[0..d], "uint split = uint(threadgroup_position_in_grid.z);", "const uint proj = uint(threadgroup_position_in_grid.z) & 1u;\nuint split = uint(threadgroup_position_in_grid.z) >> 1u;");
        defer alloc.free(pre);
        try out.appendSlice(alloc, pre);
        if (kind == .pair_split) {
            const m0 = try replaceOnce(alloc, base[d + N_DECL.len .. a], "threadgroup half prepared[2u * KSPAN];", "threadgroup half4 prepared_v[KSPAN / 4u];\nthreadgroup half *prepared = (threadgroup half *)prepared_v;");
            defer alloc.free(m0);
            const m1 = try replaceOnce(alloc, m0, "for (uint pj = 0u; pj < 2u; pj++) {", "{\nconst uint pj = proj;");
            defer alloc.free(m1);
            const m2 = try replaceOnce(alloc, m1, "const uint pw = pj * KSPAN + b * 128u;", "const uint pw = b * 128u + " ++ kernels.LANE_ORDER_SLOT ++ ";");
            defer alloc.free(m2);
            const m3 = try replaceOnce(alloc, m2, "prepared[pw + lane] = half((s0 + s2) * psc);\n      prepared[pw + lane + 32u] = half((s1 + s3) * psc);\n      prepared[pw + lane + 64u] = half((s0 - s2) * psc);\n      prepared[pw + lane + 96u] = half((s1 - s3) * psc);", "prepared[pw] = half((s0 + s2) * psc);\n      prepared[pw + 32u] = half((s1 + s3) * psc);\n      prepared[pw + 64u] = half((s0 - s2) * psc);\n      prepared[pw + 96u] = half((s1 - s3) * psc);");
            defer alloc.free(m3);
            try out.appendSlice(alloc, m3);
        } else {
            try out.appendSlice(alloc, base[d + N_DECL.len .. a]);
        }
        try out.appendSlice(alloc, "switch (meta[eid * 8u + proj]) {\n");
        var seen: [max_groups * 2]u32 = undefined;
        var n_seen: usize = 0;
        for (classes) |c| {
            for ([_]u32{ c.gate, c.up }) |n| {
                if (std.mem.indexOfScalar(u32, seen[0..n_seen], n) != null) continue;
                seen[n_seen] = n;
                n_seen += 1;
                try out.print(alloc, "case {d}u: {{\n", .{n});
                try caseHead(&out, alloc, n);
                try out.appendSlice(alloc, body);
                try out.appendSlice(alloc, "\n} break;\n");
            }
        }
        try out.appendSlice(alloc, "default: break;\n}\n");
        try out.appendSlice(alloc, base[z + 1 ..]);
        return out.toOwnedSliceSentinel(alloc, 0);
    }
    try out.appendSlice(alloc, base[0..d]);
    try out.appendSlice(alloc, base[d + N_DECL.len .. a]);
    try out.appendSlice(alloc, if (down) "switch (meta[eid * 8u + 2u]) {\n" else "switch (meta[eid * 8u] | (meta[eid * 8u + 1u] << 8u)) {\n");
    for (classes) |c| {
        try out.print(alloc, "case {d}u: {{\n", .{c.gate | c.up << 8});
        if (down) {
            try caseHead(&out, alloc, c.gate);
            try out.appendSlice(alloc, body);
        } else for ([_]u32{ c.gate, c.up }, 0..) |n, proj| {
            try out.print(alloc, "{{\nconstexpr uint proj = {d}u;\n", .{proj});
            try caseHead(&out, alloc, n);
            try out.appendSlice(alloc, body);
            try out.appendSlice(alloc, "\n}\n");
        }
        try out.appendSlice(alloc, "\n} break;\n");
    }
    try out.appendSlice(alloc, "default: break;\n}\n");
    if (!down) try out.appendSlice(alloc, base[z + 1 ..]);
    return out.toOwnedSliceSentinel(alloc, 0);
}

/// The fused mid with the gate capped at `limit` and the up branch clipped to +-limit, after their output scales
/// (DeepSeek's and GLM's clamped SwiGLU).
fn clampSwiglu(alloc: std.mem.Allocator, src: []const u8, limit: c_int) ![]u8 {
    var out = try alloc.dupe(u8, src);
    for ([_]u8{ 'g', 'u' }) |which| for (0..4) |k| {
        var head_buf: [32]u8 = undefined;
        const head = try std.fmt.bufPrint(&head_buf, "const float {c}{d} = ", .{ which, k });
        const at = std.mem.indexOf(u8, out, head) orelse return error.RateGroupSourceAnchor;
        const end = std.mem.indexOfScalarPos(u8, out, at, ';') orelse return error.RateGroupSourceAnchor;
        const rhs = out[at + head.len .. end];
        const wrapped = if (which == 'g')
            try std.fmt.allocPrint(alloc, "{s}min({s}, {d}.0f)", .{ head, rhs, limit })
        else
            try std.fmt.allocPrint(alloc, "{s}clamp({s}, -{d}.0f, {d}.0f)", .{ head, rhs, limit, limit });
        defer alloc.free(wrapped);
        const next = try replaceOnce(alloc, out, out[at..end], wrapped);
        alloc.free(out);
        out = next;
    };
    return out;
}

fn replaceOnce(alloc: std.mem.Allocator, src: []const u8, old: []const u8, new: []const u8) ![]u8 {
    const at = std.mem.indexOf(u8, src, old) orelse return error.RateGroupSourceAnchor;
    if (std.mem.indexOfPos(u8, src, at + old.len, old) != null) return error.RateGroupSourceAnchor;
    return std.mem.concat(alloc, u8, &.{ src[0..at], new, src[at + old.len ..] });
}

/// `base` with every `old` replaced by `new`.
fn replaceEvery(alloc: std.mem.Allocator, base: []const u8, old: []const u8, new: []const u8) ![]u8 {
    if (std.mem.indexOf(u8, base, old) == null) return error.RateGroupSourceAnchor;
    const out = try alloc.alloc(u8, std.mem.replacementSize(u8, base, old, new));
    _ = std.mem.replace(u8, base, old, new, out);
    return out;
}

/// The expert-grouped prepared pair or down kernel with N a constant per case, as `mixedSource` makes the one-slot
/// kernels'. An expert's members share its rate, so the switch sits after the member selection, which reads no N.
fn mixedGroupedSource(alloc: std.mem.Allocator, kind: Kind, classes: []const RateClass, group: c_int, tile_major: bool) ![:0]u8 {
    const down = kind == .down_prepared;
    const base = if (down) try kernels.downPreparedGroupedText(group) else try kernels.pairPreparedGroupedText(group);
    const n_decl = "constexpr uint N = uint(NHW);\nconstexpr uint PACKED_W = N / 2u;\n";
    const d = std.mem.indexOf(u8, base, n_decl) orelse return error.RateGroupSourceAnchor;
    const t = std.mem.indexOf(u8, base, "const uint prow = ") orelse return error.RateGroupSourceAnchor;
    if (d >= t) return error.RateGroupSourceAnchor;
    const old_t = "(const device uint *)(trellis + ((size_t)eid * (size_t)IT * (size_t)OT) * N)";
    const new_t = if (down) "((const device uint *)trellis + (size_t)meta[eid * 8u + 6u])" else "((const device uint *)trellis + (size_t)meta[eid * 8u + 4u + proj])";
    const retrellis = try replaceEvery(alloc, base[t..], old_t, new_t);
    defer alloc.free(retrellis);
    const looped = if (down) retrellis else try replaceEvery(alloc, retrellis, PAIR_LOOP, "{\n");
    defer if (!down) alloc.free(looped);
    const tail = if (tile_major) try retile(alloc, looped) else looped;
    defer if (tile_major) alloc.free(tail);
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(alloc);
    try out.appendSlice(alloc, base[0..d]);
    if (!down) {
        const mid_head = try replaceOnce(alloc, base[d + n_decl.len .. t], "const uint split = uint(threadgroup_position_in_grid.z);", "const uint proj = uint(threadgroup_position_in_grid.z) & 1u;\nconst uint split = uint(threadgroup_position_in_grid.z) >> 1u;");
        defer alloc.free(mid_head);
        try out.appendSlice(alloc, mid_head);
        try out.appendSlice(alloc, "switch (meta[eid * 8u + proj]) {\n");
        var seen: [max_groups * 2]u32 = undefined;
        var n_seen: usize = 0;
        for (classes) |c| {
            for ([_]u32{ c.gate, c.up }) |n| {
                if (std.mem.indexOfScalar(u32, seen[0..n_seen], n) != null) continue;
                seen[n_seen] = n;
                n_seen += 1;
                try out.print(alloc, "case {d}u: {{\n", .{n});
                try caseHead(&out, alloc, n);
                try out.appendSlice(alloc, tail);
                try out.appendSlice(alloc, "\n} break;\n");
            }
        }
        try out.appendSlice(alloc, "default: break;\n}\n");
        return out.toOwnedSliceSentinel(alloc, 0);
    }
    try out.appendSlice(alloc, base[d + n_decl.len .. t]);
    try out.appendSlice(alloc, "switch (meta[eid * 8u + 2u]) {\n");
    for (classes) |c| {
        try out.print(alloc, "case {d}u: {{\n", .{c.gate | c.up << 8});
        try caseHead(&out, alloc, c.gate);
        try out.appendSlice(alloc, tail);
        try out.appendSlice(alloc, "\n} break;\n");
    }
    try out.appendSlice(alloc, "default: break;\n}\n");
    return out.toOwnedSliceSentinel(alloc, 0);
}

fn mixedText(alloc: std.mem.Allocator, kind: Kind, classes: []const RateClass, limit: c_int, group: c_int, tile_major: bool) ![:0]u8 {
    return if (group > 0) mixedGroupedSource(alloc, kind, classes, group, tile_major) else mixedSource(alloc, kind, classes, limit, tile_major);
}

const KernelEntry = struct {
    kind: Kind,
    group: c_int,
    limit: c_int,
    tile_major: bool,
    classes: [max_groups]RateClass,
    count: usize,
    decode: exl3.Decode,
    kernel: ?mlx.mlx_fast_metal_kernel,
};

var kernel_cache: std.ArrayList(KernelEntry) = .empty;

fn header(alloc: std.mem.Allocator, dec: exl3.Decode) ![:0]const u8 {
    return switch (dec.codebook) {
        inline else => |cb| switch (dec.window) {
            inline else => |win| kernel_src.withTableRows(alloc, cb, comptime kernel_src.codebookHelpers(cb, win)),
        },
    };
}

/// A kernel per (codebook, window, table, rate classes): the name spells all four, since MLX keys its
/// libraries by name.
fn mixedKernel(kind: Kind, classes: []const RateClass, limit: c_int, group: c_int, tile_major: bool) !mlx.mlx_fast_metal_kernel {
    const dec = kernels.activeDecode();
    const down = kind.isDown();
    const slot = for (kernel_cache.items) |*k| {
        if (k.kind == kind and k.group == group and k.limit == limit and k.tile_major == tile_major and k.count == classes.len and std.mem.eql(u8, std.mem.sliceAsBytes(k.classes[0..k.count]), std.mem.sliceAsBytes(classes)) and
            k.decode.codebook == dec.codebook and k.decode.window == dec.window and k.decode.table == dec.table) break &k.kernel;
    } else blk: {
        var e: KernelEntry = .{ .kind = kind, .group = group, .limit = limit, .tile_major = tile_major, .classes = undefined, .count = classes.len, .decode = dec, .kernel = null };
        @memcpy(e.classes[0..classes.len], classes);
        try kernel_cache.append(std.heap.page_allocator, e);
        break :blk &kernel_cache.items[kernel_cache.items.len - 1].kernel;
    };
    if (slot.*) |k| return k;
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const src = try mixedText(alloc, kind, classes, limit, group, tile_major);
    defer alloc.free(src);
    var name: std.ArrayList(u8) = .empty;
    defer name.deinit(alloc);
    try name.print(alloc, "sushi_exl3_rg_{s}_{s}_w{d}", .{ @tagName(kind), @tagName(dec.codebook), dec.window.bits() });
    if (group > 0) try name.print(alloc, "_g{d}", .{group});
    if (dec.codebook.tabledHashMask()) try name.print(alloc, "_t{s}", .{codebook_tables.tables[dec.table.?].digest});
    for (classes) |c| try name.print(alloc, "_{d}x{d}", .{ c.gate, c.up });
    if (limit > 0) try name.print(alloc, "_clamp{d}", .{limit});
    if (tile_major) try name.appendSlice(alloc, "_tm");
    try name.append(alloc, 0);
    const ins: []const [*:0]const u8 = switch (kind) {
        .pair, .pair_split => &.{ "x", "suhg", "suhu", "tg", "tu", "slots", "meta" },
        .down => &.{ "ig", "iu", "trellis", "svhg", "svhu", "suhd", "slots", "meta" },
        .pair_prepared => &.{ "prep", "tg", "tu", "slots", "meta" },
        .down_prepared => &.{ "middle", "trellis", "slots", "meta" },
    };
    const outs: []const [*:0]const u8 = if (down) &.{"y"} else &.{ "yg", "yu" };
    return kernels.getNamedKernel(slot, @ptrCast(name.items.ptr), ins, outs, src, try header(alloc, dec));
}

const DecodeKey = struct { in_dim: c_int, out_dim: c_int, nslots: c_int, topk: c_int, down: bool, layout: kernels.GemvLayout, group: c_int = 0, split_proj: bool = false, nsplit: c_int = 0 };
var decode_cfgs: kernel_src.CfgCache(DecodeKey, 16) = .{};

/// The pair or down GEMV's launch: tiles of `layout.tiles` outputs across, a slot a row, a K split deep.
fn decodeLaunch(alloc: std.mem.Allocator, key: DecodeKey) !fuse.Launch {
    const tiles_x = @divExact(@divExact(key.out_dim, 16), key.layout.tiles);
    var ints: std.ArrayList(fuse.IntArg) = .empty;
    const outs = try alloc.alloc(fuse.Out, if (key.down) 1 else 2);
    var tgs: [3]c_int = undefined;
    const nsplit: c_int = if (key.nsplit > 0) key.nsplit else @intCast(kernels.pairSplitCountFor(if (key.down) key.out_dim else key.in_dim));
    if (key.down) {
        outs[0] = .{ .shape = try alloc.dupe(c_int, &.{ key.nslots, key.out_dim }), .dtype = .float16 };
        tgs = .{ tiles_x, key.nslots, 1 };
        try ints.append(alloc, .{ .name = "NSPLIT", .value = nsplit });
    } else {
        const sh = try alloc.dupe(c_int, &.{ key.nslots * nsplit, key.out_dim });
        outs[0] = .{ .shape = sh, .dtype = .float32 };
        outs[1] = .{ .shape = sh, .dtype = .float32 };
        tgs = .{ tiles_x, key.nslots, if (key.split_proj) nsplit * 2 else nsplit };
        try ints.append(alloc, .{ .name = "NSPLIT", .value = nsplit });
        try ints.append(alloc, .{ .name = "TOPK", .value = key.topk });
    }
    try ints.append(alloc, .{ .name = "IDIM", .value = key.in_dim });
    try ints.append(alloc, .{ .name = "ODIM", .value = key.out_dim });
    try ints.append(alloc, .{ .name = "FUNNEL", .value = @intFromBool(key.layout.funnel) });
    std.debug.assert(key.layout.tiles == 1 or (key.group <= 2 and key.layout.tiles == 2));
    try ints.append(alloc, .{ .name = "OTPT", .value = key.layout.tiles });
    if (key.group > 0) {
        try ints.append(alloc, .{ .name = "GROUP", .value = key.group });
        try ints.append(alloc, .{ .name = "NSLOTS", .value = key.nslots });
    }
    return .{ .tgs = tgs, .threads = 128, .ints = ints.items, .outs = outs };
}

fn decodeConfig(key: DecodeKey) !mlx.mlx_fast_metal_kernel_config {
    return decodeConfigIn(std.heap.page_allocator, key);
}

/// The launch is built on an arena: MLX's config keeps its own copies, and the cache evicts, so a kept launch would leak
/// one at every miss.
fn decodeConfigIn(gpa: std.mem.Allocator, key_in: DecodeKey) !mlx.mlx_fast_metal_kernel_config {
    var key = key_in;
    if (key.nsplit <= 0) key.nsplit = @intCast(kernels.pairSplitCountFor(if (key.down) key.out_dim else key.in_dim));
    if (decode_cfgs.get(key)) |c| return c;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const c = try (try decodeLaunch(arena.allocator(), key)).config();
    decode_cfgs.put(key, c);
    return c;
}

/// A bank's meta words as an array on `s`: the engine's own when `s` is its stream.
fn metaTable(s: mlx.mlx_stream, words: []const u32) !mlx.mlx_array {
    const scope = host_side.enter(s);
    defer scope.end();
    return host_side.made(mlx.mlx_array_new_data(words.ptr, &[_]c_int{@intCast(words.len)}, 1, .uint32));
}

fn getOut(v: mlx.mlx_vector_array, i: usize) !mlx.mlx_array {
    var a = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(a);
    try mlx.check(mlx.mlx_vector_array_get(&a, v, i));
    return a;
}

/// Gate and up inner planes (f32, one per K split) for every slot.
fn pairMixed(s: mlx.mlx_stream, x: mlx.mlx_array, rb: *const Ragged, slots: mlx.mlx_array, topk: c_int, classes: []const RateClass) ![2]mlx.mlx_array {
    const nslots: c_int = @intCast(mlx.mlx_array_size(slots));
    const cfg = try decodeConfig(.{ .in_dim = rb.hidden, .out_dim = rb.inter, .nslots = nslots, .topk = topk, .down = false, .layout = kernels.gemvLayout(@divExact(rb.inter, 16)) });
    const ov = try kernels.applyOuts(s, try mixedKernel(.pair, classes, 0, 0, rb.tile_major), &.{ x, rb.suh[0], rb.suh[1], rb.trellis[0], rb.trellis[1], slots, rb.meta }, cfg, 2);
    defer _ = mlx.mlx_vector_array_free(ov);
    const g = try getOut(ov, 0);
    errdefer _ = mlx.mlx_array_free(g);
    return .{ g, try getOut(ov, 1) };
}

/// The fused SwiGLU mid and down GEMV: f16 inner down planes [nslots, hidden].
fn downMixed(s: mlx.mlx_stream, inner: [2]mlx.mlx_array, rb: *const Ragged, slots: mlx.mlx_array, classes: []const RateClass, limit: c_int) !mlx.mlx_array {
    const nslots: c_int = @intCast(mlx.mlx_array_size(slots));
    const cfg = try decodeConfig(.{ .in_dim = rb.inter, .out_dim = rb.hidden, .nslots = nslots, .topk = 0, .down = true, .layout = kernels.gemvLayout(@divExact(rb.hidden, 16)) });
    const ov = try kernels.applyOuts(s, try mixedKernel(.down, classes, limit, 0, rb.tile_major), &.{ inner[0], inner[1], rb.trellis[2], rb.svh[0], rb.svh[1], rb.suh[2], slots, rb.meta }, cfg, 1);
    defer _ = mlx.mlx_vector_array_free(ov);
    return getOut(ov, 0);
}

/// The pair GEMV on the inputs `pairPrepare` made once per slot (a pair threadgroup otherwise re-derives its K span of
/// x, 72 times a slot at DeepSeek's width): the planes `pairMixed` writes, byte for byte.
fn pairPreparedMixed(s: mlx.mlx_stream, prep: mlx.mlx_array, rb: *const Ragged, slots: mlx.mlx_array, topk: c_int, classes: []const RateClass, group: c_int) ![2]mlx.mlx_array {
    const nslots: c_int = @intCast(mlx.mlx_array_size(slots));
    const cfg = try decodeConfig(.{ .in_dim = rb.hidden, .out_dim = rb.inter, .nslots = nslots, .topk = topk, .down = false, .layout = kernels.groupedLayout(kernels.gemvLayout(@divExact(rb.inter, 16)), group), .group = group, .split_proj = true });
    const ov = try kernels.applyOuts(s, try mixedKernel(.pair_prepared, classes, 0, group, rb.tile_major), &.{ prep, rb.trellis[0], rb.trellis[1], slots, rb.meta }, cfg, 2);
    defer _ = mlx.mlx_vector_array_free(ov);
    const g = try getOut(ov, 0);
    errdefer _ = mlx.mlx_array_free(g);
    return .{ g, try getOut(ov, 1) };
}

const MidKey = struct { dim: c_int, nslots: c_int, nsplit: c_int };
var mid_cfgs: kernel_src.CfgCache(MidKey, 16) = .{};
var mid_kernels: [4]struct { limit: c_int = -1, kernel: ?mlx.mlx_fast_metal_kernel = null } = @splat(.{});

/// The SwiGLU mid and the down input's Hadamard once per slot, `[nslots, inter]` f16: what the fused-mid down
/// otherwise re-derives in every threadgroup of the slot.
fn midMixed(s: mlx.mlx_stream, inner: [2]mlx.mlx_array, rb: *const Ragged, slots: mlx.mlx_array, limit: c_int) !mlx.mlx_array {
    return midMixedSlots(s, inner, rb, slots, @intCast(mlx.mlx_array_size(slots)), limit);
}

fn midMixedSlots(s: mlx.mlx_stream, inner: [2]mlx.mlx_array, rb: *const Ragged, slots: mlx.mlx_array, nslots: c_int, limit: c_int) !mlx.mlx_array {
    const nsplit: c_int = @intCast(kernels.pairSplitCountFor(rb.hidden));
    const key: MidKey = .{ .dim = rb.inter, .nslots = nslots, .nsplit = nsplit };
    const cfg = mid_cfgs.get(key) orelse blk: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ nslots, rb.inter }, 2, .float16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, @divExact(rb.inter, 128) * 32, nslots, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 32, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "IDIM", rb.inter));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "NSPLIT", nsplit));
        mid_cfgs.put(key, c);
        break :blk c;
    };
    const slot = for (&mid_kernels) |*k| {
        if (k.limit == limit or k.limit == -1) break k;
    } else return error.Exl3GroupMissing;
    if (slot.kernel == null) {
        const alloc = std.heap.page_allocator;
        const clamped = if (limit > 0) try clampSwiglu(alloc, kernels.DECODE_MID_SOURCE, limit) else null;
        defer if (clamped) |c| alloc.free(c);
        const text: []const u8 = clamped orelse kernels.DECODE_MID_SOURCE;
        const src = try alloc.allocSentinel(u8, text.len, 0);
        defer alloc.free(src);
        @memcpy(src, text);
        var name_buf: [64]u8 = undefined;
        const name = try std.fmt.bufPrint(&name_buf, "sushi_exl3_rg_mid_clamp{d}\x00", .{limit});
        slot.limit = limit;
        slot.kernel = try kernels.getNamedKernel(&slot.kernel, @ptrCast(name.ptr), &.{ "ig", "iu", "svhg", "svhu", "suhd", "slots" }, &.{"prepared"}, src, "");
    }
    const ov = try kernels.applyOuts(s, slot.kernel.?, &.{ inner[0], inner[1], rb.svh[0], rb.svh[1], rb.suh[2], slots }, cfg, 1);
    defer _ = mlx.mlx_vector_array_free(ov);
    return getOut(ov, 0);
}

/// The down GEMV on `midMixed`'s inputs: the plane `downMixed` writes, byte for byte.
fn downPreparedMixed(s: mlx.mlx_stream, middle: mlx.mlx_array, rb: *const Ragged, slots: mlx.mlx_array, classes: []const RateClass, group: c_int) !mlx.mlx_array {
    const nslots: c_int = @intCast(mlx.mlx_array_size(slots));
    const cfg = try decodeConfig(.{ .in_dim = rb.inter, .out_dim = rb.hidden, .nslots = nslots, .topk = 0, .down = true, .layout = kernels.groupedLayout(kernels.gemvLayout(@divExact(rb.hidden, 16)), group), .group = group });
    const ov = try kernels.applyOuts(s, try mixedKernel(.down_prepared, classes, 0, group, rb.tile_major), &.{ middle, rb.trellis[2], slots, rb.meta }, cfg, 1);
    defer _ = mlx.mlx_vector_array_free(ov);
    return getOut(ov, 0);
}

// ---- The shared expert inside the routed decode launches ----

/// A one-expert trellis bank run beside the routed experts (DeepSeek's shared expert, SPEC1 at its own n). `lane`, when
/// the owner read it at load (`SharedLane.of` the bank, or `read` against the `Ragged` it rides), saves the launch the
/// bank's shapes.
pub const SharedExpert = struct { bank: root.Bank, dec: exl3.Decode, lane: ?*const SharedLane = null };

/// What the lane arms need of a shared bank's shapes: its rate, its widths and which of its projections the one-row
/// cooperative launch serves.
pub const SharedLane = struct {
    n: u32,
    pair_coop: bool,
    down_coop: bool,
    hidden: c_int,
    inter: c_int,

    /// Null where the lane arms serve the bank beside no `Ragged`.
    pub fn of(bank: root.Bank) ?SharedLane {
        const g = mlx.getShape(bank.gate.trellis);
        const u = mlx.getShape(bank.up.trellis);
        const d = mlx.getShape(bank.down.trellis);
        if (g.len != 4 or u.len != 4 or d.len != 4 or g[0] != 1 or u[0] != 1 or d[0] != 1) return null;
        if (d[1] != g[2] or d[2] != g[1]) return null;
        if (g[3] != u[3] or g[3] != d[3] or !kernels.laneServesRate(g[3])) return null;
        const rate = exl3.kFromPackedDim(@intCast(g[3])) orelse return null;
        return .{ .n = rate.n, .pair_coop = kernels.oneRowCoopServes(g[1], g[2]), .down_coop = kernels.oneRowCoopServes(d[1], d[2]), .hidden = g[1] * 16, .inter = g[2] * 16 };
    }

    pub fn fits(self: *const SharedLane, rb: *const Ragged) bool {
        return self.hidden == rb.hidden and self.inter == rb.inter;
    }

    /// Null where the bank is not one the lane arms serve beside `rb`.
    pub fn read(bank: root.Bank, rb: *const Ragged) ?SharedLane {
        const lane = of(bank) orelse return null;
        return if (lane.fits(rb)) lane else null;
    }
};

const FuseStage = enum { prep, pair, mid, down };

/// What shapes a fused stage's kernel and launch.
const FuseKey = struct {
    stage: FuseStage,
    nslots: c_int,
    rows: c_int,
    topk: c_int,
    hidden: c_int,
    inter: c_int,
    group: c_int,
    tiles: c_int,
    funnel: bool,
    tile_major: bool,
    limit: c_int,
    classes: [max_groups]RateClass,
    class_count: usize,
    dec: exl3.Decode,
    sdec: exl3.Decode,
    sn: u32,
    coop: bool,
    b_first: bool,
    shared_nax: bool = false,
    shared_nsplit: c_int = 1,
    nsplit: c_int = 0,
};

const FusedStage = struct { kernel: mlx.mlx_fast_metal_kernel, cfg: mlx.mlx_fast_metal_kernel_config };
var fused_stages: std.AutoHashMapUnmanaged(FuseKey, FusedStage) = .empty;
var fused_reduce_kernel: ?mlx.mlx_fast_metal_kernel = null;
const ReduceKey = struct { hidden: c_int, rows: c_int, topk: c_int, out_dtype: mlx.mlx_dtype = .bfloat16, shared_nsplit: c_int = 1, expand_dt: ?mlx.mlx_dtype = null };
var fused_reduce_cfgs: kernel_src.CfgCache(ReduceKey, 16) = .{};
var fused_reduce_expand_kernel: ?mlx.mlx_fast_metal_kernel = null;

/// The hyper-connection expand a decode reduce can write its sum through: the stream `x` `[rows, 4, hidden]`, the new
/// stream's `post` `[rows, 4]` and `comb` `[rows, 4, 4]` (f32).
pub const StreamExpand = struct { x: mlx.mlx_array, post: mlx.mlx_array, comb: mlx.mlx_array };
var fused_reduce_redo_kernel: ?mlx.mlx_fast_metal_kernel = null;
/// Test and bench arm: overrides which part's threadgroups the fused grid lists first (null = default per chain).
pub var fused_shared_first: ?bool = null;
/// Test and bench arm: disables NAX matmul2d for the multi-row shared expert.
pub var shared_nax_off: bool = false;

/// One set for each side of the host: an array belongs to the side that made it.
var zero_slot_rows: @import("side_cache.zig").SideCache(usize, kernels.DECODE_ROWS_MAX + 1) = .{};

/// The shared expert's slot ids: expert 0, once per row.
fn zeroSlots(rows: usize) !mlx.mlx_array {
    const side = host_side.making();
    if (zero_slot_rows.get(side, rows)) |a| return a;
    const zeros: [kernels.DECODE_ROWS_MAX]u32 = @splat(0);
    return zero_slot_rows.put(side, rows, mlx.mlx_array_new_data(&zeros, &[_]c_int{@intCast(rows)}, 1, .uint32));
}

fn intArgs(alloc: std.mem.Allocator, pairs: anytype) ![]const fuse.IntArg {
    const out = try alloc.alloc(fuse.IntArg, pairs.len);
    inline for (pairs, 0..) |p, i| out[i] = .{ .name = p[0], .value = p[1] };
    return out;
}

fn halfOut(alloc: std.mem.Allocator, rows: c_int, dim: c_int) !fuse.Out {
    return .{ .shape = try alloc.dupe(c_int, &.{ rows, dim }), .dtype = .float16 };
}

fn typedOut(alloc: std.mem.Allocator, rows: c_int, dim: c_int, dtype: mlx.mlx_dtype) !fuse.Out {
    return .{ .shape = try alloc.dupe(c_int, &.{ rows, dim }), .dtype = dtype };
}

pub fn sharedDownNsplit(in_dim: c_int) c_int {
    return policy.sharedDownNsplit(in_dim);
}

fn sharedNaxInts(alloc: std.mem.Allocator, in_dim: c_int, out_dim: c_int, rows: c_int, nsplit: c_int, n: c_int) ![]const fuse.IntArg {
    const slice = @divExact(in_dim, nsplit);
    const chunk = @min(slice, @max(128, @divFloor(@divFloor(4096, rows), 128) * 128));
    const kt = @divExact(slice, 16);
    const unr: c_int = if (@rem(kt, 2) == 0 and @rem(chunk, 32) == 0) 2 else 1;
    return intArgs(alloc, .{
        .{ "IDIM", in_dim }, .{ "ODIM", out_dim }, .{ "ROWS", rows }, .{ "GROUPS", 1 },
        .{ "TGRP", 4 }, .{ "KPH", 1 }, .{ "NSPLIT", nsplit }, .{ "CHUNK", chunk },
        .{ "FOLD", 0 }, .{ "NHW", n }, .{ "SB1", out_dim }, .{ "SB2", out_dim }, .{ "SB3", out_dim },
        .{ "UNR", unr }, .{ "R32", 1 }, .{ "SW", 1 },
    });
}

fn sharedNaxPairBody(alloc: std.mem.Allocator) ![]const u8 {
    const rep =
        \\const bool upper = (threadgroup_position_in_grid.z & 1u) != 0u;
        \\const uint split = uint(threadgroup_position_in_grid.z) >> 1u;
        \\const device half *x = upper ? xu : xg;
        \\const device half *svh = x;
        \\const device ushort *trellis = upper ? tu : tg;
        \\device float *y = upper ? yu : yg;
    ;
    const s0 = kernels.metalReplaceFound(project_rows.ROWS_NAX_PREPPED_SOURCE, "const uint split = uint(threadgroup_position_in_grid.y);", rep);
    return std.mem.concat(alloc, u8, &.{ "typedef bfloat16_t OutT;\n", s0 });
}

fn sharedNaxDownBody(alloc: std.mem.Allocator) ![]const u8 {
    const s0 = kernels.metalReplaceFound(project_rows.ROWS_NAX_PREPPED_SOURCE, "const uint split = uint(threadgroup_position_in_grid.y);", "const uint split = uint(threadgroup_position_in_grid.z);");
    return std.mem.concat(alloc, u8, &.{ "typedef bfloat16_t OutT;\n", s0 });
}

fn sharedHasScales(se: SharedExpert) bool {
    return se.bank.gate.suh.ctx != null and se.bank.up.suh.ctx != null and se.bank.down.suh.ctx != null;
}

fn raggedGeometry(rb: *const Ragged, topk: c_int) policy.Geometry {
    return .{ .hidden = rb.hidden, .inter = rb.inter, .topk = topk, .tile_major = rb.tile_major, .prefill_only = rb.prefill_only };
}

fn raggedOverrides() policy.Overrides {
    return .{
        .prepared = prepared_force,
        .group = group_force,
        .gated_fold = gated_fold_mode_override,
        .funnel_off = kernels.funnelOff(),
        .shared_nax_off = shared_nax_off,
        .gemm_nax_failed = kernels.gemm_nax_failed,
        .shared_first = fused_shared_first,
    };
}

/// Multi-row NAX shared expert: matmul2d(16, 32, 16) computes 3..16 rows in one weight pass, avoiding
/// redundant shared-expert weight walks on DSpark verify and prompt-lookup copy-draft rounds.
fn sharedNaxActive(rows: c_int, rb: *const Ragged, se: SharedExpert) bool {
    return policy.sharedNaxActive(raggedGeometry(rb, 0), rows, device.current(), sharedHasScales(se), raggedOverrides());
}

fn outs1(alloc: std.mem.Allocator, a: fuse.Out) ![]const fuse.Out {
    return alloc.dupe(fuse.Out, &.{a});
}

fn outs2(alloc: std.mem.Allocator, a: fuse.Out, b: fuse.Out) ![]const fuse.Out {
    return alloc.dupe(fuse.Out, &.{ a, b });
}

fn outs4(alloc: std.mem.Allocator, a: fuse.Out, b: fuse.Out, c: fuse.Out, d: fuse.Out) ![]const fuse.Out {
    return alloc.dupe(fuse.Out, &.{ a, b, c, d });
}

fn i8PairOuts(alloc: std.mem.Allocator, rows: c_int, dim: c_int) ![]const fuse.Out {
    const blocks = @divExact(dim, 128);
    return outs4(alloc, try typedOut(alloc, rows, dim, .int8), try typedOut(alloc, rows, blocks, .float32), try typedOut(alloc, rows, dim, .int8), try typedOut(alloc, rows, blocks, .float32));
}

fn i8MidOuts(alloc: std.mem.Allocator, rows: c_int, dim: c_int) ![]const fuse.Out {
    return outs2(alloc, try typedOut(alloc, rows, dim, .int8), try typedOut(alloc, rows, @divExact(dim, 128), .float32));
}

fn routedPart(alloc: std.mem.Allocator, k: FuseKey, header_text: []const u8) !fuse.Part {
    const classes = k.classes[0..k.class_count];
    switch (k.stage) {
        .prep => return .{
            .launch = .{ .tgs = .{ @divExact(k.hidden, 128), k.nslots, 2 }, .threads = 32, .ints = try intArgs(alloc, .{ .{ "IDIM", k.hidden }, .{ "TOPK", k.topk } }), .outs = try outs1(alloc, try halfOut(alloc, k.nslots * 2, k.hidden)) },
            .body = kernels.PAIR_PREP_SOURCE,
            .ins = &.{ "x", "suhg", "suhu", "slots" },
            .outs = &.{"prep"},
        },
        .pair => return .{
            .launch = try decodeLaunch(alloc, .{ .in_dim = k.hidden, .out_dim = k.inter, .nslots = k.nslots, .topk = k.topk, .down = false, .layout = .{ .funnel = k.funnel, .tiles = k.tiles }, .group = k.group, .split_proj = true, .nsplit = k.nsplit }),
            .body = try mixedText(alloc, .pair_prepared, classes, 0, k.group, k.tile_major),
            .ins = &.{ "prep", "tg", "tu", "slots", "meta" },
            .outs = &.{ "yg", "yu" },
            .header = header_text,
        },
        .mid => {
            const nsplit: c_int = if (k.nsplit > 0) k.nsplit else @intCast(kernels.pairSplitCountFor(k.hidden));
            const body = if (k.limit > 0) try clampSwiglu(alloc, kernels.DECODE_MID_SOURCE, k.limit) else try alloc.dupe(u8, kernels.DECODE_MID_SOURCE);
            return .{
                .launch = .{ .tgs = .{ @divExact(k.inter, 128), k.nslots, 1 }, .threads = 32, .ints = try intArgs(alloc, .{ .{ "IDIM", k.inter }, .{ "NSPLIT", nsplit } }), .outs = try outs1(alloc, try halfOut(alloc, k.nslots, k.inter)) },
                .body = body,
                .ins = &.{ "ig", "iu", "svhg", "svhu", "suhd", "slots" },
                .outs = &.{"prepared"},
            };
        },
        .down => return .{
            .launch = try decodeLaunch(alloc, .{ .in_dim = k.inter, .out_dim = k.hidden, .nslots = k.nslots, .topk = 0, .down = true, .layout = .{ .funnel = k.funnel, .tiles = k.tiles }, .group = k.group, .nsplit = k.nsplit }),
            .body = try mixedText(alloc, .down_prepared, classes, 0, k.group, k.tile_major),
            .ins = &.{ "middle", "trellis", "slots", "meta" },
            .outs = &.{"y"},
            .header = header_text,
        },
    }
}

/// The shared chain's kernel for the stage, as `moeSwigluClampedWithShared` runs it on the lane arm.
fn sharedPart(alloc: std.mem.Allocator, k: FuseKey, header_text: []const u8) !fuse.Part {
    const rows = k.rows;
    const n: c_int = @intCast(k.sn);
    const grouped_rows = k.coop and rows > 1;
    const tile_pairs = k.coop and rows == 1;
    // Rows a shared-expert weight walk serves at once: threes fit the narrow verify widths, pairs the wide copies
    // (fours slowed an eight-row forward); every row keeps its one-row bytes.
    const span: c_int = policy.sharedRowsSpan(rows);
    const groups = if (grouped_rows) @divTrunc(rows + span - 1, span) else rows;
    const pair_tiles = @divExact(k.inter, 16);
    const down_tiles = @divExact(k.hidden, 16);
    const nsplit = k.shared_nsplit;
    switch (k.stage) {
        .prep => if (k.shared_nax) return .{
            .launch = .{ .tgs = .{ @divExact(k.hidden, 128), rows, 1 }, .threads = 32, .ints = try intArgs(alloc, .{ .{ "IDIM", k.hidden }, .{ "TOPK", 1 } }), .outs = try outs2(alloc, try halfOut(alloc, rows, k.hidden), try halfOut(alloc, rows, k.hidden)) },
            .body = SHARED_PREPARE_SOURCE,
            .ins = &.{ "x", "suhg", "suhu", "slots" },
            .outs = &.{ "yg", "yu" },
        } else return .{
            .launch = .{ .tgs = .{ @divExact(k.hidden, 128), rows, 1 }, .threads = 32, .ints = try intArgs(alloc, .{ .{ "IDIM", k.hidden }, .{ "TOPK", 1 } }), .outs = try outs2(alloc, try halfOut(alloc, rows, k.hidden), try halfOut(alloc, rows, k.hidden)) },
            .body = kernels.LANE_PREP_UNSORTED_SOURCE,
            .ins = &.{ "x", "suhg", "suhu", "slots" },
            .outs = &.{ "yg", "yu" },
        },
        .pair => if (k.shared_nax) return .{
            .launch = .{ .tgs = .{ @divExact(k.inter, 128), 1, 2 * nsplit }, .threads = 128, .ints = try sharedNaxInts(alloc, k.hidden, k.inter, rows, nsplit, n), .outs = try outs2(alloc, try typedOut(alloc, rows * nsplit, k.inter, .float32), try typedOut(alloc, rows * nsplit, k.inter, .float32)) },
            .body = try sharedNaxPairBody(alloc),
            .ins = &.{ "xg", "xu", "tg", "tu" },
            .outs = &.{ "yg", "yu" },
            .header = try std.mem.concat(alloc, u8, &.{ header_text, project_rows.ROWS_NAX_FRAGS }),
        } else return .{
            .launch = .{ .tgs = .{ if (tile_pairs) @divExact(pair_tiles, 2) else pair_tiles, groups, 2 }, .threads = 128, .ints = try intArgs(alloc, .{ .{ "IDIM", k.hidden }, .{ "ODIM", k.inter }, .{ "NHW", n }, .{ "ROWS", rows }, .{ "SHARED_ROWS", span } }), .outs = try outs2(alloc, try halfOut(alloc, rows, k.inter), try halfOut(alloc, rows, k.inter)) },
            .body = if (grouped_rows) kernels.SHARED_ROWS_PAIR_SOURCE else if (tile_pairs) kernels.ONE_ROW_PAIR_SOURCE else kernels.LANE_PAIR_SOURCE,
            .ins = &.{ "xg", "xu", "tg", "tu", "slots" },
            .outs = &.{ "yg", "yu" },
            .header = header_text,
        },
        .mid => if (k.shared_nax) {
            const body = if (k.limit > 0) try clampSwiglu(alloc, kernels.DECODE_MID_LINEAR_SOURCE, k.limit) else try alloc.dupe(u8, kernels.DECODE_MID_LINEAR_SOURCE);
            return .{
                .launch = .{ .tgs = .{ @divExact(k.inter, 128), rows, 1 }, .threads = 32, .ints = try intArgs(alloc, .{ .{ "IDIM", k.inter }, .{ "NSPLIT", nsplit } }), .outs = try outs1(alloc, try halfOut(alloc, rows, k.inter)) },
                .body = body,
                .ins = &.{ "ig", "iu", "svhg", "svhu", "suhd", "slots" },
                .outs = &.{"prepared"},
            };
        } else return .{
            .launch = .{ .tgs = .{ @divExact(k.inter, 128), rows, 1 }, .threads = 32, .ints = try intArgs(alloc, .{ .{ "ODIM", k.inter }, .{ "CLAMP_LIMIT", k.limit } }), .outs = try outs1(alloc, try halfOut(alloc, rows, k.inter)) },
            .body = kernels.DOWN_LANE_MID_SOURCE,
            .ins = &.{ "ig", "iu", "svhg", "svhu", "suhd", "slots" },
            .outs = &.{"yd"},
        },
        .down => if (k.shared_nax) return .{
            .launch = .{ .tgs = .{ @divExact(k.hidden, 128), 1, nsplit }, .threads = 128, .ints = try sharedNaxInts(alloc, k.inter, k.hidden, rows, nsplit, n), .outs = try outs1(alloc, try typedOut(alloc, rows * nsplit, k.hidden, .float32)) },
            .body = try sharedNaxDownBody(alloc),
            .ins = &.{ "x", "trellis", "svh" },
            .outs = &.{"y"},
            .header = try std.mem.concat(alloc, u8, &.{ header_text, project_rows.ROWS_NAX_FRAGS }),
        } else return .{
            .launch = .{ .tgs = .{ if (tile_pairs) @divExact(down_tiles, 2) else down_tiles, groups, 1 }, .threads = 128, .ints = try intArgs(alloc, .{ .{ "IDIM", k.inter }, .{ "ODIM", k.hidden }, .{ "NHW", n }, .{ "ROWS", rows }, .{ "SHARED_ROWS", span } }), .outs = try outs1(alloc, try halfOut(alloc, rows, k.hidden)) },
            .body = if (grouped_rows) kernels.SHARED_ROWS_COOP_SOURCE else if (tile_pairs) kernels.ONE_ROW_COOP_SOURCE else kernels.DOWN_LANE_COOP_SOURCE,
            .ins = &.{ "x", "trellis", "slots" },
            .outs = &.{"y"},
            .header = header_text,
        },
    }
}

pub fn headerOf(alloc: std.mem.Allocator, dec: exl3.Decode) ![:0]const u8 {
    const prev = kernels.activeDecode();
    kernels.setDecodeParams(dec);
    defer kernels.setDecodeParams(prev);
    return header(alloc, dec);
}

/// Built on an arena: the kernel and its config are MLX's copies of what the build made.
fn buildStage(gpa: std.mem.Allocator, k: FuseKey) !FusedStage {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const alloc = arena.allocator();
    const coded = k.stage == .pair or k.stage == .down;
    const a = try routedPart(alloc, k, if (coded) try headerOf(alloc, k.dec) else "");
    const b = try sharedPart(alloc, k, if (coded) try headerOf(alloc, k.sdec) else "");
    const src = try fuse.source(alloc, a, b);
    const head = try fuse.header(alloc, a, b);
    var name: std.ArrayList(u8) = .empty;
    try name.print(alloc, "sushi_exl3_fz_{s}_{s}_w{d}", .{ @tagName(k.stage), @tagName(k.dec.codebook), k.dec.window.bits() });
    if (k.dec.codebook.tabledHashMask()) try name.print(alloc, "_t{s}", .{codebook_tables.tables[k.dec.table.?].digest});
    try name.print(alloc, "_s{s}_w{d}_n{d}", .{ @tagName(k.sdec.codebook), k.sdec.window.bits(), k.sn });
    if (k.sdec.codebook.tabledHashMask()) try name.print(alloc, "_t{s}", .{codebook_tables.tables[k.sdec.table.?].digest});
    if (coded) {
        for (k.classes[0..k.class_count]) |c| try name.print(alloc, "_{d}x{d}", .{ c.gate, c.up });
        try name.print(alloc, "_g{d}", .{k.group});
    }
    if (k.stage == .mid) try name.print(alloc, "_clamp{d}", .{k.limit});
    if (k.coop) try name.appendSlice(alloc, if (k.rows == 1) "_one" else "_shared_rows");
    if (k.shared_nax) try name.appendSlice(alloc, "_snax");
    if (k.tile_major) try name.appendSlice(alloc, "_tm");
    try name.append(alloc, 0);
    var slot: ?mlx.mlx_fast_metal_kernel = null;
    const kernel = try kernels.getNamedKernel(&slot, @ptrCast(name.items.ptr), try fuse.insOf(alloc, a, b), try fuse.outsOf(alloc, a, b), src, head);
    errdefer _ = mlx.mlx_fast_metal_kernel_free(kernel);
    return .{ .kernel = kernel, .cfg = try fuse.config(alloc, a.launch, b.launch, k.b_first) };
}

/// The pointer stays valid until the next stage is built.
fn stageFor(k_in: FuseKey) !*const FusedStage {
    var k = k_in;
    if (k.nsplit <= 0) k.nsplit = @intCast(kernels.pairSplitCountFor(k.hidden));
    if (fused_stages.getPtr(k)) |f| return f;
    const built = try buildStage(std.heap.page_allocator, k);
    errdefer {
        _ = mlx.mlx_fast_metal_kernel_free(built.kernel);
        _ = mlx.mlx_fast_metal_kernel_config_free(built.cfg);
    }
    try fused_stages.put(std.heap.page_allocator, k, built);
    return fused_stages.getPtr(k).?;
}

fn applyStage(s: mlx.mlx_stream, f: *const FusedStage, a: []const mlx.mlx_array, b: []const mlx.mlx_array, n_out: usize) !mlx.mlx_vector_array {
    var all: [16]mlx.mlx_array = undefined;
    @memcpy(all[0..a.len], a);
    @memcpy(all[a.len..][0..b.len], b);
    return kernels.applyOuts(s, f.kernel, all[0 .. a.len + b.len], f.cfg, n_out);
}

/// `REDUCE_FUSED_SOURCE` without `S_DOWN_NSPLIT`, used by `PREFILL_REDUCE_SOURCE` where both down planes are f16.
const REDUCE_FUSED_PREFILL_BASE: [:0]const u8 = REDUCE_FUSED_HEAD ++
    \\const device half *rows_in = own ? s_inner : inner;
    \\const size_t xb = (size_t)slot * (size_t)(ODIM) + base;
    \\float4 v = float4(float(rows_in[xb + lane]), float(rows_in[xb + lane + 32u]), float(rows_in[xb + lane + 64u]), float(rows_in[xb + lane + 96u]));
    \\
++ REDUCE_FUSED_TAIL;

/// The finish reduce with the shared expert's down finish in one more simdgroup per threadgroup: its H128 and `svh`
/// scale, rounded to the shared chain's dtype `ST`, then the routed sum's own `T` add, in the statements of the two
/// reduces it replaces. Sums `S_DOWN_NSPLIT` k-split partials when the shared down ran on NAX.
pub const REDUCE_FUSED_SOURCE: [:0]const u8 = REDUCE_FUSED_HEAD ++ REDUCE_LOAD_PLAIN ++ REDUCE_FUSED_TAIL;

/// The same reduce reading the planes of the picks `part` holds (`redo[slot]` is a row of `part`, -1 where the kept plane
/// of `inner` stands): a settle that recomputed some picks sums over the kept planes and theirs, in the same order.
pub const REDUCE_FUSED_REDO_SOURCE: [:0]const u8 = REDUCE_FUSED_HEAD ++ REDUCE_LOAD_REDO ++ REDUCE_FUSED_TAIL;

const REDUCE_FUSED_HEAD =
    \\threadgroup float vals[(uint(TOPK) + 1u) * 128u];
    \\const uint block = uint(threadgroup_position_in_grid.x);
    \\const uint row = uint(threadgroup_position_in_grid.y);
    \\const uint sg = uint(simdgroup_index_in_threadgroup);
    \\const ushort lane = thread_index_in_simdgroup;
    \\const uint base = block * 128u;
    \\const bool own = sg >= uint(TOPK);
    \\const uint slot = own ? row : row * uint(TOPK) + sg;
    \\const device half *scale = own ? s_svh : svh;
    \\const size_t sb = own ? (size_t)base : (size_t)uint(slots[slot]) * (size_t)(ODIM) + base;
    \\
;
const REDUCE_LOAD_PLAIN =
    \\float4 v = 0.0f;
    \\if (own) {
    \\  for (uint sp = 0u; sp < uint(S_DOWN_NSPLIT); sp++) {
    \\    const size_t xbs = ((size_t)slot * uint(S_DOWN_NSPLIT) + sp) * (size_t)(ODIM) + base;
    \\    v += float4(float(s_inner[xbs + lane]), float(s_inner[xbs + lane + 32u]), float(s_inner[xbs + lane + 64u]), float(s_inner[xbs + lane + 96u]));
    \\  }
    \\} else {
    \\  const size_t xb = (size_t)slot * (size_t)(ODIM) + base;
    \\  v = float4(float(inner[xb + lane]), float(inner[xb + lane + 32u]), float(inner[xb + lane + 64u]), float(inner[xb + lane + 96u]));
    \\}
    \\
;
const REDUCE_LOAD_REDO =
    \\float4 v = 0.0f;
    \\if (own) {
    \\  for (uint sp = 0u; sp < uint(S_DOWN_NSPLIT); sp++) {
    \\    const size_t xbs = ((size_t)slot * uint(S_DOWN_NSPLIT) + sp) * (size_t)(ODIM) + base;
    \\    v += float4(float(s_inner[xbs + lane]), float(s_inner[xbs + lane + 32u]), float(s_inner[xbs + lane + 64u]), float(s_inner[xbs + lane + 96u]));
    \\  }
    \\} else {
    \\  const int at = redo[slot];
    \\  const device half *rows_in = at >= 0 ? part : inner;
    \\  const size_t xb = (size_t)(at >= 0 ? uint(at) : slot) * (size_t)(ODIM) + base;
    \\  v = float4(float(rows_in[xb + lane]), float(rows_in[xb + lane + 32u]), float(rows_in[xb + lane + 64u]), float(rows_in[xb + lane + 96u]));
    \\}
    \\
;
const REDUCE_FUSED_TAIL =
    \\const float scv = 0.08838834764831845f;
    \\for (ushort bit = 1u; bit <= 16u; bit <<= 1u) {
    \\  const float p0 = simd_shuffle_xor(v.x, bit);
    \\  const float p1 = simd_shuffle_xor(v.y, bit);
    \\  const float p2 = simd_shuffle_xor(v.z, bit);
    \\  const float p3 = simd_shuffle_xor(v.w, bit);
    \\  const bool lower = (lane & bit) == 0u;
    \\  v.x = lower ? v.x + p0 : p0 - v.x;
    \\  v.y = lower ? v.y + p1 : p1 - v.y;
    \\  v.z = lower ? v.z + p2 : p2 - v.z;
    \\  v.w = lower ? v.w + p3 : p3 - v.w;
    \\}
    \\const float s0 = v.x + v.y;
    \\const float s1 = v.x - v.y;
    \\const float s2 = v.z + v.w;
    \\const float s3 = v.z - v.w;
    \\vals[sg * 128u + lane] = (s0 + s2) * scv * float(scale[sb + lane]);
    \\vals[sg * 128u + lane + 32u] = (s1 + s3) * scv * float(scale[sb + lane + 32u]);
    \\vals[sg * 128u + lane + 64u] = (s0 - s2) * scv * float(scale[sb + lane + 64u]);
    \\vals[sg * 128u + lane + 96u] = (s1 - s3) * scv * float(scale[sb + lane + 96u]);
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\if (sg == 0u) {
    \\  float a0 = 0.0f;
    \\  float a1 = 0.0f;
    \\  float a2 = 0.0f;
    \\  float a3 = 0.0f;
    \\  for (uint k = 0u; k < uint(TOPK); k++) {
    \\    const float w = float(sc[row * uint(TOPK) + k]);
    \\    if (w != 0.0f) {
    \\      a0 += vals[k * 128u + lane] * w;
    \\      a1 += vals[k * 128u + lane + 32u] * w;
    \\      a2 += vals[k * 128u + lane + 64u] * w;
    \\      a3 += vals[k * 128u + lane + 96u] * w;
    \\    }
    \\  }
    \\  const float w1 = float(unit[0]);
    \\  float b0 = 0.0f;
    \\  float b1 = 0.0f;
    \\  float b2 = 0.0f;
    \\  float b3 = 0.0f;
    \\  b0 += vals[uint(TOPK) * 128u + lane] * w1;
    \\  b1 += vals[uint(TOPK) * 128u + lane + 32u] * w1;
    \\  b2 += vals[uint(TOPK) * 128u + lane + 64u] * w1;
    \\  b3 += vals[uint(TOPK) * 128u + lane + 96u] * w1;
    \\  const size_t yb = (size_t)row * (size_t)(ODIM) + base;
    \\  y[yb + lane] = OutT(float(T(a0)) + float(ST(b0)));
    \\  y[yb + lane + 32u] = OutT(float(T(a1)) + float(ST(b1)));
    \\  y[yb + lane + 64u] = OutT(float(T(a2)) + float(ST(b2)));
    \\  y[yb + lane + 96u] = OutT(float(T(a3)) + float(ST(b3)));
    \\}
;

/// The stream operands the expand reads, loaded by the simdgroup that stores it before the other simdgroups finish.
const REDUCE_EXPAND_PREFETCH: [:0]const u8 =
    \\float pxv[4][4];
    \\float pcb[16];
    \\float ppost[4];
    \\if (sg == 0u) {
    \\  const size_t pxo = (size_t)row * 4u * (size_t)(ODIM) + base;
    \\  for (uint u = 0u; u < 4u; u++) {
    \\    for (uint j = 0u; j < 4u; j++) pxv[u][j] = as_type<float>(as_type<uint>(float(x1[pxo + j * uint(ODIM) + lane + 32u * u])) & 0xFFFFE000u);
    \\  }
    \\  for (uint i = 0u; i < 16u; i++) pcb[i] = as_type<float>(as_type<uint>(comb[row * 16u + i]) & 0xFFFFE000u);
    \\  for (uint k = 0u; k < 4u; k++) ppost[k] = post[row * 4u + k];
    \\}
    \\
;

/// The four-copy stream the reduce's sums feed (`[rows, 4, ODIM]`, element type XT): out copy k of a column is
/// `post[k] * y + ((c0 * x0 + c1 * x1) + (c2 * x2 + c3 * x3))` with `c = comb[j, k]`, the products of mantissa-truncated
/// (10 bits) operands, which is the f32 matmul of the op chain on a NAX GPU; `y` is rounded to XT first, as the chain's input.
const REDUCE_EXPAND_STORE: [:0]const u8 =
    \\{
    \\#pragma clang fp contract(off)
    \\    const float yv[4] = {float(XT(T(float(T(a0)) + float(ST(b0))))), float(XT(T(float(T(a1)) + float(ST(b1))))), float(XT(T(float(T(a2)) + float(ST(b2))))), float(XT(T(float(T(a3)) + float(ST(b3)))))};
    \\    const size_t xo = (size_t)row * 4u * (size_t)(ODIM) + base;
    \\    for (uint u = 0u; u < 4u; u++) {
    \\      for (uint k = 0u; k < 4u; k++) {
    \\        float p[4];
    \\        for (uint j = 0u; j < 4u; j++) p[j] = pcb[j * 4u + k] * pxv[u][j];
    \\        y[xo + k * uint(ODIM) + lane + 32u * u] = XT(ppost[k] * yv[u] + ((p[0] + p[1]) + (p[2] + p[3])));
    \\      }
    \\    }
    \\}
;

pub const REDUCE_EXPAND_SOURCE: [:0]const u8 = kernels.metalReplaceFound(kernels.metalReplaceFound(kernels.metalReplaceFound(kernels.metalReplaceFound(kernels.metalReplaceFound(REDUCE_FUSED_SOURCE, "const float scv = 0.08838834764831845f;", REDUCE_EXPAND_PREFETCH ++ "const float scv = 0.08838834764831845f;"), "y[yb + lane] = OutT(float(T(a0)) + float(ST(b0)));", REDUCE_EXPAND_STORE), "y[yb + lane + 32u] = OutT(float(T(a1)) + float(ST(b1)));", ""), "y[yb + lane + 64u] = OutT(float(T(a2)) + float(ST(b2)));", ""), "y[yb + lane + 96u] = OutT(float(T(a3)) + float(ST(b3)));", "");

/// One for MLX's streams and one for the engine's: an array belongs to the side that made it.
var unit_score: @import("side_cache.zig").SideCache(void, 1) = .{};

fn unitScore(s: mlx.mlx_stream) !mlx.mlx_array {
    const side = host_side.of(s);
    if (unit_score.get(side, {})) |a| return a;
    const scope = host_side.enter(s);
    defer scope.end();
    const one: f32 = 1;
    return unit_score.put(side, {}, mlx.mlx_array_new_data(&one, &[_]c_int{1}, 1, .float32));
}

/// Populates the per-side constant caches (`unit_score`, `zero_slot_rows`) outside dry recording
/// (`docs/bill_redesign.md#caches`).
pub fn prepareSharedCaches(s: mlx.mlx_stream) !void {
    _ = try unitScore(s);
    const scope = host_side.enter(s);
    defer scope.end();
    for (1..kernels.DECODE_ROWS_MAX + 1) |rows| _ = try zeroSlots(rows);
}

/// A settle's recomputed picks: their planes, and for each slot its row of `part` or -1.
const Redo = struct { part: mlx.mlx_array, at: mlx.mlx_array };

fn reduceFused(s: mlx.mlx_stream, down: mlx.mlx_array, rb: *const Ragged, slots: mlx.mlx_array, scores: mlx.mlx_array, sdown: mlx.mlx_array, se: SharedExpert, rows: c_int, topk: c_int, out_dtype: mlx.mlx_dtype, expand: ?StreamExpand, redo: ?Redo, shared_nsplit: c_int) !mlx.mlx_array {
    if (topk < 1 or topk > kernels.REDUCE_MAX_TOPK - 1) return error.BadExl3Shape;
    const xdt = if (expand) |e| mlx.mlx_array_dtype(e.x) else out_dtype;
    // Accumulate routed sum in f32 before casting to bf16 output so the fused kernel is bit-exact
    // to emitting f32 and running a separate astype(..., bf16) kernel.
    const acc_dt: mlx.mlx_dtype = if (expand == null and out_dtype == .bfloat16) .float32 else out_dtype;
    const key: ReduceKey = .{ .hidden = rb.hidden, .rows = rows, .topk = topk, .out_dtype = out_dtype, .shared_nsplit = shared_nsplit, .expand_dt = if (expand != null) xdt else null };
    const cfg = fused_reduce_cfgs.get(key) orelse blk: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        const sh = if (expand != null) [_]c_int{ rows, 4 * rb.hidden } else if (rows == 1) [_]c_int{ rb.hidden, 0 } else [_]c_int{ rows, rb.hidden };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &sh, if (expand == null and rows == 1) 1 else 2, xdt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, 32 * (topk + 1) * @divExact(rb.hidden, 128), rows, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 32 * (topk + 1), 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", acc_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "ST", .bfloat16));
        if (expand != null) {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "XT", xdt));
        } else {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "OutT", out_dtype));
        }
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "ODIM", rb.hidden));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TOPK", topk));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "S_DOWN_NSPLIT", shared_nsplit));
        fused_reduce_cfgs.put(key, c);
        break :blk c;
    };
    const ins = [_]mlx.mlx_array{ down, rb.svh[2], slots, scores, sdown, se.bank.down.svh, try unitScore(s) };
    if (expand) |e| {
        const kernel = try kernels.getNamedKernel(&fused_reduce_expand_kernel, "sushi_exl3_down_reduce_fused_expand", &.{ "inner", "svh", "slots", "sc", "s_inner", "s_svh", "unit", "x1", "post", "comb" }, &.{"y"}, REDUCE_EXPAND_SOURCE, "");
        const ov = try kernels.applyOuts(s, kernel, &(ins ++ [_]mlx.mlx_array{ e.x, e.post, e.comb }), cfg, 1);
        defer _ = mlx.mlx_vector_array_free(ov);
        return getOut(ov, 0);
    }
    const ov = if (redo) |r| blk: {
        const kernel = try kernels.getNamedKernel(&fused_reduce_redo_kernel, "sushi_exl3_down_reduce_fused_shared_redo", &.{ "inner", "part", "redo", "svh", "slots", "sc", "s_inner", "s_svh", "unit" }, &.{"y"}, REDUCE_FUSED_REDO_SOURCE, "");
        break :blk try kernels.applyOuts(s, kernel, &.{ down, r.part, r.at, rb.svh[2], slots, scores, sdown, se.bank.down.svh, try unitScore(s) }, cfg, 1);
    } else blk: {
        const kernel = try kernels.getNamedKernel(&fused_reduce_kernel, "sushi_exl3_down_reduce_fused_shared", &.{ "inner", "svh", "slots", "sc", "s_inner", "s_svh", "unit" }, &.{"y"}, REDUCE_FUSED_SOURCE, "");
        break :blk try kernels.applyOuts(s, kernel, &ins, cfg, 1);
    };
    defer _ = mlx.mlx_vector_array_free(ov);
    return getOut(ov, 0);
}

/// The shared expert's lane-arm shapes at this bank, or null where its own chain would run another arm.
fn sharedRate(se: SharedExpert, rb: *const Ragged, rows: usize) ?struct { n: u32, coop_pair: bool, coop_down: bool } {
    if (!se.dec.codebook.servesLaneFastPaths() or rows < 1 or rows > kernels.DECODE_ROWS_MAX) return null;
    const lane = if (se.lane) |l| (if (l.fits(rb)) l.* else return null) else SharedLane.read(se.bank, rb) orelse return null;
    return .{ .n = lane.n, .coop_pair = lane.pair_coop, .coop_down = lane.down_coop };
}

/// `moeDecodeClamped` over the prepared chain with the shared expert `se` (bf16 `x`) riding its launches: the routed
/// sum plus the shared chain's bf16 output, in `out_dtype`, with the bytes `moeDecodeClamped` gives that output as its
/// `shared`. Null where the chain does not apply and the shared expert runs on its own.
pub fn moeDecodeClampedSharedFused(s: mlx.mlx_stream, x: mlx.mlx_array, rb: *const Ragged, slots: mlx.mlx_array, scores: mlx.mlx_array, topk: c_int, out_dtype: mlx.mlx_dtype, se: SharedExpert, limit: c_int) !?mlx.mlx_array {
    return moeDecodeClampedSharedFusedExpand(s, x, rb, slots, scores, topk, out_dtype, se, limit, null);
}

/// The routed and the shared expert's down planes of a queued chain, held for `moeDecodeClampedSharedRedo`. The holder frees them.
pub const Kept = struct {
    down: mlx.mlx_array = .{ .ctx = null },
    shared: mlx.mlx_array = .{ .ctx = null },
    shared_nsplit: c_int = 1,

    pub fn deinit(self: *Kept) void {
        for ([_]mlx.mlx_array{ self.down, self.shared }) |a| if (a.ctx != null) {
            _ = mlx.mlx_array_free(a);
        };
        self.* = .{};
    }

    fn hold(self: *Kept, down: mlx.mlx_array, shared: mlx.mlx_array, shared_nsplit: c_int) void {
        self.deinit();
        self.down = mlx.mlx_array_new();
        self.shared = mlx.mlx_array_new();
        self.shared_nsplit = shared_nsplit;
        _ = mlx.mlx_array_set(&self.down, down);
        _ = mlx.mlx_array_set(&self.shared, shared);
    }
};

/// `moeDecodeClampedSharedFused`, its sum written through `expand` into the new stream `[rows, 4, hidden]` (the sum rounded
/// to the stream's dtype first) where given.
pub fn moeDecodeClampedSharedFusedExpand(s: mlx.mlx_stream, x: mlx.mlx_array, rb: *const Ragged, slots: mlx.mlx_array, scores: mlx.mlx_array, topk: c_int, out_dtype: mlx.mlx_dtype, se: SharedExpert, limit: c_int, expand: ?StreamExpand) !?mlx.mlx_array {
    return moeDecodeClampedSharedFusedKeep(s, x, rb, slots, scores, topk, out_dtype, se, limit, expand, null);
}

/// `moeDecodeClampedSharedFusedExpand` that also keeps the chain's down planes in `keep`.
pub fn moeDecodeClampedSharedFusedKeep(s: mlx.mlx_stream, x: mlx.mlx_array, rb: *const Ragged, slots: mlx.mlx_array, scores: mlx.mlx_array, topk: c_int, out_dtype: mlx.mlx_dtype, se: SharedExpert, limit: c_int, expand: ?StreamExpand, keep: ?*Kept) !?mlx.mlx_array {
    const geo = raggedGeometry(rb, topk);
    const ov = raggedOverrides();
    if (topk < 1 or !policy.modeAdmitsBank(.ungated_fused, geo, ov) or mlx.mlx_array_dtype(x) != .bfloat16) return null;
    const rows = mlx.getShape(x)[0];
    const sr = sharedRate(se, rb, @intCast(rows)) orelse return null;
    const nslots: c_int = @intCast(mlx.mlx_array_size(slots));
    const dp = policy.decodePolicy(.ungated_fused, geo, rows, nslots, device.current(), sharedHasScales(se), ov);
    if (!dp.eligible) return null;
    var pc: [max_groups]RateClass = undefined;
    var dc: [max_groups]RateClass = undefined;
    const pair = classesOf(rb, false, &pc);
    const downs = classesOf(rb, true, &dc);
    logEngaged(.decode, rb, pair.len, downs.len);
    const group = dp.group;
    if (group > 0) kernels.logGroupedEngaged(group);
    const layout = dp.pair_base_layout;
    const shared_nax = dp.shared_nax;
    const shared_pair_nsplit = dp.shared_pair_nsplit;
    const shared_down_nsplit = dp.shared_down_nsplit;
    var key: FuseKey = .{
        .stage = .prep,
        .nslots = nslots,
        .rows = rows,
        .topk = topk,
        .hidden = rb.hidden,
        .inter = rb.inter,
        .group = 0,
        .tiles = 0,
        .funnel = layout.funnel,
        .tile_major = rb.tile_major,
        .limit = 0,
        .classes = std.mem.zeroes([max_groups]RateClass),
        .class_count = 0,
        .dec = kernels.activeDecode(),
        .sdec = se.dec,
        .sn = sr.n,
        .coop = false,
        .b_first = dp.shared_first,
        .shared_nax = shared_nax,
        .shared_nsplit = shared_pair_nsplit,
    };
    const zeros = try zeroSlots(@intCast(rows));
    const prep_ov = try applyStage(s, try stageFor(key), &.{ x, rb.suh[0], rb.suh[1], slots }, &.{ x, se.bank.gate.suh, se.bank.up.suh, zeros }, 3);
    defer _ = mlx.mlx_vector_array_free(prep_ov);
    const prep = try getOut(prep_ov, 0);
    defer _ = mlx.mlx_array_free(prep);
    const sxg = try getOut(prep_ov, 1);
    defer _ = mlx.mlx_array_free(sxg);
    const sxu = try getOut(prep_ov, 2);
    defer _ = mlx.mlx_array_free(sxu);

    const pair_layout = dp.pair_layout;
    key.stage = .pair;
    key.group = group;
    key.tiles = pair_layout.tiles;
    key.funnel = pair_layout.funnel;
    @memcpy(key.classes[0..pair.len], pair);
    key.class_count = pair.len;
    key.coop = sr.coop_pair and !shared_nax;
    const pair_se_nax = [_]mlx.mlx_array{ sxg, sxu, se.bank.gate.trellis, se.bank.up.trellis };
    const pair_se_simd = [_]mlx.mlx_array{ sxg, sxu, se.bank.gate.trellis, se.bank.up.trellis, zeros };
    const pair_ov = try applyStage(s, try stageFor(key), &.{ prep, rb.trellis[0], rb.trellis[1], slots, rb.meta }, if (shared_nax) &pair_se_nax else &pair_se_simd, 4);
    defer _ = mlx.mlx_vector_array_free(pair_ov);
    const ig = try getOut(pair_ov, 0);
    defer _ = mlx.mlx_array_free(ig);
    const iu = try getOut(pair_ov, 1);
    defer _ = mlx.mlx_array_free(iu);
    const sig = try getOut(pair_ov, 2);
    defer _ = mlx.mlx_array_free(sig);
    const siu = try getOut(pair_ov, 3);
    defer _ = mlx.mlx_array_free(siu);

    key.stage = .mid;
    key.group = 0;
    key.tiles = 0;
    key.funnel = layout.funnel;
    key.classes = std.mem.zeroes([max_groups]RateClass);
    key.class_count = 0;
    key.limit = limit;
    key.coop = false;
    const mid_ov = try applyStage(s, try stageFor(key), &.{ ig, iu, rb.svh[0], rb.svh[1], rb.suh[2], slots }, &.{ sig, siu, se.bank.gate.svh, se.bank.up.svh, se.bank.down.suh, zeros }, 2);
    defer _ = mlx.mlx_vector_array_free(mid_ov);
    const middle = try getOut(mid_ov, 0);
    defer _ = mlx.mlx_array_free(middle);
    const smid = try getOut(mid_ov, 1);
    defer _ = mlx.mlx_array_free(smid);

    const dn_layout = dp.down_layout;
    key.stage = .down;
    key.group = group;
    key.tiles = dn_layout.tiles;
    key.funnel = dn_layout.funnel;
    key.limit = 0;
    @memcpy(key.classes[0..downs.len], downs);
    key.class_count = downs.len;
    key.coop = sr.coop_down and !shared_nax;
    key.shared_nsplit = shared_down_nsplit;
    const down_se_ins = if (shared_nax)
        [_]mlx.mlx_array{ smid, se.bank.down.trellis, se.bank.down.svh }
    else
        [_]mlx.mlx_array{ smid, se.bank.down.trellis, zeros };
    const down_ov = try applyStage(s, try stageFor(key), &.{ middle, rb.trellis[2], slots, rb.meta }, &down_se_ins, 2);
    defer _ = mlx.mlx_vector_array_free(down_ov);
    const down = try getOut(down_ov, 0);
    defer _ = mlx.mlx_array_free(down);
    const sdown = try getOut(down_ov, 1);
    defer _ = mlx.mlx_array_free(sdown);
    if (keep) |k| k.hold(down, sdown, shared_down_nsplit);
    return try reduceFused(s, down, rb, slots, scores, sdown, se, rows, topk, out_dtype, expand, null, shared_down_nsplit);
}

/// The chain `kept` came from, over resolved `slots` (`host_slots`, flat `[rows * topk]`) that differ from its own at the
/// flat positions `bad` only. Those picks run alone, one row each, and the reduce sums their planes with the kept ones:
/// the bytes of the whole chain over `slots`, as a pick's plane depends on its expert and its row's input only.
/// Null where the whole chain would not have been this one.
pub fn moeDecodeClampedSharedRedo(s: mlx.mlx_stream, x: mlx.mlx_array, rb: *const Ragged, slots: mlx.mlx_array, host_slots: []const u16, scores: mlx.mlx_array, topk: c_int, out_dtype: mlx.mlx_dtype, se: SharedExpert, limit: c_int, kept: Kept, bad: []const u32) !?mlx.mlx_array {
    const geo = raggedGeometry(rb, topk);
    const ov = raggedOverrides();
    if (kept.down.ctx == null or bad.len == 0 or topk < 1 or !policy.modeAdmitsBank(.ungated_fused, geo, ov) or mlx.mlx_array_dtype(x) != .bfloat16) return null;
    const rows = mlx.getShape(x)[0];
    const n = host_slots.len;
    const max_slots = kernels.DECODE_ROWS_MAX * @as(usize, @intCast(kernels.REDUCE_MAX_TOPK));
    if (n != @as(usize, @intCast(rows * topk)) or n > max_slots or bad.len > n or mlx.mlx_array_size(kept.down) != n * @as(usize, @intCast(rb.hidden))) return null;
    const dp = policy.decodePolicy(.ungated_fused, geo, rows, @intCast(n), device.current(), sharedHasScales(se), ov);
    if (!dp.eligible) return null;
    var pc: [max_groups]RateClass = undefined;
    var dc: [max_groups]RateClass = undefined;
    const pair = classesOf(rb, false, &pc);
    const downs = classesOf(rb, true, &dc);
    var bad_slots: [max_slots]u32 = undefined;
    var bad_rows: [max_slots]i32 = undefined;
    var at: [max_slots]i32 = @splat(-1);
    for (bad, 0..) |p, j| {
        bad_slots[j] = host_slots[p];
        bad_rows[j] = @intCast(p / @as(u32, @intCast(topk)));
        at[p] = @intCast(j);
    }
    const nb: c_int = @intCast(bad.len);
    const slots_b = try host_side.made(mlx.mlx_array_new_data(&bad_slots, &[_]c_int{nb}, 1, .uint32));
    defer _ = mlx.mlx_array_free(slots_b);
    const rows_b = try host_side.made(mlx.mlx_array_new_data(&bad_rows, &[_]c_int{nb}, 1, .int32));
    defer _ = mlx.mlx_array_free(rows_b);
    const redo_at = try host_side.made(mlx.mlx_array_new_data(&at, &[_]c_int{@intCast(n)}, 1, .int32));
    defer _ = mlx.mlx_array_free(redo_at);
    var xr = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(xr);
    try mlx.check(mlx.mlx_take_axis(&xr, x, rows_b, 0, s));
    const prep = try kernels.pairPrepare(s, xr, rb.suh[0], rb.suh[1], slots_b, rb.hidden, nb, 1);
    defer _ = mlx.mlx_array_free(prep);
    const inner = try pairPreparedMixed(s, prep, rb, slots_b, 1, pair, 0);
    defer for (inner) |a| {
        _ = mlx.mlx_array_free(a);
    };
    const middle = try midMixed(s, inner, rb, slots_b, limit);
    defer _ = mlx.mlx_array_free(middle);
    const part = try downPreparedMixed(s, middle, rb, slots_b, downs, 0);
    defer _ = mlx.mlx_array_free(part);
    return try reduceFused(s, kept.down, rb, slots, scores, kept.shared, se, rows, topk, out_dtype, null, .{ .part = part, .at = redo_at }, kept.shared_nsplit);
}

// ---- Qwen's shared expert inside the decode chain ----

pub const GatedFoldMode = policy.GatedFoldMode;
pub var gated_fold_mode_override: ?GatedFoldMode = null;

fn gatedFoldModeFor(rb: *const Ragged, rows: c_int) GatedFoldMode {
    return policy.gatedFoldMode(raggedGeometry(rb, 0), rows, raggedOverrides());
}

const GatedFoldKey = struct {
    kind: Kind,
    rows: c_int,
    topk: c_int,
    nsplit: c_int = 0,
    width: c_int,
    group: c_int,
    logit_group: c_int,
    logit: bool,
    tr: ?shared_trellis.Geo,
    hidden: c_int,
    inter: c_int,
    funnel: bool,
    tiles: c_int,
    tile_major: bool,
    classes: [max_groups]RateClass,
    class_count: usize,
    dec: exl3.Decode,
    b_first: bool,
};

var gated_stages: std.AutoHashMapUnmanaged(GatedFoldKey, FusedStage) = .empty;
var folded_layers: usize = 0;
var fold_launches: usize = 0;
/// Layers run folded, and the GPU launches they issued; test seams.
pub fn foldedCount() usize {
    return folded_layers;
}
pub fn foldLaunchCount() usize {
    return fold_launches;
}

fn gatedStage(k_in: GatedFoldKey) !*const FusedStage {
    var k = k_in;
    if (k.nsplit <= 0) k.nsplit = @intCast(kernels.pairSplitCountFor(k.hidden));
    const down = k.kind.isDown();
    if (down) k.logit = false;
    if (gated_stages.getPtr(k)) |f| return f;
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const classes = k.classes[0..k.class_count];
    const nslots = k.rows * k.topk;
    const layout: kernels.GemvLayout = .{ .funnel = k.funnel, .tiles = k.tiles };
    const geo: riders.Geometry = .{ .hidden = k.hidden, .width = k.width, .group = k.group, .logit_group = k.logit_group, .tr = k.tr };
    const head = try headerOf(alloc, k.dec);
    const a: fuse.Part = switch (k.kind) {
        .down => .{
            .launch = try decodeLaunch(alloc, .{ .in_dim = k.inter, .out_dim = k.hidden, .nslots = nslots, .topk = 0, .down = true, .layout = layout, .nsplit = k.nsplit }),
            .body = try mixedText(alloc, .down, classes, 0, 0, k.tile_major),
            .ins = &.{ "ig", "iu", "trellis", "svhg", "svhu", "suhd", "slots", "meta" },
            .outs = &.{"y"},
            .header = head,
        },
        .down_prepared => .{
            .launch = try decodeLaunch(alloc, .{ .in_dim = k.inter, .out_dim = k.hidden, .nslots = nslots, .topk = 0, .down = true, .layout = layout, .nsplit = k.nsplit }),
            .body = try mixedText(alloc, .down_prepared, classes, 0, 0, k.tile_major),
            .ins = &.{ "middle", "trellis", "slots", "meta" },
            .outs = &.{"y"},
            .header = head,
        },
        .pair => .{
            .launch = try decodeLaunch(alloc, .{ .in_dim = k.hidden, .out_dim = k.inter, .nslots = nslots, .topk = k.topk, .down = false, .layout = layout, .nsplit = k.nsplit }),
            .body = try mixedText(alloc, .pair, classes, 0, 0, k.tile_major),
            .ins = &.{ "x", "suhg", "suhu", "tg", "tu", "slots", "meta" },
            .outs = &.{ "yg", "yu" },
            .header = head,
        },
        .pair_prepared => .{
            .launch = try decodeLaunch(alloc, .{ .in_dim = k.hidden, .out_dim = k.inter, .nslots = nslots, .topk = k.topk, .down = false, .layout = layout, .split_proj = true, .nsplit = k.nsplit }),
            .body = try mixedText(alloc, .pair_prepared, classes, 0, 0, k.tile_major),
            .ins = &.{ "prep", "tg", "tu", "slots", "meta" },
            .outs = &.{ "yg", "yu" },
            .header = head,
        },
        .pair_split => .{
            .launch = try decodeLaunch(alloc, .{ .in_dim = k.hidden, .out_dim = k.inter, .nslots = nslots, .topk = k.topk, .down = false, .layout = layout, .split_proj = true, .nsplit = k.nsplit }),
            .body = try mixedText(alloc, .pair_split, classes, 0, 0, k.tile_major),
            .ins = &.{ "x", "suhg", "suhu", "tg", "tu", "slots", "meta" },
            .outs = &.{ "yg", "yu" },
            .header = head,
        },
    };
    const b = if (down) try riders.downPart(alloc, geo, k.rows) else try riders.gateUpPart(alloc, geo, k.rows, k.logit);
    const src = try fuse.source(alloc, a, b);
    const header_text = try fuse.header(alloc, a, b);
    var name: std.ArrayList(u8) = .empty;
    try name.print(alloc, "sushi_rg_fold_{s}_{s}_w{d}", .{ @tagName(k.kind), @tagName(k.dec.codebook), k.dec.window.bits() });
    if (k.dec.codebook.tabledHashMask()) try name.print(alloc, "_t{s}", .{codebook_tables.tables[k.dec.table.?].digest});
    for (classes) |c| try name.print(alloc, "_{d}x{d}", .{ c.gate, c.up });
    if (!down and k.logit) try name.appendSlice(alloc, "_logit");
    if (k.tile_major) try name.appendSlice(alloc, "_tm");
    if (k.tr) |t| {
        try name.print(alloc, "_tr_{s}_w{d}_n{d}_{d}", .{ @tagName(t.dec.codebook), t.dec.window.bits(), t.n_gu, t.n_dn });
        if (t.dec.codebook.tabledHashMask()) try name.print(alloc, "_t{s}", .{codebook_tables.tables[t.dec.table.?].digest});
    }
    try name.append(alloc, 0);
    var slot: ?mlx.mlx_fast_metal_kernel = null;
    const kernel = try kernels.getNamedKernel(&slot, @ptrCast(name.items.ptr), try fuse.insOf(alloc, a, b), try fuse.outsOf(alloc, a, b), src, header_text);
    errdefer _ = mlx.mlx_fast_metal_kernel_free(kernel);
    const cfg = try fuse.config(alloc, a.launch, b.launch, k.b_first);
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try gated_stages.put(std.heap.page_allocator, k, .{ .kernel = kernel, .cfg = cfg });
    return gated_stages.getPtr(k).?;
}

/// `moeRagged`'s decode chain with the gated shared expert `sh` riding its pair and down launches, for one to sixteen rows
/// of `x` [1, rows, hidden]: the routed sum plus `sigmoid(gate) * shared`, bf16, in `x`'s shape. `gate` [rows] is the
/// shared-expert gate's bf16 logit unless `sh.logit` names its bank. Null where the chain or the riders do not serve the
/// inputs (the prepared chain, a prefill-only bank); nothing has run then.
pub fn moeGatedSharedFolded(s: mlx.mlx_stream, x: mlx.mlx_array, rb: *const Ragged, inds: mlx.mlx_array, scores: mlx.mlx_array, dec: exl3.Decode, sh: riders.Shared, gate: ?mlx.mlx_array) !?mlx.mlx_array {
    const ov = raggedOverrides();
    if (!mlx.streamIsGpu(s) or !policy.modeAdmitsBank(.gated_rider, raggedGeometry(rb, 0), ov)) return null;
    const route = riders.Routing.of(x, inds, scores) orelse return null;
    const dp = policy.decodePolicy(.gated_rider, raggedGeometry(rb, route.topk), route.rows, route.rows * route.topk, device.current(), false, ov);
    if (!dp.eligible) return null;
    const hidden = mlx.getShape(x)[2];
    if (hidden != rb.hidden) return null;
    const geo = riders.geometry(sh, hidden, route.rows) orelse return null;
    return gatedFold(s, x, rb, inds, scores, dec, sh, gate, route, geo, dp);
}

/// `moeGatedSharedFolded` with the shared expert's geometry given: `geo` is `riders_gated.geometry(sh, hidden, rows)`
/// for this `sh`, hidden width and row count, read once at load. One that does not fit `x` or `sh` gives null.
pub fn moeGatedSharedFoldedGeo(s: mlx.mlx_stream, x: mlx.mlx_array, rb: *const Ragged, inds: mlx.mlx_array, scores: mlx.mlx_array, dec: exl3.Decode, sh: riders.Shared, gate: ?mlx.mlx_array, geo: *const riders.Geometry) !?mlx.mlx_array {
    const ov = raggedOverrides();
    if (!mlx.streamIsGpu(s) or !policy.modeAdmitsBank(.gated_rider, raggedGeometry(rb, 0), ov)) return null;
    const route = riders.Routing.of(x, inds, scores) orelse return null;
    const dp = policy.decodePolicy(.gated_rider, raggedGeometry(rb, route.topk), route.rows, route.rows * route.topk, device.current(), false, ov);
    if (!dp.eligible) return null;
    if (geo.hidden != rb.hidden or mlx.getShape(x)[2] != rb.hidden or !riders.geometryFits(geo.*, sh)) return null;
    return gatedFold(s, x, rb, inds, scores, dec, sh, gate, route, geo.*, dp);
}

fn gatedFold(s: mlx.mlx_stream, x: mlx.mlx_array, rb: *const Ragged, inds: mlx.mlx_array, scores: mlx.mlx_array, dec: exl3.Decode, sh: riders.Shared, gate: ?mlx.mlx_array, route: riders.Routing, geo: riders.Geometry, dp: policy.DecodePolicy) !?mlx.mlx_array {
    const rows = route.rows;
    const topk = route.topk;
    const hidden = rb.hidden;
    const want_logit = sh.logit != null;
    if (!want_logit) {
        const g = gate orelse return null;
        if (mlx.mlx_array_dtype(g) != .bfloat16 or mlx.mlx_array_size(g) != @as(usize, @intCast(rows))) return null;
    }
    dec.requireTable() catch return null;

    kernels.setDecodeParams(dec);
    const nslots = rows * topk;
    var pc: [max_groups]RateClass = undefined;
    var dc: [max_groups]RateClass = undefined;
    const pair_classes = classesOf(rb, false, &pc);
    const down_classes = classesOf(rb, true, &dc);
    logEngaged(.decode, rb, pair_classes.len, down_classes.len);
    var x2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x2);
    try mlx.check(mlx.mlx_reshape(&x2, x, &[_]c_int{ rows, hidden }, 2, s));
    var flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(flat);
    try mlx.check(mlx.mlx_reshape(&flat, inds, &[_]c_int{nslots}, 1, s));
    var slots = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(slots);
    try mlx.check(mlx.mlx_astype(&slots, flat, .uint32, s));
    var sc = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sc);
    try mlx.check(mlx.mlx_reshape(&sc, scores, &[_]c_int{nslots}, 1, s));

    const pair_kind: Kind = switch (dp.pair_kind) {
        .fused => .pair,
        .prepared => .pair_prepared,
        .split => .pair_split,
    };
    const down_kind: Kind = switch (dp.down_kind) {
        .fused => .down,
        .prepared => .down_prepared,
    };
    var launches: usize = 3;

    const pair_layout = dp.pair_base_layout;
    var key: GatedFoldKey = .{
        .kind = pair_kind,
        .rows = rows,
        .topk = topk,
        .width = geo.width,
        .group = geo.group,
        .logit_group = geo.logit_group,
        .logit = want_logit,
        .tr = geo.tr,
        .hidden = rb.hidden,
        .inter = rb.inter,
        .funnel = pair_layout.funnel,
        .tiles = pair_layout.tiles,
        .tile_major = rb.tile_major,
        .classes = std.mem.zeroes([max_groups]RateClass),
        .class_count = pair_classes.len,
        .dec = kernels.activeDecode(),
        .b_first = dp.shared_first,
    };
    @memcpy(key.classes[0..pair_classes.len], pair_classes);
    const pair_stage = try gatedStage(key);
    var buf: [11]mlx.mlx_array = undefined;
    const rider_in = riders.gateUpInputs(sh, x2, &buf);
    var pair_in: [18]mlx.mlx_array = undefined;
    var prep_arr: ?mlx.mlx_array = null;
    defer if (prep_arr) |p| {
        _ = mlx.mlx_array_free(p);
    };
    const pair_a_len: usize = if (pair_kind == .pair_prepared) blk: {
        prep_arr = try kernels.pairPrepare(s, x2, rb.suh[0], rb.suh[1], slots, rb.hidden, nslots, topk);
        launches += 1;
        pair_in[0..5].* = .{ prep_arr.?, rb.trellis[0], rb.trellis[1], slots, rb.meta };
        break :blk 5;
    } else blk: {
        pair_in[0..7].* = .{ x2, rb.suh[0], rb.suh[1], rb.trellis[0], rb.trellis[1], slots, rb.meta };
        break :blk 7;
    };
    @memcpy(pair_in[pair_a_len..][0..rider_in.len], rider_in);
    const pair_ov = try kernels.applyOuts(s, pair_stage.kernel, pair_in[0 .. pair_a_len + rider_in.len], pair_stage.cfg, if (want_logit) 4 else 3);
    defer _ = mlx.mlx_vector_array_free(pair_ov);
    const ig = try getOut(pair_ov, 0);
    defer _ = mlx.mlx_array_free(ig);
    const iu = try getOut(pair_ov, 1);
    defer _ = mlx.mlx_array_free(iu);
    const mid = try getOut(pair_ov, 2);
    defer _ = mlx.mlx_array_free(mid);
    const logit_out: ?mlx.mlx_array = if (want_logit) try getOut(pair_ov, 3) else null;
    defer if (logit_out) |l| {
        _ = mlx.mlx_array_free(l);
    };

    const down_layout = dp.down_base_layout;
    key.kind = down_kind;
    key.logit = false;
    key.funnel = down_layout.funnel;
    key.tiles = down_layout.tiles;
    key.classes = std.mem.zeroes([max_groups]RateClass);
    key.class_count = down_classes.len;
    @memcpy(key.classes[0..down_classes.len], down_classes);
    const down_stage = try gatedStage(key);
    var down_buf: [7]mlx.mlx_array = undefined;
    const rider_down = riders.downInputs(sh, x2, mid, &down_buf);
    var down_in: [15]mlx.mlx_array = undefined;
    var middle_arr: ?mlx.mlx_array = null;
    defer if (middle_arr) |m| {
        _ = mlx.mlx_array_free(m);
    };
    const down_a_len: usize = if (down_kind == .down_prepared) blk: {
        middle_arr = try midMixedSlots(s, .{ ig, iu }, rb, slots, nslots, 0);
        launches += 1;
        down_in[0..4].* = .{ middle_arr.?, rb.trellis[2], slots, rb.meta };
        break :blk 4;
    } else blk: {
        down_in[0..8].* = .{ ig, iu, rb.trellis[2], rb.svh[0], rb.svh[1], rb.suh[2], slots, rb.meta };
        break :blk 8;
    };
    @memcpy(down_in[down_a_len..][0..rider_down.len], rider_down);
    const down_ov = try kernels.applyOuts(s, down_stage.kernel, down_in[0 .. down_a_len + rider_down.len], down_stage.cfg, 2);
    defer _ = mlx.mlx_vector_array_free(down_ov);
    const down = try getOut(down_ov, 0);
    defer _ = mlx.mlx_array_free(down);
    const shared_out = try getOut(down_ov, 1);
    defer _ = mlx.mlx_array_free(shared_out);

    folded_layers += 1;
    fold_launches += launches;
    const y = try riders.reduce(s, sh, geo, down, rb.svh[2], slots, sc, rb.hidden, rows, topk, shared_out, logit_out orelse gate.?);
    defer _ = mlx.mlx_array_free(y);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    const xs = mlx.getShape(x);
    try mlx.check(mlx.mlx_reshape(&out, y, xs.ptr, xs.len, s));
    return out;
}

fn preparedOn(rb: *const Ragged) bool {
    return policy.ungatedFusedPrepared(raggedGeometry(rb, 0), raggedOverrides());
}

fn preparedOnRows(rb: *const Ragged, rows: c_int) bool {
    return policy.standalonePrepared(raggedGeometry(rb, 0), rows, raggedOverrides());
}

fn groupedOn(rb: *const Ragged) bool {
    return policy.groupedEligible(raggedGeometry(rb, 0));
}

var engaged: [2]bool = @splat(false);
/// Grouped prefill chains built: what a warm-up ran, for a test.
pub var prefill_chains: u64 = 0;

fn logEngaged(arm: enum { decode, prefill }, rb: *const Ragged, pair: usize, down: usize) void {
    if (arm == .prefill) prefill_chains += 1;
    if (engaged[@backingInt(arm)]) return;
    engaged[@backingInt(arm)] = true;
    if (@import("builtin").is_test) return;
    switch (arm) {
        .decode => log.info("[exl3-groups] decode engaged groups={d} pair classes={d} down classes={d}\n", .{ rb.count, pair, down }),
        .prefill => log.info("[exl3-groups] prefill engaged groups={d}, one GEMM per group\n", .{rb.count}),
    }
}

/// Test arms of the prepared verify chain: null follows the geometry, a value forces it.
pub var prepared_force: ?bool = null;
/// Test arm of the expert grouping: null follows the policy, 0 forces one threadgroup per slot, a bucket forces it.
pub var group_force: ?c_int = null;

var prepared_engaged: bool = false;

/// Routed SwiGLU over decode or verify rows `x` [rows, hidden] for flat u32 `slots` and `scores`
/// [rows*topk]: ONE pair and ONE down dispatch whatever the group count (a pass per group lost at
/// every count: a dispatch costs a fixed ~10 us), then the served finish reduce, folding `shared`
/// (with `gate`: the bf16 `sigmoid(gate) * shared`) as the uniform chain does.
pub fn moeDecode(s: mlx.mlx_stream, x: mlx.mlx_array, rb: *const Ragged, slots: mlx.mlx_array, scores: mlx.mlx_array, topk: c_int, out_dtype: mlx.mlx_dtype, shared: ?mlx.mlx_array, gate: ?mlx.mlx_array) !mlx.mlx_array {
    return moeDecodeClamped(s, x, rb, slots, scores, topk, out_dtype, shared, gate, 0);
}

/// `moeDecode` with the SwiGLU clamped at `limit` (0: none).
pub fn moeDecodeClamped(s: mlx.mlx_stream, x: mlx.mlx_array, rb: *const Ragged, slots: mlx.mlx_array, scores: mlx.mlx_array, topk: c_int, out_dtype: mlx.mlx_dtype, shared: ?mlx.mlx_array, gate: ?mlx.mlx_array, limit: c_int) !mlx.mlx_array {
    if (rb.prefill_only) return error.Exl3SplitBankIsPrefillOnly;
    const geo = raggedGeometry(rb, topk);
    const ov = raggedOverrides();
    if (!policy.tileMajorAdmitted(geo, ov.funnel_off)) return error.Exl3TileMajorNeedsFunnel;
    const rows = mlx.getShape(x)[0];
    var pc: [max_groups]RateClass = undefined;
    var dc: [max_groups]RateClass = undefined;
    const pair = classesOf(rb, false, &pc);
    const downs = classesOf(rb, true, &dc);
    logEngaged(.decode, rb, pair.len, downs.len);
    const need_slots = policy.standalonePrepared(geo, rows, ov);
    const nslots: c_int = if (need_slots) @intCast(mlx.mlx_array_size(slots)) else 0;
    const dp = policy.decodePolicy(.none, geo, rows, nslots, device.current(), false, ov);
    const prepared = dp.prepared;
    const group = dp.group;
    if (group > 0) kernels.logGroupedEngaged(group);
    const inner = if (prepared) blk: {
        const prep = try kernels.pairPrepare(s, x, rb.suh[0], rb.suh[1], slots, rb.hidden, nslots, topk);
        defer _ = mlx.mlx_array_free(prep);
        break :blk try pairPreparedMixed(s, prep, rb, slots, topk, pair, group);
    } else try pairMixed(s, x, rb, slots, topk, pair);
    defer for (inner) |a| {
        _ = mlx.mlx_array_free(a);
    };
    const down = if (prepared) blk: {
        const middle = try midMixed(s, inner, rb, slots, limit);
        defer _ = mlx.mlx_array_free(middle);
        prepared_engaged = true;
        break :blk try downPreparedMixed(s, middle, rb, slots, downs, group);
    } else try downMixed(s, inner, rb, slots, downs, limit);
    defer _ = mlx.mlx_array_free(down);
    return kernels.downFinishReduceWithShared(s, down, rb.svh[2], slots, scores, rb.hidden, rows, topk, out_dtype, shared, gate, false);
}

// ---- Prefill ----

/// One threadgroup (a thread per expert) builds the window table with one segment per group, group g
/// at `g * C + base_g` with room for `C + E_g` windows (C windows of all rows, plus one partial window
/// per expert), the inverse sort order, and each sorted row's expert index inside its group.
pub const GROUP_WINDOW_SOURCE: [:0]const u8 =
    \\const uint tid = uint(thread_index_in_threadgroup);
    \\const uint tg = uint(threadgroup_position_in_grid.x);
    \\const uint n = uint(count[0]), groups = uint(count[1]), experts = uint(threads_per_threadgroup.x);
    \\const uint idx = tg * experts + tid;
    \\if (idx < n) {
    \\  inverse[uint(order[idx])] = idx;
    \\  const uint eid = uint(eids[idx]);
    \\  local[idx] = eid < experts ? meta[eid * 8u + 7u] : 0u;
    \\}
    \\if (tg != 0u) return;
    \\const uint C = (n + uint(WIN) - 1u) / uint(WIN);
    \\const uint capacity = groups * C + experts;
    \\threadgroup uint counts[MAX_EXPERTS];
    \\for (uint i = tid; i < capacity; i += experts) { starts[i] = 0u; nlives[i] = 0u; }
    \\uint lo = 0u, hi = n;
    \\while (lo < hi) { uint m = (lo + hi) >> 1u; if (uint(eids[m]) < tid) lo = m + 1u; else hi = m; }
    \\const uint first = lo;
    \\hi = n;
    \\while (lo < hi) { uint m = (lo + hi) >> 1u; if (uint(eids[m]) <= tid) lo = m + 1u; else hi = m; }
    \\const uint length = lo - first;
    \\counts[tid] = (length + uint(WIN) - 1u) / uint(WIN);
    \\threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    \\const uint group_first = tid - meta[tid * 8u + 7u];
    \\uint offset = meta[tid * 8u + 3u] * C + group_first;
    \\for (uint e = group_first; e < tid; e++) offset += counts[e];
    \\for (uint i = 0u; i < counts[tid]; i++) {
    \\  starts[offset + i] = first + i * uint(WIN);
    \\  nlives[offset + i] = min(uint(WIN), length - i * uint(WIN));
    \\}
;

/// The most experts the window threadgroup holds, one thread each.
pub const PREFILL_MAX_EXPERTS: u32 = 512;

/// Pass 1 of the GPU counting sort for `experts <= PREFILL_MAX_EXPERTS`: each block of slots accumulates a
/// per-expert histogram in threadgroup memory (`experts` bucket collects any out-of-range sentinel).
pub const SORT_HIST_SOURCE: [:0]const u8 =
    \\const uint tid = uint(thread_index_in_threadgroup);
    \\const uint b = uint(threadgroup_position_in_grid.x);
    \\const uint n = params[0];
    \\const uint experts = params[1];
    \\const uint chunk = params[3];
    \\const uint stride = experts + 1u;
    \\threadgroup atomic_uint h[513];
    \\for (uint i = tid; i < stride; i += 256u) atomic_store_explicit(&h[i], 0u, memory_order_relaxed);
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\const uint lo = b * chunk;
    \\const uint hi = min(lo + chunk, n);
    \\for (uint i = lo + tid; i < hi; i += 256u) {
    \\  const uint eid = uint(slots[i]);
    \\  const uint key = eid < experts ? eid : experts;
    \\  atomic_fetch_add_explicit(&h[key], 1u, memory_order_relaxed);
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\for (uint i = tid; i < stride; i += 256u) {
    \\  hist[b * stride + i] = atomic_load_explicit(&h[i], memory_order_relaxed);
    \\}
;

/// Pass 2: scans per-block histograms into per-block scatter offsets and builds the per-group `(starts, nlives)`
/// window table in one 512-thread threadgroup using two-level simdgroup prefix sums.
pub const SORT_SCAN_SOURCE: [:0]const u8 =
    \\const uint tid = uint(thread_index_in_threadgroup);
    \\const uint sg = uint(simdgroup_index_in_threadgroup);
    \\const uint lane = uint(thread_index_in_simdgroup);
    \\const uint n = params[0];
    \\const uint experts = params[1];
    \\const uint nblocks = params[2];
    \\const uint groups = params[3];
    \\const uint win = params[4];
    \\const uint stride = experts + 1u;
    \\const uint C = (n + win - 1u) / win;
    \\const uint capacity = groups * C + experts;
    \\for (uint i = tid; i < capacity; i += 512u) { starts[i] = 0u; nlives[i] = 0u; }
    \\uint tot = 0u;
    \\if (tid < experts) {
    \\  for (uint b = 0u; b < nblocks; b++) {
    \\    const uint c = hist[b * stride + tid];
    \\    offsets[b * stride + tid] = tot;
    \\    tot += c;
    \\  }
    \\}
    \\const uint my_len = (tid < experts) ? tot : 0u;
    \\const uint my_wc = (tid < experts) ? ((my_len + win - 1u) / win) : 0u;
    \\const uint ex_len = simd_prefix_exclusive_sum(my_len);
    \\const uint ex_wc = simd_prefix_exclusive_sum(my_wc);
    \\threadgroup uint sg_len[16];
    \\threadgroup uint sg_wc[16];
    \\threadgroup uint wprefix[512];
    \\threadgroup uint total_valid[1];
    \\if (lane == 31u) {
    \\  sg_len[sg] = ex_len + my_len;
    \\  sg_wc[sg] = ex_wc + my_wc;
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\if (sg == 0u) {
    \\  const uint vl = (lane < 16u) ? sg_len[lane] : 0u;
    \\  const uint sl = simd_prefix_exclusive_sum(vl);
    \\  if (lane < 16u) sg_len[lane] = sl;
    \\  if (lane == 15u) total_valid[0] = sl + vl;
    \\  const uint vw = (lane < 16u) ? sg_wc[lane] : 0u;
    \\  const uint sw = simd_prefix_exclusive_sum(vw);
    \\  if (lane < 16u) sg_wc[lane] = sw;
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\const uint first = sg_len[sg] + ex_len;
    \\wprefix[tid] = sg_wc[sg] + ex_wc;
    \\threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    \\if (tid < experts) {
    \\  for (uint b = 0u; b < nblocks; b++) offsets[b * stride + tid] += first;
    \\  const uint group_first = tid - meta[tid * 8u + 7u];
    \\  const uint woff = meta[tid * 8u + 3u] * C + group_first + (wprefix[tid] - wprefix[group_first]);
    \\  for (uint i = 0u; i < my_wc; i++) {
    \\    starts[woff + i] = first + i * win;
    \\    nlives[woff + i] = min(win, my_len - i * win);
    \\  }
    \\}
    \\if (tid == 0u) {
    \\  uint acc = total_valid[0];
    \\  for (uint b = 0u; b < nblocks; b++) {
    \\    const uint c = hist[b * stride + experts];
    \\    offsets[b * stride + experts] = acc;
    \\    acc += c;
    \\  }
    \\}
;

/// Pass 3: scatters `(sorted, order, inverse, local)` in parallel across blocks using per-block offsets.
pub const SORT_SCATTER_SOURCE: [:0]const u8 =
    \\const uint tid = uint(thread_index_in_threadgroup);
    \\const uint b = uint(threadgroup_position_in_grid.x);
    \\const uint n = params[0];
    \\const uint experts = params[1];
    \\const uint chunk = params[3];
    \\const uint stride = experts + 1u;
    \\threadgroup atomic_uint off[513];
    \\for (uint i = tid; i < stride; i += 256u) atomic_store_explicit(&off[i], offsets[b * stride + i], memory_order_relaxed);
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\const uint lo = b * chunk;
    \\const uint hi = min(lo + chunk, n);
    \\for (uint i = lo + tid; i < hi; i += 256u) {
    \\  const uint eid = uint(slots[i]);
    \\  const uint key = eid < experts ? eid : experts;
    \\  const uint pos = atomic_fetch_add_explicit(&off[key], 1u, memory_order_relaxed);
    \\  sorted[pos] = eid;
    \\  order[pos] = int(i);
    \\  inverse[i] = pos;
    \\  local[pos] = eid < experts ? meta[eid * 8u + 7u] : 0u;
    \\}
;

var group_window_kernel: ?mlx.mlx_fast_metal_kernel = null;
var sort_hist_kernel: ?mlx.mlx_fast_metal_kernel = null;
var sort_scan_kernel: ?mlx.mlx_fast_metal_kernel = null;
var sort_scatter_kernel: ?mlx.mlx_fast_metal_kernel = null;

const GroupWindows = struct { starts: mlx.mlx_array, nlives: mlx.mlx_array, inverse: mlx.mlx_array, local: mlx.mlx_array, per_all: c_int };

const SortedWindows = struct {
    sorted: mlx.mlx_array,
    order_i: mlx.mlx_array,
    w: GroupWindows,

    fn deinit(self: *SortedWindows) void {
        for ([_]mlx.mlx_array{ self.sorted, self.order_i, self.w.starts, self.w.nlives, self.w.inverse, self.w.local }) |a| {
            if (a.ctx != null) _ = mlx.mlx_array_free(a);
        }
    }
};

/// Counting-sorts `slots` by expert id and builds `(sorted, order_i, starts, nlives, inverse, local)` in 3
/// dispatches when `slots` is u32 and `rb.experts <= PREFILL_MAX_EXPERTS`, else falls back to `argsort + groupWindows`.
fn sortAndWindows(s: mlx.mlx_stream, rb: *const Ragged, slots: mlx.mlx_array, n: c_int, win: c_int) !SortedWindows {
    if (win <= 0) return error.BadExl3Shape;
    const scope = host_side.enter(s);
    defer scope.end();
    if (n <= 0 or rb.experts == 0 or rb.experts > PREFILL_MAX_EXPERTS or mlx.mlx_array_dtype(slots) != .uint32) {
        var order = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(order);
        try mlx.check(mlx.mlx_argsort_axis(&order, slots, 0, s));
        var order_i = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(order_i);
        try mlx.check(mlx.mlx_astype(&order_i, order, .int32, s));
        var sorted = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(sorted);
        try mlx.check(mlx.mlx_take_axis(&sorted, slots, order, 0, s));
        const w = try groupWindows(s, rb, sorted, order_i, n, win);
        return .{ .sorted = sorted, .order_i = order_i, .w = w };
    }
    const experts: c_int = @intCast(rb.experts);
    const stride: c_int = experts + 1;
    const nblocks: c_int = @min(64, @max(1, @divTrunc(n + 1023, 1024)));
    const chunk: c_int = @divTrunc(n + nblocks - 1, nblocks);
    const per_all = @divTrunc(n + win - 1, win);
    const capacity = @as(c_int, @intCast(rb.count)) * per_all + experts;

    const p1 = [4]u32{ @intCast(n), @intCast(experts), @intCast(nblocks), @intCast(chunk) };
    const p2 = [5]u32{ @intCast(n), @intCast(experts), @intCast(nblocks), @intCast(rb.count), @intCast(win) };
    const p1_arr = try host_side.made(mlx.mlx_array_new_data(&p1, &.{4}, 1, .uint32));
    defer _ = mlx.mlx_array_free(p1_arr);
    const p2_arr = try host_side.made(mlx.mlx_array_new_data(&p2, &.{5}, 1, .uint32));
    defer _ = mlx.mlx_array_free(p2_arr);

    // Pass 1: per-block histograms
    const c1 = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(c1);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c1, &.{nblocks * stride}, 1, .uint32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c1, nblocks * 256, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c1, 256, 1, 1));
    const k1 = try kernels.getNamedKernel(&sort_hist_kernel, "sushi_exl3_rg_sort_hist", &.{ "slots", "params" }, &.{"hist"}, SORT_HIST_SOURCE, "");
    const ov1 = try kernels.applyOuts(s, k1, &.{ slots, p1_arr }, c1, 1);
    defer _ = mlx.mlx_vector_array_free(ov1);
    const hist = try getOut(ov1, 0);
    defer _ = mlx.mlx_array_free(hist);

    // Pass 2: prefix scan + window table
    const c2 = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(c2);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c2, &.{nblocks * stride}, 1, .uint32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c2, &.{capacity}, 1, .uint32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c2, &.{capacity}, 1, .uint32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c2, 512, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c2, 512, 1, 1));
    const k2 = try kernels.getNamedKernel(&sort_scan_kernel, "sushi_exl3_rg_sort_scan", &.{ "hist", "meta", "params" }, &.{ "offsets", "starts", "nlives" }, SORT_SCAN_SOURCE, "");
    const ov2 = try kernels.applyOuts(s, k2, &.{ hist, rb.meta, p2_arr }, c2, 3);
    defer _ = mlx.mlx_vector_array_free(ov2);
    const offsets = try getOut(ov2, 0);
    defer _ = mlx.mlx_array_free(offsets);

    var out: SortedWindows = .{
        .sorted = .{ .ctx = null },
        .order_i = .{ .ctx = null },
        .w = .{ .starts = .{ .ctx = null }, .nlives = .{ .ctx = null }, .inverse = .{ .ctx = null }, .local = .{ .ctx = null }, .per_all = per_all },
    };
    errdefer out.deinit();
    out.w.starts = try getOut(ov2, 1);
    out.w.nlives = try getOut(ov2, 2);

    // Pass 3: parallel scatter of sorted, order, inverse, local
    const c3 = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(c3);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c3, &.{n}, 1, .uint32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c3, &.{n}, 1, .int32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c3, &.{n}, 1, .uint32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c3, &.{n}, 1, .uint32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c3, nblocks * 256, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c3, 256, 1, 1));
    const k3 = try kernels.getNamedKernel(&sort_scatter_kernel, "sushi_exl3_rg_sort_scatter", &.{ "slots", "offsets", "meta", "params" }, &.{ "sorted", "order", "inverse", "local" }, SORT_SCATTER_SOURCE, "");
    const ov3 = try kernels.applyOuts(s, k3, &.{ slots, offsets, rb.meta, p1_arr }, c3, 4);
    defer _ = mlx.mlx_vector_array_free(ov3);
    out.sorted = try getOut(ov3, 0);
    out.order_i = try getOut(ov3, 1);
    out.w.inverse = try getOut(ov3, 2);
    out.w.local = try getOut(ov3, 3);
    return out;
}

/// The grid of a launch spreading `n` rows over threadgroups of `e` threads, whole threadgroups.
fn groupWindowGrid(n: c_int, e: c_int) c_int {
    const tgs: c_int = @max(1, @divTrunc(n + e - 1, e));
    return tgs * e;
}

fn groupWindows(s: mlx.mlx_stream, rb: *const Ragged, sorted: mlx.mlx_array, order: mlx.mlx_array, n: c_int, win: c_int) !GroupWindows {
    if (rb.experts > PREFILL_MAX_EXPERTS) return error.Exl3RaggedPrefillExperts;
    const per_all = @divTrunc(n + win - 1, win);
    const capacity = @as(c_int, @intCast(rb.count)) * per_all + @as(c_int, @intCast(rb.experts));
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    for (0..2) |_| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &.{capacity}, 1, .uint32));
    for (0..2) |_| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &.{n}, 1, .uint32));
    const e: c_int = @intCast(rb.experts);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, groupWindowGrid(n, e), 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, e, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "WIN", win));
    // The expert and group counts of a split bank change per chunk, so they ride in `count`, not the kernel name.
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "MAX_EXPERTS", @intCast(PREFILL_MAX_EXPERTS)));
    const nn = [2]u32{ @intCast(n), @intCast(rb.count) };
    const count = try host_side.made(mlx.mlx_array_new_data(&nn, &.{2}, 1, .uint32));
    defer _ = mlx.mlx_array_free(count);
    const kernel = try kernels.getNamedKernel(&group_window_kernel, "sushi_exl3_rg_windows", &.{ "eids", "order", "count", "meta" }, &.{ "starts", "nlives", "inverse", "local" }, GROUP_WINDOW_SOURCE, "");
    const ov = try kernels.applyOuts(s, kernel, &.{ sorted, order, count, rb.meta }, cfg, 4);
    defer _ = mlx.mlx_vector_array_free(ov);
    var out: GroupWindows = .{ .starts = .{ .ctx = null }, .nlives = .{ .ctx = null }, .inverse = .{ .ctx = null }, .local = .{ .ctx = null }, .per_all = per_all };
    errdefer for ([_]mlx.mlx_array{ out.starts, out.nlives, out.inverse, out.local }) |a| {
        if (a.ctx != null) _ = mlx.mlx_array_free(a);
    };
    out.starts = try getOut(ov, 0);
    out.nlives = try getOut(ov, 1);
    out.inverse = try getOut(ov, 2);
    out.local = try getOut(ov, 3);
    return out;
}

/// Planes a combine dispatch reads at most: Metal binds 31 buffers.
pub const COMBINE_PLANES: usize = 24;
var combine_kernels: [2]?mlx.mlx_fast_metal_kernel = @splat(null);

/// Each sorted row of `planes` (group `first + i`'s GEMM output, valid on its own rows only), or of
/// `prev` for a row of a group before `first`.
pub fn combineSource(alloc: std.mem.Allocator, planes: usize, chained: bool) ![:0]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(alloc);
    try out.appendSlice(alloc,
        \\const uint i = thread_position_in_grid.x;
        \\const uint row = thread_position_in_grid.y;
        \\if (i >= uint(DIM) / 4u) return;
        \\const uint eid = uint(eids[row]);
        \\if (eid >= uint(meta_shape[0]) / 8u) return;
        \\const uint g = meta[eid * 8u + 3u];
        \\const size_t at = (size_t)row * (uint(DIM) / 4u) + i;
        \\
    );
    if (chained) try out.appendSlice(alloc, "if (g < uint(FIRST)) { ((device half4 *)y)[at] = ((const device half4 *)prev)[at]; return; }\n");
    try out.appendSlice(alloc, "switch (g - uint(FIRST)) {\n");
    for (0..planes) |p| try out.print(alloc, "case {d}u: ((device half4 *)y)[at] = ((const device half4 *)p{d})[at]; break;\n", .{ p, p });
    try out.appendSlice(alloc, "default: break;\n}\n");
    return out.toOwnedSliceSentinel(alloc, 0);
}

const PLANE_NAMES = blk: {
    var names: [COMBINE_PLANES][*:0]const u8 = undefined;
    for (&names, 0..) |*n, i| n.* = std.fmt.comptimePrint("p{d}", .{i});
    break :blk names;
};

var combine_launches: usize = 0;

/// Combine chains run so far; a test seam.
pub fn combineCount() usize {
    return combine_launches;
}

fn combine(s: mlx.mlx_stream, planes: []const mlx.mlx_array, sorted: mlx.mlx_array, meta: mlx.mlx_array) !mlx.mlx_array {
    combine_launches += 1;
    const sh = mlx.getShape(planes[0]);
    var prev: ?mlx.mlx_array = null;
    defer if (prev) |p| {
        _ = mlx.mlx_array_free(p);
    };
    var first: usize = 0;
    while (true) {
        const m = @min(COMBINE_PLANES, planes.len - first);
        const chained = prev != null;
        const slot = &combine_kernels[@intFromBool(chained)];
        // Every dispatch binds all COMBINE_PLANES planes (the last real one repeated, its cases never reached), so the
        // source and the library are one per chain position whatever the group count.
        const kernel = slot.* orelse blk: {
            const alloc = std.heap.page_allocator;
            const src = try combineSource(alloc, COMBINE_PLANES, chained);
            defer alloc.free(src);
            const name = try std.fmt.allocPrintSentinel(alloc, "sushi_exl3_rg_combine{s}", .{if (chained) "_chained" else ""}, 0);
            defer alloc.free(name);
            var ins: [COMBINE_PLANES + 3][*:0]const u8 = undefined;
            ins[0] = "eids";
            ins[1] = "meta";
            var k: usize = 2;
            if (chained) {
                ins[k] = "prev";
                k += 1;
            }
            @memcpy(ins[k..][0..COMBINE_PLANES], PLANE_NAMES[0..COMBINE_PLANES]);
            break :blk try kernels.getNamedKernel(slot, name.ptr, ins[0 .. k + COMBINE_PLANES], &.{"y"}, src, "");
        };
        const cfg = mlx.mlx_fast_metal_kernel_config_new();
        defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, sh.ptr, sh.len, .float16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, @divExact(sh[1], 4), sh[0], 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, @min(256, @divExact(sh[1], 4)), 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "DIM", sh[1]));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "FIRST", @intCast(first)));
        var ins: [COMBINE_PLANES + 3]mlx.mlx_array = undefined;
        ins[0] = sorted;
        ins[1] = meta;
        var k: usize = 2;
        if (prev) |p| {
            ins[k] = p;
            k += 1;
        }
        @memcpy(ins[k..][0..m], planes[first..][0..m]);
        for (ins[k + m .. k + COMBINE_PLANES]) |*pad| pad.* = planes[first + m - 1];
        const ov = try kernels.applyOuts(s, kernel, ins[0 .. k + COMBINE_PLANES], cfg, 1);
        defer _ = mlx.mlx_vector_array_free(ov);
        const y = try getOut(ov, 0);
        first += m;
        if (first == planes.len) return y;
        if (prev) |p| _ = mlx.mlx_array_free(p);
        prev = y;
    }
}

/// Makes the combine kernel's pipeline for planes of `dim` columns on one row of zeros: the kernel is keyed by `dim` and
/// the dispatch's position in a chain, never by rows, so a warm need not run a prefill chain to have it.
pub fn warmCombine(s: mlx.mlx_stream, dim: c_int) !void {
    var plane = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(plane);
    try mlx.check(mlx.mlx_zeros(&plane, &[_]c_int{ 1, dim }, 2, .float16, s));
    var eids = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(eids);
    try mlx.check(mlx.mlx_zeros(&eids, &[_]c_int{1}, 1, .uint32, s));
    var meta = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(meta);
    try mlx.check(mlx.mlx_zeros(&meta, &[_]c_int{8}, 1, .uint32, s));
    const y = try combine(s, &.{ plane, plane }, eids, meta);
    defer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_array_eval(y));
}

/// The gate and up GEMM planes of each pool of a prefill chain (`moePrefillEarly`), for a caller that starts a group's
/// GEMMs as soon as its experts land. The caller frees them.
pub const EarlyPlanes = struct {
    gate: [max_groups]mlx.mlx_array = @splat(.{ .ctx = null }),
    up: [max_groups]mlx.mlx_array = @splat(.{ .ctx = null }),

    pub fn deinit(self: *EarlyPlanes) void {
        for ([_][]mlx.mlx_array{ &self.gate, &self.up }) |set| for (set) |*a| freeHandle(a);
    }

    /// Queues on the GPU the planes of every pool of `rb` drawn from rate group `group`, without waiting.
    pub fn start(self: *const EarlyPlanes, rb: *const Ragged, group: usize) !void {
        var pick: [2 * max_groups]mlx.mlx_array = undefined;
        var n: usize = 0;
        for (0..rb.count) |p| {
            if (rb.origin[p] != group) continue;
            for ([_]mlx.mlx_array{ self.gate[p], self.up[p] }) |a| if (a.ctx != null) {
                pick[n] = a;
                n += 1;
            };
        }
        if (n == 0) return;
        const vec = mlx.mlx_vector_array_new_data(&pick, n);
        defer _ = mlx.mlx_vector_array_free(vec);
        try mlx.check(mlx.mlx_async_eval(vec));
    }
};

/// Planes a direct consumer binds: one per rate group, valid on that group's rows only.
pub const DIRECT_PLANES: usize = 6;

const GroupPlanes = struct {
    arr: [max_groups]mlx.mlx_array = undefined,
    made: usize = 0,

    fn deinit(self: *GroupPlanes) void {
        for (self.arr[0..self.made]) |a| {
            _ = mlx.mlx_array_free(a);
        }
        self.made = 0;
    }

    /// The planes padded to `DIRECT_PLANES` by repeating the last, whose cases a consumer never reaches.
    fn bound(self: *const GroupPlanes) [DIRECT_PLANES]mlx.mlx_array {
        var out: [DIRECT_PLANES]mlx.mlx_array = undefined;
        for (&out, 0..) |*o, i| o.* = self.arr[@min(i, self.made - 1)];
        return out;
    }
};

const PrepAct = union(enum) {
    f16: mlx.mlx_array,
    i8: kernels.PreparedI8,

    fn deinit(self: *PrepAct) void {
        switch (self.*) {
            .f16 => |a| _ = mlx.mlx_array_free(a),
            .i8 => |*p| p.deinit(),
        }
    }

    fn isOurs(self: PrepAct) bool {
        return switch (self) {
            .f16 => |a| mlx.engine.isOurs(a),
            .i8 => |p| mlx.engine.isOurs(p.q),
        };
    }
};

pub fn rateGroupsInt8Serves(rb: *const Ragged, dec: exl3.Decode) bool {
    if (!kernels.int8MoeActive()) return false;
    if (@rem(rb.hidden, 128) != 0 or @rem(rb.inter, 128) != 0) return false;
    for (0..rb.count) |g| {
        if (!kernels.int8NaxServes(dec, .{ .n = rb.rates[g][0] }, rb.inter) or
            !kernels.int8NaxServes(dec, .{ .n = rb.rates[g][1] }, rb.inter) or
            !kernels.int8NaxServes(dec, .{ .n = rb.rates[g][2] }, rb.hidden)) return false;
    }
    return true;
}

/// One pool's GEMM plane of projection `pi`, over the pool's own window segment and bank view.
fn gemmPlaneOf(s: mlx.mlx_stream, x: PrepAct, rb: *const Ragged, pi: usize, g: usize, w: *const GroupWindows, win: c_int) !mlx.mlx_array {
    return gemmPlaneOn(s, x, rb, pi, g, w, win, null);
}

/// `gemmPlaneOf`, its rows written over `into` where one is given (the plane the groups before wrote).
fn gemmPlaneOn(s: mlx.mlx_stream, x: PrepAct, rb: *const Ragged, pi: usize, g: usize, w: *const GroupWindows, win: c_int, into: ?mlx.mlx_array) !mlx.mlx_array {
    const lo: c_int = @as(c_int, @intCast(g)) * w.per_all + @as(c_int, @intCast(rb.base[g]));
    const len = w.per_all + @as(c_int, @intCast(rb.experts_of[g]));
    var starts = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(starts);
    try mlx.check(mlx.mlx_slice(&starts, w.starts, &[_]c_int{lo}, 1, &[_]c_int{lo + len}, 1, &[_]c_int{1}, 1, s));
    var nlives = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(nlives);
    try mlx.check(mlx.mlx_slice(&nlives, w.nlives, &[_]c_int{lo}, 1, &[_]c_int{lo + len}, 1, &[_]c_int{1}, 1, s));
    const trellis = projOf(rb.views[g], pi).trellis;
    const tab: kernels.WindowTable = .{ .starts = starts, .nlives = nlives, .nwin = len };
    const order: kernels.TileOrder = if (rb.tile_major) .tile_major else .pack;
    return switch (x) {
        .f16 => |a| if (into) |t|
            kernels.innerGemmSortedTableOrderedInto(s, a, trellis, w.local, win, true, tab, order, t)
        else
            kernels.innerGemmSortedTableOrdered(s, a, trellis, w.local, win, true, tab, order),
        .i8 => |p| if (into) |t|
            kernels.innerGemmSortedTableOrderedI8Into(s, p, trellis, w.local, win, true, tab, order, t)
        else
            kernels.innerGemmSortedTableOrderedI8(s, p, trellis, w.local, win, true, tab, order),
    };
}

/// One projection's GEMM, once per group. `keep` takes a handle to each group's plane.
fn gemmPlanes(s: mlx.mlx_stream, x: PrepAct, rb: *const Ragged, pi: usize, w: *const GroupWindows, win: c_int, keep: ?*[max_groups]mlx.mlx_array) !GroupPlanes {
    var planes: GroupPlanes = .{};
    errdefer planes.deinit();
    for (0..rb.count) |g| {
        planes.arr[g] = try gemmPlaneOf(s, x, rb, pi, g, w, win);
        planes.made += 1;
        if (keep) |k| {
            k[g] = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_array_set(&k[g], planes.arr[g]));
        }
    }
    return planes;
}

/// `gemmPlanes` combined into one plane. On the engine each group writes its own rows over the first group's plane, so
/// one plane is held, never a plane a group and a combine of them (`gemmPlaneOn`); the bytes are the combine's.
fn groupedGemm(s: mlx.mlx_stream, x: PrepAct, rb: *const Ragged, pi: usize, sorted: mlx.mlx_array, w: *const GroupWindows, win: c_int, keep: ?*[max_groups]mlx.mlx_array) !mlx.mlx_array {
    if (keep == null and rb.count > 1 and x.isOurs()) {
        // The first group's plane is made as the others write it, so the groups' GEMMs run side by side.
        var plane = try gemmPlaneOn(s, x, rb, pi, 0, w, win, .{ .ctx = null });
        errdefer _ = mlx.mlx_array_free(plane);
        for (1..rb.count) |g| {
            const next = try gemmPlaneOn(s, x, rb, pi, g, w, win, plane);
            _ = mlx.mlx_array_free(plane);
            plane = next;
        }
        return plane;
    }
    var planes = try gemmPlanes(s, x, rb, pi, w, win, keep);
    defer planes.deinit();
    return combinedPlane(s, &planes, sorted, rb);
}

/// The planes of `groupedGemm` combined into one, the single plane as it is.
fn combinedPlane(s: mlx.mlx_stream, planes: *GroupPlanes, sorted: mlx.mlx_array, rb: *const Ragged) !mlx.mlx_array {
    if (planes.made == 1) {
        planes.made = 0;
        return planes.arr[0];
    }
    return combine(s, planes.arr[0..planes.made], sorted, rb.meta);
}

/// Where a prefill chain gets its bank and its gate and up planes: from a bank already filled, or read stage by stage
/// as the chain asks (`FillStages`), each group's GEMMs handed to the GPU as its experts land.
const PlaneSource = union(enum) {
    filled: struct { rb: *const Ragged, early: ?*EarlyPlanes },
    staged: FillStages,

    fn bank(self: PlaneSource) !*const Ragged {
        return switch (self) {
            .filled => |f| f.rb,
            .staged => |st| st.scales(st.ctx),
        };
    }

    /// The gate and up planes of every pool, uncombined. Frees `xg`/`xu` as soon as each GEMM finishes.
    fn gateUp(self: PlaneSource, s: mlx.mlx_stream, rb: *const Ragged, xg: *?PrepAct, xu: *?PrepAct, w: *const GroupWindows, win: c_int) !GateUp {
        switch (self) {
            .filled => |f| {
                var gate = try gemmPlanes(s, xg.*.?, rb, 0, w, win, if (f.early) |e| &e.gate else null);
                errdefer gate.deinit();
                xg.*.?.deinit();
                xg.* = null;
                const up = try gemmPlanes(s, xu.*.?, rb, 1, w, win, if (f.early) |e| &e.up else null);
                xu.*.?.deinit();
                xu.* = null;
                return .{ .gate = gate, .up = up };
            },
            .staged => |st| {
                const res = try gateUpStaged(s, xg.*.?, xu.*.?, rb, w, win, st);
                xg.*.?.deinit();
                xg.* = null;
                xu.*.?.deinit();
                xu.* = null;
                return res;
            },
        }
    }

    /// The gate and up planes, each combined into one. Frees `xg`/`xu` as soon as each GEMM finishes.
    fn gateUpCombined(self: PlaneSource, s: mlx.mlx_stream, rb: *const Ragged, xg: *?PrepAct, xu: *?PrepAct, sorted: mlx.mlx_array, w: *const GroupWindows, win: c_int) !struct { gate: mlx.mlx_array, up: mlx.mlx_array } {
        switch (self) {
            .filled => |f| {
                const g = try groupedGemm(s, xg.*.?, rb, 0, sorted, w, win, if (f.early) |e| &e.gate else null);
                errdefer _ = mlx.mlx_array_free(g);
                xg.*.?.deinit();
                xg.* = null;
                const u = try groupedGemm(s, xu.*.?, rb, 1, sorted, w, win, if (f.early) |e| &e.up else null);
                xu.*.?.deinit();
                xu.* = null;
                return .{ .gate = g, .up = u };
            },
            .staged => |st| {
                var planes = try gateUpStaged(s, xg.*.?, xu.*.?, rb, w, win, st);
                xg.*.?.deinit();
                xg.* = null;
                xu.*.?.deinit();
                xu.* = null;
                defer planes.gate.deinit();
                defer planes.up.deinit();
                const g = try combinedPlane(s, &planes.gate, sorted, rb);
                errdefer _ = mlx.mlx_array_free(g);
                return .{ .gate = g, .up = try combinedPlane(s, &planes.up, sorted, rb) };
            },
        }
    }
};

const GateUp = struct { gate: GroupPlanes, up: GroupPlanes };

/// Routed SwiGLU over prefill rows `x` [rows, hidden]: the served prefill chain (token prepare, gate
/// and up GEMMs, SwiGLU mid, down GEMM, inverse-indexed finish) with each GEMM run once per group.
pub fn moePrefill(s: mlx.mlx_stream, x: mlx.mlx_array, rb: *const Ragged, slots: mlx.mlx_array, scores: mlx.mlx_array, topk: c_int) !mlx.mlx_array {
    return moePrefillClamped(s, x, rb, slots, scores, topk, 0);
}

/// `moePrefill` with the SwiGLU clamped at `limit` (0: none).
pub fn moePrefillClamped(s: mlx.mlx_stream, x: mlx.mlx_array, rb: *const Ragged, slots: mlx.mlx_array, scores: mlx.mlx_array, topk: c_int, limit: c_int) !mlx.mlx_array {
    return moePrefillEarly(s, x, rb, slots, scores, topk, limit, null);
}

/// `moePrefillClamped`, keeping each pool's gate and up planes in `early`.
pub fn moePrefillEarly(s: mlx.mlx_stream, x: mlx.mlx_array, rb: *const Ragged, slots: mlx.mlx_array, scores: mlx.mlx_array, topk: c_int, limit: c_int, early: ?*EarlyPlanes) !mlx.mlx_array {
    return moePrefillFrom(s, x, .{ .filled = .{ .rb = rb, .early = early } }, slots, scores, topk, limit, null);
}

/// `moePrefillEarly` returning its routed sum in `out_dtype` (the finish's reduce writes it, as the decode chain's
/// does): f32 lets a caller that adds several routes' sums (a route split into expert groups) round once.
pub fn moePrefillEarlyTo(s: mlx.mlx_stream, x: mlx.mlx_array, rb: *const Ragged, slots: mlx.mlx_array, scores: mlx.mlx_array, topk: c_int, limit: c_int, early: ?*EarlyPlanes, out_dtype: mlx.mlx_dtype) !mlx.mlx_array {
    return moePrefillFrom(s, x, .{ .filled = .{ .rb = rb, .early = early } }, slots, scores, topk, limit, out_dtype);
}

/// `moePrefillEarly` with the fill read group by group (`FillStages`), as `moePrefillSharedFusedStaged`.
pub fn moePrefillStaged(s: mlx.mlx_stream, x: mlx.mlx_array, slots: mlx.mlx_array, scores: mlx.mlx_array, topk: c_int, limit: c_int, stages: FillStages) !mlx.mlx_array {
    return moePrefillFrom(s, x, .{ .staged = stages }, slots, scores, topk, limit, null);
}

/// `out_dtype` null: the routed sum in x's dtype.
fn moePrefillFrom(s: mlx.mlx_stream, x: mlx.mlx_array, src: PlaneSource, slots: mlx.mlx_array, scores: mlx.mlx_array, topk: c_int, limit: c_int, out_dtype: ?mlx.mlx_dtype) !mlx.mlx_array {
    const rb = try src.bank();
    const rows = mlx.getShape(x)[0];
    const n = rows * topk;
    logEngaged(.prefill, rb, 0, 0);
    const use_i8 = rateGroupsInt8Serves(rb, kernels.activeDecode());
    const win = if (use_i8) kernels.GEMM_I8_WINDOW_MAX_ROWS else kernels.gemmWindowRows();
    var sw = try sortAndWindows(s, rb, slots, n, win);
    defer sw.deinit();
    var prep0: ?PrepAct = null;
    var prep1: ?PrepAct = null;
    if (use_i8) {
        const prep = try kernels.pairPrepareFromTokensI8(s, x, rb.suh[0], rb.suh[1], sw.sorted, sw.order_i, rb.hidden, n, topk);
        prep0 = .{ .i8 = prep.gate };
        prep1 = .{ .i8 = prep.up };
    } else {
        const prep = try kernels.pairPrepareFromTokens(s, x, rb.suh[0], rb.suh[1], sw.sorted, sw.order_i, rb.hidden, n, topk);
        prep0 = .{ .f16 = prep[0] };
        prep1 = .{ .f16 = prep[1] };
    }
    defer if (prep0) |*a| a.deinit();
    defer if (prep1) |*a| a.deinit();
    const gu = try src.gateUpCombined(s, rb, &prep0, &prep1, sw.sorted, &sw.w, win);
    var gu_gate: ?mlx.mlx_array = gu.gate;
    var gu_up: ?mlx.mlx_array = gu.up;
    defer if (gu_gate) |a| {
        _ = mlx.mlx_array_free(a);
    };
    defer if (gu_up) |a| {
        _ = mlx.mlx_array_free(a);
    };
    var mid: ?PrepAct = if (use_i8)
        .{ .i8 = try kernels.midSwigluPrepWithLimitI8(s, gu_gate.?, gu_up.?, rb.svh[0], rb.svh[1], rb.suh[2], sw.sorted, rb.inter, n, limit) }
    else
        .{ .f16 = try kernels.midSwigluPrepWithLimit(s, gu_gate.?, gu_up.?, rb.svh[0], rb.svh[1], rb.suh[2], sw.sorted, rb.inter, n, limit) };
    _ = mlx.mlx_array_free(gu_gate.?);
    gu_gate = null;
    _ = mlx.mlx_array_free(gu_up.?);
    gu_up = null;
    defer if (mid) |*a| a.deinit();
    const d = try groupedGemm(s, mid.?, rb, 2, sw.sorted, &sw.w, win, null);
    mid.?.deinit();
    mid = null;
    defer _ = mlx.mlx_array_free(d);
    return sorted_windows.finishSortedInverse(s, d, sw.w.inverse, rb.svh[2], slots, scores, rb.hidden, rows, topk, out_dtype orelse mlx.mlx_array_dtype(x));
}

// ---- Prefill with the shared expert riding the routed launches ----

/// Assigns `ptr` the plane `name{pg}`: the first plane, then one override per further group.
fn planePick(comptime ptr: []const u8, comptime name: []const u8) []const u8 {
    comptime var out: []const u8 = ptr ++ " = " ++ name ++ "0;\n";
    inline for (1..DIRECT_PLANES) |i| {
        const k = std.fmt.comptimePrint("{d}", .{i});
        out = out ++ "if (pg == " ++ k ++ "u) " ++ ptr ++ " = " ++ name ++ k ++ ";\n";
    }
    return out;
}

fn planeNames(comptime name: []const u8) [DIRECT_PLANES][*:0]const u8 {
    comptime var out: [DIRECT_PLANES][*:0]const u8 = undefined;
    inline for (&out, 0..) |*o, i| o.* = std.fmt.comptimePrint("{s}{d}", .{ name, i });
    return out;
}

/// Multi-row (4 SGs x 8 rows = 32 rows/TG) `TOKEN_PAIR_PREPARE_SOURCE` caching `suhg`/`suhu` across
/// consecutive sorted slots of the same expert; bit-exact with the 1-row body.
pub const PREFILL_PAIR_PREP_SOURCE: [:0]const u8 =
    \\const uint block = uint(threadgroup_position_in_grid.x);
    \\const uint sg = uint(simdgroup_index_in_threadgroup);
    \\const ushort lane = thread_index_in_simdgroup;
    \\const uint nslots = uint(slots_shape[0]);
    \\const uint base = block * 128u;
    \\const uint slot0 = uint(threadgroup_position_in_grid.y) * 32u + sg;
    \\const float sc = 0.08838834764831845f;
    \\uint prev_eid = 0xffffffffu;
    \\float4 shg = 0.0f;
    \\float4 shu = 0.0f;
    \\for (uint r = 0u; r < 8u; r++) {
    \\  const uint slot = slot0 + r * 4u;
    \\  if (slot >= nslots) break;
    \\  const uint eid = uint(slots[slot]);
    \\  if (eid >= uint(suhg_shape[0])) continue;
    \\  if (eid != prev_eid) {
    \\    prev_eid = eid;
    \\    const size_t sb = (size_t)eid * (size_t)(IDIM) + base;
    \\    shg = float4(float(suhg[sb + lane]), float(suhg[sb + lane + 32u]), float(suhg[sb + lane + 64u]), float(suhg[sb + lane + 96u]));
    \\    shu = float4(float(suhu[sb + lane]), float(suhu[sb + lane + 32u]), float(suhu[sb + lane + 64u]), float(suhu[sb + lane + 96u]));
    \\  }
    \\  const uint orig = uint(order[slot]);
    \\  const uint row = orig / uint(TOPK);
    \\  const size_t xb = (size_t)row * (size_t)(IDIM) + base;
    \\  const size_t yb = (size_t)slot * (size_t)(IDIM) + base;
    \\  const float x0 = float(x[xb + lane]);
    \\  const float x1 = float(x[xb + lane + 32u]);
    \\  const float x2 = float(x[xb + lane + 64u]);
    \\  const float x3 = float(x[xb + lane + 96u]);
    \\  float4 v = float4(x0 * shg.x, x1 * shg.y, x2 * shg.z, x3 * shg.w);
    \\  for (ushort bit = 1u; bit <= 16u; bit <<= 1u) {
    \\    const float p0 = simd_shuffle_xor(v.x, bit);
    \\    const float p1 = simd_shuffle_xor(v.y, bit);
    \\    const float p2 = simd_shuffle_xor(v.z, bit);
    \\    const float p3 = simd_shuffle_xor(v.w, bit);
    \\    const bool lower = (lane & bit) == 0u;
    \\    v.x = lower ? v.x + p0 : p0 - v.x;
    \\    v.y = lower ? v.y + p1 : p1 - v.y;
    \\    v.z = lower ? v.z + p2 : p2 - v.z;
    \\    v.w = lower ? v.w + p3 : p3 - v.w;
    \\  }
    \\  float s0 = v.x + v.y;
    \\  float s1 = v.x - v.y;
    \\  float s2 = v.z + v.w;
    \\  float s3 = v.z - v.w;
    \\  yg[yb + lane] = half((s0 + s2) * sc);
    \\  yg[yb + lane + 32u] = half((s1 + s3) * sc);
    \\  yg[yb + lane + 64u] = half((s0 - s2) * sc);
    \\  yg[yb + lane + 96u] = half((s1 - s3) * sc);
    \\  v = float4(x0 * shu.x, x1 * shu.y, x2 * shu.z, x3 * shu.w);
    \\  for (ushort bit = 1u; bit <= 16u; bit <<= 1u) {
    \\    const float p0 = simd_shuffle_xor(v.x, bit);
    \\    const float p1 = simd_shuffle_xor(v.y, bit);
    \\    const float p2 = simd_shuffle_xor(v.z, bit);
    \\    const float p3 = simd_shuffle_xor(v.w, bit);
    \\    const bool lower = (lane & bit) == 0u;
    \\    v.x = lower ? v.x + p0 : p0 - v.x;
    \\    v.y = lower ? v.y + p1 : p1 - v.y;
    \\    v.z = lower ? v.z + p2 : p2 - v.z;
    \\    v.w = lower ? v.w + p3 : p3 - v.w;
    \\  }
    \\  s0 = v.x + v.y;
    \\  s1 = v.x - v.y;
    \\  s2 = v.z + v.w;
    \\  s3 = v.z - v.w;
    \\  yu[yb + lane] = half((s0 + s2) * sc);
    \\  yu[yb + lane + 32u] = half((s1 + s3) * sc);
    \\  yu[yb + lane + 64u] = half((s0 - s2) * sc);
    \\  yu[yb + lane + 96u] = half((s1 - s3) * sc);
    \\}
;

pub const SHARED_PREFILL_PREP_SOURCE: [:0]const u8 = kernels.metalReplaceFound(PREFILL_PAIR_PREP_SOURCE, "const uint orig = uint(order[slot]);", "const uint orig = slot;");

pub const PREFILL_PAIR_PREP_I8_SOURCE: [:0]const u8 = kernels.metalReplaceFound(
    kernels.metalReplaceFound(
        kernels.metalReplaceFound(
            PREFILL_PAIR_PREP_SOURCE,
            \\  const float x0 = float(x[xb + lane]);
            \\  const float x1 = float(x[xb + lane + 32u]);
            \\  const float x2 = float(x[xb + lane + 64u]);
            \\  const float x3 = float(x[xb + lane + 96u]);
            ,
            kernels.i8Load4Block("x_pre"),
        ),
        \\  yg[yb + lane] = half((s0 + s2) * sc);
        \\  yg[yb + lane + 32u] = half((s1 + s3) * sc);
        \\  yg[yb + lane + 64u] = half((s0 - s2) * sc);
        \\  yg[yb + lane + 96u] = half((s1 - s3) * sc);
        ,
        kernels.i8QuantBlock("yg", "yg_s", "g", "IDIM", "yb", "x_pre"),
    ),
    \\  yu[yb + lane] = half((s0 + s2) * sc);
    \\  yu[yb + lane + 32u] = half((s1 + s3) * sc);
    \\  yu[yb + lane + 64u] = half((s0 - s2) * sc);
    \\  yu[yb + lane + 96u] = half((s1 - s3) * sc);
    ,
    kernels.i8QuantBlock("yu", "yu_s", "u", "IDIM", "yb", "x_pre"),
);

pub const SHARED_PREFILL_PREP_I8_SOURCE: [:0]const u8 = kernels.metalReplaceFound(PREFILL_PAIR_PREP_I8_SOURCE, "const uint orig = uint(order[slot]);", "const uint orig = slot;");

/// Multi-row (4 SGs x 8 rows = 32 rows/TG) `MID_PLANES_SOURCE` caching `svhg`/`svhu`/`suhd` and
/// plane pointers across consecutive sorted slots of the same expert; bit-exact with `MID_PLANES_SOURCE`.
pub const MID_PLANES_MULTI_SOURCE: [:0]const u8 =
    \\const uint block = uint(threadgroup_position_in_grid.x);
    \\const uint sg = uint(simdgroup_index_in_threadgroup);
    \\const ushort lane = thread_index_in_simdgroup;
    \\const uint nslots = uint(slots_shape[0]);
    \\const uint base = block * 128u;
    \\const uint slot0 = uint(threadgroup_position_in_grid.y) * 32u + sg;
    \\const float sc = 0.08838834764831845f;
    \\uint prev_eid = 0xffffffffu;
    \\float4 shg = 0.0f;
    \\float4 shu = 0.0f;
    \\float4 shd = 0.0f;
    \\const device half *ig = ig0;
    \\const device half *iu = iu0;
    \\for (uint r = 0u; r < 8u; r++) {
    \\  const uint slot = slot0 + r * 4u;
    \\  if (slot >= nslots) break;
    \\  const uint eid = uint(slots[slot]);
    \\  if (eid >= uint(svhg_shape[0])) continue;
    \\  if (eid != prev_eid) {
    \\    prev_eid = eid;
    \\    const uint pg = meta[eid * 8u + 3u];
    \\
++ planePick("ig", "ig") ++ planePick("iu", "iu") ++
    \\    const size_t sb = (size_t)eid * (size_t)(ODIM) + base;
    \\    shg = float4(float(svhg[sb + lane]), float(svhg[sb + lane + 32u]), float(svhg[sb + lane + 64u]), float(svhg[sb + lane + 96u]));
    \\    shu = float4(float(svhu[sb + lane]), float(svhu[sb + lane + 32u]), float(svhu[sb + lane + 64u]), float(svhu[sb + lane + 96u]));
    \\    shd = float4(float(suhd[sb + lane]), float(suhd[sb + lane + 32u]), float(suhd[sb + lane + 64u]), float(suhd[sb + lane + 96u]));
    \\  }
    \\  const size_t xb = (size_t)slot * (size_t)(ODIM) + base;
    \\  float4 v = float4(float(ig[xb + lane]), float(ig[xb + lane + 32u]), float(ig[xb + lane + 64u]), float(ig[xb + lane + 96u]));
    \\  for (ushort bit = 1u; bit <= 16u; bit <<= 1u) {
    \\    const float p0 = simd_shuffle_xor(v.x, bit);
    \\    const float p1 = simd_shuffle_xor(v.y, bit);
    \\    const float p2 = simd_shuffle_xor(v.z, bit);
    \\    const float p3 = simd_shuffle_xor(v.w, bit);
    \\    const bool lower = (lane & bit) == 0u;
    \\    v.x = lower ? v.x + p0 : p0 - v.x;
    \\    v.y = lower ? v.y + p1 : p1 - v.y;
    \\    v.z = lower ? v.z + p2 : p2 - v.z;
    \\    v.w = lower ? v.w + p3 : p3 - v.w;
    \\  }
    \\  float s0 = v.x + v.y;
    \\  float s1 = v.x - v.y;
    \\  float s2 = v.z + v.w;
    \\  float s3 = v.z - v.w;
    \\  float g0 = (s0 + s2) * sc * shg.x;
    \\  float g1 = (s1 + s3) * sc * shg.y;
    \\  float g2 = (s0 - s2) * sc * shg.z;
    \\  float g3 = (s1 - s3) * sc * shg.w;
    \\  v = float4(float(iu[xb + lane]), float(iu[xb + lane + 32u]), float(iu[xb + lane + 64u]), float(iu[xb + lane + 96u]));
    \\  for (ushort bit = 1u; bit <= 16u; bit <<= 1u) {
    \\    const float p0 = simd_shuffle_xor(v.x, bit);
    \\    const float p1 = simd_shuffle_xor(v.y, bit);
    \\    const float p2 = simd_shuffle_xor(v.z, bit);
    \\    const float p3 = simd_shuffle_xor(v.w, bit);
    \\    const bool lower = (lane & bit) == 0u;
    \\    v.x = lower ? v.x + p0 : p0 - v.x;
    \\    v.y = lower ? v.y + p1 : p1 - v.y;
    \\    v.z = lower ? v.z + p2 : p2 - v.z;
    \\    v.w = lower ? v.w + p3 : p3 - v.w;
    \\  }
    \\  s0 = v.x + v.y;
    \\  s1 = v.x - v.y;
    \\  s2 = v.z + v.w;
    \\  s3 = v.z - v.w;
    \\  float u0 = (s0 + s2) * sc * shu.x;
    \\  float u1 = (s1 + s3) * sc * shu.y;
    \\  float u2 = (s0 - s2) * sc * shu.z;
    \\  float u3 = (s1 - s3) * sc * shu.w;
    \\  if constexpr (CLAMP_LIMIT > 0) {
    \\    g0 = min(g0, float(CLAMP_LIMIT)); g1 = min(g1, float(CLAMP_LIMIT));
    \\    g2 = min(g2, float(CLAMP_LIMIT)); g3 = min(g3, float(CLAMP_LIMIT));
    \\    u0 = clamp(u0, -float(CLAMP_LIMIT), float(CLAMP_LIMIT));
    \\    u1 = clamp(u1, -float(CLAMP_LIMIT), float(CLAMP_LIMIT));
    \\    u2 = clamp(u2, -float(CLAMP_LIMIT), float(CLAMP_LIMIT));
    \\    u3 = clamp(u3, -float(CLAMP_LIMIT), float(CLAMP_LIMIT));
    \\  }
    \\  const float ysig0 = 1 / (1 + exp(abs(g0)));
    \\  const float ysig1 = 1 / (1 + exp(abs(g1)));
    \\  const float ysig2 = 1 / (1 + exp(abs(g2)));
    \\  const float ysig3 = 1 / (1 + exp(abs(g3)));
    \\  const float sig0 = (g0 < 0) ? ysig0 : 1 - ysig0;
    \\  const float sig1 = (g1 < 0) ? ysig1 : 1 - ysig1;
    \\  const float sig2 = (g2 < 0) ? ysig2 : 1 - ysig2;
    \\  const float sig3 = (g3 < 0) ? ysig3 : 1 - ysig3;
    \\  const float silu0 = g0 * sig0;
    \\  const float silu1 = g1 * sig1;
    \\  const float silu2 = g2 * sig2;
    \\  const float silu3 = g3 * sig3;
    \\  const float h0 = silu0 * u0;
    \\  const float h1 = silu1 * u1;
    \\  const float h2 = silu2 * u2;
    \\  const float h3 = silu3 * u3;
    \\  v = float4(h0 * shd.x, h1 * shd.y, h2 * shd.z, h3 * shd.w);
    \\  for (ushort bit = 1u; bit <= 16u; bit <<= 1u) {
    \\    const float p0 = simd_shuffle_xor(v.x, bit);
    \\    const float p1 = simd_shuffle_xor(v.y, bit);
    \\    const float p2 = simd_shuffle_xor(v.z, bit);
    \\    const float p3 = simd_shuffle_xor(v.w, bit);
    \\    const bool lower = (lane & bit) == 0u;
    \\    v.x = lower ? v.x + p0 : p0 - v.x;
    \\    v.y = lower ? v.y + p1 : p1 - v.y;
    \\    v.z = lower ? v.z + p2 : p2 - v.z;
    \\    v.w = lower ? v.w + p3 : p3 - v.w;
    \\  }
    \\  s0 = v.x + v.y;
    \\  s1 = v.x - v.y;
    \\  s2 = v.z + v.w;
    \\  s3 = v.z - v.w;
    \\  yd[xb + lane] = half((s0 + s2) * sc);
    \\  yd[xb + lane + 32u] = half((s1 + s3) * sc);
    \\  yd[xb + lane + 64u] = half((s0 - s2) * sc);
    \\  yd[xb + lane + 96u] = half((s1 - s3) * sc);
    \\}
;

/// Multi-row (4 SGs x 8 rows = 32 rows/TG) `SHARED_MID_SOURCE` loading `svhg`/`svhu`/`suhd` once per SG.
pub const SHARED_MID_MULTI_SOURCE: [:0]const u8 =
    \\const uint block = uint(threadgroup_position_in_grid.x);
    \\const uint sg = uint(simdgroup_index_in_threadgroup);
    \\const ushort lane = thread_index_in_simdgroup;
    \\const uint nslots = uint(ig_shape[0]);
    \\const uint base = block * 128u;
    \\const uint slot0 = uint(threadgroup_position_in_grid.y) * 32u + sg;
    \\const float sc = 0.08838834764831845f;
    \\const float4 shg = float4(float(svhg[base + lane]), float(svhg[base + lane + 32u]), float(svhg[base + lane + 64u]), float(svhg[base + lane + 96u]));
    \\const float4 shu = float4(float(svhu[base + lane]), float(svhu[base + lane + 32u]), float(svhu[base + lane + 64u]), float(svhu[base + lane + 96u]));
    \\const float4 shd = float4(float(suhd[base + lane]), float(suhd[base + lane + 32u]), float(suhd[base + lane + 64u]), float(suhd[base + lane + 96u]));
    \\for (uint r = 0u; r < 8u; r++) {
    \\  const uint slot = slot0 + r * 4u;
    \\  if (slot >= nslots) break;
    \\  const size_t xb = (size_t)slot * (size_t)(ODIM) + base;
    \\  float4 v = float4(float(ig[xb + lane]), float(ig[xb + lane + 32u]), float(ig[xb + lane + 64u]), float(ig[xb + lane + 96u]));
    \\  for (ushort bit = 1u; bit <= 16u; bit <<= 1u) {
    \\    const float p0 = simd_shuffle_xor(v.x, bit);
    \\    const float p1 = simd_shuffle_xor(v.y, bit);
    \\    const float p2 = simd_shuffle_xor(v.z, bit);
    \\    const float p3 = simd_shuffle_xor(v.w, bit);
    \\    const bool lower = (lane & bit) == 0u;
    \\    v.x = lower ? v.x + p0 : p0 - v.x;
    \\    v.y = lower ? v.y + p1 : p1 - v.y;
    \\    v.z = lower ? v.z + p2 : p2 - v.z;
    \\    v.w = lower ? v.w + p3 : p3 - v.w;
    \\  }
    \\  float s0 = v.x + v.y;
    \\  float s1 = v.x - v.y;
    \\  float s2 = v.z + v.w;
    \\  float s3 = v.z - v.w;
    \\  float g0 = float(bfloat16_t((s0 + s2) * sc * shg.x));
    \\  float g1 = float(bfloat16_t((s1 + s3) * sc * shg.y));
    \\  float g2 = float(bfloat16_t((s0 - s2) * sc * shg.z));
    \\  float g3 = float(bfloat16_t((s1 - s3) * sc * shg.w));
    \\  v = float4(float(iu[xb + lane]), float(iu[xb + lane + 32u]), float(iu[xb + lane + 64u]), float(iu[xb + lane + 96u]));
    \\  for (ushort bit = 1u; bit <= 16u; bit <<= 1u) {
    \\    const float p0 = simd_shuffle_xor(v.x, bit);
    \\    const float p1 = simd_shuffle_xor(v.y, bit);
    \\    const float p2 = simd_shuffle_xor(v.z, bit);
    \\    const float p3 = simd_shuffle_xor(v.w, bit);
    \\    const bool lower = (lane & bit) == 0u;
    \\    v.x = lower ? v.x + p0 : p0 - v.x;
    \\    v.y = lower ? v.y + p1 : p1 - v.y;
    \\    v.z = lower ? v.z + p2 : p2 - v.z;
    \\    v.w = lower ? v.w + p3 : p3 - v.w;
    \\  }
    \\  s0 = v.x + v.y;
    \\  s1 = v.x - v.y;
    \\  s2 = v.z + v.w;
    \\  s3 = v.z - v.w;
    \\  float u0 = float(bfloat16_t((s0 + s2) * sc * shu.x));
    \\  float u1 = float(bfloat16_t((s1 + s3) * sc * shu.y));
    \\  float u2 = float(bfloat16_t((s0 - s2) * sc * shu.z));
    \\  float u3 = float(bfloat16_t((s1 - s3) * sc * shu.w));
    \\  if constexpr (CLAMP_LIMIT > 0) {
    \\    g0 = min(g0, float(CLAMP_LIMIT)); g1 = min(g1, float(CLAMP_LIMIT));
    \\    g2 = min(g2, float(CLAMP_LIMIT)); g3 = min(g3, float(CLAMP_LIMIT));
    \\    u0 = clamp(u0, -float(CLAMP_LIMIT), float(CLAMP_LIMIT));
    \\    u1 = clamp(u1, -float(CLAMP_LIMIT), float(CLAMP_LIMIT));
    \\    u2 = clamp(u2, -float(CLAMP_LIMIT), float(CLAMP_LIMIT));
    \\    u3 = clamp(u3, -float(CLAMP_LIMIT), float(CLAMP_LIMIT));
    \\  }
    \\  const float ysig0 = 1 / (1 + exp(abs(g0)));
    \\  const float ysig1 = 1 / (1 + exp(abs(g1)));
    \\  const float ysig2 = 1 / (1 + exp(abs(g2)));
    \\  const float ysig3 = 1 / (1 + exp(abs(g3)));
    \\  const float sig0 = (g0 < 0) ? ysig0 : 1 - ysig0;
    \\  const float sig1 = (g1 < 0) ? ysig1 : 1 - ysig1;
    \\  const float sig2 = (g2 < 0) ? ysig2 : 1 - ysig2;
    \\  const float sig3 = (g3 < 0) ? ysig3 : 1 - ysig3;
    \\  const float silu0 = g0 * sig0;
    \\  const float silu1 = g1 * sig1;
    \\  const float silu2 = g2 * sig2;
    \\  const float silu3 = g3 * sig3;
    \\  const float h0 = float(bfloat16_t(silu0 * u0));
    \\  const float h1 = float(bfloat16_t(silu1 * u1));
    \\  const float h2 = float(bfloat16_t(silu2 * u2));
    \\  const float h3 = float(bfloat16_t(silu3 * u3));
    \\  v = float4(h0 * shd.x, h1 * shd.y, h2 * shd.z, h3 * shd.w);
    \\  for (ushort bit = 1u; bit <= 16u; bit <<= 1u) {
    \\    const float p0 = simd_shuffle_xor(v.x, bit);
    \\    const float p1 = simd_shuffle_xor(v.y, bit);
    \\    const float p2 = simd_shuffle_xor(v.z, bit);
    \\    const float p3 = simd_shuffle_xor(v.w, bit);
    \\    const bool lower = (lane & bit) == 0u;
    \\    v.x = lower ? v.x + p0 : p0 - v.x;
    \\    v.y = lower ? v.y + p1 : p1 - v.y;
    \\    v.z = lower ? v.z + p2 : p2 - v.z;
    \\    v.w = lower ? v.w + p3 : p3 - v.w;
    \\  }
    \\  s0 = v.x + v.y;
    \\  s1 = v.x - v.y;
    \\  s2 = v.z + v.w;
    \\  s3 = v.z - v.w;
    \\  yd[xb + lane] = half((s0 + s2) * sc);
    \\  yd[xb + lane + 32u] = half((s1 + s3) * sc);
    \\  yd[xb + lane + 64u] = half((s0 - s2) * sc);
    \\  yd[xb + lane + 96u] = half((s1 - s3) * sc);
    \\}
;

const yd_f16_store =
    \\  yd[xb + lane] = half((s0 + s2) * sc);
    \\  yd[xb + lane + 32u] = half((s1 + s3) * sc);
    \\  yd[xb + lane + 64u] = half((s0 - s2) * sc);
    \\  yd[xb + lane + 96u] = half((s1 - s3) * sc);
;

pub const MID_PLANES_MULTI_I8_SOURCE: [:0]const u8 = kernels.metalReplaceFound(MID_PLANES_MULTI_SOURCE, yd_f16_store, kernels.i8QuantBlock("yd", "yd_s", "d", "ODIM", "xb", "false"));
pub const SHARED_MID_MULTI_I8_SOURCE: [:0]const u8 = kernels.metalReplaceFound(SHARED_MID_MULTI_SOURCE, yd_f16_store, kernels.i8QuantBlock("yd", "yd_s", "d", "ODIM", "xb", "false"));

/// `MID_SOURCE` reading the gate and up rows from the plane of the row's rate group (`ig0..`, `iu0..`) instead of a
/// combined one.
pub const MID_PLANES_SOURCE: [:0]const u8 = kernels.metalReplaceFound(
    kernels.MID_SOURCE,
    "if (eid >= uint(svhg_shape[0])) return;",
    "if (eid >= uint(svhg_shape[0])) return;\nconst uint pg = meta[eid * 8u + 3u];\nconst device half *ig;\nconst device half *iu;\n" ++ planePick("ig", "ig") ++ planePick("iu", "iu"),
);

/// The shared expert's SwiGLU as the forward builds it from the shared linears' bf16 outputs: f32 ops, rounded to bf16
/// once more before the down projection.
pub const SHARED_MID_SOURCE: [:0]const u8 = kernels.metalReplaceFound(kernels.metalReplaceFound(kernels.metalReplaceFound(kernels.metalReplaceFound(kernels.metalReplaceFound(kernels.metalReplaceFound(kernels.metalReplaceFound(kernels.metalReplaceFound(kernels.metalReplaceFound(
    kernels.MID_SOURCE,
    "const uint eid = uint(slots[slot]);",
    "",
), "if (eid >= uint(svhg_shape[0])) return;", ""), "const size_t sb = (size_t)eid * (size_t)(ODIM) + base;", "const size_t sb = base;"), "v = float4(float(iu[xb + lane]),", "g0 = float(bfloat16_t(g0)); g1 = float(bfloat16_t(g1)); g2 = float(bfloat16_t(g2)); g3 = float(bfloat16_t(g3));\nv = float4(float(iu[xb + lane]),"), "if constexpr (CLAMP_LIMIT > 0) {", "u0 = float(bfloat16_t(u0)); u1 = float(bfloat16_t(u1)); u2 = float(bfloat16_t(u2)); u3 = float(bfloat16_t(u3));\nif constexpr (CLAMP_LIMIT > 0) {"), "const float h0 = silu0 * u0;", "const float h0 = float(bfloat16_t(silu0 * u0));"), "const float h1 = silu1 * u1;", "const float h1 = float(bfloat16_t(silu1 * u1));"), "const float h2 = silu2 * u2;", "const float h2 = float(bfloat16_t(silu2 * u2));"), "const float h3 = silu3 * u3;", "const float h3 = float(bfloat16_t(silu3 * u3));");

pub const SHARED_PREPARE_SOURCE: [:0]const u8 = kernels.metalReplaceFound(
    kernels.metalReplaceFound(kernels.TOKEN_PAIR_PREPARE_SOURCE, "const uint orig = uint(order[slot]);", "const uint orig = slot;"),
    "if (eid >= uint(suhg_shape[0])) return;",
    "",
);

/// `REDUCE_FUSED_SOURCE` over a sorted down plane: the routed slot's row is `inverse[slot]`, and the sum is the f32 add
/// of the routed bf16 sum and the shared bf16 result, stored f32 (the add the forward makes after both).
const PREFILL_REDUCE_SOURCE: [:0]const u8 = kernels.metalReplaceFound(kernels.metalReplaceFound(kernels.metalReplaceFound(kernels.metalReplaceFound(kernels.metalReplaceFound(REDUCE_FUSED_PREFILL_BASE, "const size_t xb = (size_t)slot * (size_t)(ODIM) + base;", "const size_t xb = (own ? (size_t)slot : (size_t)inverse[slot]) * (size_t)(ODIM) + base;"), "y[yb + lane] = OutT(float(T(a0)) + float(ST(b0)));", "y[yb + lane] = float(T(a0)) + float(ST(b0));"), "y[yb + lane + 32u] = OutT(float(T(a1)) + float(ST(b1)));", "y[yb + lane + 32u] = float(T(a1)) + float(ST(b1));"), "y[yb + lane + 64u] = OutT(float(T(a2)) + float(ST(b2)));", "y[yb + lane + 64u] = float(T(a2)) + float(ST(b2));"), "y[yb + lane + 96u] = OutT(float(T(a3)) + float(ST(b3)));", "y[yb + lane + 96u] = float(T(a3)) + float(ST(b3));");

/// `PREFILL_REDUCE_SOURCE` reading a routed row from the plane of its rate group (`inner0..`),
/// zeroing sentinel slots (`eid >= svh_shape[0]`) so masked picks never read OOB or fold NaN.
pub const PREFILL_REDUCE_PLANES_SOURCE: [:0]const u8 = blk: {
    const with_planes = kernels.metalReplaceFound(
        PREFILL_REDUCE_SOURCE,
        "const device half *rows_in = own ? s_inner : inner;",
        "const uint pg = own ? 0u : meta[uint(slots[slot]) * 8u + 3u];\nconst device half *inner;\n" ++ planePick("inner", "inner") ++ "const device half *rows_in = own ? s_inner : inner;",
    );
    const guard_open = kernels.metalReplaceFound(
        with_planes,
        "const device half *scale = own ? s_svh : svh;",
        "if (own || uint(slots[slot]) < uint(svh_shape[0])) {\nconst device half *scale = own ? s_svh : svh;",
    );
    break :blk kernels.metalReplaceFound(
        guard_open,
        "threadgroup_barrier(mem_flags::mem_threadgroup);",
        \\} else {
        \\  vals[sg * 128u + lane] = 0.0f;
        \\  vals[sg * 128u + lane + 32u] = 0.0f;
        \\  vals[sg * 128u + lane + 64u] = 0.0f;
        \\  vals[sg * 128u + lane + 96u] = 0.0f;
        \\}
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        ,
    );
};

pub const MID_PLANES_INS = planeNames("ig") ++ planeNames("iu") ++ [_][*:0]const u8{ "svhg", "svhu", "suhd", "slots", "meta" };
pub const REDUCE_PLANES_INS = planeNames("inner") ++ [_][*:0]const u8{ "svh", "slots", "sc", "s_inner", "s_svh", "unit", "inverse", "meta" };

const PrefillStage = enum { prep, mid, prep_i8, mid_i8, prep_shared_i8, mid_shared_i8 };

/// What shapes a prefill stage's launch: `n` routed slots (`rows * topk`) beside the shared expert's `rows`.
const PrefillGeo = struct { hidden: c_int, inter: c_int, n: c_int, rows: c_int, topk: c_int, limit: c_int };

const PrefillFused = struct { kernel: mlx.mlx_fast_metal_kernel, cfg: mlx.mlx_fast_metal_kernel_config, grid: [7]u32 };

var prefill_fused_kernels: [6]?mlx.mlx_fast_metal_kernel = @splat(null);
var prefill_reduce_kernel: ?mlx.mlx_fast_metal_kernel = null;
var prefill_reduce_cfgs: kernel_src.CfgCache(ReduceKey, 8) = .{};

fn prefillParts(alloc: std.mem.Allocator, stage: PrefillStage, g: PrefillGeo) !struct { a: fuse.Part, b: fuse.Part } {
    switch (stage) {
        .prep => {
            const tgs = @divExact(g.hidden, 128);
            return .{
                .a = .{
                    .launch = .{ .tgs = .{ tgs, @divFloor(g.n + 31, 32), 1 }, .threads = 128, .ints = try intArgs(alloc, .{ .{ "IDIM", g.hidden }, .{ "TOPK", g.topk } }), .outs = try outs2(alloc, try halfOut(alloc, g.n, g.hidden), try halfOut(alloc, g.n, g.hidden)) },
                    .body = PREFILL_PAIR_PREP_SOURCE,
                    .ins = &.{ "x", "suhg", "suhu", "slots", "order" },
                    .outs = &.{ "yg", "yu" },
                },
                .b = .{
                    .launch = .{ .tgs = .{ tgs, @divFloor(g.rows + 31, 32), 1 }, .threads = 128, .ints = try intArgs(alloc, .{ .{ "IDIM", g.hidden }, .{ "TOPK", 1 } }), .outs = try outs2(alloc, try halfOut(alloc, g.rows, g.hidden), try halfOut(alloc, g.rows, g.hidden)) },
                    .body = SHARED_PREFILL_PREP_SOURCE,
                    .ins = &.{ "x", "suhg", "suhu", "slots" },
                    .outs = &.{ "yg", "yu" },
                },
            };
        },
        .mid => {
            const tgs = @divExact(g.inter, 128);
            return .{
                .a = .{
                    .launch = .{ .tgs = .{ tgs, @divFloor(g.n + 31, 32), 1 }, .threads = 128, .ints = try intArgs(alloc, .{ .{ "ODIM", g.inter }, .{ "CLAMP_LIMIT", g.limit } }), .outs = try outs1(alloc, try halfOut(alloc, g.n, g.inter)) },
                    .body = MID_PLANES_MULTI_SOURCE,
                    .ins = &MID_PLANES_INS,
                    .outs = &.{"yd"},
                },
                .b = .{
                    .launch = .{ .tgs = .{ tgs, @divFloor(g.rows + 31, 32), 1 }, .threads = 128, .ints = try intArgs(alloc, .{ .{ "ODIM", g.inter }, .{ "CLAMP_LIMIT", g.limit } }), .outs = try outs1(alloc, try halfOut(alloc, g.rows, g.inter)) },
                    .body = SHARED_MID_MULTI_SOURCE,
                    .ins = &.{ "ig", "iu", "svhg", "svhu", "suhd" },
                    .outs = &.{"yd"},
                },
            };
        },
        .prep_i8 => {
            const tgs = @divExact(g.hidden, 128);
            return .{
                .a = .{
                    .launch = .{ .tgs = .{ tgs, @divFloor(g.n + 31, 32), 1 }, .threads = 128, .ints = try intArgs(alloc, .{ .{ "IDIM", g.hidden }, .{ "TOPK", g.topk } }), .outs = try i8PairOuts(alloc, g.n, g.hidden) },
                    .body = PREFILL_PAIR_PREP_I8_SOURCE,
                    .ins = &.{ "x", "suhg", "suhu", "slots", "order" },
                    .outs = &.{ "yg", "yg_s", "yu", "yu_s" },
                },
                .b = .{
                    .launch = .{ .tgs = .{ tgs, @divFloor(g.rows + 31, 32), 1 }, .threads = 128, .ints = try intArgs(alloc, .{ .{ "IDIM", g.hidden }, .{ "TOPK", 1 } }), .outs = try i8PairOuts(alloc, g.rows, g.hidden) },
                    .body = SHARED_PREFILL_PREP_I8_SOURCE,
                    .ins = &.{ "x", "suhg", "suhu", "slots" },
                    .outs = &.{ "yg", "yg_s", "yu", "yu_s" },
                },
            };
        },
        .mid_i8 => {
            const tgs = @divExact(g.inter, 128);
            return .{
                .a = .{
                    .launch = .{ .tgs = .{ tgs, @divFloor(g.n + 31, 32), 1 }, .threads = 128, .ints = try intArgs(alloc, .{ .{ "ODIM", g.inter }, .{ "CLAMP_LIMIT", g.limit } }), .outs = try i8MidOuts(alloc, g.n, g.inter) },
                    .body = MID_PLANES_MULTI_I8_SOURCE,
                    .ins = &MID_PLANES_INS,
                    .outs = &.{ "yd", "yd_s" },
                },
                .b = .{
                    .launch = .{ .tgs = .{ tgs, @divFloor(g.rows + 31, 32), 1 }, .threads = 128, .ints = try intArgs(alloc, .{ .{ "ODIM", g.inter }, .{ "CLAMP_LIMIT", g.limit } }), .outs = try i8MidOuts(alloc, g.rows, g.inter) },
                    .body = SHARED_MID_MULTI_I8_SOURCE,
                    .ins = &.{ "ig", "iu", "svhg", "svhu", "suhd" },
                    .outs = &.{ "yd", "yd_s" },
                },
            };
        },
        .prep_shared_i8 => {
            const tgs = @divExact(g.hidden, 128);
            return .{
                .a = .{
                    .launch = .{ .tgs = .{ tgs, @divFloor(g.n + 31, 32), 1 }, .threads = 128, .ints = try intArgs(alloc, .{ .{ "IDIM", g.hidden }, .{ "TOPK", g.topk } }), .outs = try outs2(alloc, try halfOut(alloc, g.n, g.hidden), try halfOut(alloc, g.n, g.hidden)) },
                    .body = PREFILL_PAIR_PREP_SOURCE,
                    .ins = &.{ "x", "suhg", "suhu", "slots", "order" },
                    .outs = &.{ "yg", "yu" },
                },
                .b = .{
                    .launch = .{ .tgs = .{ tgs, @divFloor(g.rows + 31, 32), 1 }, .threads = 128, .ints = try intArgs(alloc, .{ .{ "IDIM", g.hidden }, .{ "TOPK", 1 } }), .outs = try i8PairOuts(alloc, g.rows, g.hidden) },
                    .body = SHARED_PREFILL_PREP_I8_SOURCE,
                    .ins = &.{ "x", "suhg", "suhu", "slots" },
                    .outs = &.{ "yg", "yg_s", "yu", "yu_s" },
                },
            };
        },
        .mid_shared_i8 => {
            const tgs = @divExact(g.inter, 128);
            return .{
                .a = .{
                    .launch = .{ .tgs = .{ tgs, @divFloor(g.n + 31, 32), 1 }, .threads = 128, .ints = try intArgs(alloc, .{ .{ "ODIM", g.inter }, .{ "CLAMP_LIMIT", g.limit } }), .outs = try outs1(alloc, try halfOut(alloc, g.n, g.inter)) },
                    .body = MID_PLANES_MULTI_SOURCE,
                    .ins = &MID_PLANES_INS,
                    .outs = &.{"yd"},
                },
                .b = .{
                    .launch = .{ .tgs = .{ tgs, @divFloor(g.rows + 31, 32), 1 }, .threads = 128, .ints = try intArgs(alloc, .{ .{ "ODIM", g.inter }, .{ "CLAMP_LIMIT", g.limit } }), .outs = try i8MidOuts(alloc, g.rows, g.inter) },
                    .body = SHARED_MID_MULTI_I8_SOURCE,
                    .ins = &.{ "ig", "iu", "svhg", "svhu", "suhd" },
                    .outs = &.{ "yd", "yd_s" },
                },
            };
        },
    }
}

/// The two-part launch of `stage` over `g`; the config is the caller's to free.
fn prefillFused(stage: PrefillStage, g: PrefillGeo) !PrefillFused {
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const p = try prefillParts(alloc, stage, g);
    const slot = &prefill_fused_kernels[@backingInt(stage)];
    const kernel = slot.* orelse blk: {
        const src = try fuse.sourceRuntime(alloc, p.a, p.b);
        const head = try fuse.header(alloc, p.a, p.b);
        const name = try std.fmt.allocPrintSentinel(alloc, "sushi_exl3_fz_prefill_{s}", .{@tagName(stage)}, 0);
        break :blk try kernels.getNamedKernel(slot, name.ptr, try fuse.insOfRuntime(alloc, p.a, p.b), try fuse.outsOf(alloc, p.a, p.b), src, head);
    };
    return .{ .kernel = kernel, .cfg = try fuse.configRuntime(alloc, p.a.launch, p.b.launch, false), .grid = fuse.gridValues(p.a.launch, p.b.launch, false) };
}

fn applyPrefillFused(s: mlx.mlx_stream, f: PrefillFused, a: []const mlx.mlx_array, b: []const mlx.mlx_array, n_out: usize) !mlx.mlx_vector_array {
    defer _ = mlx.mlx_fast_metal_kernel_config_free(f.cfg);
    const grid = try host_side.made(mlx.mlx_array_new_data(&f.grid, &[_]c_int{f.grid.len}, 1, .uint32));
    defer _ = mlx.mlx_array_free(grid);
    var all: [32]mlx.mlx_array = undefined;
    @memcpy(all[0..a.len], a);
    @memcpy(all[a.len..][0..b.len], b);
    all[a.len + b.len] = grid;
    return kernels.applyOuts(s, f.kernel, all[0 .. a.len + b.len + 1], f.cfg, n_out);
}

fn zerosU32(s: mlx.mlx_stream, rows: c_int) !mlx.mlx_array {
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_zeros(&out, &[_]c_int{rows}, 1, .uint32, s));
    return out;
}

/// One shared-expert projection over every row: decoded NAX GEMM where admitted (same bytes, decoded once for the
/// chunk), else the sorted GEMM on a window table of `rows`.
fn sharedGemm(s: mlx.mlx_stream, prepared: PrepAct, p: root.Proj, dec: exl3.Decode, back: exl3.Decode, zeros: mlx.mlx_array, rows: c_int) !mlx.mlx_array {
    kernels.setDecodeParams(dec);
    defer kernels.setDecodeParams(back);
    return switch (prepared) {
        .i8 => |i8p| kernels.innerDenseNaxI8(s, i8p, p.trellis),
        .f16 => |a| blk: {
            const tsh = mlx.getShape(p.trellis);
            if (linear.force_arm == null and trunk_gemm.decodedServes(true, rows, tsh[1] * 16, tsh[2] * 16))
                break :blk trunk_gemm.innerDense(s, a, p.trellis);
            const win = kernels.gemmWindowRows();
            const tab = (try linear.gemmInputs(1, @intCast(rows), win)).tab;
            break :blk kernels.innerGemmSortedTable(s, a, p.trellis, zeros, win, true, tab);
        },
    };
}

fn sharedInt8Serves(se: SharedExpert, rb: *const Ragged) bool {
    const g_rate = kernels.packedRate(mlx.getShape(se.bank.gate.trellis)[3]) catch return false;
    const u_rate = kernels.packedRate(mlx.getShape(se.bank.up.trellis)[3]) catch return false;
    const d_rate = kernels.packedRate(mlx.getShape(se.bank.down.trellis)[3]) catch return false;
    return kernels.int8NaxServes(se.dec, g_rate, rb.inter) and
        kernels.int8NaxServes(se.dec, u_rate, rb.inter) and
        kernels.int8NaxServes(se.dec, d_rate, rb.hidden);
}

fn prepPairFromOv(ov: mlx.mlx_vector_array, comptime idx: usize, comptime use_i8: bool) !PrepAct {
    if (use_i8) {
        const q = try getOut(ov, idx);
        errdefer _ = mlx.mlx_array_free(q);
        const scales = try getOut(ov, idx + 1);
        return .{ .i8 = .{ .q = q, .scales = scales } };
    }
    return .{ .f16 = try getOut(ov, idx) };
}

fn sharedServed(se: SharedExpert, rb: *const Ragged) bool {
    const g = mlx.getShape(se.bank.gate.trellis);
    const u = mlx.getShape(se.bank.up.trellis);
    const d = mlx.getShape(se.bank.down.trellis);
    if (g.len != 4 or u.len != 4 or d.len != 4 or g[0] != 1 or u[0] != 1 or d[0] != 1) return false;
    if (g[1] * 16 != rb.hidden or g[2] * 16 != rb.inter or u[1] != g[1] or u[2] != g[2] or d[1] * 16 != rb.inter or d[2] * 16 != rb.hidden) return false;
    return exl3.kFromPackedDim(@intCast(g[3])) != null and exl3.kFromPackedDim(@intCast(u[3])) != null and exl3.kFromPackedDim(@intCast(d[3])) != null;
}

/// `moePrefillClamped` over bf16 `x` with the shared expert `se` riding the routed chain's launches: f32 `[rows,
/// hidden]`, the bytes of the routed bf16 sum plus the bf16 shared expert added in f32, as the forward adds them. The
/// token prepare, the SwiGLU middle and the finish carry the shared expert's threadgroups; its three GEMMs stay launches
/// of their own. Null where the layer does not apply (nothing has run then); the active decode params are the routed
/// bank's on entry and on return.
pub fn moePrefillClampedSharedFused(s: mlx.mlx_stream, x: mlx.mlx_array, rb: *const Ragged, slots: mlx.mlx_array, scores: mlx.mlx_array, topk: c_int, limit: c_int, se: SharedExpert) !?mlx.mlx_array {
    return moePrefillSharedFusedEarly(s, x, rb, slots, scores, topk, limit, se, null);
}

/// `moePrefillClampedSharedFused`, keeping each pool's gate and up planes in `early` (null where the layer does not
/// apply, with `early` untouched).
pub fn moePrefillSharedFusedEarly(s: mlx.mlx_stream, x: mlx.mlx_array, rb: *const Ragged, slots: mlx.mlx_array, scores: mlx.mlx_array, topk: c_int, limit: c_int, se: SharedExpert, early: ?*EarlyPlanes) !?mlx.mlx_array {
    return moePrefillSharedFusedFrom(s, x, .{ .filled = .{ .rb = rb, .early = early } }, slots, scores, topk, limit, se);
}

/// `moePrefillSharedFusedEarly` with the fill read group by group (`FillStages`) and each group's gate and up GEMMs
/// handed over as it lands. The same kernels and the same bytes; null where the layer does not apply, with only the scales read.
pub fn moePrefillSharedFusedStaged(s: mlx.mlx_stream, x: mlx.mlx_array, slots: mlx.mlx_array, scores: mlx.mlx_array, topk: c_int, limit: c_int, se: SharedExpert, stages: FillStages) !?mlx.mlx_array {
    return moePrefillSharedFusedFrom(s, x, .{ .staged = stages }, slots, scores, topk, limit, se);
}

fn moePrefillSharedFusedFrom(s: mlx.mlx_stream, x: mlx.mlx_array, src: PlaneSource, slots: mlx.mlx_array, scores: mlx.mlx_array, topk: c_int, limit: c_int, se: SharedExpert) !?mlx.mlx_array {
    if (mlx.mlx_array_dtype(x) != .bfloat16 or topk + 1 > kernels.REDUCE_MAX_TOPK or limit < 0) return null;
    const rb = try src.bank();
    if (@rem(rb.hidden, 128) != 0 or @rem(rb.inter, 128) != 0 or !sharedServed(se, rb) or rb.count > DIRECT_PLANES) return null;
    try se.dec.requireTable();
    const routed_dec = kernels.activeDecode();
    const shared_i8 = sharedInt8Serves(se, rb);
    const routed_i8 = rateGroupsInt8Serves(rb, routed_dec) and shared_i8;
    const rows = mlx.getShape(x)[0];
    const n = rows * topk;
    logEngaged(.prefill, rb, 0, 0);
    const win = if (routed_i8) kernels.GEMM_I8_WINDOW_MAX_ROWS else kernels.gemmWindowRows();
    var sw = try sortAndWindows(s, rb, slots, n, win);
    defer sw.deinit();
    const zeros = try zerosU32(s, rows);
    defer _ = mlx.mlx_array_free(zeros);
    const geo: PrefillGeo = .{ .hidden = rb.hidden, .inter = rb.inter, .n = n, .rows = rows, .topk = topk, .limit = limit };

    const prep_stage: PrefillStage = if (routed_i8) .prep_i8 else if (shared_i8) .prep_shared_i8 else .prep;
    const prep_outs: usize = if (routed_i8) 8 else if (shared_i8) 6 else 4;
    var prep_ov: ?mlx.mlx_vector_array = try applyPrefillFused(s, try prefillFused(prep_stage, geo), &.{ x, rb.suh[0], rb.suh[1], sw.sorted, sw.order_i }, &.{ x, se.bank.gate.suh, se.bank.up.suh, zeros }, prep_outs);
    defer if (prep_ov) |v| {
        _ = mlx.mlx_vector_array_free(v);
    };
    var prep_g: ?PrepAct = if (routed_i8) try prepPairFromOv(prep_ov.?, 0, true) else try prepPairFromOv(prep_ov.?, 0, false);
    defer if (prep_g) |*a| a.deinit();
    var prep_u: ?PrepAct = if (routed_i8) try prepPairFromOv(prep_ov.?, 2, true) else try prepPairFromOv(prep_ov.?, 1, false);
    defer if (prep_u) |*a| a.deinit();
    var sprep_g: ?PrepAct = if (routed_i8)
        try prepPairFromOv(prep_ov.?, 4, true)
    else if (shared_i8)
        try prepPairFromOv(prep_ov.?, 2, true)
    else
        try prepPairFromOv(prep_ov.?, 2, false);
    defer if (sprep_g) |*a| a.deinit();
    var sprep_u: ?PrepAct = if (routed_i8)
        try prepPairFromOv(prep_ov.?, 6, true)
    else if (shared_i8)
        try prepPairFromOv(prep_ov.?, 4, true)
    else
        try prepPairFromOv(prep_ov.?, 3, false);
    defer if (sprep_u) |*a| a.deinit();
    _ = mlx.mlx_vector_array_free(prep_ov.?);
    prep_ov = null;

    var sg: ?mlx.mlx_array = try sharedGemm(s, sprep_g.?, se.bank.gate, se.dec, routed_dec, zeros, rows);
    sprep_g.?.deinit();
    sprep_g = null;
    defer if (sg) |a| {
        _ = mlx.mlx_array_free(a);
    };
    var su: ?mlx.mlx_array = try sharedGemm(s, sprep_u.?, se.bank.up, se.dec, routed_dec, zeros, rows);
    sprep_u.?.deinit();
    sprep_u = null;
    defer if (su) |a| {
        _ = mlx.mlx_array_free(a);
    };

    var planes = try src.gateUp(s, rb, &prep_g, &prep_u, &sw.w, win);
    var planes_live = true;
    defer if (planes_live) {
        planes.gate.deinit();
        planes.up.deinit();
    };

    const gb = planes.gate.bound();
    const ub = planes.up.bound();
    const mid_stage: PrefillStage = if (routed_i8) .mid_i8 else if (shared_i8) .mid_shared_i8 else .mid;
    const mid_outs: usize = if (routed_i8) 4 else if (shared_i8) 3 else 2;
    var mid_ov: ?mlx.mlx_vector_array = try applyPrefillFused(s, try prefillFused(mid_stage, geo), &(gb ++ ub ++ [_]mlx.mlx_array{ rb.svh[0], rb.svh[1], rb.suh[2], sw.sorted, rb.meta }), &.{ sg.?, su.?, se.bank.gate.svh, se.bank.up.svh, se.bank.down.suh }, mid_outs);
    planes.gate.deinit();
    planes.up.deinit();
    planes_live = false;
    _ = mlx.mlx_array_free(sg.?);
    sg = null;
    _ = mlx.mlx_array_free(su.?);
    su = null;
    defer if (mid_ov) |v| {
        _ = mlx.mlx_vector_array_free(v);
    };
    var mid: ?PrepAct = if (routed_i8) try prepPairFromOv(mid_ov.?, 0, true) else try prepPairFromOv(mid_ov.?, 0, false);
    defer if (mid) |*a| a.deinit();
    var smid: ?PrepAct = if (routed_i8)
        try prepPairFromOv(mid_ov.?, 2, true)
    else if (shared_i8)
        try prepPairFromOv(mid_ov.?, 1, true)
    else
        try prepPairFromOv(mid_ov.?, 1, false);
    defer if (smid) |*a| a.deinit();
    _ = mlx.mlx_vector_array_free(mid_ov.?);
    mid_ov = null;

    const sd = try sharedGemm(s, smid.?, se.bank.down, se.dec, routed_dec, zeros, rows);
    smid.?.deinit();
    smid = null;
    defer _ = mlx.mlx_array_free(sd);
    var dp = try gemmPlanes(s, mid.?, rb, 2, &sw.w, win, null);
    mid.?.deinit();
    mid = null;
    defer dp.deinit();
    const out = try prefillReduce(s, dp.bound(), sw.w.inverse, rb, slots, scores, sd, se, rows, topk);
    prefill_folded += 1;
    return out;
}

var prefill_folded: usize = 0;

/// Chunks the shared expert rode the routed prefill launches; a test seam.
pub fn prefillFoldedCount() usize {
    return prefill_folded;
}

fn prefillReduce(s: mlx.mlx_stream, down: [DIRECT_PLANES]mlx.mlx_array, inverse: mlx.mlx_array, rb: *const Ragged, slots: mlx.mlx_array, scores: mlx.mlx_array, sdown: mlx.mlx_array, se: SharedExpert, rows: c_int, topk: c_int) !mlx.mlx_array {
    const key: ReduceKey = .{ .hidden = rb.hidden, .rows = rows, .topk = topk };
    const cfg = prefill_reduce_cfgs.get(key) orelse blk: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ rows, rb.hidden }, 2, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, 32 * (topk + 1) * @divExact(rb.hidden, 128), rows, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 32 * (topk + 1), 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", .bfloat16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "ST", .bfloat16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "ODIM", rb.hidden));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TOPK", topk));
        prefill_reduce_cfgs.put(key, c);
        break :blk c;
    };
    const kernel = try kernels.getNamedKernel(&prefill_reduce_kernel, "sushi_exl3_prefill_reduce_fused_shared_planes", &REDUCE_PLANES_INS, &.{"y"}, PREFILL_REDUCE_PLANES_SOURCE, "");
    const ov = try kernels.applyOuts(s, kernel, &(down ++ [_]mlx.mlx_array{ rb.svh[2], slots, scores, sdown, se.bank.down.svh, try unitScore(s), inverse, rb.meta }), cfg, 1);
    defer _ = mlx.mlx_vector_array_free(ov);
    return getOut(ov, 0);
}

// ---- Prefill with the fill read group by group (DeepSeek's engine arm) ----

/// Where a wide chunk's experts are read from the SSD while its chain is built: `scales` reads every miss's scales and
/// answers the chunk's bank, built once they have landed (asking again answers the same bank), then `group` for each
/// rate group in turn, before the chain binds that group's trellis. A group's GEMMs are handed to the GPU as soon as it
/// has landed, so the GPU runs one group while the host reads the next.
pub const FillStages = struct {
    ctx: *anyopaque,
    scales: *const fn (ctx: *anyopaque) anyerror!*const Ragged,
    group: *const fn (ctx: *anyopaque, group: usize) anyerror!void,
};

/// The gate and up planes of every pool, rate group by rate group: group `g` is read (`stages.group`), its pools'
/// planes encoded, and the pass handed to the GPU. The planes are indexed by pool, as `gemmPlanes` returns them.
fn gateUpStaged(s: mlx.mlx_stream, xg: PrepAct, xu: PrepAct, rb: *const Ragged, w: *const GroupWindows, win: c_int, stages: FillStages) !GateUp {
    var gate: GroupPlanes = .{};
    var up: GroupPlanes = .{};
    var made: [max_groups]bool = @splat(false);
    errdefer {
        for (0..rb.count) |p| if (made[p]) {
            _ = mlx.mlx_array_free(gate.arr[p]);
            _ = mlx.mlx_array_free(up.arr[p]);
        };
    }
    var groups: usize = 0;
    for (rb.origin[0..rb.count]) |o| groups = @max(groups, @as(usize, o) + 1);
    for (0..groups) |group| {
        try stages.group(stages.ctx, group);
        var pick: [2 * max_groups]mlx.mlx_array = undefined;
        var n: usize = 0;
        for (0..rb.count) |p| {
            if (rb.origin[p] != group) continue;
            gate.arr[p] = try gemmPlaneOf(s, xg, rb, 0, p, w, win);
            errdefer if (!made[p]) {
                _ = mlx.mlx_array_free(gate.arr[p]);
            };
            up.arr[p] = try gemmPlaneOf(s, xu, rb, 1, p, w, win);
            made[p] = true;
            pick[n] = gate.arr[p];
            pick[n + 1] = up.arr[p];
            n += 2;
        }
        if (n == 0) continue;
        const vec = mlx.mlx_vector_array_new_data(&pick, n);
        defer _ = mlx.mlx_vector_array_free(vec);
        try mlx.check(mlx.mlx_async_eval(vec));
    }
    gate.made = rb.count;
    up.made = rb.count;
    return .{ .gate = gate, .up = up };
}

fn mlxOp2(s: mlx.mlx_stream, comptime func: anytype, a: mlx.mlx_array, b: mlx.mlx_array) !mlx.mlx_array {
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(func(&out, a, b, s));
    return out;
}

/// Today's shared expert at prefill width, as the forward builds it: the two linears, an f32 op chain for the clamped
/// SwiGLU, one more bf16 rounding, the down linear. The oracle the folded arm is proven against, and the arm a layer
/// the fold does not serve runs. bf16 `x` in, bf16 out.
pub fn sharedPrefillSeparate(s: mlx.mlx_stream, x: mlx.mlx_array, se: SharedExpert, limit: c_int) !mlx.mlx_array {
    const g = try linear.linear(s, x, se.bank.gate, se.dec);
    defer _ = mlx.mlx_array_free(g);
    const u = try linear.linear(s, x, se.bank.up, se.dec);
    defer _ = mlx.mlx_array_free(u);
    const gf = try cast(s, g, .float32);
    defer _ = mlx.mlx_array_free(gf);
    const uf = try cast(s, u, .float32);
    defer _ = mlx.mlx_array_free(uf);
    const lim = try host_side.made(mlx.mlx_array_new_float(@floatFromInt(limit)));
    defer _ = mlx.mlx_array_free(lim);
    const neg = try host_side.made(mlx.mlx_array_new_float(-@as(f32, @floatFromInt(limit))));
    defer _ = mlx.mlx_array_free(neg);
    var gc = gf;
    var uc = uf;
    var own: [3]mlx.mlx_array = .{ .{ .ctx = null }, .{ .ctx = null }, .{ .ctx = null } };
    defer for (own) |a| {
        if (a.ctx != null) _ = mlx.mlx_array_free(a);
    };
    if (limit > 0) {
        own[0] = try mlxOp2(s, mlx.mlx_minimum, gf, lim);
        gc = own[0];
        own[1] = try mlxOp2(s, mlx.mlx_maximum, uf, neg);
        own[2] = try mlxOp2(s, mlx.mlx_minimum, own[1], lim);
        uc = own[2];
    }
    var sig = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sig);
    try mlx.check(mlx.mlx_sigmoid(&sig, gc, s));
    const silu = try mlxOp2(s, mlx.mlx_multiply, gc, sig);
    defer _ = mlx.mlx_array_free(silu);
    const h = try mlxOp2(s, mlx.mlx_multiply, silu, uc);
    defer _ = mlx.mlx_array_free(h);
    const act = try cast(s, h, .bfloat16);
    defer _ = mlx.mlx_array_free(act);
    return linear.linear(s, act, se.bank.down, se.dec);
}

/// `moePrefillClamped` plus `sharedPrefillSeparate` added in f32: the forward's own two-step sum, the fold's oracle.
pub fn moePrefillClampedSharedSeparate(s: mlx.mlx_stream, x: mlx.mlx_array, rb: *const Ragged, slots: mlx.mlx_array, scores: mlx.mlx_array, topk: c_int, limit: c_int, se: SharedExpert) !mlx.mlx_array {
    const routed_dec = kernels.activeDecode();
    const sy = try sharedPrefillSeparate(s, x, se, limit);
    defer _ = mlx.mlx_array_free(sy);
    kernels.setDecodeParams(routed_dec);
    const y = try moePrefillClamped(s, x, rb, slots, scores, topk, limit);
    defer _ = mlx.mlx_array_free(y);
    const yf = try cast(s, y, .float32);
    defer _ = mlx.mlx_array_free(yf);
    const sf = try cast(s, sy, .float32);
    defer _ = mlx.mlx_array_free(sf);
    return mlxOp2(s, mlx.mlx_add, yf, sf);
}

// ---- Tests ----

const Spec = struct {
    hidden: usize = 256,
    inter: usize = 256,
    /// n of gate, up and down per group.
    rates: []const [3]u32,
    /// Experts per group.
    experts: []const u32,
    rows: usize = 2,
    topk: usize = 4,
    seed: u64 = 0x5eed,
    /// suh(hidden), svh(inter), suh(inter), svh(hidden) magnitudes.
    banks: [4]f32 = .{ 0.9, 0.9, 0.9, 0.9 },
    x_scale: f32 = 0.05,
    /// Explicit slots [rows*topk]; random distinct experts per row otherwise.
    slots: ?[]const u32 = null,
};

/// A grouped layer with random trellises: the group banks as served today, the ragged bank over them,
/// and the host copies an oracle decodes.
const Fixture = struct {
    spec: Spec,
    banks: [max_groups]root.Bank = undefined,
    words: [max_groups][3][]u16 = undefined,
    suh: [max_groups][3][]u16 = undefined,
    svh: [max_groups][3][]u16 = undefined,
    rb: Ragged = .{},
    x: mlx.mlx_array,
    slots: mlx.mlx_array,
    scores: mlx.mlx_array,
    xf: []f32,
    slot_ids: []u32,
    score_vals: []f32,
    experts: u32,

    fn init(alloc: std.mem.Allocator, s: mlx.mlx_stream, spec: Spec) !Fixture {
        var prng = std.Random.DefaultPrng.init(spec.seed);
        const rnd = prng.random();
        var f: Fixture = .{ .spec = spec, .x = undefined, .slots = undefined, .scores = undefined, .xf = undefined, .slot_ids = undefined, .score_vals = undefined, .experts = 0 };
        const tiles = (spec.hidden / 16) * (spec.inter / 16);
        for (spec.rates, spec.experts, 0..) |r, e, g| {
            for (0..3) |p| {
                const in_d = if (p == 2) spec.inter else spec.hidden;
                const out_d = if (p == 2) spec.hidden else spec.inter;
                const w = try alloc.alloc(u16, e * tiles * r[p]);
                rnd.bytes(std.mem.sliceAsBytes(w));
                const su = try alloc.alloc(u16, e * in_d);
                const sv = try alloc.alloc(u16, e * out_d);
                const mags = if (p == 2) [2]f32{ spec.banks[2], spec.banks[3] } else [2]f32{ spec.banks[0], spec.banks[1] };
                for (su) |*v| v.* = exl3.f32ToF16Bits(if (rnd.boolean()) mags[0] else -mags[0]);
                for (sv) |*v| v.* = exl3.f32ToF16Bits(if (rnd.boolean()) mags[1] else -mags[1]);
                f.words[g][p] = w;
                f.suh[g][p] = su;
                f.svh[g][p] = sv;
                const ci: c_int = @intCast(e);
                projPtr(&f.banks[g], p).* = .{
                    .trellis = try host_side.made(mlx.mlx_array_new_data(w.ptr, &[_]c_int{ ci, @intCast(in_d / 16), @intCast(out_d / 16), @intCast(r[p]) }, 4, .uint16)),
                    .suh = try host_side.made(mlx.mlx_array_new_data(su.ptr, &[_]c_int{ ci, @intCast(in_d) }, 2, .float16)),
                    .svh = try host_side.made(mlx.mlx_array_new_data(sv.ptr, &[_]c_int{ ci, @intCast(out_d) }, 2, .float16)),
                };
            }
            f.experts += e;
        }
        f.rb = try Ragged.init(s, f.banks[0..spec.rates.len]);
        f.x = mlx.mlx_array_new();
        f.slots = mlx.mlx_array_new();
        f.scores = mlx.mlx_array_new();
        try f.drawRows(alloc, rnd);
        return f;
    }

    /// The same banks under new rows: `rows` activations at `x_scale`, picks (`slots`, else random distinct experts)
    /// and scores drawn from `seed`. A sweep over row counts builds its banks once and redraws per row count.
    fn redraw(self: *Fixture, alloc: std.mem.Allocator, rows: usize, x_scale: f32, slots: ?[]const u32, seed: u64) !void {
        self.spec.rows = rows;
        self.spec.x_scale = x_scale;
        self.spec.slots = slots;
        var prng = std.Random.DefaultPrng.init(seed);
        try self.drawRows(alloc, prng.random());
    }

    fn drawRows(f: *Fixture, alloc: std.mem.Allocator, rnd: std.Random) !void {
        const spec = f.spec;
        for ([_]*mlx.mlx_array{ &f.x, &f.slots, &f.scores }) |a| {
            _ = mlx.mlx_array_free(a.*);
            a.* = mlx.mlx_array_new();
        }
        const xh = try alloc.alloc(u16, spec.rows * spec.hidden);
        f.xf = try alloc.alloc(f32, xh.len);
        for (xh, f.xf) |*b, *v| {
            b.* = exl3.f32ToF16Bits((rnd.float(f32) * 2 - 1) * spec.x_scale);
            v.* = exl3.f16BitsToF32(b.*);
        }
        f.slot_ids = try alloc.alloc(u32, spec.rows * spec.topk);
        // A row draws `topk` distinct experts: more than the fixture holds would never end.
        if (spec.slots == null and spec.topk > f.experts) return error.FixtureTopkOverExperts;
        if (spec.slots) |given| @memcpy(f.slot_ids, given) else for (0..spec.rows) |r| {
            const row = f.slot_ids[r * spec.topk ..][0..spec.topk];
            var k: usize = 0;
            while (k < spec.topk) {
                const pick = rnd.uintLessThan(u32, f.experts);
                if (std.mem.indexOfScalar(u32, row[0..k], pick) != null) continue;
                row[k] = pick;
                k += 1;
            }
        }
        f.score_vals = try alloc.alloc(f32, f.slot_ids.len);
        for (f.score_vals) |*v| v.* = 0.05 + rnd.float(f32) * 0.3;
        f.x = try host_side.made(mlx.mlx_array_new_data(xh.ptr, &[_]c_int{ @intCast(spec.rows), @intCast(spec.hidden) }, 2, .float16));
        f.slots = try host_side.made(mlx.mlx_array_new_data(f.slot_ids.ptr, &[_]c_int{@intCast(f.slot_ids.len)}, 1, .uint32));
        f.scores = try host_side.made(mlx.mlx_array_new_data(f.score_vals.ptr, &[_]c_int{@intCast(f.score_vals.len)}, 1, .float32));
    }

    fn deinit(self: *Fixture) void {
        self.rb.deinit();
        for (self.banks[0..self.spec.rates.len]) |*b| {
            for ([_]*root.Proj{ &b.gate, &b.up, &b.down }) |p| {
                _ = mlx.mlx_array_free(p.trellis);
                _ = mlx.mlx_array_free(p.suh);
                _ = mlx.mlx_array_free(p.svh);
            }
        }
        for ([_]mlx.mlx_array{ self.x, self.slots, self.scores }) |a| _ = mlx.mlx_array_free(a);
    }

    fn topk(self: *const Fixture) c_int {
        return @intCast(self.spec.topk);
    }
};

fn bytesOf(s: mlx.mlx_stream, a: mlx.mlx_array, out: *mlx.mlx_array) ![]const u8 {
    try mlx.check(mlx.mlx_contiguous(out, a, false, s));
    try mlx.check(mlx.mlx_array_eval(out.*));
    const p: [*]const u8 = @ptrCast(mlx.mlx_array_data_uint8(out.*) orelse return error.Unreadable);
    return p[0 .. mlx.mlx_array_size(out.*) * mlx.mlx_array_itemsize(out.*)];
}

/// Each slot's down inner plane from the served pair GEMV and fused down on its own group's bank, one
/// slot per call, assembled in slot order, then the served finish reduce over the concatenated svh.
fn servedComposition(s: mlx.mlx_stream, f: *const Fixture, out_dtype: mlx.mlx_dtype) !struct { inner: mlx.mlx_array, y: mlx.mlx_array } {
    const hidden: c_int = @intCast(f.spec.hidden);
    const inter: c_int = @intCast(f.spec.inter);
    var parts: [256]mlx.mlx_array = undefined;
    var made: usize = 0;
    defer for (parts[0..made]) |a| {
        _ = mlx.mlx_array_free(a);
    };
    for (f.slot_ids, 0..) |e, i| {
        const g = f.rb.groupOf(e);
        const b = f.banks[g];
        const local: u32 = e - f.rb.base[g];
        const one = try host_side.made(mlx.mlx_array_new_data(&local, &[_]c_int{1}, 1, .uint32));
        defer _ = mlx.mlx_array_free(one);
        var row = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(row);
        const r: c_int = @intCast(i / f.spec.topk);
        try mlx.check(mlx.mlx_slice(&row, f.x, &[_]c_int{ r, 0 }, 2, &[_]c_int{ r + 1, hidden }, 2, &[_]c_int{ 1, 1 }, 2, s));
        const pair = if (mlx.getShape(b.gate.trellis)[3] == mlx.getShape(b.up.trellis)[3])
            try kernels.pairGemv(s, row, b.gate.suh, b.up.suh, b.gate.trellis, b.up.trellis, one, hidden, inter, 1, 1, 0)
        else blk: {
            const gp = try kernels.pairGemv(s, row, b.gate.suh, b.gate.suh, b.gate.trellis, b.gate.trellis, one, hidden, inter, 1, 1, 0);
            defer _ = mlx.mlx_array_free(gp[1]);
            const up = try kernels.pairGemv(s, row, b.up.suh, b.up.suh, b.up.trellis, b.up.trellis, one, hidden, inter, 1, 1, 0);
            defer _ = mlx.mlx_array_free(up[1]);
            break :blk .{ gp[0], up[0] };
        };
        defer _ = mlx.mlx_array_free(pair[0]);
        defer _ = mlx.mlx_array_free(pair[1]);
        parts[made] = try kernels.downGemvFusedMid(s, pair[0], pair[1], b.down.trellis, b.gate.svh, b.up.svh, b.down.suh, one, inter, hidden, 1);
        made += 1;
    }
    const inner = try concat(s, parts[0..made]);
    errdefer _ = mlx.mlx_array_free(inner);
    const y = try kernels.downFinishReduce(s, inner, f.rb.svh[2], f.slots, f.scores, hidden, @intCast(f.spec.rows), f.topk(), out_dtype);
    return .{ .inner = inner, .y = y };
}

/// The routed SwiGLU in f32 from the host tile decode, each expert at its own rates.
fn hostTruth(alloc: std.mem.Allocator, f: *const Fixture, dec: exl3.Decode) ![]f32 {
    return hostTruthClamped(alloc, f, dec, 0);
}

fn hostTruthClamped(alloc: std.mem.Allocator, f: *const Fixture, dec: exl3.Decode, limit: f32) ![]f32 {
    const h = f.spec.hidden;
    const out = try alloc.alloc(f32, f.spec.rows * h);
    errdefer alloc.free(out);
    @memset(out, 0);
    const n_slots = f.slot_ids.len;
    if (n_slots == 0) return out;
    const n_experts: usize = f.experts;

    // Group picking slots by expert so each active expert decodes its tiles once across all rows that pick it.
    const counts = try alloc.alloc(usize, n_experts);
    defer alloc.free(counts);
    @memset(counts, 0);
    for (f.slot_ids) |e| counts[e] += 1;
    const offsets = try alloc.alloc(usize, n_experts + 1);
    defer alloc.free(offsets);
    var active_count: usize = 0;
    var cur: usize = 0;
    for (counts, 0..) |c, e| {
        offsets[e] = cur;
        cur += c;
        if (c > 0) active_count += 1;
    }
    offsets[n_experts] = cur;
    const active = try alloc.alloc(u32, active_count);
    defer alloc.free(active);
    const fill = try alloc.alloc(usize, n_experts);
    defer alloc.free(fill);
    @memcpy(fill, offsets[0..n_experts]);
    var ai: usize = 0;
    for (counts, 0..) |c, e| if (c > 0) {
        active[ai] = @intCast(e);
        ai += 1;
    };
    const grouped = try alloc.alloc(usize, n_slots);
    defer alloc.free(grouped);
    for (f.slot_ids, 0..) |e, si| {
        grouped[fill[e]] = si;
        fill[e] += 1;
    }
    const slot_dy = try alloc.alloc(f32, n_slots * h);
    defer alloc.free(slot_dy);

    const Vec = @Vector(16, f32);
    const Ctx = struct {
        f: *const Fixture,
        dec: exl3.Decode,
        limit: f32,
        offsets: []const usize,
        grouped: []const usize,
        active: []const u32,
        slot_dy: []f32,
        next: std.atomic.Value(usize),
        err: std.atomic.Value(bool),

        fn projBatch(
            srcs: []const f32,
            tr: []const u16,
            suh: []const u16,
            svh: []const u16,
            m: usize,
            in_f: usize,
            out_f: usize,
            n: u32,
            d: exl3.Decode,
            sc: []f32,
            dst: []f32,
        ) void {
            for (0..m) |k| {
                const srow = srcs[k * in_f ..][0..in_f];
                const crow = sc[k * in_f ..][0..in_f];
                for (srow, suh, crow) |v, sb, *o| o.* = v * exl3.f16BitsToF32(sb);
                var b: usize = 0;
                while (b < in_f) : (b += exl3.HAD_DIM) exl3.hadamard128(crow[b..][0..exl3.HAD_DIM]);
            }
            @memset(dst[0 .. m * out_f], 0);
            var tile_u16: [exl3.TILE_VALUES]u16 = undefined;
            var tile_f: [16]Vec = undefined;
            const ot = out_f / 16;
            for (0..in_f / 16) |tk| for (0..ot) |tn| {
                exl3.decodeTile(tr[(tk * ot + tn) * n ..][0..n], .{ .n = n }, d, &tile_u16);
                for (0..16) |r| {
                    var row_v: [16]f32 = undefined;
                    for (0..16) |c| row_v[c] = exl3.f16BitsToF32(tile_u16[r * 16 + c]);
                    tile_f[r] = row_v;
                }
                for (0..m) |k| {
                    const crow = sc[k * in_f + tk * 16 ..][0..16];
                    const dptr = dst[k * out_f + tn * 16 ..][0..16];
                    var acc: Vec = dptr.*;
                    for (0..16) |r| {
                        const sv: Vec = @splat(crow[r]);
                        acc += sv * tile_f[r];
                    }
                    dptr.* = acc;
                }
            };
            for (0..m) |k| {
                const drow = dst[k * out_f ..][0..out_f];
                var o: usize = 0;
                while (o < out_f) : (o += exl3.HAD_DIM) exl3.hadamard128(drow[o..][0..exl3.HAD_DIM]);
                for (drow, svh) |*v, sb| v.* *= exl3.f16BitsToF32(sb);
            }
        }

        fn work(self: *@This()) void {
            const hf = self.f.spec.hidden;
            const idf = self.f.spec.inter;
            const tiles = (hf / 16) * (idf / 16);
            const pa = std.heap.page_allocator;
            var max_m: usize = 0;
            for (self.active) |e| max_m = @max(max_m, self.offsets[e + 1] - self.offsets[e]);
            const x_buf = pa.alloc(f32, max_m * hf) catch {
                self.err.store(true, .release);
                return;
            };
            defer pa.free(x_buf);
            const sc_buf = pa.alloc(f32, max_m * @max(hf, idf)) catch {
                self.err.store(true, .release);
                return;
            };
            defer pa.free(sc_buf);
            const gy_buf = pa.alloc(f32, max_m * idf) catch {
                self.err.store(true, .release);
                return;
            };
            defer pa.free(gy_buf);
            const uy_buf = pa.alloc(f32, max_m * idf) catch {
                self.err.store(true, .release);
                return;
            };
            defer pa.free(uy_buf);
            const dy_buf = pa.alloc(f32, max_m * hf) catch {
                self.err.store(true, .release);
                return;
            };
            defer pa.free(dy_buf);

            while (true) {
                const idx = self.next.fetchAdd(1, .monotonic);
                if (idx >= self.active.len) break;
                const e = self.active[idx];
                const lo = self.offsets[e];
                const hi = self.offsets[e + 1];
                const slots = self.grouped[lo..hi];
                const m = slots.len;
                const g = self.f.rb.groupOf(e);
                const l = e - self.f.rb.base[g];
                const r = self.f.spec.rates[g];
                for (slots, 0..) |si, k| {
                    @memcpy(x_buf[k * hf ..][0..hf], self.f.xf[(si / self.f.spec.topk) * hf ..][0..hf]);
                }
                projBatch(x_buf, self.f.words[g][0][l * tiles * r[0] ..][0 .. tiles * r[0]], self.f.suh[g][0][l * hf ..][0..hf], self.f.svh[g][0][l * idf ..][0..idf], m, hf, idf, r[0], self.dec, sc_buf, gy_buf);
                projBatch(x_buf, self.f.words[g][1][l * tiles * r[1] ..][0 .. tiles * r[1]], self.f.suh[g][1][l * hf ..][0..hf], self.f.svh[g][1][l * idf ..][0..idf], m, hf, idf, r[1], self.dec, sc_buf, uy_buf);
                for (gy_buf[0 .. m * idf], uy_buf[0 .. m * idf]) |*gv, u_raw| {
                    const gc = if (self.limit > 0) @min(gv.*, self.limit) else gv.*;
                    const u = if (self.limit > 0) std.math.clamp(u_raw, -self.limit, self.limit) else u_raw;
                    gv.* = (gc / (1.0 + @exp(-gc))) * u;
                }
                projBatch(gy_buf, self.f.words[g][2][l * tiles * r[2] ..][0 .. tiles * r[2]], self.f.suh[g][2][l * idf ..][0..idf], self.f.svh[g][2][l * hf ..][0..hf], m, idf, hf, r[2], self.dec, sc_buf, dy_buf);
                for (slots, 0..) |si, k| {
                    @memcpy(self.slot_dy[si * hf ..][0..hf], dy_buf[k * hf ..][0..hf]);
                }
            }
        }
    };
    var ctx: Ctx = .{
        .f = f,
        .dec = dec,
        .limit = limit,
        .offsets = offsets,
        .grouped = grouped,
        .active = active,
        .slot_dy = slot_dy,
        .next = std.atomic.Value(usize).init(0),
        .err = std.atomic.Value(bool).init(false),
    };
    const cpus = std.Thread.getCpuCount() catch 4;
    const n_threads = @min(@min(active.len, cpus), 12);
    if (n_threads <= 1) {
        ctx.work();
    } else {
        var threads: [11]std.Thread = undefined;
        var spawned: usize = 0;
        for (0..n_threads - 1) |ti| {
            threads[ti] = std.Thread.spawn(.{}, Ctx.work, .{&ctx}) catch break;
            spawned += 1;
        }
        ctx.work();
        for (threads[0..spawned]) |th| th.join();
    }
    if (ctx.err.load(.acquire)) return error.OutOfMemory;
    for (f.score_vals, 0..) |w, si| {
        const dy = slot_dy[si * h ..][0..h];
        for (out[(si / f.spec.topk) * h ..][0..h], dy) |*o, v| o.* += w * v;
    }
    return out;
}

fn relRms(got: []const f32, want: []const f32) f64 {
    var ss: f64 = 0;
    var ref: f64 = 0;
    for (got, want) |a, b| {
        ss += (@as(f64, a) - b) * (@as(f64, a) - b);
        ref += @as(f64, b) * b;
    }
    return @sqrt(ss / @max(ref, 1e-30));
}

fn toF32(s: mlx.mlx_stream, a: mlx.mlx_array, out: *mlx.mlx_array) ![]const f32 {
    try mlx.check(mlx.mlx_astype(out, a, .float32, s));
    try mlx.check(mlx.mlx_array_eval(out.*));
    const p = mlx.mlx_array_data_float32(out.*) orelse return error.Unreadable;
    return p[0..mlx.mlx_array_size(out.*)];
}

/// The served codebooks at their pack windows; PAIR1's rates are its rows.
const CODEBOOKS = [_]exl3.Decode{
    .{ .codebook = .mcg, .window = .w16 },
    .{ .codebook = .alpha, .window = .w15 },
    exl3.Decode.tabled(.spec1, .w15),
    exl3.Decode.tabled(.std1, .w15),
    .{ .codebook = .pair1, .window = .w16 },
    // Shipping per-rate `spec1-w16` table at a window other than its own: each rate group decodes its own row across 24..64.
    .{ .codebook = .spec1, .window = .w9, .table = codebook_tables.indexOf("spec1-w16") },
};

test "a bank's parts on the engine's stream are joined there: none is lent to MLX" {
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer mlx.engine.enabled = was;
    const s = mlx.engine.stream();
    var parts: [2]mlx.mlx_array = undefined;
    {
        const scope = mlx.engine.enter(s);
        defer scope.end();
        for (&parts, [_][2]u16{ .{ 1, 2 }, .{ 3, 4 } }) |*p, v| p.* = mlx.mlx_array_new_data(&v, &[_]c_int{2}, 1, .uint16);
    }
    defer for (parts) |p| {
        _ = mlx.mlx_array_free(p);
    };
    const lends = mlx.engine.stats().lends;
    const joined = try concat(s, &parts);
    defer _ = mlx.mlx_array_free(joined);
    try mlx.check(mlx.mlx_array_eval(joined));
    try std.testing.expectEqual(lends, mlx.engine.stats().lends);
    try std.testing.expectEqualSlices(u16, &.{ 1, 2, 3, 4 }, mlx.mlx_array_data_uint16(joined).?[0..4]);
}

test "exl3 rate groups: a slot's planes keep their bytes at the rates outside K1.5 to K4 and with gate and up apart" {
    const t = std.testing;
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    kernels.setDecodeParams(.{ .codebook = .alpha, .window = .w15 });
    defer kernels.setDecodeParams(.mul1);
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const rates = [_][3]u32{ .{ 16, 16, 128 }, .{ 128, 128, 16 }, .{ 24, 48, 36 }, .{ 64, 40, 64 }, .{ 18, 120, 70 } };
    const experts = [_]u32{ 2, 1, 3, 2, 1 };
    var f = try Fixture.init(arena.allocator(), s, .{ .rates = &rates, .experts = &experts, .rows = 3, .topk = 5 });
    defer f.deinit();
    const want = try servedComposition(s, &f, .float32);
    defer _ = mlx.mlx_array_free(want.inner);
    defer _ = mlx.mlx_array_free(want.y);
    var cw = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cw);
    const want_bytes = try bytesOf(s, want.y, &cw);
    const y = try moeDecode(s, f.x, &f.rb, f.slots, f.scores, f.topk(), .float32, null, null);
    defer _ = mlx.mlx_array_free(y);
    var cy = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cy);
    try t.expectEqualSlices(u8, want_bytes, try bytesOf(s, y, &cy));
}

test "exl3 rate groups: decode rows hold the f32-truth bar for every codebook, in pack and tile-major order, self-preparing and prepared" {
    const t = std.testing;
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    defer prepared_force = null;
    const Arm = struct { tm: bool, prepared: bool };
    const per_cb = [_][]const Arm{
        &.{.{ .tm = false, .prepared = false }},
        &.{.{ .tm = true, .prepared = true }},
        &.{ .{ .tm = false, .prepared = true }, .{ .tm = true, .prepared = false } },
        &.{.{ .tm = true, .prepared = true }},
        &.{ .{ .tm = false, .prepared = false }, .{ .tm = true, .prepared = true } },
        &.{ .{ .tm = false, .prepared = true }, .{ .tm = true, .prepared = false } },
    };
    for (CODEBOOKS, per_cb) |dec, arms| {
        kernels.setDecodeParams(dec);
        defer kernels.setDecodeParams(.mul1);
        var arena = std.heap.ArenaAllocator.init(t.allocator);
        defer arena.deinit();
        const alloc = arena.allocator();
        const rates = [_][3]u32{ .{ 24, 24, 24 }, .{ 24, 24, 48 }, .{ 48, 48, 48 } };
        const experts = [_]u32{ 6, 3, 7 };
        var f = try Fixture.init(alloc, s, .{ .hidden = 512, .inter = 256, .rates = &rates, .experts = &experts, .rows = 4, .topk = 8, .banks = .{ 0.0126, 1.03, 0.0083, 1.009 }, .x_scale = 40 });
        defer f.deinit();
        var tm: ?Ragged = null;
        defer if (tm) |*m| m.deinit();
        const want = try hostTruth(alloc, &f, dec);
        // On the prepared arm four rows group the slots that share an expert.
        for (arms) |arm| {
            const rb: *const Ragged = if (arm.tm) blk: {
                if (tm == null) tm = try tileMajorCopy(s, &f.rb);
                break :blk &tm.?;
            } else &f.rb;
            prepared_force = arm.prepared;
            const y = try moeDecode(s, f.x, rb, f.slots, f.scores, f.topk(), .float32, null, null);
            defer _ = mlx.mlx_array_free(y);
            var cy = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(cy);
            const got = try toF32(s, y, &cy);
            for (got) |v| try t.expect(std.math.isFinite(v));
            try t.expect(relRms(got, want) < 0.01);
        }
    }
}

test "exl3 rate groups: a clamped SwiGLU holds the f32-truth bar at decode and prefill where the clamp is live" {
    const t = std.testing;
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    const limit: c_int = 10;
    // The codebook never reaches the clamp: one is enough here.
    const dec: exl3.Decode = .{ .codebook = .pair1, .window = .w16 };
    kernels.setDecodeParams(dec);
    defer kernels.setDecodeParams(.mul1);
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const rates = [_][3]u32{ .{ 24, 24, 24 }, .{ 32, 32, 40 }, .{ 48, 48, 64 } };
    const experts = [_]u32{ 5, 3, 4 };
    for ([_]usize{ 4, 40 }) |rows| {
        var f = try Fixture.init(alloc, s, .{ .hidden = 512, .inter = 256, .rates = &rates, .experts = &experts, .rows = rows, .topk = 6, .banks = .{ 0.0126, 1.03, 0.0083, 1.009 }, .x_scale = 400 });
        defer f.deinit();
        const want = try hostTruthClamped(alloc, &f, dec, @floatFromInt(limit));
        // The clamp moves the answer at these magnitudes.
        try t.expect(relRms(try hostTruth(alloc, &f, dec), want) > 0.1);
        const y = if (rows <= kernels.DECODE_ROWS_MAX)
            try moeDecodeClamped(s, f.x, &f.rb, f.slots, f.scores, f.topk(), .float32, null, null, limit)
        else
            try moePrefillClamped(s, f.x, &f.rb, f.slots, f.scores, f.topk(), limit);
        defer _ = mlx.mlx_array_free(y);
        var cy = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cy);
        const got = try toF32(s, y, &cy);
        for (got) |v| try t.expect(std.math.isFinite(v));
        const bar: f64 = if (rows > kernels.DECODE_ROWS_MAX and rateGroupsInt8Serves(&f.rb, dec)) 0.05 else 0.01;
        const err = relRms(got, want);
        if (err >= bar) std.debug.print("clamped rows {d}: relRms {d} (bar {d})\n", .{ rows, err, bar });
        try t.expect(err < bar);
    }
}

/// Verify routes over 56 experts in four groups: random, every row on one set, no two rows sharing, and a common
/// core plus a private pick per row.
fn plantedPicks(alloc: std.mem.Allocator, kind: usize, rows: usize, topk: usize) !?[]u32 {
    if (kind == 0) return null;
    const core = [_]u32{ 1, 22, 35, 50, 19, 47 };
    const out = try alloc.alloc(u32, rows * topk);
    for (0..rows) |r| for (0..topk) |i| {
        out[r * topk + i] = switch (kind) {
            1 => core[i],
            2 => @intCast((r * topk + i) % 56),
            else => if (i < topk - 1) core[i] else @intCast(2 + (r * 3) % 17 + (r % 2) * 20),
        };
    };
    return out;
}

test "exl3 rate groups: verify rows grouped by expert write the per-slot chain's bytes on every planted route, 2 to 16 rows" {
    const t = std.testing;
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    const limit: c_int = 10;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const rates = [_][3]u32{ .{ 24, 24, 24 }, .{ 32, 32, 40 }, .{ 48, 48, 64 }, .{ 32, 26, 24 } };
    const experts = [_]u32{ 20, 12, 16, 8 };
    // One bank for every row count and route: only the rows are redrawn.
    var f = try Fixture.init(alloc, s, .{ .hidden = 512, .inter = 256, .rates = &rates, .experts = &experts, .rows = 1, .topk = 6, .banks = .{ 0.0126, 1.03, 0.0083, 1.009 }, .x_scale = 400 });
    defer f.deinit();
    kernels.setDecodeParams(.{ .codebook = .pair1, .window = .w16 });
    defer kernels.setDecodeParams(.mul1);
    defer prepared_force = null;
    defer group_force = null;
    prepared_force = true;
    for ([_]usize{ 2, 9, 16 }) |rows| {
        for (0..4) |kind| {
            try f.redraw(alloc, rows, 400, try plantedPicks(alloc, kind, rows, 6), 0x5eed);
            group_force = 0;
            const one = try moeDecodeClamped(s, f.x, &f.rb, f.slots, f.scores, f.topk(), .float32, null, null, limit);
            defer _ = mlx.mlx_array_free(one);
            var c0 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(c0);
            const want = try bytesOf(s, one, &c0);
            group_force = null;
            kernels.grouped_widest = 0;
            const y = try moeDecodeClamped(s, f.x, &f.rb, f.slots, f.scores, f.topk(), .float32, null, null, limit);
            defer _ = mlx.mlx_array_free(y);
            var c1 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(c1);
            try t.expectEqual(kernels.GROUP_BUCKETS[0], kernels.grouped_widest);
            try t.expectEqualSlices(u8, want, try bytesOf(s, y, &c1));
        }
    }
}

test "exl3 rate groups: on the engine a prefill's groups hold the f32-truth bar in one plane, with no combine" {
    const t = std.testing;
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const limit: c_int = 10;
    const dec = exl3.Decode.tabled(.spec1, .w15);
    kernels.setDecodeParams(dec);
    defer kernels.setDecodeParams(.mul1);
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const rates = [_][3]u32{ .{ 24, 24, 24 }, .{ 32, 32, 40 }, .{ 48, 48, 64 }, .{ 32, 26, 24 } };
    const experts = [_]u32{ 20, 12, 16, 8 };
    var f = try Fixture.init(alloc, s, .{ .hidden = 512, .inter = 256, .rates = &rates, .experts = &experts, .rows = 64, .topk = 6, .banks = .{ 0.0126, 1.03, 0.0083, 1.009 }, .x_scale = 400 });
    defer f.deinit();
    const want = try hostTruthClamped(alloc, &f, dec, @floatFromInt(limit));
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer mlx.engine.enabled = was;
    const e = mlx.engine.stream();
    const combines = combineCount();
    const got = try moePrefillClamped(e, f.x, &f.rb, f.slots, f.scores, f.topk(), limit);
    defer _ = mlx.mlx_array_free(got);
    var c1 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(c1);
    // Read on the host: a cast would run on the engine's stream too.
    const bytes = try bytesOf(e, got, &c1);
    const vals = try alloc.alloc(f32, want.len);
    switch (mlx.mlx_array_dtype(got)) {
        .float32 => for (vals, std.mem.bytesAsSlice(f32, bytes)) |*v, b| {
            v.* = b;
        },
        .float16 => for (vals, std.mem.bytesAsSlice(u16, bytes)) |*v, b| {
            v.* = exl3.f16BitsToF32(b);
        },
        else => return error.TestUnexpectedResult,
    }
    for (vals) |v| try t.expect(std.math.isFinite(v));
    const bar: f64 = if (rateGroupsInt8Serves(&f.rb, dec)) 0.05 else 0.01;
    const err = relRms(vals, want);
    if (err >= bar) std.debug.print("engine prefill: relRms {d} (bar {d})\n", .{ err, bar });
    try t.expect(err < bar);
    try t.expectEqual(combines, combineCount());
}

pub fn reshaped(s: mlx.mlx_stream, a: mlx.mlx_array, shape: []const c_int) !mlx.mlx_array {
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_reshape(&out, a, shape.ptr, shape.len, s));
    return out;
}

fn cast(s: mlx.mlx_stream, a: mlx.mlx_array, dtype: mlx.mlx_dtype) !mlx.mlx_array {
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_astype(&out, a, dtype, s));
    return out;
}

/// One expert's bank at SPEC1's n64, scaled so a bf16 chain stays finite at the fixture's activations.
fn sharedBankAt(rnd: std.Random, hidden: usize, inter: usize, n: u32, mags: [4]f32) !root.Bank {
    var bank: root.Bank = undefined;
    const alloc = std.heap.page_allocator;
    for (0..3) |p| {
        const in_d: c_int = @intCast(if (p == 2) inter else hidden);
        const out_d: c_int = @intCast(if (p == 2) hidden else inter);
        const shape = [_]c_int{ 1, @divExact(in_d, 16), @divExact(out_d, 16), @intCast(n) };
        const words = try alloc.alloc(u16, @as(usize, @intCast(shape[1] * shape[2])) * n);
        defer alloc.free(words);
        randomWords(rnd, words);
        const su = try alloc.alloc(u16, @intCast(in_d));
        defer alloc.free(su);
        const sv = try alloc.alloc(u16, @intCast(out_d));
        defer alloc.free(sv);
        const m = if (p == 2) [2]f32{ mags[2], mags[3] } else [2]f32{ mags[0], mags[1] };
        for (su) |*v| v.* = exl3.f32ToF16Bits(if (rnd.boolean()) m[0] else -m[0]);
        for (sv) |*v| v.* = exl3.f32ToF16Bits(if (rnd.boolean()) m[1] else -m[1]);
        projPtr(&bank, p).* = .{
            .trellis = try host_side.made(mlx.mlx_array_new_data(words.ptr, &shape, 4, .uint16)),
            .suh = try host_side.made(mlx.mlx_array_new_data(su.ptr, &[_]c_int{ 1, in_d }, 2, .float16)),
            .svh = try host_side.made(mlx.mlx_array_new_data(sv.ptr, &[_]c_int{ 1, out_d }, 2, .float16)),
        };
    }
    return bank;
}

/// The shared chain as `sharedFused` runs it (one expert of the lane chain, bf16), then the routed chain folding it
/// into its f32 reduce: the two-step path the fused launches replace.
fn separateShared(s: mlx.mlx_stream, xb: mlx.mlx_array, rb: *const Ragged, slots: mlx.mlx_array, scores: mlx.mlx_array, topk: c_int, se: SharedExpert, limit: c_int, dec: exl3.Decode) !mlx.mlx_array {
    const sh = mlx.getShape(xb);
    const rows = sh[0];
    var x3 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x3);
    try mlx.check(mlx.mlx_reshape(&x3, xb, &[_]c_int{ 1, rows, sh[1] }, 3, s));
    var zi: [16]i32 = @splat(0);
    var one: [16]f32 = @splat(1);
    const zeros = try host_side.made(mlx.mlx_array_new_data(&zi, &[_]c_int{ 1, rows, 1 }, 3, .int32));
    defer _ = mlx.mlx_array_free(zeros);
    const ones = try host_side.made(mlx.mlx_array_new_data(&one, &[_]c_int{ 1, rows, 1 }, 3, .float32));
    defer _ = mlx.mlx_array_free(ones);
    const sy3 = try root.moeClamped(s, x3, se.bank, zeros, ones, se.dec, limit);
    defer _ = mlx.mlx_array_free(sy3);
    var sy = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sy);
    try mlx.check(mlx.mlx_reshape(&sy, sy3, &[_]c_int{ rows, sh[1] }, 2, s));
    kernels.setDecodeParams(dec);
    return moeDecodeClamped(s, xb, rb, slots, scores, topk, .float32, sy, null, limit);
}

/// A grouped layer at the shared-expert tests' magnitudes, with one row drawn: `Fixture.redraw` sets each row count.
fn sharedLayer(alloc: std.mem.Allocator, s: mlx.mlx_stream, hidden: usize, inter: usize, rates: []const [3]u32, experts: []const u32, topk: usize, seed: u64) !Fixture {
    return Fixture.init(alloc, s, .{ .hidden = hidden, .inter = inter, .rates = rates, .experts = experts, .rows = 1, .topk = topk, .seed = seed, .banks = .{ 0.0126, 1.03, 0.0083, 1.009 }, .x_scale = 400 });
}

/// The shared expert beside `f`'s layer, at SPEC1 w15.
fn sharedOf(f: *const Fixture) !SharedExpert {
    var prng = std.Random.DefaultPrng.init(f.spec.seed ^ 0x5a5a);
    return .{ .bank = try sharedBankAt(prng.random(), f.spec.hidden, f.spec.inter, 64, .{ 0.0126, 1.03, 0.0083, 1.009 }), .dec = exl3.Decode.tabled(.spec1, .w15) };
}

const SharedFusedOpts = struct {
    all_variants: bool = true,
    with_expand: bool = true,
    first: bool = false,
    use_bound: bool = false,
};

fn sharedFusedCase(t: std.mem.Allocator, s: mlx.mlx_stream, f: *const Fixture, se: SharedExpert, seed: u64, opts: SharedFusedOpts) !void {
    const limit: c_int = 10;
    const dec: exl3.Decode = .{ .codebook = .pair1, .window = .w16 };
    const hidden = f.spec.hidden;
    const rows = f.spec.rows;
    const sb = se.bank;
    const xb = try cast(s, f.x, .bfloat16);
    defer _ = mlx.mlx_array_free(xb);
    kernels.setDecodeParams(se.dec);
    const want = try separateShared(s, xb, &f.rb, f.slots, f.scores, f.topk(), se, limit, dec);
    defer _ = mlx.mlx_array_free(want);
    var cw = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cw);
    const want_bytes = try bytesOf(s, want, &cw);
    // A chain of zeros or NaNs would equal itself.
    var live: usize = 0;
    for (std.mem.bytesAsSlice(f32, want_bytes)) |v| {
        try std.testing.expect(std.math.isFinite(v));
        if (v != 0) live += 1;
    }
    try std.testing.expect(live > want_bytes.len / 8);
    const lane = SharedLane.read(sb, &f.rb) orelse return error.TestUnexpectedResult;
    var bound = se;
    bound.lane = &lane;
    for (1..kernels.DECODE_ROWS_MAX + 1) |r| try std.testing.expectEqual(sharedRate(se, &f.rb, r), sharedRate(bound, &f.rb, r));
    const nax_active = sharedNaxActive(@intCast(rows), &f.rb, se);
    var ref_fused: []u8 = &.{};
    defer if (ref_fused.len > 0) t.free(ref_fused);
    const Variant = struct { first: bool, expert: SharedExpert };
    const all_vars = [_]Variant{
        .{ .first = false, .expert = se },
        .{ .first = true, .expert = se },
        .{ .first = false, .expert = bound },
        .{ .first = true, .expert = bound },
    };
    const one_var = [_]Variant{.{ .first = opts.first, .expert = if (opts.use_bound) bound else se }};
    const variants: []const Variant = if (opts.all_variants) &all_vars else &one_var;
    for (variants) |v| {
        fused_shared_first = v.first;
        kernels.setDecodeParams(dec);
        const before = kernels.fusedDispatchCount();
        const got = (try moeDecodeClampedSharedFused(s, xb, &f.rb, f.slots, f.scores, f.topk(), .float32, v.expert, limit)) orelse return error.TestUnexpectedResult;
        defer _ = mlx.mlx_array_free(got);
        var cg = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cg);
        const got_bytes = try bytesOf(s, got, &cg);
        // The shared expert adds no dispatch: prepare, pair, mid, down and reduce are the routed chain's five.
        try std.testing.expectEqual(before + 5, kernels.fusedDispatchCount());
        if (!nax_active) {
            try std.testing.expectEqualSlices(u8, want_bytes, got_bytes);
        } else {
            if (ref_fused.len == 0) {
                ref_fused = try t.dupe(u8, got_bytes);
                const wf = std.mem.bytesAsSlice(f32, want_bytes);
                const gf = std.mem.bytesAsSlice(f32, got_bytes);
                var max_diff: f32 = 0;
                var max_ref: f32 = 0;
                for (wf, gf) |a, b| {
                    try std.testing.expect(std.math.isFinite(b));
                    max_diff = @max(max_diff, @abs(a - b));
                    max_ref = @max(max_ref, @abs(a));
                }
                try std.testing.expect(max_diff <= @max(@as(f32, 2e-2), max_ref * 1e-2));
            } else {
                try std.testing.expectEqualSlices(u8, ref_fused, got_bytes);
            }
        }
        // OutT=.bfloat16 must match f32 fused reduce followed by bf16 cast bit for bit.
        const got_bf = (try moeDecodeClampedSharedFused(s, xb, &f.rb, f.slots, f.scores, f.topk(), .bfloat16, v.expert, limit)) orelse return error.TestUnexpectedResult;
        defer _ = mlx.mlx_array_free(got_bf);
        const want_bf = try cast(s, got, .bfloat16);
        defer _ = mlx.mlx_array_free(want_bf);
        var cgb = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cgb);
        var cwb = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cwb);
        try std.testing.expectEqualSlices(u8, try bytesOf(s, want_bf, &cwb), try bytesOf(s, got_bf, &cgb));
    }
    if (opts.with_expand) try expandedReduceCase(t, s, f, se, limit, dec, if (nax_active) ref_fused else want_bytes, hidden, rows, seed);
}

fn truncMantissa(v: f32) f32 {
    return @bitCast(@as(u32, @bitCast(v)) & 0xFFFFE000);
}

fn roundBf16(v: f32) u16 {
    const b: u32 = @bitCast(v);
    return @intCast((b +% 0x7fff +% ((b >> 16) & 1)) >> 16);
}

/// The reduce written through a stream expand gives the bf16 stream the sum's host expand gives: the sum rounded to bf16,
/// operands truncated to 10 mantissa bits, `post * y + ((p0 + p1) + (p2 + p3))` uncontracted.
fn expandedReduceCase(t: std.mem.Allocator, s: mlx.mlx_stream, f: *const Fixture, se: SharedExpert, limit: c_int, dec: exl3.Decode, sum_bytes: []const u8, hidden: usize, rows: usize, seed: u64) !void {
    var prng = std.Random.DefaultPrng.init(seed ^ 0xe7a);
    const rnd = prng.random();
    const xs = try t.alloc(u16, rows * 4 * hidden);
    defer t.free(xs);
    for (xs) |*v| v.* = roundBf16((rnd.float(f32) * 2 - 1) * 30);
    const post = try t.alloc(f32, rows * 4);
    defer t.free(post);
    for (post) |*v| v.* = rnd.float(f32) * 1.5;
    const comb = try t.alloc(f32, rows * 16);
    defer t.free(comb);
    for (comb) |*v| v.* = rnd.float(f32);
    const r: c_int = @intCast(rows);
    const h: c_int = @intCast(hidden);
    const xa = try host_side.made(mlx.mlx_array_new_data(xs.ptr, &[_]c_int{ r, 4, h }, 3, .bfloat16));
    defer _ = mlx.mlx_array_free(xa);
    const pa = try host_side.made(mlx.mlx_array_new_data(post.ptr, &[_]c_int{ r, 4 }, 2, .float32));
    defer _ = mlx.mlx_array_free(pa);
    const ca = try host_side.made(mlx.mlx_array_new_data(comb.ptr, &[_]c_int{ r, 4, 4 }, 3, .float32));
    defer _ = mlx.mlx_array_free(ca);
    const xb = try cast(s, f.x, .bfloat16);
    defer _ = mlx.mlx_array_free(xb);
    kernels.setDecodeParams(dec);
    const got = (try moeDecodeClampedSharedFusedExpand(s, xb, &f.rb, f.slots, f.scores, f.topk(), .float32, se, limit, .{ .x = xa, .post = pa, .comb = ca })) orelse return error.TestUnexpectedResult;
    defer _ = mlx.mlx_array_free(got);
    var holder = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(holder);
    const got_bytes = std.mem.bytesAsSlice(u16, try bytesOf(s, got, &holder));
    const sums = std.mem.bytesAsSlice(f32, sum_bytes);
    try std.testing.expectEqual(rows * 4 * hidden, got_bytes.len);
    for (0..rows) |l| for (0..hidden) |d| {
        const yv: f32 = @bitCast(@as(u32, roundBf16(sums[l * hidden + d])) << 16);
        for (0..4) |k| {
            var p: [4]f32 = undefined;
            for (0..4) |j| p[j] = truncMantissa(comb[l * 16 + j * 4 + k]) * truncMantissa(@bitCast(@as(u32, xs[(l * 4 + j) * hidden + d]) << 16));
            const want = roundBf16(post[l * 4 + k] * yv + ((p[0] + p[1]) + (p[2] + p[3])));
            try std.testing.expectEqual(want, got_bytes[(l * 4 + k) * hidden + d]);
        }
    };
}

test "exl3 rate groups: the shared expert riding the decode launches writes the shared chain folded into the reduce, 1 to 16 rows" {
    const t = std.testing;
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    defer kernels.setDecodeParams(.mul1);
    defer {
        prepared_force = null;
        fused_shared_first = null;
    }
    prepared_force = true;
    const rates = [_][3]u32{ .{ 24, 24, 24 }, .{ 32, 32, 40 }, .{ 40, 40, 40 }, .{ 32, 26, 24 } };
    const experts = [_]u32{ 5, 3, 4, 2 };
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var f = try sharedLayer(arena.allocator(), s, 512, 256, &rates, &experts, 6, 0x51);
    defer f.deinit();
    var se = try sharedOf(&f);
    defer freeBank(&se.bank);
    // One row, a grouped verify block, and the wide verify past eight rows.
    for ([_]usize{ 1, 2, 16 }) |rows| {
        try f.redraw(arena.allocator(), rows, 400, null, 0x51 + rows);
        try sharedFusedCase(t.allocator, s, &f, se, 0x51 + rows, .{
            .all_variants = rows == 2,
            .with_expand = rows != 1,
            .first = rows == 16,
            .use_bound = rows == 16,
        });
    }
}

test "exl3 rate groups: the shared expert riding a DSpark stage's one-group bank, top-3, 1 to 6 rows" {
    const t = std.testing;
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    defer kernels.setDecodeParams(.mul1);
    defer {
        prepared_force = null;
        fused_shared_first = null;
    }
    prepared_force = true;
    const rates = [_][3]u32{.{ 32, 32, 32 }};
    const experts = [_]u32{16};
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var f = try sharedLayer(arena.allocator(), s, 512, 256, &rates, &experts, 3, 0x77);
    defer f.deinit();
    var se = try sharedOf(&f);
    defer freeBank(&se.bank);
    for ([_]usize{ 1, 5 }) |rows| {
        try f.redraw(arena.allocator(), rows, 400, null, 0x77 + rows);
        try sharedFusedCase(t.allocator, s, &f, se, 0x77 + rows, .{
            .all_variants = rows == 1,
            .with_expand = rows == 5,
            .first = rows == 5,
            .use_bound = rows == 5,
        });
    }
}

test "exl3 rate groups: the shared expert riding the decode launches at DeepSeek's geometry, 1 to 6 rows" {
    const t = std.testing;
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    defer kernels.setDecodeParams(.mul1);
    defer {
        prepared_force = null;
        fused_shared_first = null;
        shared_nax_off = false;
    }
    const rates = [_][3]u32{ .{ 24, 24, 24 }, .{ 40, 40, 40 }, .{ 32, 32, 26 } };
    const experts = [_]u32{ 3, 2, 2 };
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var f = try sharedLayer(arena.allocator(), s, 5120, 2304, &rates, &experts, 6, 0xd5);
    defer f.deinit();
    var se = try sharedOf(&f);
    defer freeBank(&se.bank);
    for ([_]usize{ 1, 4 }) |rows| {
        try f.redraw(arena.allocator(), rows, 400, null, 0xd5 + rows);
        const opts: SharedFusedOpts = .{
            .all_variants = false,
            .with_expand = rows == 4,
            .first = rows == 4,
            .use_bound = rows == 4,
        };
        if (rows == 4) {
            shared_nax_off = true;
            try sharedFusedCase(t.allocator, s, &f, se, 0xd5 + rows, .{ .all_variants = false, .with_expand = false, .first = true, .use_bound = true });
            shared_nax_off = false;
        }
        try sharedFusedCase(t.allocator, s, &f, se, 0xd5 + rows, opts);
    }
}

test "exl3 rate groups: NAX shared expert matches lane reference and redo across TP4/TP2/TP1 widths and 3..16 rows" {
    const t = std.testing;
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s) or !kernels.gemmNaxOn()) return error.SkipZigTest;
    defer kernels.setDecodeParams(.mul1);
    defer {
        prepared_force = null;
        fused_shared_first = null;
        shared_nax_off = false;
    }
    prepared_force = true;
    const rates = [_][3]u32{ .{ 24, 24, 24 }, .{ 40, 40, 40 } };
    const experts = [_]u32{ 4, 4 };
    const Case = struct { inter: usize, rows: []const usize };
    for ([_]Case{
        .{ .inter = 512, .rows = &.{ 3, 6 } },
        .{ .inter = 1152, .rows = &.{ 8, 9 } },
        .{ .inter = 2304, .rows = &.{ 12, 16 } },
    }) |c| {
        var arena = std.heap.ArenaAllocator.init(t.allocator);
        defer arena.deinit();
        var f = try sharedLayer(arena.allocator(), s, 1024, c.inter, &rates, &experts, 6, 0xe1 + c.inter);
        defer f.deinit();
        var se = try sharedOf(&f);
        defer freeBank(&se.bank);
        for (c.rows) |rows| {
            try f.redraw(arena.allocator(), rows, 400, null, 0xe1 + c.inter + rows);
            try sharedFusedCase(t.allocator, s, &f, se, 0xe1 + c.inter + rows, .{
                .all_variants = rows == 6,
                .with_expand = rows == 6 or rows == 16,
                .first = rows >= 8,
                .use_bound = rows >= 8,
            });
            if (rows == 6) try redoCaseSteps(t.allocator, s, &f, se, &.{
                .{ .kind = .two, .folded = false },
                .{ .kind = .all, .folded = true },
            });
            if (rows == 16) try redoCaseSteps(t.allocator, s, &f, se, &.{
                .{ .kind = .three, .folded = true },
                .{ .kind = .all, .folded = false },
            });
        }
    }
}

const RedoKind = enum { one, two, three, all };
const RedoStep = struct { kind: RedoKind, folded: bool };
const redo_all_steps = [_]RedoStep{
    .{ .kind = .one, .folded = false },
    .{ .kind = .one, .folded = true },
    .{ .kind = .two, .folded = false },
    .{ .kind = .two, .folded = true },
    .{ .kind = .three, .folded = false },
    .{ .kind = .three, .folded = true },
    .{ .kind = .all, .folded = false },
    .{ .kind = .all, .folded = true },
};

/// The queued chain ran over `queued` slots; the settle resolves `bad` of them to other experts. Recomputing only those
/// picks over the kept down planes must give the bytes of the whole chain over the resolved slots.
fn redoCase(t: std.mem.Allocator, s: mlx.mlx_stream, f: *const Fixture, se: SharedExpert) !void {
    return redoCaseSteps(t, s, f, se, &redo_all_steps);
}

fn redoCaseSteps(t: std.mem.Allocator, s: mlx.mlx_stream, f: *const Fixture, se: SharedExpert, steps: []const RedoStep) !void {
    const limit: c_int = 10;
    const dec: exl3.Decode = .{ .codebook = .pair1, .window = .w16 };
    const hidden = f.spec.hidden;
    const rows = f.spec.rows;
    const topk = f.spec.topk;
    const xb = try cast(s, f.x, .bfloat16);
    defer _ = mlx.mlx_array_free(xb);
    const n: u32 = @intCast(rows * topk);
    const one = [_]u32{n / 2};
    const two = [_]u32{ 0, n - 1 };
    const three = [_]u32{ 1, n / 2, n - 2 };
    var all: [128]u32 = undefined;
    for (all[0..n], 0..) |*v, i| v.* = @intCast(i);
    var host16: [128]u16 = undefined;
    for (host16[0..n], f.slot_ids) |*h, v| h.* = @intCast(v);
    var want_bytes: []const u8 = &.{};
    var cw = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cw);
    kernels.setDecodeParams(dec);
    const want = (try moeDecodeClampedSharedFused(s, xb, &f.rb, f.slots, f.scores, f.topk(), .float32, se, limit)) orelse return error.TestUnexpectedResult;
    defer _ = mlx.mlx_array_free(want);
    want_bytes = try bytesOf(s, want, &cw);
    // A chain of zeros or NaNs would equal itself.
    var live: usize = 0;
    for (std.mem.bytesAsSlice(f32, want_bytes)) |v| {
        try std.testing.expect(std.math.isFinite(v));
        if (v != 0) live += 1;
    }
    try std.testing.expect(live > want_bytes.len / 8);
    // The queued chain may write the new stream from its reduce; the kept planes are the same.
    const zeros = try t.alloc(u16, rows * 4 * hidden);
    defer t.free(zeros);
    @memset(zeros, 0);
    const r: c_int = @intCast(rows);
    const xa = try host_side.made(mlx.mlx_array_new_data(zeros.ptr, &[_]c_int{ r, 4, @intCast(hidden) }, 3, .bfloat16));
    defer _ = mlx.mlx_array_free(xa);
    const pa = try host_side.made(mlx.mlx_array_new_data(zeros.ptr, &[_]c_int{ r, 4 }, 2, .float32));
    defer _ = mlx.mlx_array_free(pa);
    const ca = try host_side.made(mlx.mlx_array_new_data(zeros.ptr, &[_]c_int{ r, 4, 4 }, 3, .float32));
    defer _ = mlx.mlx_array_free(ca);
    const stream_out: StreamExpand = .{ .x = xa, .post = pa, .comb = ca };
    for (steps) |step| {
        const bad: []const u32 = switch (step.kind) {
            .one => &one,
            .two => &two,
            .three => &three,
            .all => all[0..n],
        };
        const folded = step.folded;
        var stale: [128]u32 = undefined;
        @memcpy(stale[0..n], f.slot_ids);
        for (bad) |p| stale[p] = (f.slot_ids[p] + 1) % f.experts;
        const queued = try host_side.made(mlx.mlx_array_new_data(&stale, &[_]c_int{@intCast(n)}, 1, .uint32));
        defer _ = mlx.mlx_array_free(queued);
        var kept: Kept = .{};
        defer kept.deinit();
        kernels.setDecodeParams(dec);
        const first = (try moeDecodeClampedSharedFusedKeep(s, xb, &f.rb, queued, f.scores, f.topk(), .float32, se, limit, if (folded) stream_out else null, &kept)) orelse return error.TestUnexpectedResult;
        defer _ = mlx.mlx_array_free(first);
        try mlx.check(mlx.mlx_array_eval(first));
        kernels.setDecodeParams(dec);
        kernels.resetFusedDispatchCount();
        const got = (try moeDecodeClampedSharedRedo(s, xb, &f.rb, f.slots, host16[0..n], f.scores, f.topk(), .float32, se, limit, kept, bad)) orelse return error.TestUnexpectedResult;
        defer _ = mlx.mlx_array_free(got);
        var cg = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cg);
        const got_bytes = try bytesOf(s, got, &cg);
        // The picks' prepare, pair, mid and down, then the reduce over the kept planes.
        try std.testing.expectEqual(@as(u32, 5), kernels.fusedDispatchCount());
        try std.testing.expectEqualSlices(u8, want_bytes, got_bytes);
    }
}

test "exl3 rate groups: a settle recomputing only the picks that missed writes the whole chain's bytes, over mixed rate groups, 1 to 16 rows" {
    const t = std.testing;
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    defer kernels.setDecodeParams(.mul1);
    defer prepared_force = null;
    prepared_force = true;
    const rates = [_][3]u32{ .{ 24, 24, 24 }, .{ 32, 32, 40 }, .{ 40, 40, 40 }, .{ 32, 26, 24 } };
    const experts = [_]u32{ 5, 3, 4, 2 };
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var f = try sharedLayer(arena.allocator(), s, 512, 256, &rates, &experts, 6, 0x61);
    defer f.deinit();
    var se = try sharedOf(&f);
    defer freeBank(&se.bank);
    for ([_]usize{ 1, 16 }) |rows| {
        try f.redraw(arena.allocator(), rows, 400, null, 0x61 + rows);
        try redoCase(t.allocator, s, &f, se);
    }
}

test "exl3 rate groups: a settle recomputing only the picks that missed writes the whole chain's bytes at the real 5120x2304 geometry, 1 to 16 rows" {
    const t = std.testing;
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    defer kernels.setDecodeParams(.mul1);
    const rates = [_][3]u32{ .{ 24, 24, 24 }, .{ 40, 40, 40 }, .{ 32, 32, 26 } };
    const experts = [_]u32{ 9, 8, 7 };
    // One bank of 24 experts, drawn once; each row count redraws only the activations, picks and scores.
    // The 512x256 test above sweeps the full 4-bad x 2-folded matrix; here we cover both row endpoints,
    // both folded states, and partial + full misses on the real 5120x2304 geometry.
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var f = try sharedLayer(arena.allocator(), s, 5120, 2304, &rates, &experts, 6, 0xe5);
    defer f.deinit();
    var se = try sharedOf(&f);
    defer freeBank(&se.bank);
    try f.redraw(arena.allocator(), 1, 400, null, 0xe5 + 1);
    try redoCaseSteps(t.allocator, s, &f, se, &.{
        .{ .kind = .two, .folded = false },
        .{ .kind = .all, .folded = true },
    });
    try f.redraw(arena.allocator(), 16, 400, null, 0xe5 + 16);
    try redoCaseSteps(t.allocator, s, &f, se, &.{
        .{ .kind = .three, .folded = true },
        .{ .kind = .all, .folded = false },
    });
}

fn sharedPrefillCase(s: mlx.mlx_stream, f: *const Fixture, se: SharedExpert) !void {
    const limit: c_int = 10;
    const dec: exl3.Decode = .{ .codebook = .pair1, .window = .w16 };
    const xb = try cast(s, f.x, .bfloat16);
    defer _ = mlx.mlx_array_free(xb);
    kernels.setDecodeParams(dec);
    const want = try moePrefillClampedSharedSeparate(s, xb, &f.rb, f.slots, f.scores, f.topk(), limit, se);
    defer _ = mlx.mlx_array_free(want);
    var cw = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cw);
    const want_bytes = try bytesOf(s, want, &cw);
    // A chain of zeros or NaNs would equal itself.
    var live: usize = 0;
    for (std.mem.bytesAsSlice(f32, want_bytes)) |v| {
        try std.testing.expect(std.math.isFinite(v));
        if (v != 0) live += 1;
    }
    try std.testing.expect(live > want_bytes.len / 8);
    kernels.setDecodeParams(dec);
    kernels.resetFusedDispatchCount();
    const combines_before = combineCount();
    const got = (try moePrefillClampedSharedFused(s, xb, &f.rb, f.slots, f.scores, f.topk(), limit, se)) orelse return error.TestUnexpectedResult;
    defer _ = mlx.mlx_array_free(got);
    var cg = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cg);
    const got_bytes = try bytesOf(s, got, &cg);
    try std.testing.expectEqual(combines_before, combineCount());
    try std.testing.expectEqual(dec, kernels.activeDecode());
    try std.testing.expectEqualSlices(u8, want_bytes, got_bytes);
}

test "exl3 rate groups: the shared expert riding the prefill launches writes the forward's two-step sum, 17 to 600 rows" {
    const t = std.testing;
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    defer kernels.setDecodeParams(.mul1);
    const rates = [_][3]u32{ .{ 24, 24, 24 }, .{ 32, 32, 40 }, .{ 40, 40, 40 }, .{ 32, 26, 24 } };
    const experts = [_]u32{ 20, 12, 16, 8 };
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var f = try sharedLayer(arena.allocator(), s, 512, 256, &rates, &experts, 6, 0x91);
    defer f.deinit();
    var se = try sharedOf(&f);
    defer freeBank(&se.bank);
    // 4000 pushes the gate and up past the clamp, 400 stays inside it.
    // 17 rows leave most experts one slot or none; at 600 experts pass one 32-row window.
    for ([_]f32{ 400, 4000 }) |x_scale| for ([_]usize{ 17, 600 }) |rows| {
        try f.redraw(arena.allocator(), rows, x_scale, null, 0x91 + rows);
        try sharedPrefillCase(s, &f, se);
    };
}

test "exl3 rate groups: the shared expert riding the prefill launches at 5120x2304 with 384 experts in five groups, 17 to 2048 rows" {
    const t = std.testing;
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    defer kernels.setDecodeParams(.mul1);
    // Five rate groups (one mixed class) across 13 experts at the 5120x2304 release shape.
    const rates = [_][3]u32{ .{ 40, 40, 40 }, .{ 32, 32, 32 }, .{ 32, 32, 26 }, .{ 26, 26, 26 }, .{ 24, 24, 24 } };
    const experts = [_]u32{ 3, 3, 1, 3, 3 };
    // The 384-expert bank is about 3 GB: drawn once, each row count redraws only the activations, picks and scores.
    // 17 rows is the first prefill chunk (most experts take one slot or none); 2048 is the widest, with experts past
    // one window.
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var f = try sharedLayer(arena.allocator(), s, 5120, 2304, &rates, &experts, 6, 0xd7);
    defer f.deinit();
    var se = try sharedOf(&f);
    defer freeBank(&se.bank);
    for ([_]usize{ 17, 2048 }) |rows| {
        try f.redraw(arena.allocator(), rows, 400, null, 0xd7 + rows);
        try sharedPrefillCase(s, &f, se);
    }
}

test "exl3 rate groups: prefill shared-fused reduce ignores sentinel slots without reading OOB or propagating NaN" {
    const t = std.testing;
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    defer kernels.setDecodeParams(.mul1);
    const rates = [_][3]u32{ .{ 24, 24, 24 }, .{ 32, 32, 40 } };
    const experts = [_]u32{ 4, 4 };
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var f = try sharedLayer(alloc, s, 256, 128, &rates, &experts, 4, 0x73);
    defer f.deinit();
    var se = try sharedOf(&f);
    defer freeBank(&se.bank);
    const rows: usize = 17;
    const topk: usize = 4;
    const n: usize = rows * topk;
    const hidden: usize = @intCast(f.rb.hidden);
    const sentinel: u32 = @intCast(f.rb.experts);
    try f.redraw(alloc, rows, 400, null, 0x74);

    // Build slots/scores where half of each row's picks are masked to the sentinel expert with score 0.
    const sl_valid = try alloc.alloc(u32, n);
    const sl_sent = try alloc.alloc(u32, n);
    const sc = try alloc.alloc(f32, n);
    const inv = try alloc.alloc(u32, n);
    for (0..rows) |r| {
        for (0..topk) |k| {
            const idx = r * topk + k;
            inv[idx] = @intCast(idx);
            if (k < 2) {
                const e: u32 = @intCast((r * 2 + k) % f.rb.experts);
                sl_valid[idx] = e;
                sl_sent[idx] = e;
                sc[idx] = 0.5;
            } else {
                sl_valid[idx] = 0;
                sl_sent[idx] = sentinel;
                sc[idx] = 0.0;
            }
        }
    }
    const slots_valid = try host_side.made(mlx.mlx_array_new_data(sl_valid.ptr, &[_]c_int{@intCast(n)}, 1, .uint32));
    defer _ = mlx.mlx_array_free(slots_valid);
    const slots_sent = try host_side.made(mlx.mlx_array_new_data(sl_sent.ptr, &[_]c_int{@intCast(n)}, 1, .uint32));
    defer _ = mlx.mlx_array_free(slots_sent);
    const scores = try host_side.made(mlx.mlx_array_new_data(sc.ptr, &[_]c_int{@intCast(n)}, 1, .float32));
    defer _ = mlx.mlx_array_free(scores);
    const inverse = try host_side.made(mlx.mlx_array_new_data(inv.ptr, &[_]c_int{@intCast(n)}, 1, .uint32));
    defer _ = mlx.mlx_array_free(inverse);

    // 1. Direct prefillReduce: poison sentinel rows of down planes with f16 NaN (uninitialized GEMM output).
    // Valid rows hold finite values; masked sentinel slots have score 0 and must contribute 0 (never NaN * 0).
    const plane_vals = try alloc.alloc(u16, n * hidden);
    for (0..rows) |r| {
        for (0..topk) |k| {
            const row_off = (r * topk + k) * hidden;
            const bits: u16 = if (k < 2) 0x3C00 else 0x7E00; // 1.0h vs qNaN
            @memset(plane_vals[row_off .. row_off + hidden], bits);
        }
    }
    const down_plane = try host_side.made(mlx.mlx_array_new_data(plane_vals.ptr, &[_]c_int{ @intCast(n), @intCast(hidden) }, 2, .float16));
    defer _ = mlx.mlx_array_free(down_plane);
    const down_planes: [DIRECT_PLANES]mlx.mlx_array = @splat(down_plane);
    const sdown_vals = try alloc.alloc(u16, rows * hidden);
    @memset(sdown_vals, 0x3800); // 0.5h
    const sdown = try host_side.made(mlx.mlx_array_new_data(sdown_vals.ptr, &[_]c_int{ @intCast(rows), @intCast(hidden) }, 2, .float16));
    defer _ = mlx.mlx_array_free(sdown);

    const clean_vals = try alloc.alloc(u16, n * hidden);
    @memset(clean_vals, 0x3C00);
    const clean_plane = try host_side.made(mlx.mlx_array_new_data(clean_vals.ptr, &[_]c_int{ @intCast(n), @intCast(hidden) }, 2, .float16));
    defer _ = mlx.mlx_array_free(clean_plane);
    const clean_planes: [DIRECT_PLANES]mlx.mlx_array = @splat(clean_plane);

    const ref_red = try prefillReduce(s, clean_planes, inverse, &f.rb, slots_valid, scores, sdown, se, @intCast(rows), @intCast(topk));
    defer _ = mlx.mlx_array_free(ref_red);
    const got_red = try prefillReduce(s, down_planes, inverse, &f.rb, slots_sent, scores, sdown, se, @intCast(rows), @intCast(topk));
    defer _ = mlx.mlx_array_free(got_red);
    var c_ref = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(c_ref);
    var c_got = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(c_got);
    const ref_bytes = try bytesOf(s, ref_red, &c_ref);
    const got_bytes = try bytesOf(s, got_red, &c_got);
    for (std.mem.bytesAsSlice(f32, got_bytes)) |v| try t.expect(std.math.isFinite(v));
    try t.expectEqualSlices(u8, ref_bytes, got_bytes);

    // 2. Full moePrefillClampedSharedFused with sentinel slots matches moePrefillClampedSharedSeparate byte-for-byte.
    const xb = try cast(s, f.x, .bfloat16);
    defer _ = mlx.mlx_array_free(xb);
    const dec: exl3.Decode = .{ .codebook = .pair1, .window = .w16 };
    kernels.setDecodeParams(dec);
    const want = try moePrefillClampedSharedSeparate(s, xb, &f.rb, slots_sent, scores, @intCast(topk), 10, se);
    defer _ = mlx.mlx_array_free(want);
    kernels.setDecodeParams(dec);
    const got = (try moePrefillClampedSharedFused(s, xb, &f.rb, slots_sent, scores, @intCast(topk), 10, se)) orelse return error.TestUnexpectedResult;
    defer _ = mlx.mlx_array_free(got);
    var cw = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cw);
    var cg = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cg);
    const want_b = try bytesOf(s, want, &cw);
    const got_b = try bytesOf(s, got, &cg);
    for (std.mem.bytesAsSlice(f32, got_b)) |v| try t.expect(std.math.isFinite(v));
    try t.expectEqualSlices(u8, want_b, got_b);
}

test "exl3 rate groups: a shared expert folded into the clamped f32 reduce is the separate f32 add, to the byte" {
    const t = std.testing;
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    const dec: exl3.Decode = .{ .codebook = .pair1, .window = .w16 };
    kernels.setDecodeParams(dec);
    defer kernels.setDecodeParams(.mul1);
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const rates = [_][3]u32{ @splat(24), @splat(32), .{ 32, 32, 26 } };
    const experts = [_]u32{ 5, 3, 4 };
    for ([_]c_int{ 1, 5 }) |rows| {
        var f = try Fixture.init(arena.allocator(), s, .{ .hidden = 512, .inter = 256, .rates = &rates, .experts = &experts, .rows = @intCast(rows), .topk = 6 });
        defer f.deinit();
        const xb = try cast(s, f.x, .bfloat16);
        defer _ = mlx.mlx_array_free(xb);
        // A bf16 shared output at the magnitudes of the routed sum.
        const shared = try cast(s, f.x, .bfloat16);
        defer _ = mlx.mlx_array_free(shared);
        const routed = try moeDecodeClamped(s, xb, &f.rb, f.slots, f.scores, 6, .float32, null, null, 10);
        defer _ = mlx.mlx_array_free(routed);
        var sf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sf);
        try mlx.check(mlx.mlx_astype(&sf, shared, .float32, s));
        var sum = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sum);
        try mlx.check(mlx.mlx_add(&sum, routed, sf, s));
        var cw = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cw);
        const want = try bytesOf(s, sum, &cw);
        const folded = try moeDecodeClamped(s, xb, &f.rb, f.slots, f.scores, 6, .float32, shared, null, 10);
        defer _ = mlx.mlx_array_free(folded);
        var cg = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cg);
        try t.expectEqualSlices(u8, want, try bytesOf(s, folded, &cg));
    }
}

fn randomWords(rnd: std.Random, out: []u16) void {
    const w64: []align(1) u64 = std.mem.bytesAsSlice(u64, std.mem.sliceAsBytes(out[0 .. out.len / 4 * 4]));
    for (w64) |*v| v.* = rnd.int(u64);
    for (out[out.len / 4 * 4 ..]) |*v| v.* = @truncate(rnd.int(u32));
}

fn freeBank(b: *root.Bank) void {
    for ([_]*root.Proj{ &b.gate, &b.up, &b.down }) |p| {
        _ = mlx.mlx_array_free(p.trellis);
        _ = mlx.mlx_array_free(p.suh);
        _ = mlx.mlx_array_free(p.svh);
    }
}

test "exl3 rate groups: prefill rows hold the f32-truth bar for every codebook, past 24 groups" {
    const t = std.testing;
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    const few = [_][3]u32{ .{ 24, 24, 24 }, .{ 24, 24, 48 }, .{ 48, 48, 48 } };
    const four_rates = [_][3]u32{ .{ 24, 24, 24 }, .{ 32, 32, 40 }, .{ 48, 48, 48 }, .{ 64, 40, 64 } };
    var many: [26][3]u32 = undefined;
    for (&many, 0..) |*r, i| r.* = four_rates[i % four_rates.len];
    // Mirror the decode codebook sweep: every codebook runs against f32 truth, both pack and tile-major run on
    // the production tabled/pair codebooks (spec1, pair1) and the 26-group per-rate spec1 bank (>24 groups).
    const per_cb_tm = [_][]const bool{
        &.{false},
        &.{true},
        &.{ false, true },
        &.{true},
        &.{ false, true },
        &.{ false, true },
    };
    for (CODEBOOKS, per_cb_tm, 0..) |dec, orders, which| {
        var arena = std.heap.ArenaAllocator.init(t.allocator);
        defer arena.deinit();
        const alloc = arena.allocator();
        const rates: []const [3]u32 = if (which == CODEBOOKS.len - 1) &many else &few;
        // A row picks 8 distinct experts, so the three groups of the shared layouts hold 2 + 3 + 4 of them.
        var experts: [max_groups]u32 = undefined;
        for (experts[0..rates.len], 0..) |*e, i| e.* = 2 + @as(u32, @intCast(i % 3));
        var f = try Fixture.init(alloc, s, .{ .hidden = 512, .inter = 256, .rates = rates, .experts = experts[0..rates.len], .rows = 20, .topk = 8, .banks = .{ 0.0126, 1.03, 0.0083, 1.009 }, .x_scale = 40 });
        defer f.deinit();
        var tm: ?Ragged = null;
        defer if (tm) |*m| m.deinit();
        const want = try hostTruth(alloc, &f, dec);
        const x3 = try reshaped(s, f.x, &.{ 20, 1, 512 });
        defer _ = mlx.mlx_array_free(x3);
        const ids = try reshaped(s, f.slots, &.{ 20, 1, 8 });
        defer _ = mlx.mlx_array_free(ids);
        const sc = try reshaped(s, f.scores, &.{ 20, 1, 8 });
        defer _ = mlx.mlx_array_free(sc);
        defer kernels.setDecodeParams(.mul1);
        for (orders) |use_tm| {
            const rb: *const Ragged = if (use_tm) blk: {
                if (tm == null) tm = try tileMajorCopy(s, &f.rb);
                break :blk &tm.?;
            } else &f.rb;
            const y = try root.moeRagged(s, x3, rb, ids, sc, dec, false, null, null);
            defer _ = mlx.mlx_array_free(y);
            var cy = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(cy);
            const got = try toF32(s, y, &cy);
            for (got) |v| try t.expect(std.math.isFinite(v));
            const bar: f64 = if (rateGroupsInt8Serves(&f.rb, dec)) 0.03 else 0.01;
            try t.expect(relRms(got, want) < bar);
        }
    }
}

test "exl3 rate groups: decode launch configs built past the cache's 16, each evicting the oldest, keep none of what their build allocated" {
    defer decode_cfgs = .{};
    for (0..40) |i| {
        const key: DecodeKey = .{ .in_dim = 512, .out_dim = 256, .nslots = @intCast(i + 1), .topk = 2, .down = i % 2 == 0, .layout = kernels.gemvLayout(16), .group = 0 };
        _ = try decodeConfigIn(std.testing.allocator, key);
    }
    for (&decode_cfgs.cfgs) |*c| if (c.*) |cfg| {
        _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
        c.* = null;
    };
}

test "exl3 rate groups: a fused stage's build keeps none of what it allocated: the kernel and its config are MLX's copies" {
    const key: FuseKey = .{
        .stage = .prep,
        .nslots = 4,
        .rows = 2,
        .topk = 2,
        .hidden = 256,
        .inter = 128,
        .group = 0,
        .tiles = 0,
        .funnel = false,
        .tile_major = false,
        .limit = 0,
        .classes = std.mem.zeroes([max_groups]RateClass),
        .class_count = 0,
        .dec = kernels.activeDecode(),
        .sdec = kernels.activeDecode(),
        .sn = 2,
        .coop = false,
        .b_first = false,
    };
    const built = try buildStage(std.testing.allocator, key);
    _ = mlx.mlx_fast_metal_kernel_free(built.kernel);
    _ = mlx.mlx_fast_metal_kernel_config_free(built.cfg);
}

test "exl3 rate groups: adjacent shared rows use one weight walk and match independent expert projections" {
    const t = std.testing;
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    defer kernels.setDecodeParams(.mul1);
    defer {
        prepared_force = null;
        fused_shared_first = null;
    }
    prepared_force = true;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var f = try sharedLayer(a, s, 512, 256, &.{.{ 40, 40, 40 }}, &.{12}, 3, 0x941);
    defer f.deinit();
    var prng = std.Random.DefaultPrng.init(0x578);
    var banks: [2]SharedExpert = undefined;
    for ([_]u32{ 64, 80 }, 0..) |n, bi| {
        banks[bi] = .{ .bank = try sharedBankAt(prng.random(), 512, 256, n, .{ 0.0126, 1.03, 0.0083, 1.009 }), .dec = exl3.Decode.tabled(.spec1, .w15) };
    }
    defer for (&banks) |*se| freeBank(&se.bank);
    const dec: exl3.Decode = .{ .codebook = .pair1, .window = .w16 };
    for ([_]usize{ 2, 3, 5, 9 }, 0..) |rows, ri| {
        try f.redraw(a, rows, 400, null, 0x941 + rows);
        const se = banks[ri % 2];
        try sharedFusedCase(t.allocator, s, &f, se, 0x941 + rows, .{
            .all_variants = false,
            .with_expand = false,
            .first = ri % 2 == 1,
            .use_bound = true,
        });
        for ([_]u32{ 64, 80 }, banks) |n, se_n| {
            const sr = sharedRate(se_n, &f.rb, rows).?;
            for ([_]FuseStage{ .pair, .down }) |stage| {
                const k: FuseKey = .{
                    .stage = stage,
                    .nslots = @intCast(rows * 3),
                    .rows = @intCast(rows),
                    .topk = 3,
                    .hidden = 512,
                    .inter = 256,
                    .group = 0,
                    .tiles = 0,
                    .funnel = false,
                    .tile_major = false,
                    .limit = 10,
                    .classes = std.mem.zeroes([max_groups]RateClass),
                    .class_count = 0,
                    .dec = dec,
                    .sdec = se_n.dec,
                    .sn = n,
                    .coop = if (stage == .pair) sr.coop_pair else sr.coop_down,
                    .b_first = false,
                };
                const shape = (try sharedPart(a, k, "")).launch.tgs;
                const span: usize = if (rows == 3 or rows == 5 or rows == 6) 3 else 2;
                try t.expectEqual(@as(c_int, @intCast((rows + span - 1) / span)), shape[1]);
            }
        }
    }
}

test "exl3 rate groups: rg_windows fans inverse and local scatter across threadgroups with exact outputs" {
    try mlx.requireGpu();
    const t = std.testing;
    try t.expectEqual(@as(c_int, 65536), groupWindowGrid(65536, 512));
    try t.expectEqual(@as(c_int, 1024), groupWindowGrid(600, 512));
    try t.expectEqual(@as(c_int, 512), groupWindowGrid(1, 512));

    const s = mlx.gpuStream();
    const experts: usize = 512;
    const n: usize = 4096 * 16;
    const win: usize = 64;
    var prng = std.Random.DefaultPrng.init(0x9a11);
    const rnd = prng.random();
    const slots_h = try t.allocator.alloc(u32, n);
    defer t.allocator.free(slots_h);
    const order_h = try t.allocator.alloc(i32, n);
    defer t.allocator.free(order_h);
    const sorted_h = try t.allocator.alloc(u32, n);
    defer t.allocator.free(sorted_h);
    var counts: [experts]u32 = @splat(0);
    for (slots_h) |*v| {
        const e = rnd.intRangeLessThan(u32, 0, experts);
        v.* = e;
        counts[e] += 1;
    }
    var offs: [experts]u32 = undefined;
    var cur: u32 = 0;
    for (counts, 0..) |c, e| {
        offs[e] = cur;
        cur += c;
    }
    var fill = offs;
    for (slots_h, 0..) |e, i| {
        const dst = fill[e];
        fill[e] += 1;
        sorted_h[dst] = e;
        order_h[dst] = @intCast(i);
    }
    var meta_h: [experts * 8]u32 = @splat(0);
    for (0..experts) |e| {
        meta_h[e * 8 + 3] = 0;
        meta_h[e * 8 + 7] = @intCast(e);
    }
    var rb: Ragged = .{ .count = 1, .experts = experts };
    rb.meta = mlx.mlx_array_new_data(&meta_h, &[_]c_int{@intCast(meta_h.len)}, 1, .uint32);
    defer _ = mlx.mlx_array_free(rb.meta);
    const sorted = mlx.mlx_array_new_data(sorted_h.ptr, &[_]c_int{@intCast(n)}, 1, .uint32);
    defer _ = mlx.mlx_array_free(sorted);
    const order = mlx.mlx_array_new_data(order_h.ptr, &[_]c_int{@intCast(n)}, 1, .int32);
    defer _ = mlx.mlx_array_free(order);

    const w = try groupWindows(s, &rb, sorted, order, @intCast(n), @intCast(win));
    defer for ([_]mlx.mlx_array{ w.starts, w.nlives, w.inverse, w.local }) |a| {
        _ = mlx.mlx_array_free(a);
    };
    for ([_]mlx.mlx_array{ w.starts, w.nlives, w.inverse, w.local }) |a| try mlx.check(mlx.mlx_array_eval(a));
    const inv = (mlx.mlx_array_data_uint32(w.inverse) orelse return error.Unreadable)[0..n];
    const loc = (mlx.mlx_array_data_uint32(w.local) orelse return error.Unreadable)[0..n];
    for (0..n) |i| {
        try t.expectEqual(@as(u32, @intCast(i)), inv[@intCast(order_h[i])]);
        try t.expectEqual(sorted_h[i], loc[i]);
    }
    const st = (mlx.mlx_array_data_uint32(w.starts) orelse return error.Unreadable)[0..mlx.mlx_array_size(w.starts)];
    const nl = (mlx.mlx_array_data_uint32(w.nlives) orelse return error.Unreadable)[0..mlx.mlx_array_size(w.nlives)];
    var wi: usize = 0;
    for (0..experts) |e| {
        var off: u32 = 0;
        while (off < counts[e]) : (off += win) {
            try t.expectEqual(offs[e] + off, st[wi]);
            try t.expectEqual(@min(@as(u32, win), counts[e] - off), nl[wi]);
            wi += 1;
        }
    }
}

test "exl3 rate groups: Hy4 1536x1536 multi-row MoE engages prepared + group=2 and matches self-preparing byte for byte" {
    const t = std.testing;
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    defer prepared_force = null;
    const dec: exl3.Decode = .{ .codebook = .pair1, .window = .w16 };
    kernels.setDecodeParams(dec);
    defer kernels.setDecodeParams(.mul1);
    const rates = [_][3]u32{.{ 64, 64, 64 }};
    const experts = [_]u32{24};
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var f = try Fixture.init(alloc, s, .{ .hidden = 1536, .inter = 1536, .rates = &rates, .experts = &experts, .rows = 1, .topk = 16, .banks = .{ 0.0126, 1.03, 0.0083, 1.009 }, .x_scale = 20 });
    defer f.deinit();
    var tm = try tileMajorCopy(s, &f.rb);
    defer tm.deinit();
    for ([_]usize{ 1, 2, 4, 8 }) |rows| {
        try f.redraw(alloc, rows, 20, null, 0x5eed + rows);
        try t.expectEqual(rows >= 2, preparedOnRows(&tm, @intCast(rows)));

        prepared_force = false;
        const want = try moeDecodeClamped(s, f.x, &tm, f.slots, f.scores, f.topk(), .float32, null, null, 10);
        defer _ = mlx.mlx_array_free(want);
        var cw = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cw);
        const want_bytes = try bytesOf(s, want, &cw);

        prepared_force = null;
        const got = try moeDecodeClamped(s, f.x, &tm, f.slots, f.scores, f.topk(), .float32, null, null, 10);
        defer _ = mlx.mlx_array_free(got);
        var cg = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cg);
        try t.expectEqualSlices(u8, want_bytes, try bytesOf(s, got, &cg));
    }
}

fn verifySortAndWindowsCase(
    alloc: std.mem.Allocator,
    s: mlx.mlx_stream,
    experts: u32,
    groups: usize,
    slots_h: []const u32,
    win: c_int,
    check_ref: bool,
    check_no_lend: bool,
) !void {
    const t = std.testing;
    const n = slots_h.len;
    var rb: Ragged = .{ .count = groups, .experts = experts };
    const meta_h = try alloc.alloc(u32, @as(usize, experts) * META_WORDS);
    defer alloc.free(meta_h);
    @memset(meta_h, 0);
    var base: u32 = 0;
    for (0..groups) |g| {
        const rem = experts - base;
        const g_left: u32 = @intCast(groups - g);
        const cnt: u32 = if (g + 1 == groups) rem else @max(1, rem / g_left);
        rb.base[g] = base;
        rb.experts_of[g] = cnt;
        for (0..cnt) |loc| {
            const e = base + @as(u32, @intCast(loc));
            meta_h[@as(usize, e) * META_WORDS + 3] = @intCast(g);
            meta_h[@as(usize, e) * META_WORDS + 7] = @intCast(loc);
        }
        base += cnt;
    }
    try t.expectEqual(experts, base);
    rb.meta = try metaTable(s, meta_h);
    defer _ = mlx.mlx_array_free(rb.meta);

    const slots_arr = blk: {
        const scope = host_side.enter(s);
        defer scope.end();
        break :blk try host_side.made(mlx.mlx_array_new_data(slots_h.ptr, &[_]c_int{@intCast(n)}, 1, .uint32));
    };
    defer _ = mlx.mlx_array_free(slots_arr);

    const lends0 = mlx.engine.stats().lends;
    var sw = try sortAndWindows(s, &rb, slots_arr, @intCast(n), win);
    defer sw.deinit();
    for ([_]mlx.mlx_array{ sw.sorted, sw.order_i, sw.w.starts, sw.w.nlives, sw.w.inverse, sw.w.local }) |a|
        try mlx.check(mlx.mlx_array_eval(a));
    if (check_no_lend) try t.expectEqual(lends0, mlx.engine.stats().lends);

    const sorted = (mlx.mlx_array_data_uint32(sw.sorted) orelse return error.Unreadable)[0..n];
    const order = (mlx.mlx_array_data_int32(sw.order_i) orelse return error.Unreadable)[0..n];
    const inv = (mlx.mlx_array_data_uint32(sw.w.inverse) orelse return error.Unreadable)[0..n];
    const loc = (mlx.mlx_array_data_uint32(sw.w.local) orelse return error.Unreadable)[0..n];
    const cap = mlx.mlx_array_size(sw.w.starts);
    const st = (mlx.mlx_array_data_uint32(sw.w.starts) orelse return error.Unreadable)[0..cap];
    const nl = (mlx.mlx_array_data_uint32(sw.w.nlives) orelse return error.Unreadable)[0..cap];

    var valid_count: usize = 0;
    for (slots_h) |e| if (e < experts) {
        valid_count += 1;
    };
    for (0..n) |pos| {
        const orig: usize = @intCast(order[pos]);
        try t.expect(orig < n);
        try t.expectEqual(@as(u32, @intCast(pos)), inv[orig]);
        try t.expectEqual(slots_h[orig], sorted[pos]);
        if (pos < valid_count) {
            try t.expect(sorted[pos] < experts);
            if (pos > 0) try t.expect(sorted[pos - 1] <= sorted[pos]);
            try t.expectEqual(meta_h[@as(usize, sorted[pos]) * META_WORDS + 7], loc[pos]);
        } else {
            try t.expect(sorted[pos] >= experts);
            try t.expectEqual(@as(u32, 0), loc[pos]);
        }
    }

    if (check_ref) {
        var r_ord = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(r_ord);
        try mlx.check(mlx.mlx_argsort_axis(&r_ord, slots_arr, 0, s));
        var r_ord_i = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(r_ord_i);
        try mlx.check(mlx.mlx_astype(&r_ord_i, r_ord, .int32, s));
        var r_sorted = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(r_sorted);
        try mlx.check(mlx.mlx_take_axis(&r_sorted, slots_arr, r_ord, 0, s));
        const rw = try groupWindows(s, &rb, r_sorted, r_ord_i, @intCast(n), win);
        defer for ([_]mlx.mlx_array{ rw.starts, rw.nlives, rw.inverse, rw.local }) |a| {
            _ = mlx.mlx_array_free(a);
        };
        try mlx.check(mlx.mlx_array_eval(rw.starts));
        try mlx.check(mlx.mlx_array_eval(rw.nlives));
        const rst = (mlx.mlx_array_data_uint32(rw.starts) orelse return error.Unreadable)[0..cap];
        const rnl = (mlx.mlx_array_data_uint32(rw.nlives) orelse return error.Unreadable)[0..cap];
        try t.expectEqualSlices(u32, rst, st);
        try t.expectEqualSlices(u32, rnl, nl);
    } else {
        const counts = try alloc.alloc(u32, experts);
        defer alloc.free(counts);
        @memset(counts, 0);
        for (slots_h) |e| if (e < experts) {
            counts[e] += 1;
        };
        const per_all: usize = (n + @as(usize, @intCast(win)) - 1) / @as(usize, @intCast(win));
        var first: u32 = 0;
        for (0..groups) |g| {
            var wi: usize = g * per_all + rb.base[g];
            const end_w: usize = wi + per_all + rb.experts_of[g];
            for (rb.base[g]..rb.base[g] + rb.experts_of[g]) |e| {
                const cnt = counts[e];
                var off: u32 = 0;
                while (off < cnt) : (off += @intCast(win)) {
                    try t.expectEqual(first + off, st[wi]);
                    try t.expectEqual(@min(@as(u32, @intCast(win)), cnt - off), nl[wi]);
                    wi += 1;
                }
                first += cnt;
            }
            while (wi < end_w) : (wi += 1) {
                try t.expectEqual(@as(u32, 0), st[wi]);
                try t.expectEqual(@as(u32, 0), nl[wi]);
            }
        }
    }
}

test "exl3 rate groups: sortAndWindows matches groupWindows across expert counts, huge slot counts, sentinels, multi-group masks, and engine stream" {
    try mlx.requireGpu();
    const t = std.testing;
    const alloc = t.allocator;
    const was = mlx.engine.enabled;
    defer mlx.engine.enabled = was;

    var prng = std.Random.DefaultPrng.init(0x5047_b00b);
    const rnd = prng.random();

    for ([_]bool{ false, true }) |on_engine| {
        mlx.engine.enabled = on_engine;
        const s = if (on_engine) mlx.engine.stream() else mlx.gpuStream();

        // Boundary expert counts (1, 8, 16, 256 Qwen4, 288 GLM, 384 DS41, 512 Hy4) and group splits.
        const e_cases = [_]struct { e: u32, g: usize, n: usize, win: c_int }{
            .{ .e = 1, .g = 1, .n = 1, .win = 32 },
            .{ .e = 1, .g = 1, .n = 33, .win = 32 },
            .{ .e = 8, .g = 2, .n = 31, .win = 32 },
            .{ .e = 16, .g = 4, .n = 1025, .win = 64 },
            .{ .e = 256, .g = 4, .n = 2049, .win = 32 },
            .{ .e = 288, .g = 3, .n = 1500, .win = 64 },
            .{ .e = 384, .g = 5, .n = 4096, .win = 64 },
            .{ .e = 512, .g = 8, .n = 4096, .win = 64 },
        };
        for (e_cases) |c| {
            const buf = try alloc.alloc(u32, c.n);
            defer alloc.free(buf);
            // Sparse active set with duplicates + sentinels (both `experts` and `0xffffffff`).
            for (buf, 0..) |*v, i| {
                if (i % 19 == 0) {
                    v.* = if (i % 38 == 0) c.e else 0xffffffff;
                } else {
                    // Leave some experts empty on purpose.
                    const raw = rnd.intRangeLessThan(u32, 0, c.e);
                    v.* = if (c.e > 4 and (raw & 3) == 1) raw - 1 else raw;
                }
            }
            try verifySortAndWindowsCase(alloc, s, c.e, c.g, buf, c.win, !on_engine, on_engine);
        }

        // Single-slot sentinel, all-sentinel, and all-same-expert patterns.
        try verifySortAndWindowsCase(alloc, s, 16, 2, &.{0xffffffff}, 32, !on_engine, on_engine);
        const all_sent = try alloc.alloc(u32, 137);
        defer alloc.free(all_sent);
        for (all_sent, 0..) |*v, i| v.* = if ((i & 1) == 0) 64 else 0xffffffff;
        try verifySortAndWindowsCase(alloc, s, 64, 4, all_sent, 32, !on_engine, on_engine);

        const all_same = try alloc.alloc(u32, 2051);
        defer alloc.free(all_same);
        @memset(all_same, 37);
        try verifySortAndWindowsCase(alloc, s, 256, 4, all_same, 64, !on_engine, on_engine);

        // Huge slot counts exercising 64-block multi-stride loop: 8192*10=81,920 and 16384*8=131,072.
        for ([_]usize{ 8192 * 10, 16384 * 8 }) |big_n| {
            const big = try alloc.alloc(u32, big_n);
            defer alloc.free(big);
            for (big, 0..) |*v, i| {
                if (i % 997 == 0) {
                    v.* = 0xffffffff;
                } else if (big_n == 8192 * 10 and i < 10000) {
                    v.* = 511; // heavy hot expert crossing many blocks
                } else {
                    v.* = rnd.intRangeLessThan(u32, 0, 512);
                }
            }
            try verifySortAndWindowsCase(alloc, s, 512, 4, big, 64, false, on_engine);
        }
    }

    // Fallback tests: `experts > 512` returns Exl3RaggedPrefillExperts; `int32` slots uses argsort+groupWindows.
    mlx.engine.enabled = false;
    const ms = mlx.gpuStream();
    {
        var rb513: Ragged = .{ .count = 1, .experts = PREFILL_MAX_EXPERTS + 1 };
        const one_slot = [_]u32{0};
        const sa = try host_side.made(mlx.mlx_array_new_data(&one_slot, &.{1}, 1, .uint32));
        defer _ = mlx.mlx_array_free(sa);
        try t.expectError(error.Exl3RaggedPrefillExperts, sortAndWindows(ms, &rb513, sa, 1, 32));
    }
    {
        var meta16: [16 * META_WORDS]u32 = @splat(0);
        for (0..16) |e| meta16[e * META_WORDS + 7] = @intCast(e);
        var rb16: Ragged = .{ .count = 1, .experts = 16 };
        rb16.meta = try metaTable(ms, &meta16);
        defer _ = mlx.mlx_array_free(rb16.meta);
        const i32_slots = [_]i32{ 5, 2, 5, 0, 2 };
        const sa = try host_side.made(mlx.mlx_array_new_data(&i32_slots, &.{i32_slots.len}, 1, .int32));
        defer _ = mlx.mlx_array_free(sa);
        var sw = try sortAndWindows(ms, &rb16, sa, i32_slots.len, 32);
        defer sw.deinit();
        try mlx.check(mlx.mlx_array_eval(sw.sorted));
        const got = (mlx.mlx_array_data_int32(sw.sorted) orelse return error.Unreadable)[0..i32_slots.len];
        try t.expectEqualSlices(i32, &.{ 0, 2, 2, 5, 5 }, got);
    }
}

test "exl3 rate groups: shared_trellis 4-SG reduce matches gated separate reduce across topk 1..10 and odd 128-block dim" {
    try mlx.requireGpu();
    const t = std.testing;
    const alloc = t.allocator;
    const was = mlx.engine.enabled;
    defer mlx.engine.enabled = was;

    var prng = std.Random.DefaultPrng.init(0x574e_1115);
    const rnd = prng.random();
    const experts: usize = 16;
    const dim: c_int = 384; // odd multiple of 128 (3 blocks)
    const nsplit: c_int = 4;

    for ([_]bool{ false, true }) |on_engine| {
        mlx.engine.enabled = on_engine;
        const s = if (on_engine) mlx.engine.stream() else mlx.gpuStream();
        const scope = host_side.enter(s);
        defer scope.end();

        const svh_h = try alloc.alloc(u16, experts * @as(usize, @intCast(dim)));
        defer alloc.free(svh_h);
        for (svh_h) |*v| v.* = exl3.f32ToF16Bits((rnd.float(f32) * 2 - 1) * 0.5);
        const ssvh_h = try alloc.alloc(u16, @intCast(dim));
        defer alloc.free(ssvh_h);
        for (ssvh_h) |*v| v.* = exl3.f32ToF16Bits((rnd.float(f32) * 2 - 1) * 0.5);

        const svh = try host_side.made(mlx.mlx_array_new_data(svh_h.ptr, &.{ @intCast(experts), dim }, 2, .float16));
        defer _ = mlx.mlx_array_free(svh);
        const ssvh = try host_side.made(mlx.mlx_array_new_data(ssvh_h.ptr, &.{ 1, dim }, 2, .float16));
        defer _ = mlx.mlx_array_free(ssvh);

        for ([_]c_int{ 1, 2, 3, 4, 6, 8, 10 }) |topk| {
            for ([_]c_int{ 1, 3 }) |rows| {
                const nslots: usize = @intCast(rows * topk);
                const inner_h = try alloc.alloc(u16, nslots * @as(usize, @intCast(dim)));
                defer alloc.free(inner_h);
                for (inner_h) |*v| v.* = exl3.f32ToF16Bits((rnd.float(f32) * 2 - 1) * 2.0);
                const slots_h = try alloc.alloc(u32, nslots);
                defer alloc.free(slots_h);
                for (slots_h) |*v| v.* = rnd.intRangeLessThan(u32, 0, experts);
                const sc_h = try alloc.alloc(f32, nslots);
                defer alloc.free(sc_h);
                for (sc_h) |*v| v.* = 0.05 + rnd.float(f32) * 0.4;
                const spart_h = try alloc.alloc(f32, @intCast(rows * nsplit * dim));
                defer alloc.free(spart_h);
                for (spart_h) |*v| v.* = (rnd.float(f32) * 2 - 1) * 1.5;
                const gate_f = try alloc.alloc(f32, @intCast(rows));
                defer alloc.free(gate_f);
                for (gate_f, 0..) |*v, i| v.* = if ((i & 1) == 0) -0.7 else 1.25;

                const inner = try host_side.made(mlx.mlx_array_new_data(inner_h.ptr, &.{ @intCast(nslots), dim }, 2, .float16));
                defer _ = mlx.mlx_array_free(inner);
                const slots = try host_side.made(mlx.mlx_array_new_data(slots_h.ptr, &.{@intCast(nslots)}, 1, .uint32));
                defer _ = mlx.mlx_array_free(slots);
                const sc = try host_side.made(mlx.mlx_array_new_data(sc_h.ptr, &.{@intCast(nslots)}, 1, .float32));
                defer _ = mlx.mlx_array_free(sc);
                const spart = try host_side.made(mlx.mlx_array_new_data(spart_h.ptr, &.{ rows * nsplit, dim }, 2, .float32));
                defer _ = mlx.mlx_array_free(spart);
                const gate_f32 = try host_side.made(mlx.mlx_array_new_data(gate_f.ptr, &.{rows}, 1, .float32));
                defer _ = mlx.mlx_array_free(gate_f32);
                const gate = try cast(s, gate_f32, .bfloat16);
                defer _ = mlx.mlx_array_free(gate);

                // Reference: finish shared partials with ROWS_FINISH_SOURCE, then gated-shared reduce.
                const fin_cfg = mlx.mlx_fast_metal_kernel_config_new();
                defer _ = mlx.mlx_fast_metal_kernel_config_free(fin_cfg);
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(fin_cfg, &.{ rows, dim }, 2, .bfloat16));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(fin_cfg, "OutT", .bfloat16));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(fin_cfg, @divExact(dim, 128) * 32, rows, 1));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(fin_cfg, 32, 1, 1));
                inline for (.{ "ODIM", "ROWS", "NSPLIT", "SB1", "SB2", "SB3" }, .{ dim, rows, nsplit, dim, dim, dim }) |nm, val|
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(fin_cfg, nm, val));
                var fin_k_slot: ?mlx.mlx_fast_metal_kernel = null;
                const fin_k = try kernels.getNamedKernel(&fin_k_slot, "sushi_exl3_rows_finish", &.{ "part", "svh" }, &.{"y"}, project_rows.ROWS_FINISH_SOURCE, project_rows.ROWS_HELPERS);
                defer _ = mlx.mlx_fast_metal_kernel_free(fin_k);
                const fin_ov = try kernels.applyOuts(s, fin_k, &.{ spart, ssvh }, fin_cfg, 1);
                defer _ = mlx.mlx_vector_array_free(fin_ov);
                const shared_fin = try getOut(fin_ov, 0);
                defer _ = mlx.mlx_array_free(shared_fin);

                const want = try kernels.downFinishReduceGatedShared(s, inner, svh, slots, sc, dim, rows, topk, shared_fin, gate);
                defer _ = mlx.mlx_array_free(want);
                const got = try shared_trellis.reduce(s, inner, svh, slots, sc, dim, rows, topk, spart, ssvh, nsplit, gate);
                defer _ = mlx.mlx_array_free(got);

                var cw = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(cw);
                var cg = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(cg);
                try t.expectEqualSlices(u8, try bytesOf(s, want, &cw), try bytesOf(s, got, &cg));
            }
        }
    }
}

test "exl3 rate groups: reduceFused separates bf16 and f32 outputs, rejects zero topk, and guards zero-weight inf" {
    try mlx.requireGpu();
    const t = std.testing;
    const was = mlx.engine.enabled;
    defer mlx.engine.enabled = was;

    const dim: c_int = 256;
    const rows: c_int = 1;
    const topk: c_int = 2;
    const n_el: usize = @intCast(dim);

    var svh_h: [2 * n_el]u16 = @splat(exl3.f32ToF16Bits(1.0));
    var ssvh_h: [n_el]u16 = @splat(exl3.f32ToF16Bits(1.0));
    var inner_fin: [2 * n_el]u16 = @splat(exl3.f32ToF16Bits(0.5));
    var inner_inf = inner_fin;
    for (0..n_el) |i| inner_inf[n_el + i] = if ((i & 1) == 0) 0x7c00 else 0xfc00;
    var sdown_h: [n_el]u16 = @splat(exl3.f32ToF16Bits(0.25));
    const slots_h = [_]u32{ 0, 1 };
    const sc_h = [_]f32{ 0.75, 0.0 };

    for ([_]bool{ false, true }) |on_engine| {
        mlx.engine.enabled = on_engine;
        const s = if (on_engine) mlx.engine.stream() else mlx.gpuStream();
        const scope = host_side.enter(s);
        defer scope.end();

        const svh = try host_side.made(mlx.mlx_array_new_data(&svh_h, &.{ 2, dim }, 2, .float16));
        defer _ = mlx.mlx_array_free(svh);
        const ssvh = try host_side.made(mlx.mlx_array_new_data(&ssvh_h, &.{ 1, dim }, 2, .float16));
        defer _ = mlx.mlx_array_free(ssvh);
        const ifin = try host_side.made(mlx.mlx_array_new_data(&inner_fin, &.{ 2, dim }, 2, .float16));
        defer _ = mlx.mlx_array_free(ifin);
        const iinf = try host_side.made(mlx.mlx_array_new_data(&inner_inf, &.{ 2, dim }, 2, .float16));
        defer _ = mlx.mlx_array_free(iinf);
        const sdown = try host_side.made(mlx.mlx_array_new_data(&sdown_h, &.{ 1, dim }, 2, .float16));
        defer _ = mlx.mlx_array_free(sdown);
        const slots = try host_side.made(mlx.mlx_array_new_data(&slots_h, &.{2}, 1, .uint32));
        defer _ = mlx.mlx_array_free(slots);
        const sc = try host_side.made(mlx.mlx_array_new_data(&sc_h, &.{2}, 1, .float32));
        defer _ = mlx.mlx_array_free(sc);

        var rb: Ragged = .{ .hidden = @intCast(dim), .inter = 128, .experts = 2 };
        rb.svh[2] = svh;
        const se: SharedExpert = .{
            .bank = .{
                .gate = .{ .trellis = .{}, .suh = .{}, .svh = .{} },
                .up = .{ .trellis = .{}, .suh = .{}, .svh = .{} },
                .down = .{ .trellis = .{}, .suh = .{}, .svh = ssvh },
            },
            .dec = .mul1,
        };

        // topk < 1 must be refused cleanly.
        try t.expectError(error.BadExl3Shape, reduceFused(s, ifin, &rb, slots, sc, sdown, se, rows, 0, .bfloat16, null, null, 1));

        // Same (hidden, rows, topk) requested first as bf16 then as f32 must return distinct dtypes (no ReduceKey collision).
        const y_bf = try reduceFused(s, ifin, &rb, slots, sc, sdown, se, rows, topk, .bfloat16, null, null, 1);
        defer _ = mlx.mlx_array_free(y_bf);
        const y_f32 = try reduceFused(s, ifin, &rb, slots, sc, sdown, se, rows, topk, .float32, null, null, 1);
        defer _ = mlx.mlx_array_free(y_f32);
        try t.expectEqual(mlx.mlx_dtype.bfloat16, mlx.mlx_array_dtype(y_bf));
        try t.expectEqual(mlx.mlx_dtype.float32, mlx.mlx_array_dtype(y_f32));

        // Zero-weight Inf slot must remain finite and match finite-only reference.
        const y_inf = try reduceFused(s, iinf, &rb, slots, sc, sdown, se, rows, topk, .float32, null, null, 1);
        defer _ = mlx.mlx_array_free(y_inf);
        try mlx.check(mlx.mlx_array_eval(y_f32));
        try mlx.check(mlx.mlx_array_eval(y_inf));
        const wp = (mlx.mlx_array_data_float32(y_f32) orelse return error.Unreadable)[0..n_el];
        const gp = (mlx.mlx_array_data_float32(y_inf) orelse return error.Unreadable)[0..n_el];
        for (gp) |v| try t.expect(std.math.isFinite(v));
        try t.expectEqualSlices(f32, wp, gp);
    }
}

test "exl3 rate groups: initPoolsAligned rejects odd alignment and tileMajorCopy aligns multi-group pools" {
    try mlx.requireGpu();
    const t = std.testing;
    const s = mlx.gpuStream();

    const pools = [_]Pool{
        .{ .slots = 2, .rates = .{ 32, 32, 32 } },
        .{ .slots = 2, .rates = .{ 64, 64, 64 } },
    };
    const dummy = [_]mlx.mlx_array{ .{}, .{}, .{} };
    try t.expectError(error.Exl3GroupMissing, Ragged.initPoolsAligned(s, 256, 128, &pools, 3, dummy, dummy, dummy));

    // Build a 2-group aligned Ragged (align_words=256) and verify tileMajorCopy aligns every group offset and matches decode.
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const align_w: u64 = 256;
    const hidden: u32 = 256;
    const inter: u32 = 128;
    const rates = [_][3]u32{ .{ 32, 32, 32 }, .{ 64, 64, 64 } };
    const experts = [_]u32{ 2, 2 };
    var f = try Fixture.init(alloc, s, .{ .hidden = hidden, .inter = inter, .rates = &rates, .experts = &experts, .rows = 2, .topk = 3 });
    defer f.deinit();

    // Repack f's trellis into aligned pools so group 1 starts at a 256-word boundary.
    var tr_arrs: [3]mlx.mlx_array = undefined;
    for (0..3) |p| {
        const tiles: u64 = @as(u64, if (p == 2) inter else hidden) / 16 * (@as(u64, if (p == 2) hidden else inter) / 16);
        var total: u64 = 0;
        for (pools) |pl| total = std.mem.alignForward(u64, total, align_w) + @as(u64, pl.slots) * tiles * pl.rates[p];
        const buf = try alloc.alloc(u16, @intCast(total));
        @memset(buf, 0);
        var at: u64 = 0;
        for (pools, 0..) |pl, g| {
            at = std.mem.alignForward(u64, at, align_w);
            const src_tr = switch (p) {
                0 => f.banks[g].gate.trellis,
                1 => f.banks[g].up.trellis,
                else => f.banks[g].down.trellis,
            };
            try mlx.check(mlx.mlx_array_eval(src_tr));
            const src_p = (mlx.mlx_array_data_uint16(src_tr) orelse return error.Unreadable)[0 .. pl.slots * tiles * pl.rates[p]];
            @memcpy(buf[@intCast(at)..][0..src_p.len], src_p);
            at += src_p.len;
        }
        tr_arrs[p] = try host_side.made(mlx.mlx_array_new_data(buf.ptr, &.{@intCast(buf.len)}, 1, .uint16));
    }
    var suh_c: [3]mlx.mlx_array = undefined;
    var svh_c: [3]mlx.mlx_array = undefined;
    for (0..3) |p| {
        suh_c[p] = mlx.mlx_array_new();
        svh_c[p] = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_array_set(&suh_c[p], f.rb.suh[p]));
        try mlx.check(mlx.mlx_array_set(&svh_c[p], f.rb.svh[p]));
    }
    var aligned = try Ragged.initPoolsAligned(s, hidden, inter, &pools, align_w, tr_arrs, suh_c, svh_c);
    defer aligned.deinit();

    var tm = try tileMajorCopy(s, &aligned);
    defer tm.deinit();
    try t.expectEqual(align_w, tm.align_words);
    try mlx.check(mlx.mlx_array_eval(tm.meta));
    const meta = (mlx.mlx_array_data_uint32(tm.meta) orelse return error.Unreadable)[0 .. tm.experts * META_WORDS];
    // Group 1 starts at expert 2; its gate/up/down base u32-word offsets (meta slots 4, 5, 6) must be aligned to align_w/2.
    for ([_]usize{ 4, 5, 6 }) |slot_idx| {
        try t.expectEqual(@as(u32, 0), meta[2 * META_WORDS + slot_idx] % @as(u32, @intCast(align_w / 2)));
    }

    const want = try moeDecode(s, f.x, &aligned, f.slots, f.scores, f.topk(), .float32, null, null);
    defer _ = mlx.mlx_array_free(want);
    const got = try moeDecode(s, f.x, &tm, f.slots, f.scores, f.topk(), .float32, null, null);
    defer _ = mlx.mlx_array_free(got);
    var cw = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cw);
    var cg = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cg);
    try t.expectEqualSlices(u8, try bytesOf(s, want, &cw), try bytesOf(s, got, &cg));
}

test "exl3 fold_gated and rate_groups gatedFold run with shared logit on engine" {
    try mlx.requireGpu();
    const fold_gated = @import("fold_gated.zig");
    const t = std.testing;
    const was = mlx.engine.enabled;
    defer mlx.engine.enabled = was;

    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();

    const hidden: c_int = 256;
    const inter: c_int = 128;
    const width: c_int = 128;
    const gs: c_int = 64;
    const rows: c_int = 2;
    const topk: c_int = 2;
    const dec: exl3.Decode = .{ .codebook = .mcg, .window = .w16 };
    kernels.setDecodeParams(dec);
    defer kernels.setDecodeParams(.mul1);

    // Prepare deterministic host payloads for affine8 shared expert + logit bank + sigmoid LUT.
    var prng = std.Random.DefaultPrng.init(0xf01d_1091);
    const rnd = prng.random();
    const gw_h = try alloc.alloc(u32, @intCast(width * @divExact(hidden, 4)));
    for (gw_h) |*v| v.* = rnd.int(u32);
    const gsc_h = try alloc.alloc(u16, @intCast(width * @divExact(hidden, gs)));
    for (gsc_h) |*v| v.* = exl3.f32ToF16Bits(0.01);
    const gbi_h = try alloc.alloc(u16, @intCast(width * @divExact(hidden, gs)));
    @memset(gbi_h, 0);
    const dw_h = try alloc.alloc(u32, @intCast(hidden * @divExact(width, 4)));
    for (dw_h) |*v| v.* = rnd.int(u32);
    const dsc_h = try alloc.alloc(u16, @intCast(hidden * @divExact(width, gs)));
    for (dsc_h) |*v| v.* = exl3.f32ToF16Bits(0.01);
    const dbi_h = try alloc.alloc(u16, @intCast(hidden * @divExact(width, gs)));
    @memset(dbi_h, 0);
    const lw_h = try alloc.alloc(u32, @intCast(@divExact(hidden, 4)));
    for (lw_h) |*v| v.* = rnd.int(u32);
    const lsc_h = try alloc.alloc(u16, @intCast(@divExact(hidden, gs)));
    for (lsc_h) |*v| v.* = exl3.f32ToF16Bits(0.01);
    const lbi_h = try alloc.alloc(u16, @intCast(@divExact(hidden, gs)));
    @memset(lbi_h, 0);
    const sig_h = try alloc.alloc(u16, 65536);
    for (sig_h, 0..) |*v, i| {
        const x_f: f32 = @bitCast(@as(u32, @intCast(i)) << 16);
        const s_f: f32 = if (std.math.isFinite(x_f)) 1.0 / (1.0 + @exp(-std.math.clamp(x_f, -20.0, 20.0))) else 0.5;
        v.* = @truncate(@as(u32, @bitCast(s_f)) >> 16);
    }

    var single_bytes: [2][]u8 = undefined;
    var ragged_bytes: [2][]u8 = undefined;

    for ([_]bool{ false, true }, 0..) |on_engine, pass_i| {
        mlx.engine.enabled = on_engine;
        const s = if (on_engine) mlx.engine.stream() else mlx.gpuStream();
        const scope = host_side.enter(s);
        defer scope.end();

        const rates = [_][3]u32{ .{ 64, 64, 64 }, .{ 32, 32, 32 } };
        const experts = [_]u32{ 2, 2 };
        var f = try Fixture.init(alloc, s, .{ .hidden = @intCast(hidden), .inter = @intCast(inter), .rates = &rates, .experts = &experts, .rows = @intCast(rows), .topk = @intCast(topk), .seed = 0x7711 });
        defer f.deinit();

        const x_bf = try cast(s, f.x, .bfloat16);
        defer _ = mlx.mlx_array_free(x_bf);
        var x3 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x3);
        try mlx.check(mlx.mlx_reshape(&x3, x_bf, &[_]c_int{ 1, rows, hidden }, 3, s));
        var inds3 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(inds3);
        try mlx.check(mlx.mlx_reshape(&inds3, f.slots, &[_]c_int{ 1, rows, topk }, 3, s));
        var scores3 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(scores3);
        try mlx.check(mlx.mlx_reshape(&scores3, f.scores, &[_]c_int{ 1, rows, topk }, 3, s));

        // Single-bank expert ids must stay within f.banks[0] (2 experts).
        const s_ids = [_]u32{ 0, 1, 1, 0 };
        const s_inds = try host_side.made(mlx.mlx_array_new_data(&s_ids, &.{ 1, rows, topk }, 3, .uint32));
        defer _ = mlx.mlx_array_free(s_inds);

        const mkBf = struct {
            fn f16ToBf(st: mlx.mlx_stream, src: []const u16, shape: []const c_int) !mlx.mlx_array {
                const h = try host_side.made(mlx.mlx_array_new_data(src.ptr, shape.ptr, @intCast(shape.len), .float16));
                defer _ = mlx.mlx_array_free(h);
                return cast(st, h, .bfloat16);
            }
        }.f16ToBf;

        const gw = try host_side.made(mlx.mlx_array_new_data(gw_h.ptr, &.{ width, @divExact(hidden, 4) }, 2, .uint32));
        defer _ = mlx.mlx_array_free(gw);
        const gsc = try mkBf(s, gsc_h, &.{ width, @divExact(hidden, gs) });
        defer _ = mlx.mlx_array_free(gsc);
        const gbi = try mkBf(s, gbi_h, &.{ width, @divExact(hidden, gs) });
        defer _ = mlx.mlx_array_free(gbi);
        const dw = try host_side.made(mlx.mlx_array_new_data(dw_h.ptr, &.{ hidden, @divExact(width, 4) }, 2, .uint32));
        defer _ = mlx.mlx_array_free(dw);
        const dsc = try mkBf(s, dsc_h, &.{ hidden, @divExact(width, gs) });
        defer _ = mlx.mlx_array_free(dsc);
        const dbi = try mkBf(s, dbi_h, &.{ hidden, @divExact(width, gs) });
        defer _ = mlx.mlx_array_free(dbi);
        const lw = try host_side.made(mlx.mlx_array_new_data(lw_h.ptr, &.{ 1, @divExact(hidden, 4) }, 2, .uint32));
        defer _ = mlx.mlx_array_free(lw);
        const lsc = try mkBf(s, lsc_h, &.{ 1, @divExact(hidden, gs) });
        defer _ = mlx.mlx_array_free(lsc);
        const lbi = try mkBf(s, lbi_h, &.{ 1, @divExact(hidden, gs) });
        defer _ = mlx.mlx_array_free(lbi);
        const sig = try host_side.made(mlx.mlx_array_new_data(sig_h.ptr, &.{65536}, 1, .bfloat16));
        defer _ = mlx.mlx_array_free(sig);

        const sh: riders.Shared = .{
            .gate = .{ .weight = gw, .scales = gsc, .biases = gbi },
            .up = .{ .weight = gw, .scales = gsc, .biases = gbi },
            .down = .{ .weight = dw, .scales = dsc, .biases = dbi },
            .sigmoid = sig,
            .logit = .{ .weight = lw, .scales = lsc, .biases = lbi },
        };

        // Both fold_gated (single bank) and rate_groups (mixed ragged) with sh.logit != null and gate == null
        // must succeed on the Cooler engine (down stage must not emit a bogus `_logit` kernel suffix).
        var stage_tag: []const u8 = "single";
        errdefer std.debug.print("fold_gated test failed at on_engine={any} stage={s}\n", .{ on_engine, stage_tag });
        const y_single = (try fold_gated.moeGatedSharedFolded(s, x3, f.banks[0], s_inds, scores3, dec, sh, null)) orelse return error.TestUnexpectedResult;
        defer _ = mlx.mlx_array_free(y_single);
        stage_tag = "ragged";
        const y_ragged = (try moeGatedSharedFolded(s, x3, &f.rb, inds3, scores3, dec, sh, null)) orelse return error.TestUnexpectedResult;
        defer _ = mlx.mlx_array_free(y_ragged);
        stage_tag = "bytes_single";
        var c1 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(c1);
        var c2 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(c2);
        single_bytes[pass_i] = try alloc.dupe(u8, try bytesOf(s, y_single, &c1));
        stage_tag = "bytes_ragged";
        ragged_bytes[pass_i] = try alloc.dupe(u8, try bytesOf(s, y_ragged, &c2));
    }
    try t.expectEqualSlices(u8, single_bytes[0], single_bytes[1]);
    try t.expectEqualSlices(u8, ragged_bytes[0], ragged_bytes[1]);
}

test "exl3 rate groups: gated fold prepared modes are bit-identical to fused on MLX and Cooler" {
    const t = std.testing;
    try mlx.requireGpu();
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();

    const hidden: c_int = 256;
    const inter: c_int = 128;
    const width: c_int = 128;
    const topk: c_int = 2;
    const gs: c_int = 64;
    const rates = [_][3]u32{ .{ 32, 32, 32 }, .{ 48, 48, 48 } };
    const experts = [_]u32{ 2, 2 };
    const dec = exl3.Decode.tabled(.spec1, .w15);

    var prng = std.Random.DefaultPrng.init(0x51a7_2026);
    const rnd = prng.random();
    const gw_h = try alloc.alloc(u32, @intCast(@divExact(width * hidden, 4)));
    for (gw_h) |*v| v.* = rnd.int(u32);
    const gsc_h = try alloc.alloc(u16, @intCast(@divExact(width * hidden, gs)));
    const gbi_h = try alloc.alloc(u16, gsc_h.len);
    for (gsc_h, gbi_h) |*sc, *bi| {
        sc.* = exl3.f32ToF16Bits((rnd.float(f32) + 0.125) / 128.0);
        bi.* = exl3.f32ToF16Bits((rnd.float(f32) - 0.5) * 0.5);
    }
    const dw_h = try alloc.alloc(u32, @intCast(@divExact(hidden * width, 4)));
    for (dw_h) |*v| v.* = rnd.int(u32);
    const dsc_h = try alloc.alloc(u16, @intCast(@divExact(hidden * width, gs)));
    const dbi_h = try alloc.alloc(u16, dsc_h.len);
    for (dsc_h, dbi_h) |*sc, *bi| {
        sc.* = exl3.f32ToF16Bits((rnd.float(f32) + 0.125) / 128.0);
        bi.* = exl3.f32ToF16Bits((rnd.float(f32) - 0.5) * 0.5);
    }
    const lw_h = try alloc.alloc(u32, @intCast(@divExact(hidden, 4)));
    for (lw_h) |*v| v.* = rnd.int(u32);
    const lsc_h = try alloc.alloc(u16, @intCast(@divExact(hidden, gs)));
    const lbi_h = try alloc.alloc(u16, lsc_h.len);
    for (lsc_h, lbi_h) |*sc, *bi| {
        sc.* = exl3.f32ToF16Bits((rnd.float(f32) + 0.125) / 128.0);
        bi.* = exl3.f32ToF16Bits((rnd.float(f32) - 0.5) * 0.5);
    }
    const sig_h = try alloc.alloc(u16, 65536);
    for (sig_h, 0..) |*v, i| {
        const x_f: f32 = @bitCast(@as(u32, @intCast(i)) << 16);
        const y_f: f32 = if (std.math.isFinite(x_f)) 1.0 / (1.0 + @exp(-x_f)) else 0.0;
        v.* = @truncate(@as(u32, @bitCast(y_f)) >> 16);
    }

    const mkBf = struct {
        fn f16ToBf(st: mlx.mlx_stream, src: []const u16, shape: []const c_int) !mlx.mlx_array {
            const h = try host_side.made(mlx.mlx_array_new_data(src.ptr, shape.ptr, @intCast(shape.len), .float16));
            defer _ = mlx.mlx_array_free(h);
            return cast(st, h, .bfloat16);
        }
    }.f16ToBf;

    const was = mlx.engine.enabled;
    defer mlx.engine.enabled = was;
    defer gated_fold_mode_override = null;

    for ([_]c_int{ 1, 2 }) |rows| {
        var ref_bytes: ?[]u8 = null;
        for ([_]bool{ false, true }) |on_engine| {
            mlx.engine.enabled = on_engine;
            const s = if (on_engine) mlx.engine.stream() else mlx.gpuStream();
            kernels.setDecodeParams(dec);
            defer kernels.setDecodeParams(.mul1);

            var f = try Fixture.init(alloc, s, .{
                .hidden = @intCast(hidden),
                .inter = @intCast(inter),
                .rates = &rates,
                .experts = &experts,
                .rows = @intCast(rows),
                .topk = @intCast(topk),
                .banks = .{ 0.0126, 1.03, 0.0083, 1.009 },
                .x_scale = 8,
            });
            defer f.deinit();

            const x_bf = try cast(s, f.x, .bfloat16);
            defer _ = mlx.mlx_array_free(x_bf);
            var x3 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(x3);
            try mlx.check(mlx.mlx_reshape(&x3, x_bf, &[_]c_int{ 1, rows, hidden }, 3, s));
            var inds3 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(inds3);
            try mlx.check(mlx.mlx_reshape(&inds3, f.slots, &[_]c_int{ 1, rows, topk }, 3, s));
            var scores3 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(scores3);
            try mlx.check(mlx.mlx_reshape(&scores3, f.scores, &[_]c_int{ 1, rows, topk }, 3, s));

            const gw = try host_side.made(mlx.mlx_array_new_data(gw_h.ptr, &.{ width, @divExact(hidden, 4) }, 2, .uint32));
            defer _ = mlx.mlx_array_free(gw);
            const gsc = try mkBf(s, gsc_h, &.{ width, @divExact(hidden, gs) });
            defer _ = mlx.mlx_array_free(gsc);
            const gbi = try mkBf(s, gbi_h, &.{ width, @divExact(hidden, gs) });
            defer _ = mlx.mlx_array_free(gbi);
            const dw = try host_side.made(mlx.mlx_array_new_data(dw_h.ptr, &.{ hidden, @divExact(width, 4) }, 2, .uint32));
            defer _ = mlx.mlx_array_free(dw);
            const dsc = try mkBf(s, dsc_h, &.{ hidden, @divExact(width, gs) });
            defer _ = mlx.mlx_array_free(dsc);
            const dbi = try mkBf(s, dbi_h, &.{ hidden, @divExact(width, gs) });
            defer _ = mlx.mlx_array_free(dbi);
            const lw = try host_side.made(mlx.mlx_array_new_data(lw_h.ptr, &.{ 1, @divExact(hidden, 4) }, 2, .uint32));
            defer _ = mlx.mlx_array_free(lw);
            const lsc = try mkBf(s, lsc_h, &.{ 1, @divExact(hidden, gs) });
            defer _ = mlx.mlx_array_free(lsc);
            const lbi = try mkBf(s, lbi_h, &.{ 1, @divExact(hidden, gs) });
            defer _ = mlx.mlx_array_free(lbi);
            const sig = try host_side.made(mlx.mlx_array_new_data(sig_h.ptr, &.{65536}, 1, .bfloat16));
            defer _ = mlx.mlx_array_free(sig);

            const sh: riders.Shared = .{
                .gate = .{ .weight = gw, .scales = gsc, .biases = gbi },
                .up = .{ .weight = gw, .scales = gsc, .biases = gbi },
                .down = .{ .weight = dw, .scales = dsc, .biases = dbi },
                .sigmoid = sig,
                .logit = .{ .weight = lw, .scales = lsc, .biases = lbi },
            };

            const modes = [_]GatedFoldMode{ .fused, .down_prep, .both_prep, .split_down_prep };
            for (modes) |mode| {
                gated_fold_mode_override = mode;
                const y = (try moeGatedSharedFolded(s, x3, &f.rb, inds3, scores3, dec, sh, null)) orelse return error.TestUnexpectedResult;
                defer _ = mlx.mlx_array_free(y);
                var c = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(c);
                const got = try bytesOf(s, y, &c);
                if (ref_bytes) |want| {
                    try t.expectEqualSlices(u8, want, got);
                } else {
                    ref_bytes = try alloc.dupe(u8, got);
                }
            }
            if (on_engine) {
                mlx.engine.seal(true);
                defer mlx.engine.seal(false);
                const late_before = mlx.engine.latePipelines();
                for (modes) |mode| {
                    gated_fold_mode_override = mode;
                    const y = (try moeGatedSharedFolded(s, x3, &f.rb, inds3, scores3, dec, sh, null)) orelse return error.TestUnexpectedResult;
                    defer _ = mlx.mlx_array_free(y);
                    var c = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(c);
                    try t.expectEqualSlices(u8, ref_bytes.?, try bytesOf(s, y, &c));
                }
                try t.expectEqual(late_before, mlx.engine.latePipelines());
            }
        }
    }
}

test "exl3 rate groups: Flash-Next standalone prepared policy keeps gatedFold active and skips group=2" {
    const t = std.testing;
    const flash = std.mem.zeroInit(Ragged, .{ .hidden = 2560, .inter = 640 });
    const deepseek = std.mem.zeroInit(Ragged, .{ .hidden = 5120, .inter = 2304 });
    const deepseek_tp2 = std.mem.zeroInit(Ragged, .{ .hidden = 5120, .inter = 1152 });
    const hy4 = std.mem.zeroInit(Ragged, .{ .hidden = 1536, .inter = 1536 });
    try t.expect(!preparedOn(&flash));
    try t.expect(preparedOnRows(&flash, 1));
    try t.expect(preparedOnRows(&flash, 4));
    try t.expect(!groupedOn(&flash));
    try t.expectEqual(GatedFoldMode.split_down_prep, gatedFoldModeFor(&flash, 1));
    try t.expectEqual(GatedFoldMode.both_prep, gatedFoldModeFor(&flash, 2));
    try t.expectEqual(GatedFoldMode.both_prep, gatedFoldModeFor(&flash, 4));
    try t.expect(preparedOn(&deepseek));
    try t.expect(preparedOnRows(&deepseek, 1));
    try t.expect(groupedOn(&deepseek));
    try t.expect(preparedOn(&deepseek_tp2));
    try t.expect(preparedOnRows(&deepseek_tp2, 1));
    try t.expect(groupedOn(&deepseek_tp2));
    try t.expect(!preparedOn(&hy4));
    try t.expect(!preparedOnRows(&hy4, 1));
    try t.expect(preparedOnRows(&hy4, 2));
    try t.expect(groupedOn(&hy4));
}

test "exl3 rate groups: 2560x640 ungated fused decode skips group=2 just like standalone decode" {
    const t = std.testing;
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    defer kernels.setDecodeParams(.mul1);
    defer {
        prepared_force = null;
        group_force = null;
        fused_shared_first = null;
        shared_nax_off = false;
        kernels.grouped_widest = 0;
    }
    prepared_force = true;
    shared_nax_off = true;
    const rates = [_][3]u32{.{ 32, 32, 32 }};
    const experts = [_]u32{4};
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var f = try sharedLayer(arena.allocator(), s, 2560, 640, &rates, &experts, 2, 0x2560);
    defer f.deinit();
    var se = try sharedOf(&f);
    defer freeBank(&se.bank);
    try f.redraw(arena.allocator(), 4, 400, null, 0x2561);
    const xb = try cast(s, f.x, .bfloat16);
    defer _ = mlx.mlx_array_free(xb);

    // Standalone decode skips default group=2 on 2560x640 even when prepared.
    kernels.setDecodeParams(.{ .codebook = .pair1, .window = .w16 });
    kernels.grouped_widest = 0;
    const y_none = try moeDecodeClamped(s, xb, &f.rb, f.slots, f.scores, f.topk(), .bfloat16, null, null, 10);
    defer _ = mlx.mlx_array_free(y_none);
    try mlx.check(mlx.mlx_array_eval(y_none));
    try t.expectEqual(@as(c_int, 0), kernels.grouped_widest);

    // Ungated fused decode must agree: default group=0 on 2560x640 unless group_force overrides it.
    kernels.grouped_widest = 0;
    const y_fused = (try moeDecodeClampedSharedFused(s, xb, &f.rb, f.slots, f.scores, f.topk(), .bfloat16, se, 10)) orelse return error.TestUnexpectedResult;
    defer _ = mlx.mlx_array_free(y_fused);
    try mlx.check(mlx.mlx_array_eval(y_fused));
    try t.expectEqual(@as(c_int, 0), kernels.grouped_widest);
}
