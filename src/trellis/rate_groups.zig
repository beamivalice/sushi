//! Rate-grouped EXL3 layers (`.gN` groups, each with its own rates) served from one ragged bank per
//! projection. Decode rows run the served pair GEMV and fused-mid down in one dispatch each, the rate read
//! per threadgroup from a per-expert table; prefill runs each GEMM once per group. Every slot's planes are
//! the served kernels' bytes at its own rate.
const build_options = @import("build_options");
const std = @import("std");
const host = @import("tensor_host");
const mlx = host.tensor;
const host_side = @import("host_side.zig");
const device = @import("sushi_device");
const sources = @import("sushi_trellis_sources");
const policy = sources.policy;
const log = @import("tensor_host").log;
const exl3 = sources.format;
const codebook_tables = sources.codebook_tables;
const kernels = @import("expert_trellis_kernels.zig");
const src_f16 = sources.kernels_source_f16;
const src_fused = sources.kernels_source_fused;
const rg_kernels = sources.rate_groups_kernels;
const kernel_src = @import("kernel_source.zig");
const sorted_windows = @import("sorted_windows.zig");
const group_layout = @import("layout.zig");
const types = @import("types.zig");
const root = types;
const fuse = @import("fuse.zig");
const riders = @import("riders_gated.zig");
const shared_trellis = @import("shared_trellis.zig");
const project_rows = @import("project_rows.zig");
const linear = @import("linear.zig");
const trunk_gemm = @import("trunk_gemm.zig");
const bn128 = @import("moe_i8_bn128.zig");
const moe_i8_bm32 = @import("moe_i8_bm32.zig");
const moe_i8_bn64 = @import("moe_i8_bn64.zig");

comptime {
    std.debug.assert(group_layout.max_groups == rg_kernels.max_groups);
    std.debug.assert(DIRECT_PLANES == rg_kernels.DIRECT_PLANES);
}

pub const max_groups = group_layout.max_groups;

/// u32 words per expert in `Ragged.meta`: the gate, up and down n, the group, the gate, up and down
/// offsets into the ragged trellis in u32 words, and the expert's index inside its group.
pub const META_WORDS: usize = 8;

/// Trellis flat-array offset/length in `u16` elements (the unit of `Ragged.trellis` storage and `align_words`).
pub const U16Elems = enum(u64) {
    _,

    pub inline fn of(v: u64) U16Elems {
        return @fromBackingInt(@intCast(v));
    }

    pub inline fn raw(self: U16Elems) u64 {
        return @backingInt(self);
    }

    pub inline fn add(self: U16Elems, rhs: U16Elems) error{ResidentBytesOverflow}!U16Elems {
        return of(std.math.add(u64, self.raw(), rhs.raw()) catch return error.ResidentBytesOverflow);
    }

    pub inline fn alignUp(self: U16Elems, alignment: U16Elems) U16Elems {
        return of(std.mem.alignForward(u64, self.raw(), alignment.raw()));
    }

    /// Converts an even `u16` element count into `u32` words (2 `u16` elements = 1 `u32` word).
    pub inline fn toU32Words(self: U16Elems) error{BadTrellisShape}!U32Words {
        const v = self.raw();
        if ((v & 1) != 0) return error.BadTrellisShape;
        return U32Words.of(v / 2);
    }

    /// Converts a pool alignment in `u16` elements (`1` or an even positive integer) into a `u32`-word alignment.
    pub inline fn toAlignU32Words(self: U16Elems) error{TrellisGroupMissing}!U32Words {
        const v = self.raw();
        if (v == 0 or (v > 1 and (v & 1) != 0)) return error.TrellisGroupMissing;
        return U32Words.of(@max(1, v / 2));
    }
};

/// Trellis offset/length in `u32` words (the unit of `Ragged.meta[4..7]` and Metal decode kernels).
pub const U32Words = enum(u64) {
    _,

    pub inline fn of(v: u64) U32Words {
        return @fromBackingInt(@intCast(v));
    }

    pub inline fn raw(self: U32Words) u64 {
        return @backingInt(self);
    }

    pub inline fn add(self: U32Words, rhs: U32Words) error{ResidentBytesOverflow}!U32Words {
        return of(std.math.add(u64, self.raw(), rhs.raw()) catch return error.ResidentBytesOverflow);
    }

    pub inline fn alignUp(self: U32Words, alignment: U32Words) U32Words {
        return of(std.mem.alignForward(u64, self.raw(), alignment.raw()));
    }

    pub inline fn toU32(self: U32Words) error{ResidentBytesOverflow}!u32 {
        return std.math.cast(u32, self.raw()) orelse error.ResidentBytesOverflow;
    }
};

/// Explicit conversion from even `u16` elements to `u32` words (zero runtime overhead).
pub inline fn toU32Words(e: U16Elems) error{BadTrellisShape}!U32Words {
    return e.toU32Words();
}

/// Patch a TP1 metadata copy in place. Trellis offsets here count uint32
/// words (`U32Words`) while the checkpoint's n counts uint16 elements per tile (`U16Elems`).
pub fn shiftExpertMeta(meta: []u32, pair_major: bool, hidden_tiles: u32, inter_tile_lo: u32) !void {
    if (meta.len % META_WORDS != 0 or inter_tile_lo % 8 != 0) return error.BadTrellisShape;
    const tiles = @as(u64, hidden_tiles) * inter_tile_lo;
    for (0..meta.len / META_WORDS) |eid| {
        const row = meta[eid * META_WORDS ..][0..META_WORDS];
        for (0..3) |pi| {
            if (pair_major == (pi == 2)) continue;
            const rate = row[pi];
            if (exl3.kFromPackedDim(rate) == null) return error.BadTrellisShape;
            const elems = U16Elems.of(std.math.mul(u64, tiles, rate) catch return error.ResidentBytesOverflow);
            const delta = try toU32Words(elems);
            const next = try U32Words.of(row[4 + pi]).add(delta);
            row[4 + pi] = try next.toU32();
        }
    }
}

/// One rate group's slots in a streamed layer: `slots` slots at the group's gate, up and down rates.
pub const Pool = types.Pool;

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
    /// Full model expert count when this bank is a partial streamed cache (`0` = use `experts`).
    model_experts: u32 = 0,
    hidden: c_int = 0,
    inter: c_int = 0,
    /// Channel offset in the resident expert. Group trellises keep their full shape.
    inter_lo: ?c_int = null,
    inter_stride: c_int = 0,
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

    /// Model-level expert count for dispatch-policy thresholds (`model_experts` when set, else `experts`).
    pub fn policyExperts(self: *const Ragged) u32 {
        return if (self.model_experts != 0) self.model_experts else self.experts;
    }

    /// Pool alignment in branded `u16` elements (`align_words` keeps raw `u64` layout for `types.Ragged` ABI).
    pub inline fn alignElems(self: *const Ragged) U16Elems {
        return U16Elems.of(self.align_words);
    }

    pub fn shardMeta(self: *const Ragged, s: mlx.mlx_stream, inter_lo: u32) anyerror!mlx.mlx_array {
        if (self.hidden <= 0 or self.inter <= 0 or inter_lo >= self.inter or inter_lo % 128 != 0)
            return error.BadTrellisShape;
        const len = @as(usize, self.experts) * META_WORDS;
        if (mlx.mlx_array_size(self.meta) != len) return error.BadTrellisShape;
        try mlx.check(mlx.mlx_array_eval(self.meta));
        const source = mlx.mlx_array_data_uint32(self.meta) orelse return error.Unreadable;
        const words = try std.heap.page_allocator.dupe(u32, source[0..len]);
        defer std.heap.page_allocator.free(words);
        try shiftExpertMeta(words, self.tile_major, @intCast(@divExact(self.hidden, 16)), inter_lo / 16);
        return metaTable(s, words);
    }

    fn tileDimsOf(order: exl3.TileOrder, shape: []const c_int) ?group_layout.TileDims {
        if (shape.len > 5) return null;
        var wide: [5]u64 = undefined;
        for (shape, 0..) |d, i| {
            if (d <= 0) return null;
            wide[i] = @intCast(d);
        }
        return group_layout.tileDims(order, wide[0..shape.len]);
    }

    const InitMeta = struct {
        order: exl3.TileOrder,
        hidden: c_int,
        inter: c_int,
        count: usize,
        experts: u32,
        base: [max_groups]u32,
        experts_of: [max_groups]u32,
        rates: [max_groups][3]u32,
    };

    fn parseInitBanks(banks: []const root.Bank) !InitMeta {
        if (banks.len == 0 or banks.len > max_groups) return error.TrellisGroupMissing;
        const g0 = mlx.getShape(banks[0].gate.trellis);
        const order: exl3.TileOrder = if (g0.len == 5) .pair_major else if (g0.len == 4) .pack else return error.BadTrellisShape;
        const dims0 = tileDimsOf(order, g0) orelse return error.BadTrellisShape;
        const hidden_u64 = std.math.mul(u64, dims0.it, 16) catch return error.BadTrellisShape;
        const inter_u64 = std.math.mul(u64, dims0.ot, 16) catch return error.BadTrellisShape;
        var out: InitMeta = .{
            .order = order,
            .hidden = std.math.cast(c_int, hidden_u64) orelse return error.BadTrellisShape,
            .inter = std.math.cast(c_int, inter_u64) orelse return error.BadTrellisShape,
            .count = banks.len,
            .experts = 0,
            .base = @splat(0),
            .experts_of = @splat(0),
            .rates = @splat(@splat(0)),
        };
        for (banks, 0..) |bank, g| {
            const projs = [3]root.Proj{ bank.gate, bank.up, bank.down };
            const gsh = mlx.getShape(bank.gate.trellis);
            if (gsh.len == 0 or gsh[0] <= 0) return error.BadTrellisShape;
            const e = gsh[0];
            for (projs, 0..) |p, pi| {
                const sh = mlx.getShape(p.trellis);
                const in_t: u64 = @intCast(if (pi == 2) out.inter else out.hidden);
                const out_t: u64 = @intCast(if (pi == 2) out.hidden else out.inter);
                const dims = tileDimsOf(order, sh) orelse return error.BadTrellisShape;
                const d_in = std.math.mul(u64, dims.it, 16) catch return error.BadTrellisShape;
                const d_out = std.math.mul(u64, dims.ot, 16) catch return error.BadTrellisShape;
                if (sh[0] != e or d_in != in_t or d_out != out_t) return error.BadTrellisShape;
                const n_usize = std.math.cast(usize, dims.n) orelse return error.BadTrellisShape;
                const rate = exl3.kFromPackedDim(n_usize) orelse return error.BadTrellisShape;
                out.rates[g][pi] = rate.n;
            }
            out.base[g] = out.experts;
            out.experts_of[g] = @intCast(e);
            out.experts = std.math.add(u32, out.experts, @intCast(e)) catch return error.ResidentBytesOverflow;
        }
        return out;
    }

    /// Builds the ragged storage from per-group banks (lazy or evaluated); the banks stay the caller's.
    pub fn init(s: mlx.mlx_stream, banks: []const root.Bank) anyerror!Ragged {
        const parsed = try parseInitBanks(banks);
        var self: Ragged = .{
            .base = parsed.base,
            .experts_of = parsed.experts_of,
            .rates = parsed.rates,
            .count = parsed.count,
            .experts = parsed.experts,
            .hidden = parsed.hidden,
            .inter = parsed.inter,
            .tile_major = parsed.order == .pair_major,
        };
        errdefer self.deinit();
        var meta: std.ArrayList(u32) = .empty;
        defer meta.deinit(std.heap.page_allocator);
        var words: [3]U32Words = @splat(U32Words.of(0));
        const tiles: u64 = @as(u64, @intCast(@divExact(self.hidden, 16))) * @as(u64, @intCast(@divExact(self.inter, 16)));
        for (0..banks.len) |g| {
            const e: usize = self.experts_of[g];
            for (0..e) |local| {
                try meta.appendSlice(std.heap.page_allocator, &.{ self.rates[g][0], self.rates[g][1], self.rates[g][2], @intCast(g) });
                for (0..3) |pi| {
                    const local_words = try toU32Words(U16Elems.of(local * tiles * self.rates[g][pi]));
                    const at = try words[pi].add(local_words);
                    try meta.append(std.heap.page_allocator, try at.toU32());
                }
                try meta.append(std.heap.page_allocator, @intCast(local));
            }
            for (0..3) |pi| {
                const group_words = try toU32Words(U16Elems.of(@as(u64, e) * tiles * self.rates[g][pi]));
                words[pi] = try words[pi].add(group_words);
            }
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
        var at: [3]U16Elems = @splat(U16Elems.of(0));
        for (banks, 0..) |bank, g| {
            const view = self.openView(g);
            const slots: c_int = @intCast(self.experts_of[g]);
            for (0..3) |pi| {
                const p = projOf(bank, pi);
                const in_dim: c_int = if (pi == 2) self.inter else self.hidden;
                const out_dim: c_int = if (pi == 2) self.hidden else self.inter;
                const len = U16Elems.of(mlx.mlx_array_size(p.trellis));
                const next = try at[pi].add(len);
                const lo = std.math.cast(c_int, at[pi].raw()) orelse return error.ResidentBytesOverflow;
                const hi = std.math.cast(c_int, next.raw()) orelse return error.ResidentBytesOverflow;
                const dst = projPtr(view, pi);
                dst.trellis = try rowsView(s, self.trellis[pi], lo, hi, &[_]c_int{ slots, @divExact(in_dim, 16), @divExact(out_dim, 16), @intCast(self.rates[g][pi]) });
                dst.suh = try rowsView(s, self.suh[pi], @intCast(self.base[g]), @intCast(self.base[g] + self.experts_of[g]), mlx.getShape(p.suh));
                dst.svh = try rowsView(s, self.svh[pi], @intCast(self.base[g]), @intCast(self.base[g] + self.experts_of[g]), mlx.getShape(p.svh));
                at[pi] = next;
            }
        }
        return self;
    }

    /// A ragged bank over storage the caller owns, for a streamed layer: each pool's slots are the experts of its
    /// group, so a router id remapped to a global slot id indexes the meta table the way an expert id does in
    /// `init`. `trellis[p]` is the flat U16 storage of projection p (pools back to back), `suh[p]` and `svh[p]` hold
    /// one row per slot over all pools. The handles are retained; the storage stays the caller's.
    pub fn initPools(s: mlx.mlx_stream, hidden: u32, inter: u32, pools: []const Pool, trellis: [3]mlx.mlx_array, suh: [3]mlx.mlx_array, svh: [3]mlx.mlx_array) anyerror!Ragged {
        return initPoolsAligned(s, hidden, inter, pools, 1, trellis, suh, svh);
    }

    /// `initPools` with every pool's trellis starting at a multiple of `align_words` u16 elements, so a pool's first slot
    /// can take a page-aligned read.
    pub fn initPoolsAligned(s: mlx.mlx_stream, hidden: u32, inter: u32, pools: []const Pool, align_words: u64, trellis: [3]mlx.mlx_array, suh: [3]mlx.mlx_array, svh: [3]mlx.mlx_array) anyerror!Ragged {
        const align_elems = U16Elems.of(align_words);
        const align_u32 = try align_elems.toAlignU32Words();
        if (pools.len == 0 or pools.len > max_groups) return error.TrellisGroupMissing;
        var self: Ragged = .{ .align_words = align_elems.raw() };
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
        var words: [3]U32Words = @splat(U32Words.of(0));
        for (pools, 0..) |pool, g| {
            self.rates[g] = pool.rates;
            self.base[g] = self.experts;
            self.experts_of[g] = pool.slots;
            // The meta table counts u32 words (`U32Words`); the flat trellis array, u16 elements (`U16Elems`).
            for (&words) |*w| w.* = w.alignUp(align_u32);
            for (0..pool.slots) |local| {
                try meta.appendSlice(std.heap.page_allocator, &.{ pool.rates[0], pool.rates[1], pool.rates[2], @intCast(g) });
                for (0..3) |pi| {
                    const local_words = try toU32Words(U16Elems.of(local * tiles * pool.rates[pi]));
                    const at = try words[pi].add(local_words);
                    try meta.append(std.heap.page_allocator, try at.toU32());
                }
                try meta.append(std.heap.page_allocator, @intCast(local));
            }
            for (0..3) |pi| {
                const group_words = try toU32Words(U16Elems.of(@as(u64, pool.slots) * tiles * pool.rates[pi]));
                words[pi] = try words[pi].add(group_words);
            }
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
        const align_elems = self.alignElems();
        var at: [3]U16Elems = @splat(U16Elems.of(0));
        for (0..self.count) |g| {
            const view = self.openView(g);
            const slots: c_int = @intCast(self.experts_of[g]);
            for (&at) |*a| a.* = a.alignUp(align_elems);
            for (0..3) |pi| {
                const in_dim: c_int = if (pi == 2) self.inter else self.hidden;
                const out_dim: c_int = if (pi == 2) self.hidden else self.inter;
                const n: u64 = self.rates[g][pi];
                const len = U16Elems.of(@as(u64, self.experts_of[g]) * @as(u64, @intCast(@divExact(in_dim, 16))) * @as(u64, @intCast(@divExact(out_dim, 16))) * n);
                const next = try at[pi].add(len);
                const lo = std.math.cast(c_int, at[pi].raw()) orelse return error.ResidentBytesOverflow;
                const hi = std.math.cast(c_int, next.raw()) orelse return error.ResidentBytesOverflow;
                const dst = projPtr(view, pi);
                dst.trellis = try rowsView(s, self.trellis[pi], lo, hi, &[_]c_int{ slots, @divExact(in_dim, 16), @divExact(out_dim, 16), @intCast(n) });
                dst.suh = try rowsView(s, self.suh[pi], @intCast(self.base[g]), @intCast(self.base[g] + self.experts_of[g]), &[_]c_int{ slots, in_dim });
                dst.svh = try rowsView(s, self.svh[pi], @intCast(self.base[g]), @intCast(self.base[g] + self.experts_of[g]), &[_]c_int{ slots, out_dim });
                at[pi] = next;
            }
        }
    }

    /// A prefill bank over two streamed banks of one layer: each pool g of `cache` whole, then, where `overflow[g] > 0`,
    /// the first `overflow[g]` slots of `spill`'s pool g as a pool of its own. A route's slot ids follow the pools in
    /// that order. The scales are concatenated lazily, so they read the storage when the forward runs.
    pub fn initSplit(s: mlx.mlx_stream, cache: *const Ragged, spill: *const Ragged, overflow: []const u32) anyerror!Ragged {
        if (overflow.len != cache.count) return error.TrellisGroupMissing;
        // A route that spills nothing needs no spill bank, which a resident pack has not made.
        for (overflow) |count| if (count > 0 and (spill.count != cache.count or spill.tile_major != cache.tile_major)) return error.TrellisGroupMissing;
        var self: Ragged = .{
            .hidden = cache.hidden,
            .inter = cache.inter,
            .prefill_only = true,
            .tile_major = cache.tile_major,
            .model_experts = if (cache.model_experts != 0) cache.model_experts else spill.model_experts,
        };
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
                if (self.count == max_groups) return error.TrellisGroupMissing;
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
    pub fn handOff(self: *const Ragged, alloc: std.mem.Allocator, list: *std.ArrayList(mlx.mlx_array)) anyerror!void {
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
pub fn tileMajorCopy(s: mlx.mlx_stream, src: *const Ragged) anyerror!Ragged {
    if (src.tile_major or src.prefill_only) return error.TrellisGroupMissing;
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
        const align_elems = src.alignElems();
        var at = U16Elems.of(0);
        for (0..src.count) |g| {
            at = at.alignUp(align_elems);
            const n: usize = src.rates[g][pi];
            for (0..src.experts_of[g]) |_| {
                const len = it * ot * n;
                const off = std.math.cast(usize, at.raw()) orelse return error.ResidentBytesOverflow;
                if (off + len > from.len) return error.ResidentBytesOverflow;
                group_layout.tileMajor(u16, to[off..][0..len], from[off..][0..len], it, ot, n);
                at = try at.add(U16Elems.of(len));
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

pub fn projPtr(bank: *root.Bank, pi: usize) *root.Proj {
    return switch (pi) {
        0 => &bank.gate,
        1 => &bank.up,
        else => &bank.down,
    };
}

pub fn concat(s: mlx.mlx_stream, parts: []const mlx.mlx_array) !mlx.mlx_array {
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
    if (sh.len > 4) return error.BadTrellisShape;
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

/// The distinct gate/up n pairs, or (`down`) the distinct down n, in ascending order.
fn classesOf(rb: *const Ragged, down: bool, out: *[max_groups]rg_kernels.RateClass) []rg_kernels.RateClass {
    var k: usize = 0;
    for (rb.rates[0..rb.count]) |r| {
        const c: rg_kernels.RateClass = if (down) .{ .gate = r[2] } else .{ .gate = r[0], .up = r[1] };
        for (out[0..k]) |seen| {
            if (std.meta.eql(seen, c)) break;
        } else {
            out[k] = c;
            k += 1;
        }
    }
    std.mem.sortUnstable(rg_kernels.RateClass, out[0..k], {}, struct {
        fn lt(_: void, x: rg_kernels.RateClass, y: rg_kernels.RateClass) bool {
            return x.gate < y.gate or (x.gate == y.gate and x.up < y.up);
        }
    }.lt);
    return out[0..k];
}

const KernelEntry = struct {
    hash: u64,
    kind: rg_kernels.Kind,
    resident: bool = false,
    lowreg: bool = false,
    group: c_int,
    limit: c_int,
    tile_major: bool,
    classes: [max_groups]rg_kernels.RateClass,
    count: usize,
    decode: exl3.Decode,
    kernel: ?mlx.mlx_fast_metal_kernel,
};

var kernel_cache: std.ArrayList(KernelEntry) = .empty;

fn hashMixedKernel(kind: rg_kernels.Kind, classes: []const rg_kernels.RateClass, limit: c_int, group: c_int, tile_major: bool, resident: bool, lowreg: bool, dec: exl3.Decode) u64 {
    var h = std.hash.Wyhash.init(0x9e3779b97f4a7c15);
    const kind_u8: u8 = @backingInt(kind);
    const flags: u8 = (@as(u8, @intFromBool(lowreg)) << 2) | (@as(u8, @intFromBool(tile_major)) << 1) | @intFromBool(resident);
    const cb_u8: u8 = @backingInt(dec.codebook);
    const win_u8: u8 = @backingInt(dec.window);
    h.update(&.{ kind_u8, flags, cb_u8, win_u8 });
    h.update(std.mem.asBytes(&limit));
    h.update(std.mem.asBytes(&group));
    const tbl: u32 = if (dec.table) |t| @intCast(t) else std.math.maxInt(u32);
    h.update(std.mem.asBytes(&tbl));
    h.update(std.mem.sliceAsBytes(classes));
    return h.final();
}

fn header(alloc: std.mem.Allocator, dec: exl3.Decode) ![:0]const u8 {
    return kernel_src.codebookHeader(alloc, dec, false, "", "");
}

/// A kernel per (codebook, window, table, rate classes): the name spells all four, since MLX keys its
/// libraries by name.
fn mixedKernel(kind: rg_kernels.Kind, classes: []const rg_kernels.RateClass, limit: c_int, group: c_int, tile_major: bool, resident: bool) !mlx.mlx_fast_metal_kernel {
    const dec = kernels.activeDecode();
    const down = kind.isDown();
    const lowreg = !down and group == 2 and policy.lowRegPairG2(device.current());
    const h = hashMixedKernel(kind, classes, limit, group, tile_major, resident, lowreg, dec);
    const slot = for (kernel_cache.items) |*k| {
        if (k.hash == h and k.resident == resident and k.lowreg == lowreg and k.kind == kind and k.group == group and k.limit == limit and k.tile_major == tile_major and k.count == classes.len and std.mem.eql(u8, std.mem.sliceAsBytes(k.classes[0..k.count]), std.mem.sliceAsBytes(classes)) and
            k.decode.codebook == dec.codebook and k.decode.window == dec.window and k.decode.table == dec.table) break &k.kernel;
    } else blk: {
        var e: KernelEntry = .{ .hash = h, .resident = resident, .lowreg = lowreg, .kind = kind, .group = group, .limit = limit, .tile_major = tile_major, .classes = undefined, .count = classes.len, .decode = dec, .kernel = null };
        @memcpy(e.classes[0..classes.len], classes);
        try kernel_cache.append(std.heap.page_allocator, e);
        break :blk &kernel_cache.items[kernel_cache.items.len - 1].kernel;
    };
    if (slot.*) |k| return k;
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const use_nsg = (kind == .pair_prepared and !lowreg and group <= 2) or (kind == .down_prepared and group <= 2);
    const src = try rg_kernels.mixedTextNsg(alloc, kind, classes, limit, group, tile_major, lowreg, use_nsg);
    defer alloc.free(src);
    var name: std.ArrayList(u8) = .empty;
    defer name.deinit(alloc);
    try name.print(alloc, "sushi_trellis_rg_{s}_{s}_w{d}", .{ @tagName(kind), @tagName(dec.codebook), dec.window.key() });
    if (group > 0) try name.print(alloc, "_g{d}", .{group});
    if (dec.usesTableKey()) try name.print(alloc, "_t{s}", .{codebook_tables.tables[dec.table.?].digest});
    for (classes) |c| try name.print(alloc, "_{d}x{d}", .{ c.gate, c.up });
    if (limit > 0) try name.print(alloc, "_clamp{d}", .{limit}) else if (limit < 0) try name.print(alloc, "_pclamp{d}", .{@abs(limit)});
    if (lowreg) try name.appendSlice(alloc, "_lr");
    if (tile_major) try name.appendSlice(alloc, "_tm");
    if (resident) try name.appendSlice(alloc, "_resident");
    try name.append(alloc, 0);
    const ins: []const [*:0]const u8 = switch (kind) {
        .pair, .pair_split => &.{ "x", "suhg", "suhu", "tg", "tu", "slots", "meta" },
        .down => &.{ "ig", "iu", "trellis", "svhg", "svhu", "suhd", "slots", "meta" },
        .pair_prepared => &.{ "prep", "tg", "tu", "slots", "meta" },
        .down_prepared => &.{ "middle", "trellis", "slots", "meta" },
    };
    const outs: []const [*:0]const u8 = if (down) &.{"y"} else &.{ "yg", "yu" };
    return kernels.getNamedKernel(slot, @ptrCast(name.items.ptr), ins, outs, if (resident) try rg_kernels.residentBody(alloc, src, .mixed(kind, group, !tile_major, tile_major)) else src, try header(alloc, dec));
}

pub const DecodeKey = struct { stride: c_int = 0, lo: c_int = 0, in_dim: c_int, out_dim: c_int, nslots: c_int, topk: c_int, down: bool, layout: kernels.GemvLayout, group: c_int = 0, shared_nax: bool = false, split_proj: bool = false, nsplit: c_int = 0, nsg: u32 = 4, use_nsg: bool = false };

pub var decode_cfgs: kernel_src.CfgCache(DecodeKey, 16) = .{};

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
    if (key.stride != 0) {
        try ints.append(alloc, .{ .name = "OT_STRIDE", .value = key.stride });
        try ints.append(alloc, .{ .name = "OT_LO", .value = key.lo });
    }
    try ints.append(alloc, .{ .name = "IDIM", .value = key.in_dim });
    try ints.append(alloc, .{ .name = "ODIM", .value = key.out_dim });
    try ints.append(alloc, .{ .name = "FUNNEL", .value = @intFromBool(key.layout.funnel) });
    std.debug.assert(key.layout.tiles == 1 or ((key.group <= 2 or (key.shared_nax and key.group == 4)) and key.layout.tiles == 2));
    try ints.append(alloc, .{ .name = "OTPT", .value = key.layout.tiles });
    if (key.group > 0) {
        try ints.append(alloc, .{ .name = "GROUP", .value = key.group });
    }
    const nsg: c_int = if (key.use_nsg and key.nsg > 0) @intCast(key.nsg) else 4;
    if (key.use_nsg) {
        try ints.append(alloc, .{ .name = "NSG", .value = nsg });
    }
    return .{ .tgs = tgs, .threads = nsg * 32, .ints = ints.items, .outs = outs };
}

fn decodeConfig(key: DecodeKey) !mlx.mlx_fast_metal_kernel_config {
    return decodeConfigIn(std.heap.page_allocator, key);
}

/// The launch is built on an arena: MLX's config keeps its own copies, and the cache evicts, so a kept launch would leak
/// one at every miss.
pub fn decodeConfigIn(gpa: std.mem.Allocator, key_in: DecodeKey) !mlx.mlx_fast_metal_kernel_config {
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
pub fn metaTable(s: mlx.mlx_stream, words: []const u32) !mlx.mlx_array {
    const scope = host_side.enter(s);
    defer scope.end();
    return host_side.made(mlx.mlx_array_new_data(words.ptr, &[_]c_int{@intCast(words.len)}, 1, .uint32));
}

pub fn getOut(v: mlx.mlx_vector_array, i: usize) !mlx.mlx_array {
    var a = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(a);
    try mlx.check(mlx.mlx_vector_array_get(&a, v, i));
    return a;
}

/// Gate and up inner planes (f32, one per K split) for every slot.
fn pairMixed(s: mlx.mlx_stream, x: mlx.mlx_array, rb: *const Ragged, slots: mlx.mlx_array, topk: c_int, classes: []const rg_kernels.RateClass, nsplit: c_int) ![2]mlx.mlx_array {
    const nslots: c_int = @intCast(mlx.mlx_array_size(slots));
    const cfg = try decodeConfig(.{ .stride = @divExact(rb.inter_stride, 16), .lo = @divExact(rb.inter_lo orelse 0, 16), .in_dim = rb.hidden, .out_dim = rb.inter, .nslots = nslots, .topk = topk, .down = false, .layout = kernels.gemvLayout(@divExact(rb.inter, 16)), .nsplit = nsplit });
    const ov = try kernels.applyOuts(s, try mixedKernel(.pair, classes, 0, 0, rb.tile_major, rb.inter_lo != null), &.{ x, rb.suh[0], rb.suh[1], rb.trellis[0], rb.trellis[1], slots, rb.meta }, cfg, 2);
    defer _ = mlx.mlx_vector_array_free(ov);
    const g = try getOut(ov, 0);
    errdefer _ = mlx.mlx_array_free(g);
    return .{ g, try getOut(ov, 1) };
}

/// The fused SwiGLU mid and down GEMV: f16 inner down planes [nslots, hidden].
fn downMixed(s: mlx.mlx_stream, inner: [2]mlx.mlx_array, rb: *const Ragged, slots: mlx.mlx_array, classes: []const rg_kernels.RateClass, limit: c_int, nsplit: c_int) !mlx.mlx_array {
    const nslots: c_int = @intCast(mlx.mlx_array_size(slots));
    const cfg = try decodeConfig(.{ .stride = @divExact(rb.inter_stride, 16), .lo = @divExact(rb.inter_lo orelse 0, 16), .in_dim = rb.inter, .out_dim = rb.hidden, .nslots = nslots, .topk = 0, .down = true, .layout = kernels.gemvLayout(@divExact(rb.hidden, 16)), .nsplit = nsplit });
    const ov = try kernels.applyOuts(s, try mixedKernel(.down, classes, limit, 0, rb.tile_major, rb.inter_lo != null), &.{ inner[0], inner[1], rb.trellis[2], rb.svh[0], rb.svh[1], rb.suh[2], slots, rb.meta }, cfg, 1);
    defer _ = mlx.mlx_vector_array_free(ov);
    return getOut(ov, 0);
}

/// The pair GEMV on the inputs `pairPrepare` made once per slot (a pair threadgroup otherwise re-derives its K span of
/// x, 72 times a slot at DeepSeek's width): the planes `pairMixed` writes, byte for byte.
fn pairPreparedMixed(s: mlx.mlx_stream, prep: mlx.mlx_array, rb: *const Ragged, slots: mlx.mlx_array, topk: c_int, classes: []const rg_kernels.RateClass, group: c_int, nsplit: c_int, sgs: u32) ![2]mlx.mlx_array {
    const nslots: c_int = @intCast(mlx.mlx_array_size(slots));
    const lowreg = group == 2 and policy.lowRegPairG2(device.current());
    const use_nsg = !lowreg and group <= 2;
    const cfg = try decodeConfig(.{ .stride = @divExact(rb.inter_stride, 16), .lo = @divExact(rb.inter_lo orelse 0, 16), .in_dim = rb.hidden, .out_dim = rb.inter, .nslots = nslots, .topk = topk, .down = false, .layout = kernels.groupedLayout(kernels.gemvLayout(@divExact(rb.inter, 16)), group), .group = group, .split_proj = true, .nsplit = nsplit, .nsg = if (use_nsg) sgs else 4, .use_nsg = use_nsg });
    const ov = try kernels.applyOuts(s, try mixedKernel(.pair_prepared, classes, 0, group, rb.tile_major, rb.inter_lo != null), &.{ prep, rb.trellis[0], rb.trellis[1], slots, rb.meta }, cfg, 2);
    defer _ = mlx.mlx_vector_array_free(ov);
    const g = try getOut(ov, 0);
    errdefer _ = mlx.mlx_array_free(g);
    return .{ g, try getOut(ov, 1) };
}

const MidKey = struct { stride: c_int, lo: c_int, dim: c_int, nslots: c_int, nsplit: c_int };

var mid_cfgs: kernel_src.CfgCache(MidKey, 16) = .{};

const MidSlots = [8]struct { limit: c_int = 0, kernel: ?mlx.mlx_fast_metal_kernel = null };
var mid_kernels: [2]MidSlots = @splat(@splat(.{}));

/// The SwiGLU mid and the down input's Hadamard once per slot, `[nslots, inter]` f16: what the fused-mid down
/// otherwise re-derives in every threadgroup of the slot.
pub fn midMixed(s: mlx.mlx_stream, inner: [2]mlx.mlx_array, rb: *const Ragged, slots: mlx.mlx_array, limit: c_int) !mlx.mlx_array {
    return midMixedSlots(s, inner, rb, slots, @intCast(mlx.mlx_array_size(slots)), limit, 0);
}

fn midMixedSlots(s: mlx.mlx_stream, inner: [2]mlx.mlx_array, rb: *const Ragged, slots: mlx.mlx_array, nslots: c_int, limit: c_int, nsplit_in: c_int) !mlx.mlx_array {
    const nsplit: c_int = if (nsplit_in > 0) nsplit_in else @intCast(kernels.pairSplitCountFor(rb.hidden));
    const key: MidKey = .{ .stride = @divExact(rb.inter_stride, 16), .lo = @divExact(rb.inter_lo orelse 0, 16), .dim = rb.inter, .nslots = nslots, .nsplit = nsplit };
    const cfg = mid_cfgs.get(key) orelse blk: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ nslots, rb.inter }, 2, .float16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, @divExact(rb.inter, 128) * 32, nslots, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 32, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "IDIM", rb.inter));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "NSPLIT", nsplit));
        if (rb.inter_lo != null) try addResidentArgs(c, key.stride, key.lo);
        mid_cfgs.put(key, c);
        break :blk c;
    };
    const slot = for (&mid_kernels[@intFromBool(rb.inter_lo != null)]) |*k| {
        if (k.kernel == null or k.limit == limit) break k;
    } else return error.TrellisGroupMissing;
    if (slot.kernel == null) {
        const alloc = std.heap.page_allocator;
        const clamped = if (limit != 0) try rg_kernels.clampSwiglu(alloc, src_fused.DECODE_MID_SOURCE, limit) else null;
        defer if (clamped) |c| alloc.free(c);
        const text: []const u8 = clamped orelse src_fused.DECODE_MID_SOURCE;
        const src = if (rb.inter_lo != null) try rg_kernels.residentBody(alloc, text, .{ .down = true, .mid = true }) else try alloc.dupeSentinel(u8, text, 0);
        defer alloc.free(src);
        const suffix = if (rb.inter_lo != null) "_resident" else "";
        var name_buf: [64]u8 = undefined;
        const name = if (limit < 0)
            try std.fmt.bufPrint(&name_buf, "sushi_trellis_rg_mid_pclamp{d}{s}\x00", .{ @abs(limit), suffix })
        else
            try std.fmt.bufPrint(&name_buf, "sushi_trellis_rg_mid_clamp{d}{s}\x00", .{ limit, suffix });
        slot.limit = limit;
        slot.kernel = try kernels.getNamedKernel(&slot.kernel, @ptrCast(name.ptr), &.{ "ig", "iu", "svhg", "svhu", "suhd", "slots" }, &.{"prepared"}, src, "");
    }
    const ov = try kernels.applyOuts(s, slot.kernel.?, &.{ inner[0], inner[1], rb.svh[0], rb.svh[1], rb.suh[2], slots }, cfg, 1);
    defer _ = mlx.mlx_vector_array_free(ov);
    return getOut(ov, 0);
}

/// The down GEMV on `midMixed`'s inputs: the plane `downMixed` writes, byte for byte.
fn downPreparedMixed(s: mlx.mlx_stream, middle: mlx.mlx_array, rb: *const Ragged, slots: mlx.mlx_array, classes: []const rg_kernels.RateClass, group: c_int, sgs: u32) !mlx.mlx_array {
    const nslots: c_int = @intCast(mlx.mlx_array_size(slots));
    const use_nsg = group <= 2;
    const cfg = try decodeConfig(.{ .stride = @divExact(rb.inter_stride, 16), .lo = @divExact(rb.inter_lo orelse 0, 16), .in_dim = rb.inter, .out_dim = rb.hidden, .nslots = nslots, .topk = 0, .down = true, .layout = kernels.groupedLayout(kernels.gemvLayout(@divExact(rb.hidden, 16)), group), .group = group, .nsg = if (use_nsg) sgs else 4, .use_nsg = use_nsg });
    const ov = try kernels.applyOuts(s, try mixedKernel(.down_prepared, classes, 0, group, rb.tile_major, rb.inter_lo != null), &.{ middle, rb.trellis[2], slots, rb.meta }, cfg, 1);
    defer _ = mlx.mlx_vector_array_free(ov);
    return getOut(ov, 0);
}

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
        const ot = if (bank.gate.columns) |col| col.ot else g[2];
        if (d[1] != ot or d[2] != g[1]) return null;
        if (g[3] != u[3] or g[3] != d[3] or !kernels.laneServesRate(g[3])) return null;
        const rate = exl3.kFromPackedDim(@intCast(g[3])) orelse return null;
        return .{ .n = rate.n, .pair_coop = kernels.oneRowCoopServes(g[1], ot), .down_coop = kernels.oneRowCoopServes(d[1], d[2]), .hidden = g[1] * 16, .inter = ot * 16 };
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

pub const FuseStage = enum { prep, pair, mid, down };

/// What shapes a fused stage's kernel and launch.
pub const FuseKey = struct {
    inter_stride: c_int = 0,
    inter_lo: c_int = 0,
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
    classes: [max_groups]rg_kernels.RateClass,
    class_count: usize,
    dec: exl3.Decode,
    sdec: exl3.Decode,
    sn: u32,
    coop: bool,
    b_first: bool,
    shared_nax: bool = false,
    shared_smat: bool = false,
    lowreg: bool = false,
    shared_nsplit: c_int = 1,
    nsplit: c_int = 0,
    nsg: u32 = 4,
};

const FusedStage = struct {
    kernel: mlx.mlx_fast_metal_kernel,
    cfg: mlx.mlx_fast_metal_kernel_config,
    hgrid: ?fuse.HorizontalGridParams = null,
};

var fused_stages: std.AutoHashMapUnmanaged(FuseKey, FusedStage) = .empty;

var fused_reduce_kernel: ?mlx.mlx_fast_metal_kernel = null;

const ReduceKey = struct { hidden: c_int, rows: c_int, topk: c_int, out_dtype: mlx.mlx_dtype = .bfloat16, shared_nsplit: c_int = 1, expand_dt: ?mlx.mlx_dtype = null };

var fused_reduce_cfgs: kernel_src.CfgCache(ReduceKey, 16) = .{};

// MLX binds a single row of four post weights as constant. Cooler uses the device load in its metallib.
const reduce_expand_mlx = src_f16.metalReplaceFound(
    rg_kernels.REDUCE_EXPAND_SOURCE,
    "*(const device float4 *)(post + row * 4u)",
    "float4(post[row * 4u], post[row * 4u + 1u], post[row * 4u + 2u], post[row * 4u + 3u])",
);
const reduce_expand_fp32_mlx = src_f16.metalReplaceFound(
    rg_kernels.REDUCE_EXPAND_FP32_SOURCE,
    "*(const device float4 *)(post + row * 4u)",
    "float4(post[row * 4u], post[row * 4u + 1u], post[row * 4u + 2u], post[row * 4u + 3u])",
);
var fused_reduce_expand_kernel: ?mlx.mlx_fast_metal_kernel = null;
var fused_reduce_expand_redo_kernel: ?mlx.mlx_fast_metal_kernel = null;
var fused_reduce_expand_redo_fp32_kernel: ?mlx.mlx_fast_metal_kernel = null;
var fused_reduce_expand_fp32_kernel: ?mlx.mlx_fast_metal_kernel = null;

/// The hyper-connection expand a decode reduce can write its sum through: the stream `x` `[rows, 4, hidden]`, the new
/// stream's `post` `[rows, 4]` and `comb` `[rows, 4, 4]` (f32).
pub const StreamExpand = types.StreamExpand;

var fused_reduce_redo_kernel: ?mlx.mlx_fast_metal_kernel = null;

var fused_reduce_lora_kernel: ?mlx.mlx_fast_metal_kernel = null;

var fused_reduce_expand_lora_kernel: ?mlx.mlx_fast_metal_kernel = null;

const MidLoraKey = struct {
    nslots: c_int,
    rows: c_int,
    inter: c_int,
    nsplit: c_int,
    limit: c_int,
    b_first: bool,
    shared_nax: bool,
    shared_nsplit: c_int,
    write_sact: bool,
};

var mid_lora_stages: std.AutoHashMapUnmanaged(MidLoraKey, FusedStage) = .empty;

/// Test and bench arm: overrides which part's threadgroups the fused grid lists first (null = default per chain).
pub var fused_shared_first: ?bool = null;

/// Test and bench arm: overrides prepared pair/down simdgroup count (`4`, `6`, `8`, or `16`).
pub var pair_sgs_force: ?u32 = null;
pub var down_sgs_force: ?u32 = null;

pub const EnvU32 = struct {
    const NONE: u64 = std.math.maxInt(u64);
    loaded: std.atomic.Value(bool) = .init(false),
    val: std.atomic.Value(u64) = .init(NONE),

    pub fn parse(raw: ?[]const u8) u64 {
        const s = raw orelse return NONE;
        return std.fmt.parseInt(u32, s, 10) catch NONE;
    }

    pub fn get(self: *@This(), comptime name: [*:0]const u8) ?u32 {
        return self.getDual(name, null);
    }

    pub fn getDual(self: *@This(), comptime canonical: [*:0]const u8, comptime legacy: ?[*:0]const u8) ?u32 {
        if (!self.loaded.load(.acquire)) {
            const raw = std.c.getenv(canonical) orelse if (legacy) |leg| std.c.getenv(leg) else null;
            const parsed = parse(if (raw) |r| std.mem.span(r) else null);
            self.val.store(parsed, .release);
            self.loaded.store(true, .release);
        }
        const v = self.val.load(.acquire);
        return if (v == NONE) null else @intCast(v);
    }
};

var env_pair_nsg: EnvU32 = .{};
var env_down_nsg: EnvU32 = .{};
var env_pair_nsplit: EnvU32 = .{};

/// Test and bench arm: disables NAX matmul2d for the multi-row shared expert.
pub var shared_nax_off: bool = false;

/// Test and bench arm: disables `9..64`-row sorted NAX routing (forces SIMD decode).
pub var routed_nax_off: bool = false;

/// Calls redirected from `moeDecodeClamped*` onto the sorted NAX prefill path (`9..64` rows); a test seam.
pub var routed_nax_calls: u64 = 0;

/// One set for each side of the host: an array belongs to the side that made it.
var zero_slot_rows: @import("side_cache.zig").SideCache(usize, kernels.DECODE_ROWS_MAX + 1) = .{};

/// The shared expert's slot ids: expert 0, once per row.
pub fn zeroSlots(rows: usize) !mlx.mlx_array {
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
        .{ "IDIM", in_dim }, .{ "ODIM", out_dim }, .{ "ROWS", rows },     .{ "GROUPS", 1 },
        .{ "TGRP", 4 },      .{ "KPH", 1 },        .{ "NSPLIT", nsplit }, .{ "CHUNK", chunk },
        .{ "FOLD", 0 },      .{ "NHW", n },        .{ "SB1", out_dim },   .{ "SB2", out_dim },
        .{ "SB3", out_dim }, .{ "UNR", unr },      .{ "R32", 1 },         .{ "SW", 1 },
    });
}

fn sharedSmatInts(alloc: std.mem.Allocator, in_dim: c_int, out_dim: c_int, rows: c_int, nsplit: c_int, n: c_int) ![]const fuse.IntArg {
    const slice = @divExact(in_dim, nsplit);
    const kt = @divExact(slice, 16);
    const unr: c_int = if (@rem(kt, 2) == 0) 2 else 1;
    return intArgs(alloc, .{
        .{ "IDIM", in_dim }, .{ "ODIM", out_dim }, .{ "ROWS", rows },     .{ "GROUPS", 1 },
        .{ "TGRP", 4 },      .{ "KPH", 1 },        .{ "NSPLIT", nsplit }, .{ "FOLD", 0 },
        .{ "NHW", n },       .{ "UNR", unr },
    });
}

fn sharedSmatPairBody(alloc: std.mem.Allocator, guard_sg: bool) ![]const u8 {
    const rep =
        \\const bool upper = (threadgroup_position_in_grid.z & 1u) != 0u;
        \\const uint split = uint(threadgroup_position_in_grid.z) >> 1u;
        \\const device half *x = upper ? xu : xg;
        \\const device ushort *trellis = upper ? tu : tg;
        \\device float *y = upper ? yu : yg;
    ;
    const s0 = src_f16.metalReplaceFound(project_rows.ROWS_SMAT_PREPPED_SOURCE, "const uint split = uint(threadgroup_position_in_grid.y);", rep);
    const guard = if (guard_sg) "if (uint(simdgroup_index_in_threadgroup) >= 4u) return;\n" else "";
    return std.mem.concat(alloc, u8, &.{ guard, s0 });
}

fn sharedSmatDownBody(alloc: std.mem.Allocator, guard_sg: bool) ![]const u8 {
    const s0 = src_f16.metalReplaceFound(project_rows.ROWS_SMAT_PREPPED_SOURCE, "const uint split = uint(threadgroup_position_in_grid.y);", "const uint split = uint(threadgroup_position_in_grid.z);");
    const guard = if (guard_sg) "if (uint(simdgroup_index_in_threadgroup) >= 4u) return;\n" else "";
    return std.mem.concat(alloc, u8, &.{ guard, s0 });
}

fn sharedNaxPairBody(alloc: std.mem.Allocator, guard_sg: bool) ![]const u8 {
    const rep =
        \\const bool upper = (threadgroup_position_in_grid.z & 1u) != 0u;
        \\const uint split = uint(threadgroup_position_in_grid.z) >> 1u;
        \\const device half *x = upper ? xu : xg;
        \\const device half *svh = x;
        \\const device ushort *trellis = upper ? tu : tg;
        \\device float *y = upper ? yu : yg;
    ;
    const s0 = src_f16.metalReplaceFound(project_rows.ROWS_NAX_PREPPED_SOURCE, "const uint split = uint(threadgroup_position_in_grid.y);", rep);
    const guard = if (guard_sg) "if (uint(simdgroup_index_in_threadgroup) >= 4u) return;\n" else "";
    return std.mem.concat(alloc, u8, &.{ guard, "typedef bfloat16_t OutT;\n", s0 });
}

fn sharedNaxDownBody(alloc: std.mem.Allocator, guard_sg: bool) ![]const u8 {
    const s0 = src_f16.metalReplaceFound(project_rows.ROWS_NAX_PREPPED_SOURCE, "const uint split = uint(threadgroup_position_in_grid.y);", "const uint split = uint(threadgroup_position_in_grid.z);");
    const guard = if (guard_sg) "if (uint(simdgroup_index_in_threadgroup) >= 4u) return;\n" else "";
    return std.mem.concat(alloc, u8, &.{ guard, "typedef bfloat16_t OutT;\n", s0 });
}

fn sharedHasScales(se: SharedExpert) bool {
    return se.bank.gate.suh.ctx != null and se.bank.up.suh.ctx != null and se.bank.down.suh.ctx != null;
}

fn raggedGeometry(rb: *const Ragged, topk: c_int) policy.Geometry {
    return .{ .hidden = rb.hidden, .inter = rb.inter, .experts = @intCast(rb.experts), .topk = topk, .tile_major = rb.tile_major, .prefill_only = rb.prefill_only };
}

fn raggedOverrides() policy.Overrides {
    return .{
        .prepared = preparedForcePtr().*,
        .group = group_force,
        .gated_fold = gated_fold_mode_override,
        .funnel_off = kernels.funnelOff(),
        .shared_nax_off = shared_nax_off,
        .routed_nax_off = routed_nax_off,
        .gemm_nax_failed = kernels.gemmNaxFailedPtr().*,
        .shared_first = fused_shared_first,
        .pair_splits = kernels.pair_splits_force orelse env_pair_nsplit.getDual("SUSHI_TRELLIS_PAIR_NSPLIT", "SUSHI_EXL3_PAIR_NSPLIT"),
        .pair_sgs = pair_sgs_force orelse env_pair_nsg.getDual("SUSHI_TRELLIS_PAIR_NSG", "SUSHI_EXL3_PAIR_NSG"),
        .down_sgs = down_sgs_force orelse env_down_nsg.getDual("SUSHI_TRELLIS_DOWN_NSG", "SUSHI_EXL3_DOWN_NSG"),
    };
}

pub fn decodePolicyFor(mode: policy.SharedMode, rb: *const Ragged, rows: c_int, topk: c_int, profile: device.Profile, has_shared_scales: bool) policy.DecodePolicy {
    return policy.decodePolicy(mode, raggedGeometry(rb, topk), rows, rows * topk, profile, has_shared_scales, raggedOverrides());
}

/// Multi-row NAX shared expert: matmul2d(16, 32, 16) computes 1..16 rows in one weight pass, avoiding
/// redundant shared-expert weight walks on DSpark verify and prompt-lookup copy-draft rounds.
pub fn sharedNaxActive(rows: c_int, rb: *const Ragged, se: SharedExpert) bool {
    return policy.sharedNaxActive(raggedGeometry(rb, 0), rows, device.current(), sharedHasScales(se), raggedOverrides());
}

/// Single-pass `ROWS_SMAT` shared expert for non-NAX hardware.
pub fn sharedSmatActive(rows: c_int, rb: *const Ragged, se: SharedExpert) bool {
    return !sharedNaxActive(rows, rb, se) and
        policy.sharedSmatActiveFor(raggedGeometry(rb, 0), rows, device.current(), sharedHasScales(se), raggedOverrides());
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

fn fzUsesNsg(k: FuseKey) bool {
    return (k.stage == .pair or k.stage == .down) and ((k.shared_nax and k.group <= 4) or (k.shared_smat and k.group <= 2));
}

fn routedPart(alloc: std.mem.Allocator, k: FuseKey, header_text: []const u8) !fuse.Part {
    const classes = k.classes[0..k.class_count];
    const use_nsg = fzUsesNsg(k);
    switch (k.stage) {
        .prep => return .{
            .launch = .{ .tgs = .{ @divExact(k.hidden, 128), k.nslots, 1 }, .threads = 32, .ints = try intArgs(alloc, .{ .{ "IDIM", k.hidden }, .{ "TOPK", k.topk } }), .outs = try outs1(alloc, try halfOut(alloc, k.nslots * 2, k.hidden)) },
            .body = src_fused.PAIR_PREP_SOURCE,
            .ins = &.{ "x", "suhg", "suhu", "slots" },
            .outs = &.{"prep"},
        },
        .pair => {
            const shared_wide = k.shared_nax or k.shared_smat;
            const lowreg = !shared_wide and k.group == 2 and k.lowreg;
            return .{
                .launch = try decodeLaunch(alloc, .{ .in_dim = k.hidden, .out_dim = k.inter, .nslots = k.nslots, .topk = k.topk, .down = false, .layout = .{ .funnel = k.funnel, .tiles = k.tiles }, .group = k.group, .shared_nax = shared_wide, .split_proj = true, .nsplit = k.nsplit, .nsg = if (use_nsg) k.nsg else 4, .use_nsg = use_nsg }),
                .body = if (k.group > 0)
                    try rg_kernels.mixedGroupedSourceNsg(alloc, .pair_prepared, classes, k.group, k.tile_major, shared_wide, lowreg, use_nsg)
                else
                    try rg_kernels.mixedTextNsg(alloc, .pair_prepared, classes, 0, k.group, k.tile_major, false, use_nsg),
                .ins = &.{ "prep", "tg", "tu", "slots", "meta" },
                .outs = &.{ "yg", "yu" },
                .header = header_text,
            };
        },
        .mid => {
            const nsplit: c_int = if (k.nsplit > 0) k.nsplit else @intCast(kernels.pairSplitCountFor(k.hidden));
            const body = if (k.limit != 0) try rg_kernels.clampSwiglu(alloc, src_fused.DECODE_MID_SOURCE, k.limit) else try alloc.dupe(u8, src_fused.DECODE_MID_SOURCE);
            return .{
                .launch = .{ .tgs = .{ @divExact(k.inter, 128), k.nslots, 1 }, .threads = 32, .ints = try intArgs(alloc, .{ .{ "IDIM", k.inter }, .{ "NSPLIT", nsplit } }), .outs = try outs1(alloc, try halfOut(alloc, k.nslots, k.inter)) },
                .body = body,
                .ins = &.{ "ig", "iu", "svhg", "svhu", "suhd", "slots" },
                .outs = &.{"prepared"},
            };
        },
        .down => {
            const shared_wide = k.shared_nax or k.shared_smat;
            return .{
                .launch = try decodeLaunch(alloc, .{ .in_dim = k.inter, .out_dim = k.hidden, .nslots = k.nslots, .topk = 0, .down = true, .layout = .{ .funnel = k.funnel, .tiles = k.tiles }, .group = k.group, .shared_nax = shared_wide, .nsplit = k.nsplit, .nsg = if (use_nsg) k.nsg else 4, .use_nsg = use_nsg }),
                .body = if (k.group > 0)
                    try rg_kernels.mixedGroupedSourceNsg(alloc, .down_prepared, classes, k.group, k.tile_major, shared_wide, false, use_nsg)
                else
                    try rg_kernels.mixedTextNsg(alloc, .down_prepared, classes, 0, k.group, k.tile_major, false, use_nsg),
                .ins = &.{ "middle", "trellis", "slots", "meta" },
                .outs = &.{"y"},
                .header = header_text,
            };
        },
    }
}

/// The shared chain's kernel for the stage, as `moeSwigluClampedWithShared` runs it on the lane arm.
pub fn sharedPart(alloc: std.mem.Allocator, k: FuseKey, header_text: []const u8) !fuse.Part {
    const rows = k.rows;
    const n: c_int = @intCast(k.sn);
    const grouped_rows = k.coop and rows > 1;
    const tile_pairs = k.coop and rows == 1;
    // Rows a shared-expert weight walk serves at once (`policy.sharedRowsSpan`: 2 at 2, 3 at 3, 4 at 4+);
    // every row keeps its one-row bytes.
    const span: c_int = policy.sharedRowsSpan(rows);
    const groups = if (grouped_rows) @divTrunc(rows + span - 1, span) else rows;
    const pair_tiles = @divExact(k.inter, 16);
    const down_tiles = @divExact(k.hidden, 16);
    const nsplit = k.shared_nsplit;
    const use_nsg = fzUsesNsg(k);
    const snax_threads: c_int = if (use_nsg and k.nsg > 0) @intCast(k.nsg * 32) else 128;
    switch (k.stage) {
        .prep => if (k.shared_nax or k.shared_smat) return .{
            .launch = .{ .tgs = .{ @divExact(k.hidden, 128), rows, 1 }, .threads = 32, .ints = try intArgs(alloc, .{ .{ "IDIM", k.hidden }, .{ "TOPK", 1 } }), .outs = try outs2(alloc, try halfOut(alloc, rows, k.hidden), try halfOut(alloc, rows, k.hidden)) },
            .body = rg_kernels.SHARED_PREPARE_SOURCE,
            .ins = &.{ "x", "suhg", "suhu", "slots" },
            .outs = &.{ "yg", "yu" },
        } else return .{
            .launch = .{ .tgs = .{ @divExact(k.hidden, 128), rows, 1 }, .threads = 32, .ints = try intArgs(alloc, .{ .{ "IDIM", k.hidden }, .{ "TOPK", 1 } }), .outs = try outs2(alloc, try halfOut(alloc, rows, k.hidden), try halfOut(alloc, rows, k.hidden)) },
            .body = src_fused.LANE_PREP_UNSORTED_SOURCE,
            .ins = &.{ "x", "suhg", "suhu", "slots" },
            .outs = &.{ "yg", "yu" },
        },
        .pair => if (k.shared_nax) return .{
            .launch = .{ .tgs = .{ @divExact(k.inter, 128), 1, 2 * nsplit }, .threads = snax_threads, .ints = try sharedNaxInts(alloc, k.hidden, k.inter, rows, nsplit, n), .outs = try outs2(alloc, try typedOut(alloc, rows * nsplit, k.inter, .float32), try typedOut(alloc, rows * nsplit, k.inter, .float32)) },
            .body = try sharedNaxPairBody(alloc, use_nsg),
            .ins = &.{ "xg", "xu", "tg", "tu" },
            .outs = &.{ "yg", "yu" },
            .header = try std.mem.concat(alloc, u8, &.{ header_text, project_rows.ROWS_NAX_FRAGS }),
        } else if (k.shared_smat) return .{
            .launch = .{ .tgs = .{ @divExact(k.inter, 128), 1, 2 * nsplit }, .threads = snax_threads, .ints = try sharedSmatInts(alloc, k.hidden, k.inter, rows, nsplit, n), .outs = try outs2(alloc, try typedOut(alloc, rows * nsplit, k.inter, .float32), try typedOut(alloc, rows * nsplit, k.inter, .float32)) },
            .body = try sharedSmatPairBody(alloc, use_nsg),
            .ins = &.{ "xg", "xu", "tg", "tu" },
            .outs = &.{ "yg", "yu" },
            .header = try std.mem.concat(alloc, u8, &.{ header_text, project_rows.ROWS_SMAT_FRAGS }),
        } else return .{
            .launch = .{ .tgs = .{ if (tile_pairs) @divExact(pair_tiles, 2) else pair_tiles, groups, 2 }, .threads = 128, .ints = try intArgs(alloc, .{ .{ "IDIM", k.hidden }, .{ "ODIM", k.inter }, .{ "NHW", n }, .{ "ROWS", rows }, .{ "SHARED_ROWS", span } }), .outs = try outs2(alloc, try halfOut(alloc, rows, k.inter), try halfOut(alloc, rows, k.inter)) },
            .body = if (grouped_rows) src_fused.SHARED_ROWS_PAIR_SOURCE else if (tile_pairs) src_fused.ONE_ROW_PAIR_SOURCE else src_fused.LANE_PAIR_SOURCE,
            .ins = &.{ "xg", "xu", "tg", "tu", "slots" },
            .outs = &.{ "yg", "yu" },
            .header = header_text,
        },
        .mid => if (k.shared_nax or k.shared_smat) {
            const body = if (k.limit != 0) try rg_kernels.clampSwiglu(alloc, src_fused.DECODE_MID_LINEAR_SOURCE, k.limit) else try alloc.dupe(u8, src_fused.DECODE_MID_LINEAR_SOURCE);
            return .{
                .launch = .{ .tgs = .{ @divExact(k.inter, 128), rows, 1 }, .threads = 32, .ints = try intArgs(alloc, .{ .{ "IDIM", k.inter }, .{ "NSPLIT", nsplit } }), .outs = try outs1(alloc, try halfOut(alloc, rows, k.inter)) },
                .body = body,
                .ins = &.{ "ig", "iu", "svhg", "svhu", "suhd", "slots" },
                .outs = &.{"prepared"},
            };
        } else return .{
            .launch = .{ .tgs = .{ @divExact(k.inter, 128), rows, 1 }, .threads = 32, .ints = try intArgs(alloc, .{ .{ "ODIM", k.inter }, .{ "CLAMP_LIMIT", kernels.encodeClampLimit(k.limit) } }), .outs = try outs1(alloc, try halfOut(alloc, rows, k.inter)) },
            .body = src_fused.DOWN_LANE_MID_SOURCE,
            .ins = &.{ "ig", "iu", "svhg", "svhu", "suhd", "slots" },
            .outs = &.{"yd"},
        },
        .down => if (k.shared_nax) return .{
            .launch = .{ .tgs = .{ @divExact(k.hidden, 128), 1, nsplit }, .threads = snax_threads, .ints = try sharedNaxInts(alloc, k.inter, k.hidden, rows, nsplit, n), .outs = try outs1(alloc, try typedOut(alloc, rows * nsplit, k.hidden, .float32)) },
            .body = try sharedNaxDownBody(alloc, use_nsg),
            .ins = &.{ "x", "trellis", "svh" },
            .outs = &.{"y"},
            .header = try std.mem.concat(alloc, u8, &.{ header_text, project_rows.ROWS_NAX_FRAGS }),
        } else if (k.shared_smat) return .{
            .launch = .{ .tgs = .{ @divExact(k.hidden, 128), 1, nsplit }, .threads = snax_threads, .ints = try sharedSmatInts(alloc, k.inter, k.hidden, rows, nsplit, n), .outs = try outs1(alloc, try typedOut(alloc, rows * nsplit, k.hidden, .float32)) },
            .body = try sharedSmatDownBody(alloc, use_nsg),
            .ins = &.{ "x", "trellis" },
            .outs = &.{"y"},
            .header = try std.mem.concat(alloc, u8, &.{ header_text, project_rows.ROWS_SMAT_FRAGS }),
        } else return .{
            .launch = .{ .tgs = .{ if (tile_pairs) @divExact(down_tiles, 2) else down_tiles, groups, 1 }, .threads = 128, .ints = try intArgs(alloc, .{ .{ "IDIM", k.inter }, .{ "ODIM", k.hidden }, .{ "NHW", n }, .{ "ROWS", rows }, .{ "SHARED_ROWS", span } }), .outs = try outs1(alloc, try halfOut(alloc, rows, k.hidden)) },
            .body = if (grouped_rows) src_fused.SHARED_ROWS_COOP_SOURCE else if (tile_pairs) src_fused.ONE_ROW_COOP_SOURCE else src_fused.DOWN_LANE_COOP_SOURCE,
            .ins = &.{ "x", "trellis", "slots" },
            .outs = &.{"y"},
            .header = header_text,
        },
    }
}

pub fn headerOf(alloc: std.mem.Allocator, dec: exl3.Decode) ![:0]const u8 {
    return header(alloc, dec);
}

/// Built on an arena: the kernel and its config are MLX's copies of what the build made.
pub fn buildStage(gpa: std.mem.Allocator, k: FuseKey) !FusedStage {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const alloc = arena.allocator();
    const coded = k.stage == .pair or k.stage == .down;
    var a = try routedPart(alloc, k, if (coded) try headerOf(alloc, k.dec) else "");
    if (coded and k.group > 0) {
        a.body = try std.mem.replaceOwned(u8, alloc, a.body, "threadgroups_per_grid.y", "FZ_AY");
    }
    const b = try sharedPart(alloc, k, if (coded) try headerOf(alloc, k.sdec) else "");
    if (!coded) {
        comptime fuse.assertStaticThreads(32, 32);
    } else if (!fzUsesNsg(k)) {
        comptime fuse.assertStaticThreads(128, 128);
    }
    const full = try fuse.sourceHorizontal(alloc, a, b);
    const resident = k.inter_stride != 0 and k.stage != .prep;
    var rules = rg_kernels.ResidentRules.mixed(if (k.stage == .pair) .pair_prepared else .down_prepared, k.group, !k.tile_major, k.tile_major);
    if (k.stage == .mid) rules = .{ .down = true, .mid = true };
    rules.shared_nax_pair = k.stage == .pair and (k.shared_nax or k.shared_smat);
    const src = if (resident) try rg_kernels.residentBody(alloc, full, rules) else full;
    const head = try fuse.header(alloc, a, b);
    var name: std.ArrayList(u8) = .empty;
    try name.print(alloc, "sushi_trellis_fz_{s}_{s}_w{d}", .{ @tagName(k.stage), @tagName(k.dec.codebook), k.dec.window.key() });
    if (k.dec.usesTableKey()) try name.print(alloc, "_t{s}", .{codebook_tables.tables[k.dec.table.?].digest});
    try name.print(alloc, "_s{s}_w{d}_n{d}", .{ @tagName(k.sdec.codebook), k.sdec.window.key(), k.sn });
    if (k.sdec.usesTableKey()) try name.print(alloc, "_t{s}", .{codebook_tables.tables[k.sdec.table.?].digest});
    if (coded) {
        for (k.classes[0..k.class_count]) |c| try name.print(alloc, "_{d}x{d}", .{ c.gate, c.up });
        try name.print(alloc, "_g{d}", .{k.group});
    }
    if (k.stage == .mid) {
        if (k.limit < 0) try name.print(alloc, "_pclamp{d}", .{@abs(k.limit)}) else try name.print(alloc, "_clamp{d}", .{k.limit});
    }
    if (k.coop) try name.appendSlice(alloc, if (k.rows == 1) "_one" else "_shared_rows");
    if (k.shared_nax) try name.appendSlice(alloc, "_snax");
    if (k.shared_smat) try name.appendSlice(alloc, "_smat");
    if (k.stage == .pair and !k.shared_nax and !k.shared_smat and k.group == 2 and k.lowreg) try name.appendSlice(alloc, "_lr");
    if (k.tile_major) try name.appendSlice(alloc, "_tm");
    if (resident) try name.appendSlice(alloc, "_resident");
    try name.append(alloc, 0);
    var slot: ?mlx.mlx_fast_metal_kernel = null;
    const kernel = try kernels.getNamedKernel(&slot, @ptrCast(name.items.ptr), try fuse.insOfHorizontal(alloc, a, b), try fuse.outsOf(alloc, a, b), src, head);
    errdefer _ = mlx.mlx_fast_metal_kernel_free(kernel);
    const cfg = try fuse.configHorizontal(alloc, a.launch, b.launch, k.b_first);
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    if (resident) try addResidentArgs(cfg, @divExact(k.inter_stride, 16), @divExact(k.inter_lo, 16));
    return .{ .kernel = kernel, .cfg = cfg, .hgrid = fuse.horizontalGrid(a.launch, b.launch, k.b_first) };
}

const STAGE_MRU_CAP = 8;
const StageMruEntry = struct { key: FuseKey, stage: FusedStage };
var stage_mru: [4][STAGE_MRU_CAP]StageMruEntry = undefined;
var stage_mru_len: [4]usize = @splat(0);

/// The pointer stays valid until the next stage of the same `FuseStage` is built.
fn stageFor(k_in: FuseKey) !*const FusedStage {
    var k = k_in;
    if (k.nsplit <= 0) k.nsplit = @intCast(kernels.pairSplitCountFor(k.hidden));
    k.lowreg = k.stage == .pair and !k.shared_nax and !k.shared_smat and k.group == 2 and policy.lowRegPairG2(device.current());
    const si: usize = @backingInt(k.stage);
    const mru = &stage_mru[si];
    const mlen = stage_mru_len[si];
    for (mru[0..mlen]) |*e| {
        if (std.meta.eql(e.key, k)) return &e.stage;
    }
    const found: FusedStage = if (fused_stages.get(k)) |f| f else blk: {
        const built = try buildStage(std.heap.page_allocator, k);
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_free(built.kernel);
            _ = mlx.mlx_fast_metal_kernel_config_free(built.cfg);
        }
        try fused_stages.put(std.heap.page_allocator, k, built);
        break :blk built;
    };
    const pos: usize = if (mlen < STAGE_MRU_CAP) blk: {
        stage_mru_len[si] = mlen + 1;
        break :blk mlen;
    } else blk: {
        // Shift right by 1 so the newest stage lands at slot 0.
        var j: usize = STAGE_MRU_CAP - 1;
        while (j > 0) : (j -= 1) mru[j] = mru[j - 1];
        break :blk 0;
    };
    mru[pos] = .{ .key = k, .stage = found };
    return &mru[pos].stage;
}

fn applyHorizontalOuts(
    s: mlx.mlx_stream,
    kernel: mlx.mlx_fast_metal_kernel,
    inputs: []const mlx.mlx_array,
    cfg: mlx.mlx_fast_metal_kernel_config,
    hgrid: *const fuse.HorizontalGridParams,
    n_out: usize,
) !mlx.mlx_vector_array {
    const scope = host_side.enter(s);
    defer scope.end();
    kernels.fused_dispatches += 1;
    const inputs_vec = mlx.mlx_vector_array_new_data(inputs.ptr, inputs.len);
    defer _ = mlx.mlx_vector_array_free(inputs_vec);
    var outputs_vec = mlx.mlx_vector_array_new();
    errdefer _ = mlx.mlx_vector_array_free(outputs_vec);
    try mlx.check(mlx.kernelApplyHorizontal(&outputs_vec, kernel, inputs_vec, cfg, s, hgrid));
    if (mlx.mlx_vector_array_size(outputs_vec) != n_out) return error.MetalKernelBadOutputCount;
    return outputs_vec;
}

fn applyStage(s: mlx.mlx_stream, f: *const FusedStage, a: []const mlx.mlx_array, b: []const mlx.mlx_array, n_out: usize) !mlx.mlx_vector_array {
    var all: [32]mlx.mlx_array = undefined;
    @memcpy(all[0..a.len], a);
    @memcpy(all[a.len..][0..b.len], b);
    if (f.hgrid) |*hg| {
        return applyHorizontalOuts(s, f.kernel, all[0 .. a.len + b.len], f.cfg, hg, n_out);
    }
    return kernels.applyOuts(s, f.kernel, all[0 .. a.len + b.len], f.cfg, n_out);
}

fn scalarF32(s: mlx.mlx_stream, v: f32) !mlx.mlx_array {
    const scope = host_side.enter(s);
    defer scope.end();
    return host_side.made(mlx.mlx_array_new_float(v));
}

fn scalarI32(s: mlx.mlx_stream, v: c_int) !mlx.mlx_array {
    const scope = host_side.enter(s);
    defer scope.end();
    return host_side.made(mlx.mlx_array_new_int(v));
}

fn buildMidLoraStage(gpa: std.mem.Allocator, k: MidLoraKey) !FusedStage {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const alloc = arena.allocator();
    const a_body = if (k.limit != 0) try rg_kernels.clampSwiglu(alloc, src_fused.DECODE_MID_SOURCE, k.limit) else try alloc.dupe(u8, src_fused.DECODE_MID_SOURCE);
    const a: fuse.Part = .{
        .launch = .{ .tgs = .{ @divExact(k.inter, 128), k.nslots, 1 }, .threads = 32, .ints = try intArgs(alloc, .{ .{ "IDIM", k.inter }, .{ "NSPLIT", k.nsplit } }), .outs = try outs1(alloc, try halfOut(alloc, k.nslots, k.inter)) },
        .body = a_body,
        .ins = &.{ "ig", "iu", "svhg", "svhu", "suhd", "slots" },
        .outs = &.{"prepared"},
    };
    const clamp_enc = kernels.encodeClampLimit(k.limit);
    const sact_rows: c_int = if (k.write_sact) k.rows else 1;
    const sact_cols: c_int = if (k.write_sact) k.inter else 1;
    const b: fuse.Part = .{
        .launch = .{
            .tgs = .{ @divExact(k.inter, 128), k.rows, 1 },
            .threads = 32,
            .ints = if (k.shared_nax)
                try intArgs(alloc, .{ .{ "IDIM", k.inter }, .{ "NSPLIT", k.shared_nsplit }, .{ "CLAMP_LIMIT", clamp_enc } })
            else
                try intArgs(alloc, .{ .{ "IDIM", k.inter }, .{ "CLAMP_LIMIT", clamp_enc } }),
            .outs = try outs2(alloc, try halfOut(alloc, k.rows, k.inter), try typedOut(alloc, sact_rows, sact_cols, .bfloat16)),
        },
        .body = if (k.shared_nax) rg_kernels.SHARED_MID_LORA_SNAX_SOURCE else rg_kernels.SHARED_MID_LORA_SOURCE,
        .ins = &.{ "ig", "iu", "svhg", "svhu", "suhd", "mid_g", "mid_u", "b_g", "b_u", "scale_g", "scale_u", "flags", "mg_pack", "mu_pack", "r_pack" },
        .outs = &.{ "prepared", "sact" },
    };
    comptime fuse.assertStaticThreads(32, 32);
    const src = try fuse.sourceHorizontal(alloc, a, b);
    var name: std.ArrayList(u8) = .empty;
    try name.appendSlice(alloc, if (k.shared_nax) "sushi_trellis_fz_mid_lora_snax" else "sushi_trellis_fz_mid_lora");
    if (k.limit < 0) try name.print(alloc, "_pclamp{d}", .{@abs(k.limit)}) else try name.print(alloc, "_clamp{d}", .{k.limit});
    try name.append(alloc, 0);
    var slot: ?mlx.mlx_fast_metal_kernel = null;
    const kernel = try kernels.getNamedKernel(&slot, @ptrCast(name.items.ptr), try fuse.insOfHorizontal(alloc, a, b), try fuse.outsOf(alloc, a, b), src, "");
    errdefer _ = mlx.mlx_fast_metal_kernel_free(kernel);
    return .{
        .kernel = kernel,
        .cfg = try fuse.configHorizontal(alloc, a.launch, b.launch, k.b_first),
        .hgrid = fuse.horizontalGrid(a.launch, b.launch, k.b_first),
    };
}

fn midLoraStageFor(k: MidLoraKey) !*const FusedStage {
    if (mid_lora_stages.getPtr(k)) |f| return f;
    const built = try buildMidLoraStage(std.heap.page_allocator, k);
    errdefer {
        _ = mlx.mlx_fast_metal_kernel_free(built.kernel);
        _ = mlx.mlx_fast_metal_kernel_config_free(built.cfg);
    }
    try mid_lora_stages.put(std.heap.page_allocator, k, built);
    return mid_lora_stages.getPtr(k).?;
}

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
pub fn prepareSharedCaches(s: mlx.mlx_stream) anyerror!void {
    _ = try unitScore(s);
    const scope = host_side.enter(s);
    defer scope.end();
    for (1..kernels.DECODE_ROWS_MAX + 1) |rows| _ = try zeroSlots(rows);
}

/// A settle's recomputed picks: their planes, and for each slot its row of `part` or -1.
const Redo = struct { part: mlx.mlx_array, at: mlx.mlx_array };

pub fn reduceFused(s: mlx.mlx_stream, down: mlx.mlx_array, rb: *const Ragged, slots: mlx.mlx_array, scores: mlx.mlx_array, sdown: mlx.mlx_array, se: SharedExpert, rows: c_int, topk: c_int, out_dtype: mlx.mlx_dtype, expand: ?StreamExpand, redo: ?Redo, shared_nsplit: c_int) !mlx.mlx_array {
    if (topk < 1 or topk > kernels.REDUCE_MAX_TOPK - 1) return error.BadTrellisShape;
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
        const names = [_][*:0]const u8{ "inner", "svh", "slots", "sc", "s_inner", "s_svh", "unit", "x1", "post", "comb" };
        const inputs = ins ++ [_]mlx.mlx_array{ e.x, e.post, e.comb };
        const ov = if (redo) |r| blk: {
            const replay_names = names ++ [_][*:0]const u8{ "part", "redo" };
            const kernel = if (e.fp32)
                try kernels.getNamedKernel(&fused_reduce_expand_redo_fp32_kernel, "sushi_trellis_down_reduce_fused_expand_redo_fp32", &replay_names, &.{"y"}, rg_kernels.expandRedo(reduce_expand_fp32_mlx), "")
            else
                try kernels.getNamedKernel(&fused_reduce_expand_redo_kernel, "sushi_trellis_down_reduce_fused_expand_redo", &replay_names, &.{"y"}, rg_kernels.expandRedo(reduce_expand_mlx), "");
            break :blk try kernels.applyOuts(s, kernel, &(inputs ++ [_]mlx.mlx_array{ r.part, r.at }), cfg, 1);
        } else blk: {
            const kernel = if (e.fp32)
                try kernels.getNamedKernel(&fused_reduce_expand_fp32_kernel, "sushi_trellis_down_reduce_fused_expand_fp32", &names, &.{"y"}, reduce_expand_fp32_mlx, "")
            else
                try kernels.getNamedKernel(&fused_reduce_expand_kernel, "sushi_trellis_down_reduce_fused_expand", &names, &.{"y"}, reduce_expand_mlx, "");
            break :blk try kernels.applyOuts(s, kernel, &inputs, cfg, 1);
        };
        defer _ = mlx.mlx_vector_array_free(ov);
        return getOut(ov, 0);
    }
    const ov = if (redo) |r| blk: {
        const kernel = try kernels.getNamedKernel(&fused_reduce_redo_kernel, "sushi_trellis_down_reduce_fused_shared_redo", &.{ "inner", "part", "redo", "svh", "slots", "sc", "s_inner", "s_svh", "unit" }, &.{"y"}, rg_kernels.REDUCE_FUSED_REDO_SOURCE, "");
        break :blk try kernels.applyOuts(s, kernel, &.{ down, r.part, r.at, rb.svh[2], slots, scores, sdown, se.bank.down.svh, try unitScore(s) }, cfg, 1);
    } else blk: {
        const kernel = try kernels.getNamedKernel(&fused_reduce_kernel, "sushi_trellis_down_reduce_fused_shared", &.{ "inner", "svh", "slots", "sc", "s_inner", "s_svh", "unit" }, &.{"y"}, rg_kernels.REDUCE_FUSED_SOURCE, "");
        break :blk try kernels.applyOuts(s, kernel, &ins, cfg, 1);
    };
    defer _ = mlx.mlx_vector_array_free(ov);
    return getOut(ov, 0);
}

fn reduceFusedLora(
    s: mlx.mlx_stream,
    down: mlx.mlx_array,
    rb: *const Ragged,
    slots: mlx.mlx_array,
    scores: mlx.mlx_array,
    sdown: mlx.mlx_array,
    se: SharedExpert,
    rows: c_int,
    topk: c_int,
    out_dtype: mlx.mlx_dtype,
    expand: ?StreamExpand,
    shared_nsplit: c_int,
    mid_d: mlx.mlx_array,
    b_d: mlx.mlx_array,
    scale_d: f32,
    sushi_d: bool,
    rd: c_int,
) !mlx.mlx_array {
    if (topk < 1 or topk > kernels.REDUCE_MAX_TOPK - 1) return error.BadTrellisShape;
    const xdt = if (expand) |e| mlx.mlx_array_dtype(e.x) else out_dtype;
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
    const sc_d = try scalarF32(s, scale_d);
    defer _ = mlx.mlx_array_free(sc_d);
    const fl_d = try scalarI32(s, if (sushi_d) 1 else 0);
    defer _ = mlx.mlx_array_free(fl_d);
    const rd_a = try scalarI32(s, rd);
    defer _ = mlx.mlx_array_free(rd_a);
    const ins = [_]mlx.mlx_array{ down, rb.svh[2], slots, scores, sdown, se.bank.down.svh, try unitScore(s) };
    const lora_ins = [_]mlx.mlx_array{ mid_d, b_d, sc_d, fl_d, rd_a };
    if (expand) |e| {
        const kernel = try kernels.getNamedKernel(
            &fused_reduce_expand_lora_kernel,
            "sushi_trellis_down_reduce_fused_expand_lora",
            &.{ "inner", "svh", "slots", "sc", "s_inner", "s_svh", "unit", "x1", "post", "comb", "mid_d", "b_d", "scale_d", "lora_flags", "rd" },
            &.{"y"},
            rg_kernels.REDUCE_EXPAND_LORA_SOURCE,
            "",
        );
        const ov = try kernels.applyOuts(s, kernel, &(ins ++ [_]mlx.mlx_array{ e.x, e.post, e.comb } ++ lora_ins), cfg, 1);
        defer _ = mlx.mlx_vector_array_free(ov);
        return getOut(ov, 0);
    }
    const kernel = try kernels.getNamedKernel(
        &fused_reduce_lora_kernel,
        "sushi_trellis_down_reduce_fused_shared_lora",
        &.{ "inner", "svh", "slots", "sc", "s_inner", "s_svh", "unit", "mid_d", "b_d", "scale_d", "lora_flags", "rd" },
        &.{"y"},
        rg_kernels.REDUCE_FUSED_LORA_SOURCE,
        "",
    );
    const ov = try kernels.applyOuts(s, kernel, &(ins ++ lora_ins), cfg, 1);
    defer _ = mlx.mlx_vector_array_free(ov);
    return getOut(ov, 0);
}

/// The shared expert's lane-arm shapes at this bank, or null where its own chain would run another arm.
pub fn sharedRate(se: SharedExpert, rb: *const Ragged, rows: usize) ?struct { n: u32, coop_pair: bool, coop_down: bool } {
    if (!se.dec.codebook.servesLaneFastPaths() or rows < 1 or rows > kernels.DECODE_ROWS_MAX) return null;
    const lane = if (se.lane) |l| (if (l.fits(rb)) l.* else return null) else SharedLane.read(se.bank, rb) orelse return null;
    return .{ .n = lane.n, .coop_pair = lane.pair_coop, .coop_down = lane.down_coop };
}

/// `moeDecodeClamped` over the prepared chain with the shared expert `se` (bf16 `x`) riding its launches: the routed
/// sum plus the shared chain's bf16 output, in `out_dtype`, with the bytes `moeDecodeClamped` gives that output as its
/// `shared`. Null where the chain does not apply and the shared expert runs on its own.
pub fn moeDecodeClampedSharedFused(s: mlx.mlx_stream, x: mlx.mlx_array, rb: *const Ragged, slots: mlx.mlx_array, scores: mlx.mlx_array, topk: c_int, out_dtype: mlx.mlx_dtype, se: SharedExpert, limit: c_int) anyerror!?mlx.mlx_array {
    return moeDecodeClampedSharedFusedExpand(s, x, rb, slots, scores, topk, out_dtype, se, limit, null);
}

/// The routed and the shared expert's down planes of a queued chain, held for `moeDecodeClampedSharedRedo`. The holder frees them.
pub const Kept = types.Kept;

/// Cross-unit error-safe C-ABI callback result (marshals errors by `@errorName` instead of CU-local `u16` error IDs).
pub const CabiResult = types.CabiResult;
pub const CallbackResult = types.CallbackResult;

/// Host-supplied low-rank down-projection `x @ a_t^T` (`[rows, K] @ [K, r] -> [rows, r]` f32).
pub const LoraDownFn = types.LoraDownFn;

/// Optional active LoRA adapters on the shared expert's gate, up, and down projections.
/// Passing `mid_g == mid_u` with `mg_off = 0, mu_off = r0` handles stacked gate+up down-projections with zero slices.
pub const SharedLora = types.SharedLora;

const ValidSharedLora = struct {
    has_g: bool,
    has_u: bool,
    has_d: bool,
    mg_stride: c_int,
    mu_stride: c_int,
    mg_off: c_int,
    mu_off: c_int,
    rg: c_int,
    ru: c_int,
    rd: c_int,
};

fn isLoraWeightDtype(dt: mlx.mlx_dtype) bool {
    return dt == .bfloat16 or dt == .float32;
}

fn validateSharedLora(sl: SharedLora, rb: *const Ragged, rows: c_int, out_dtype: mlx.mlx_dtype, expand: ?StreamExpand) ?ValidSharedLora {
    const has_g = sl.mid_g != null and sl.b_g != null and sl.scale_g != 0.0;
    const has_u = sl.mid_u != null and sl.b_u != null and sl.scale_u != 0.0;
    const has_d = sl.a_t_down != null and sl.b_down != null and sl.scale_down != 0.0;
    if (!has_g and !has_u and !has_d) return .{ .has_g = false, .has_u = false, .has_d = false, .mg_stride = 0, .mu_stride = 0, .mg_off = 0, .mu_off = 0, .rg = 0, .ru = 0, .rd = 0 };
    var mg_stride: c_int = 0;
    var mu_stride: c_int = 0;
    var mg_off: c_int = 0;
    var mu_off: c_int = 0;
    var rg: c_int = 0;
    var ru: c_int = 0;
    var rd: c_int = 0;
    if (has_g) {
        const mg = sl.mid_g.?;
        const bg = sl.b_g.?;
        if (mlx.mlx_array_dtype(mg) != .float32 or !isLoraWeightDtype(mlx.mlx_array_dtype(bg))) return null;
        const msh = mlx.getShape(mg);
        const bsh = mlx.getShape(bg);
        if (msh.len != 2 or bsh.len != 2 or msh[0] != rows or bsh[1] != rb.inter) return null;
        if (msh[1] <= 0 or msh[1] > 65535 or bsh[0] <= 0 or bsh[0] > 65535) return null;
        if (sl.mg_off < 0 or sl.mg_off > 65535 or sl.mg_off + bsh[0] > msh[1]) return null;
        mg_stride = msh[1];
        mg_off = sl.mg_off;
        rg = bsh[0];
    }
    if (has_u) {
        const mu = sl.mid_u.?;
        const bu = sl.b_u.?;
        if (mlx.mlx_array_dtype(mu) != .float32 or !isLoraWeightDtype(mlx.mlx_array_dtype(bu))) return null;
        const msh = mlx.getShape(mu);
        const bsh = mlx.getShape(bu);
        if (msh.len != 2 or bsh.len != 2 or msh[0] != rows or bsh[1] != rb.inter) return null;
        if (msh[1] <= 0 or msh[1] > 65535 or bsh[0] <= 0 or bsh[0] > 65535) return null;
        if (sl.mu_off < 0 or sl.mu_off > 65535 or sl.mu_off + bsh[0] > msh[1]) return null;
        mu_stride = msh[1];
        mu_off = sl.mu_off;
        ru = bsh[0];
    }
    if (has_g and has_u and mlx.mlx_array_dtype(sl.b_g.?) != mlx.mlx_array_dtype(sl.b_u.?)) return null;
    if (has_d) {
        if (sl.down_fn == null) return null;
        const at = sl.a_t_down.?;
        const bd = sl.b_down.?;
        if (!isLoraWeightDtype(mlx.mlx_array_dtype(bd))) return null;
        const ash = mlx.getShape(at);
        const bsh = mlx.getShape(bd);
        if (ash.len != 2 or bsh.len != 2 or ash[1] != rb.inter or bsh[1] != rb.hidden or ash[0] <= 0 or ash[0] != bsh[0]) return null;
        if (expand) |e| {
            if (e.fp32) return null;
            const xdt = mlx.mlx_array_dtype(e.x);
            if (!isLoraWeightDtype(xdt) or out_dtype != .float32) return null;
        } else {
            if (!isLoraWeightDtype(out_dtype)) return null;
        }
        rd = bsh[0];
    }
    return .{ .has_g = has_g, .has_u = has_u, .has_d = has_d, .mg_stride = mg_stride, .mu_stride = mu_stride, .mg_off = mg_off, .mu_off = mu_off, .rg = rg, .ru = ru, .rd = rd };
}

/// Per-call options for `moeDecodeClampedSharedFusedWith`.
pub const SharedFusedOpts = types.SharedFusedOpts;

/// `moeDecodeClampedSharedFused`, its sum written through `expand` into the new stream `[rows, 4, hidden]` (the sum rounded
/// to the stream's dtype first) where given.
pub fn moeDecodeClampedSharedFusedExpand(s: mlx.mlx_stream, x: mlx.mlx_array, rb: *const Ragged, slots: mlx.mlx_array, scores: mlx.mlx_array, topk: c_int, out_dtype: mlx.mlx_dtype, se: SharedExpert, limit: c_int, expand: ?StreamExpand) anyerror!?mlx.mlx_array {
    return moeDecodeClampedSharedFusedKeep(s, x, rb, slots, scores, topk, out_dtype, se, limit, expand, null);
}

/// `moeDecodeClampedSharedFusedExpand` that also keeps the chain's down planes in `keep`.
pub fn moeDecodeClampedSharedFusedKeep(s: mlx.mlx_stream, x: mlx.mlx_array, rb: *const Ragged, slots: mlx.mlx_array, scores: mlx.mlx_array, topk: c_int, out_dtype: mlx.mlx_dtype, se: SharedExpert, limit: c_int, expand: ?StreamExpand, keep: ?*Kept) anyerror!?mlx.mlx_array {
    return moeDecodeClampedSharedFusedWith(s, x, rb, slots, scores, topk, out_dtype, se, limit, .{ .expand = expand, .keep = keep });
}

/// `moeDecodeClampedSharedFused` with explicit per-call expand, plane-retention, and shared-NAX options.
pub fn moeDecodeClampedSharedFusedWith(s: mlx.mlx_stream, x: mlx.mlx_array, rb: *const Ragged, slots: mlx.mlx_array, scores: mlx.mlx_array, topk: c_int, out_dtype: mlx.mlx_dtype, se: SharedExpert, limit: c_int, opts: SharedFusedOpts) anyerror!?mlx.mlx_array {
    const geo = raggedGeometry(rb, topk);
    var ov = raggedOverrides();
    if (opts.shared_nax_off) ov.shared_nax_off = true;
    if (opts.routed_nax_off) ov.routed_nax_off = true;
    if (topk < 1 or !policy.modeAdmitsBank(.ungated_fused, geo, ov) or mlx.mlx_array_dtype(x) != .bfloat16 or limit < -128 or limit > 128) return null;
    const rows = mlx.getShape(x)[0];
    const sr = sharedRate(se, rb, @intCast(rows)) orelse return null;
    const nslots: c_int = @intCast(mlx.mlx_array_size(slots));
    const dp = policy.decodePolicy(.ungated_fused, geo, rows, nslots, device.current(), sharedHasScales(se), ov);
    if (!dp.eligible) return null;
    const valid_lora: ?ValidSharedLora = if (opts.shared_lora) |sl| blk: {
        const vl = validateSharedLora(sl, rb, rows, out_dtype, opts.expand) orelse return null;
        break :blk if (vl.has_g or vl.has_u or vl.has_d) vl else null;
    } else null;
    // `Kept` + `moeDecodeClampedSharedRedo` do not preserve down-LoRA state.
    if (valid_lora != null and opts.keep != null) return null;
    // TP-sharded resident banks (`inter_lo != null` / `inter_stride != 0`) keep unsharded
    // `[experts, inter_stride]` scale arrays; `midLoraStageFor` lacks resident scale indexing.
    if (valid_lora != null and (rb.inter_lo != null or rb.inter_stride != 0)) return null;
    const want_i8 = dp.wantsRoutedI8(rows, kernels.int8MoeForcePtr().*);
    const single_plane_ok = kernels.prefillFastOn() and mlx.engine.isEnabled() and mlx.engine.isStream(s);
    if ((want_i8 or dp.routed_nax_prefill) and valid_lora == null and opts.keep == null and opts.expand == null and limit >= 0 and nslots == rows * topk and mlx.mlx_array_dtype(slots) == .uint32 and (single_plane_ok or rb.count <= DIRECT_PLANES) and sharedServed(se, rb)) {
        // Keep `use_i8` capability/override based: the occupancy gate lives in `moePrefillSharedFusedFromWith`,
        // so a gated routed F16 fallback keeps shared INT8 when it serves.
        const use_i8 = want_i8 and rateGroupsInt8Serves(rb, kernels.activeDecode()) and sharedInt8Serves(se, rb);
        if (use_i8 or dp.routed_nax_prefill) {
            if (try moePrefillSharedFusedFromWith(s, x, .{ .filled = .{ .rb = rb, .early = null } }, slots, scores, topk, limit, se, !use_i8, .float32)) |y| {
                routed_nax_calls += 1;
                if (out_dtype == .float32) return y;
                defer _ = mlx.mlx_array_free(y);
                return try cast(s, y, out_dtype);
            }
        }
    }
    var pc: [max_groups]rg_kernels.RateClass = undefined;
    var dc: [max_groups]rg_kernels.RateClass = undefined;
    const pair = classesOf(rb, false, &pc);
    const downs = classesOf(rb, true, &dc);
    logEngaged(.decode, rb, pair.len, downs.len);
    const group = dp.group;
    if (group > 0) kernels.logGroupedEngaged(group);
    const layout = dp.pair_base_layout;
    const shared_nax = dp.shared_nax;
    const shared_smat = dp.shared_smat;
    const shared_linear = shared_nax or shared_smat;
    const shared_pair_nsplit = dp.shared_pair_nsplit;
    const shared_down_nsplit = dp.shared_down_nsplit;
    var key: FuseKey = .{
        .inter_stride = rb.inter_stride,
        .inter_lo = rb.inter_lo orelse 0,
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
        .classes = std.mem.zeroes([max_groups]rg_kernels.RateClass),
        .class_count = 0,
        .dec = kernels.activeDecode(),
        .sdec = se.dec.effectiveForRate(.{ .n = sr.n }),
        .sn = sr.n,
        .coop = false,
        .b_first = dp.shared_first,
        .shared_nax = shared_nax,
        .shared_smat = shared_smat,
        .nsplit = @intCast(dp.pair_nsplit),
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
    key.nsg = dp.pair_sgs;
    @memcpy(key.classes[0..pair.len], pair);
    key.class_count = pair.len;
    key.coop = sr.coop_pair and !shared_linear;
    const pair_se_nax = [_]mlx.mlx_array{ sxg, sxu, se.bank.gate.trellis, se.bank.up.trellis };
    const pair_se_simd = [_]mlx.mlx_array{ sxg, sxu, se.bank.gate.trellis, se.bank.up.trellis, zeros };
    const pair_ov = try applyStage(s, try stageFor(key), &.{ prep, rb.trellis[0], rb.trellis[1], slots, rb.meta }, if (shared_linear) &pair_se_nax else &pair_se_simd, 4);
    defer _ = mlx.mlx_vector_array_free(pair_ov);
    const ig = try getOut(pair_ov, 0);
    defer _ = mlx.mlx_array_free(ig);
    const iu = try getOut(pair_ov, 1);
    defer _ = mlx.mlx_array_free(iu);
    const sig = try getOut(pair_ov, 2);
    defer _ = mlx.mlx_array_free(sig);
    const siu = try getOut(pair_ov, 3);
    defer _ = mlx.mlx_array_free(siu);

    var middle: mlx.mlx_array = .{ .ctx = null };
    defer if (middle.ctx != null) {
        _ = mlx.mlx_array_free(middle);
    };
    var smid: mlx.mlx_array = .{ .ctx = null };
    defer if (smid.ctx != null) {
        _ = mlx.mlx_array_free(smid);
    };
    var mid_d: mlx.mlx_array = .{ .ctx = null };
    defer if (mid_d.ctx != null) {
        _ = mlx.mlx_array_free(mid_d);
    };

    if (valid_lora) |vl| {
        const sl = opts.shared_lora.?;
        const routed_nsplit: c_int = @intCast(dp.pair_nsplit);
        const mid_stage = try midLoraStageFor(.{
            .nslots = nslots,
            .rows = rows,
            .inter = rb.inter,
            .nsplit = routed_nsplit,
            .limit = limit,
            .b_first = dp.shared_first,
            .shared_nax = shared_linear,
            .shared_nsplit = shared_pair_nsplit,
            .write_sact = vl.has_d,
        });
        const dummy_mid = if (vl.has_g) sl.mid_g.? else if (vl.has_u) sl.mid_u.? else try unitScore(s);
        const mid_g_in = if (vl.has_g) sl.mid_g.? else dummy_mid;
        const mid_u_in = if (vl.has_u) sl.mid_u.? else dummy_mid;
        const b_g_in = if (vl.has_g) sl.b_g.? else if (vl.has_u) sl.b_u.? else sl.b_down.?;
        const b_u_in = if (vl.has_u) sl.b_u.? else if (vl.has_g) sl.b_g.? else sl.b_down.?;
        const sc_g = try scalarF32(s, if (vl.has_g) sl.scale_g else 0.0);
        defer _ = mlx.mlx_array_free(sc_g);
        const sc_u = try scalarF32(s, if (vl.has_u) sl.scale_u else 0.0);
        defer _ = mlx.mlx_array_free(sc_u);
        const flags_val: c_int =
            (if (vl.has_g and sl.sushi_g) @as(c_int, 1) else 0) |
            (if (vl.has_u and sl.sushi_u) @as(c_int, 2) else 0) |
            (if (vl.has_d) @as(c_int, 4) else 0);
        const fl_a = try scalarI32(s, flags_val);
        defer _ = mlx.mlx_array_free(fl_a);
        const mg_pack = try scalarI32(s, @bitCast(@as(u32, @intCast(vl.mg_stride)) | (@as(u32, @intCast(vl.mg_off)) << 16)));
        defer _ = mlx.mlx_array_free(mg_pack);
        const mu_pack = try scalarI32(s, @bitCast(@as(u32, @intCast(vl.mu_stride)) | (@as(u32, @intCast(vl.mu_off)) << 16)));
        defer _ = mlx.mlx_array_free(mu_pack);
        const r_pack = try scalarI32(s, @bitCast(@as(u32, @intCast(vl.rg)) | (@as(u32, @intCast(vl.ru)) << 16)));
        defer _ = mlx.mlx_array_free(r_pack);
        const mid_ov = try applyStage(
            s,
            mid_stage,
            &.{ ig, iu, rb.svh[0], rb.svh[1], rb.suh[2], slots },
            &.{ sig, siu, se.bank.gate.svh, se.bank.up.svh, se.bank.down.suh, mid_g_in, mid_u_in, b_g_in, b_u_in, sc_g, sc_u, fl_a, mg_pack, mu_pack, r_pack },
            3,
        );
        defer _ = mlx.mlx_vector_array_free(mid_ov);
        middle = try getOut(mid_ov, 0);
        smid = try getOut(mid_ov, 1);
        const sact = try getOut(mid_ov, 2);
        defer _ = mlx.mlx_array_free(sact);
        if (vl.has_d) {
            var out_d: mlx.mlx_array = undefined;
            try sl.down_fn.?(s, sact, sl.a_t_down.?, &out_d).unwrap();
            mid_d = out_d;
        }
    } else {
        key.stage = .mid;
        key.group = 0;
        key.tiles = 0;
        key.funnel = layout.funnel;
        key.nsg = 4;
        key.classes = std.mem.zeroes([max_groups]rg_kernels.RateClass);
        key.class_count = 0;
        key.limit = limit;
        key.coop = false;
        const mid_ov = try applyStage(s, try stageFor(key), &.{ ig, iu, rb.svh[0], rb.svh[1], rb.suh[2], slots }, &.{ sig, siu, se.bank.gate.svh, se.bank.up.svh, se.bank.down.suh, zeros }, 2);
        defer _ = mlx.mlx_vector_array_free(mid_ov);
        middle = try getOut(mid_ov, 0);
        smid = try getOut(mid_ov, 1);
    }

    const dn_layout = dp.down_layout;
    key.stage = .down;
    key.group = group;
    key.tiles = dn_layout.tiles;
    key.funnel = dn_layout.funnel;
    key.nsg = dp.down_sgs;
    key.limit = 0;
    @memcpy(key.classes[0..downs.len], downs);
    key.class_count = downs.len;
    key.coop = sr.coop_down and !shared_linear;
    key.shared_nsplit = shared_down_nsplit;
    const down_se_nax = [_]mlx.mlx_array{ smid, se.bank.down.trellis, se.bank.down.svh };
    const down_se_smat = [_]mlx.mlx_array{ smid, se.bank.down.trellis };
    const down_se_simd = [_]mlx.mlx_array{ smid, se.bank.down.trellis, zeros };
    const down_se_ins: []const mlx.mlx_array = if (shared_nax) &down_se_nax else if (shared_smat) &down_se_smat else &down_se_simd;
    const down_ov = try applyStage(s, try stageFor(key), &.{ middle, rb.trellis[2], slots, rb.meta }, down_se_ins, 2);
    defer _ = mlx.mlx_vector_array_free(down_ov);
    const down = try getOut(down_ov, 0);
    defer _ = mlx.mlx_array_free(down);
    const sdown = try getOut(down_ov, 1);
    defer _ = mlx.mlx_array_free(sdown);
    if (opts.keep) |k| {
        k.hold(down, sdown, shared_down_nsplit);
        k.shared_nax_off = opts.shared_nax_off;
        k.routed_nax_off = opts.routed_nax_off;
    }
    if (valid_lora) |vl| if (vl.has_d) {
        const sl = opts.shared_lora.?;
        return try reduceFusedLora(s, down, rb, slots, scores, sdown, se, rows, topk, out_dtype, opts.expand, shared_down_nsplit, mid_d, sl.b_down.?, sl.scale_down, sl.sushi_down, vl.rd);
    };
    return try reduceFused(s, down, rb, slots, scores, sdown, se, rows, topk, out_dtype, opts.expand, null, shared_down_nsplit);
}

/// The chain `kept` came from, over resolved `slots` (`host_slots`, flat `[rows * topk]`) that differ from its own at the
/// flat positions `bad` only. Those picks run alone, one row each, and the reduce sums their planes with the kept ones:
/// the bytes of the whole chain over `slots`, as a pick's plane depends on its expert and its row's input only.
/// Null where the whole chain would not have been this one.
pub fn moeDecodeClampedSharedRedo(s: mlx.mlx_stream, x: mlx.mlx_array, rb: *const Ragged, slots: mlx.mlx_array, host_slots: []const u16, scores: mlx.mlx_array, topk: c_int, out_dtype: mlx.mlx_dtype, se: SharedExpert, limit: c_int, kept: Kept, bad: []const u32, expand: ?StreamExpand) anyerror!?mlx.mlx_array {
    const geo = raggedGeometry(rb, topk);
    var ov = raggedOverrides();
    if (kept.shared_nax_off) ov.shared_nax_off = true;
    if (kept.routed_nax_off) ov.routed_nax_off = true;
    if (kept.pre_shared or kept.down.ctx == null or kept.shared.ctx == null or bad.len == 0 or topk < 1 or !policy.modeAdmitsBank(.ungated_fused, geo, ov) or mlx.mlx_array_dtype(x) != .bfloat16) return null;
    const rows = mlx.getShape(x)[0];
    const n = host_slots.len;
    const max_slots = kernels.DECODE_ROWS_MAX * @as(usize, @intCast(kernels.REDUCE_MAX_TOPK));
    if (n != @as(usize, @intCast(rows * topk)) or n > max_slots or bad.len > n or mlx.mlx_array_size(kept.down) != n * @as(usize, @intCast(rb.hidden))) return null;
    const dp = policy.decodePolicy(.ungated_fused, geo, rows, @intCast(n), device.current(), sharedHasScales(se), ov);
    if (!dp.eligible) return null;
    var pc: [max_groups]rg_kernels.RateClass = undefined;
    var dc: [max_groups]rg_kernels.RateClass = undefined;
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
    const pair_nsplit: c_int = @intCast(dp.pair_nsplit);
    const inner = try pairPreparedMixed(s, prep, rb, slots_b, 1, pair, 0, pair_nsplit, dp.pair_sgs);
    defer for (inner) |a| {
        _ = mlx.mlx_array_free(a);
    };
    const middle = try midMixedSlots(s, inner, rb, slots_b, nb, limit, pair_nsplit);
    defer _ = mlx.mlx_array_free(middle);
    const part = try downPreparedMixed(s, middle, rb, slots_b, downs, 0, dp.down_sgs);
    defer _ = mlx.mlx_array_free(part);
    return try reduceFused(s, kept.down, rb, slots, scores, kept.shared, se, rows, topk, out_dtype, expand, .{ .part = part, .at = redo_at }, kept.shared_nsplit);
}

/// Miss-only partial redo for chains whose shared-expert output (including any shared-expert LoRA) was precomputed
/// and retained in `kept.shared` (`kept.pre_shared == true`): recomputes only `bad` routed picks and finishes with
/// `downFinishReduceSharedRedo`, matching `moeDecodeClampedWith` bit-for-bit without re-running `sharedExpert`.
pub fn moeDecodeClampedPreSharedRedo(s: mlx.mlx_stream, x: mlx.mlx_array, rb: *const Ragged, slots: mlx.mlx_array, host_slots: []const u16, scores: mlx.mlx_array, topk: c_int, out_dtype: mlx.mlx_dtype, limit: c_int, kept: Kept, bad: []const u32) anyerror!?mlx.mlx_array {
    const geo = raggedGeometry(rb, topk);
    var ov = raggedOverrides();
    if (kept.routed_nax_off) ov.routed_nax_off = true;
    if (!kept.pre_shared or kept.down.ctx == null or kept.shared.ctx == null or bad.len == 0 or topk < 1 or limit < -128 or limit > 128 or rb.prefill_only or mlx.mlx_array_dtype(x) != .bfloat16) return null;
    if (!policy.tileMajorAdmitted(geo, ov.funnel_off)) return null;
    const rows = mlx.getShape(x)[0];
    if (rows < 1 or rows > @as(c_int, @intCast(kernels.DECODE_ROWS_MAX))) return null;
    const n = host_slots.len;
    const max_slots = kernels.DECODE_ROWS_MAX * @as(usize, @intCast(kernels.REDUCE_MAX_TOPK));
    const hidden_u: usize = @intCast(rb.hidden);
    if (n != @as(usize, @intCast(rows * topk)) or n > max_slots or bad.len > n or mlx.mlx_array_size(kept.down) != n * hidden_u or mlx.mlx_array_size(kept.shared) != @as(usize, @intCast(rows)) * hidden_u) return null;
    const dp = policy.decodePolicy(.none, geo, rows, @intCast(n), device.current(), false, ov);
    if (!dp.eligible or !dp.prepared) return null;
    var pc: [max_groups]rg_kernels.RateClass = undefined;
    var dc: [max_groups]rg_kernels.RateClass = undefined;
    const pair = classesOf(rb, false, &pc);
    const downs = classesOf(rb, true, &dc);
    var bad_slots: [max_slots]u32 = undefined;
    var bad_rows: [max_slots]i32 = undefined;
    var at: [max_slots]i32 = @splat(-1);
    for (bad, 0..) |p, j| {
        if (p >= n) return null;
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
    const pair_nsplit: c_int = @intCast(dp.pair_nsplit);
    const inner = try pairPreparedMixed(s, prep, rb, slots_b, 1, pair, 0, pair_nsplit, dp.pair_sgs);
    defer for (inner) |a| {
        _ = mlx.mlx_array_free(a);
    };
    const middle = try midMixedSlots(s, inner, rb, slots_b, nb, limit, pair_nsplit);
    defer _ = mlx.mlx_array_free(middle);
    const part = try downPreparedMixed(s, middle, rb, slots_b, downs, 0, dp.down_sgs);
    defer _ = mlx.mlx_array_free(part);
    return try kernels.downFinishReduceSharedRedo(s, kept.down, part, redo_at, rb.svh[2], slots, scores, rb.hidden, rows, topk, out_dtype, kept.shared);
}

pub const GatedFoldMode = policy.GatedFoldMode;

pub var gated_fold_mode_override: ?GatedFoldMode = null;

pub fn gatedFoldModeFor(rb: *const Ragged, rows: c_int) GatedFoldMode {
    return policy.gatedFoldMode(raggedGeometry(rb, 0), rows, raggedOverrides());
}

const GatedFoldKey = struct {
    kind: rg_kernels.Kind,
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
    classes: [max_groups]rg_kernels.RateClass,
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
            .body = try rg_kernels.mixedText(alloc, .down, classes, 0, 0, k.tile_major, false),
            .ins = &.{ "ig", "iu", "trellis", "svhg", "svhu", "suhd", "slots", "meta" },
            .outs = &.{"y"},
            .header = head,
        },
        .down_prepared => .{
            .launch = try decodeLaunch(alloc, .{ .in_dim = k.inter, .out_dim = k.hidden, .nslots = nslots, .topk = 0, .down = true, .layout = layout, .nsplit = k.nsplit }),
            .body = try rg_kernels.mixedText(alloc, .down_prepared, classes, 0, 0, k.tile_major, false),
            .ins = &.{ "middle", "trellis", "slots", "meta" },
            .outs = &.{"y"},
            .header = head,
        },
        .pair => .{
            .launch = try decodeLaunch(alloc, .{ .in_dim = k.hidden, .out_dim = k.inter, .nslots = nslots, .topk = k.topk, .down = false, .layout = layout, .nsplit = k.nsplit }),
            .body = try rg_kernels.mixedText(alloc, .pair, classes, 0, 0, k.tile_major, false),
            .ins = &.{ "x", "suhg", "suhu", "tg", "tu", "slots", "meta" },
            .outs = &.{ "yg", "yu" },
            .header = head,
        },
        .pair_prepared => .{
            .launch = try decodeLaunch(alloc, .{ .in_dim = k.hidden, .out_dim = k.inter, .nslots = nslots, .topk = k.topk, .down = false, .layout = layout, .split_proj = true, .nsplit = k.nsplit }),
            .body = try rg_kernels.mixedText(alloc, .pair_prepared, classes, 0, 0, k.tile_major, false),
            .ins = &.{ "prep", "tg", "tu", "slots", "meta" },
            .outs = &.{ "yg", "yu" },
            .header = head,
        },
        .pair_split => .{
            .launch = try decodeLaunch(alloc, .{ .in_dim = k.hidden, .out_dim = k.inter, .nslots = nslots, .topk = k.topk, .down = false, .layout = layout, .split_proj = true, .nsplit = k.nsplit }),
            .body = try rg_kernels.mixedText(alloc, .pair_split, classes, 0, 0, k.tile_major, false),
            .ins = &.{ "x", "suhg", "suhu", "tg", "tu", "slots", "meta" },
            .outs = &.{ "yg", "yu" },
            .header = head,
        },
    };
    const b = if (down) try riders.downPart(alloc, geo, k.rows) else try riders.gateUpPart(alloc, geo, k.rows, k.logit);
    const src = try fuse.source(alloc, a, b);
    const header_text = try fuse.header(alloc, a, b);
    var name: std.ArrayList(u8) = .empty;
    try name.print(alloc, "sushi_rg_fold_{s}_{s}_w{d}", .{ @tagName(k.kind), @tagName(k.dec.codebook), k.dec.window.key() });
    if (k.dec.usesTableKey()) try name.print(alloc, "_t{s}", .{codebook_tables.tables[k.dec.table.?].digest});
    for (classes) |c| try name.print(alloc, "_{d}x{d}", .{ c.gate, c.up });
    if (!down and k.logit) try name.appendSlice(alloc, "_logit");
    if (k.tile_major) try name.appendSlice(alloc, "_tm");
    if (k.tr) |t| {
        const tag = if (t.gu.nax) "_tr_" else "_tr_simd_";
        try name.print(alloc, "{s}{s}_w{d}_n{d}_{d}", .{ tag, @tagName(t.dec.codebook), t.dec.window.key(), t.n_gu, t.n_dn });
        if (t.dec.usesTableKey()) try name.print(alloc, "_t{s}", .{codebook_tables.tables[t.dec.table.?].digest});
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
pub fn moeGatedSharedFolded(s: mlx.mlx_stream, x: mlx.mlx_array, rb: *const Ragged, inds: mlx.mlx_array, scores: mlx.mlx_array, dec: exl3.Decode, sh: riders.Shared, gate: ?mlx.mlx_array) anyerror!?mlx.mlx_array {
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
pub fn moeGatedSharedFoldedGeo(s: mlx.mlx_stream, x: mlx.mlx_array, rb: *const Ragged, inds: mlx.mlx_array, scores: mlx.mlx_array, dec: exl3.Decode, sh: riders.Shared, gate: ?mlx.mlx_array, geo: *const riders.Geometry) anyerror!?mlx.mlx_array {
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
    var pc: [max_groups]rg_kernels.RateClass = undefined;
    var dc: [max_groups]rg_kernels.RateClass = undefined;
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

    const pair_kind: rg_kernels.Kind = switch (dp.pair_kind) {
        .fused => .pair,
        .prepared => .pair_prepared,
        .split => .pair_split,
    };
    const down_kind: rg_kernels.Kind = switch (dp.down_kind) {
        .fused => .down,
        .prepared => .down_prepared,
    };
    var launches: usize = 3;

    const pair_layout = dp.pair_base_layout;
    const pair_nsplit: c_int = @intCast(dp.pair_nsplit);
    var key: GatedFoldKey = .{
        .kind = pair_kind,
        .rows = rows,
        .topk = topk,
        .nsplit = pair_nsplit,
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
        .classes = std.mem.zeroes([max_groups]rg_kernels.RateClass),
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
    key.classes = std.mem.zeroes([max_groups]rg_kernels.RateClass);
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
        middle_arr = try midMixedSlots(s, .{ ig, iu }, rb, slots, nslots, 0, pair_nsplit);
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

pub fn preparedOn(rb: *const Ragged) bool {
    return policy.ungatedFusedPrepared(raggedGeometry(rb, 0), raggedOverrides());
}

pub fn preparedOnRows(rb: *const Ragged, rows: c_int) bool {
    return policy.standalonePrepared(raggedGeometry(rb, 0), rows, raggedOverrides());
}

pub fn groupedOn(rb: *const Ragged) bool {
    return policy.groupedEligible(raggedGeometry(rb, 0));
}

var engaged: [2]bool = @splat(false);

/// Grouped prefill chains built: what a warm-up ran, for a test.
var prefill_chains_local: u64 = 0;
pub inline fn prefillChainsPtr() *u64 {
    return if (comptime build_options.test_seams) &types.testFlags().prefill_chains else &prefill_chains_local;
}

fn logEngaged(arm: enum { decode, prefill }, rb: *const Ragged, pair: usize, down: usize) void {
    if (arm == .prefill) prefillChainsPtr().* += 1;
    if (engaged[@backingInt(arm)]) return;
    engaged[@backingInt(arm)] = true;
    if (build_options.test_seams) return;
    switch (arm) {
        .decode => log.info("[trellis-groups] decode engaged groups={d} pair classes={d} down classes={d}\n", .{ rb.count, pair, down }),
        .prefill => log.info("[trellis-groups] prefill engaged groups={d}, one GEMM per group\n", .{rb.count}),
    }
}

/// Test arms of the prepared verify chain: null follows the geometry, a value forces it.
var prepared_force_local: ?bool = null;
pub inline fn preparedForcePtr() *?bool {
    return if (comptime build_options.test_seams) &types.testFlags().prepared_force else &prepared_force_local;
}

/// Test arm of the expert grouping: null follows the policy, 0 forces one threadgroup per slot, a bucket forces it.
pub var group_force: ?c_int = null;
pub fn setPreparedForce(v: ?bool) void {
    preparedForcePtr().* = v;
}
pub fn setGroupForce(v: ?c_int) void {
    group_force = v;
}

var prepared_engaged: bool = false;

/// Routed SwiGLU over decode or verify rows `x` [rows, hidden] for flat u32 `slots` and `scores`
/// [rows*topk]: ONE pair and ONE down dispatch whatever the group count (a pass per group lost at
/// every count: a dispatch costs a fixed ~10 us), then the served finish reduce, folding `shared`
/// (with `gate`: the bf16 `sigmoid(gate) * shared`) as the uniform chain does.
pub fn moeDecode(s: mlx.mlx_stream, x: mlx.mlx_array, rb: *const Ragged, slots: mlx.mlx_array, scores: mlx.mlx_array, topk: c_int, out_dtype: mlx.mlx_dtype, shared: ?mlx.mlx_array, gate: ?mlx.mlx_array) anyerror!mlx.mlx_array {
    return moeDecodeClamped(s, x, rb, slots, scores, topk, out_dtype, shared, gate, 0);
}

/// Per-call options for `moeDecodeClampedWith`.
pub const DecodeOpts = types.DecodeOpts;

/// `moeDecode` with the SwiGLU clamped at signed `limit`: `0` unclamped, `1..128` pre-SiLU (`silu(min(g, L)) * clamp(u, -L, L)`),
/// `-128..-1` post-SiLU (`min(silu(g), -L) * clamp(u, L, -L)`).
pub fn moeDecodeClamped(s: mlx.mlx_stream, x: mlx.mlx_array, rb: *const Ragged, slots: mlx.mlx_array, scores: mlx.mlx_array, topk: c_int, out_dtype: mlx.mlx_dtype, shared: ?mlx.mlx_array, gate: ?mlx.mlx_array, limit: c_int) anyerror!mlx.mlx_array {
    return moeDecodeClampedWith(s, x, rb, slots, scores, topk, out_dtype, shared, gate, limit, .{});
}

/// Zero-FFI pre-check for the sorted NAX decode arm: every dtype query and `policy.raggedDecodeArm` runs only
/// when it holds, so a call that stays on SIMD decode reads no array metadata.
pub fn routedNaxPrecheck(dp: policy.DecodePolicy, rows: c_int, nslots: c_int, topk: c_int, limit: c_int, has_shared: bool, has_gate: bool, has_expand: bool) bool {
    return routedNaxPrecheckFor(dp, rows, nslots, topk, limit, has_shared, has_gate, has_expand, false);
}

pub fn routedNaxPrecheckFor(dp: policy.DecodePolicy, rows: c_int, nslots: c_int, topk: c_int, limit: c_int, has_shared: bool, has_gate: bool, has_expand: bool, use_i8: bool) bool {
    const routed_on = if (use_i8) dp.routed_nax_i8 else dp.routed_nax_prefill;
    return routed_on and !has_gate and limit >= 0 and nslots == rows * topk and
        (rows > @as(c_int, @intCast(policy.DECODE_ROWS_MAX)) or (!has_shared and !has_expand)) and
        (!has_expand or has_shared);
}

/// The sorted NAX arm for `moeDecodeClampedWith`: the cheap pre-check first, then the dtype queries and
/// `policy.raggedDecodeArm`.
pub fn sortedNaxArm(dp: policy.DecodePolicy, x: mlx.mlx_array, slots: mlx.mlx_array, scores: mlx.mlx_array, shared: ?mlx.mlx_array, gate: ?mlx.mlx_array, expand: ?StreamExpand, rows: c_int, nslots: c_int, topk: c_int, limit: c_int, finish_dt: mlx.mlx_dtype) policy.RaggedDecodeArm {
    return sortedNaxArmFor(dp, x, slots, scores, shared, gate, expand, rows, nslots, topk, limit, finish_dt, false);
}

pub fn sortedNaxArmFor(dp: policy.DecodePolicy, x: mlx.mlx_array, slots: mlx.mlx_array, scores: mlx.mlx_array, shared: ?mlx.mlx_array, gate: ?mlx.mlx_array, expand: ?StreamExpand, rows: c_int, nslots: c_int, topk: c_int, limit: c_int, finish_dt: mlx.mlx_dtype, use_i8: bool) policy.RaggedDecodeArm {
    if (!routedNaxPrecheckFor(dp, rows, nslots, topk, limit, shared != null, gate != null, expand != null, use_i8)) return .simd_decode;
    const xdt = mlx.mlx_array_dtype(x);
    const shared_dtypes_ok = if (shared) |sh| blk: {
        const sh_dt = mlx.mlx_array_dtype(sh);
        if (expand) |e| {
            const e_dt = mlx.mlx_array_dtype(e.x);
            break :blk (finish_dt == .bfloat16 or finish_dt == .float32) and
                (e_dt == .bfloat16 or e_dt == .float32) and
                (sh_dt == .bfloat16 or sh_dt == .float32) and
                mlx.mlx_array_dtype(scores) == .float32 and
                mlx.mlx_array_dtype(e.post) == .float32 and
                mlx.mlx_array_dtype(e.comb) == .float32;
        }
        break :blk sh_dt == finish_dt or sh_dt == .bfloat16;
    } else true;
    return policy.raggedDecodeArmFor(
        dp,
        rows,
        nslots,
        topk,
        limit,
        shared != null,
        gate != null,
        expand != null,
        mlx.mlx_array_dtype(slots) == .uint32,
        xdt == .bfloat16 or xdt == .float16,
        shared_dtypes_ok,
        use_i8,
    );
}

/// `moeDecodeClamped` with explicit per-call routed-NAX options.
pub fn moeDecodeClampedWith(s: mlx.mlx_stream, x: mlx.mlx_array, rb: *const Ragged, slots: mlx.mlx_array, scores: mlx.mlx_array, topk: c_int, out_dtype: mlx.mlx_dtype, shared: ?mlx.mlx_array, gate: ?mlx.mlx_array, limit: c_int, opts: DecodeOpts) anyerror!mlx.mlx_array {
    if (limit < -128 or limit > 128) return error.InvalidTrellisClamp;
    if (rb.prefill_only) return error.TrellisSplitBankIsPrefillOnly;
    if (opts.expand != null and (shared == null or gate != null)) return error.BadTrellisShape;
    const geo = raggedGeometry(rb, topk);
    var ov = raggedOverrides();
    if (opts.routed_nax_off) ov.routed_nax_off = true;
    if (!policy.tileMajorAdmitted(geo, ov.funnel_off)) return error.TrellisTileMajorNeedsFunnel;
    const rows = mlx.getShape(x)[0];
    const need_slots = policy.standalonePrepared(geo, rows, ov) or rows >= policy.ROUTED_NAX_I8_MIN_ROWS;
    const nslots: c_int = if (need_slots) @intCast(mlx.mlx_array_size(slots)) else 0;
    const dp = policy.decodePolicy(.none, geo, rows, nslots, device.current(), false, ov);
    const finish_dt = opts.nax_out_dtype orelse out_dtype;
    const use_i8 = !opts.force_bf16 and dp.wantsRoutedI8(rows, kernels.int8MoeForcePtr().*) and rateGroupsInt8Serves(rb, kernels.activeDecode());
    const arm = sortedNaxArmFor(dp, x, slots, scores, shared, gate, opts.expand, rows, nslots, topk, limit, finish_dt, use_i8);
    if (arm != .simd_decode) {
        const force_bf16 = opts.force_bf16 or !use_i8;
        const y = try moePrefillFromWith(
            s,
            x,
            .{ .filled = .{ .rb = rb, .early = null } },
            slots,
            scores,
            topk,
            limit,
            finish_dt,
            force_bf16,
            shared,
            opts.expand,
        );
        routed_nax_calls += 1;
        return y;
    }
    var pc: [max_groups]rg_kernels.RateClass = undefined;
    var dc: [max_groups]rg_kernels.RateClass = undefined;
    const pair = classesOf(rb, false, &pc);
    const downs = classesOf(rb, true, &dc);
    logEngaged(.decode, rb, pair.len, downs.len);
    const prepared = dp.prepared;
    const group = dp.group;
    if (group > 0) kernels.logGroupedEngaged(group);
    const pair_nsplit: c_int = @intCast(dp.pair_nsplit);
    const inner = if (prepared) blk: {
        const prep = try kernels.pairPrepare(s, x, rb.suh[0], rb.suh[1], slots, rb.hidden, nslots, topk);
        defer _ = mlx.mlx_array_free(prep);
        break :blk try pairPreparedMixed(s, prep, rb, slots, topk, pair, group, pair_nsplit, dp.pair_sgs);
    } else try pairMixed(s, x, rb, slots, topk, pair, pair_nsplit);
    defer for (inner) |a| {
        _ = mlx.mlx_array_free(a);
    };
    const down = if (prepared) blk: {
        const middle = try midMixedSlots(s, inner, rb, slots, nslots, limit, pair_nsplit);
        defer _ = mlx.mlx_array_free(middle);
        prepared_engaged = true;
        break :blk try downPreparedMixed(s, middle, rb, slots, downs, group, dp.down_sgs);
    } else try downMixed(s, inner, rb, slots, downs, limit, pair_nsplit);
    defer _ = mlx.mlx_array_free(down);
    if (opts.keep) |k| if (opts.keep_shared_f32) |sh_f32| if (prepared and gate == null and shared != null) {
        k.holdPreShared(down, sh_f32);
        k.routed_nax_off = opts.routed_nax_off;
    };
    if (opts.expand) |e| {
        return kernels.downFinishReduceSharedExpandWith(s, down, rb.svh[2], slots, scores, rb.hidden, rows, topk, out_dtype, shared.?, e.x, e.post, e.comb, e.fp32);
    }
    return kernels.downFinishReduceWithShared(s, down, rb.svh[2], slots, scores, rb.hidden, rows, topk, out_dtype, shared, gate, false);
}

/// `moeDecode` with post-SiLU clamped SwiGLU (`min(silu(g), limit) * clamp(u, -limit, limit)`) for positive `limit` (`1..128`).
pub fn moeDecodePostSiluClamped(s: mlx.mlx_stream, x: mlx.mlx_array, rb: *const Ragged, slots: mlx.mlx_array, scores: mlx.mlx_array, topk: c_int, out_dtype: mlx.mlx_dtype, shared: ?mlx.mlx_array, gate: ?mlx.mlx_array, limit: c_int) anyerror!mlx.mlx_array {
    return moeDecodeClampedWith(s, x, rb, slots, scores, topk, out_dtype, shared, gate, try root.signedClampLimit(.post_silu, limit), .{ .routed_nax_off = true });
}

/// The most experts the window threadgroup holds, one thread each.
pub const PREFILL_MAX_EXPERTS: u32 = 512;

var group_window_kernel: ?mlx.mlx_fast_metal_kernel = null;

var sort_hist_kernel: ?mlx.mlx_fast_metal_kernel = null;

var sort_scan_kernel: ?mlx.mlx_fast_metal_kernel = null;

var sort_scatter_kernel: ?mlx.mlx_fast_metal_kernel = null;

/// Proportional launch width for a rate-group pool of `experts` out of `total_experts`:
/// weights the slot budget by `experts / total_experts` and bounds windows via `packedWindowBound`.
/// Launch width only: the kernel loops `win += stride` over `wnlive_shape[0]`, so arbitrary skew stays exact.
pub fn windowGridWeighted(n: c_int, experts: u32, total_experts: u32, win: c_int) c_int {
    if (n <= 0 or experts == 0 or total_experts == 0) return 1;
    const eff_e = @min(experts, total_experts);
    const share: c_int = @intCast(@max(
        @as(u64, 1),
        (@as(u64, @intCast(n)) * @as(u64, eff_e) + @as(u64, total_experts) - 1) / @as(u64, total_experts),
    ));
    return @max(@as(c_int, 1), packedWindowBound(share, eff_e, win));
}

const GroupWindows = struct {
    starts: mlx.mlx_array,
    nlives: mlx.mlx_array,
    inverse: mlx.mlx_array,
    local: mlx.mlx_array,
    per_all: c_int,
    n: c_int,
    non_nax: bool = false,
    sparse_verify: bool = false,
    f16_kpar: bool = false,
    moe_i8_schedule: ?policy.MoeI8Schedule = null,

    // Both scans pack each group's live windows from its segment start, one or more slots apiece.
    pub fn dispatchLen(w: GroupWindows, experts: u32) c_int {
        return @min(w.n, w.per_all + @as(c_int, @intCast(experts)));
    }
};

const WindowSeg = struct { starts: mlx.mlx_array, nlives: mlx.mlx_array, len: c_int };

/// Per-group `(starts, nlives)` slice cache shared across a layer's `gate`, `up`, and `down` GEMMs.
/// When a single-group bank's dispatch length covers the whole buffer, returns `w.starts`/`w.nlives`
/// directly with zero `mlx_slice` ops.
const WindowSlices = struct {
    starts: [max_groups]mlx.mlx_array = @splat(.{ .ctx = null }),
    nlives: [max_groups]mlx.mlx_array = @splat(.{ .ctx = null }),
    lens: [max_groups]c_int = @splat(0),

    fn deinit(self: *WindowSlices) void {
        for (0..max_groups) |g| {
            freeHandle(&self.starts[g]);
            freeHandle(&self.nlives[g]);
        }
    }

    fn get(self: *WindowSlices, s: mlx.mlx_stream, rb: *const Ragged, w: *const GroupWindows, g: usize) !WindowSeg {
        if (self.starts[g].ctx != null) {
            return .{ .starts = self.starts[g], .nlives = self.nlives[g], .len = self.lens[g] };
        }
        const lo: c_int = @as(c_int, @intCast(g)) * w.per_all + @as(c_int, @intCast(rb.base[g]));
        const len = w.dispatchLen(rb.experts_of[g]);
        if (lo == 0 and len == @as(c_int, @intCast(mlx.mlx_array_size(w.starts)))) {
            return .{ .starts = w.starts, .nlives = w.nlives, .len = len };
        }
        var starts = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(starts);
        try mlx.check(mlx.mlx_slice(&starts, w.starts, &[_]c_int{lo}, 1, &[_]c_int{lo + len}, 1, &[_]c_int{1}, 1, s));
        var nlives = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(nlives);
        try mlx.check(mlx.mlx_slice(&nlives, w.nlives, &[_]c_int{lo}, 1, &[_]c_int{lo + len}, 1, &[_]c_int{1}, 1, s));
        self.starts[g] = starts;
        self.nlives[g] = nlives;
        self.lens[g] = len;
        return .{ .starts = starts, .nlives = nlives, .len = len };
    }
};

/// Group dispatch order sorted by descending approximate weight bytes (`experts_of[g] * rates[g][pi]`),
/// preserving group index order on ties so the heaviest group starts immediately in single-plane mode.
fn singlePlaneGroupOrder(rb: *const Ragged, pi: usize, out: *[max_groups]u8) []const u8 {
    for (0..rb.count) |i| out[i] = @intCast(i);
    // Insertion sort preserves index order on ties and handles typical count=2..3 in a few compares.
    var i: usize = 1;
    while (i < rb.count) : (i += 1) {
        const g = out[i];
        const work = @as(u64, rb.experts_of[g]) * rb.rates[g][pi];
        var j = i;
        while (j > 0) : (j -= 1) {
            const prev = out[j - 1];
            const prev_work = @as(u64, rb.experts_of[prev]) * rb.rates[prev][pi];
            if (prev_work >= work) break;
            out[j] = prev;
        }
        out[j] = g;
    }
    return out[0..rb.count];
}

pub const SortedWindows = struct {
    sorted: mlx.mlx_array,
    order_i: mlx.mlx_array,
    w: GroupWindows,

    pub fn deinit(self: *SortedWindows) void {
        for ([_]mlx.mlx_array{ self.sorted, self.order_i, self.w.starts, self.w.nlives, self.w.inverse, self.w.local }) |a| {
            if (a.ctx != null) _ = mlx.mlx_array_free(a);
        }
    }
};

/// Counting-sorts `slots` by expert id and builds `(sorted, order_i, starts, nlives, inverse, local)` in 3
/// dispatches when `slots` is u32 and `rb.experts <= PREFILL_MAX_EXPERTS`, else falls back to `argsort + groupWindows`.
pub fn sortAndWindows(s: mlx.mlx_stream, rb: *const Ragged, slots: mlx.mlx_array, n: c_int, win: c_int) !SortedWindows {
    if (win <= 0) return error.BadTrellisShape;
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
    const c1_key: SortHistKey = .{ .nblocks = nblocks, .stride = stride };
    const c1 = sort_hist_cfgs.get(c1_key) orelse blk: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &.{nblocks * stride}, 1, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, nblocks * 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
        sort_hist_cfgs.put(c1_key, c);
        break :blk c;
    };
    const k1 = try kernels.getNamedKernel(&sort_hist_kernel, "sushi_trellis_rg_sort_hist", &.{ "slots", "params" }, &.{"hist"}, rg_kernels.SORT_HIST_SOURCE, "");
    const ov1 = try kernels.applyOuts(s, k1, &.{ slots, p1_arr }, c1, 1);
    defer _ = mlx.mlx_vector_array_free(ov1);
    const hist = try getOut(ov1, 0);
    defer _ = mlx.mlx_array_free(hist);

    // Pass 2: prefix scan + window table
    const c2_key: SortScanKey = .{ .nblocks = nblocks, .stride = stride, .capacity = capacity };
    const c2 = sort_scan_cfgs.get(c2_key) orelse blk: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &.{nblocks * stride}, 1, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &.{capacity}, 1, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &.{capacity}, 1, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, 512, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 512, 1, 1));
        sort_scan_cfgs.put(c2_key, c);
        break :blk c;
    };
    const k2 = try kernels.getNamedKernel(&sort_scan_kernel, "sushi_trellis_rg_sort_scan", &.{ "hist", "meta", "params" }, &.{ "offsets", "starts", "nlives" }, rg_kernels.SORT_SCAN_SOURCE, "");
    const ov2 = try kernels.applyOuts(s, k2, &.{ hist, rb.meta, p2_arr }, c2, 3);
    defer _ = mlx.mlx_vector_array_free(ov2);
    const offsets = try getOut(ov2, 0);
    defer _ = mlx.mlx_array_free(offsets);

    var out: SortedWindows = .{
        .sorted = .{ .ctx = null },
        .order_i = .{ .ctx = null },
        .w = .{ .starts = .{ .ctx = null }, .nlives = .{ .ctx = null }, .inverse = .{ .ctx = null }, .local = .{ .ctx = null }, .per_all = per_all, .n = n },
    };
    errdefer out.deinit();
    out.w.starts = try getOut(ov2, 1);
    out.w.nlives = try getOut(ov2, 2);

    // Pass 3: parallel scatter of sorted, order, inverse, local
    const c3_key: SortScatterKey = .{ .n = n, .nblocks = nblocks };
    const c3 = sort_scatter_cfgs.get(c3_key) orelse blk: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &.{n}, 1, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &.{n}, 1, .int32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &.{n}, 1, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &.{n}, 1, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, nblocks * 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
        sort_scatter_cfgs.put(c3_key, c);
        break :blk c;
    };
    const k3 = try kernels.getNamedKernel(&sort_scatter_kernel, "sushi_trellis_rg_sort_scatter", &.{ "slots", "offsets", "meta", "params" }, &.{ "sorted", "order", "inverse", "local" }, rg_kernels.SORT_SCATTER_SOURCE, "");
    const ov3 = try kernels.applyOuts(s, k3, &.{ slots, offsets, rb.meta, p1_arr }, c3, 4);
    defer _ = mlx.mlx_vector_array_free(ov3);
    out.sorted = try getOut(ov3, 0);
    out.order_i = try getOut(ov3, 1);
    out.w.inverse = try getOut(ov3, 2);
    out.w.local = try getOut(ov3, 3);
    return out;
}

const SortHistKey = struct { nblocks: c_int, stride: c_int };
const SortScanKey = struct { nblocks: c_int, stride: c_int, capacity: c_int };
const SortScatterKey = struct { n: c_int, nblocks: c_int };
const GroupWindowKey = struct { n: c_int, capacity: c_int, e: c_int, win: c_int };
const CombineKey = struct { rows: c_int, dim: c_int, first: c_int };

var sort_hist_cfgs: kernel_src.CfgCache(SortHistKey, 32) = .{};
var sort_scan_cfgs: kernel_src.CfgCache(SortScanKey, 32) = .{};
var sort_scatter_cfgs: kernel_src.CfgCache(SortScatterKey, 32) = .{};
var group_window_cfgs: kernel_src.CfgCache(GroupWindowKey, 32) = .{};
var combine_cfgs: kernel_src.CfgCache(CombineKey, 64) = .{};

/// The grid of a launch spreading `n` rows over threadgroups of `e` threads, whole threadgroups.
pub fn groupWindowGrid(n: c_int, e: c_int) c_int {
    const tgs: c_int = @max(1, @divTrunc(n + e - 1, e));
    return tgs * e;
}

pub fn groupWindows(s: mlx.mlx_stream, rb: *const Ragged, sorted: mlx.mlx_array, order: mlx.mlx_array, n: c_int, win: c_int) !GroupWindows {
    if (rb.experts > PREFILL_MAX_EXPERTS) return error.TrellisRaggedPrefillExperts;
    const per_all = @divTrunc(n + win - 1, win);
    const capacity = @as(c_int, @intCast(rb.count)) * per_all + @as(c_int, @intCast(rb.experts));
    const e: c_int = @intCast(rb.experts);
    const cfg_key: GroupWindowKey = .{ .n = n, .capacity = capacity, .e = e, .win = win };
    const cfg = group_window_cfgs.get(cfg_key) orelse blk: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        for (0..2) |_| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &.{capacity}, 1, .uint32));
        for (0..2) |_| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &.{n}, 1, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, groupWindowGrid(n, e), 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, e, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "WIN", win));
        // The expert and group counts of a split bank change per chunk, so they ride in `count`, not the kernel name.
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "MAX_EXPERTS", @intCast(PREFILL_MAX_EXPERTS)));
        group_window_cfgs.put(cfg_key, c);
        break :blk c;
    };
    const nn = [2]u32{ @intCast(n), @intCast(rb.count) };
    const count = try host_side.made(mlx.mlx_array_new_data(&nn, &.{2}, 1, .uint32));
    defer _ = mlx.mlx_array_free(count);
    var sorted_u32 = mlx.mlx_array_new();
    const cast_sorted = mlx.mlx_array_dtype(sorted) != .uint32;
    defer if (cast_sorted) {
        _ = mlx.mlx_array_free(sorted_u32);
    };
    if (cast_sorted) try mlx.check(mlx.mlx_astype(&sorted_u32, sorted, .uint32, s));
    const eids_in = if (cast_sorted) sorted_u32 else sorted;
    const kernel = try kernels.getNamedKernel(&group_window_kernel, "sushi_trellis_rg_windows", &.{ "eids", "order", "count", "meta" }, &.{ "starts", "nlives", "inverse", "local" }, rg_kernels.GROUP_WINDOW_SOURCE, "");
    const ov = try kernels.applyOuts(s, kernel, &.{ eids_in, order, count, rb.meta }, cfg, 4);
    defer _ = mlx.mlx_vector_array_free(ov);
    var out: GroupWindows = .{ .starts = .{ .ctx = null }, .nlives = .{ .ctx = null }, .inverse = .{ .ctx = null }, .local = .{ .ctx = null }, .per_all = per_all, .n = n };
    errdefer for ([_]mlx.mlx_array{ out.starts, out.nlives, out.inverse, out.local }) |a| {
        if (a.ctx != null) _ = mlx.mlx_array_free(a);
    };
    out.starts = try getOut(ov, 0);
    out.nlives = try getOut(ov, 1);
    out.inverse = try getOut(ov, 2);
    out.local = try getOut(ov, 3);
    return out;
}

var combine_kernels: [2]?mlx.mlx_fast_metal_kernel = @splat(null);

const PLANE_NAMES = blk: {
    var names: [rg_kernels.COMBINE_PLANES][*:0]const u8 = undefined;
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
        const m = @min(rg_kernels.COMBINE_PLANES, planes.len - first);
        const chained = prev != null;
        const slot = &combine_kernels[@intFromBool(chained)];
        // Every dispatch binds all COMBINE_PLANES planes (the last real one repeated, its cases never reached), so the
        // source and the library are one per chain position whatever the group count.
        const kernel = slot.* orelse blk: {
            const alloc = std.heap.page_allocator;
            const src = try rg_kernels.combineSource(alloc, rg_kernels.COMBINE_PLANES, chained);
            defer alloc.free(src);
            const name = try std.fmt.allocPrintSentinel(alloc, "sushi_trellis_rg_combine{s}", .{if (chained) "_chained" else ""}, 0);
            defer alloc.free(name);
            var ins: [rg_kernels.COMBINE_PLANES + 3][*:0]const u8 = undefined;
            ins[0] = "eids";
            ins[1] = "meta";
            var k: usize = 2;
            if (chained) {
                ins[k] = "prev";
                k += 1;
            }
            @memcpy(ins[k..][0..rg_kernels.COMBINE_PLANES], PLANE_NAMES[0..rg_kernels.COMBINE_PLANES]);
            break :blk try kernels.getNamedKernel(slot, name.ptr, ins[0 .. k + rg_kernels.COMBINE_PLANES], &.{"y"}, src, "");
        };
        const combine_key: CombineKey = .{ .rows = sh[0], .dim = sh[1], .first = @intCast(first) };
        const cfg = combine_cfgs.get(combine_key) orelse blk: {
            const c = mlx.mlx_fast_metal_kernel_config_new();
            errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, sh.ptr, sh.len, .float16));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, @divExact(sh[1], 4), sh[0], 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, @min(256, @divExact(sh[1], 4)), 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "DIM", sh[1]));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "FIRST", @intCast(first)));
            combine_cfgs.put(combine_key, c);
            break :blk c;
        };
        var ins: [rg_kernels.COMBINE_PLANES + 3]mlx.mlx_array = undefined;
        ins[0] = sorted;
        ins[1] = meta;
        var k: usize = 2;
        if (prev) |p| {
            ins[k] = p;
            k += 1;
        }
        @memcpy(ins[k..][0..m], planes[first..][0..m]);
        for (ins[k + m .. k + rg_kernels.COMBINE_PLANES]) |*pad| pad.* = planes[first + m - 1];
        const ov = try kernels.applyOuts(s, kernel, ins[0 .. k + rg_kernels.COMBINE_PLANES], cfg, 1);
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
pub fn warmCombine(s: mlx.mlx_stream, dim: c_int) anyerror!void {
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
    pub fn start(self: *const EarlyPlanes, rb: *const Ragged, group: usize) anyerror!void {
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
        std.debug.assert(self.made >= 1 and self.made <= DIRECT_PLANES);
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

/// Test seam: force the BN=64 routed INT8 GEMM on or off (`null` = enabled when `moe_i8_bn64.serves` holds).
pub var int8_bn64_force: ?bool = null;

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
fn gemmPlaneOf(s: mlx.mlx_stream, x: PrepAct, rb: *const Ragged, pi: usize, g: usize, w: *const GroupWindows, segs: ?*WindowSlices, win: c_int) !mlx.mlx_array {
    return gemmPlaneOn(s, x, rb, pi, g, w, segs, win, null);
}

/// `gemmPlaneOf`, its rows written over `into` where one is given (the plane the groups before wrote).
fn gemmPlaneOn(s: mlx.mlx_stream, x: PrepAct, rb: *const Ragged, pi: usize, g: usize, w: *const GroupWindows, segs: ?*WindowSlices, win: c_int, into: ?mlx.mlx_array) !mlx.mlx_array {
    const policy_dec = kernels.activeDecode();
    kernels.setDecodeParams(policy_dec.effectiveForRate(.{ .n = rb.rates[g][pi] }));
    defer kernels.setDecodeParams(policy_dec);
    var local_starts: mlx.mlx_array = .{ .ctx = null };
    var local_nlives: mlx.mlx_array = .{ .ctx = null };
    defer freeHandle(&local_starts);
    defer freeHandle(&local_nlives);
    const seg: WindowSeg = if (segs) |cache|
        try cache.get(s, rb, w, g)
    else blk: {
        const lo: c_int = @as(c_int, @intCast(g)) * w.per_all + @as(c_int, @intCast(rb.base[g]));
        const len = w.dispatchLen(rb.experts_of[g]);
        if (lo == 0 and len == @as(c_int, @intCast(mlx.mlx_array_size(w.starts)))) {
            break :blk .{ .starts = w.starts, .nlives = w.nlives, .len = len };
        }
        local_starts = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_slice(&local_starts, w.starts, &[_]c_int{lo}, 1, &[_]c_int{lo + len}, 1, &[_]c_int{1}, 1, s));
        local_nlives = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_slice(&local_nlives, w.nlives, &[_]c_int{lo}, 1, &[_]c_int{lo + len}, 1, &[_]c_int{1}, 1, s));
        break :blk .{ .starts = local_starts, .nlives = local_nlives, .len = len };
    };
    const trellis = projOf(rb.views[g], pi).trellis;
    const tab: kernels.WindowTable = .{
        .starts = seg.starts,
        .nlives = seg.nlives,
        .nwin = if (w.non_nax) @min(seg.len, packedWindowBound(w.n, rb.experts_of[g], win)) else seg.len,
        .group_grid = if (rb.count == 1) seg.len else @min(seg.len, windowGridWeighted(w.n, rb.experts_of[g], rb.experts, win)),
        .sparse_verify = w.sparse_verify,
        .f16_kpar = w.f16_kpar,
        .moe_i8_schedule = w.moe_i8_schedule,
    };
    const order: kernels.TileOrder = if (rb.tile_major) .tile_major else .pack;
    if (x == .i8 or rb.inter_lo != null or w.f16_kpar) {
        const tiles: kernels.TileView = if (rb.inter_lo) |inter_lo|
            (if (pi == 2)
                .{ .it_lo = @divExact(inter_lo, 16), .it = @divExact(rb.inter, 16), .ot = @divExact(rb.hidden, 16) }
            else
                .{ .ot_lo = @divExact(inter_lo, 16), .it = @divExact(rb.hidden, 16), .ot = @divExact(rb.inter, 16) })
        else blk: {
            const ts = mlx.getShape(trellis);
            if (ts.len != 4) return error.BadTrellisShape;
            break :blk .{ .it = ts[1], .ot = ts[2] };
        };
        if (x == .i8) {
            const allow_bn128 = !@import("build_options").test_seams or bn128.moe_i8_bn128_force != false;
            const allow_bm32 = !@import("build_options").test_seams or moe_i8_bm32.force != false;
            if (w.sparse_verify and allow_bn128 and bn128.serves(tiles, order))
                return kernels.residentGemmSorted(s, x.i8.q, x.i8.scales, trellis, w.local, win, tab, order, tiles, into);
            if (@import("build_options").test_seams and moe_i8_bm32.force == true and moe_i8_bm32.serves(tiles, order))
                return moe_i8_bm32.gemmSorted(s, x.i8.q, x.i8.scales, trellis, w.local, win, tab, order, tiles, into);
            if (int8_bn64_force) |f_bn64| {
                if (f_bn64 and moe_i8_bn64.serves(tiles, order))
                    return moe_i8_bn64.gemmSortedOrdered(s, x.i8.q, x.i8.scales, trellis, w.local, win, tab, order, tiles, into, kernels.activeDecode());
                var bn32_tab = tab;
                bn32_tab.sparse_verify = false;
                bn32_tab.moe_i8_schedule = .bm64_bn32;
                if (rb.inter_lo != null) return kernels.residentGemmSorted(s, x.i8.q, x.i8.scales, trellis, w.local, win, bn32_tab, order, tiles, into);
                return if (into) |t|
                    kernels.innerGemmSortedTableOrderedI8Into(s, x.i8, trellis, w.local, win, true, bn32_tab, order, t)
                else
                    kernels.innerGemmSortedTableOrderedI8(s, x.i8, trellis, w.local, win, true, bn32_tab, order);
            }
            const sched = w.moe_i8_schedule orelse .bm32_bn64;
            switch (sched) {
                .bm16_bn128 => {
                    if (allow_bn128 and bn128.serves(tiles, order))
                        return kernels.residentGemmSorted(s, x.i8.q, x.i8.scales, trellis, w.local, win, tab, order, tiles, into);
                    if (allow_bm32 and moe_i8_bm32.serves(tiles, order))
                        return moe_i8_bm32.gemmSorted(s, x.i8.q, x.i8.scales, trellis, w.local, win, tab, order, tiles, into);
                    if (moe_i8_bn64.serves(tiles, order))
                        return moe_i8_bn64.gemmSortedOrdered(s, x.i8.q, x.i8.scales, trellis, w.local, win, tab, order, tiles, into, kernels.activeDecode());
                },
                .bm32_bn64 => {
                    if (allow_bm32 and moe_i8_bm32.serves(tiles, order))
                        return moe_i8_bm32.gemmSorted(s, x.i8.q, x.i8.scales, trellis, w.local, win, tab, order, tiles, into);
                    if (moe_i8_bn64.serves(tiles, order))
                        return moe_i8_bn64.gemmSortedOrdered(s, x.i8.q, x.i8.scales, trellis, w.local, win, tab, order, tiles, into, kernels.activeDecode());
                },
                .bm64_bn64_4sg => {
                    if (moe_i8_bn64.serves4Sg(tiles, order))
                        return moe_i8_bn64.gemmSorted4Sg(s, x.i8.q, x.i8.scales, trellis, w.local, win, tab, tiles, into, kernels.activeDecode());
                    if (moe_i8_bn64.serves(tiles, order))
                        return moe_i8_bn64.gemmSortedOrdered(s, x.i8.q, x.i8.scales, trellis, w.local, win, tab, order, tiles, into, kernels.activeDecode());
                },
                .bm64_bn64_8sg => {
                    if (moe_i8_bn64.serves(tiles, order))
                        return moe_i8_bn64.gemmSortedOrdered(s, x.i8.q, x.i8.scales, trellis, w.local, win, tab, order, tiles, into, kernels.activeDecode());
                },
                .bm64_bn32 => {},
            }
        }
        if (rb.inter_lo != null or w.f16_kpar) return switch (x) {
            .f16 => |a| if (kernels.gemmNaxOn())
                kernels.residentGemmSorted(s, a, null, trellis, w.local, win, tab, order, tiles, into)
            else blk: {
                const sub = try linear.sliceTrellisView(s, trellis, tiles, order);
                defer _ = mlx.mlx_array_free(sub);
                break :blk if (into) |t|
                    kernels.innerGemmSortedTableOrderedInto(s, a, sub, w.local, win, true, tab, order, t)
                else
                    kernels.innerGemmSortedTableOrdered(s, a, sub, w.local, win, true, tab, order);
            },
            .i8 => |p| kernels.residentGemmSorted(s, p.q, p.scales, trellis, w.local, win, tab, order, tiles, into),
        };
    }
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

/// Writes every group's disjoint rows into a single plane via `bindOutDisjoint` / `into`,
/// starting with the heaviest group so its waves fill the GPU first.
fn singlePlaneGemm(s: mlx.mlx_stream, x: PrepAct, rb: *const Ragged, pi: usize, w: *const GroupWindows, segs: ?*WindowSlices, win: c_int) !mlx.mlx_array {
    var order_buf: [max_groups]u8 = undefined;
    const order = singlePlaneGroupOrder(rb, pi, &order_buf);
    var plane = try gemmPlaneOn(s, x, rb, pi, order[0], w, segs, win, .{ .ctx = null });
    errdefer _ = mlx.mlx_array_free(plane);
    for (order[1..]) |g| {
        const next = try gemmPlaneOn(s, x, rb, pi, g, w, segs, win, plane);
        _ = mlx.mlx_array_free(plane);
        plane = next;
    }
    return plane;
}

/// One projection's GEMM, once per group. `keep` takes a handle to each group's plane.
/// When `keep == null`, `kernels.prefillFastOn()`, `rb.count > 1`, and `x` lives on the engine,
/// all groups write their disjoint rows into a single plane via `singlePlaneGemm` (saving `rb.count - 1`
/// full planes and letting downstream `mid`/`reduce` read one contiguous plane).
fn gemmPlanes(s: mlx.mlx_stream, x: PrepAct, rb: *const Ragged, pi: usize, w: *const GroupWindows, segs: ?*WindowSlices, win: c_int, keep: ?*[max_groups]mlx.mlx_array) !GroupPlanes {
    var planes: GroupPlanes = .{};
    errdefer planes.deinit();
    if (keep == null and kernels.prefillFastOn() and rb.count > 1 and x.isOurs()) {
        planes.arr[0] = try singlePlaneGemm(s, x, rb, pi, w, segs, win);
        planes.made = 1;
        return planes;
    }
    for (0..rb.count) |g| {
        planes.arr[g] = try gemmPlaneOf(s, x, rb, pi, g, w, segs, win);
        planes.made += 1;
        if (keep) |k| {
            k[g] = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_array_set(&k[g], planes.arr[g]));
        }
    }
    return planes;
}

/// `gemmPlanes` combined into one plane. On the engine each group writes its own rows over the first group's plane, so
/// one plane is held, never a plane a group and a combine of them (`singlePlaneGemm`); the bytes are the combine's.
fn groupedGemm(s: mlx.mlx_stream, x: PrepAct, rb: *const Ragged, pi: usize, sorted: mlx.mlx_array, w: *const GroupWindows, segs: ?*WindowSlices, win: c_int, keep: ?*[max_groups]mlx.mlx_array) !mlx.mlx_array {
    if (keep == null and rb.count > 1 and x.isOurs()) {
        return singlePlaneGemm(s, x, rb, pi, w, segs, win);
    }
    var planes = try gemmPlanes(s, x, rb, pi, w, segs, win, keep);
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
            .staged => |st| blk: {
                var out_rb: *const Ragged = undefined;
                try st.scales(st.ctx, &out_rb).unwrap();
                break :blk out_rb;
            },
        };
    }

    /// The gate and up planes of every pool, uncombined. Frees `xg`/`xu` as soon as each GEMM finishes.
    fn gateUp(self: PlaneSource, s: mlx.mlx_stream, rb: *const Ragged, xg: *?PrepAct, xu: *?PrepAct, w: *const GroupWindows, segs: ?*WindowSlices, win: c_int) !GateUp {
        switch (self) {
            .filled => |f| {
                var gate = try gemmPlanes(s, xg.*.?, rb, 0, w, segs, win, if (f.early) |e| &e.gate else null);
                errdefer gate.deinit();
                xg.*.?.deinit();
                xg.* = null;
                const up = try gemmPlanes(s, xu.*.?, rb, 1, w, segs, win, if (f.early) |e| &e.up else null);
                xu.*.?.deinit();
                xu.* = null;
                return .{ .gate = gate, .up = up };
            },
            .staged => |st| {
                const res = try gateUpStaged(s, xg.*.?, xu.*.?, rb, w, segs, win, st);
                xg.*.?.deinit();
                xg.* = null;
                xu.*.?.deinit();
                xu.* = null;
                return res;
            },
        }
    }

    /// The gate and up planes, each combined into one. Frees `xg`/`xu` as soon as each GEMM finishes.
    fn gateUpCombined(self: PlaneSource, s: mlx.mlx_stream, rb: *const Ragged, xg: *?PrepAct, xu: *?PrepAct, sorted: mlx.mlx_array, w: *const GroupWindows, segs: ?*WindowSlices, win: c_int) !struct { gate: mlx.mlx_array, up: mlx.mlx_array } {
        switch (self) {
            .filled => |f| {
                const g = try groupedGemm(s, xg.*.?, rb, 0, sorted, w, segs, win, if (f.early) |e| &e.gate else null);
                errdefer _ = mlx.mlx_array_free(g);
                xg.*.?.deinit();
                xg.* = null;
                const u = try groupedGemm(s, xu.*.?, rb, 1, sorted, w, segs, win, if (f.early) |e| &e.up else null);
                xu.*.?.deinit();
                xu.* = null;
                return .{ .gate = g, .up = u };
            },
            .staged => |st| {
                var planes = try gateUpStaged(s, xg.*.?, xu.*.?, rb, w, segs, win, st);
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

// Both scans pack live windows first. Each active expert costs one slot for its
// first window and WIN more for each additional window, even under maximal skew.
fn packedWindowBound(n: c_int, experts: u32, win: c_int) c_int {
    if (n <= 0 or experts == 0 or win <= 0) return 1; // Empty pools still need a nonzero grid.
    const active = @min(n, @as(c_int, @intCast(experts)));
    return active + @divTrunc(n - active, win);
}

var gemm_win_pinned: ?bool = null;

// Keep an explicit WIN=32 usable for parity runs even though it equals the default.
fn prefillWindowRows(n: c_int, experts: u32, nax: bool, i8_act: bool) c_int {
    if (i8_act) return kernels.GEMM_I8_WINDOW_MAX_ROWS;
    const win = kernels.gemmWindowRows();
    if (nax or win != kernels.GEMM_WINDOW_ROWS) return win;
    if (gemm_win_pinned == null)
        gemm_win_pinned = kernels.resolveGemmWindowRows(policy.trellisEnvSlice("GEMM_WIN")) != null;
    return routedWindowRows(n, experts, gemm_win_pinned.?);
}

fn routedWindowRows(n: c_int, experts: u32, pinned: bool) c_int {
    if (!pinned and n <= 16 * @as(i64, experts)) return 16;
    return kernels.GEMM_WINDOW_ROWS;
}

/// Routed SwiGLU over prefill rows `x` [rows, hidden]: the served prefill chain (token prepare, gate
/// and up GEMMs, SwiGLU mid, down GEMM, inverse-indexed finish) with each GEMM run once per group.
pub fn moePrefill(s: mlx.mlx_stream, x: mlx.mlx_array, rb: *const Ragged, slots: mlx.mlx_array, scores: mlx.mlx_array, topk: c_int) anyerror!mlx.mlx_array {
    return moePrefillClamped(s, x, rb, slots, scores, topk, 0);
}

/// `moePrefill` with the SwiGLU clamped at signed `limit`: `0` unclamped, `1..128` pre-SiLU, `-128..-1` post-SiLU.
pub fn moePrefillClamped(s: mlx.mlx_stream, x: mlx.mlx_array, rb: *const Ragged, slots: mlx.mlx_array, scores: mlx.mlx_array, topk: c_int, limit: c_int) anyerror!mlx.mlx_array {
    return moePrefillEarly(s, x, rb, slots, scores, topk, limit, null);
}

/// `moePrefill` with post-SiLU clamped SwiGLU (`min(silu(g), limit) * clamp(u, -limit, limit)`) for positive `limit` (`1..128`).
pub fn moePrefillPostSiluClamped(s: mlx.mlx_stream, x: mlx.mlx_array, rb: *const Ragged, slots: mlx.mlx_array, scores: mlx.mlx_array, topk: c_int, limit: c_int) anyerror!mlx.mlx_array {
    return moePrefillClamped(s, x, rb, slots, scores, topk, try root.signedClampLimit(.post_silu, limit));
}

/// `moePrefillClamped`, keeping each pool's gate and up planes in `early`.
pub fn moePrefillEarly(s: mlx.mlx_stream, x: mlx.mlx_array, rb: *const Ragged, slots: mlx.mlx_array, scores: mlx.mlx_array, topk: c_int, limit: c_int, early: ?*EarlyPlanes) anyerror!mlx.mlx_array {
    return moePrefillFrom(s, x, .{ .filled = .{ .rb = rb, .early = early } }, slots, scores, topk, limit, null);
}

/// `moePrefillEarly` returning its routed sum in `out_dtype` (the finish's reduce writes it, as the decode chain's
/// does): f32 lets a caller that adds several routes' sums (a route split into expert groups) round once.
pub fn moePrefillEarlyTo(s: mlx.mlx_stream, x: mlx.mlx_array, rb: *const Ragged, slots: mlx.mlx_array, scores: mlx.mlx_array, topk: c_int, limit: c_int, early: ?*EarlyPlanes, out_dtype: mlx.mlx_dtype) anyerror!mlx.mlx_array {
    return moePrefillFrom(s, x, .{ .filled = .{ .rb = rb, .early = early } }, slots, scores, topk, limit, out_dtype);
}

/// `moePrefillEarly` with the fill read group by group (`FillStages`).
pub fn moePrefillStaged(s: mlx.mlx_stream, x: mlx.mlx_array, slots: mlx.mlx_array, scores: mlx.mlx_array, topk: c_int, limit: c_int, stages: FillStages) anyerror!mlx.mlx_array {
    return moePrefillFrom(s, x, .{ .staged = stages }, slots, scores, topk, limit, null);
}

/// `out_dtype` null: the routed sum in x's dtype.
fn moePrefillFrom(s: mlx.mlx_stream, x: mlx.mlx_array, src: PlaneSource, slots: mlx.mlx_array, scores: mlx.mlx_array, topk: c_int, limit: c_int, out_dtype: ?mlx.mlx_dtype) !mlx.mlx_array {
    return moePrefillFromWith(s, x, src, slots, scores, topk, limit, out_dtype, false, null, null);
}

fn moePrefillFromWith(s: mlx.mlx_stream, x: mlx.mlx_array, src: PlaneSource, slots: mlx.mlx_array, scores: mlx.mlx_array, topk: c_int, limit: c_int, out_dtype: ?mlx.mlx_dtype, force_bf16: bool, shared: ?mlx.mlx_array, expand: ?StreamExpand) !mlx.mlx_array {
    if (limit < -128 or limit > 128) return error.InvalidTrellisClamp;
    if (expand != null and shared == null) return error.BadTrellisShape;
    const rb = try src.bank();
    const rows = mlx.getShape(x)[0];
    const n = rows * topk;
    logEngaged(.prefill, rb, 0, 0);
    const active_dec = kernels.activeDecode();
    const policy_experts = rb.policyExperts();
    const test_i8_pin = build_options.test_seams and (bn128.moe_i8_bn128_force != null or kernels.int8PrefillForcePtr().* != null or kernels.int8MoeForcePtr().* != null or int8_bn64_force != null);
    const nax = kernels.gemmNaxOn();
    const use_m16_f16 = !test_i8_pin and nax and policy.preferM16F16Kpar(device.current().class, active_dec.codebook == .pair1, rb.tile_major, rows, policy_experts, topk, kernels.m16F16KparForce());
    const use_i8 = !force_bf16 and !use_m16_f16 and rateGroupsInt8Serves(rb, active_dec) and
        policy.routedInt8PrefillOn(device.current().class, rb.tile_major, rows, policy_experts, topk, kernels.int8MoeOverride());
    const win = prefillWindowRows(n, policy_experts, nax, use_i8);
    var sw = try sortAndWindows(s, rb, slots, n, win);
    sw.w.non_nax = !nax;
    sw.w.f16_kpar = !use_i8 and use_m16_f16;
    sw.w.sparse_verify = use_i8 and bn128.preferFor(rows, policy_experts, topk, if (rb.tile_major) .tile_major else .pack);
    sw.w.moe_i8_schedule = if (use_i8) (if (sw.w.sparse_verify) .bm16_bn128 else policy.moeI8ScheduleFor(rows, policy_experts, topk, rb.tile_major, device.current().class)) else null;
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
    var segs: WindowSlices = .{};
    defer segs.deinit();
    const gu = try src.gateUpCombined(s, rb, &prep0, &prep1, sw.sorted, &sw.w, &segs, win);
    var gu_gate: ?mlx.mlx_array = gu.gate;
    var gu_up: ?mlx.mlx_array = gu.up;
    defer if (gu_gate) |a| {
        _ = mlx.mlx_array_free(a);
    };
    defer if (gu_up) |a| {
        _ = mlx.mlx_array_free(a);
    };
    var mid: ?PrepAct = if (use_i8)
        .{ .i8 = try kernels.midWithScaleViewI8(s, gu_gate.?, gu_up.?, rb.svh[0], rb.svh[1], rb.suh[2], sw.sorted, rb.inter, n, limit, rb.inter_stride, rb.inter_lo orelse 0) }
    else
        .{ .f16 = try kernels.midWithScaleView(s, gu_gate.?, gu_up.?, rb.svh[0], rb.svh[1], rb.suh[2], sw.sorted, rb.inter, n, limit, rb.inter_stride, rb.inter_lo orelse 0) };
    _ = mlx.mlx_array_free(gu_gate.?);
    gu_gate = null;
    _ = mlx.mlx_array_free(gu_up.?);
    gu_up = null;
    defer if (mid) |*a| a.deinit();
    const d = try groupedGemm(s, mid.?, rb, 2, sw.sorted, &sw.w, &segs, win, null);
    mid.?.deinit();
    mid = null;
    defer _ = mlx.mlx_array_free(d);
    const finish_dt = out_dtype orelse mlx.mlx_array_dtype(x);
    if (expand) |e| {
        return sorted_windows.finishSortedInverseSharedExpandWith(s, d, sw.w.inverse, rb.svh[2], slots, scores, rb.hidden, rows, topk, finish_dt, shared.?, e.x, e.post, e.comb, e.fp32);
    }
    if (shared) |sh| {
        return sorted_windows.finishSortedInverseShared(s, d, sw.w.inverse, rb.svh[2], slots, scores, rb.hidden, rows, topk, finish_dt, sh);
    }
    return sorted_windows.finishSortedInverse(s, d, sw.w.inverse, rb.svh[2], slots, scores, rb.hidden, rows, topk, finish_dt);
}

const PrefillStage = enum { prep, mid, prep_i8, mid_i8, prep_shared_i8, mid_shared_i8 };

/// What shapes a prefill stage's launch: `n` routed slots (`rows * topk`) beside the shared expert's `rows`.
const PrefillGeo = struct { inter_stride: c_int = 0, inter_lo: c_int = 0, hidden: c_int, inter: c_int, n: c_int, rows: c_int, topk: c_int, limit: c_int, tok_prep: bool = false };

const PrefillFused = struct { kernel: mlx.mlx_fast_metal_kernel, cfg: mlx.mlx_fast_metal_kernel_config, grid: fuse.HorizontalGridParams };

var resident_mid_kernels: [6]?mlx.mlx_fast_metal_kernel = @splat(null);

var prefill_fused_kernels: [6]?mlx.mlx_fast_metal_kernel = @splat(null);

var prefill_reduce_kernel: ?mlx.mlx_fast_metal_kernel = null;

var prefill_reduce_cfgs: kernel_src.CfgCache(ReduceKey, 8) = .{};

fn prefillParts(alloc: std.mem.Allocator, stage: PrefillStage, g: PrefillGeo) !struct { a: fuse.Part, b: fuse.Part } {
    switch (stage) {
        .prep => {
            const tgs = @divExact(g.hidden, 128);
            const a_tgs: [3]c_int = if (g.tok_prep) .{ @divFloor(g.rows + 3, 4), tgs, 1 } else .{ tgs, @divFloor(g.n + 31, 32), 1 };
            const a_topk: c_int = if (g.tok_prep) g.topk + 65536 else g.topk;
            return .{
                .a = .{
                    .launch = .{ .tgs = a_tgs, .threads = 128, .ints = try intArgs(alloc, .{ .{ "IDIM", g.hidden }, .{ "TOPK", a_topk } }), .outs = try outs2(alloc, try halfOut(alloc, g.n, g.hidden), try halfOut(alloc, g.n, g.hidden)) },
                    .body = rg_kernels.PREFILL_PAIR_PREP_SOURCE,
                    .ins = &.{ "x", "suhg", "suhu", "slots", "order" },
                    .outs = &.{ "yg", "yu" },
                },
                .b = .{
                    .launch = .{ .tgs = .{ tgs, @divFloor(g.rows + 31, 32), 1 }, .threads = 128, .ints = try intArgs(alloc, .{ .{ "IDIM", g.hidden }, .{ "TOPK", 1 } }), .outs = try outs2(alloc, try halfOut(alloc, g.rows, g.hidden), try halfOut(alloc, g.rows, g.hidden)) },
                    .body = rg_kernels.SHARED_PREFILL_PREP_SOURCE,
                    .ins = &.{ "x", "suhg", "suhu", "slots" },
                    .outs = &.{ "yg", "yu" },
                },
            };
        },
        .mid => {
            const tgs = @divExact(g.inter, 128);
            const enc = kernels.encodeClampLimit(g.limit);
            const a_enc: c_int = if (g.tok_prep) enc + 65536 else enc;
            return .{
                .a = .{
                    .launch = .{ .tgs = .{ tgs, @divFloor(g.n + 31, 32), 1 }, .threads = 128, .ints = try intArgs(alloc, .{ .{ "ODIM", g.inter }, .{ "CLAMP_LIMIT", a_enc } }), .outs = try outs1(alloc, try halfOut(alloc, g.n, g.inter)) },
                    .body = rg_kernels.MID_PLANES_MULTI_SOURCE,
                    .ins = &rg_kernels.MID_PLANES_INS,
                    .outs = &.{"yd"},
                },
                .b = .{
                    .launch = .{ .tgs = .{ tgs, @divFloor(g.rows + 31, 32), 1 }, .threads = 128, .ints = try intArgs(alloc, .{ .{ "ODIM", g.inter }, .{ "CLAMP_LIMIT", enc } }), .outs = try outs1(alloc, try halfOut(alloc, g.rows, g.inter)) },
                    .body = rg_kernels.SHARED_MID_MULTI_SOURCE,
                    .ins = &.{ "ig", "iu", "svhg", "svhu", "suhd" },
                    .outs = &.{"yd"},
                },
            };
        },
        .prep_i8 => {
            const tgs = @divExact(g.hidden, 128);
            const tgs256 = if (@rem(g.hidden, 256) == 0) @divExact(g.hidden, 256) else tgs;
            const fast512 = g.tok_prep and g.topk <= 32 and @rem(g.hidden, 512) == 0;
            const threads: c_int = if (fast512) 64 else 128;
            const a_tgs: [3]c_int = if (fast512)
                .{ @divExact(g.hidden, 512), @divFloor(g.rows + 1, 2), 1 }
            else if (g.tok_prep)
                .{ if (g.topk <= 32) tgs256 else tgs, @divFloor(g.rows + 3, 4), 1 }
            else
                .{ tgs, @divFloor(g.n + 31, 32), 1 };
            const a_topk: c_int = if (g.tok_prep) g.topk + 65536 else g.topk;
            const b_tgs: [3]c_int = if (fast512)
                .{ @divExact(g.hidden, 512), @divFloor(g.rows + 1, 2), 1 }
            else
                .{ tgs256, @divFloor(g.rows + 3, 4), 1 };
            const b_topk: c_int = if (fast512) 65537 else 1;
            return .{
                .a = .{
                    .launch = .{ .tgs = a_tgs, .threads = threads, .ints = try intArgs(alloc, .{ .{ "IDIM", g.hidden }, .{ "TOPK", a_topk } }), .outs = try i8PairOuts(alloc, g.n, g.hidden) },
                    .body = rg_kernels.PREFILL_PAIR_PREP_I8_SOURCE,
                    .ins = &.{ "x", "suhg", "suhu", "slots", "order" },
                    .outs = &.{ "yg", "yg_s", "yu", "yu_s" },
                },
                .b = .{
                    .launch = .{ .tgs = b_tgs, .threads = threads, .ints = try intArgs(alloc, .{ .{ "IDIM", g.hidden }, .{ "TOPK", b_topk } }), .outs = try i8PairOuts(alloc, g.rows, g.hidden) },
                    .body = rg_kernels.SHARED_PREFILL_PREP_I8_SOURCE,
                    .ins = &.{ "x", "suhg", "suhu", "slots" },
                    .outs = &.{ "yg", "yg_s", "yu", "yu_s" },
                },
            };
        },
        .mid_i8 => {
            const tgs = @divExact(g.inter, 128);
            const enc = kernels.encodeClampLimit(g.limit);
            const a_enc: c_int = if (g.tok_prep) enc + 65536 else enc;
            return .{
                .a = .{
                    .launch = .{ .tgs = .{ tgs, @divFloor(g.n + 31, 32), 1 }, .threads = 128, .ints = try intArgs(alloc, .{ .{ "ODIM", g.inter }, .{ "CLAMP_LIMIT", a_enc } }), .outs = try i8MidOuts(alloc, g.n, g.inter) },
                    .body = rg_kernels.MID_PLANES_MULTI_I8_SOURCE,
                    .ins = &rg_kernels.MID_PLANES_INS,
                    .outs = &.{ "yd", "yd_s" },
                },
                .b = .{
                    .launch = .{ .tgs = .{ tgs, @divFloor(g.rows + 31, 32), 1 }, .threads = 128, .ints = try intArgs(alloc, .{ .{ "ODIM", g.inter }, .{ "CLAMP_LIMIT", enc } }), .outs = try i8MidOuts(alloc, g.rows, g.inter) },
                    .body = rg_kernels.SHARED_MID_MULTI_I8_SOURCE,
                    .ins = &.{ "ig", "iu", "svhg", "svhu", "suhd" },
                    .outs = &.{ "yd", "yd_s" },
                },
            };
        },
        .prep_shared_i8 => {
            const tgs = @divExact(g.hidden, 128);
            const tgs256 = if (@rem(g.hidden, 256) == 0) @divExact(g.hidden, 256) else tgs;
            const a_tgs: [3]c_int = if (g.tok_prep) .{ @divFloor(g.rows + 3, 4), tgs, 1 } else .{ tgs, @divFloor(g.n + 31, 32), 1 };
            const a_topk: c_int = if (g.tok_prep) g.topk + 65536 else g.topk;
            return .{
                .a = .{
                    .launch = .{ .tgs = a_tgs, .threads = 128, .ints = try intArgs(alloc, .{ .{ "IDIM", g.hidden }, .{ "TOPK", a_topk } }), .outs = try outs2(alloc, try halfOut(alloc, g.n, g.hidden), try halfOut(alloc, g.n, g.hidden)) },
                    .body = rg_kernels.PREFILL_PAIR_PREP_SOURCE,
                    .ins = &.{ "x", "suhg", "suhu", "slots", "order" },
                    .outs = &.{ "yg", "yu" },
                },
                .b = .{
                    .launch = .{ .tgs = .{ tgs256, @divFloor(g.rows + 3, 4), 1 }, .threads = 128, .ints = try intArgs(alloc, .{ .{ "IDIM", g.hidden }, .{ "TOPK", 1 } }), .outs = try i8PairOuts(alloc, g.rows, g.hidden) },
                    .body = rg_kernels.SHARED_PREFILL_PREP_I8_SOURCE,
                    .ins = &.{ "x", "suhg", "suhu", "slots" },
                    .outs = &.{ "yg", "yg_s", "yu", "yu_s" },
                },
            };
        },
        .mid_shared_i8 => {
            const tgs = @divExact(g.inter, 128);
            const enc = kernels.encodeClampLimit(g.limit);
            const a_enc: c_int = if (g.tok_prep) enc + 65536 else enc;
            return .{
                .a = .{
                    .launch = .{ .tgs = .{ tgs, @divFloor(g.n + 31, 32), 1 }, .threads = 128, .ints = try intArgs(alloc, .{ .{ "ODIM", g.inter }, .{ "CLAMP_LIMIT", a_enc } }), .outs = try outs1(alloc, try halfOut(alloc, g.n, g.inter)) },
                    .body = rg_kernels.MID_PLANES_MULTI_SOURCE,
                    .ins = &rg_kernels.MID_PLANES_INS,
                    .outs = &.{"yd"},
                },
                .b = .{
                    .launch = .{ .tgs = .{ tgs, @divFloor(g.rows + 31, 32), 1 }, .threads = 128, .ints = try intArgs(alloc, .{ .{ "ODIM", g.inter }, .{ "CLAMP_LIMIT", enc } }), .outs = try i8MidOuts(alloc, g.rows, g.inter) },
                    .body = rg_kernels.SHARED_MID_MULTI_I8_SOURCE,
                    .ins = &.{ "ig", "iu", "svhg", "svhu", "suhd" },
                    .outs = &.{ "yd", "yd_s" },
                },
            };
        },
    }
}

/// The two-part launch of `stage` over `g`; the config is the caller's to free.
fn addResidentArgs(cfg: mlx.mlx_fast_metal_kernel_config, stride: c_int, lo: c_int) !void {
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "OT_STRIDE", stride));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "OT_LO", lo));
}

fn prefillFused(stage: PrefillStage, g: PrefillGeo) !PrefillFused {
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const p = try prefillParts(alloc, stage, g);
    const resident = g.inter_stride != 0 and (stage == .mid or stage == .mid_i8 or stage == .mid_shared_i8);
    const slot = if (resident) &resident_mid_kernels[@backingInt(stage)] else &prefill_fused_kernels[@backingInt(stage)];
    const kernel = slot.* orelse blk: {
        const raw_full = try fuse.sourceRuntime(alloc, p.a, p.b);
        const full = if (stage == .prep_i8 or stage == .prep_shared_i8) try rg_kernels.wrapFzPrefillPrepI8Tg(alloc, raw_full) else raw_full;
        const src = if (resident) try rg_kernels.residentPrefillMid(alloc, full) else full;
        const head = try fuse.header(alloc, p.a, p.b);
        const name = try std.fmt.allocPrintSentinel(alloc, "sushi_trellis_fz_prefill_{s}{s}", .{ @tagName(stage), if (resident) "_resident" else "" }, 0);
        break :blk try kernels.getNamedKernel(slot, name.ptr, try fuse.insOfRuntime(alloc, p.a, p.b), try fuse.outsOf(alloc, p.a, p.b), src, head);
    };
    const cfg = try fuse.configRuntime(alloc, p.a.launch, p.b.launch, false);
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    if (resident) try addResidentArgs(cfg, g.inter_stride, g.inter_lo);
    return .{ .kernel = kernel, .cfg = cfg, .grid = fuse.horizontalGrid(p.a.launch, p.b.launch, false) };
}

fn applyPrefillFused(s: mlx.mlx_stream, f: PrefillFused, a: []const mlx.mlx_array, b: []const mlx.mlx_array, n_out: usize) !mlx.mlx_vector_array {
    defer _ = mlx.mlx_fast_metal_kernel_config_free(f.cfg);
    var all: [32]mlx.mlx_array = undefined;
    @memcpy(all[0..a.len], a);
    @memcpy(all[a.len..][0..b.len], b);
    return applyHorizontalOuts(s, f.kernel, all[0 .. a.len + b.len], f.cfg, &f.grid, n_out);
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
    const rate = try kernels.packedRate(mlx.getShape(p.trellis)[3]);
    kernels.setDecodeParams(dec.effectiveForRate(rate));
    defer kernels.setDecodeParams(back);
    if (p.columns) |tiles| {
        if (prepared == .i8) return kernels.innerDenseNaxI8View(s, prepared.i8, p.trellis, tiles);
        const win = kernels.gemmWindowRows();
        const tab = (try linear.gemmInputs(1, @intCast(rows), win)).tab;
        return switch (prepared) {
            .i8 => unreachable,
            .f16 => |a| if (linear.force_arm == null and trunk_gemm.decodedServes(true, rows, tiles.it * 16, tiles.ot * 16))
                trunk_gemm.innerDenseColumns(s, a, p.trellis, tiles.ot_lo, tiles.ot)
            else if (kernels.gemmNaxOn())
                kernels.residentGemmSorted(s, a, null, p.trellis, zeros, win, tab, .pack, tiles, null)
            else blk: {
                const sub = try linear.sliceTrellisView(s, p.trellis, tiles, .pack);
                defer _ = mlx.mlx_array_free(sub);
                break :blk kernels.innerGemmSortedTable(s, a, sub, zeros, win, true, tab);
            },
        };
    }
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
    const ot = if (se.bank.gate.columns) |col| col.ot else g[2];
    if (g[1] * 16 != rb.hidden or ot * 16 != rb.inter or u[1] != g[1] or u[2] != g[2] or d[1] * 16 != rb.inter or d[2] * 16 != rb.hidden) return false;
    return exl3.kFromPackedDim(@intCast(g[3])) != null and exl3.kFromPackedDim(@intCast(u[3])) != null and exl3.kFromPackedDim(@intCast(d[3])) != null;
}

/// `moePrefillClamped` over bf16 `x` with the shared expert `se` riding the routed chain's launches: f32 `[rows,
/// hidden]`, the bytes of the routed bf16 sum plus the bf16 shared expert added in f32, as the forward adds them. The
/// token prepare, the SwiGLU middle and the finish carry the shared expert's threadgroups; its three GEMMs stay launches
/// of their own. Null where the layer does not apply (nothing has run then); the active decode params are the routed
/// bank's on entry and on return.
pub fn moePrefillClampedSharedFused(s: mlx.mlx_stream, x: mlx.mlx_array, rb: *const Ragged, slots: mlx.mlx_array, scores: mlx.mlx_array, topk: c_int, limit: c_int, se: SharedExpert) anyerror!?mlx.mlx_array {
    return moePrefillSharedFusedEarly(s, x, rb, slots, scores, topk, limit, se, null);
}

/// `moePrefillClampedSharedFused`, keeping each pool's gate and up planes in `early` (null where the layer does not
/// apply, with `early` untouched).
pub fn moePrefillSharedFusedEarly(s: mlx.mlx_stream, x: mlx.mlx_array, rb: *const Ragged, slots: mlx.mlx_array, scores: mlx.mlx_array, topk: c_int, limit: c_int, se: SharedExpert, early: ?*EarlyPlanes) anyerror!?mlx.mlx_array {
    return moePrefillSharedFusedFromWith(s, x, .{ .filled = .{ .rb = rb, .early = early } }, slots, scores, topk, limit, se, false, .float32);
}

/// `moePrefillSharedFusedEarly` storing the final routed+shared sum directly as `out_dtype` (`.float32` or `.bfloat16`),
/// bit-exact with emitting `.float32` and casting to `out_dtype`.
pub fn moePrefillSharedFusedEarlyTo(s: mlx.mlx_stream, x: mlx.mlx_array, rb: *const Ragged, slots: mlx.mlx_array, scores: mlx.mlx_array, topk: c_int, limit: c_int, se: SharedExpert, early: ?*EarlyPlanes, out_dtype: mlx.mlx_dtype) anyerror!?mlx.mlx_array {
    const dt: mlx.mlx_dtype = if (out_dtype == .bfloat16) .bfloat16 else .float32;
    return moePrefillSharedFusedFromWith(s, x, .{ .filled = .{ .rb = rb, .early = early } }, slots, scores, topk, limit, se, false, dt);
}

/// `moePrefillSharedFusedEarlyTo` with the fill read group by group (`FillStages`), storing the final routed+shared
/// sum directly as `out_dtype` (`.float32` or `.bfloat16`).
pub fn moePrefillSharedFusedStagedTo(s: mlx.mlx_stream, x: mlx.mlx_array, slots: mlx.mlx_array, scores: mlx.mlx_array, topk: c_int, limit: c_int, se: SharedExpert, stages: FillStages, out_dtype: mlx.mlx_dtype) anyerror!?mlx.mlx_array {
    const dt: mlx.mlx_dtype = if (out_dtype == .bfloat16) .bfloat16 else .float32;
    return moePrefillSharedFusedFromWith(s, x, .{ .staged = stages }, slots, scores, topk, limit, se, false, dt);
}

fn moePrefillSharedFusedFromWith(s: mlx.mlx_stream, x: mlx.mlx_array, src: PlaneSource, slots: mlx.mlx_array, scores: mlx.mlx_array, topk: c_int, limit: c_int, se: SharedExpert, force_bf16: bool, out_dtype: mlx.mlx_dtype) !?mlx.mlx_array {
    if (mlx.mlx_array_dtype(x) != .bfloat16 or topk + 1 > kernels.REDUCE_MAX_TOPK or limit < -128 or limit > 128) return null;
    const rb = try src.bank();
    const single_plane_ok = src == .filled and src.filled.early == null and kernels.prefillFastOn() and mlx.engine.isEnabled() and mlx.engine.isStream(s);
    if (@rem(rb.hidden, 128) != 0 or @rem(rb.inter, 128) != 0 or !sharedServed(se, rb) or (!single_plane_ok and rb.count > DIRECT_PLANES)) return null;
    try se.dec.requireTable();
    const routed_dec = kernels.activeDecode();
    const rows = mlx.getShape(x)[0];
    const n = rows * topk;
    const policy_experts = rb.policyExperts();
    const test_i8_pin = build_options.test_seams and (bn128.moe_i8_bn128_force != null or kernels.int8PrefillForcePtr().* != null or kernels.int8MoeForcePtr().* != null or int8_bn64_force != null);
    const nax = kernels.gemmNaxOn();
    const use_m16_f16 = !test_i8_pin and nax and policy.preferM16F16Kpar(device.current().class, routed_dec.codebook == .pair1, rb.tile_major, rows, policy_experts, topk, kernels.m16F16KparForce());
    const shared_i8 = !force_bf16 and sharedInt8Serves(se, rb);
    const routed_i8 = !force_bf16 and !use_m16_f16 and rateGroupsInt8Serves(rb, routed_dec) and shared_i8 and
        policy.routedInt8PrefillOn(device.current().class, rb.tile_major, rows, policy_experts, topk, kernels.int8MoeOverride());
    logEngaged(.prefill, rb, 0, 0);
    const win = prefillWindowRows(n, policy_experts, nax, routed_i8);
    var sw = try sortAndWindows(s, rb, slots, n, win);
    sw.w.non_nax = !nax;
    sw.w.f16_kpar = !routed_i8 and use_m16_f16;
    sw.w.sparse_verify = routed_i8 and bn128.preferFor(rows, policy_experts, topk, if (rb.tile_major) .tile_major else .pack);
    sw.w.moe_i8_schedule = if (routed_i8) (if (sw.w.sparse_verify) .bm16_bn128 else policy.moeI8ScheduleFor(rows, policy_experts, topk, rb.tile_major, device.current().class)) else null;
    defer sw.deinit();
    const zeros = try zerosU32(s, rows);
    defer _ = mlx.mlx_array_free(zeros);
    const tok_prep = kernels.prefillFastOn() and rows >= 32 and mlx.mlx_array_dtype(slots) == .uint32;
    const geo: PrefillGeo = .{ .inter_stride = rb.inter_stride, .inter_lo = rb.inter_lo orelse 0, .hidden = rb.hidden, .inter = rb.inter, .n = n, .rows = rows, .topk = topk, .limit = limit, .tok_prep = tok_prep };

    const prep_stage: PrefillStage = if (routed_i8) .prep_i8 else if (shared_i8) .prep_shared_i8 else .prep;
    const prep_outs: usize = if (routed_i8) 8 else if (shared_i8) 6 else 4;
    var inv_i32: ?mlx.mlx_array = null;
    defer if (inv_i32) |a| {
        _ = mlx.mlx_array_free(a);
    };
    if (tok_prep) {
        var v = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(v);
        try mlx.check(mlx.mlx_view(&v, sw.w.inverse, .int32, s));
        inv_i32 = v;
    }
    const prep_slots = if (tok_prep) slots else sw.sorted;
    const prep_order = if (tok_prep) inv_i32.? else sw.order_i;
    var prep_ov: ?mlx.mlx_vector_array = try applyPrefillFused(s, try prefillFused(prep_stage, geo), &.{ x, rb.suh[0], rb.suh[1], prep_slots, prep_order }, &.{ x, se.bank.gate.suh, se.bank.up.suh, zeros }, prep_outs);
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

    var segs: WindowSlices = .{};
    defer segs.deinit();
    var planes = try src.gateUp(s, rb, &prep_g, &prep_u, &sw.w, &segs, win);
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
    var dp = try gemmPlanes(s, mid.?, rb, 2, &sw.w, &segs, win, null);
    mid.?.deinit();
    mid = null;
    defer dp.deinit();
    const out = try prefillReduceTo(s, dp.bound(), sw.w.inverse, rb, slots, scores, sd, se, rows, topk, out_dtype);
    return out;
}

pub fn prefillReduce(s: mlx.mlx_stream, down: [DIRECT_PLANES]mlx.mlx_array, inverse: mlx.mlx_array, rb: *const Ragged, slots: mlx.mlx_array, scores: mlx.mlx_array, sdown: mlx.mlx_array, se: SharedExpert, rows: c_int, topk: c_int) !mlx.mlx_array {
    return prefillReduceTo(s, down, inverse, rb, slots, scores, sdown, se, rows, topk, .float32);
}

pub fn prefillReduceTo(s: mlx.mlx_stream, down: [DIRECT_PLANES]mlx.mlx_array, inverse: mlx.mlx_array, rb: *const Ragged, slots: mlx.mlx_array, scores: mlx.mlx_array, sdown: mlx.mlx_array, se: SharedExpert, rows: c_int, topk: c_int, out_dtype: mlx.mlx_dtype) !mlx.mlx_array {
    const dt: mlx.mlx_dtype = if (out_dtype == .bfloat16) .bfloat16 else .float32;
    const fast = kernels.prefillFastOn() and rows >= 32;
    if (!fast and (topk < 1 or topk > kernels.REDUCE_MAX_TOPK - 1)) return error.BadTrellisShape;
    const eff_hidden: c_int = if (fast) rb.hidden + 65536 else rb.hidden;
    const key: ReduceKey = .{ .hidden = eff_hidden, .rows = rows, .topk = topk, .out_dtype = dt };
    const cfg = prefill_reduce_cfgs.get(key) orelse blk: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ rows, rb.hidden }, 2, dt));
        if (fast) {
            const bx = if (@rem(rb.hidden, 256) == 0 and topk <= 32) @divExact(rb.hidden, 256) else @divExact(rb.hidden, 128);
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, 128 * bx, @divFloor(rows + 3, 4), 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 128, 1, 1));
        } else {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, 32 * (topk + 1) * @divExact(rb.hidden, 128), rows, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 32 * (topk + 1), 1, 1));
        }
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", .bfloat16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "ST", .bfloat16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "OutT", dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "ODIM", eff_hidden));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TOPK", topk));
        prefill_reduce_cfgs.put(key, c);
        break :blk c;
    };
    const kernel = try kernels.getNamedKernel(&prefill_reduce_kernel, "sushi_trellis_prefill_reduce_fused_shared_planes", &rg_kernels.REDUCE_PLANES_INS, &.{"y"}, rg_kernels.PREFILL_REDUCE_PLANES_SOURCE, "");
    const ov = try kernels.applyOuts(s, kernel, &(down ++ [_]mlx.mlx_array{ rb.svh[2], slots, scores, sdown, se.bank.down.svh, try unitScore(s), inverse, rb.meta }), cfg, 1);
    defer _ = mlx.mlx_vector_array_free(ov);
    return getOut(ov, 0);
}

/// Where a wide chunk's experts are read from the SSD while its chain is built: `scales` reads every miss's scales and
/// answers the chunk's bank, built once they have landed (asking again answers the same bank), then `group` for each
/// rate group in turn, before the chain binds that group's trellis. A group's GEMMs are handed to the GPU as soon as it
/// has landed, so the GPU runs one group while the host reads the next.
pub const FillStages = struct {
    ctx: *anyopaque,
    scales: *const fn (ctx: *anyopaque, out: **const Ragged) callconv(.c) CabiResult,
    group: *const fn (ctx: *anyopaque, group: usize) callconv(.c) CabiResult,
};

comptime {
    if (@hasDecl(host, "unit_call")) {
        host.unit_call.err_name.assertNoRawErrors(SharedLora);
        host.unit_call.err_name.assertNoRawErrors(FillStages);
    }
}

/// The gate and up planes of every pool, rate group by rate group: group `g` is read (`stages.group`), its pools'
/// planes encoded, and the pass handed to the GPU. The planes are indexed by pool, as `gemmPlanes` returns them.
fn gateUpStaged(s: mlx.mlx_stream, xg: PrepAct, xu: PrepAct, rb: *const Ragged, w: *const GroupWindows, segs: ?*WindowSlices, win: c_int, stages: FillStages) !GateUp {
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
        try stages.group(stages.ctx, group).unwrap();
        var pick: [2 * max_groups]mlx.mlx_array = undefined;
        var n: usize = 0;
        for (0..rb.count) |p| {
            if (rb.origin[p] != group) continue;
            gate.arr[p] = try gemmPlaneOf(s, xg, rb, 0, p, w, segs, win);
            errdefer if (!made[p]) {
                _ = mlx.mlx_array_free(gate.arr[p]);
            };
            up.arr[p] = try gemmPlaneOf(s, xu, rb, 1, p, w, segs, win);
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
    const mag: f32 = @floatFromInt(@abs(limit));
    const lim = try host_side.made(mlx.mlx_array_new_float(mag));
    defer _ = mlx.mlx_array_free(lim);
    const neg = try host_side.made(mlx.mlx_array_new_float(-mag));
    defer _ = mlx.mlx_array_free(neg);
    var gc = gf;
    var uc = uf;
    var own: [4]mlx.mlx_array = .{ .{ .ctx = null }, .{ .ctx = null }, .{ .ctx = null }, .{ .ctx = null } };
    defer for (own) |a| {
        if (a.ctx != null) _ = mlx.mlx_array_free(a);
    };
    if (limit > 0) {
        own[0] = try mlxOp2(s, mlx.mlx_minimum, gf, lim);
        gc = own[0];
        own[1] = try mlxOp2(s, mlx.mlx_maximum, uf, neg);
        own[2] = try mlxOp2(s, mlx.mlx_minimum, own[1], lim);
        uc = own[2];
    } else if (limit < 0) {
        own[1] = try mlxOp2(s, mlx.mlx_maximum, uf, neg);
        own[2] = try mlxOp2(s, mlx.mlx_minimum, own[1], lim);
        uc = own[2];
    }
    var sig = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sig);
    try mlx.check(mlx.mlx_sigmoid(&sig, gc, s));
    const silu_raw = try mlxOp2(s, mlx.mlx_multiply, gc, sig);
    defer _ = mlx.mlx_array_free(silu_raw);
    const silu = if (limit < 0) blk: {
        own[3] = try mlxOp2(s, mlx.mlx_minimum, silu_raw, lim);
        break :blk own[3];
    } else silu_raw;
    const h = try mlxOp2(s, mlx.mlx_multiply, silu, uc);
    defer _ = mlx.mlx_array_free(h);
    const act = try cast(s, h, .bfloat16);
    defer _ = mlx.mlx_array_free(act);
    return linear.linear(s, act, se.bank.down, se.dec);
}

/// `moePrefillClamped` plus `sharedPrefillSeparate` added in f32: the forward's own two-step sum, the fold's oracle.
pub fn moePrefillClampedSharedSeparate(s: mlx.mlx_stream, x: mlx.mlx_array, rb: *const Ragged, slots: mlx.mlx_array, scores: mlx.mlx_array, topk: c_int, limit: c_int, se: SharedExpert) anyerror!mlx.mlx_array {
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

pub fn reshaped(s: mlx.mlx_stream, a: mlx.mlx_array, shape: []const c_int) anyerror!mlx.mlx_array {
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_reshape(&out, a, shape.ptr, shape.len, s));
    return out;
}

pub fn cast(s: mlx.mlx_stream, a: mlx.mlx_array, dtype: mlx.mlx_dtype) !mlx.mlx_array {
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_astype(&out, a, dtype, s));
    return out;
}

test "exl3 rate groups: singlePlaneGroupOrder orders descending by experts*rate and ties stably" {
    const t = std.testing;
    var rb: Ragged = .{ .count = 3 };
    rb.experts_of[0] = 64;
    rb.experts_of[1] = 256;
    rb.experts_of[2] = 192;
    rb.rates[0] = .{ 40, 40, 40 };
    rb.rates[1] = .{ 36, 36, 36 };
    rb.rates[2] = .{ 32, 32, 32 };
    var buf: [max_groups]u8 = undefined;
    try t.expectEqualSlices(u8, &.{ 1, 2, 0 }, singlePlaneGroupOrder(&rb, 0, &buf));
    // Equal work preserves index order stably.
    rb.experts_of[0] = 100;
    rb.experts_of[1] = 100;
    rb.experts_of[2] = 100;
    rb.rates[0] = .{ 32, 32, 32 };
    rb.rates[1] = .{ 32, 32, 32 };
    rb.rates[2] = .{ 32, 32, 32 };
    try t.expectEqualSlices(u8, &.{ 0, 1, 2 }, singlePlaneGroupOrder(&rb, 0, &buf));
    // Same expert count breaks by rate on projection `pi`.
    rb.rates[0] = .{ 32, 32, 32 };
    rb.rates[1] = .{ 36, 32, 40 };
    rb.rates[2] = .{ 32, 40, 40 };
    try t.expectEqualSlices(u8, &.{ 1, 0, 2 }, singlePlaneGroupOrder(&rb, 0, &buf));
    try t.expectEqualSlices(u8, &.{ 2, 0, 1 }, singlePlaneGroupOrder(&rb, 1, &buf));
    try t.expectEqualSlices(u8, &.{ 1, 2, 0 }, singlePlaneGroupOrder(&rb, 2, &buf));
}

test "exl3 rate groups: prefillReduceTo rejects out-of-range topk on non-fast path" {
    const expectError = sources.test_expect.expectError;
    const rb: Ragged = .{ .hidden = 128 };
    const nil: mlx.mlx_array = .{ .ctx = null };
    const downs: [DIRECT_PLANES]mlx.mlx_array = @splat(nil);
    const se: SharedExpert = .{ .bank = .{
        .gate = .{ .trellis = nil, .suh = nil, .svh = nil },
        .up = .{ .trellis = nil, .suh = nil, .svh = nil },
        .down = .{ .trellis = nil, .suh = nil, .svh = nil },
    }, .dec = .mul1 };
    const s = mlx.mlx_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    try expectError(error.BadTrellisShape, prefillReduceTo(s, downs, nil, &rb, nil, nil, nil, se, 1, 0, .float32));
    try expectError(error.BadTrellisShape, prefillReduceTo(s, downs, nil, &rb, nil, nil, nil, se, 1, kernels.REDUCE_MAX_TOPK, .float32));
}

test "exl3 rate groups: sparse routed windows use slot density only off NAX" {
    const t = std.testing;
    try t.expectEqual(16, routedWindowRows(2336, 512, false));
    try t.expectEqual(16, routedWindowRows(8192, 512, false));
    try t.expectEqual(32, routedWindowRows(8193, 512, false));
    try t.expectEqual(64, prefillWindowRows(2336, 512, true, true));
    try t.expectEqual(32, routedWindowRows(2336, 512, true));
}

test "exl3 rate groups: packed window bound covers skew and short groups" {
    const t = std.testing;
    try t.expectEqual(1, packedWindowBound(8, 0, 16));
    try t.expectEqual(1, packedWindowBound(0, 8, 16));
    try t.expectEqual(1, packedWindowBound(8, 8, 0));
    try t.expectEqual(32, packedWindowBound(32, 512, 16));
    try t.expectEqual(626, packedWindowBound(2336, 512, 16));
    try t.expectEqual(2, packedWindowBound(17, 1, 16));
    try t.expectEqual(3, packedWindowBound(18, 2, 16));
}

test "exl3 rate groups: Ragged.parseInitBanks accepts 5-D pair_major banks and rejects mixed or malformed shapes" {
    const t = std.testing;
    const alloc = t.allocator;
    const expectError = sources.test_expect.expectError;

    const mk = struct {
        fn make(a: std.mem.Allocator, shape: []const c_int) !mlx.mlx_array {
            var elems: usize = 1;
            for (shape) |d| elems *= @intCast(d);
            const buf = try a.alloc(u16, elems);
            defer a.free(buf);
            @memset(buf, 0);
            return mlx.mlx_array_new_data(buf.ptr, shape.ptr, @intCast(shape.len), .uint16);
        }
    }.make;

    // 2-group 5-D pair_major banks: hidden=256 (IT=16), inter=128 (OT=8 -> OT/2=4; down: IT=8, OT=16 -> OT/2=8).
    const g0_g = try mk(alloc, &.{ 1, 4, 16, 2, 32 });
    defer _ = mlx.mlx_array_free(g0_g);
    const g0_u = try mk(alloc, &.{ 1, 4, 16, 2, 48 });
    defer _ = mlx.mlx_array_free(g0_u);
    const g0_d = try mk(alloc, &.{ 1, 8, 8, 2, 64 });
    defer _ = mlx.mlx_array_free(g0_d);
    const g1_g = try mk(alloc, &.{ 2, 4, 16, 2, 48 });
    defer _ = mlx.mlx_array_free(g1_g);
    const g1_u = try mk(alloc, &.{ 2, 4, 16, 2, 64 });
    defer _ = mlx.mlx_array_free(g1_u);
    const g1_d = try mk(alloc, &.{ 2, 8, 8, 2, 32 });
    defer _ = mlx.mlx_array_free(g1_d);

    const nil: mlx.mlx_array = .{ .ctx = null };
    const b0: root.Bank = .{
        .gate = .{ .trellis = g0_g, .suh = nil, .svh = nil },
        .up = .{ .trellis = g0_u, .suh = nil, .svh = nil },
        .down = .{ .trellis = g0_d, .suh = nil, .svh = nil },
    };
    const b1: root.Bank = .{
        .gate = .{ .trellis = g1_g, .suh = nil, .svh = nil },
        .up = .{ .trellis = g1_u, .suh = nil, .svh = nil },
        .down = .{ .trellis = g1_d, .suh = nil, .svh = nil },
    };

    const parsed = try Ragged.parseInitBanks(&.{ b0, b1 });
    try t.expectEqual(exl3.TileOrder.pair_major, parsed.order);
    try t.expectEqual(@as(c_int, 256), parsed.hidden);
    try t.expectEqual(@as(c_int, 128), parsed.inter);
    try t.expectEqual(@as(usize, 2), parsed.count);
    try t.expectEqual(@as(u32, 3), parsed.experts);
    try t.expectEqual(@as(u32, 0), parsed.base[0]);
    try t.expectEqual(@as(u32, 1), parsed.base[1]);
    try t.expectEqual(@as(u32, 1), parsed.experts_of[0]);
    try t.expectEqual(@as(u32, 2), parsed.experts_of[1]);
    try t.expectEqual([3]u32{ 32, 48, 64 }, parsed.rates[0]);
    try t.expectEqual([3]u32{ 48, 64, 32 }, parsed.rates[1]);

    // Rejects mixed 5-D / 4-D, wrong pair axis (!= 2), and mismatched down dims.
    const pack_g = try mk(alloc, &.{ 1, 16, 8, 32 });
    defer _ = mlx.mlx_array_free(pack_g);
    const bad_axis = try mk(alloc, &.{ 1, 2, 16, 4, 32 });
    defer _ = mlx.mlx_array_free(bad_axis);
    const b_pack: root.Bank = .{
        .gate = .{ .trellis = pack_g, .suh = nil, .svh = nil },
        .up = .{ .trellis = pack_g, .suh = nil, .svh = nil },
        .down = .{ .trellis = pack_g, .suh = nil, .svh = nil },
    };
    const b_bad: root.Bank = .{
        .gate = .{ .trellis = bad_axis, .suh = nil, .svh = nil },
        .up = .{ .trellis = g0_u, .suh = nil, .svh = nil },
        .down = .{ .trellis = g0_d, .suh = nil, .svh = nil },
    };
    try expectError(error.BadTrellisShape, Ragged.parseInitBanks(&.{ b0, b_pack }));
    try expectError(error.BadTrellisShape, Ragged.parseInitBanks(&.{b_bad}));
}

test "rate_groups: branded U16Elems and U32Words enforce explicit unit conversion in shiftExpertMeta and align_words" {
    const t = std.testing;
    const expectError = sources.test_expect.expectError;

    // Distinct zero-cost branded types (u64 representation).
    comptime {
        std.debug.assert(U16Elems != U32Words);
        std.debug.assert(@sizeOf(U16Elems) == @sizeOf(u64));
        std.debug.assert(@sizeOf(U32Words) == @sizeOf(u64));
    }

    try t.expectEqual(U32Words.of(128), try toU32Words(U16Elems.of(256)));
    try expectError(error.BadTrellisShape, toU32Words(U16Elems.of(255)));

    try t.expectEqual(U32Words.of(1), try U16Elems.of(1).toAlignU32Words());
    try t.expectEqual(U32Words.of(128), try U16Elems.of(256).toAlignU32Words());
    try expectError(error.TrellisGroupMissing, U16Elems.of(0).toAlignU32Words());
    try expectError(error.TrellisGroupMissing, U16Elems.of(3).toAlignU32Words());

    // shiftExpertMeta converts tile * rate (U16Elems) -> U32Words cleanly and rejects bad rates/overflows.
    var pm = [_]u32{ 32, 48, 64, 0, 100, 200, 300, 0 };
    try shiftExpertMeta(&pm, true, 16, 8);
    try t.expectEqualSlices(u32, &.{ 32, 48, 64, 0, 2148, 3272, 300, 0 }, &pm);

    var bad_rate = [_]u32{ 33, 48, 64, 0, 100, 200, 300, 0 };
    try expectError(error.BadTrellisShape, shiftExpertMeta(&bad_rate, true, 16, 8));

    var overflow_meta = [_]u32{ 64, 48, 64, 0, std.math.maxInt(u32), 200, 300, 0 };
    try expectError(error.ResidentBytesOverflow, shiftExpertMeta(&overflow_meta, true, 16, 8));
}
