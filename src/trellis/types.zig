//! Pure, impl-free shared types, POD descriptors, and remote method facades for `sushi_trellis`.
//!
//! Imports ONLY `std`, `tensor_host`, `sushi_trellis_sources`, and `layout.zig` —
//! NEVER `rate_groups.zig`, `expert_trellis_kernels.zig`, `linear.zig`, `project_rows*.zig`,
//! `trunk*.zig`, `stq_*.zig`, `fold_*.zig`, `root.zig`, or `exports.zig`.
//!
//! Keeps `sigs.zig` and `call.zig` strictly acyclic and prevents caller units (`dsv41.o`,
//! `qwen4.o`, `host.o`, `engine.o`, `bento*.o`, etc.) from compiling or cache-watching any
//! heavy Trellis runtime implementation under `-Dunits=true`.
const std = @import("std");
const build_options = @import("build_options");
const host = @import("tensor_host");
const mlx = host.tensor;
const host_side = @import("host_side.zig");
const sources = @import("sushi_trellis_sources");
const format = sources.format;
const policy = sources.policy;
const codebook_tables = sources.codebook_tables;
const layout = @import("layout.zig");

const Arr = mlx.mlx_array;
const Stream = mlx.mlx_stream;
pub const max_groups = layout.max_groups;

// ── Shared constants ─────────────────────────────────────────────────────────────────────────────

pub const META_WORDS: usize = 8;
pub const DIRECT_PLANES: usize = sources.rate_groups_kernels.DIRECT_PLANES;
pub const PREFILL_MAX_EXPERTS: u32 = 512;
pub const SHARED_MAX: usize = 4;
pub const DECODED_MIN_ROWS: c_int = 1024;
pub const DECODED_MAX_WEIGHTS: usize = 1 << 25;
pub const DECODED_SCRATCH_BYTES: u64 = 2 * DECODED_MAX_WEIGHTS * 2;
pub const STQ_DECODED_MAX_WEIGHTS: usize = 1 << 26;
pub const SHARED_ROWS_MAX: usize = @intCast(policy.PROJECT_ROWS_MAX);
pub const DECODE_GROUP_MAX_SLOTS: c_int = policy.DECODE_GROUP_MAX_SLOTS;
pub const GROUP_BUCKETS = policy.GROUP_BUCKETS;
pub const DECODE_ROWS_MAX: usize = policy.DECODE_ROWS_MAX;
pub const GEMM_WINDOW_ROWS: c_int = 32;
pub const GEMM_I8_WINDOW_MAX_ROWS: c_int = 64;
pub const DENSE_I8_FAST_MIN_ROWS: c_int = 32;
pub const REDUCE_MAX_TOPK: c_int = policy.REDUCE_MAX_TOPK;
pub const SERVED_W12_BANKS = [4]f32{ 0.0126, 1.03, 0.0083, 1.009 };
pub const SPEC1_W15 = format.Decode.tabled(.spec1, .w15);
pub const STD1_W15 = format.Decode.tabled(.std1, .w15);
pub const GROUP_ARMS = [_][]const u8{ "fused", "prep", "pairs", "sized" };
pub const STQ_EMBED_GROUP_BLOCKS: usize = 32;
pub const NAX_WIDE_CHUNK: c_int = sources.NAX_WIDE_CHUNK;
pub const ROW32_I8_MAX: c_int = 32;

// ── Layout verification helpers (mirrors `engram_store_types.zig`) ───────────────────────────────

fn sentinelsMatch(comptime Child: type, comptime a_ptr: ?*const anyopaque, comptime b_ptr: ?*const anyopaque) bool {
    if (a_ptr == null and b_ptr == null) return true;
    if (a_ptr == null or b_ptr == null) return false;
    const a_val: Child = @as(*const Child, @ptrCast(@alignCast(a_ptr.?))).*;
    const b_val: Child = @as(*const Child, @ptrCast(@alignCast(b_ptr.?))).*;
    return std.meta.eql(a_val, b_val);
}

/// Comptime structural ABI compatibility predicate for mirrored Trellis cross-unit types.
/// Enforces identical type kind, size, alignment, pointer/array sentinels, struct layout/tuple
/// flags, field names/offsets/alignments/comptime flags, and function signatures.
pub fn isCompatibleType(comptime A: type, comptime B: type) bool {
    if (A == B) return true;
    const ta = @typeInfo(A);
    const tb = @typeInfo(B);
    if (@backingInt(ta) != @backingInt(tb)) return false;
    if (ta == .@"fn") {
        const af = ta.@"fn";
        const bf = tb.@"fn";
        if (!std.meta.eql(af.attrs, bf.attrs) or af.param_types.len != bf.param_types.len) return false;
        inline for (af.param_types, bf.param_types) |pa, pb| {
            if ((pa == null) != (pb == null)) return false;
            if (pa != null and !isCompatibleType(pa.?, pb.?)) return false;
        }
        if ((af.return_type == null) != (bf.return_type == null)) return false;
        return af.return_type == null or isCompatibleType(af.return_type.?, bf.return_type.?);
    }
    if (@sizeOf(A) != @sizeOf(B) or @alignOf(A) != @alignOf(B)) return false;
    return switch (ta) {
        .@"struct" => hasIdenticalLayout(A, B),
        .array => |aa| blk: {
            const ba = tb.array;
            if (aa.len != ba.len) break :blk false;
            if (!isCompatibleType(aa.child, ba.child)) break :blk false;
            if ((aa.sentinel_ptr == null) != (ba.sentinel_ptr == null)) break :blk false;
            if (aa.sentinel_ptr != null and aa.child != ba.child) break :blk false;
            break :blk sentinelsMatch(aa.child, aa.sentinel_ptr, ba.sentinel_ptr);
        },
        .optional => |ao| isCompatibleType(ao.child, tb.optional.child),
        .pointer => |ap| blk: {
            const bp = tb.pointer;
            if (ap.size != bp.size or !std.meta.eql(ap.attrs, bp.attrs)) break :blk false;
            if (!isCompatibleType(ap.child, bp.child)) break :blk false;
            if ((ap.sentinel_ptr == null) != (bp.sentinel_ptr == null)) break :blk false;
            if (ap.sentinel_ptr != null and ap.child != bp.child) break :blk false;
            break :blk sentinelsMatch(ap.child, ap.sentinel_ptr, bp.sentinel_ptr);
        },
        else => false,
    };
}

pub fn hasIdenticalLayout(comptime A: type, comptime B: type) bool {
    if (@typeInfo(A) != .@"struct" or @typeInfo(B) != .@"struct") return false;
    if (@sizeOf(A) != @sizeOf(B) or @alignOf(A) != @alignOf(B)) return false;
    const ai = @typeInfo(A).@"struct";
    const bi = @typeInfo(B).@"struct";
    if (ai.layout != bi.layout or ai.is_tuple != bi.is_tuple) return false;
    if (ai.layout == .@"packed" and (@bitSizeOf(A) != @bitSizeOf(B) or ai.backing_integer != bi.backing_integer)) return false;
    if (ai.field_names.len != bi.field_names.len) return false;
    inline for (ai.field_names, ai.field_types, ai.field_attrs, bi.field_names, bi.field_types, bi.field_attrs) |a_name, a_type, a_attr, b_name, b_type, b_attr| {
        if (!std.mem.eql(u8, a_name, b_name)) return false;
        if (a_attr.@"comptime" != b_attr.@"comptime") return false;
        if (!a_attr.@"comptime") {
            const a_align = a_attr.@"align" orelse @alignOf(a_type);
            const b_align = b_attr.@"align" orelse @alignOf(b_type);
            if (a_align != b_align) return false;
            if (ai.layout == .@"packed") {
                if (@bitSizeOf(a_type) != @bitSizeOf(b_type)) return false;
                if (@bitOffsetOf(A, a_name) != @bitOffsetOf(B, b_name)) return false;
            } else {
                if (@sizeOf(a_type) != @sizeOf(b_type) or @alignOf(a_type) != @alignOf(b_type)) return false;
                if (@offsetOf(A, a_name) != @offsetOf(B, b_name)) return false;
            }
        }
        if (!isCompatibleType(a_type, b_type)) return false;
    }
    return true;
}

pub fn assertCompatibleType(comptime A: type, comptime B: type) void {
    if (!isCompatibleType(A, B)) {
        @compileError("trellis ABI incompatible types: " ++ @typeName(A) ++ " vs " ++ @typeName(B));
    }
}

pub fn assertIdenticalLayout(comptime A: type, comptime B: type) void {
    if (!hasIdenticalLayout(A, B)) {
        @compileError("trellis ABI layout mismatch: " ++ @typeName(A) ++ " vs " ++ @typeName(B));
    }
}

pub inline fn bitReinterpret(comptime Dst: type, src: anytype) Dst {
    comptime assertIdenticalLayout(Dst, @TypeOf(src));
    var out: Dst = undefined;
    @memcpy(std.mem.asBytes(&out), std.mem.asBytes(&src));
    return out;
}

/// Method signatures for mirrored remote structs; `sigs.Sigs` aliases these entries directly so
/// `unit_call.verifySigs` in `exports.zig` comptime-checks every remote method call against `trellis.o`.
pub const method_sigs = struct {
    pub const kernels_oneRowCoopServes = fn (c_int, c_int) bool;
    pub const linear_GemmScope_begin = fn () error{GemmScopeOpen}!GemmScope;
    pub const linear_GemmScope_end = fn (GemmScope) void;
    pub const linear_GemmScope_resumeScope = fn (GemmScopeSaved) void;
    pub const linear_GemmScope_suspendScope = fn () GemmScopeSaved;
    pub const linear_Geo_get = fn (Arr, ?[3]c_int, Mode) anyerror!*const Geo;
    pub const linear_Geo_init = fn (Arr, ?[3]c_int, Mode) anyerror!Geo;
    pub const linear_decodeDense = fn (std.mem.Allocator, []const u16, []const u16, []const u16, usize, usize, u32, format.Decode, []f32) anyerror!void;
    pub const rate_groups_EarlyPlanes_deinit = fn (*EarlyPlanes) void;
    pub const rate_groups_EarlyPlanes_start = fn (*const EarlyPlanes, *const Ragged, usize) anyerror!void;
    pub const rate_groups_Ragged_deinit = fn (*Ragged) void;
    pub const rate_groups_Ragged_handOff = fn (*const Ragged, std.mem.Allocator, *std.ArrayList(Arr)) anyerror!void;
    pub const rate_groups_Ragged_init = fn (Stream, []const Bank) anyerror!Ragged;
    pub const rate_groups_Ragged_initPools = fn (Stream, u32, u32, []const Pool, [3]Arr, [3]Arr, [3]Arr) anyerror!Ragged;
    pub const rate_groups_Ragged_initPoolsAligned = fn (Stream, u32, u32, []const Pool, u64, [3]Arr, [3]Arr, [3]Arr) anyerror!Ragged;
    pub const rate_groups_Ragged_initSplit = fn (Stream, *const Ragged, *const Ragged, []const u32) anyerror!Ragged;
    pub const rate_groups_Ragged_shardMeta = fn (*const Ragged, Stream, u32) anyerror!Arr;
    pub const stq_embed_Gather_rowFromId = fn (StqGather, Stream, Arr) anyerror!Arr;
    pub const stq_embed_Gather_rows = fn (StqGather, std.mem.Allocator, Stream, []const u32) anyerror!Arr;
};

inline fn remoteCall(comptime name: []const u8, args: std.meta.ArgsTuple(@field(method_sigs, name))) @typeInfo(@field(method_sigs, name)).@"fn".return_type.? {
    comptime std.debug.assert(host.unit_split.call_trellis_extern);
    return host.unit_call.callTyped("sushi_trellis_" ++ name, @field(method_sigs, name), args);
}

// ── Core root/format descriptors ─────────────────────────────────────────────────────────────────

pub const Spec = @import("sushi_trellis_spec").Spec;
pub const TileOrder = enum { pack, tile_major };

pub const TileView = struct {
    it_lo: c_int = 0,
    ot_lo: c_int = 0,
    it: c_int,
    ot: c_int,

    pub fn fits(self: TileView, it: c_int, ot: c_int) bool {
        return self.it > 0 and self.ot > 0 and @rem(self.it, 8) == 0 and @rem(self.ot, 8) == 0 and
            self.it <= it and self.ot <= ot and self.it_lo >= 0 and self.ot_lo >= 0 and
            @rem(self.it_lo, 8) == 0 and @rem(self.ot_lo, 8) == 0 and self.it_lo <= it - self.it and self.ot_lo <= ot - self.ot;
    }
};

/// One projection's bank, expert e on axis 0: `trellis` U16 [E, in/16, out/16, n],
/// `suh` F16 [E, in], `svh` F16 [E, out].
pub const Proj = struct {
    trellis: Arr,
    suh: Arr,
    svh: Arr,
    /// The full trellis stays resident. The output scale handle covers just these columns.
    columns: ?TileView = null,
};

pub const Bank = struct { gate: Proj, up: Proj, down: Proj };

/// SwiGLU clamp placement: pre-SiLU (`silu(min(g, L)) * clamp(u, -L, L)`) or post-SiLU
/// (`min(silu(g), L) * clamp(u, -L, L)`).
pub const ClampMode = enum { pre_silu, post_silu };

/// Encodes `(mode, limit)` as the signed `CLAMP_LIMIT` kernel argument: `> 0` pre-SiLU,
/// `< 0` post-SiLU (magnitude `-limit`), `0` unclamped.
pub fn signedClampLimit(mode: ClampMode, limit: c_int) !c_int {
    if (limit <= 0 or limit > 128) return error.InvalidTrellisClamp;
    return switch (mode) {
        .pre_silu => limit,
        .post_silu => -limit,
    };
}

pub fn validateClampedProjection(p: Proj, experts: c_int, input: c_int, output: c_int) !void {
    const sh = mlx.getShape(p.trellis);
    if (input <= 0 or output <= 0 or @mod(input, 128) != 0 or @mod(output, 128) != 0 or
        sh.len != 4 or sh[0] != experts or sh[1] != @divExact(input, 16) or sh[2] != @divExact(output, 16) or sh[3] < 0 or
        format.kFromPackedDim(@intCast(sh[3])) == null or
        !std.mem.eql(c_int, &.{ experts, input }, mlx.getShape(p.suh)) or
        !std.mem.eql(c_int, &.{ experts, output }, mlx.getShape(p.svh))) return error.BadTrellisShape;
    if (mlx.mlx_array_dtype(p.trellis) != .uint16 or mlx.mlx_array_dtype(p.suh) != .float16 or mlx.mlx_array_dtype(p.svh) != .float16) return error.BadTrellisDtype;
}

pub fn rateFromConfigK(k_v: std.json.Value) ?format.Rate {
    const scaled: f64 = switch (k_v) {
        .integer => |i| @as(f64, @floatFromInt(i)) * 16.0,
        .float => |f| f * 16.0,
        else => return null,
    };
    const rounded = @round(scaled);
    if (@abs(scaled - rounded) > 1e-6) return null;
    if (rounded < 0 or rounded > 1024) return null;
    return format.kFromPackedDim(@intFromFloat(rounded));
}

fn windowFromConfig(v: ?std.json.Value) ?format.Window {
    const raw = v orelse return format.Window.w16;
    if (raw == .string and std.mem.eql(u8, raw.string, "16+18")) return .w16_18;
    if (raw != .integer) return null;
    return format.Window.fromBits(raw.integer);
}

/// One `expert_quant`-shaped block (`trunk_quant` too): format, k, codebook, window and the STQ table.
pub fn parseQuantBlock(block: std.json.Value) !Spec {
    if (block != .object) return error.ExpertLayoutUnsupported;
    const fmt_v = block.object.get("format") orelse return error.ExpertLayoutUnsupported;
    if (fmt_v != .string) return error.ExpertLayoutUnsupported;
    if (std.mem.eql(u8, fmt_v.string, "exs")) return error.TrellisCodebookTableLegacyConfig;
    const stq = std.mem.eql(u8, fmt_v.string, "stq");
    if (!stq and !std.mem.eql(u8, fmt_v.string, "exl3")) return error.ExpertLayoutUnsupported;
    const k_v = block.object.get("k") orelse return error.ExpertLayoutUnsupported;
    const rate = rateFromConfigK(k_v) orelse return error.ExpertLayoutUnsupported;
    const cb_v = block.object.get("codebook") orelse return error.ExpertLayoutUnsupported;
    if (cb_v != .string) return error.ExpertLayoutUnsupported;
    for ([_][]const u8{ "s1", "dd1", "beta", "sushi1", "cantona" }) |old| {
        if (std.mem.eql(u8, cb_v.string, old)) return error.TrellisCodebookTableLegacyConfig;
    }
    const codebook = format.Codebook.fromName(cb_v.string) orelse return error.ExpertLayoutUnsupported;
    const tabled = codebook.hasTable();
    if (tabled and !stq) return error.TrellisCodebookTableLegacyConfig;
    if (stq and !tabled) return error.ExpertLayoutUnsupported;
    const window = windowFromConfig(block.object.get("window")) orelse return error.TrellisWindowUnsupported;
    if ((window == .w18 or window == .w16_18) and codebook != .pair1) return error.TrellisWindowUnsupported;
    if (!tabled) {
        if (block.object.contains("codebook_table")) return error.TrellisCodebookTableCodebookMismatch;
        return .{ .rate = rate, .codebook = codebook, .window = window };
    }
    const table = try codebook_tables.resolve(block.object, codebook, window);
    const rates = if (window == .w18 and table.window != .w18) table.rates() & (~@as(u128, 0) << 22) else table.rates();
    if (!rate.in(rates)) return error.TrellisCodebookTableRateMissing;
    return .{ .rate = rate, .codebook = codebook, .window = window, .rates = rates, .table = codebook_tables.index(table) };
}

pub fn parseExpertQuant(obj: std.json.ObjectMap) !Spec {
    const block = obj.get("expert_quant") orelse return error.ExpertLayoutUnsupported;
    var spec = try parseQuantBlock(block);
    if (block.object.get("tile_order")) |v| {
        if (v != .string) return error.TrellisTileOrderUnsupported;
        spec.tile_order = format.TileOrder.fromName(v.string) orelse return error.TrellisTileOrderUnsupported;
    }
    return spec;
}

pub fn shardTileOrderAgrees(order: format.TileOrder, stamp: ?[]const u8) !void {
    const stamped: format.TileOrder = if (stamp) |v| format.TileOrder.fromName(v) orelse return error.TrellisShardStampMismatch else .pack;
    if (stamped != order) return error.TrellisShardStampMismatch;
}

pub fn shardStampAgrees(spec: Spec, k: ?[]const u8, codebook: ?[]const u8, window: ?[]const u8) !void {
    if (codebook) |name| {
        if (!spec.codebook.stampedAs(name)) return error.TrellisShardStampMismatch;
    }
    var expected = spec.window;
    if (k) |text| {
        const rate_k = std.fmt.parseFloat(f64, text) catch return error.TrellisShardStampMismatch;
        if (!std.math.isFinite(rate_k)) return error.TrellisShardStampMismatch;
        const scaled = @round(rate_k * 16.0);
        if (@abs(rate_k * 16.0 - scaled) > 1e-6) return error.TrellisShardStampMismatch;
        if (scaled < format.Rate.min_n or scaled > format.Rate.max_n) return error.TrellisShardStampMismatch;
        const rate = format.kFromPackedDim(@intFromFloat(scaled)) orelse return error.TrellisShardStampMismatch;
        if (rate.n > spec.rate.n or !rate.in(spec.rates)) return error.TrellisShardStampMismatch;
        expected = spec.window.effectiveForRate(rate);
    }
    if (window) |bits| {
        if (spec.window == .w16_18 and expected != .w16 and std.mem.eql(u8, bits, "16+18")) return;
        const parsed = std.fmt.parseInt(i64, bits, 10) catch return error.TrellisShardStampMismatch;
        if (format.Window.fromBits(parsed) != expected) return error.TrellisShardStampMismatch;
    }
}

pub fn admitTopK(topk: u32) !void {
    if (topk > REDUCE_MAX_TOPK) return error.TrellisTopKExceedsReduceBank;
}

pub fn trellisAdmitted(shape: []const c_int, experts: u32, in_dim: u32, out_dim: u32, rate: format.Rate) bool {
    if (shape.len != 4) return false;
    for (shape) |d| if (d <= 0) return false;
    if (in_dim % 16 != 0 or out_dim % 16 != 0) return false;
    const want = [3]u32{ experts, in_dim / 16, out_dim / 16 };
    for (want, 0..) |w, i| if (w != @as(u32, @intCast(shape[i]))) return false;
    const packed_rate = format.kFromPackedDim(@intCast(shape[3])) orelse return false;
    return packed_rate.n <= rate.n;
}

// ── Kernel / prefill descriptors (`expert_trellis_kernels.zig`) ──────────────────────────────────

pub const PreparedI8 = struct {
    q: Arr,
    scales: Arr,

    pub fn deinit(self: *PreparedI8) void {
        _ = mlx.mlx_array_free(self.q);
        _ = mlx.mlx_array_free(self.scales);
    }
};

pub const WindowTable = struct {
    starts: Arr,
    nlives: Arr,
    nwin: c_int,
    /// Packed single-expert windows. A smaller grid strides over the full segment.
    group_grid: ?c_int = null,
    sparse_verify: bool = false,
    f16_kpar: bool = false,
    moe_i8_schedule: ?policy.MoeI8Schedule = null,

    /// WIN bits 16 and 17 select grid transpose and single-expert grid striding.
    pub fn encodedWin(win: c_int, yx: bool, grouped: bool) c_int {
        return win | (@as(c_int, @intFromBool(yx)) << 16) | (@as(c_int, @intFromBool(grouped)) << 17);
    }
};

pub const GroupArm = struct { prepared: bool, group: ?c_int };

pub const MoeCase = struct {
    e: usize,
    hidden: usize,
    inter: usize,
    topk: usize,
    rows: usize,
    rate: format.Rate,
    dec: format.Decode,
    seed: u64,
    banks: [4]f32 = @splat(0.9),
    x_scale: f32 = 0.05,
    window_meta: ?bool = null,
};

pub const MoeFixture = struct {
    arrays: [10]Arr,
    gate_t: []u16,
    up_t: []u16,
    down_t: []u16,
    suh_h: []u16,
    svh_i: []u16,
    suh_i: []u16,
    svh_h: []u16,
    xf: []f32,
    slots: []u32,
    scores: []f32,
    window_meta: ?bool = null,

    pub fn deinit(self: *MoeFixture) void {
        for (self.arrays) |a| _ = mlx.mlx_array_free(a);
    }
};

pub const CarriedBlock = struct { f: MoeFixture, slots: []u32, used: usize };

pub fn packedRate(last: c_int) !format.Rate {
    if (last < 0) return error.BadTrellisShape;
    return format.kFromPackedDim(@intCast(last)) orelse error.BadTrellisShape;
}

pub fn rowsOfShape(shape: []const c_int) usize {
    if (shape.len < 2) return 1;
    var n: usize = 1;
    for (shape[0 .. shape.len - 1]) |d| n *= @intCast(@max(d, 0));
    return n;
}

pub fn laneServesRate(n: c_int) bool {
    return n >= 0 and format.kFromPackedDim(@intCast(n)) != null;
}

// ── Multi-row projection descriptors (`project_rows*.zig`) ───────────────────────────────────────

pub const RowsGeom = policy.RowsGeom;
pub const Mode = policy.RowsMode;
pub const NaxSplit = policy.NaxSplit;

pub const Norm = struct { w: Arr, eps: Arr, cols: c_int };
pub const Rope = struct { freqs: Arr, pos: Arr, hd: c_int, rd: c_int };
pub const KvRing = struct { kw: Arr, freqs: Arr, pos: Arr, ring: Arr, cap: c_int, kv_dim: c_int, rd: c_int, qat: bool, qout_in_place: Arr = .{} };
pub const NormedRingOut = struct { q: Arr, ring: Arr, in_place: bool = false };
pub const Expand = struct { x: Arr, post: Arr, comb: Arr };

pub const Counted = union(enum) {
    thru,
    stored,
    f32_out,
    normed: Norm,
};

pub const Pending = struct { xsplit: c_int = 0, xodim: c_int = 0, xdt: mlx.mlx_dtype = .float32 };

pub const RowsLaunch = struct {
    in_dim: c_int,
    out_dim: c_int,
    rows: c_int,
    groups: c_int,
    n: u32,
    out_dt: mlx.mlx_dtype,
    in_dt: ?mlx.mlx_dtype = null,
    thru: bool = false,
    ot_stride: c_int = 0,
    ot_lo: c_int = 0,

    pub fn xDt(self: RowsLaunch) mlx.mlx_dtype {
        return self.in_dt orelse self.out_dt;
    }
};

pub const PinnedCfg = struct { cfg: mlx.mlx_fast_metal_kernel_config, finish: ?mlx.mlx_fast_metal_kernel_config };

pub const PinnedCounted = struct {
    stored_cfg: ?mlx.mlx_fast_metal_kernel_config = null,
    f32_cfg: ?mlx.mlx_fast_metal_kernel_config = null,
    blocks: usize = 0,
};

pub const Row32SlotsKey = struct { groups: c_int, rows: c_int };
pub const Row32ScopeList = std.ArrayList(struct { key: Row32SlotsKey, arr: Arr });

// ── Linear & trunk descriptors (`linear.zig`, `trunk.zig`) ───────────────────────────────────────

pub const LinearArm = enum { rows, gemm, gemv };

pub const LinearOpts = struct {
    rows: Mode = .{},
    decoded_billed: bool = false,
    decoded_max_weights: usize = DECODED_MAX_WEIGHTS,
    decoded_min_rows: c_int = DECODED_MIN_ROWS,
};

pub const LinearParts = struct { part: Arr, nsplit: c_int, out: c_int };

pub const GemmInputs = struct { slots: Arr, tab: WindowTable };
pub const GemmKey = struct { groups: usize, rows: usize, win: c_int };
pub const GemmScopeList = std.ArrayList(struct { key: GemmKey, inputs: GemmInputs });

pub const GemmScopeSaved = struct {
    gemm: ?GemmScopeList,
    row32: ?Row32ScopeList,
};

/// Remote mirror of `linear.GemmScope` (layout verified via `assertIdenticalLayout` in `exports.zig`).
pub const GemmScope = struct {
    pub const Saved = GemmScopeSaved;

    pub fn begin() error{GemmScopeOpen}!GemmScope {
        return remoteCall("linear_GemmScope_begin", .{});
    }

    pub fn end(self: GemmScope) void {
        return remoteCall("linear_GemmScope_end", .{self});
    }

    pub fn suspendScope() Saved {
        return remoteCall("linear_GemmScope_suspendScope", .{});
    }

    pub fn resumeScope(saved: Saved) void {
        return remoteCall("linear_GemmScope_resumeScope", .{saved});
    }
};

/// Remote mirror of `linear.Geo` (layout verified via `assertIdenticalLayout` in `exports.zig`).
pub const Geo = struct {
    in: c_int,
    out: c_int,
    n: u32,
    rows: [@intCast(policy.ROWS_NAX_BF16_MAX)]?Row = @splat(null),
    key: Key = .{},

    pub const Key = struct { shape: [4]c_int = @splat(0), dtype: mlx.mlx_dtype = .uint16, bounds: ?[3]c_int = null, nax: bool = false, exact: bool = true, smat_force: ?bool = null };

    pub const Row = struct {
        g: RowsGeom,
        pin: PinnedCfg,
        counted: PinnedCounted = .{},
    };

    pub fn init(trellis: Arr, bounds: ?[3]c_int, mode: Mode) anyerror!Geo {
        return remoteCall("linear_Geo_init", .{ trellis, bounds, mode });
    }

    pub fn get(trellis: Arr, bounds: ?[3]c_int, mode: Mode) anyerror!*const Geo {
        return remoteCall("linear_Geo_get", .{ trellis, bounds, mode });
    }

    pub fn row(self: *const Geo, rows: c_int) ?Row {
        if (rows < 1 or rows > policy.ROWS_NAX_BF16_MAX) return null;
        return self.rows[@intCast(rows - 1)];
    }

    pub fn launch(self: *const Geo, rows: c_int) RowsLaunch {
        return .{ .in_dim = self.in, .out_dim = self.out, .rows = rows, .groups = 1, .n = self.n, .out_dt = .bfloat16 };
    }
};

/// Remote mirror of `linear.Shared` (layout verified via `assertIdenticalLayout` in `exports.zig`).
pub const LinearShared = struct { p: Proj, cols: [SHARED_MAX + 1]c_int, count: usize, geo: ?*const Geo = null };

pub const Triple = struct { w: Arr, s: Arr, b: Arr };

pub fn isStq(w: Arr) bool {
    return w.ctx != null and mlx.mlx_array_dtype(w) == .uint16;
}

pub fn outDim(w: Arr) usize {
    return @as(usize, @intCast(mlx.getShape(w)[2])) * 16;
}

pub const TestBank = struct {
    words: []u16,
    suh: []u16,
    svh: []u16,
    in: usize,
    out: usize,
    n: u32,

    pub fn init(alloc: std.mem.Allocator, rnd: std.Random, in: usize, out: usize, n: u32) !TestBank {
        const words = try alloc.alloc(u16, (in / 16) * (out / 16) * n);
        for (words) |*v| v.* = @truncate(rnd.int(u32));
        const suh = try alloc.alloc(u16, in);
        for (suh) |*v| v.* = format.f32ToF16Bits((if (rnd.boolean()) @as(f32, 1) else -1) * (0.002 + rnd.float(f32) * 0.02));
        const svh = try alloc.alloc(u16, out);
        for (svh) |*v| v.* = format.f32ToF16Bits((if (rnd.boolean()) @as(f32, 1) else -1) * (0.5 + rnd.float(f32)));
        return .{ .words = words, .suh = suh, .svh = svh, .in = in, .out = out, .n = n };
    }

    pub fn deinit(self: TestBank, alloc: std.mem.Allocator) void {
        alloc.free(self.words);
        alloc.free(self.suh);
        alloc.free(self.svh);
    }

    pub fn tensors(self: *const TestBank) error{HostArrayRefused}![3]Arr {
        return .{
            try host_side.made(mlx.mlx_array_new_data(self.words.ptr, &[_]c_int{ @intCast(self.in / 16), @intCast(self.out / 16), @intCast(self.n) }, 3, .uint16)),
            try host_side.made(mlx.mlx_array_new_data(self.suh.ptr, &[_]c_int{@intCast(self.in)}, 1, .float16)),
            try host_side.made(mlx.mlx_array_new_data(self.svh.ptr, &[_]c_int{@intCast(self.out)}, 1, .float16)),
        };
    }

    pub fn triple(self: *const TestBank, s: Stream) !Triple {
        const raw = try self.tensors();
        defer for (raw) |a| {
            _ = mlx.mlx_array_free(a);
        };
        var t: Triple = .{ .w = mlx.mlx_array_new(), .s = mlx.mlx_array_new(), .b = mlx.mlx_array_new() };
        try mlx.check(mlx.mlx_reshape(&t.w, raw[0], &[_]c_int{ 1, @intCast(self.in / 16), @intCast(self.out / 16), @intCast(self.n) }, 4, s));
        try mlx.check(mlx.mlx_reshape(&t.s, raw[1], &[_]c_int{ 1, @intCast(self.in) }, 2, s));
        try mlx.check(mlx.mlx_reshape(&t.b, raw[2], &[_]c_int{ 1, @intCast(self.out) }, 2, s));
        return t;
    }

    pub fn dense(self: *const TestBank, alloc: std.mem.Allocator, dec: format.Decode) ![]f32 {
        const w = try alloc.alloc(f32, self.in * self.out);
        try remoteCall("linear_decodeDense", .{ alloc, self.words, self.suh, self.svh, self.in, self.out, self.n, dec, w });
        return w;
    }

    pub fn twin(self: *const TestBank, alloc: std.mem.Allocator, dec: format.Decode, s: Stream) !Triple {
        const w = try self.dense(alloc, dec);
        const f = try host_side.made(mlx.mlx_array_new_data(w.ptr, &[_]c_int{ @intCast(self.in), @intCast(self.out) }, 2, .float32));
        defer _ = mlx.mlx_array_free(f);
        var t: Triple = .{ .w = mlx.mlx_array_new(), .s = mlx.mlx_array_new(), .b = mlx.mlx_array_new() };
        try mlx.check(mlx.mlx_astype(&t.w, f, .bfloat16, s));
        return t;
    }
};

pub const COUNTED_BF16_ROWS_MAX: c_int = 4;
pub const CountedKind = enum { thru, stored, f32_out, normed, pair };

/// Cross-unit test-only flags owned by `trellis_test.o` under `build_options.test_seams`
/// (zero bytes in production `test_seams = false` builds).
pub const TestFlags = struct {
    gemm_nax_failed: bool = false,
    int8_prefill_force: ?bool = null,
    int8_moe_force: ?bool = null,
    routed_nax_off_override: ?bool = null,
    prefill_calls: u64 = 0,
    dense_i8_fast_force: ?bool = null,
    dense_i8_decode_calls: usize = 0,
    prepared_force: ?bool = null,
    prefill_chains: u64 = 0,
    nax_force: ?bool = null,
    nax_geom_force: ?policy.NaxSplit = null,
    down_prep_override: ?bool = null,
};

pub const test_flags_cell = host.tensor.shared_cell.SharedOwned(.trellis, TestFlags, "trellis_test_flags", .{});

pub inline fn testFlags() *TestFlags {
    comptime std.debug.assert(build_options.test_seams);
    return test_flags_cell.get();
}

// ── Shared-trellis, riders-gated, fold-gated descriptors ─────────────────────────────────────────

pub const SharedTrellisBanks = struct { gate_up: Proj, down: Proj, dec: format.Decode };

pub const SharedTrellisGeo = struct {
    hidden: c_int,
    width: c_int,
    gu: RowsGeom,
    dn: RowsGeom,
    n_gu: u32,
    n_dn: u32,
    dec: format.Decode,
};

pub const RidersAffine = struct { weight: Arr = .{ .ctx = null }, scales: Arr = .{ .ctx = null }, biases: Arr = .{ .ctx = null } };

pub const RidersShared = struct {
    gate: RidersAffine = .{},
    up: RidersAffine = .{},
    down: RidersAffine = .{},
    sigmoid: Arr,
    logit: ?RidersAffine = null,
    trellis: ?SharedTrellisBanks = null,
};

pub const RidersGeometry = struct { hidden: c_int, width: c_int, group: c_int, logit_group: c_int, tr: ?SharedTrellisGeo = null };

pub const BankShape = struct { hidden: c_int, inter: c_int, n: u32, down_n: u32 };

pub fn bankShape(bank: Bank, hidden: c_int) ?BankShape {
    const gs = mlx.getShape(bank.gate.trellis);
    if (gs.len != 4 or gs[0] <= 0 or gs[2] <= 0 or gs[2] > std.math.maxInt(c_int) / 16) return null;
    const inter = gs[2] * 16;
    validateClampedProjection(bank.gate, gs[0], hidden, inter) catch return null;
    validateClampedProjection(bank.up, gs[0], hidden, inter) catch return null;
    validateClampedProjection(bank.down, gs[0], inter, hidden) catch return null;
    if (gs[3] != mlx.getShape(bank.up.trellis)[3]) return null;
    const n = (packedRate(gs[3]) catch return null).n;
    const down_n = (packedRate(mlx.getShape(bank.down.trellis)[3]) catch return null).n;
    return .{ .hidden = hidden, .inter = inter, .n = n, .down_n = down_n };
}

// ── Rate-groups descriptors (`rate_groups.zig`) ──────────────────────────────────────────────────

pub const Pool = struct { slots: u32, rates: [3]u32 };

pub const CabiResult = extern struct {
    pub const is_err_name_result: bool = true;

    ok: bool = true,
    err_ptr: [*]const u8 = "",
    err_len: usize = 0,

    pub inline fn success() CabiResult {
        return .{ .ok = true };
    }

    pub inline fn fail(err: anyerror) CabiResult {
        const name = if (comptime @hasDecl(host, "unit_call")) host.unit_call.err_name.format(err) else @errorName(err);
        return .{ .ok = false, .err_ptr = name.ptr, .err_len = name.len };
    }

    pub inline fn from(res: anyerror!void) CabiResult {
        res catch |err| return fail(err);
        return success();
    }

    pub fn unwrap(self: CabiResult) anyerror!void {
        if (self.ok) return;
        const name = self.err_ptr[0..self.err_len];
        if (comptime @hasDecl(host, "unit_call")) {
            return host.unit_call.err_name.toError(name);
        }
        const Fallback = error{ OutOfMemory, TensorError, MetalCommand, MetalBuffer, MetalCompile, TensorShape, TensorDtype, CacheFillDry, PoolOverBudget, EngineFailed };
        inline for (@typeInfo(Fallback).error_set.error_names.?) |ename| {
            if (std.mem.eql(u8, name, ename)) return @field(Fallback, ename);
        }
        return error.EngineFailed;
    }
};

pub fn CallbackResult(comptime T: type) type {
    if (T == void) return CabiResult;
    return struct {
        pub const is_err_name_result: bool = true;

        ok: bool,
        value: T = undefined,
        err_ptr: [*]const u8 = "",
        err_len: usize = 0,

        pub inline fn of(val: T) @This() {
            return .{ .ok = true, .value = val };
        }

        pub inline fn fail(err: anyerror) @This() {
            const name = if (comptime @hasDecl(host, "unit_call")) host.unit_call.err_name.format(err) else @errorName(err);
            return .{ .ok = false, .value = undefined, .err_ptr = name.ptr, .err_len = name.len };
        }

        pub inline fn from(res: anyerror!T) @This() {
            if (res) |val| return of(val) else |err| return fail(err);
        }

        pub fn unwrap(self: @This()) anyerror!T {
            if (self.ok) return self.value;
            const name = self.err_ptr[0..self.err_len];
            if (comptime @hasDecl(host, "unit_call")) {
                return host.unit_call.err_name.toError(name);
            }
            const Fallback = error{ OutOfMemory, TensorError, MetalCommand, MetalBuffer, MetalCompile, TensorShape, TensorDtype, CacheFillDry, PoolOverBudget, EngineFailed };
            inline for (@typeInfo(Fallback).error_set.error_names.?) |ename| {
                if (std.mem.eql(u8, name, ename)) return @field(Fallback, ename);
            }
            return error.EngineFailed;
        }
    };
}

pub const LoraDownFn = *const fn (s: mlx.mlx_stream, x: Arr, a_t: Arr, out: *Arr) callconv(.c) CabiResult;

pub const SharedLora = struct {
    mid_g: ?Arr = null,
    mid_u: ?Arr = null,
    b_g: ?Arr = null,
    b_u: ?Arr = null,
    scale_g: f32 = 0,
    scale_u: f32 = 0,
    sushi_g: bool = false,
    sushi_u: bool = false,
    mg_off: c_int = 0,
    mu_off: c_int = 0,
    a_t_down: ?Arr = null,
    b_down: ?Arr = null,
    scale_down: f32 = 0,
    sushi_down: bool = false,
    down_fn: ?LoraDownFn = null,
};

pub const Kept = struct {
    down: Arr = .{ .ctx = null },
    shared: Arr = .{ .ctx = null },
    shared_nsplit: c_int = 1,
    pre_shared: bool = false,
    shared_nax_off: bool = false,
    routed_nax_off: bool = false,

    pub fn deinit(self: *Kept) void {
        for ([_]Arr{ self.down, self.shared }) |a| if (a.ctx != null) {
            _ = mlx.mlx_array_free(a);
        };
        self.* = .{};
    }

    pub fn hold(self: *Kept, down: Arr, shared: Arr, shared_nsplit: c_int) void {
        var next_down = mlx.mlx_array_new();
        var next_shared = mlx.mlx_array_new();
        _ = mlx.mlx_array_set(&next_down, down);
        _ = mlx.mlx_array_set(&next_shared, shared);
        self.deinit();
        self.down = next_down;
        self.shared = next_shared;
        self.shared_nsplit = shared_nsplit;
        self.pre_shared = false;
    }

    pub fn holdPreShared(self: *Kept, down: Arr, shared_f32: Arr) void {
        var next_down = mlx.mlx_array_new();
        var next_shared = mlx.mlx_array_new();
        _ = mlx.mlx_array_set(&next_down, down);
        _ = mlx.mlx_array_set(&next_shared, shared_f32);
        self.deinit();
        self.down = next_down;
        self.shared = next_shared;
        self.shared_nsplit = 1;
        self.pre_shared = true;
    }
};

pub const StreamExpand = struct { x: Arr, post: Arr, comb: Arr, fp32: bool = false };

pub const DecodeOpts = struct {
    routed_nax_off: bool = false,
    force_bf16: bool = false,
    nax_out_dtype: ?mlx.mlx_dtype = null,
    expand: ?StreamExpand = null,
    keep: ?*Kept = null,
    keep_shared_f32: ?Arr = null,
};

pub const SharedFusedOpts = struct {
    expand: ?StreamExpand = null,
    keep: ?*Kept = null,
    shared_nax_off: bool = false,
    routed_nax_off: bool = false,
    shared_lora: ?SharedLora = null,
};

/// Remote mirror of `rate_groups.Ragged` (layout verified via `assertIdenticalLayout` in `exports.zig`).
pub const Ragged = struct {
    trellis: [3]Arr = @splat(.{ .ctx = null }),
    suh: [3]Arr = @splat(.{ .ctx = null }),
    svh: [3]Arr = @splat(.{ .ctx = null }),
    meta: Arr = .{ .ctx = null },
    views: [max_groups]Bank = undefined,
    view_count: usize = 0,
    base: [max_groups]u32 = @splat(0),
    experts_of: [max_groups]u32 = @splat(0),
    rates: [max_groups][3]u32 = @splat(@splat(0)),
    count: usize = 0,
    experts: u32 = 0,
    model_experts: u32 = 0,
    hidden: c_int = 0,
    inter: c_int = 0,
    inter_lo: ?c_int = null,
    inter_stride: c_int = 0,
    prefill_only: bool = false,
    tile_major: bool = false,
    align_words: u64 = 1,
    origin: [max_groups]u8 = blk: {
        var o: [max_groups]u8 = undefined;
        for (&o, 0..) |*v, i| v.* = @intCast(i);
        break :blk o;
    },

    pub fn policyExperts(self: *const Ragged) u32 {
        return if (self.model_experts != 0) self.model_experts else self.experts;
    }

    pub fn shardMeta(self: *const Ragged, s: mlx.mlx_stream, inter_lo: u32) anyerror!Arr {
        return remoteCall("rate_groups_Ragged_shardMeta", .{ self, s, inter_lo });
    }

    pub fn init(s: mlx.mlx_stream, banks: []const Bank) anyerror!Ragged {
        return remoteCall("rate_groups_Ragged_init", .{ s, banks });
    }

    pub fn initPools(s: mlx.mlx_stream, hidden: u32, inter: u32, pools: []const Pool, trellis: [3]Arr, suh: [3]Arr, svh: [3]Arr) anyerror!Ragged {
        return remoteCall("rate_groups_Ragged_initPools", .{ s, hidden, inter, pools, trellis, suh, svh });
    }

    pub fn initPoolsAligned(s: mlx.mlx_stream, hidden: u32, inter: u32, pools: []const Pool, align_words: u64, trellis: [3]Arr, suh: [3]Arr, svh: [3]Arr) anyerror!Ragged {
        return remoteCall("rate_groups_Ragged_initPoolsAligned", .{ s, hidden, inter, pools, align_words, trellis, suh, svh });
    }

    pub fn initSplit(s: mlx.mlx_stream, cache: *const Ragged, spill: *const Ragged, overflow: []const u32) anyerror!Ragged {
        return remoteCall("rate_groups_Ragged_initSplit", .{ s, cache, spill, overflow });
    }

    pub fn deinit(self: *Ragged) void {
        return remoteCall("rate_groups_Ragged_deinit", .{self});
    }

    pub fn handOff(self: *const Ragged, alloc: std.mem.Allocator, list: *std.ArrayList(Arr)) anyerror!void {
        return remoteCall("rate_groups_Ragged_handOff", .{ self, alloc, list });
    }

    pub fn storage(self: *const Ragged) [10]Arr {
        return .{ self.trellis[0], self.trellis[1], self.trellis[2], self.suh[0], self.suh[1], self.suh[2], self.svh[0], self.svh[1], self.svh[2], self.meta };
    }

    pub fn groupOf(self: *const Ragged, e: u32) usize {
        var g: usize = 0;
        while (g + 1 < self.count and e >= self.base[g + 1]) g += 1;
        return g;
    }
};

/// Remote mirror of `rate_groups.EarlyPlanes` (layout verified via `assertIdenticalLayout` in `exports.zig`).
pub const EarlyPlanes = struct {
    gate: [max_groups]Arr = @splat(.{ .ctx = null }),
    up: [max_groups]Arr = @splat(.{ .ctx = null }),

    pub fn deinit(self: *EarlyPlanes) void {
        return remoteCall("rate_groups_EarlyPlanes_deinit", .{self});
    }

    pub fn start(self: *const EarlyPlanes, rb: *const Ragged, group: usize) anyerror!void {
        return remoteCall("rate_groups_EarlyPlanes_start", .{ self, rb, group });
    }
};

/// Remote mirror of `rate_groups.SharedLane` (layout verified via `assertIdenticalLayout` in `exports.zig`).
pub const SharedLane = struct {
    n: u32,
    pair_coop: bool,
    down_coop: bool,
    hidden: c_int,
    inter: c_int,

    pub fn of(bank: Bank) ?SharedLane {
        const g = mlx.getShape(bank.gate.trellis);
        const u = mlx.getShape(bank.up.trellis);
        const d = mlx.getShape(bank.down.trellis);
        if (g.len != 4 or u.len != 4 or d.len != 4 or g[0] != 1 or u[0] != 1 or d[0] != 1) return null;
        const ot = if (bank.gate.columns) |col| col.ot else g[2];
        if (d[1] != ot or d[2] != g[1]) return null;
        if (g[3] != u[3] or g[3] != d[3] or !laneServesRate(g[3])) return null;
        const rate = format.kFromPackedDim(@intCast(g[3])) orelse return null;
        const pair_coop = remoteCall("kernels_oneRowCoopServes", .{ g[1], ot });
        const down_coop = remoteCall("kernels_oneRowCoopServes", .{ d[1], d[2] });
        return .{ .n = rate.n, .pair_coop = pair_coop, .down_coop = down_coop, .hidden = g[1] * 16, .inter = ot * 16 };
    }

    pub fn fits(self: *const SharedLane, rb: *const Ragged) bool {
        return self.hidden == rb.hidden and self.inter == rb.inter;
    }

    pub fn read(bank: Bank, rb: *const Ragged) ?SharedLane {
        const lane = of(bank) orelse return null;
        return if (lane.fits(rb)) lane else null;
    }
};

/// Remote mirror of `rate_groups.SharedExpert` (layout verified via `assertIdenticalLayout` in `exports.zig`).
pub const SharedExpert = struct { bank: Bank, dec: format.Decode, lane: ?*const SharedLane = null };

/// Remote mirror of `rate_groups.FillStages` (layout verified via `assertIdenticalLayout` in `exports.zig`).
pub const FillStages = struct {
    ctx: *anyopaque,
    scales: *const fn (ctx: *anyopaque, out: **const Ragged) callconv(.c) CabiResult,
    group: *const fn (ctx: *anyopaque, group: usize) callconv(.c) CabiResult,
};

// ── STQ bank & embed descriptors (`stq_bank.zig`, `stq_embed.zig`) ───────────────────────────────

pub const StqQuant = struct {
    trunk: ?format.Decode = null,
    expert: ?format.Decode = null,
    synthetic: bool = false,
};

pub fn stqDecode(block: std.json.Value) !format.Decode {
    const spec = try parseQuantBlock(block);
    if (!spec.codebook.hasTable()) return error.NonStqCodebook;
    return .{ .codebook = spec.codebook, .window = spec.window, .table = spec.table };
}

pub fn parseQuant(obj: std.json.ObjectMap) !StqQuant {
    var q: StqQuant = .{};
    if (obj.get("trunk_quant")) |b| q.trunk = try stqDecode(b);
    if (obj.get("expert_quant")) |b| q.expert = try stqDecode(b);
    if (obj.get("synthetic")) |v| q.synthetic = v == .bool and v.bool;
    return q;
}

pub fn parseQuantText(gpa: std.mem.Allocator, text: []const u8) !StqQuant {
    const parsed = try std.json.parseFromSlice(std.json.Value, gpa, text, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.NonStqConfigObject;
    return parseQuant(parsed.value.object);
}

pub fn readQuant(io: std.Io, gpa: std.mem.Allocator, dir: []const u8) !StqQuant {
    var d = try std.Io.Dir.openDirAbsolute(io, dir, .{});
    defer d.close(io);
    const text = try d.readFileAlloc(io, "config.json", gpa, .limited(1 << 20));
    defer gpa.free(text);
    return parseQuantText(gpa, text);
}

pub const StqBank = struct {
    w: Arr,
    suh: Arr,
    svh: Arr,
    dec: format.Decode,

    pub fn inDim(self: StqBank) c_int {
        return mlx.getShape(self.w)[1] * 16;
    }

    pub fn outDim(self: StqBank) c_int {
        return mlx.getShape(self.w)[2] * 16;
    }
};

pub const StqLin = struct {
    w: Arr = .{ .ctx = null },
    stq: ?StqBank = null,

    pub fn dense(w: Arr) StqLin {
        return .{ .w = w };
    }
};

pub const ApplyOpts = struct {
    joined_rows_max: c_int,
    lm_head_nax: bool = false,
    i8_row32: bool = true,
    row32_f32_out: bool = false,
    wide_decoded_skip_i8: bool = false,
};

/// Remote mirror of `stq_embed.Gather` (layout verified via `assertIdenticalLayout` in `exports.zig`).
pub const StqGather = struct {
    bank: StqBank,

    pub fn rows(self: StqGather, gpa: std.mem.Allocator, s: mlx.mlx_stream, ids: []const u32) anyerror!Arr {
        return remoteCall("stq_embed_Gather_rows", .{ self, gpa, s, ids });
    }

    pub fn rowFromId(self: StqGather, s: mlx.mlx_stream, id: Arr) anyerror!Arr {
        return remoteCall("stq_embed_Gather_rowFromId", .{ self, s, id });
    }
};

/// Remote host LRU embedding gather (`stq_bank.EmbedGather`, using `linear_decodeDense` across the unit boundary).
pub const EmbedGather = struct {
    words: []u16,
    suh: []u16,
    svh: []u16,
    dim: usize,
    vocab: usize,
    n: u32,
    dec: format.Decode,
    cache: ?*Blocks = null,

    pub const Blocks = struct {
        rows: []f32,
        block: []u32,
        used: []u64,
        tick: u64 = 0,

        const none = std.math.maxInt(u32);

        fn slot(c: *const Blocks, s: usize) []f32 {
            const w = c.rows.len / c.block.len;
            return c.rows[s * w ..][0..w];
        }

        fn touch(c: *Blocks, s: usize) void {
            c.tick += 1;
            c.used[s] = c.tick;
        }

        fn find(c: *Blocks, b: u32) ?[]f32 {
            const s = std.mem.indexOfScalar(u32, c.block, b) orelse return null;
            c.touch(s);
            return c.slot(s);
        }

        fn oldest(c: *const Blocks) usize {
            return std.mem.indexOfMin(u64, c.used);
        }
    };

    fn slotsFor(dim: usize, cache_bytes: u64) usize {
        if (dim == 0) return 0;
        const slot_bytes = std.math.mul(u64, @as(u64, dim), 128 * @sizeOf(f32)) catch return 0;
        return std.math.cast(usize, cache_bytes / slot_bytes) orelse std.math.maxInt(usize);
    }

    pub fn cacheBytes(dim: usize, cache_bytes: u64) u64 {
        const slots = slotsFor(dim, cache_bytes);
        if (slots == 0) return 0;
        const per_slot = (@as(u64, dim) *| 128 *| @sizeOf(f32)) +| @sizeOf(u32) +| @sizeOf(u64);
        return (@as(u64, slots) *| per_slot) +| @sizeOf(Blocks);
    }

    pub const block_cache_bytes: u64 = 64 << 20;

    pub fn of(gpa: std.mem.Allocator, b: StqBank) !EmbedGather {
        return ofWith(gpa, b, block_cache_bytes);
    }

    pub fn ofWith(gpa: std.mem.Allocator, b: StqBank, cache_bytes: u64) !EmbedGather {
        for ([_]Arr{ b.w, b.suh, b.svh }) |a| try mlx.check(mlx.mlx_array_eval(a));
        const sh = mlx.getShape(b.w);
        if (sh.len != 4 or sh[0] != 1 or sh[1] <= 0 or sh[2] <= 0 or sh[3] <= 0) return error.BadTrellisShape;
        const in_tiles: usize = @intCast(sh[1]);
        const out_tiles: usize = @intCast(sh[2]);
        const dim = std.math.mul(usize, in_tiles, 16) catch return error.BadTrellisShape;
        const vocab = std.math.mul(usize, out_tiles, 16) catch return error.BadTrellisShape;
        if (dim % 128 != 0 or vocab % 128 != 0) return error.BadTrellisShape;
        const n: u32 = @intCast(sh[3]);
        if (format.kFromPackedDim(n) == null) return error.BadTrellisShape;
        if (mlx.mlx_array_dtype(b.w) != .uint16 or
            mlx.mlx_array_dtype(b.suh) != .float16 or
            mlx.mlx_array_dtype(b.svh) != .float16) return error.BadTrellisShape;
        if (mlx.mlx_array_size(b.suh) < dim or mlx.mlx_array_size(b.svh) < vocab) return error.BadTrellisShape;
        const words_len = std.math.mul(usize, std.math.mul(usize, in_tiles, out_tiles) catch return error.BadTrellisShape, n) catch return error.BadTrellisShape;
        if (mlx.mlx_array_size(b.w) < words_len) return error.BadTrellisShape;
        try b.dec.requireTable();
        const words_src = (mlx.mlx_array_data_uint16(b.w) orelse return error.HostRead)[0..words_len];
        const suh_src: [*]const u16 = @ptrCast(mlx.mlx_array_data_float16(b.suh) orelse return error.HostRead);
        const svh_src: [*]const u16 = @ptrCast(mlx.mlx_array_data_float16(b.svh) orelse return error.HostRead);
        const words = try gpa.dupe(u16, words_src);
        errdefer gpa.free(words);
        const suh = try gpa.dupe(u16, suh_src[0..dim]);
        errdefer gpa.free(suh);
        const svh = try gpa.dupe(u16, svh_src[0..vocab]);
        errdefer gpa.free(svh);
        const slots = slotsFor(dim, cache_bytes);
        const cache: ?*Blocks = if (slots == 0) null else c: {
            const block_elems = std.math.mul(usize, dim, 128) catch return error.OutOfMemory;
            const kept_len = std.math.mul(usize, slots, block_elems) catch return error.OutOfMemory;
            const c = try gpa.create(Blocks);
            errdefer gpa.destroy(c);
            const kept = try gpa.alloc(f32, kept_len);
            errdefer gpa.free(kept);
            const block = try gpa.alloc(u32, slots);
            errdefer gpa.free(block);
            @memset(block, Blocks.none);
            const used = try gpa.alloc(u64, slots);
            @memset(used, 0);
            c.* = .{ .rows = kept, .block = block, .used = used };
            break :c c;
        };
        return .{ .words = words, .suh = suh, .svh = svh, .dim = dim, .vocab = vocab, .n = n, .dec = b.dec, .cache = cache };
    }

    pub fn deinit(self: *EmbedGather, gpa: std.mem.Allocator) void {
        gpa.free(self.words);
        gpa.free(self.suh);
        gpa.free(self.svh);
        if (self.cache) |c| {
            gpa.free(c.rows);
            gpa.free(c.block);
            gpa.free(c.used);
            gpa.destroy(c);
        }
    }

    pub fn dropBlocks(self: EmbedGather) void {
        const c = self.cache orelse return;
        @memset(c.block, Blocks.none);
        @memset(c.used, 0);
    }

    pub fn bytes(self: EmbedGather) u64 {
        const kept: u64 = if (self.cache) |c|
            @as(u64, c.rows.len) * @sizeOf(f32) + @as(u64, c.block.len) * @sizeOf(u32) + @as(u64, c.used.len) * @sizeOf(u64) + @sizeOf(Blocks)
        else
            0;
        return @as(u64, @sizeOf(u16)) * (@as(u64, self.words.len) + self.suh.len + self.svh.len) + kept;
    }

    pub fn rows(self: EmbedGather, gpa: std.mem.Allocator, ids: []const u32, out: []f32) !void {
        const d = self.dim;
        const want_out = std.math.mul(usize, ids.len, d) catch return error.BadTrellisShape;
        if (out.len != want_out) return error.BadTrellisShape;
        for (ids) |id| if (id >= self.vocab) return error.TokenOutOfRange;
        if (ids.len == 0) return;
        if (ids.len > std.math.maxInt(u32)) return error.BadTrellisShape;
        const order = try gpa.alloc(u32, ids.len);
        defer gpa.free(order);
        for (order, 0..) |*o, i| o.* = @intCast(i);
        std.mem.sortUnstable(u32, order, ids, struct {
            fn lt(c: []const u32, a: u32, b: u32) bool {
                return if (c[a] != c[b]) c[a] < c[b] else a < b;
            }
        }.lt);
        const ot = self.vocab / 16;
        const sub = try gpa.alloc(u16, (d / 16) * 8 * self.n);
        defer gpa.free(sub);
        const own = try gpa.alloc(f32, if (self.cache == null) d * 128 else 0);
        defer gpa.free(own);
        var i: usize = 0;
        while (i < order.len) {
            const b = ids[order[i]] / 128;
            const b_usize: usize = b;
            const blk = (if (self.cache) |c| c.find(b) else null) orelse blk: {
                const s: ?usize = if (self.cache) |c| c.oldest() else null;
                const into = if (s) |k| self.cache.?.slot(k) else own;
                if (s) |k| self.cache.?.block[k] = Blocks.none;
                for (0..d / 16) |tk| @memcpy(sub[tk * 8 * self.n ..][0 .. 8 * self.n], self.words[(tk * ot + b_usize * 8) * self.n ..][0 .. 8 * self.n]);
                try remoteCall("linear_decodeDense", .{ gpa, sub, self.suh, self.svh[b_usize * 128 ..][0..128], d, 128, self.n, self.dec, into });
                if (s) |k| {
                    self.cache.?.block[k] = b;
                    self.cache.?.touch(k);
                }
                break :blk into;
            };
            while (i < order.len and ids[order[i]] / 128 == b) : (i += 1) {
                const row = order[i];
                const col = ids[row] % 128;
                for (0..d) |k| out[row * d + k] = blk[k * 128 + col];
            }
        }
    }
};

pub fn stqEmbedLaunchBlocks(n: usize) usize {
    return std.math.ceilPowerOfTwoAssert(usize, @max(n, 1));
}

/// Comptime self-check verifying `isCompatibleType` and `hasIdenticalLayout` reject
/// pointer/array sentinel, struct layout, tuple, packed bit/backing-integer, and field alignment skew.
pub fn verifyCompatibilityPredicates() void {
    const AutoA = struct { a: u32, b: u32 };
    const AutoB = struct { a: u32, b: u32 };
    const ExternA = extern struct { a: u32, b: u32 };
    const TupleA = struct { u32, u32 };
    const NamedTuple = struct { @"0": u32, @"1": u32 };
    const PackedA = packed struct { a: u3, b: u5 };
    const PackedB = packed struct { a: u3, b: u5 };
    const PackedDiff = packed struct { a: u4, b: u4 };
    const PackedU16 = packed struct(u16) { a: u8, b: u8 };
    const PackedI16 = packed struct(i16) { a: u8, b: u8 };
    const Align4 = struct { a: u32 align(4), b: u32 };
    const Align8 = struct { a: u32 align(8), b: u32 };

    // Valid compatible mirrors pass.
    std.debug.assert(isCompatibleType(AutoA, AutoB));
    std.debug.assert(hasIdenticalLayout(AutoA, AutoB));
    std.debug.assert(isCompatibleType(PackedA, PackedB));
    std.debug.assert(isCompatibleType([*:0]const u8, [*:0]const u8));
    std.debug.assert(isCompatibleType([4:0]u8, [4:0]u8));

    // Sentinel mismatches on pointers, slices, and arrays must be rejected.
    std.debug.assert(!isCompatibleType([*:0]const u8, [*]const u8));
    std.debug.assert(!isCompatibleType([:0]const u8, []const u8));
    std.debug.assert(!isCompatibleType([:0]const u8, [:1]const u8));
    std.debug.assert(!isCompatibleType([4:0]u8, [4:1]u8));
    std.debug.assert(!isCompatibleType(*const [*:0]const u8, *const [*]const u8));

    // Struct layout, tuple flag, packed bit/backing-integer layout, and field alignment mismatches must be rejected.
    std.debug.assert(!isCompatibleType(AutoA, ExternA));
    std.debug.assert(!hasIdenticalLayout(AutoA, ExternA));
    std.debug.assert(!isCompatibleType(TupleA, NamedTuple));
    std.debug.assert(!isCompatibleType(PackedA, PackedDiff));
    std.debug.assert(!isCompatibleType(PackedU16, PackedI16));
    std.debug.assert(!hasIdenticalLayout(PackedU16, PackedI16));
    std.debug.assert(!isCompatibleType(Align4, Align8));
}
