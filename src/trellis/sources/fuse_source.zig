//! Pure Metal source combiner for two independent decode kernels in one launch. Zero `tensor_host` imports.
const std = @import("std");

pub const IntArg = struct { name: [:0]const u8, value: c_int };

pub const SourcePart = struct {
    ints: []const IntArg,
    body: []const u8,
    ins: []const [*:0]const u8,
    outs: []const [*:0]const u8,
    header: []const u8 = "",
};

pub const shared_ins_prefix = "s_";
pub const shared_int_prefix = "S_";
/// A fused kernel's own template ints: A's grid in threadgroups, B's, and whether B's threadgroups come first.
pub const grid_ints = [_][:0]const u8{ "FZ_AX", "FZ_AY", "FZ_BX", "FZ_BY", "FZ_NA", "FZ_NB", "FZ_B_FIRST" };
/// The input that carries the grid split of a runtime-grid kernel (`sourceRuntime`), in `gridValues` order.
pub const grid_input = "fz_grid";
/// Inline 32-byte `HorizontalGridParams` constant buffer name (`metal_compose.HorizontalGridParams`).
pub const horizontal_grid_input = "hgrid_raw";

/// Mirror of `metal_compose.HorizontalGridParams` (32 bytes, 8 x u32) for zero-`tensor_host` source helpers.
pub const HorizontalGrid = extern struct {
    ax: u32 = 0,
    ay: u32 = 0,
    bx: u32 = 0,
    by: u32 = 0,
    na: u32 = 0,
    nb: u32 = 0,
    b_first: u32 = 0,
    _pad: u32 = 0,
};

comptime {
    if (@sizeOf(HorizontalGrid) != 32) @compileError("fuse_source.HorizontalGrid must be 32 bytes");
}

/// Comptime promotion of `error.FuseThreadsDiffer` for horizontally fused stages whose threadgroup sizes are static.
pub fn assertSameThreads(comptime a_threads: u16, comptime b_threads: u16) void {
    comptime {
        if (a_threads == 0 or (a_threads % 32) != 0) {
            @compileError(std.fmt.comptimePrint("fuse_source: invalid threadgroup width {d} (must be non-zero multiple of 32)", .{a_threads}));
        }
        if (a_threads != b_threads) {
            @compileError(std.fmt.comptimePrint("fuse_source: FuseThreadsDiffer: arm A ({d}) != arm B ({d})", .{ a_threads, b_threads }));
        }
    }
}

fn isIdentStart(c: u8) bool {
    return std.ascii.isAlphabetic(c) or c == '_';
}

fn isIdent(c: u8) bool {
    return std.ascii.isAlphanumeric(c) or c == '_';
}

/// `src` with each identifier of `names` prefixed by `prefix`, `grid` swapped for `fz_tgp`, and every `trellis_` /
/// `TRELLIS_` identifier prefixed by `sx_`: B's codec helpers, which would otherwise redefine A's. A member (`v.x`) is
/// never renamed.
pub fn renameB(alloc: std.mem.Allocator, src: []const u8, names: []const []const u8, ints: []const IntArg) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(alloc);
    var i: usize = 0;
    while (i < src.len) {
        const c = src[i];
        if (std.ascii.isDigit(c)) {
            const start = i;
            while (i < src.len and isIdent(src[i])) i += 1;
            try out.appendSlice(alloc, src[start..i]);
            continue;
        }
        if (!isIdentStart(c)) {
            try out.append(alloc, c);
            i += 1;
            continue;
        }
        const start = i;
        while (i < src.len and isIdent(src[i])) i += 1;
        const word = src[start..i];
        const member = start > 0 and src[start - 1] == '.';
        if (member) {
            try out.appendSlice(alloc, word);
        } else if (std.mem.eql(u8, word, "threadgroup_position_in_grid")) {
            try out.appendSlice(alloc, "fz_tgp");
        } else if (io_hit: for (names) |n| {
            if (std.mem.eql(u8, n, word)) break :io_hit true;
            inline for (.{ "_shape", "_strides", "_ndim" }) |suffix| {
                if (std.mem.endsWith(u8, word, suffix) and std.mem.eql(u8, n, word[0 .. word.len - suffix.len])) break :io_hit true;
            }
        } else false) {
            try out.appendSlice(alloc, shared_ins_prefix);
            try out.appendSlice(alloc, word);
        } else if (for (ints) |n| {
            if (std.mem.eql(u8, n.name, word)) break true;
        } else false) {
            try out.appendSlice(alloc, shared_int_prefix);
            try out.appendSlice(alloc, word);
        } else if (std.mem.startsWith(u8, word, "trellis_") or std.mem.startsWith(u8, word, "TRELLIS_")) {
            try out.appendSlice(alloc, "sx_");
            try out.appendSlice(alloc, word);
        } else try out.appendSlice(alloc, word);
    }
    return out.toOwnedSlice(alloc);
}

fn renameA(alloc: std.mem.Allocator, src: []const u8) ![]u8 {
    return std.mem.replaceOwned(u8, alloc, src, "threadgroup_position_in_grid", "fz_tgp");
}

fn branch(out: *std.ArrayList(u8), alloc: std.mem.Allocator, ax: []const u8, ay: []const u8, body: []const u8, is_a: bool) !void {
    try out.print(alloc, "{{\nconst uint fz_l = {s};\nconst uint3 fz_tgp = uint3(fz_l % uint({s}), (fz_l / uint({s})) % uint({s}), fz_l / uint({s} * {s}));\n", .{
        if (is_a) "(FZ_B_FIRST != 0 ? fz_lin - uint(FZ_NB) : fz_lin)" else "(FZ_B_FIRST != 0 ? fz_lin : fz_lin - uint(FZ_NA))",
        ax,
        ax,
        ay,
        ax,
        ay,
    });
    try out.appendSlice(alloc, body);
    try out.appendSlice(alloc, "\n}\n");
}

/// The fused kernel's body: `a` where the threadgroup is A's, `b` (renamed) elsewhere.
pub fn source(alloc: std.mem.Allocator, a: SourcePart, b: SourcePart) ![:0]u8 {
    const a_body = try renameA(alloc, a.body);
    defer alloc.free(a_body);
    const names = try alloc.alloc([]const u8, b.ins.len + b.outs.len);
    defer alloc.free(names);
    for (b.ins, names[0..b.ins.len]) |n, *o| o.* = std.mem.span(n);
    for (b.outs, names[b.ins.len..]) |n, *o| o.* = std.mem.span(n);
    const b_body = try renameB(alloc, b.body, names, b.ints);
    defer alloc.free(b_body);
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(alloc);
    try out.appendSlice(alloc, "const uint fz_lin = uint(threadgroup_position_in_grid.x);\n");
    try out.appendSlice(alloc, "if (FZ_B_FIRST != 0 ? fz_lin >= uint(FZ_NB) : fz_lin < uint(FZ_NA)) ");
    try branch(&out, alloc, "FZ_AX", "FZ_AY", a_body, true);
    try out.appendSlice(alloc, "else ");
    try branch(&out, alloc, "FZ_BX", "FZ_BY", b_body, false);
    return out.toOwnedSliceSentinel(alloc, 0);
}

/// A's header, then B's with its helpers renamed.
pub fn header(alloc: std.mem.Allocator, a_header: []const u8, b_header: []const u8) ![:0]u8 {
    const b_head = try renameB(alloc, b_header, &.{}, &.{});
    defer alloc.free(b_head);
    return std.mem.concatWithSentinel(alloc, u8, &.{ a_header, "\n", b_head }, 0);
}

pub fn insOf(alloc: std.mem.Allocator, a_ins: []const [*:0]const u8, b_ins: []const [*:0]const u8) ![]const [*:0]const u8 {
    const out = try alloc.alloc([*:0]const u8, a_ins.len + b_ins.len);
    @memcpy(out[0..a_ins.len], a_ins);
    for (b_ins, out[a_ins.len..]) |n, *o| o.* = (try std.fmt.allocPrintSentinel(alloc, "{s}{s}", .{ shared_ins_prefix, std.mem.span(n) }, 0)).ptr;
    return out;
}

pub fn outsOf(alloc: std.mem.Allocator, a_outs: []const [*:0]const u8, b_outs: []const [*:0]const u8) ![]const [*:0]const u8 {
    const out = try alloc.alloc([*:0]const u8, a_outs.len + b_outs.len);
    @memcpy(out[0..a_outs.len], a_outs);
    for (b_outs, out[a_outs.len..]) |n, *o| o.* = (try std.fmt.allocPrintSentinel(alloc, "{s}{s}", .{ shared_ins_prefix, std.mem.span(n) }, 0)).ptr;
    return out;
}

/// `source` reading the grid split from the `grid_input` array, so one compiled kernel serves every launch width.
pub fn sourceRuntime(alloc: std.mem.Allocator, a: SourcePart, b: SourcePart) ![:0]u8 {
    const body = try source(alloc, a, b);
    defer alloc.free(body);
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(alloc);
    for (grid_ints, 0..) |name, i| try out.print(alloc, "const int {s} = int({s}[{d}]);\n", .{ name, grid_input, i });
    try out.appendSlice(alloc, body);
    return out.toOwnedSliceSentinel(alloc, 0);
}

/// `insOf` with the grid input last.
pub fn insOfRuntime(alloc: std.mem.Allocator, a_ins: []const [*:0]const u8, b_ins: []const [*:0]const u8) ![]const [*:0]const u8 {
    const base = try insOf(alloc, a_ins, b_ins);
    const out = try alloc.alloc([*:0]const u8, base.len + 1);
    @memcpy(out[0..base.len], base);
    out[base.len] = grid_input;
    return out;
}

/// `source` reading the 32-byte `HorizontalGridParams` constant buffer (`hgrid_raw`) instead of
/// `FZ_AX..FZ_B_FIRST` function constants (`0` grid FCs, `0` arena bytes, single PSO across grid widths).
pub fn sourceHorizontal(alloc: std.mem.Allocator, a: SourcePart, b: SourcePart) ![:0]u8 {
    const body = try source(alloc, a, b);
    defer alloc.free(body);
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(alloc);
    for (grid_ints, 0..) |name, i| try out.print(alloc, "const int {s} = int({s}[{d}]);\n", .{ name, horizontal_grid_input, i });
    try out.appendSlice(alloc, body);
    return out.toOwnedSliceSentinel(alloc, 0);
}

/// `insOf` with the 32-byte `HorizontalGridParams` (`hgrid_raw`) input last.
pub fn insOfHorizontal(alloc: std.mem.Allocator, a_ins: []const [*:0]const u8, b_ins: []const [*:0]const u8) ![]const [*:0]const u8 {
    const base = try insOf(alloc, a_ins, b_ins);
    const out = try alloc.alloc([*:0]const u8, base.len + 1);
    @memcpy(out[0..base.len], base);
    out[base.len] = horizontal_grid_input;
    return out;
}

test "fuse_source: HorizontalGrid 32 B layout, assertSameThreads, and sourceHorizontal" {
    const t = std.testing;
    comptime assertSameThreads(32, 32);
    comptime assertSameThreads(128, 128);
    try t.expectEqual(@as(usize, 32), @sizeOf(HorizontalGrid));
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const ins = try insOfHorizontal(a, &.{"x"}, &.{"y"});
    try t.expectEqual(@as(usize, 3), ins.len);
    try t.expectEqualStrings("hgrid_raw", std.mem.span(ins[2]));
    const src = try sourceHorizontal(
        a,
        .{ .ints = &.{}, .body = "out[0] = x[0];", .ins = &.{"x"}, .outs = &.{"out"} },
        .{ .ints = &.{}, .body = "out[0] = y[0];", .ins = &.{"y"}, .outs = &.{"out"} },
    );
    try t.expect(std.mem.indexOf(u8, src, "const int FZ_AX = int(hgrid_raw[0]);") != null);
    try t.expect(std.mem.indexOf(u8, src, "const int FZ_B_FIRST = int(hgrid_raw[6]);") != null);
}
