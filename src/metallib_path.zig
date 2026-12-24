//! Where a running binary finds Sushi Cooler's `sushi.metallib`: one search, read by the stock kernel loader and by the
//! round-cost table's install stamp, so the stamp always names the library the engine loaded. Std only: the MLX-free
//! host tests reach it through `round_cost.zig`.

const std = @import("std");
const build_options = @import("build_options");
const expectError = @import("test_expect.zig").expectError;

pub const Error = error{MetallibNotFound};

/// The layouts a binary ships in, probed in order, relative to the binary's real directory: the release tarball and the
/// Homebrew keg (`lib/` beside it), a `zig build` install (`../lib/`), a flat copy beside it. A test binary run from the
/// Zig cache also probes the checkout's `zig-out/lib/`; a shipped binary never does.
pub const candidates = [_][]const u8{ "lib/sushi.metallib", "../lib/sushi.metallib", "sushi.metallib" } ++
    (if (build_options.test_seams) [_][]const u8{"../../../zig-out/lib/sushi.metallib"} else [_][]const u8{});

/// The candidates as one line, for the message a binary without its library logs.
pub const searched = blk: {
    var line: []const u8 = "";
    for (candidates, 0..) |c, i| line = line ++ (if (i > 0) ", " else "") ++ c;
    break :blk line;
};

/// `override` when set (`SUSHI_METALLIB`), else the first candidate that exists beside `exe_path`. Never `mlx.metallib`.
pub fn resolve(buf: []u8, exe_path: []const u8, override: ?[]const u8) Error![:0]const u8 {
    if (override) |p| if (p.len > 0) return std.fmt.bufPrintSentinel(buf, "{s}", .{p}, 0) catch error.MetallibNotFound;
    const dir = std.fs.path.dirname(exe_path) orelse return error.MetallibNotFound;
    inline for (candidates) |rel| {
        if (std.fmt.bufPrintSentinel(buf, "{s}/" ++ rel, .{dir}, 0)) |path| {
            if (std.c.access(path.ptr, std.c.F_OK) == 0) return path;
        } else |_| {}
    }
    return error.MetallibNotFound;
}

/// The real path of the image holding Sushi's code (a Homebrew `bin/` symlink resolves to its keg), into `buf`: the
/// `sushi` binary, or `libsushi_engine.dylib` inside a host, whose own executable is not ours.
pub fn imagePath(buf: *[std.fs.max_path_bytes]u8) ?[:0]const u8 {
    var info: std.c.dl_info = undefined;
    if (std.c.dladdr(@ptrCast(&imagePath), &info) == 0) return null;
    if (std.c.realpath(info.fname, buf)) |p| return std.mem.span(p);
    const s = std.mem.span(info.fname);
    if (s.len >= buf.len) return null;
    @memcpy(buf[0..s.len], s);
    buf[s.len] = 0;
    return buf[0..s.len :0];
}

/// This process's `sushi.metallib`: `SUSHI_METALLIB` (the build's test steps set it), else the search beside the image.
pub fn forThisProcess(buf: []u8) Error![:0]const u8 {
    const override: ?[]const u8 = if (std.c.getenv("SUSHI_METALLIB")) |v| std.mem.span(v) else null;
    if (override) |p| if (p.len > 0) return resolve(buf, "", p);
    var image_buf: [std.fs.max_path_bytes]u8 = undefined;
    return resolve(buf, imagePath(&image_buf) orelse return error.MetallibNotFound, null);
}

const testing = std.testing;

test "metallib path: every shipped layout resolves to sushi.metallib, an override wins, and mlx.metallib alone is refused" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = root_buf[0..try tmp.dir.realPath(io, &root_buf)];
    var exe_buf: [std.fs.max_path_bytes]u8 = undefined;
    var buf: [std.fs.max_path_bytes]u8 = undefined;

    try tmp.dir.createDirPath(io, "a/b/c/only_mlx/lib");
    try tmp.dir.writeFile(io, .{ .sub_path = "a/b/c/only_mlx/lib/mlx.metallib", .data = "mlx" });
    // Deep enough that a test binary's checkout probe (`../../../zig-out`) stays inside the temporary folder.
    const only_mlx = try std.fmt.bufPrint(&exe_buf, "{s}/a/b/c/only_mlx/sushi", .{root});
    try expectError(error.MetallibNotFound, resolve(&buf, only_mlx, null));
    try testing.expectEqualStrings("/custom/sushi.metallib", try resolve(&buf, only_mlx, "/custom/sushi.metallib"));

    const Layout = struct { dir: []const u8, file: []const u8, exe: []const u8, ends: []const u8 };
    for ([_]Layout{
        .{ .dir = "keg/lib", .file = "keg/lib/sushi.metallib", .exe = "keg/sushi", .ends = "/keg/lib/sushi.metallib" },
        .{ .dir = "dev/lib", .file = "dev/lib/sushi.metallib", .exe = "dev/bin/sushi", .ends = "/dev/bin/../lib/sushi.metallib" },
        .{ .dir = "flat", .file = "flat/sushi.metallib", .exe = "flat/sushi", .ends = "/flat/sushi.metallib" },
    }) |l| {
        try tmp.dir.createDirPath(io, l.dir);
        if (std.fs.path.dirname(l.exe)) |exe_dir| try tmp.dir.createDirPath(io, exe_dir);
        try tmp.dir.writeFile(io, .{ .sub_path = l.file, .data = "lib" });
        const exe = try std.fmt.bufPrint(&exe_buf, "{s}/{s}", .{ root, l.exe });
        try testing.expect(std.mem.endsWith(u8, try resolve(&buf, exe, null), l.ends));
    }

    // A tight buffer that fits the shorter flat candidate (`sushi.metallib`) must still resolve
    // instead of aborting early when longer earlier candidates (`lib/sushi.metallib`, `../lib/sushi.metallib`) overflow.
    const flat_exe = try std.fmt.bufPrint(&exe_buf, "{s}/flat/sushi", .{root});
    const exact_flat_len = root.len + "/flat/sushi.metallib".len + 1;
    var tight_buf: [std.fs.max_path_bytes]u8 = undefined;
    const resolved_flat = try resolve(tight_buf[0..exact_flat_len], flat_exe, null);
    try testing.expect(std.mem.endsWith(u8, resolved_flat, "/flat/sushi.metallib"));
}

test "metallib path: the image holding the code is the running test binary, by its real path" {
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const image = imagePath(&buf) orelse return error.NoImagePath;
    var raw: [std.fs.max_path_bytes]u8 = undefined;
    var n: u32 = raw.len;
    try testing.expectEqual(@as(c_int, 0), std.c._NSGetExecutablePath(&raw, &n));
    var real: [std.fs.max_path_bytes]u8 = undefined;
    const exe = std.mem.span(std.c.realpath(@ptrCast(&raw), &real) orelse return error.NoRealPath);
    try testing.expectEqualStrings(exe, image);
}
