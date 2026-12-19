//! Fail-closed local result memoization for `litegpu-test`.
//!
//! Stores a raw 32-byte SHA-256 cache-key digest under `.zig-cache/test-results/litegpu-<hex>.stamp`.
//! Any missing, partial, oversized, corrupt, or mismatched stamp misses. Any bypass condition skips
//! both reading and writing the stamp (fail-closed), matching `scripts/test_memo.zig`.
const builtin = @import("builtin");
const std = @import("std");
const Allocator = std.mem.Allocator;
const Io = std.Io;
const Sha256 = std.crypto.hash.sha2.Sha256;

pub const stamp_dir = ".zig-cache/test-results";
pub const key_version = "sushi-litegpu-memo-v1\n";
pub const digest_len = Sha256.digest_length;

pub const EnvPair = struct {
    name: []const u8,
    value: []const u8,

    fn lessThan(_: void, a: EnvPair, b: EnvPair) bool {
        const name_ord = std.mem.order(u8, a.name, b.name);
        if (name_ord != .eq) return name_ord == .lt;
        return std.mem.order(u8, a.value, b.value) == .lt;
    }
};

pub const KeyInputs = struct {
    arch: []const u8,
    filter: []const u8 = "",
    exe_digest: [digest_len]u8,
    metallib_digest: [digest_len]u8,
    extra_env: []const EnvPair = &.{},
};

pub const BypassOptions = struct {
    no_test_cache: bool = false,
    help: bool = false,
    list: bool = false,
    self_test: bool = false,
    metallib_override: ?[]const u8 = null,
    default_metallib: ?[]const u8 = null,
};

pub const InitOptions = struct {
    arch: []const u8,
    filter: ?[]const u8 = null,
    metallib_override: ?[]const u8 = null,
    default_metallib: ?[]const u8 = null,
    no_test_cache: bool = false,
    help: bool = false,
    list: bool = false,
    self_test: bool = false,
};

const relevant_env_prefixes = [_][]const u8{
    "MTL_",
    "METAL_",
    "SUSHI_",
};

pub fn isBypassEnv(name: []const u8, value: []const u8) bool {
    if (std.mem.eql(u8, name, "SUSHI_TEST_CACHE")) {
        return std.mem.eql(u8, value, "0") or std.mem.eql(u8, value, "false");
    }
    // `harness.zig:resolveMetallibPath` loads non-empty SUSHI_METALLIB instead of default_metallib.
    if (std.mem.eql(u8, name, "SUSHI_METALLIB")) {
        return value.len > 0;
    }
    return false;
}

pub fn isRelevantEnvName(name: []const u8) bool {
    if (std.mem.eql(u8, name, "SUSHI_LITEGPU_LOCK")) return false;
    if (std.mem.eql(u8, name, "SUSHI_TEST_CACHE")) return false;
    if (std.mem.eql(u8, name, "SUSHI_TEST_CACHE_VERBOSE")) return false;
    if (std.mem.eql(u8, name, "SUSHI_METALLIB")) return false;
    for (relevant_env_prefixes) |prefix| {
        if (std.mem.startsWith(u8, name, prefix)) return true;
    }
    return false;
}

pub fn shouldBypass(opts: BypassOptions, env_pairs: []const EnvPair) bool {
    if (opts.no_test_cache or opts.help or opts.list or opts.self_test) return true;
    if (opts.metallib_override != null) return true;
    const def_mlib = opts.default_metallib orelse return true;
    if (def_mlib.len == 0) return true;
    for (env_pairs) |pair| {
        if (isBypassEnv(pair.name, pair.value)) return true;
    }
    return false;
}

/// Only write a stamp when at least one test was selected, every test passed, and peak GPU buffer
/// usage stayed within budget.
pub fn shouldStamp(total_selected: usize, total_fail: usize, budget_ok: bool) bool {
    return total_selected > 0 and total_fail == 0 and budget_ok;
}

fn updateLenPrefixed(h: *Sha256, tag: u8, bytes: []const u8) void {
    h.update(&.{tag});
    var len_buf: [8]u8 = undefined;
    std.mem.writeInt(u64, &len_buf, @intCast(bytes.len), .little);
    h.update(&len_buf);
    h.update(bytes);
}

pub fn computeKey(gpa: Allocator, inputs: KeyInputs) Allocator.Error![digest_len]u8 {
    var h = Sha256.init(.{});
    h.update(key_version);
    updateLenPrefixed(&h, 'A', inputs.arch);
    updateLenPrefixed(&h, 'F', inputs.filter);
    updateLenPrefixed(&h, 'B', &inputs.exe_digest);
    updateLenPrefixed(&h, 'M', &inputs.metallib_digest);

    if (inputs.extra_env.len > 0) {
        const sorted = try gpa.dupe(EnvPair, inputs.extra_env);
        defer gpa.free(sorted);
        std.mem.sort(EnvPair, sorted, {}, EnvPair.lessThan);
        for (sorted) |pair| {
            updateLenPrefixed(&h, 'E', pair.name);
            updateLenPrefixed(&h, '=', pair.value);
        }
    }

    var out: [digest_len]u8 = undefined;
    h.final(&out);
    return out;
}

pub fn stampRelPath(buf: *[128]u8, arch: []const u8, filter: []const u8) []const u8 {
    var h = Sha256.init(.{});
    h.update("litegpu");
    updateLenPrefixed(&h, 'A', arch);
    updateLenPrefixed(&h, 'F', filter);
    var sel_hash: [digest_len]u8 = undefined;
    h.final(&sel_hash);
    const hex = std.fmt.bytesToHex(sel_hash, .lower);
    return std.fmt.bufPrint(buf, "{s}/litegpu-{s}.stamp", .{ stamp_dir, hex }) catch unreachable;
}

pub fn readStamp(io: Io, base_dir: Io.Dir, rel_path: []const u8) ?[digest_len]u8 {
    var file = base_dir.openFile(io, rel_path, .{}) catch return null;
    defer file.close(io);
    var raw: [digest_len + 1]u8 = undefined;
    var read_buf: [digest_len + 1]u8 = undefined;
    var reader = file.reader(io, &read_buf);
    const n = reader.interface.readSliceShort(&raw) catch return null;
    if (n != digest_len) return null;
    return raw[0..digest_len].*;
}

pub fn writeStamp(io: Io, base_dir: Io.Dir, rel_path: []const u8, digest: [digest_len]u8) !void {
    try base_dir.createDirPath(io, stamp_dir);
    var tmp_buf: [192]u8 = undefined;
    const pid = if (comptime builtin.os.tag == .macos or builtin.os.tag == .linux) std.c.getpid() else 0;
    const tmp_path = try std.fmt.bufPrint(&tmp_buf, "{s}.tmp.{d}", .{ rel_path, pid });
    errdefer base_dir.deleteFile(io, tmp_path) catch {};

    {
        const file = try base_dir.createFile(io, tmp_path, .{ .truncate = true });
        defer file.close(io);
        var write_buf: [digest_len]u8 = undefined;
        var writer = file.writer(io, &write_buf);
        try writer.interface.writeAll(&digest);
        try writer.interface.flush();
    }
    try base_dir.rename(tmp_path, base_dir, rel_path, io);
}

fn hashFile(io: Io, path: []const u8) ![digest_len]u8 {
    const file = if (std.fs.path.isAbsolute(path))
        try Io.Dir.openFileAbsolute(io, path, .{})
    else
        try Io.Dir.cwd().openFile(io, path, .{});
    defer file.close(io);

    var h = Sha256.init(.{});
    var buf: [64 * 1024]u8 = undefined;
    var reader = file.reader(io, &buf);
    while (true) {
        reader.interface.fillMore() catch |err| switch (err) {
            error.EndOfStream => break,
            error.ReadFailed => return reader.err orelse err,
        };
        const chunk = reader.interface.buffered();
        h.update(chunk);
        reader.interface.tossBuffered();
    }
    var out: [digest_len]u8 = undefined;
    h.final(&out);
    return out;
}

pub const Memo = struct {
    rel_path_buf: [128]u8,
    rel_path_len: usize,
    key: [digest_len]u8,
    hit: bool,

    pub fn init(io: Io, gpa: Allocator, environ: std.process.Environ, opts: InitOptions) ?Memo {
        if (comptime std.process.Environ.Block != std.process.Environ.PosixBlock) return null;

        const bypass_opts: BypassOptions = .{
            .no_test_cache = opts.no_test_cache,
            .help = opts.help,
            .list = opts.list,
            .self_test = opts.self_test,
            .metallib_override = opts.metallib_override,
            .default_metallib = opts.default_metallib,
        };
        if (shouldBypass(bypass_opts, &.{})) return null;

        var extra_env: std.ArrayList(EnvPair) = .empty;
        defer extra_env.deinit(gpa);

        for (environ.block.slice) |maybe_entry| {
            const entry = std.mem.span(maybe_entry orelse continue);
            const eq = std.mem.indexOfScalar(u8, entry, '=') orelse continue;
            const pair: EnvPair = .{ .name = entry[0..eq], .value = entry[eq + 1 ..] };
            if (isBypassEnv(pair.name, pair.value)) return null;
            if (isRelevantEnvName(pair.name)) {
                extra_env.append(gpa, pair) catch return null;
            }
        }

        const exe_path = std.process.executablePathAlloc(io, gpa) catch return null;
        defer gpa.free(exe_path);
        const exe_digest = hashFile(io, exe_path) catch return null;

        const metallib_path = opts.default_metallib orelse return null;
        const metallib_digest = hashFile(io, metallib_path) catch return null;

        const filter = opts.filter orelse "";
        const key = computeKey(gpa, .{
            .arch = opts.arch,
            .filter = filter,
            .exe_digest = exe_digest,
            .metallib_digest = metallib_digest,
            .extra_env = extra_env.items,
        }) catch return null;

        var rel_path_buf: [128]u8 = undefined;
        const rel_path = stampRelPath(&rel_path_buf, opts.arch, filter);
        const stored = readStamp(io, Io.Dir.cwd(), rel_path);
        const hit = if (stored) |s| std.mem.eql(u8, &s, &key) else false;

        return .{
            .rel_path_buf = rel_path_buf,
            .rel_path_len = rel_path.len,
            .key = key,
            .hit = hit,
        };
    }

    pub fn recordPass(self: *const Memo, io: Io) void {
        writeStamp(io, Io.Dir.cwd(), self.rel_path_buf[0..self.rel_path_len], self.key) catch {};
    }
};

test "litegpu memo computeKey reacts to exe, metallib, arch, filter, and MTL/METAL/SUSHI env" {
    const t = std.testing;
    const gpa = t.allocator;
    const base_exe: [digest_len]u8 = @splat(0x11);
    const other_exe: [digest_len]u8 = @splat(0x22);
    const base_mlib: [digest_len]u8 = @splat(0x33);
    const other_mlib: [digest_len]u8 = @splat(0x44);

    const base_in: KeyInputs = .{
        .arch = "all",
        .filter = "gemv",
        .exe_digest = base_exe,
        .metallib_digest = base_mlib,
        .extra_env = &.{
            .{ .name = "MTL_DEBUG_LAYER", .value = "0" },
            .{ .name = "METAL_DEVICE_WRAPPER_TYPE", .value = "0" },
            .{ .name = "SUSHI_FOO", .value = "1" },
        },
    };
    const base = try computeKey(gpa, base_in);

    // Env ordering must not affect the digest.
    var reordered = base_in;
    reordered.extra_env = &.{
        .{ .name = "SUSHI_FOO", .value = "1" },
        .{ .name = "MTL_DEBUG_LAYER", .value = "0" },
        .{ .name = "METAL_DEVICE_WRAPPER_TYPE", .value = "0" },
    };
    try t.expectEqualSlices(u8, &base, &(try computeKey(gpa, reordered)));

    var mod = base_in;
    mod.exe_digest = other_exe;
    try t.expect(!std.mem.eql(u8, &base, &(try computeKey(gpa, mod))));

    mod = base_in;
    mod.metallib_digest = other_mlib;
    try t.expect(!std.mem.eql(u8, &base, &(try computeKey(gpa, mod))));

    mod = base_in;
    mod.arch = "shared";
    try t.expect(!std.mem.eql(u8, &base, &(try computeKey(gpa, mod))));

    mod = base_in;
    mod.filter = "rope";
    try t.expect(!std.mem.eql(u8, &base, &(try computeKey(gpa, mod))));

    mod = base_in;
    mod.extra_env = &.{
        .{ .name = "MTL_DEBUG_LAYER", .value = "1" },
        .{ .name = "METAL_DEVICE_WRAPPER_TYPE", .value = "0" },
        .{ .name = "SUSHI_FOO", .value = "1" },
    };
    try t.expect(!std.mem.eql(u8, &base, &(try computeKey(gpa, mod))));

    mod = base_in;
    mod.extra_env = &.{
        .{ .name = "MTL_DEBUG_LAYER", .value = "0" },
        .{ .name = "METAL_DEVICE_WRAPPER_TYPE", .value = "1" },
        .{ .name = "SUSHI_FOO", .value = "1" },
    };
    try t.expect(!std.mem.eql(u8, &base, &(try computeKey(gpa, mod))));

    mod = base_in;
    mod.extra_env = &.{
        .{ .name = "MTL_DEBUG_LAYER", .value = "0" },
        .{ .name = "METAL_DEVICE_WRAPPER_TYPE", .value = "0" },
        .{ .name = "SUSHI_FOO", .value = "2" },
    };
    try t.expect(!std.mem.eql(u8, &base, &(try computeKey(gpa, mod))));

    try t.expect(isRelevantEnvName("MTL_SHADER_VALIDATION"));
    try t.expect(isRelevantEnvName("METAL_CAPTURE_ENABLED"));
    try t.expect(isRelevantEnvName("SUSHI_M5_NAX_MIN_ROWS"));
    try t.expect(!isRelevantEnvName("SUSHI_LITEGPU_LOCK"));
    try t.expect(!isRelevantEnvName("SUSHI_TEST_CACHE"));
    try t.expect(!isRelevantEnvName("SUSHI_TEST_CACHE_VERBOSE"));
    try t.expect(!isRelevantEnvName("SUSHI_METALLIB"));
    try t.expect(!isRelevantEnvName("PATH"));
}

test "litegpu memo stamp round-trip rejects missing, partial, oversized, and corrupt files" {
    const t = std.testing;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();

    var path_buf: [128]u8 = undefined;
    var other_buf: [128]u8 = undefined;
    const rel = stampRelPath(&path_buf, "all", "");
    const rel_shared = stampRelPath(&other_buf, "shared", "");
    try t.expect(!std.mem.eql(u8, rel, rel_shared));
    try t.expect(std.mem.startsWith(u8, rel, stamp_dir ++ "/litegpu-"));
    try t.expect(std.mem.endsWith(u8, rel, ".stamp"));

    const expected: [digest_len]u8 = @splat(0xcd);
    try t.expectEqual(@as(?[digest_len]u8, null), readStamp(io, tmp.dir, rel));

    try writeStamp(io, tmp.dir, rel, expected);
    const got = readStamp(io, tmp.dir, rel) orelse return error.MissingStamp;
    try t.expectEqualSlices(u8, &expected, &got);

    // Partial (31 bytes).
    try tmp.dir.writeFile(io, .{ .sub_path = rel, .data = expected[0 .. digest_len - 1] });
    try t.expectEqual(@as(?[digest_len]u8, null), readStamp(io, tmp.dir, rel));

    // Empty (0 bytes).
    try tmp.dir.writeFile(io, .{ .sub_path = rel, .data = "" });
    try t.expectEqual(@as(?[digest_len]u8, null), readStamp(io, tmp.dir, rel));

    // Oversized (33 bytes).
    const too_long: [digest_len + 1]u8 = @splat(0xcd);
    try tmp.dir.writeFile(io, .{ .sub_path = rel, .data = &too_long });
    try t.expectEqual(@as(?[digest_len]u8, null), readStamp(io, tmp.dir, rel));

    // Corrupt byte.
    var corrupt = expected;
    corrupt[0] ^= 0x01;
    try tmp.dir.writeFile(io, .{ .sub_path = rel, .data = &corrupt });
    const got_corrupt = readStamp(io, tmp.dir, rel) orelse return error.MissingStamp;
    try t.expect(!std.mem.eql(u8, &expected, &got_corrupt));
}

test "litegpu memo fails closed on bypass flags, env overrides, and failed/empty/over-budget runs" {
    const t = std.testing;
    const base_opts: BypassOptions = .{
        .default_metallib = "/abs/sushi.metallib",
    };

    try t.expect(!shouldBypass(base_opts, &.{}));
    try t.expect(!shouldBypass(base_opts, &.{.{ .name = "SUSHI_TEST_CACHE", .value = "1" }}));
    try t.expect(!shouldBypass(base_opts, &.{.{ .name = "SUSHI_METALLIB", .value = "" }}));

    try t.expect(shouldBypass(.{ .default_metallib = "/abs/sushi.metallib", .no_test_cache = true }, &.{}));
    try t.expect(shouldBypass(.{ .default_metallib = "/abs/sushi.metallib", .help = true }, &.{}));
    try t.expect(shouldBypass(.{ .default_metallib = "/abs/sushi.metallib", .list = true }, &.{}));
    try t.expect(shouldBypass(.{ .default_metallib = "/abs/sushi.metallib", .self_test = true }, &.{}));
    try t.expect(shouldBypass(.{ .default_metallib = "/abs/sushi.metallib", .metallib_override = "/tmp/x.metallib" }, &.{}));
    try t.expect(shouldBypass(.{ .default_metallib = null }, &.{}));
    try t.expect(shouldBypass(.{ .default_metallib = "" }, &.{}));

    try t.expect(shouldBypass(base_opts, &.{.{ .name = "SUSHI_TEST_CACHE", .value = "0" }}));
    try t.expect(shouldBypass(base_opts, &.{.{ .name = "SUSHI_TEST_CACHE", .value = "false" }}));
    try t.expect(shouldBypass(base_opts, &.{.{ .name = "SUSHI_METALLIB", .value = "/tmp/override.metallib" }}));

    try t.expect(shouldStamp(1, 0, true));
    try t.expect(shouldStamp(42, 0, true));
    try t.expect(!shouldStamp(0, 0, true));
    try t.expect(!shouldStamp(5, 1, true));
    try t.expect(!shouldStamp(5, 0, false));
}
