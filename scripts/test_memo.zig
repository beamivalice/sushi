//! Step-level local result memoization for `scripts/test_runner.zig`.
//!
//! Stores a raw 32-byte SHA-256 cache-key digest under `.zig-cache/test-results/<step-name-hash>.stamp`.
//! Any missing, partial, corrupt, or mismatched stamp misses. Any bypass condition skips both reading
//! and writing the stamp (fail-closed) so `tests/gate.sh`, `[alone]` children, and external model or
//! fixture runs always execute normally.
const builtin = @import("builtin");
const std = @import("std");
const Allocator = std.mem.Allocator;
const Io = std.Io;
const Sha256 = std.crypto.hash.sha2.Sha256;

pub const stamp_dir = ".zig-cache/test-results";
pub const key_version = "sushi-test-memo-v1\n";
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

pub const MetallibState = union(enum) {
    unset,
    dev_null,
    digest: [digest_len]u8,
};

pub const KeyInputs = struct {
    step: []const u8,
    select: []const u8 = "",
    filter: []const u8 = "",
    shard: []const u8 = "",
    fixture_digest: []const u8 = "",
    exe_digest: [digest_len]u8,
    metallib: MetallibState = .unset,
    mlx_version_digest: ?[digest_len]u8 = null,
    extra_env: []const EnvPair = &.{},
};

const bypass_env_exact = [_][]const u8{
    "QWEN4_TEST_MODEL",
    "QWEN_PREPROCESS_FIXTURE",
    "SUSHI_TEST_MODEL",
    "DSV41_TEST_MODEL",
    "MISTRAL5_TEST_MODEL",
    "MLX_SERVE_KERNEL_DIR",
    "SUSHI_KERNEL_DIR",
};

const relevant_env_prefixes = [_][]const u8{
    "SUSHI_",
    "MLX_",
    "QWEN",
    "DSV41",
    "GLM",
    "MIMO",
    "HY4",
    "STEP5",
    "MISTRAL",
};

pub fn isBypassEnvName(name: []const u8) bool {
    if (std.mem.endsWith(u8, name, "_TEST_MODEL")) return true;
    for (bypass_env_exact) |exact| {
        if (std.mem.eql(u8, name, exact)) return true;
    }
    return false;
}

pub fn isBypassEnv(name: []const u8, value: []const u8) bool {
    if (std.mem.eql(u8, name, "SUSHI_TEST_CACHE")) {
        return std.mem.eql(u8, value, "0") or std.mem.eql(u8, value, "false");
    }
    if (std.mem.eql(u8, name, "SUSHI_TEST_LOG")) return true;
    if (std.mem.eql(u8, name, "SUSHI_FIXTURE_ENVS")) return value.len > 0;
    return isBypassEnvName(name);
}

pub fn isRelevantEnvName(name: []const u8) bool {
    if (std.mem.eql(u8, name, "SUSHI_TEST_SLOTS")) return false;
    if (std.mem.eql(u8, name, "SUSHI_TEST_LOG")) return false;
    if (std.mem.eql(u8, name, "SUSHI_TEST_CACHE")) return false;
    if (std.mem.eql(u8, name, "SUSHI_TEST_CACHE_VERBOSE")) return false;
    if (std.mem.eql(u8, name, "SUSHI_METALLIB")) return false;
    if (std.mem.eql(u8, name, "SUSHI_TEST_STEP")) return false;
    if (std.mem.eql(u8, name, "SUSHI_TEST_SELECT")) return false;
    if (std.mem.eql(u8, name, "SUSHI_TEST_FILTER")) return false;
    if (std.mem.eql(u8, name, "SUSHI_TEST_SHARD")) return false;
    if (std.mem.eql(u8, name, "SUSHI_TEST_FIXTURE_DIGEST")) return false;
    if (std.mem.startsWith(u8, name, "SUSHI_GATE_")) return false;
    for (relevant_env_prefixes) |prefix| {
        if (std.mem.startsWith(u8, name, prefix)) return true;
    }
    return false;
}

pub fn shouldBypass(env_pairs: []const EnvPair, alone_child: bool) bool {
    if (alone_child) return true;
    var has_step = false;
    var has_fixture_digest = false;
    for (env_pairs) |pair| {
        if (isBypassEnv(pair.name, pair.value)) return true;
        if (std.mem.eql(u8, pair.name, "SUSHI_TEST_STEP") and pair.value.len > 0) has_step = true;
        if (std.mem.eql(u8, pair.name, "SUSHI_TEST_FIXTURE_DIGEST") and pair.value.len > 0) has_fixture_digest = true;
    }
    return !has_step or !has_fixture_digest;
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
    updateLenPrefixed(&h, 'S', inputs.step);
    updateLenPrefixed(&h, 'L', inputs.select);
    updateLenPrefixed(&h, 'F', inputs.filter);
    updateLenPrefixed(&h, 'H', inputs.shard);
    updateLenPrefixed(&h, 'X', inputs.fixture_digest);
    updateLenPrefixed(&h, 'B', &inputs.exe_digest);
    switch (inputs.metallib) {
        .unset => h.update("M0"),
        .dev_null => h.update("MN"),
        .digest => |d| updateLenPrefixed(&h, 'D', &d),
    }
    if (inputs.mlx_version_digest) |d| {
        updateLenPrefixed(&h, 'V', &d);
    } else {
        h.update("V0");
    }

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

pub fn stampRelPath(buf: *[128]u8, step: []const u8) []const u8 {
    var step_hash: [digest_len]u8 = undefined;
    Sha256.hash(step, &step_hash, .{});
    const hex = std.fmt.bytesToHex(step_hash, .lower);
    return std.fmt.bufPrint(buf, "{s}/{s}.stamp", .{ stamp_dir, hex }) catch unreachable;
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
    step: []const u8,
    rel_path_buf: [128]u8,
    rel_path_len: usize,
    key: [digest_len]u8,
    hit: bool,

    pub fn init(io: Io, gpa: Allocator, environ: std.process.Environ, alone_child: bool) ?Memo {
        if (alone_child) return null;
        if (comptime std.process.Environ.Block != std.process.Environ.PosixBlock) return null;

        var all_env: std.ArrayList(EnvPair) = .empty;
        defer all_env.deinit(gpa);
        var extra_env: std.ArrayList(EnvPair) = .empty;
        defer extra_env.deinit(gpa);

        var step: []const u8 = "";
        var select: []const u8 = "";
        var filter: []const u8 = "";
        var shard: []const u8 = "";
        var fixture_digest: []const u8 = "";
        var metallib_path: ?[]const u8 = null;

        for (environ.block.slice) |maybe_entry| {
            const entry = std.mem.span(maybe_entry orelse continue);
            const eq = std.mem.indexOfScalar(u8, entry, '=') orelse continue;
            const pair: EnvPair = .{ .name = entry[0..eq], .value = entry[eq + 1 ..] };
            all_env.append(gpa, pair) catch return null;
            if (isBypassEnv(pair.name, pair.value)) return null;
            if (std.mem.eql(u8, pair.name, "SUSHI_TEST_STEP")) {
                step = pair.value;
            } else if (std.mem.eql(u8, pair.name, "SUSHI_TEST_SELECT")) {
                select = pair.value;
            } else if (std.mem.eql(u8, pair.name, "SUSHI_TEST_FILTER")) {
                filter = pair.value;
            } else if (std.mem.eql(u8, pair.name, "SUSHI_TEST_SHARD")) {
                shard = pair.value;
            } else if (std.mem.eql(u8, pair.name, "SUSHI_TEST_FIXTURE_DIGEST")) {
                fixture_digest = pair.value;
            } else if (std.mem.eql(u8, pair.name, "SUSHI_METALLIB")) {
                metallib_path = pair.value;
            } else if (isRelevantEnvName(pair.name)) {
                extra_env.append(gpa, pair) catch return null;
            }
        }

        if (shouldBypass(all_env.items, alone_child)) return null;

        const exe_path = std.process.executablePathAlloc(io, gpa) catch return null;
        defer gpa.free(exe_path);
        const exe_digest = hashFile(io, exe_path) catch return null;

        const metallib: MetallibState = if (metallib_path) |p| blk: {
            if (p.len == 0) break :blk .unset;
            if (std.mem.eql(u8, p, "/dev/null")) break :blk .dev_null;
            break :blk .{ .digest = hashFile(io, p) catch return null };
        } else .unset;

        const mlx_version_digest: ?[digest_len]u8 = hashFile(io, "lib/mlx/.version") catch |err| switch (err) {
            error.FileNotFound => null,
            else => return null,
        };

        const key = computeKey(gpa, .{
            .step = step,
            .select = select,
            .filter = filter,
            .shard = shard,
            .fixture_digest = fixture_digest,
            .exe_digest = exe_digest,
            .metallib = metallib,
            .mlx_version_digest = mlx_version_digest,
            .extra_env = extra_env.items,
        }) catch return null;

        var rel_path_buf: [128]u8 = undefined;
        const rel_path = stampRelPath(&rel_path_buf, step);
        const stored = readStamp(io, Io.Dir.cwd(), rel_path);
        const hit = if (stored) |s| std.mem.eql(u8, &s, &key) else false;

        return .{
            .step = step,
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

test "computeKey changes on every key field and ignores extra_env ordering" {
    const gpa = std.testing.allocator;
    const base_exe: [digest_len]u8 = @splat(1);
    const other_exe: [digest_len]u8 = @splat(2);
    const base_mlib: [digest_len]u8 = @splat(3);
    const other_mlib: [digest_len]u8 = @splat(4);
    const base_mlx: [digest_len]u8 = @splat(5);

    const base = try computeKey(gpa, .{
        .step = "test-host-device",
        .select = "device.test.",
        .filter = "foo",
        .shard = "0/1",
        .fixture_digest = "abc123",
        .exe_digest = base_exe,
        .metallib = .{ .digest = base_mlib },
        .mlx_version_digest = base_mlx,
        .extra_env = &.{
            .{ .name = "MLX_ENABLE_TF32", .value = "1" },
            .{ .name = "SUSHI_M5_NAX_MIN_ROWS", .value = "8" },
        },
    });

    // Exact match + reordered extra_env produces identical digest.
    const same_reordered = try computeKey(gpa, .{
        .step = "test-host-device",
        .select = "device.test.",
        .filter = "foo",
        .shard = "0/1",
        .fixture_digest = "abc123",
        .exe_digest = base_exe,
        .metallib = .{ .digest = base_mlib },
        .mlx_version_digest = base_mlx,
        .extra_env = &.{
            .{ .name = "SUSHI_M5_NAX_MIN_ROWS", .value = "8" },
            .{ .name = "MLX_ENABLE_TF32", .value = "1" },
        },
    });
    try std.testing.expectEqualSlices(u8, &base, &same_reordered);

    // Every single field change invalidates the key.
    try std.testing.expect(!std.mem.eql(u8, &base, &(try computeKey(gpa, .{
        .step = "test-host-webp",
        .select = "device.test.",
        .filter = "foo",
        .shard = "0/1",
        .fixture_digest = "abc123",
        .exe_digest = base_exe,
        .metallib = .{ .digest = base_mlib },
        .mlx_version_digest = base_mlx,
        .extra_env = &.{
            .{ .name = "MLX_ENABLE_TF32", .value = "1" },
            .{ .name = "SUSHI_M5_NAX_MIN_ROWS", .value = "8" },
        },
    }))));

    try std.testing.expect(!std.mem.eql(u8, &base, &(try computeKey(gpa, .{
        .step = "test-host-device",
        .select = "other.test.",
        .filter = "foo",
        .shard = "0/1",
        .fixture_digest = "abc123",
        .exe_digest = base_exe,
        .metallib = .{ .digest = base_mlib },
        .mlx_version_digest = base_mlx,
        .extra_env = &.{
            .{ .name = "MLX_ENABLE_TF32", .value = "1" },
            .{ .name = "SUSHI_M5_NAX_MIN_ROWS", .value = "8" },
        },
    }))));

    try std.testing.expect(!std.mem.eql(u8, &base, &(try computeKey(gpa, .{
        .step = "test-host-device",
        .select = "device.test.",
        .filter = "bar",
        .shard = "0/1",
        .fixture_digest = "abc123",
        .exe_digest = base_exe,
        .metallib = .{ .digest = base_mlib },
        .mlx_version_digest = base_mlx,
        .extra_env = &.{
            .{ .name = "MLX_ENABLE_TF32", .value = "1" },
            .{ .name = "SUSHI_M5_NAX_MIN_ROWS", .value = "8" },
        },
    }))));

    try std.testing.expect(!std.mem.eql(u8, &base, &(try computeKey(gpa, .{
        .step = "test-host-device",
        .select = "device.test.",
        .filter = "foo",
        .shard = "1/2",
        .fixture_digest = "abc123",
        .exe_digest = base_exe,
        .metallib = .{ .digest = base_mlib },
        .mlx_version_digest = base_mlx,
        .extra_env = &.{
            .{ .name = "MLX_ENABLE_TF32", .value = "1" },
            .{ .name = "SUSHI_M5_NAX_MIN_ROWS", .value = "8" },
        },
    }))));

    try std.testing.expect(!std.mem.eql(u8, &base, &(try computeKey(gpa, .{
        .step = "test-host-device",
        .select = "device.test.",
        .filter = "foo",
        .shard = "0/1",
        .fixture_digest = "def456",
        .exe_digest = base_exe,
        .metallib = .{ .digest = base_mlib },
        .mlx_version_digest = base_mlx,
        .extra_env = &.{
            .{ .name = "MLX_ENABLE_TF32", .value = "1" },
            .{ .name = "SUSHI_M5_NAX_MIN_ROWS", .value = "8" },
        },
    }))));

    try std.testing.expect(!std.mem.eql(u8, &base, &(try computeKey(gpa, .{
        .step = "test-host-device",
        .select = "device.test.",
        .filter = "foo",
        .shard = "0/1",
        .fixture_digest = "abc123",
        .exe_digest = other_exe,
        .metallib = .{ .digest = base_mlib },
        .mlx_version_digest = base_mlx,
        .extra_env = &.{
            .{ .name = "MLX_ENABLE_TF32", .value = "1" },
            .{ .name = "SUSHI_M5_NAX_MIN_ROWS", .value = "8" },
        },
    }))));

    try std.testing.expect(!std.mem.eql(u8, &base, &(try computeKey(gpa, .{
        .step = "test-host-device",
        .select = "device.test.",
        .filter = "foo",
        .shard = "0/1",
        .fixture_digest = "abc123",
        .exe_digest = base_exe,
        .metallib = .{ .digest = other_mlib },
        .mlx_version_digest = base_mlx,
        .extra_env = &.{
            .{ .name = "MLX_ENABLE_TF32", .value = "1" },
            .{ .name = "SUSHI_M5_NAX_MIN_ROWS", .value = "8" },
        },
    }))));

    try std.testing.expect(!std.mem.eql(u8, &base, &(try computeKey(gpa, .{
        .step = "test-host-device",
        .select = "device.test.",
        .filter = "foo",
        .shard = "0/1",
        .fixture_digest = "abc123",
        .exe_digest = base_exe,
        .metallib = .dev_null,
        .mlx_version_digest = base_mlx,
        .extra_env = &.{
            .{ .name = "MLX_ENABLE_TF32", .value = "1" },
            .{ .name = "SUSHI_M5_NAX_MIN_ROWS", .value = "8" },
        },
    }))));

    try std.testing.expect(!std.mem.eql(u8, &base, &(try computeKey(gpa, .{
        .step = "test-host-device",
        .select = "device.test.",
        .filter = "foo",
        .shard = "0/1",
        .fixture_digest = "abc123",
        .exe_digest = base_exe,
        .metallib = .unset,
        .mlx_version_digest = base_mlx,
        .extra_env = &.{
            .{ .name = "MLX_ENABLE_TF32", .value = "1" },
            .{ .name = "SUSHI_M5_NAX_MIN_ROWS", .value = "8" },
        },
    }))));

    try std.testing.expect(!std.mem.eql(u8, &base, &(try computeKey(gpa, .{
        .step = "test-host-device",
        .select = "device.test.",
        .filter = "foo",
        .shard = "0/1",
        .fixture_digest = "abc123",
        .exe_digest = base_exe,
        .metallib = .{ .digest = base_mlib },
        .mlx_version_digest = null,
        .extra_env = &.{
            .{ .name = "MLX_ENABLE_TF32", .value = "1" },
            .{ .name = "SUSHI_M5_NAX_MIN_ROWS", .value = "8" },
        },
    }))));

    try std.testing.expect(!std.mem.eql(u8, &base, &(try computeKey(gpa, .{
        .step = "test-host-device",
        .select = "device.test.",
        .filter = "foo",
        .shard = "0/1",
        .fixture_digest = "abc123",
        .exe_digest = base_exe,
        .metallib = .{ .digest = base_mlib },
        .mlx_version_digest = base_mlx,
        .extra_env = &.{
            .{ .name = "MLX_ENABLE_TF32", .value = "0" },
            .{ .name = "SUSHI_M5_NAX_MIN_ROWS", .value = "8" },
        },
    }))));
}

test "stamp round-trip rejects missing, partial, oversized, and corrupt files" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    var path_buf: [128]u8 = undefined;
    const rel = stampRelPath(&path_buf, "test-host-device");
    const expected: [digest_len]u8 = @splat(0xab);

    try std.testing.expectEqual(@as(?[digest_len]u8, null), readStamp(io, tmp.dir, rel));

    try writeStamp(io, tmp.dir, rel, expected);
    const got = readStamp(io, tmp.dir, rel) orelse return error.MissingStamp;
    try std.testing.expectEqualSlices(u8, &expected, &got);

    // Partial (31 bytes) rejected.
    try tmp.dir.writeFile(io, .{ .sub_path = rel, .data = expected[0 .. digest_len - 1] });
    try std.testing.expectEqual(@as(?[digest_len]u8, null), readStamp(io, tmp.dir, rel));

    // Empty rejected.
    try tmp.dir.writeFile(io, .{ .sub_path = rel, .data = "" });
    try std.testing.expectEqual(@as(?[digest_len]u8, null), readStamp(io, tmp.dir, rel));

    // Oversized (33 bytes) rejected.
    const too_long: [digest_len + 1]u8 = @splat(0xab);
    try tmp.dir.writeFile(io, .{ .sub_path = rel, .data = &too_long });
    try std.testing.expectEqual(@as(?[digest_len]u8, null), readStamp(io, tmp.dir, rel));

    // Corrupt (32 bytes, 1 bit flipped) does not match expected.
    var corrupt = expected;
    corrupt[0] ^= 0x01;
    try tmp.dir.writeFile(io, .{ .sub_path = rel, .data = &corrupt });
    const got_corrupt = readStamp(io, tmp.dir, rel) orelse return error.MissingStamp;
    try std.testing.expect(!std.mem.eql(u8, &expected, &got_corrupt));
}

test "shouldBypass fails closed on cache disable, test log, alone child, missing step/fixture, and model overrides" {
    const base = [_]EnvPair{
        .{ .name = "SUSHI_TEST_STEP", .value = "test-host-device" },
        .{ .name = "SUSHI_TEST_FIXTURE_DIGEST", .value = "0123abcd" },
    };
    try std.testing.expect(!shouldBypass(&base, false));
    try std.testing.expect(shouldBypass(&base, true));
    try std.testing.expect(shouldBypass(&.{.{ .name = "SUSHI_TEST_STEP", .value = "x" }}, false));
    try std.testing.expect(shouldBypass(&.{.{ .name = "SUSHI_TEST_FIXTURE_DIGEST", .value = "abc" }}, false));

    const bypass_cases = [_]EnvPair{
        .{ .name = "SUSHI_TEST_CACHE", .value = "0" },
        .{ .name = "SUSHI_TEST_CACHE", .value = "false" },
        .{ .name = "SUSHI_TEST_LOG", .value = "/tmp/tests.tsv" },
        .{ .name = "SUSHI_TEST_LOG", .value = "" },
        .{ .name = "SUSHI_FIXTURE_ENVS", .value = "FOO_DIR" },
        .{ .name = "QWEN4_TEST_MODEL", .value = "/models/qwen" },
        .{ .name = "QWEN_PREPROCESS_FIXTURE", .value = "/tmp/fix" },
        .{ .name = "SUSHI_TEST_MODEL", .value = "/models/s" },
        .{ .name = "DSV41_TEST_MODEL", .value = "/models/ds" },
        .{ .name = "MISTRAL5_TEST_MODEL", .value = "/models/m" },
        .{ .name = "MLX_SERVE_KERNEL_DIR", .value = "/tmp/k" },
        .{ .name = "SUSHI_KERNEL_DIR", .value = "/tmp/k" },
        .{ .name = "CUSTOM_ARCH_TEST_MODEL", .value = "/models/custom" },
    };
    for (bypass_cases) |extra| {
        const pair_list = [_]EnvPair{ base[0], base[1], extra };
        try std.testing.expect(shouldBypass(&pair_list, false));
    }

    // SUSHI_TEST_CACHE=1 does not bypass.
    const cache_on = [_]EnvPair{ base[0], base[1], .{ .name = "SUSHI_TEST_CACHE", .value = "1" } };
    try std.testing.expect(!shouldBypass(&cache_on, false));
}

test "isRelevantEnvName filters volatile runner controls and keeps test-behavior vars" {
    try std.testing.expect(isRelevantEnvName("MLX_ENABLE_TF32"));
    try std.testing.expect(isRelevantEnvName("SUSHI_M5_NAX_MIN_ROWS"));
    try std.testing.expect(isRelevantEnvName("SUSHI_ENCODER_CPU_HESSIAN"));
    try std.testing.expect(isRelevantEnvName("SUSHI_TEST_FIXTURE_CUT"));
    try std.testing.expect(!isRelevantEnvName("SUSHI_TEST_SLOTS"));
    try std.testing.expect(!isRelevantEnvName("SUSHI_TEST_CACHE"));
    try std.testing.expect(!isRelevantEnvName("SUSHI_TEST_CACHE_VERBOSE"));
    try std.testing.expect(!isRelevantEnvName("SUSHI_TEST_LOG"));
    try std.testing.expect(!isRelevantEnvName("SUSHI_GATE_ID"));
    try std.testing.expect(!isRelevantEnvName("SUSHI_TEST_STEP"));
    try std.testing.expect(!isRelevantEnvName("SUSHI_METALLIB"));
    try std.testing.expect(!isRelevantEnvName("PATH"));
    try std.testing.expect(!isRelevantEnvName("HOME"));
}
