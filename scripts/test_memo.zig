//! Step-level local result memoization for `scripts/test_runner.zig`.
//!
//! Stores a raw 32-byte SHA-256 cache-key digest under `.zig-cache/test-results/<step-name-hash>.stamp`.
//! Any missing, partial, corrupt, or mismatched stamp misses. Any bypass condition skips both reading
//! and writing the stamp (fail-closed) so `tests/gate.sh`, `[alone]` children, skipped steps, and
//! external model/fixture/kernel runs always execute normally.
const builtin = @import("builtin");
const std = @import("std");
const Allocator = std.mem.Allocator;
const Io = std.Io;
const Sha256 = std.crypto.hash.sha2.Sha256;

pub const stamp_dir = ".zig-cache/test-results";
pub const key_version = "sushi-test-memo-v2\n";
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
    fixture_digest: [digest_len]u8,
    exe_digest: [digest_len]u8,
    metallib: MetallibState = .unset,
    mlx_version_digest: ?[digest_len]u8 = null,
    models_dir_digest: ?[digest_len]u8 = null,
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
    "MTP_LMHEAD_TEST_FILE",
    "DSV41_TINY",
    "QWEN4_FIXTURE",
    "QWEN4_FIXTURE_BF16",
    "QWEN4_FIXTURE_VISION",
    "QWEN4_YARN_FIXTURES",
    "SUSHI_MODELS_DIR",
    "STEP5_REAL_SHARDS",
    "MIMO_PACK_REFERENCE",
    "MIMO_VISION_ORACLE",
    "MIMO_V2_MODEL",
    "MIMO_V2_SOURCE",
    "QWEN_MID_SYSTEM_MODEL_DIR",
    "SUSHI_ENCODER_REAL_MODEL",
    "SUSHI_MEMORY_AUDIT_MODEL",
    "SUSHI_TEMPLATE_ORACLE_DUMP",
};

const bypass_env_suffixes = [_][]const u8{
    "_TEST_MODEL",
    "_TEST_HF_MODEL",
    "_TEST_FILE",
    "_TINY",
    "_FIXTURE",
    "_FIXTURES",
    "_KERNEL_DIR",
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
    "MTP_",
};

pub fn isBypassEnvName(name: []const u8) bool {
    for (bypass_env_suffixes) |suffix| {
        if (std.mem.endsWith(u8, name, suffix)) return true;
    }
    if (std.mem.indexOf(u8, name, "_TINY_") != null) return true;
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

pub fn shouldBypass(env_pairs: []const EnvPair, disabled: bool) bool {
    if (disabled) return true;
    var has_step = false;
    for (env_pairs) |pair| {
        if (isBypassEnv(pair.name, pair.value)) return true;
        if (std.mem.eql(u8, pair.name, "SUSHI_TEST_STEP") and pair.value.len > 0) has_step = true;
    }
    return !has_step;
}

/// Only stamp a step when every selected test ran cleanly with zero failures, zero skips,
/// zero leaks, zero error logs, and `afterAll()` succeeded.
pub fn shouldStamp(
    ok: bool,
    any_bad: bool,
    skipped: usize,
    saw_query_metadata: bool,
    ran_tests: usize,
    expected_tests: usize,
) bool {
    return ok and !any_bad and skipped == 0 and saw_query_metadata and ran_tests == expected_tests;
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
    updateLenPrefixed(&h, 'X', &inputs.fixture_digest);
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
    if (inputs.models_dir_digest) |d| {
        updateLenPrefixed(&h, 'P', &d);
    } else {
        h.update("P0");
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

fn strLessThan(_: void, a: []const u8, b: []const u8) bool {
    return std.mem.order(u8, a, b) == .lt;
}

/// Live runtime SHA-256 over `tests/fixtures/**`, `src/encoder/calib/**`, and `src/**/fixtures/**`.
/// Mirrors `tests/lib/test_keys.py`'s `is_runtime_fixture`. Fails closed (returns `null`) on any
/// symlink or unexpected entry kind or I/O error inside those trees.
pub fn hashFixtures(io: Io, gpa: Allocator, root: Io.Dir) ?[digest_len]u8 {
    var rel_paths: std.ArrayList([]const u8) = .empty;
    defer {
        for (rel_paths.items) |p| gpa.free(p);
        rel_paths.deinit(gpa);
    }

    collectFixtureFiles(io, gpa, root, "tests/fixtures", &rel_paths) catch return null;
    collectFixtureFiles(io, gpa, root, "src/encoder/calib", &rel_paths) catch return null;
    collectSrcFixtureDirs(io, gpa, root, "src", &rel_paths) catch return null;

    std.mem.sort([]const u8, rel_paths.items, {}, strLessThan);

    var h = Sha256.init(.{});
    h.update("sushi-test-fixtures-v1\n");
    var buf: [64 * 1024]u8 = undefined;
    for (rel_paths.items) |rel| {
        const file = root.openFile(io, rel, .{}) catch return null;
        defer file.close(io);
        h.update(rel);
        h.update(&.{0});
        var reader = file.reader(io, &buf);
        var total: u64 = 0;
        while (true) {
            reader.interface.fillMore() catch |err| switch (err) {
                error.EndOfStream => break,
                error.ReadFailed => return null,
            };
            const chunk = reader.interface.buffered();
            h.update(chunk);
            total += chunk.len;
            reader.interface.tossBuffered();
        }
        var len_buf: [8]u8 = undefined;
        std.mem.writeInt(u64, &len_buf, total, .little);
        h.update(&len_buf);
    }
    var out: [digest_len]u8 = undefined;
    h.final(&out);
    return out;
}

fn collectSrcFixtureDirs(io: Io, gpa: Allocator, root: Io.Dir, rel_dir: []const u8, out: *std.ArrayList([]const u8)) !void {
    var dir = root.openDir(io, rel_dir, .{ .iterate = true }) catch |err| switch (err) {
        error.FileNotFound => return,
        else => return err,
    };
    defer dir.close(io);
    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        switch (entry.kind) {
            .directory => {
                const child_rel = try std.fmt.allocPrint(gpa, "{s}/{s}", .{ rel_dir, entry.name });
                defer gpa.free(child_rel);
                if (std.mem.eql(u8, entry.name, "fixtures")) {
                    try collectFixtureFiles(io, gpa, root, child_rel, out);
                } else {
                    try collectSrcFixtureDirs(io, gpa, root, child_rel, out);
                }
            },
            .sym_link => return error.UnsupportedFixtureEntry,
            else => {},
        }
    }
}

fn collectFixtureFiles(io: Io, gpa: Allocator, root: Io.Dir, rel_dir: []const u8, out: *std.ArrayList([]const u8)) !void {
    var dir = root.openDir(io, rel_dir, .{ .iterate = true }) catch |err| switch (err) {
        error.FileNotFound => return,
        else => return err,
    };
    defer dir.close(io);
    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        const child_rel = try std.fmt.allocPrint(gpa, "{s}/{s}", .{ rel_dir, entry.name });
        switch (entry.kind) {
            .directory => {
                defer gpa.free(child_rel);
                try collectFixtureFiles(io, gpa, root, child_rel, out);
            },
            .file => try out.append(gpa, child_rel),
            else => {
                gpa.free(child_rel);
                return error.UnsupportedFixtureEntry;
            },
        }
    }
}

/// Fast metadata fingerprint of `$HOME/.sushi/models` (pack directory names and direct child
/// entry names/kinds/sizes/mtimes) so installing or modifying a pack invalidates non-skipped tests.
/// Returns `null` when absent; returns an error (fail-closed bypass) on unexpected I/O errors.
pub fn hashModelsDirState(io: Io, gpa: Allocator, home: ?[]const u8) !?[digest_len]u8 {
    const hdir = home orelse return null;
    if (hdir.len == 0 or !std.fs.path.isAbsolute(hdir)) return null;
    const models_path = try std.fmt.allocPrint(gpa, "{s}/.sushi/models", .{hdir});
    defer gpa.free(models_path);

    var dir = Io.Dir.openDirAbsolute(io, models_path, .{ .iterate = true }) catch |err| switch (err) {
        error.FileNotFound => return null,
        else => return err,
    };
    defer dir.close(io);

    const DirEntry = struct {
        name: []const u8,
        kind: Io.File.Kind,

        fn lessThan(_: void, a: @This(), b: @This()) bool {
            return std.mem.order(u8, a.name, b.name) == .lt;
        }
    };

    var entries: std.ArrayList(DirEntry) = .empty;
    defer {
        for (entries.items) |e| gpa.free(e.name);
        entries.deinit(gpa);
    }
    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        try entries.append(gpa, .{
            .name = try gpa.dupe(u8, entry.name),
            .kind = entry.kind,
        });
    }
    std.mem.sort(DirEntry, entries.items, {}, DirEntry.lessThan);

    var h = Sha256.init(.{});
    h.update("sushi-models-dir-v1\n");
    for (entries.items) |entry| {
        updateLenPrefixed(&h, 'N', entry.name);
        h.update(&.{@backingInt(entry.kind)});
        if (entry.kind == .directory) {
            var sub = try dir.openDir(io, entry.name, .{ .iterate = true });
            defer sub.close(io);
            var sub_entries: std.ArrayList(DirEntry) = .empty;
            defer {
                for (sub_entries.items) |se| gpa.free(se.name);
                sub_entries.deinit(gpa);
            }
            var sit = sub.iterate();
            while (try sit.next(io)) |se| {
                try sub_entries.append(gpa, .{
                    .name = try gpa.dupe(u8, se.name),
                    .kind = se.kind,
                });
            }
            std.mem.sort(DirEntry, sub_entries.items, {}, DirEntry.lessThan);
            for (sub_entries.items) |se| {
                updateLenPrefixed(&h, 'C', se.name);
                h.update(&.{@backingInt(se.kind)});
                if (se.kind == .file) {
                    const st = try sub.statFile(io, se.name, .{});
                    var meta_buf: [24]u8 = undefined;
                    std.mem.writeInt(u64, meta_buf[0..8], st.size, .little);
                    std.mem.writeInt(i128, meta_buf[8..24], st.mtime.nanoseconds, .little);
                    h.update(&meta_buf);
                }
            }
        }
    }
    var out: [digest_len]u8 = undefined;
    h.final(&out);
    return out;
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

    pub fn init(io: Io, gpa: Allocator, environ: std.process.Environ, disabled: bool) ?Memo {
        if (disabled) return null;
        if (comptime std.process.Environ.Block != std.process.Environ.PosixBlock) return null;

        var all_env: std.ArrayList(EnvPair) = .empty;
        defer all_env.deinit(gpa);
        var extra_env: std.ArrayList(EnvPair) = .empty;
        defer extra_env.deinit(gpa);

        var step: []const u8 = "";
        var select: []const u8 = "";
        var filter: []const u8 = "";
        var shard: []const u8 = "";
        var metallib_path: ?[]const u8 = null;
        var home: ?[]const u8 = null;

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
            } else if (std.mem.eql(u8, pair.name, "SUSHI_METALLIB")) {
                metallib_path = pair.value;
            } else if (std.mem.eql(u8, pair.name, "HOME")) {
                home = pair.value;
            } else if (isRelevantEnvName(pair.name)) {
                extra_env.append(gpa, pair) catch return null;
            }
        }

        if (shouldBypass(all_env.items, disabled)) return null;

        const fixture_digest = hashFixtures(io, gpa, Io.Dir.cwd()) orelse return null;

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

        const models_dir_digest = hashModelsDirState(io, gpa, home) catch return null;

        const key = computeKey(gpa, .{
            .step = step,
            .select = select,
            .filter = filter,
            .shard = shard,
            .fixture_digest = fixture_digest,
            .exe_digest = exe_digest,
            .metallib = metallib,
            .mlx_version_digest = mlx_version_digest,
            .models_dir_digest = models_dir_digest,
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
    const base_fix: [digest_len]u8 = @splat(6);
    const other_fix: [digest_len]u8 = @splat(7);
    const base_models: [digest_len]u8 = @splat(8);

    const base_in: KeyInputs = .{
        .step = "test-host-device",
        .select = "device.test.",
        .filter = "foo",
        .shard = "0/1",
        .fixture_digest = base_fix,
        .exe_digest = base_exe,
        .metallib = .{ .digest = base_mlib },
        .mlx_version_digest = base_mlx,
        .models_dir_digest = base_models,
        .extra_env = &.{
            .{ .name = "MLX_ENABLE_TF32", .value = "1" },
            .{ .name = "SUSHI_M5_NAX_MIN_ROWS", .value = "8" },
        },
    };
    const base = try computeKey(gpa, base_in);

    var reordered = base_in;
    reordered.extra_env = &.{
        .{ .name = "SUSHI_M5_NAX_MIN_ROWS", .value = "8" },
        .{ .name = "MLX_ENABLE_TF32", .value = "1" },
    };
    try std.testing.expectEqualSlices(u8, &base, &(try computeKey(gpa, reordered)));

    var mod = base_in;
    mod.step = "test-host-webp";
    try std.testing.expect(!std.mem.eql(u8, &base, &(try computeKey(gpa, mod))));

    mod = base_in;
    mod.select = "other.test.";
    try std.testing.expect(!std.mem.eql(u8, &base, &(try computeKey(gpa, mod))));

    mod = base_in;
    mod.filter = "bar";
    try std.testing.expect(!std.mem.eql(u8, &base, &(try computeKey(gpa, mod))));

    mod = base_in;
    mod.shard = "1/2";
    try std.testing.expect(!std.mem.eql(u8, &base, &(try computeKey(gpa, mod))));

    mod = base_in;
    mod.fixture_digest = other_fix;
    try std.testing.expect(!std.mem.eql(u8, &base, &(try computeKey(gpa, mod))));

    mod = base_in;
    mod.exe_digest = other_exe;
    try std.testing.expect(!std.mem.eql(u8, &base, &(try computeKey(gpa, mod))));

    mod = base_in;
    mod.metallib = .{ .digest = other_mlib };
    try std.testing.expect(!std.mem.eql(u8, &base, &(try computeKey(gpa, mod))));

    mod = base_in;
    mod.metallib = .dev_null;
    try std.testing.expect(!std.mem.eql(u8, &base, &(try computeKey(gpa, mod))));

    mod = base_in;
    mod.metallib = .unset;
    try std.testing.expect(!std.mem.eql(u8, &base, &(try computeKey(gpa, mod))));

    mod = base_in;
    mod.mlx_version_digest = null;
    try std.testing.expect(!std.mem.eql(u8, &base, &(try computeKey(gpa, mod))));

    mod = base_in;
    mod.models_dir_digest = null;
    try std.testing.expect(!std.mem.eql(u8, &base, &(try computeKey(gpa, mod))));

    mod = base_in;
    mod.extra_env = &.{
        .{ .name = "MLX_ENABLE_TF32", .value = "0" },
        .{ .name = "SUSHI_M5_NAX_MIN_ROWS", .value = "8" },
    };
    try std.testing.expect(!std.mem.eql(u8, &base, &(try computeKey(gpa, mod))));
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

    try tmp.dir.writeFile(io, .{ .sub_path = rel, .data = expected[0 .. digest_len - 1] });
    try std.testing.expectEqual(@as(?[digest_len]u8, null), readStamp(io, tmp.dir, rel));

    try tmp.dir.writeFile(io, .{ .sub_path = rel, .data = "" });
    try std.testing.expectEqual(@as(?[digest_len]u8, null), readStamp(io, tmp.dir, rel));

    const too_long: [digest_len + 1]u8 = @splat(0xab);
    try tmp.dir.writeFile(io, .{ .sub_path = rel, .data = &too_long });
    try std.testing.expectEqual(@as(?[digest_len]u8, null), readStamp(io, tmp.dir, rel));

    var corrupt = expected;
    corrupt[0] ^= 0x01;
    try tmp.dir.writeFile(io, .{ .sub_path = rel, .data = &corrupt });
    const got_corrupt = readStamp(io, tmp.dir, rel) orelse return error.MissingStamp;
    try std.testing.expect(!std.mem.eql(u8, &expected, &got_corrupt));
}

test "shouldBypass fails closed on disable flag, test log, missing step, and external fixture/model overrides" {
    const base = [_]EnvPair{
        .{ .name = "SUSHI_TEST_STEP", .value = "test-host-device" },
    };
    try std.testing.expect(!shouldBypass(&base, false));
    try std.testing.expect(shouldBypass(&base, true));
    try std.testing.expect(shouldBypass(&.{}, false));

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
        .{ .name = "MTP_LMHEAD_TEST_FILE", .value = "/tmp/lmhead.bin" },
        .{ .name = "DSV41_TINY", .value = "/models/ds-tiny" },
        .{ .name = "QWEN4_FIXTURE", .value = "/models/qwen-fix" },
        .{ .name = "SUSHI_MODELS_DIR", .value = "/models" },
        .{ .name = "STEP5_BF16_TINY_MTP", .value = "/models/s5" },
        .{ .name = "CUSTOM_ARCH_TEST_MODEL", .value = "/models/custom" },
        .{ .name = "CUSTOM_TEST_FILE", .value = "/tmp/f" },
        .{ .name = "CUSTOM_TINY", .value = "/tmp/t" },
        .{ .name = "CUSTOM_FIXTURE", .value = "/tmp/fx" },
        .{ .name = "CUSTOM_KERNEL_DIR", .value = "/tmp/kd" },
    };
    for (bypass_cases) |extra| {
        const pair_list = [_]EnvPair{ base[0], extra };
        try std.testing.expect(shouldBypass(&pair_list, false));
    }

    const cache_on = [_]EnvPair{ base[0], .{ .name = "SUSHI_TEST_CACHE", .value = "1" } };
    try std.testing.expect(!shouldBypass(&cache_on, false));
}

test "shouldStamp refuses failed, skipped, incomplete, and crash-recovery runs" {
    try std.testing.expect(shouldStamp(true, false, 0, true, 5, 5));
    try std.testing.expect(!shouldStamp(false, false, 0, true, 5, 5));
    try std.testing.expect(!shouldStamp(true, true, 0, true, 5, 5));
    try std.testing.expect(!shouldStamp(true, false, 1, true, 5, 5));
    try std.testing.expect(!shouldStamp(true, false, 0, false, 5, 5));
    try std.testing.expect(!shouldStamp(true, false, 0, true, 4, 5));
}

test "hashFixtures tracks live edits and fails closed on symlinks" {
    const io = std.testing.io;
    const gpa = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    try tmp.dir.createDirPath(io, "tests/fixtures");
    try tmp.dir.createDirPath(io, "src/arch/fixtures");
    try tmp.dir.createDirPath(io, "src/encoder/calib");
    try tmp.dir.writeFile(io, .{ .sub_path = "tests/fixtures/a.bin", .data = "v1" });
    try tmp.dir.writeFile(io, .{ .sub_path = "src/arch/fixtures/b.json", .data = "{}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "src/encoder/calib/c.txt", .data = "calib" });

    const d1 = hashFixtures(io, gpa, tmp.dir) orelse return error.MissingDigest;
    const d1_repeat = hashFixtures(io, gpa, tmp.dir) orelse return error.MissingDigest;
    try std.testing.expectEqualSlices(u8, &d1, &d1_repeat);

    try tmp.dir.writeFile(io, .{ .sub_path = "tests/fixtures/a.bin", .data = "v2" });
    const d2 = hashFixtures(io, gpa, tmp.dir) orelse return error.MissingDigest;
    try std.testing.expect(!std.mem.eql(u8, &d1, &d2));

    try tmp.dir.symLink(io, "a.bin", "tests/fixtures/link.bin", .{});
    try std.testing.expectEqual(@as(?[digest_len]u8, null), hashFixtures(io, gpa, tmp.dir));
}

test "isRelevantEnvName filters volatile runner controls and keeps test-behavior vars" {
    try std.testing.expect(isRelevantEnvName("MLX_ENABLE_TF32"));
    try std.testing.expect(isRelevantEnvName("SUSHI_M5_NAX_MIN_ROWS"));
    try std.testing.expect(isRelevantEnvName("SUSHI_ENCODER_CPU_HESSIAN"));
    try std.testing.expect(isRelevantEnvName("SUSHI_TEST_FIXTURE_CUT"));
    try std.testing.expect(isRelevantEnvName("MTP_SOMETHING"));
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
