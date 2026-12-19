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
pub const key_version = "sushi-test-memo-v3\n";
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
    seed: u32 = 0,
    os_build: []const u8 = "",
    hw_id: []const u8 = "",
    home: ?[]const u8 = null,
    fixture_digest: [digest_len]u8,
    exe_digest: [digest_len]u8,
    metallib: MetallibState = .unset,
    mlx_version_digest: ?[digest_len]u8 = null,
    mlx_lib_digest: ?[digest_len]u8 = null,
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
    "_PACK",
    "_REF_DIR",
    "_SRC",
    "_CAPTURE",
    "_PLAN",
    "_BF16_DIR",
    "_WIKITEXT_DIR",
    "_SCANS",
    "_PROFILE",
    "_PREFIX_CACHE_DIR",
};

const relevant_env_prefixes = [_][]const u8{
    "SUSHI_",
    "MLX_",
    "MTL_",
    "METAL_",
    "JACCL_",
    "HF_",
    "XDG_",
    "QV_",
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
    if (std.mem.startsWith(u8, name, "DYLD_")) return true;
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
    var seed_buf: [4]u8 = undefined;
    std.mem.writeInt(u32, &seed_buf, inputs.seed, .little);
    updateLenPrefixed(&h, 'R', &seed_buf);
    updateLenPrefixed(&h, 'O', inputs.os_build);
    updateLenPrefixed(&h, 'W', inputs.hw_id);
    if (inputs.home) |home_dir| {
        updateLenPrefixed(&h, 'Q', home_dir);
    } else {
        h.update("Q0");
    }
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
    if (inputs.mlx_lib_digest) |d| {
        updateLenPrefixed(&h, 'K', &d);
    } else {
        h.update("K0");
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
/// symlink (including root or intermediate parent dirs, valid or dangling), unexpected entry kind,
/// or I/O error inside those trees.
pub fn hashFixtures(io: Io, gpa: Allocator, root: Io.Dir) ?[digest_len]u8 {
    var rel_paths: std.ArrayList([]const u8) = .empty;
    defer {
        for (rel_paths.items) |p| gpa.free(p);
        rel_paths.deinit(gpa);
    }

    if (ensureDirNotSymlinkOrAbsent(io, root, "tests/fixtures") catch return null) {
        collectFixtureFiles(io, gpa, root, "tests/fixtures", &rel_paths) catch return null;
    }
    if (ensureDirNotSymlinkOrAbsent(io, root, "src/encoder/calib") catch return null) {
        collectFixtureFiles(io, gpa, root, "src/encoder/calib", &rel_paths) catch return null;
    }
    if (ensureDirNotSymlinkOrAbsent(io, root, "src") catch return null) {
        collectSrcFixtureDirs(io, gpa, root, "src", &rel_paths) catch return null;
    }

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

/// Checks every path prefix of `rel_dir` without following symlinks.
/// Returns `false` only when absent (no symlink component), `true` when all components are real
/// directories, and errors (fail closed) on any symlink (valid or dangling), non-dir, or I/O error.
fn ensureDirNotSymlinkOrAbsent(io: Io, root: Io.Dir, rel_dir: []const u8) !bool {
    var start: usize = 0;
    while (start < rel_dir.len) {
        const slash = std.mem.indexOfScalarPos(u8, rel_dir, start, '/') orelse rel_dir.len;
        const prefix = rel_dir[0..slash];
        const st = root.statFile(io, prefix, .{ .follow_symlinks = false }) catch |err| switch (err) {
            error.FileNotFound => return false,
            else => return err,
        };
        if (st.kind != .directory) return error.UnsupportedFixtureEntry;
        start = slash + 1;
    }
    return true;
}

fn collectSrcFixtureDirs(io: Io, gpa: Allocator, root: Io.Dir, rel_dir: []const u8, out: *std.ArrayList([]const u8)) !void {
    var dir = root.openDir(io, rel_dir, .{ .iterate = true, .follow_symlinks = false }) catch |err| switch (err) {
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
    var dir = root.openDir(io, rel_dir, .{ .iterate = true, .follow_symlinks = false }) catch |err| switch (err) {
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

/// Depth cap for recursive `$HOME/.sushi/models` metadata hashing (covers nested packs and
/// `.dl/.cache` subdirs up to depth 7 while still catching symlink cycles fail-closed).
pub const max_models_depth: usize = 8;

/// Fast recursive metadata fingerprint of `$HOME/.sushi/models` (sorted `rel_path`, entry kind,
/// effective kind, and file `size`/`mtime`, following symlinks up to `max_models_depth`).
/// Returns `null` when absent; returns an error (fail-closed bypass) on broken symlinks, cycles,
/// depth > `max_models_depth`, or unexpected I/O errors.
pub fn hashModelsDirState(io: Io, gpa: Allocator, home: ?[]const u8) !?[digest_len]u8 {
    const hdir = home orelse return null;
    if (hdir.len == 0 or !std.fs.path.isAbsolute(hdir)) return null;

    var home_dir = Io.Dir.openDirAbsolute(io, hdir, .{}) catch |err| switch (err) {
        error.FileNotFound => return null,
        else => return err,
    };
    defer home_dir.close(io);

    // Check `.sushi` and `.sushi/models` without following symlinks first so a dangling root
    // symlink propagates an error (fail-closed bypass) instead of looking genuinely absent.
    for ([_][]const u8{ ".sushi", ".sushi/models" }) |sub_rel| {
        const lstat = home_dir.statFile(io, sub_rel, .{ .follow_symlinks = false }) catch |err| switch (err) {
            error.FileNotFound => return null,
            else => return err,
        };
        if (lstat.kind == .sym_link) {
            const target = try home_dir.statFile(io, sub_rel, .{ .follow_symlinks = true });
            if (target.kind != .directory) return error.NotDir;
        } else if (lstat.kind != .directory) {
            return error.NotDir;
        }
    }

    var dir = try home_dir.openDir(io, ".sushi/models", .{ .iterate = true, .follow_symlinks = true });
    defer dir.close(io);
    return try hashModelsDir(io, gpa, dir);
}

pub fn hashModelsDir(io: Io, gpa: Allocator, root: Io.Dir) ![digest_len]u8 {
    var h = Sha256.init(.{});
    h.update("sushi-models-dir-v2\n");
    try hashModelsTree(io, gpa, &h, root, "", 0);
    var out: [digest_len]u8 = undefined;
    h.final(&out);
    return out;
}

fn hashModelsTree(io: Io, gpa: Allocator, h: *Sha256, dir: Io.Dir, rel_prefix: []const u8, depth: usize) !void {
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

    for (entries.items) |entry| {
        const rel_path = if (rel_prefix.len == 0)
            try gpa.dupe(u8, entry.name)
        else
            try std.fmt.allocPrint(gpa, "{s}/{s}", .{ rel_prefix, entry.name });
        defer gpa.free(rel_path);

        const st = if (entry.kind == .sym_link or entry.kind == .file)
            try dir.statFile(io, entry.name, .{ .follow_symlinks = true })
        else
            null;
        const effective_kind = if (st) |s| s.kind else entry.kind;

        updateLenPrefixed(h, 'E', rel_path);
        h.update(&.{ @backingInt(entry.kind), @backingInt(effective_kind) });

        switch (effective_kind) {
            .file => {
                const file_st = st orelse try dir.statFile(io, entry.name, .{ .follow_symlinks = true });
                var meta_buf: [24]u8 = undefined;
                std.mem.writeInt(u64, meta_buf[0..8], file_st.size, .little);
                std.mem.writeInt(i128, meta_buf[8..24], file_st.mtime.nanoseconds, .little);
                h.update(&meta_buf);
            },
            .directory => {
                if (depth >= max_models_depth) return error.ModelsDirTooDeep;
                var sub = try dir.openDir(io, entry.name, .{ .iterate = true, .follow_symlinks = true });
                defer sub.close(io);
                try hashModelsTree(io, gpa, h, sub, rel_path, depth + 1);
            },
            else => {},
        }
    }
}

const max_mlx_lib_content_hash_bytes: u64 = 32 * 1024 * 1024;

/// Fingerprints `lib/mlx/lib/*` (sorted entry name, kind, size, mtime, and full SHA-256 content for
/// regular files `<= 32 MiB`, covering `libmlx.dylib`/`libmlxc.dylib`/`libjaccl.dylib` without
/// re-hashing the ~191 MiB `mlx.metallib` on every test step).
/// Returns `null` when `lib/mlx/lib` is absent; errors (fail closed) on broken symlinks or I/O errors.
pub fn hashMlxLibDir(io: Io, gpa: Allocator, base_dir: Io.Dir, rel_dir: []const u8) !?[digest_len]u8 {
    var dir = base_dir.openDir(io, rel_dir, .{ .iterate = true, .follow_symlinks = true }) catch |err| switch (err) {
        error.FileNotFound => return null,
        else => return err,
    };
    defer dir.close(io);

    const EntryMeta = struct {
        name: []const u8,
        kind: Io.File.Kind,

        fn lessThan(_: void, a: @This(), b: @This()) bool {
            return std.mem.order(u8, a.name, b.name) == .lt;
        }
    };
    var entries: std.ArrayList(EntryMeta) = .empty;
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
    std.mem.sort(EntryMeta, entries.items, {}, EntryMeta.lessThan);

    var h = Sha256.init(.{});
    h.update("sushi-mlx-lib-v1\n");
    for (entries.items) |entry| {
        updateLenPrefixed(&h, 'E', entry.name);
        h.update(&.{@backingInt(entry.kind)});
        const st = try dir.statFile(io, entry.name, .{ .follow_symlinks = true });
        h.update(&.{@backingInt(st.kind)});
        if (st.kind != .file) continue;
        var meta_buf: [24]u8 = undefined;
        std.mem.writeInt(u64, meta_buf[0..8], st.size, .little);
        std.mem.writeInt(i128, meta_buf[8..24], st.mtime.nanoseconds, .little);
        h.update(&meta_buf);
        if (st.size <= max_mlx_lib_content_hash_bytes) {
            var file = try dir.openFile(io, entry.name, .{});
            defer file.close(io);
            var fh = Sha256.init(.{});
            var rbuf: [64 * 1024]u8 = undefined;
            var reader = file.reader(io, &rbuf);
            while (true) {
                reader.interface.fillMore() catch |err| switch (err) {
                    error.EndOfStream => break,
                    error.ReadFailed => return reader.err orelse err,
                };
                const chunk = reader.interface.buffered();
                fh.update(chunk);
                reader.interface.tossBuffered();
            }
            var fdig: [digest_len]u8 = undefined;
            fh.final(&fdig);
            updateLenPrefixed(&h, 'C', &fdig);
        } else {
            h.update("C0");
        }
    }
    var out: [digest_len]u8 = undefined;
    h.final(&out);
    return out;
}

fn querySysctlString(name: [:0]const u8, buf: []u8) ?[]const u8 {
    if (comptime builtin.os.tag != .macos) return null;
    var len: usize = buf.len;
    if (std.c.sysctlbyname(name.ptr, buf.ptr, &len, null, 0) != 0) return null;
    if (len == 0) return null;
    const trimmed = std.mem.trimEnd(u8, buf[0..len], "\x00");
    if (trimmed.len == 0) return null;
    return trimmed;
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

pub const InputDigests = struct {
    exe_path: []const u8,
    exe_digest: [digest_len]u8,
    fixture_digest: [digest_len]u8,
    metallib_path: ?[]const u8,
    metallib: MetallibState,
    mlx_lib_path: []const u8 = "lib/mlx/lib",
    mlx_lib_digest: ?[digest_len]u8,
    home: ?[]const u8,
    models_dir_digest: ?[digest_len]u8,
};

fn optDigestEql(a: ?[digest_len]u8, b: ?[digest_len]u8) bool {
    if (a == null and b == null) return true;
    const x = a orelse return false;
    const y = b orelse return false;
    return std.mem.eql(u8, &x, &y);
}

fn metallibStateEql(a: MetallibState, b: MetallibState) bool {
    return switch (a) {
        .unset => b == .unset,
        .dev_null => b == .dev_null,
        .digest => |da| switch (b) {
            .digest => |db| std.mem.eql(u8, &da, &db),
            else => false,
        },
    };
}

/// Re-verifies every mutable on-disk input digest captured before tests ran, refusing to stamp
/// if any input changed or became unreadable mid-run.
pub fn verifyInputsUnchanged(io: Io, gpa: Allocator, base_dir: Io.Dir, expected: InputDigests) bool {
    const cur_exe = hashFile(io, expected.exe_path) catch return false;
    if (!std.mem.eql(u8, &cur_exe, &expected.exe_digest)) return false;

    const cur_fixture = hashFixtures(io, gpa, base_dir) orelse return false;
    if (!std.mem.eql(u8, &cur_fixture, &expected.fixture_digest)) return false;

    const cur_metallib: MetallibState = if (expected.metallib_path) |p| blk: {
        if (p.len == 0) break :blk .unset;
        if (std.mem.eql(u8, p, "/dev/null")) break :blk .dev_null;
        break :blk .{ .digest = hashFile(io, p) catch return false };
    } else .unset;
    if (!metallibStateEql(cur_metallib, expected.metallib)) return false;

    const cur_mlx_lib = hashMlxLibDir(io, gpa, base_dir, expected.mlx_lib_path) catch return false;
    if (!optDigestEql(cur_mlx_lib, expected.mlx_lib_digest)) return false;

    const cur_models = hashModelsDirState(io, gpa, expected.home) catch return false;
    if (!optDigestEql(cur_models, expected.models_dir_digest)) return false;

    return true;
}

pub const Memo = struct {
    step: []const u8,
    rel_path_buf: [128]u8,
    rel_path_len: usize,
    exe_digest: [digest_len]u8,
    fixture_digest: [digest_len]u8,
    metallib_path: ?[]const u8,
    metallib: MetallibState,
    mlx_lib_digest: ?[digest_len]u8,
    home: ?[]const u8,
    models_dir_digest: ?[digest_len]u8,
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

        var os_buf: [128]u8 = undefined;
        const os_build = querySysctlString("kern.osversion", &os_buf) orelse return null;
        var cpu_buf: [256]u8 = undefined;
        const cpu_brand = querySysctlString("machdep.cpu.brand_string", &cpu_buf) orelse return null;
        var model_buf: [128]u8 = undefined;
        const hw_model = querySysctlString("hw.model", &model_buf) orelse return null;
        var hw_buf: [385]u8 = undefined;
        const hw_id = std.fmt.bufPrint(&hw_buf, "{s}\x00{s}", .{ cpu_brand, hw_model }) catch return null;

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

        const mlx_lib_digest = hashMlxLibDir(io, gpa, Io.Dir.cwd(), "lib/mlx/lib") catch return null;

        const models_dir_digest = hashModelsDirState(io, gpa, home) catch return null;

        const key = computeKey(gpa, .{
            .step = step,
            .select = select,
            .filter = filter,
            .shard = shard,
            .seed = std.testing.random_seed,
            .os_build = os_build,
            .hw_id = hw_id,
            .home = home,
            .fixture_digest = fixture_digest,
            .exe_digest = exe_digest,
            .metallib = metallib,
            .mlx_version_digest = mlx_version_digest,
            .mlx_lib_digest = mlx_lib_digest,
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
            .exe_digest = exe_digest,
            .fixture_digest = fixture_digest,
            .metallib_path = metallib_path,
            .metallib = metallib,
            .mlx_lib_digest = mlx_lib_digest,
            .home = home,
            .models_dir_digest = models_dir_digest,
            .key = key,
            .hit = hit,
        };
    }

    pub fn recordPass(self: *const Memo, io: Io) void {
        var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
        defer arena.deinit();
        const gpa = arena.allocator();
        const exe_path = std.process.executablePathAlloc(io, gpa) catch return;
        const inputs: InputDigests = .{
            .exe_path = exe_path,
            .exe_digest = self.exe_digest,
            .fixture_digest = self.fixture_digest,
            .metallib_path = self.metallib_path,
            .metallib = self.metallib,
            .mlx_lib_digest = self.mlx_lib_digest,
            .home = self.home,
            .models_dir_digest = self.models_dir_digest,
        };
        if (!verifyInputsUnchanged(io, gpa, Io.Dir.cwd(), inputs)) return;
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
    const base_mlx_lib: [digest_len]u8 = @splat(9);
    const base_fix: [digest_len]u8 = @splat(6);
    const other_fix: [digest_len]u8 = @splat(7);
    const base_models: [digest_len]u8 = @splat(8);

    const base_in: KeyInputs = .{
        .step = "test-host-device",
        .select = "device.test.",
        .filter = "foo",
        .shard = "0/1",
        .seed = 0x1234,
        .os_build = "25A100",
        .hw_id = "Apple M5 Max\x00Mac17,6",
        .home = "/Users/alice",
        .fixture_digest = base_fix,
        .exe_digest = base_exe,
        .metallib = .{ .digest = base_mlib },
        .mlx_version_digest = base_mlx,
        .mlx_lib_digest = base_mlx_lib,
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
    mod.seed = 0x5678;
    try std.testing.expect(!std.mem.eql(u8, &base, &(try computeKey(gpa, mod))));

    mod = base_in;
    mod.os_build = "25B200";
    try std.testing.expect(!std.mem.eql(u8, &base, &(try computeKey(gpa, mod))));

    mod = base_in;
    mod.hw_id = "Apple M5 Ultra\x00Mac16,1";
    try std.testing.expect(!std.mem.eql(u8, &base, &(try computeKey(gpa, mod))));

    mod = base_in;
    mod.home = "/Users/bob";
    try std.testing.expect(!std.mem.eql(u8, &base, &(try computeKey(gpa, mod))));

    mod = base_in;
    mod.home = null;
    try std.testing.expect(!std.mem.eql(u8, &base, &(try computeKey(gpa, mod))));

    mod = base_in;
    mod.mlx_lib_digest = null;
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
        .{ .name = "DYLD_INSERT_LIBRARIES", .value = "/tmp/hook.dylib" },
        .{ .name = "DYLD_LIBRARY_PATH", .value = "/tmp/lib" },
        .{ .name = "FOO_PACK", .value = "/models/p" },
        .{ .name = "FOO_REF_DIR", .value = "/tmp/ref" },
        .{ .name = "FOO_SRC", .value = "/tmp/src" },
        .{ .name = "FOO_CAPTURE", .value = "/tmp/cap" },
        .{ .name = "FOO_PLAN", .value = "/tmp/plan" },
        .{ .name = "FOO_BF16_DIR", .value = "/tmp/bf16" },
        .{ .name = "FOO_WIKITEXT_DIR", .value = "/tmp/wt" },
        .{ .name = "FOO_SCANS", .value = "/tmp/scans" },
        .{ .name = "FOO_PROFILE", .value = "/tmp/prof" },
        .{ .name = "FOO_PREFIX_CACHE_DIR", .value = "/tmp/pc" },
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

test "hashFixtures fails closed on symlinked fixture root (valid and dangling)" {
    const io = std.testing.io;
    const gpa = std.testing.allocator;

    // Valid symlinked root directory.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try tmp.dir.createDirPath(io, "real_fixtures");
        try tmp.dir.createDirPath(io, "tests");
        try tmp.dir.writeFile(io, .{ .sub_path = "real_fixtures/a.bin", .data = "v1" });
        try tmp.dir.symLink(io, "../real_fixtures", "tests/fixtures", .{ .is_directory = true });
        try std.testing.expectEqual(@as(?[digest_len]u8, null), hashFixtures(io, gpa, tmp.dir));
    }

    // Dangling symlinked root directory.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try tmp.dir.createDirPath(io, "tests");
        try tmp.dir.symLink(io, "does_not_exist", "tests/fixtures", .{ .is_directory = true });
        try std.testing.expectEqual(@as(?[digest_len]u8, null), hashFixtures(io, gpa, tmp.dir));
    }
}

test "hashModelsDir tracks nested packs and symlinks and fails closed on broken links or depth overflow" {
    const io = std.testing.io;
    const gpa = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    try tmp.dir.createDirPath(io, "models/Qwen/Qwen3.8-Flash-Next");
    try tmp.dir.writeFile(io, .{ .sub_path = "models/Qwen/Qwen3.8-Flash-Next/config.json", .data = "{}" });

    var models_dir = try tmp.dir.openDir(io, "models", .{ .iterate = true });
    defer models_dir.close(io);
    const d1 = try hashModelsDir(io, gpa, models_dir);

    // Editing a nested depth-3 file invalidates the digest.
    try tmp.dir.writeFile(io, .{ .sub_path = "models/Qwen/Qwen3.8-Flash-Next/config.json", .data = "{\"a\":1}" });
    const d2 = try hashModelsDir(io, gpa, models_dir);
    try std.testing.expect(!std.mem.eql(u8, &d1, &d2));

    // Symlinked pack directory is followed and its target file edit invalidates the digest.
    try tmp.dir.createDirPath(io, "external_pack");
    try tmp.dir.writeFile(io, .{ .sub_path = "external_pack/config.json", .data = "v1" });
    try tmp.dir.symLink(io, "../external_pack", "models/LinkedPack", .{ .is_directory = true });
    const d3 = try hashModelsDir(io, gpa, models_dir);
    try std.testing.expect(!std.mem.eql(u8, &d2, &d3));

    try tmp.dir.writeFile(io, .{ .sub_path = "external_pack/config.json", .data = "v22" });
    const d4 = try hashModelsDir(io, gpa, models_dir);
    try std.testing.expect(!std.mem.eql(u8, &d3, &d4));

    // Broken symlink fails closed.
    try tmp.dir.symLink(io, "../missing_pack", "models/BrokenPack", .{ .is_directory = true });
    try std.testing.expectError(error.FileNotFound, hashModelsDir(io, gpa, models_dir));
    try tmp.dir.deleteFile(io, "models/BrokenPack");

    // Depth beyond max_models_depth fails closed (also catches symlink cycles).
    try tmp.dir.createDirPath(io, "models/d1/d2/d3/d4/d5/d6/d7/d8/d9");
    try std.testing.expectError(error.ModelsDirTooDeep, hashModelsDir(io, gpa, models_dir));
}

test "hashModelsDirState returns null when absent and fails closed on dangling root symlinks" {
    const io = std.testing.io;
    const gpa = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const home_path = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(home_path);

    // Genuinely absent `.sushi/models` returns null.
    try std.testing.expectEqual(@as(?[digest_len]u8, null), try hashModelsDirState(io, gpa, home_path));

    // Dangling `.sushi/models` symlink fails closed instead of returning null.
    try tmp.dir.createDirPath(io, ".sushi");
    try tmp.dir.symLink(io, "../does_not_exist", ".sushi/models", .{ .is_directory = true });
    try std.testing.expectError(error.FileNotFound, hashModelsDirState(io, gpa, home_path));

    // Dangling `.sushi` symlink fails closed too.
    try tmp.dir.deleteFile(io, ".sushi/models");
    try tmp.dir.deleteDir(io, ".sushi");
    try tmp.dir.symLink(io, "does_not_exist", ".sushi", .{ .is_directory = true });
    try std.testing.expectError(error.FileNotFound, hashModelsDirState(io, gpa, home_path));
}

test "isRelevantEnvName filters volatile runner controls and keeps test-behavior vars" {
    try std.testing.expect(isRelevantEnvName("MLX_ENABLE_TF32"));
    try std.testing.expect(isRelevantEnvName("MTL_SHADER_VALIDATION"));
    try std.testing.expect(isRelevantEnvName("METAL_CAPTURE_ENABLED"));
    try std.testing.expect(isRelevantEnvName("JACCL_COORDINATOR"));
    try std.testing.expect(isRelevantEnvName("HF_HOME"));
    try std.testing.expect(isRelevantEnvName("XDG_CACHE_HOME"));
    try std.testing.expect(isRelevantEnvName("QV_FOO"));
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

test "hashMlxLibDir tracks file metadata/content and fails closed on broken symlinks" {
    const io = std.testing.io;
    const gpa = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    try std.testing.expectEqual(@as(?[digest_len]u8, null), try hashMlxLibDir(io, gpa, tmp.dir, "lib/mlx/lib"));

    try tmp.dir.createDirPath(io, "lib/mlx/lib");
    try tmp.dir.writeFile(io, .{ .sub_path = "lib/mlx/lib/libmlx.dylib", .data = "v1" });
    const d1 = (try hashMlxLibDir(io, gpa, tmp.dir, "lib/mlx/lib")) orelse return error.MissingDigest;
    const d1_repeat = (try hashMlxLibDir(io, gpa, tmp.dir, "lib/mlx/lib")) orelse return error.MissingDigest;
    try std.testing.expectEqualSlices(u8, &d1, &d1_repeat);

    try tmp.dir.writeFile(io, .{ .sub_path = "lib/mlx/lib/libmlx.dylib", .data = "v2" });
    const d2 = (try hashMlxLibDir(io, gpa, tmp.dir, "lib/mlx/lib")) orelse return error.MissingDigest;
    try std.testing.expect(!std.mem.eql(u8, &d1, &d2));

    try tmp.dir.symLink(io, "missing.dylib", "lib/mlx/lib/broken.dylib", .{});
    try std.testing.expectError(error.FileNotFound, hashMlxLibDir(io, gpa, tmp.dir, "lib/mlx/lib"));
}

test "verifyInputsUnchanged detects mutation of exe, fixtures, metallib, mlx_lib, and models_dir" {
    const io = std.testing.io;
    const gpa = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const root_path = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(root_path);

    const exe_path = try std.fs.path.join(gpa, &.{ root_path, "test_exe" });
    defer gpa.free(exe_path);
    const mlib_path = try std.fs.path.join(gpa, &.{ root_path, "mlx.metallib" });
    defer gpa.free(mlib_path);
    const home_path = try std.fs.path.join(gpa, &.{ root_path, "home" });
    defer gpa.free(home_path);

    try tmp.dir.writeFile(io, .{ .sub_path = "test_exe", .data = "exe-v1" });
    try tmp.dir.writeFile(io, .{ .sub_path = "mlx.metallib", .data = "mlib-v1" });
    try tmp.dir.createDirPath(io, "lib/mlx/lib");
    try tmp.dir.writeFile(io, .{ .sub_path = "lib/mlx/lib/libmlx.dylib", .data = "dylib-v1" });
    try tmp.dir.createDirPath(io, "home/.sushi/models/pack");
    try tmp.dir.writeFile(io, .{ .sub_path = "home/.sushi/models/pack/config.json", .data = "{}" });
    try tmp.dir.createDirPath(io, "tests/fixtures");
    try tmp.dir.writeFile(io, .{ .sub_path = "tests/fixtures/sample.json", .data = "fix-v1" });

    const snap: InputDigests = .{
        .exe_path = exe_path,
        .exe_digest = try hashFile(io, exe_path),
        .fixture_digest = hashFixtures(io, gpa, tmp.dir) orelse return error.MissingFixtureDigest,
        .metallib_path = mlib_path,
        .metallib = .{ .digest = try hashFile(io, mlib_path) },
        .mlx_lib_digest = try hashMlxLibDir(io, gpa, tmp.dir, "lib/mlx/lib"),
        .home = home_path,
        .models_dir_digest = try hashModelsDirState(io, gpa, home_path),
    };

    try std.testing.expect(verifyInputsUnchanged(io, gpa, tmp.dir, snap));

    // Mutate exe.
    try tmp.dir.writeFile(io, .{ .sub_path = "test_exe", .data = "exe-v2" });
    try std.testing.expect(!verifyInputsUnchanged(io, gpa, tmp.dir, snap));
    try tmp.dir.writeFile(io, .{ .sub_path = "test_exe", .data = "exe-v1" });
    try std.testing.expect(verifyInputsUnchanged(io, gpa, tmp.dir, snap));

    // Mutate fixture.
    try tmp.dir.writeFile(io, .{ .sub_path = "tests/fixtures/sample.json", .data = "fix-v2" });
    try std.testing.expect(!verifyInputsUnchanged(io, gpa, tmp.dir, snap));
    try tmp.dir.writeFile(io, .{ .sub_path = "tests/fixtures/sample.json", .data = "fix-v1" });
    try std.testing.expect(verifyInputsUnchanged(io, gpa, tmp.dir, snap));

    // Mutate metallib.
    try tmp.dir.writeFile(io, .{ .sub_path = "mlx.metallib", .data = "mlib-v2" });
    try std.testing.expect(!verifyInputsUnchanged(io, gpa, tmp.dir, snap));
    try tmp.dir.writeFile(io, .{ .sub_path = "mlx.metallib", .data = "mlib-v1" });
    try std.testing.expect(verifyInputsUnchanged(io, gpa, tmp.dir, snap));

    // Mutate mlx_lib.
    try tmp.dir.writeFile(io, .{ .sub_path = "lib/mlx/lib/libmlx.dylib", .data = "dylib-v2" });
    try std.testing.expect(!verifyInputsUnchanged(io, gpa, tmp.dir, snap));
    try tmp.dir.writeFile(io, .{ .sub_path = "lib/mlx/lib/libmlx.dylib", .data = "dylib-v1" });
    try std.testing.expect(verifyInputsUnchanged(io, gpa, tmp.dir, snap));

    // Mutate models_dir.
    try tmp.dir.writeFile(io, .{ .sub_path = "home/.sushi/models/pack/config.json", .data = "{\"m\":1}" });
    try std.testing.expect(!verifyInputsUnchanged(io, gpa, tmp.dir, snap));
}
