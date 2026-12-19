//! CLI argument parsing and POSIX lock-path resolution for `litegpu-test`.
const std = @import("std");

pub const default_lock_path: []const u8 = "/tmp/sushi_litegpu.lock";

pub const ArchFilter = enum {
    all,
    shared,
    dsv41,
    qwen4,

    pub fn parse(raw: []const u8) ?ArchFilter {
        if (std.mem.eql(u8, raw, "all")) return .all;
        if (std.mem.eql(u8, raw, "shared")) return .shared;
        if (std.mem.eql(u8, raw, "dsv41")) return .dsv41;
        if (std.mem.eql(u8, raw, "qwen4")) return .qwen4;
        return null;
    }

    pub fn includes(self: ArchFilter, suite_name: []const u8) bool {
        if (self == .all) return true;
        return std.mem.eql(u8, @tagName(self), suite_name);
    }
};

pub const Options = struct {
    arch: ArchFilter = .all,
    filter: ?[]const u8 = null,
    list: bool = false,
    metallib: ?[]const u8 = null,
    default_metallib: ?[]const u8 = null,
    self_test: bool = false,
    no_test_cache: bool = false,
    help: bool = false,
};

pub const ParseError = error{
    UnknownFlag,
    MissingValue,
    InvalidArch,
};

pub const ParseOutcome = union(enum) {
    ok: Options,
    err: struct {
        code: ParseError,
        arg: []const u8,
    },
};

/// Parses `argv[1..]` into `Options`. Unknown arguments or malformed flag values fail loudly.
pub fn parseArgs(args: []const []const u8) ParseOutcome {
    var opts: Options = .{};
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-h")) {
            opts.help = true;
        } else if (std.mem.eql(u8, arg, "--list")) {
            opts.list = true;
        } else if (std.mem.eql(u8, arg, "--self-test")) {
            opts.self_test = true;
        } else if (std.mem.eql(u8, arg, "--no-test-cache")) {
            opts.no_test_cache = true;
        } else if (std.mem.startsWith(u8, arg, "--arch=")) {
            const val = arg["--arch=".len..];
            opts.arch = ArchFilter.parse(val) orelse return .{ .err = .{ .code = error.InvalidArch, .arg = val } };
        } else if (std.mem.eql(u8, arg, "--arch")) {
            i += 1;
            if (i >= args.len) return .{ .err = .{ .code = error.MissingValue, .arg = arg } };
            opts.arch = ArchFilter.parse(args[i]) orelse return .{ .err = .{ .code = error.InvalidArch, .arg = args[i] } };
        } else if (std.mem.startsWith(u8, arg, "--filter=")) {
            const val = arg["--filter=".len..];
            opts.filter = if (val.len > 0) val else null;
        } else if (std.mem.eql(u8, arg, "--filter")) {
            i += 1;
            if (i >= args.len) return .{ .err = .{ .code = error.MissingValue, .arg = arg } };
            opts.filter = if (args[i].len > 0) args[i] else null;
        } else if (std.mem.startsWith(u8, arg, "--metallib=")) {
            const val = arg["--metallib=".len..];
            if (val.len == 0) return .{ .err = .{ .code = error.MissingValue, .arg = arg } };
            opts.metallib = val;
        } else if (std.mem.eql(u8, arg, "--metallib")) {
            i += 1;
            if (i >= args.len) return .{ .err = .{ .code = error.MissingValue, .arg = arg } };
            if (args[i].len == 0) return .{ .err = .{ .code = error.MissingValue, .arg = arg } };
            opts.metallib = args[i];
        } else if (std.mem.startsWith(u8, arg, "--default-metallib=")) {
            const val = arg["--default-metallib=".len..];
            opts.default_metallib = if (val.len > 0) val else null;
        } else {
            return .{ .err = .{ .code = error.UnknownFlag, .arg = arg } };
        }
    }
    return .{ .ok = opts };
}

/// Resolves the flock serialization path from `SUSHI_LITEGPU_LOCK`.
/// Returns `null` when explicitly disabled (`"none"`).
pub fn resolveLockPath(env_raw: ?[]const u8) ?[]const u8 {
    const raw = env_raw orelse return default_lock_path;
    const trimmed = std.mem.trim(u8, raw, " \t\r\n");
    if (trimmed.len == 0) return default_lock_path;
    if (std.ascii.eqlIgnoreCase(trimmed, "none")) return null;
    return trimmed;
}

pub fn usageText() []const u8 {
    return
        \\Usage: litegpu-test [options]
        \\
        \\Pure-Metal, zero-MLX GPU shader correctness runner for Sushi Cooler.
        \\
        \\Options:
        \\  --arch=<all|shared|dsv41|qwen4>   Select suite(s) to run (default: all)
        \\  --filter=<substr>                 Run only tests whose full name contains <substr>
        \\  --metallib=<path>                 Explicit path to sushi.metallib (overrides SUSHI_METALLIB)
        \\  --list                            List all registered suites and tests without touching the GPU
        \\  --self-test                       Verify canary OOB guard catches intentional 1-byte OOB writes
        \\  --no-test-cache                   Bypass .zig-cache/test-results/ memoization (read and write)
        \\  --help, -h                        Show this help
        \\
        \\Environment:
        \\  SUSHI_METALLIB                    Path to sushi.metallib (overridden by --metallib)
        \\  SUSHI_LITEGPU_LOCK                POSIX flock path (default: /tmp/sushi_litegpu.lock; 'none' disables)
        \\  SUSHI_TEST_CACHE                  Set to 0 or false to bypass memoization
        \\
    ;
}

test "litegpu CLI parses arch, filter, list, metallib, self-test and rejects invalid args" {
    const t = std.testing;

    const r1 = parseArgs(&.{ "--arch=shared", "--filter=rows_nax", "--metallib=/tmp/x.metallib", "--list", "--self-test", "--no-test-cache" });
    switch (r1) {
        .ok => |o| {
            try t.expectEqual(ArchFilter.shared, o.arch);
            try t.expectEqualStrings("rows_nax", o.filter.?);
            try t.expectEqualStrings("/tmp/x.metallib", o.metallib.?);
            try t.expect(o.list);
            try t.expect(o.self_test);
            try t.expect(o.no_test_cache);
        },
        .err => return error.TestUnexpectedResult,
    }

    const r2 = parseArgs(&.{ "--arch", "all", "--filter", "gate", "--metallib", "a.metallib" });
    switch (r2) {
        .ok => |o| {
            try t.expectEqual(ArchFilter.all, o.arch);
            try t.expectEqualStrings("gate", o.filter.?);
            try t.expectEqualStrings("a.metallib", o.metallib.?);
        },
        .err => return error.TestUnexpectedResult,
    }

    switch (parseArgs(&.{"--bogus"})) {
        .ok => return error.TestUnexpectedResult,
        .err => |e| try t.expectEqual(error.UnknownFlag, e.code),
    }
    switch (parseArgs(&.{"--arch=nonexistent"})) {
        .ok => return error.TestUnexpectedResult,
        .err => |e| try t.expectEqual(error.InvalidArch, e.code),
    }
    switch (parseArgs(&.{"--metallib"})) {
        .ok => return error.TestUnexpectedResult,
        .err => |e| try t.expectEqual(error.MissingValue, e.code),
    }

    try t.expectEqualStrings(default_lock_path, resolveLockPath(null).?);
    try t.expectEqualStrings(default_lock_path, resolveLockPath("  ").?);
    try t.expect(resolveLockPath("none") == null);
    try t.expect(resolveLockPath("NONE") == null);
    try t.expectEqualStrings("/tmp/custom.lock", resolveLockPath("/tmp/custom.lock").?);
}
