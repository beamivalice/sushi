const std = @import("std");
const ablation = @import("ablation.zig");
const transfer = @import("cache_transfer.zig");
const log = @import("log.zig");

pub const Paths = struct {
    internal_key_file: ?[]const u8 = null,
    cache_transfer_key_file: ?[]const u8 = null,
    ablation_profiles_dir: ?[]const u8 = null,
    ablation_key_file: ?[]const u8 = null,
};

pub var paths: Paths = .{};

pub const Config = struct {
    internal: ?[32]u8 = null,
    transfer_key: ?transfer.TransferKey = null,
    profiles: ?ablation.Registry = null,

    pub fn load(a: std.mem.Allocator, io: std.Io, opts: Paths, serving: ?[]const u8) Config {
        var c: Config = .{};
        const internal = key(path(opts.internal_key_file, "SUSHI_INTERNAL_KEY_FILE"), "internal-mode");
        if (internal) |d| {
            if (transfer.TransferKey.init(d, serving, null)) |_| {
                c.internal = d;
            } else |_| log.warn("[internal-mode] disabled: serving key reused\n", .{});
        }
        if (key(path(opts.cache_transfer_key_file, "SUSHI_CACHE_TRANSFER_KEY_FILE"), "cache-transfer")) |d| {
            c.transfer_key = transfer.TransferKey.init(d, serving, internal) catch null;
            if (c.transfer_key == null) log.warn("[cache-transfer] disabled: credential reused\n", .{});
        }
        const profiles = path(opts.ablation_profiles_dir, "SUSHI_ABLATION_PROFILES_DIR");
        const secret = path(opts.ablation_key_file, "SUSHI_ABLATION_KEY_FILE");
        if (profiles != null or secret != null) {
            if (key(secret, "ABLATION-OFF")) |d| {
                if (profiles) |dir| c.profiles = ablation.Registry.load(a, io, dir, d) catch null;
            }
            if (c.profiles == null) log.warn("[ABLATION-OFF] profile directory or key unavailable\n", .{});
        }
        return c;
    }

    pub fn deinit(c: *Config) void {
        if (c.profiles) |*p| p.deinit();
        c.* = .{};
    }
};

fn path(explicit: ?[]const u8, env: [*:0]const u8) ?[]const u8 {
    return explicit orelse if (std.c.getenv(env)) |s| std.mem.span(s) else null;
}

fn key(p: ?[]const u8, tag: []const u8) ?[32]u8 {
    return ablation.loadKeyFile(p orelse return null) catch |err| {
        log.warn("[{s}] disabled: {s}\n", .{ tag, ablation.keyErrorReason(err) });
        return null;
    };
}

test "startup handles an unreadable key independently for each service" {
    const t = std.testing;
    const absent = "/no-such-sushi-config/key";
    var opts = Config.load(t.allocator, t.io, .{ .internal_key_file = absent, .cache_transfer_key_file = absent, .ablation_key_file = absent, .ablation_profiles_dir = absent }, null);
    defer opts.deinit();
    try t.expectEqual(null, opts.internal);
    try t.expectEqual(null, opts.transfer_key);
    try t.expectEqual(null, opts.profiles);
}

test "startup rejects shared serving and internal credentials at the file boundary" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const secret = "0123456789abcdef0123456789abcdef";
    try tmp.dir.writeFile(t.io, .{ .sub_path = "key", .data = secret });
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = buf[0..try tmp.dir.realPath(t.io, &buf)];
    const filename = try std.fmt.allocPrintSentinel(t.allocator, "{s}/key", .{root}, 0);
    defer t.allocator.free(filename);
    try t.expectEqual(@as(c_int, 0), std.c.chmod(filename, 0o600));
    const options: Paths = .{ .internal_key_file = filename, .cache_transfer_key_file = filename };
    var shared = Config.load(t.allocator, t.io, options, null);
    defer shared.deinit();
    try t.expect(shared.internal != null);
    try t.expect(shared.transfer_key == null);
    var serving = Config.load(t.allocator, t.io, options, secret);
    defer serving.deinit();
    try t.expect(serving.internal == null);
    try t.expect(serving.transfer_key == null);

    const transfer_secret = "independent-cache-transfer-secret-32bytes";
    try tmp.dir.writeFile(t.io, .{ .sub_path = "cache", .data = transfer_secret });
    const cache_path = try std.fmt.allocPrintSentinel(t.allocator, "{s}/cache", .{root}, 0);
    defer t.allocator.free(cache_path);
    try t.expectEqual(@as(c_int, 0), std.c.chmod(cache_path, 0o600));
    const separate: Paths = .{ .internal_key_file = filename, .cache_transfer_key_file = cache_path };
    var overlap = Config.load(t.allocator, t.io, separate, transfer_secret);
    defer overlap.deinit();
    try t.expect(overlap.internal != null and overlap.transfer_key == null);
    var independent = Config.load(t.allocator, t.io, separate, "third-secret");
    defer independent.deinit();
    try t.expect(independent.internal != null and independent.transfer_key != null);
}
