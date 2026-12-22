//! Pure pack-update data types, revision comparisons, formatting helpers, and HF token
//! resolution shared across `pack_update.zig` (`host_http.o`) and `cli.zig`/`downloads.zig`
//! (`host_cli_ops.o`). Deliberately imports ZERO `std.http.Client` and holds ZERO globals.
const std = @import("std");
const io_util = @import("io_util.zig");

const Allocator = std.mem.Allocator;

pub const legacy_revision = "1.0";

/// One published pack: what `sushi pull` accepts for it and the repo it comes from.
pub const Known = struct {
    name: []const u8,
    tag: []const u8,
    repo: []const u8,
    is_default: bool,
};

/// The revision a `config.json` declares: `pack_revision.id`, else the legacy 1.0. Null when it is not JSON.
pub fn revisionOf(arena: Allocator, config_json: []const u8) ?[]const u8 {
    const Doc = struct { pack_revision: ?struct { id: []const u8 = "" } = null };
    const doc = std.json.parseFromSliceLeaky(Doc, arena, config_json, .{ .ignore_unknown_fields = true }) catch return null;
    const rev = doc.pack_revision orelse return legacy_revision;
    return if (rev.id.len == 0) legacy_revision else rev.id;
}

const max_segments = 8;

fn segments(text: []const u8, out: *[max_segments]u32) ?usize {
    if (text.len == 0) return null;
    var n: usize = 0;
    var it = std.mem.splitScalar(u8, text, '.');
    while (it.next()) |part| {
        if (n == max_segments) return null;
        out[n] = std.fmt.parseInt(u32, part, 10) catch return null;
        n += 1;
    }
    return n;
}

/// Dotted numbers compared segment by segment, a missing segment being 0. Null when either is not dotted numbers.
pub fn compareRevisions(a: []const u8, b: []const u8) ?std.math.Order {
    var sa: [max_segments]u32 = undefined;
    var sb: [max_segments]u32 = undefined;
    const na = segments(a, &sa) orelse return null;
    const nb = segments(b, &sb) orelse return null;
    for (0..@max(na, nb)) |i| {
        const x = if (i < na) sa[i] else 0;
        const y = if (i < nb) sb[i] else 0;
        if (x != y) return std.math.order(x, y);
    }
    return .eq;
}

pub const Target = struct {
    repo: []const u8,
    /// What follows `sushi pull`.
    pull: []const u8,
};

/// `repo` is the Hugging Face repo of the published pack, which the web page's Available list shows the update under.
pub const Available = struct { local: []const u8, latest: []const u8, command: []const u8, repo: []const u8 = "" };

pub const Status = union(enum) {
    unknown,
    current,
    available: Available,
};

/// The line `sushi list` prints for a pack with an update.
pub fn listLine(w: *std.Io.Writer, a: Available) std.Io.Writer.Error!void {
    try w.print("update available: {s} (you have {s}) — {s}\n", .{ a.latest, a.local, a.command });
}

/// `,"pack_update":{...}` for a `/v1/models` row's `meta`; empty unless an update exists.
pub fn metaFragment(w: *std.Io.Writer, st: Status) std.Io.Writer.Error!void {
    const a = switch (st) {
        .available => |a| a,
        else => return,
    };
    try w.writeAll(",\"pack_update\":");
    try std.json.Stringify.value(.{ .current = a.local, .latest = a.latest, .command = a.command, .repo = a.repo }, .{}, w);
}

/// The process environment a Hugging Face token is resolved from; a test passes its own.
pub const HfEnv = struct {
    token: ?[]const u8 = null,
    token_path: ?[]const u8 = null,
    hf_home: ?[]const u8 = null,
    home: ?[]const u8 = null,

    pub fn fromProcess() HfEnv {
        const get = struct {
            fn f(name: [:0]const u8) ?[]const u8 {
                return if (std.c.getenv(name.ptr)) |v| std.mem.span(v) else null;
            }
        }.f;
        return .{ .token = get("HF_TOKEN"), .token_path = get("HF_TOKEN_PATH"), .hf_home = get("HF_HOME"), .home = io_util.homeDir() };
    }
};

/// The token `sushi pull` and `sushi list` send: `HF_TOKEN`, else the file `hf auth login` wrote (`HF_TOKEN_PATH`,
/// else `$HF_HOME/token`, else `~/.cache/huggingface/token`; the first one set is the only one read). Blank is none.
pub fn resolveHfToken(allocator: Allocator, io: std.Io, env: HfEnv) !?[]u8 {
    if (env.token) |t| {
        const v = std.mem.trim(u8, t, " \t\r\n");
        if (v.len > 0) return try allocator.dupe(u8, v);
    }
    const path = (try hfTokenPath(allocator, env)) orelse return null;
    defer allocator.free(path);
    const raw = std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(4096)) catch return null;
    defer allocator.free(raw);
    const v = std.mem.trim(u8, raw, " \t\r\n");
    return if (v.len == 0) null else try allocator.dupe(u8, v);
}

fn hfTokenPath(allocator: Allocator, env: HfEnv) !?[]u8 {
    if (env.token_path) |p| if (p.len > 0) return try allocator.dupe(u8, p);
    if (env.hf_home) |h| if (h.len > 0) return try std.fmt.allocPrint(allocator, "{s}/token", .{h});
    const home = env.home orelse return null;
    if (home.len == 0) return null;
    return try std.fmt.allocPrint(allocator, "{s}/.cache/huggingface/token", .{home});
}
