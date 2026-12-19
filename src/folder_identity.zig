//! The one identity of a model folder. Every comparison of two folders (the registry, the download queue, discovery,
//! `--model`) compares `FolderId`s, never path bytes: a trailing slash, `//`, `.`, a symlink and a case spelling
//! (APFS folds case) are all one folder, and only the filesystem knows that.
const std = @import("std");

pub const FolderId = struct {
    buf: [std.fs.max_path_bytes]u8 = undefined,
    len: usize = 0,

    /// Matches no folder, itself included: an entry built without registering has no identity.
    pub const unset: FolderId = .{};

    pub const Error = error{InvalidFolderPath};

    /// The canonical path the filesystem gives `path` (absolute, or relative to the working directory). A folder that
    /// does not exist yet (a download target) is its deepest existing ancestor's canonical path plus the missing
    /// names, spelled as given: nothing exists under another spelling, and it gets its identity once made.
    pub fn of(io: std.Io, path: []const u8) Error!FolderId {
        var id: FolderId = .{};
        if (std.Io.Dir.cwd().realPathFile(io, path, &id.buf)) |n| {
            id.len = n;
            return id;
        } else |_| {}

        // Resolve existing ancestor symlinks before collapsing `..` so `<root>/symlink_sub/../missing`
        // resolves to the symlink target's parent rather than `<root>/missing`.
        var cur_buf: [std.fs.max_path_bytes]u8 = undefined;
        var real_buf: [std.fs.max_path_bytes]u8 = undefined;
        var cur_len: usize = 0;
        var resolved_len: usize = 0;
        if (std.fs.path.isAbsolute(path)) {
            cur_buf[0] = '/';
            cur_len = 1;
            resolved_len = 1;
        } else {
            cur_len = std.Io.Dir.cwd().realPathFile(io, ".", &cur_buf) catch return error.InvalidFolderPath;
            if (cur_len == 0) return error.InvalidFolderPath;
            resolved_len = cur_len;
        }
        var it = std.mem.tokenizeScalar(u8, path, '/');
        while (it.next()) |name| {
            if (std.mem.eql(u8, name, ".")) continue;
            if (std.mem.eql(u8, name, "..")) {
                if (cur_len > 1) {
                    const trimmed = std.mem.trimEnd(u8, cur_buf[0..cur_len], "/");
                    if (std.mem.lastIndexOfScalar(u8, trimmed, '/')) |slash| {
                        cur_len = if (slash == 0) 1 else slash;
                    } else {
                        cur_len = 1;
                    }
                    if (cur_len < resolved_len) resolved_len = cur_len;
                }
                continue;
            }
            const prev_len = cur_len;
            const needs_slash = cur_len > 0 and cur_buf[cur_len - 1] != '/';
            const sep_len: usize = if (needs_slash) 1 else 0;
            if (cur_len + sep_len + name.len > cur_buf.len) return error.InvalidFolderPath;
            if (needs_slash) {
                cur_buf[cur_len] = '/';
                cur_len += 1;
            }
            @memcpy(cur_buf[cur_len..][0..name.len], name);
            cur_len += name.len;
            if (prev_len == resolved_len) {
                if (std.Io.Dir.cwd().realPathFile(io, cur_buf[0..cur_len], &real_buf)) |rn| {
                    if (rn == 0 or rn > cur_buf.len) return error.InvalidFolderPath;
                    @memcpy(cur_buf[0..rn], real_buf[0..rn]);
                    cur_len = rn;
                    resolved_len = rn;
                } else |_| {}
            }
        }
        if (cur_len > 1) cur_len = std.mem.trimEnd(u8, cur_buf[0..cur_len], "/").len;
        @memcpy(id.buf[0..cur_len], cur_buf[0..cur_len]);
        id.len = cur_len;
        return id;
    }

    pub fn bytes(self: *const FolderId) []const u8 {
        return self.buf[0..self.len];
    }

    pub fn eql(a: *const FolderId, b: *const FolderId) bool {
        return a.len != 0 and std.mem.eql(u8, a.bytes(), b.bytes());
    }
};

const testing = std.testing;

fn idAt(root: []const u8, comptime fmt: []const u8) !FolderId {
    var pb: [std.fs.max_path_bytes]u8 = undefined;
    return FolderId.of(testing.io, try std.fmt.bufPrint(&pb, fmt, .{root}));
}

test "FolderId: every spelling of one folder is one identity, and a missing folder keeps its tail" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "org/M");
    var rb: [std.fs.max_path_bytes]u8 = undefined;
    const root = rb[0..try tmp.dir.realPath(io, &rb)];
    const exact = try idAt(root, "{s}/org/M");
    inline for (.{ "{s}/org/M/", "{s}//org/M", "{s}/org/./M", "{s}/org/x/../M" }) |spelling| {
        const other = try idAt(root, spelling);
        try testing.expect(exact.eql(&other));
    }
    // A download target that is not there yet: the same names under the same canonical ancestor.
    const made = try idAt(root, "{s}//org/new/");
    var eb: [std.fs.max_path_bytes]u8 = undefined;
    try testing.expectEqualStrings(try std.fmt.bufPrint(&eb, "{s}/org/new", .{root}), made.bytes());
    try testing.expect(!exact.eql(&made));
    try testing.expect(!FolderId.unset.eql(&FolderId.unset));
}

test "FolderId: resolves existing symlink ancestor before collapsing .. in a missing tail" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "real/parent/sub");
    try tmp.dir.symLink(io, "real/parent/sub", "link_sub", .{ .is_directory = true });
    var rb: [std.fs.max_path_bytes]u8 = undefined;
    const root = rb[0..try tmp.dir.realPath(io, &rb)];

    const got = try idAt(root, "{s}/link_sub/../missing");
    var eb: [std.fs.max_path_bytes]u8 = undefined;
    try testing.expectEqualStrings(try std.fmt.bufPrint(&eb, "{s}/real/parent/missing", .{root}), got.bytes());
}
