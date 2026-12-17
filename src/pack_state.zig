//! What a pack folder is: the one reader of the pull's marker and record, and the one place the content rule lives.
//! Every decision (load gate, boot, discovery, `sushi list`, `sushi run`) asks `of` and nothing else. A pull verifies
//! every file's content before it renames it into place and writes its record last, so a record whose weights still
//! stat as they did then (`hf_pull.Seal`) seals the folder: no content is read to load it. Links no MLX.
const std = @import("std");
const hf_pull = @import("hf_pull.zig");
const ngram_header = @import("ngram_header.zig");
const engram_header = @import("engram_header.zig");

/// Present for the whole of a pull and removed only after the record is written: a refused request leaves no
/// `.partial`, so the files alone cannot tell an interrupted pull from a finished one.
pub const pull_marker = ".pull-incomplete";

pub const Kind = enum {
    /// The marker is there: a pull is running, stopped or failed, and the files are a mixture of revisions.
    pulling,
    /// A record seals the folder and every sealed weights file still stats as it did when the pull verified it.
    sealed,
    /// A record seals the folder, but a sealed file is missing or differs.
    changed,
    /// No marker and nothing sealing it (a hand copy, `hf download`, a converter's output, an older pull): the content
    /// rule decides.
    unsealed,
    /// No config.json, or no readable folder.
    not_a_pack,
};

pub const State = struct {
    kind: Kind,
    /// `unsealed` only: the content rule found the folder whole.
    whole: bool = false,
    reason_buf: [1024]u8 = undefined,
    reason_len: usize = 0,

    pub fn loadable(self: *const State) bool {
        return switch (self.kind) {
            .sealed => true,
            .unsealed => self.whole,
            .pulling, .changed, .not_a_pack => false,
        };
    }

    /// Why the folder cannot load, ending in what to do; empty when it can.
    pub fn reason(self: *const State) []const u8 {
        return self.reason_buf[0..self.reason_len];
    }

    /// The word `sushi list` prints for a pack that cannot load.
    pub fn label(self: *const State) []const u8 {
        return switch (self.kind) {
            .sealed => "sealed",
            .changed => "changed",
            .pulling => "partial",
            .unsealed => if (self.whole) "unsealed" else "partial",
            .not_a_pack => "not a pack",
        };
    }

    fn refuse(kind: Kind, comptime fmt: []const u8, args: anytype) State {
        var s: State = .{ .kind = kind };
        const text = std.fmt.bufPrint(&s.reason_buf, fmt, args) catch blk: {
            @memcpy(s.reason_buf[0..generic_reason.len], generic_reason);
            break :blk s.reason_buf[0..generic_reason.len];
        };
        s.reason_len = text.len;
        return s;
    }
};

const generic_reason = "this pack's files are not all there: resume it on Downloads, or run `sushi pull` for it again, then load it";
const redo = "resume it on Downloads, or run `sushi pull` for it again, then load it";

/// The state of the folder at `dir_path` (absolute, or relative to the working directory).
pub fn of(io: std.Io, dir_path: []const u8) State {
    var dir = std.Io.Dir.cwd().openDir(io, dir_path, .{ .iterate = true }) catch
        return State.refuse(.not_a_pack, "{s} is not a readable folder", .{dir_path});
    defer dir.close(io);
    return ofDir(io, dir, std.fs.path.basename(std.mem.trimEnd(u8, dir_path, "/")));
}

/// The repo a folder says it holds, whatever its state: the marker's text while a pull runs or has stopped (the pull
/// removes the record before it replaces files), else the record's. Null when the folder names none (a hand copy,
/// or a marker an older sushi wrote empty).
pub fn repoOf(arena: std.mem.Allocator, io: std.Io, dir_path: []const u8) ?[]const u8 {
    var dir = std.Io.Dir.cwd().openDir(io, dir_path, .{}) catch return null;
    defer dir.close(io);
    if (dir.readFileAlloc(io, pull_marker, arena, .limited(4096))) |text| {
        if (text.len > 0) return text;
    } else |_| {}
    return switch (hf_pull.readRecord(arena, io, dir)) {
        .present => |m| if (m.repo.len > 0) m.repo else null,
        .absent, .unreadable => null,
    };
}

/// The state of the open folder `dir` (opened for iteration), which `name` calls in its reasons.
pub fn ofDir(io: std.Io, dir: std.Io.Dir, name: []const u8) State {

    if (dir.statFile(io, pull_marker, .{})) |_| {
        return State.refuse(.pulling, "The last download or update of {s} did not finish, so its files are mixed: " ++ redo, .{name});
    } else |_| {}
    const config = dir.statFile(io, "config.json", .{}) catch return State.refuse(.not_a_pack, "{s} has no config.json", .{name});
    if (config.kind != .file) return State.refuse(.not_a_pack, "{s} has no config.json", .{name});

    var arena_state = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const record: ?hf_pull.Manifest = switch (hf_pull.readRecord(arena, io, dir)) {
        .absent => null,
        .unreadable => return State.refuse(.changed, "{s}: the pull's record (" ++ hf_pull.manifest_name ++ ") is unreadable or from a newer sushi: run `sushi pull <repo>` to re-verify", .{name}),
        .present => |m| m,
    };
    if (record) |m| {
        var sealed_rows: usize = 0;
        for (m.files) |f| {
            if (f.seal == null) continue;
            sealed_rows += 1;
            switch (hf_pull.sealCheck(io, dir, f)) {
                .holds => {},
                .missing => return State.refuse(.changed, "{s} is missing {s}, which its last pull verified: " ++ redo, .{ name, f.path }),
                .differs => if (!validSwappedNgramTable(io, arena, dir, f.path) and
                    !validSwappedEngramTable(io, arena, dir, f.path))
                    return State.refuse(.changed, "{s}/{s} was replaced or edited since its last pull verified it: " ++ redo, .{ name, f.path }),
            }
        }
        if (sealed_rows > 0) return .{ .kind = .sealed };
    }
    return unsealed(io, arena, dir, name, record);
}

/// A sealed `ngram_table.bin` may be replaced (or symlinked) with another valid table of any supported precision
/// (e.g. swapping a 16-bit BF16 table into a 4-bit STQ pack, or vice versa), provided its header and payload size
/// are intact. Missing, truncated, or malformed files are still refused.
fn validSwappedNgramTable(io: std.Io, arena: std.mem.Allocator, dir: std.Io.Dir, path: []const u8) bool {
    if (!std.mem.eql(u8, path, "ngram_table.bin")) return false;
    _ = ngram_header.validateFile(io, arena, dir, path) catch return false;
    return true;
}

fn validSwappedEngramTable(io: std.Io, arena: std.mem.Allocator, dir: std.Io.Dir, path: []const u8) bool {
    if (!std.mem.eql(u8, path, engram_header.file_name)) return false;
    _ = engram_header.validateFile(io, arena, dir, path) catch return false;
    return true;
}

/// The content rule: a config.json, every weights file the index names (else at least one top-level `.safetensors`),
/// a valid `engram_table.bin` whenever one is present, and no `.partial` of a file the folder needs.
fn unsealed(io: std.Io, arena: std.mem.Allocator, dir: std.Io.Dir, name: []const u8, record: ?hf_pull.Manifest) State {
    const has_engram = blk: {
        var it = dir.iterate();
        while (it.next(io) catch null) |e| {
            if (std.mem.eql(u8, e.name, engram_header.file_name)) break :blk true;
        }
        break :blk false;
    };
    if (has_engram) {
        _ = engram_header.validateFile(io, arena, dir, engram_header.file_name) catch
            return State.refuse(.unsealed, "{s}/" ++ engram_header.file_name ++ " is incomplete or unreadable: " ++ redo, .{name});
    }
    const indexed: ?[]const []const u8 = hf_pull.indexedFiles(arena, io, dir) catch |err| switch (err) {
        error.NoIndex => null,
        error.InvalidIndex => return State.refuse(.unsealed, "{s}'s " ++ hf_pull.weights_index_name ++ " is unreadable: " ++ redo, .{name}),
        error.OutOfMemory => return State.refuse(.unsealed, "{s} could not be read: out of memory", .{name}),
    };
    if (indexed) |files| {
        for (files) |f| {
            const st = dir.statFile(io, f, .{}) catch return State.refuse(.unsealed, "{s} is missing {s}, which its weights index names: " ++ redo, .{ name, f });
            if (st.kind != .file) return State.refuse(.unsealed, "{s} is missing {s}, which its weights index names: " ++ redo, .{ name, f });
        }
    } else if (!hasTopLevelWeights(io, dir)) {
        return State.refuse(.unsealed, "{s} has no weights (.safetensors file): " ++ redo, .{name});
    }
    if (unfinishedPartial(io, arena, dir, record, indexed)) |partial| {
        return State.refuse(.unsealed, "{s} holds {s}, an unfinished download: " ++ redo, .{ name, partial });
    }
    return .{ .kind = .unsealed, .whole = true };
}

fn hasTopLevelWeights(io: std.Io, dir: std.Io.Dir) bool {
    var it = dir.iterate();
    while (it.next(io) catch null) |e| {
        if (!std.mem.endsWith(u8, e.name, ".safetensors")) continue;
        // A shard may be a link (a Hugging Face cache snapshot): what it points at must be a file.
        const st = dir.statFile(io, e.name, .{}) catch continue;
        if (st.kind == .file) return true;
    }
    return false;
}

/// The first `.partial` (top level or one folder down, where `mtp/` pulls) that is not provably the leftover of a file
/// this revision does not have; null when there is none.
fn unfinishedPartial(io: std.Io, arena: std.mem.Allocator, dir: std.Io.Dir, record: ?hf_pull.Manifest, indexed: ?[]const []const u8) ?[]const u8 {
    var it = dir.iterate();
    while (it.next(io) catch null) |e| {
        switch (e.kind) {
            .file => if (blocks(e.name, record, indexed)) return arena.dupe(u8, e.name) catch e.name,
            .directory => {
                var sub = dir.openDir(io, e.name, .{ .iterate = true }) catch continue;
                defer sub.close(io);
                var sit = sub.iterate();
                while (sit.next(io) catch null) |se| {
                    if (se.kind != .file) continue;
                    const rel = std.fmt.allocPrint(arena, "{s}/{s}", .{ e.name, se.name }) catch continue;
                    if (blocks(rel, record, indexed)) return rel;
                }
            },
            else => {},
        }
    }
    return null;
}

fn blocks(rel: []const u8, record: ?hf_pull.Manifest, indexed: ?[]const []const u8) bool {
    if (!std.mem.endsWith(u8, rel, ".partial")) return false;
    const final = rel[0 .. rel.len - ".partial".len];
    if (record) |m| {
        for (m.files) |f| if (std.mem.eql(u8, f.path, final)) return true;
        return false;
    }
    if (indexed) |files| {
        if (!std.mem.endsWith(u8, final, ".safetensors")) return true;
        for (files) |f| if (std.mem.eql(u8, f, final)) return true;
        return false;
    }
    return true;
}

const testing = std.testing;

const Fixture = struct {
    tmp: testing.TmpDir,
    path: [:0]u8,

    fn init() !Fixture {
        var tmp = testing.tmpDir(.{ .iterate = true });
        errdefer tmp.cleanup();
        return .{ .tmp = tmp, .path = try tmp.dir.realPathFileAlloc(testing.io, ".", testing.allocator) };
    }

    fn deinit(self: *Fixture) void {
        testing.allocator.free(self.path);
        self.tmp.cleanup();
    }

    fn write(self: *Fixture, sub: []const u8, data: []const u8) !void {
        if (std.fs.path.dirname(sub)) |d| try self.tmp.dir.createDirPath(testing.io, d);
        try self.tmp.dir.writeFile(testing.io, .{ .sub_path = sub, .data = data });
    }

    fn state(self: *Fixture) State {
        return of(testing.io, self.path);
    }

    /// The record a finished pull writes for `rows` (config.json unsealed, each `.safetensors` sealed from disk).
    fn writeRecord(self: *Fixture, rows: []const []const u8, sealed: bool) !void {
        var files: [8]hf_pull.RepoFile = undefined;
        for (rows, 0..) |path, i| {
            const st = try self.tmp.dir.statFile(testing.io, path, .{});
            files[i] = .{ .path = @constCast(path), .size = st.size, .oid = @constCast("aa") };
            if (sealed and hf_pull.sealsPath(path)) files[i].seal = hf_pull.Seal.of(st);
        }
        try hf_pull.writeManifest(testing.allocator, testing.io, self.path, .{ .repo = "beamster/X", .files = files[0..rows.len] });
    }
};

test "pack state: a folder with weights and no marker or record is unsealed and loadable" {
    var fx = try Fixture.init();
    defer fx.deinit();
    try testing.expectEqual(Kind.not_a_pack, fx.state().kind);
    try fx.write("config.json", "{}");
    try testing.expect(!fx.state().loadable()); // config alone: no weights
    try fx.write("model.safetensors", "12345");
    const s = fx.state();
    try testing.expectEqual(Kind.unsealed, s.kind);
    try testing.expect(s.loadable());
    try testing.expectEqualStrings("", s.reason());
}

test "pack state: a folder's repo is the marker's text, else the record's, else none" {
    var fx = try Fixture.init();
    defer fx.deinit();
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    try fx.write("config.json", "{}");
    try fx.write("model.safetensors", "0123456789");
    try testing.expect(repoOf(arena, testing.io, fx.path) == null);
    try fx.writeRecord(&.{ "config.json", "model.safetensors" }, true);
    try testing.expectEqualStrings("beamster/X", repoOf(arena, testing.io, fx.path).?);
    try fx.write(pull_marker, "beamster/Y");
    try testing.expectEqualStrings("beamster/Y", repoOf(arena, testing.io, fx.path).?);
    try fx.write(pull_marker, "");
    try testing.expectEqualStrings("beamster/X", repoOf(arena, testing.io, fx.path).?);
}

test "pack state: the marker makes a folder pulling whatever else it holds" {
    var fx = try Fixture.init();
    defer fx.deinit();
    try fx.write("config.json", "{}");
    try fx.write("model.safetensors", "12345");
    try fx.writeRecord(&.{ "config.json", "model.safetensors" }, true);
    try fx.write(pull_marker, "");
    const s = fx.state();
    try testing.expectEqual(Kind.pulling, s.kind);
    try testing.expect(!s.loadable());
    try testing.expect(std.mem.indexOf(u8, s.reason(), "sushi pull") != null);
}

test "pack state: a .partial weights file leaves a folder partial, and a dropped file's orphan does not" {
    var fx = try Fixture.init();
    defer fx.deinit();
    try fx.write("config.json", "{}");
    try fx.write("model.safetensors.partial", "12");
    try testing.expect(!fx.state().loadable());
    try fx.write("model.safetensors", "12345");
    try testing.expect(!fx.state().loadable()); // no record, no index: any partial may be a shard in flight
    try fx.write("mtp/w.safetensors.partial", "1");
    try fx.tmp.dir.deleteFile(testing.io, "model.safetensors.partial");
    try testing.expect(!fx.state().loadable()); // one folder down counts too
    try fx.tmp.dir.deleteFile(testing.io, "mtp/w.safetensors.partial");
    try fx.write("dropped.safetensors.partial", "12");
    try fx.write("model.safetensors.index.json", "{\"weight_map\":{\"a\":\"model.safetensors\"}}");
    try testing.expect(fx.state().loadable()); // the index does not name it
    try fx.write("model-2.safetensors.partial", "1");
    try fx.write("model.safetensors.index.json", "{\"weight_map\":{\"a\":\"model.safetensors\",\"b\":\"model-2.safetensors\"}}");
    const s = fx.state();
    try testing.expect(!s.loadable()); // named, missing, and its partial is there
    try testing.expect(std.mem.indexOf(u8, s.reason(), "model-2.safetensors") != null);
}

test "pack state: a shard the index names must be there" {
    var fx = try Fixture.init();
    defer fx.deinit();
    try fx.write("config.json", "{}");
    try fx.write("a.safetensors", "1");
    try fx.write("model.safetensors.index.json", "{\"weight_map\":{\"x\":\"a.safetensors\",\"y\":\"b.safetensors\"}}");
    try testing.expect(!fx.state().loadable());
    try fx.write("b.safetensors", "2");
    try testing.expect(fx.state().loadable());
    try fx.write("model.safetensors.index.json", "nope");
    try testing.expect(!fx.state().loadable());
}

test "pack state: a record from before seals leaves the folder unsealed, and lists what its pull needed" {
    var fx = try Fixture.init();
    defer fx.deinit();
    try fx.write("config.json", "{}");
    try fx.write("model.safetensors", "12345");
    try fx.write("dropped.safetensors.partial", "12");
    try fx.writeRecord(&.{ "config.json", "model.safetensors" }, false);
    const s = fx.state();
    try testing.expectEqual(Kind.unsealed, s.kind);
    try testing.expect(s.loadable());
    try fx.write("config.json.partial", "{");
    try testing.expect(!fx.state().loadable()); // a listed file's partial is a pull still filling it
}

test "pack state: a sealed folder loads from stats alone and a hand edit of a small file never refuses it" {
    var fx = try Fixture.init();
    defer fx.deinit();
    try fx.write("config.json", "{}");
    try fx.write("tokenizer.json", "{}");
    try fx.write("model.safetensors", "12345");
    try fx.writeRecord(&.{ "config.json", "tokenizer.json", "model.safetensors" }, true);
    try fx.write("orphan.safetensors.partial", "1"); // a file the record does not list
    try testing.expectEqual(Kind.sealed, fx.state().kind);
    try fx.write("config.json", "{\"hand\":\"edited\"}");
    try fx.write("notes.txt", "mine");
    const s = fx.state();
    try testing.expectEqual(Kind.sealed, s.kind);
    try testing.expect(s.loadable());
}

test "pack state: a replaced or removed weights file reads changed and names the file" {
    var fx = try Fixture.init();
    defer fx.deinit();
    try fx.write("config.json", "{}");
    try fx.write("model.safetensors", "12345");
    try fx.writeRecord(&.{ "config.json", "model.safetensors" }, true);
    try fx.write("model.safetensors.new", "12345"); // same size, another file
    try fx.tmp.dir.rename("model.safetensors.new", fx.tmp.dir, "model.safetensors", testing.io);
    var s = fx.state();
    try testing.expectEqual(Kind.changed, s.kind);
    try testing.expect(!s.loadable());
    try testing.expect(std.mem.indexOf(u8, s.reason(), "model.safetensors") != null);
    try testing.expect(std.mem.indexOf(u8, s.reason(), "sushi pull") != null);
    try fx.tmp.dir.deleteFile(testing.io, "model.safetensors");
    s = fx.state();
    try testing.expectEqual(Kind.changed, s.kind);
    try testing.expect(std.mem.indexOf(u8, s.reason(), "missing") != null);
}

test "pack state: a record parses with and without seals, and a half-sealed row is refused" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const v1 = try hf_pull.parseManifest(arena.allocator(), "{\"version\":1,\"repo\":\"o/r\",\"files\":[{\"path\":\"m.safetensors\",\"size\":5,\"sha256\":\"aa\"}]}");
    try testing.expect(v1.files[0].seal == null);
    const v2 = try hf_pull.parseManifest(arena.allocator(), "{\"version\":2,\"files\":[{\"path\":\"m.safetensors\",\"size\":5,\"sha256\":\"aa\",\"inode\":7,\"mtime_ns\":9}]}");
    try testing.expectEqual(@as(u64, 7), v2.files[0].seal.?.inode);
    try testing.expectError(error.InvalidManifest, hf_pull.parseManifest(arena.allocator(), "{\"version\":2,\"files\":[{\"path\":\"m\",\"inode\":7}]}"));
}

test "pack state: a record that does not parse, or is from a newer sushi, reads changed and never the content rule" {
    var fx = try Fixture.init();
    defer fx.deinit();
    try fx.write("config.json", "{}");
    try fx.write("model.safetensors", "12345");
    try testing.expect(fx.state().loadable());
    for ([_][]const u8{ "nope", "{\"version\":3,\"files\":[]}", "{\"files\":[]}" }) |bytes| {
        try fx.write(hf_pull.manifest_name, bytes);
        const s = fx.state();
        try testing.expectEqual(Kind.changed, s.kind);
        try testing.expect(!s.loadable());
        try testing.expect(std.mem.indexOf(u8, s.reason(), "unreadable or from a newer sushi") != null);
        try testing.expect(std.mem.indexOf(u8, s.reason(), "sushi pull <repo>") != null);
    }
}

fn buildNgramTable(allocator: std.mem.Allocator, bf16: bool, rows: usize, dim: usize, truncate_bytes: usize) ![]u8 {
    var hdr_buf: [512]u8 = undefined;
    var payload_len: usize = 0;
    const hdr = if (bf16) blk: {
        payload_len = rows * dim * 2;
        break :blk try std.fmt.bufPrint(
            &hdr_buf,
            "{{\"__metadata__\":{{\"format\":\"mlx-serve-ngram\",\"bits\":\"16\",\"group_size\":\"0\"}},\"weight\":{{\"dtype\":\"BF16\",\"shape\":[{d},{d}],\"data_offsets\":[0,{d}]}}}}",
            .{ rows, dim, payload_len },
        );
    } else blk: {
        const gs: usize = 32;
        const wcols = (dim * 4) / 32;
        const scols = dim / gs;
        const w_bytes = rows * wcols * 4;
        const s_bytes = rows * scols * 2;
        const b_bytes = rows * scols * 2;
        payload_len = w_bytes + s_bytes + b_bytes;
        break :blk try std.fmt.bufPrint(
            &hdr_buf,
            "{{\"__metadata__\":{{\"format\":\"mlx-serve-ngram\",\"bits\":\"4\",\"group_size\":\"32\"}},\"weight\":{{\"dtype\":\"U32\",\"shape\":[{d},{d}],\"data_offsets\":[0,{d}]}},\"scales\":{{\"dtype\":\"BF16\",\"shape\":[{d},{d}],\"data_offsets\":[{d},{d}]}},\"biases\":{{\"dtype\":\"BF16\",\"shape\":[{d},{d}],\"data_offsets\":[{d},{d}]}}}}",
            .{ rows, wcols, w_bytes, rows, scols, w_bytes, w_bytes + s_bytes, rows, scols, w_bytes + s_bytes, payload_len },
        );
    };
    const total = 8 + hdr.len + payload_len - truncate_bytes;
    const out = try allocator.alloc(u8, total);
    std.mem.writeInt(u64, out[0..8], hdr.len, .little);
    @memcpy(out[8..][0..hdr.len], hdr);
    @memset(out[8 + hdr.len ..], 0);
    return out;
}

test "pack state: swapping a sealed ngram_table.bin with a valid BF16 or quantized table (file or symlink) stays loadable" {
    var fx = try Fixture.init();
    defer fx.deinit();
    const q4 = try buildNgramTable(testing.allocator, false, 4, 64, 0);
    defer testing.allocator.free(q4);
    const bf16 = try buildNgramTable(testing.allocator, true, 4, 64, 0);
    defer testing.allocator.free(bf16);

    try fx.write("config.json", "{}");
    try fx.write("model.safetensors", "12345");
    try fx.write("ngram_table.bin", q4);
    try fx.writeRecord(&.{ "config.json", "model.safetensors", "ngram_table.bin" }, true);
    try testing.expectEqual(Kind.sealed, fx.state().kind);

    // Replace sealed 4-bit ngram_table.bin with a valid 16-bit BF16 table (different size + inode).
    try fx.write("ngram_table.bin.bf16", bf16);
    try fx.tmp.dir.rename("ngram_table.bin.bf16", fx.tmp.dir, "ngram_table.bin", testing.io);
    try testing.expectEqual(Kind.sealed, fx.state().kind);
    try testing.expect(fx.state().loadable());

    // Symlink to an external valid BF16 table is also accepted.
    var ext = testing.tmpDir(.{});
    defer ext.cleanup();
    try ext.dir.writeFile(testing.io, .{ .sub_path = "ngram_table.bin", .data = bf16 });
    const ext_path = try ext.dir.realPathFileAlloc(testing.io, "ngram_table.bin", testing.allocator);
    defer testing.allocator.free(ext_path);
    try fx.tmp.dir.deleteFile(testing.io, "ngram_table.bin");
    try fx.tmp.dir.symLink(testing.io, ext_path, "ngram_table.bin", .{});
    try testing.expectEqual(Kind.sealed, fx.state().kind);
    try testing.expect(fx.state().loadable());

    // Swapping back from BF16 seal to a valid 4-bit table also stays loadable.
    try fx.writeRecord(&.{ "config.json", "model.safetensors", "ngram_table.bin" }, true);
    try fx.tmp.dir.deleteFile(testing.io, "ngram_table.bin");
    try fx.write("ngram_table.bin", q4);
    try testing.expectEqual(Kind.sealed, fx.state().kind);
    try testing.expect(fx.state().loadable());
}

test "pack state: truncated, corrupt, or missing ngram_table.bin and swapped weights shards are still refused" {
    var fx = try Fixture.init();
    defer fx.deinit();
    const q4 = try buildNgramTable(testing.allocator, false, 4, 64, 0);
    defer testing.allocator.free(q4);
    const bf16_ok = try buildNgramTable(testing.allocator, true, 4, 64, 0);
    defer testing.allocator.free(bf16_ok);
    const bf16_trunc = try buildNgramTable(testing.allocator, true, 4, 64, 1);
    defer testing.allocator.free(bf16_trunc);
    const q4_trunc = try buildNgramTable(testing.allocator, false, 4, 64, 1);
    defer testing.allocator.free(q4_trunc);

    try fx.write("config.json", "{}");
    try fx.write("model.safetensors", "12345");
    try fx.write("ngram_table.bin", q4);
    try fx.writeRecord(&.{ "config.json", "model.safetensors", "ngram_table.bin" }, true);

    // Truncated BF16 table (1 byte short) must be refused.
    try fx.write("ngram_table.bin.tmp", bf16_trunc);
    try fx.tmp.dir.rename("ngram_table.bin.tmp", fx.tmp.dir, "ngram_table.bin", testing.io);
    try testing.expectEqual(Kind.changed, fx.state().kind);
    try testing.expect(!fx.state().loadable());

    // Truncated 4-bit table must be refused.
    try fx.write("ngram_table.bin.tmp", q4_trunc);
    try fx.tmp.dir.rename("ngram_table.bin.tmp", fx.tmp.dir, "ngram_table.bin", testing.io);
    try testing.expectEqual(Kind.changed, fx.state().kind);

    // Arbitrary garbage in ngram_table.bin must be refused.
    try fx.write("ngram_table.bin.tmp", "not a valid ngram table");
    try fx.tmp.dir.rename("ngram_table.bin.tmp", fx.tmp.dir, "ngram_table.bin", testing.io);
    try testing.expectEqual(Kind.changed, fx.state().kind);

    // Dangling symlink must be refused as missing.
    try fx.tmp.dir.deleteFile(testing.io, "ngram_table.bin");
    try fx.tmp.dir.symLink(testing.io, "/nonexistent/ngram_table.bin", "ngram_table.bin", .{});
    const dangling = fx.state();
    try testing.expectEqual(Kind.changed, dangling.kind);
    try testing.expect(std.mem.indexOf(u8, dangling.reason(), "missing") != null);

    // Restore valid ngram_table.bin, then replace a sealed .safetensors shard with a valid ngram table payload: must still refuse!
    try fx.tmp.dir.deleteFile(testing.io, "ngram_table.bin");
    try fx.write("ngram_table.bin", bf16_ok);
    try testing.expect(fx.state().loadable());
    try fx.write("model.safetensors.tmp", bf16_ok);
    try fx.tmp.dir.rename("model.safetensors.tmp", fx.tmp.dir, "model.safetensors", testing.io);
    try testing.expectEqual(Kind.changed, fx.state().kind);
    try testing.expect(!fx.state().loadable());

    // `.pull-incomplete` still forces `.pulling` even with a valid swapped `ngram_table.bin`.
    try fx.write("model.safetensors", "12345");
    try fx.writeRecord(&.{ "config.json", "model.safetensors", "ngram_table.bin" }, true);
    try fx.write("ngram_table.bin.tmp", q4);
    try fx.tmp.dir.rename("ngram_table.bin.tmp", fx.tmp.dir, "ngram_table.bin", testing.io);
    try testing.expectEqual(Kind.sealed, fx.state().kind);
    try fx.write(pull_marker, "beamster/X");
    try testing.expectEqual(Kind.pulling, fx.state().kind);
    try testing.expect(!fx.state().loadable());
    try fx.tmp.dir.deleteFile(testing.io, pull_marker);

    // Nested `sub/ngram_table.bin` does NOT bypass seals.
    try fx.write("sub/ngram_table.bin", q4);
    try fx.writeRecord(&.{ "config.json", "model.safetensors", "sub/ngram_table.bin" }, true);
    try fx.write("sub/ngram_table.bin.tmp", bf16_ok);
    try fx.tmp.dir.rename("sub/ngram_table.bin.tmp", fx.tmp.dir, "sub/ngram_table.bin", testing.io);
    try testing.expectEqual(Kind.changed, fx.state().kind);
    try testing.expect(!fx.state().loadable());
}

fn validEngramBytes(a: std.mem.Allocator, rows: u64) ![]u8 {
    const codec = @import("engram_codec.zig");
    const m: codec.Meta = .{
        .rows = rows,
        .head_dim = 64,
        .sdim = 2,
        .w_row = 64,
        .min_row_bytes = 0,
        .len_elem_bytes = 1,
        .mode0 = .const_byte,
        .mode1 = .const_byte,
        .scale_uniform_flag = false,
        .raw_bytes = rows * 66,
        .payload_bytes = rows,
        .code_lens_0 = blk: {
            var arr: [256]u8 = @splat(0);
            arr[0] = 0x38;
            break :blk arr;
        },
        .code_lens_1 = blk: {
            var arr: [256]u8 = @splat(0);
            arr[0] = 127;
            break :blk arr;
        },
    };
    var meta_raw: [codec.meta_bytes]u8 = undefined;
    m.encode(&meta_raw);
    // Every row is 0 bytes (both streams `const_byte`), so each group holds only its length bytes.
    const nblocks = codec.Meta.blockCount(rows);
    const b_end = codec.meta_bytes + (nblocks + 1) * codec.block_record_bytes;
    const d_end = b_end + rows;
    const hdr = try std.fmt.allocPrint(
        a,
        "{{\"__metadata__\":{{\"format\":\"sushi-engram-v2\"}}," ++
            "\"layers.1.engram.embed.weight.meta\":{{\"dtype\":\"U8\",\"shape\":[560],\"data_offsets\":[0,560]}}," ++
            "\"layers.1.engram.embed.weight.blocks\":{{\"dtype\":\"U64\",\"shape\":[{d}],\"data_offsets\":[560,{d}]}}," ++
            "\"layers.1.engram.embed.weight.data\":{{\"dtype\":\"U8\",\"shape\":[{d}],\"data_offsets\":[{d},{d}]}}}}",
        .{ 2 * (nblocks + 1), b_end, rows, b_end, d_end },
    );
    defer a.free(hdr);
    const out = try a.alloc(u8, 8 + hdr.len + d_end);
    @memset(out, 0);
    std.mem.writeInt(u64, out[0..8], hdr.len, .little);
    @memcpy(out[8..][0..hdr.len], hdr);
    @memcpy(out[8 + hdr.len ..][0..codec.meta_bytes], &meta_raw);
    return out;
}

test "pack state: resealed engram_table.bin pack preserves sidecar and trunk seals and refuses corrupt tables" {
    var fx = try Fixture.init();
    defer fx.deinit();
    const eg4 = try validEngramBytes(testing.allocator, 4);
    defer testing.allocator.free(eg4);
    const eg8 = try validEngramBytes(testing.allocator, 8);
    defer testing.allocator.free(eg8);

    try fx.write("config.json", "{}");
    try fx.write("model-trunk.safetensors", "12345");
    try fx.write("mtp/weights.safetensors", "sidecar");
    try fx.write("engram-model-00048.safetensors", "67890");
    try fx.write("model.safetensors.index.json", "{\"weight_map\":{\"a\":\"model-trunk.safetensors\",\"layers.1.engram.embed.weight\":\"engram-model-00048.safetensors\"}}");
    try fx.writeRecord(&.{ "config.json", "model.safetensors.index.json", "model-trunk.safetensors", "mtp/weights.safetensors", "engram-model-00048.safetensors" }, true);
    try testing.expectEqual(Kind.sealed, fx.state().kind);

    // Reseal after `repack --engram`: stays sealed while keeping trunk and sidecar seals active.
    try fx.write("engram_table.bin", eg4);
    try fx.write("model.safetensors.index.json", "{\"weight_map\":{\"a\":\"model-trunk.safetensors\"}}");
    try fx.tmp.dir.deleteFile(testing.io, "engram-model-00048.safetensors");
    try hf_pull.resealAfterEngramRepack(testing.allocator, testing.io, fx.path, "engram_table.bin", &.{"engram-model-00048.safetensors"});
    try testing.expectEqual(Kind.sealed, fx.state().kind);
    try testing.expect(fx.state().loadable());

    // Missing an unindexed sidecar (`mtp/weights.safetensors`) is still refused.
    try fx.tmp.dir.deleteFile(testing.io, "mtp/weights.safetensors");
    try testing.expectEqual(Kind.changed, fx.state().kind);
    try testing.expect(!fx.state().loadable());
    try fx.write("mtp/weights.safetensors", "sidecar");
    try fx.writeRecord(&.{ "config.json", "model.safetensors.index.json", "model-trunk.safetensors", "mtp/weights.safetensors", "engram_table.bin" }, true);
    try testing.expectEqual(Kind.sealed, fx.state().kind);

    // Missing an indexed trunk shard is still refused.
    try fx.tmp.dir.deleteFile(testing.io, "model-trunk.safetensors");
    try testing.expectEqual(Kind.changed, fx.state().kind);
    try testing.expect(!fx.state().loadable());

    // Swapping a sealed `engram_table.bin` with another valid `engram_table.bin` stays sealed; corrupt bytes refuse.
    try fx.write("model-trunk.safetensors", "12345");
    try fx.writeRecord(&.{ "config.json", "model-trunk.safetensors", "engram_table.bin" }, true);
    try fx.write("engram_table.bin.tmp", eg8);
    try fx.tmp.dir.rename("engram_table.bin.tmp", fx.tmp.dir, "engram_table.bin", testing.io);
    try testing.expectEqual(Kind.sealed, fx.state().kind);

    try fx.write("engram_table.bin.tmp", "corrupt");
    try fx.tmp.dir.rename("engram_table.bin.tmp", fx.tmp.dir, "engram_table.bin", testing.io);
    try testing.expectEqual(Kind.changed, fx.state().kind);

    // Unsealed packs also refuse a corrupt `engram_table.bin`.
    hf_pull.removeManifest(testing.io, fx.path);
    try fx.write("model.safetensors.index.json", "{\"weight_map\":{\"a\":\"model-trunk.safetensors\"}}");
    try testing.expect(!fx.state().loadable());
}
