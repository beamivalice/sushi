// Unit tests extracted from src/prefix_vfs.zig.
const std = @import("std");
const xxh3 = @import("xxh3.zig");
const io_util = @import("io_util.zig");
const Dir = std.Io.Dir;
const sut = @import("prefix_vfs.zig");
const BYTE_BLOCK = sut.BYTE_BLOCK;
const DirEntry = sut.DirEntry;
const Enc = sut.Enc;
const Gate = sut.Gate;
const Kind = sut.Kind;
const Options = sut.Options;
const OwnedPayload = sut.OwnedPayload;
const Payload = sut.Payload;
const Ref = sut.Ref;
const Segment = sut.Segment;
const Stat = sut.Stat;
const Ticket = sut.Ticket;
const UNTAGGED = sut.UNTAGGED;
const Vfs = sut.Vfs;
const byteSegments = sut.byteSegments;
const encodeRec = sut.encodeRec;
const max_open_packs = sut.max_open_packs;
const shouldWarnFailure = sut.shouldWarnFailure;
const split = sut.split;

const testing = std.testing;
const tio = testing.io;
const ta = testing.allocator;

const Env = struct {
    tmp: testing.TmpDir,
    buf: [Dir.max_path_bytes]u8 = undefined,
    len: usize = 0,

    fn init(self: *Env) !void {
        self.tmp = testing.tmpDir(.{ .iterate = true });
        self.len = try self.tmp.dir.realPath(tio, &self.buf);
    }
    fn deinit(self: *Env) void {
        self.tmp.cleanup();
    }
    fn root(self: *const Env) []const u8 {
        return self.buf[0..self.len];
    }
    fn path(self: *const Env, comptime fmt: []const u8, args: anytype) ![]u8 {
        const tail = try std.fmt.allocPrint(ta, fmt, args);
        defer ta.free(tail);
        return std.fmt.allocPrint(ta, "{s}/{s}", .{ self.root(), tail });
    }
};

fn blob(len: usize, tag: u64) ![]u8 {
    const out = try ta.alloc(u8, len);
    var prng = std.Random.DefaultPrng.init(tag);
    prng.random().bytes(out);
    return out;
}

/// The payload is valid until the next call: every use hands it straight to the VFS.
threadlocal var one_segment: [1]Segment = undefined;

fn onePayload(kind: Kind, bytes: []const u8) Payload {
    one_segment[0] = .{ .bytes = bytes };
    return .{ .kind = kind, .segments = &one_segment };
}

const ROW = 100;
const GROUP = 256;

/// `rows` rows of ROW bytes, cut into row groups of GROUP rows, one segment per group.
const RowFile = struct {
    data: []u8,
    segs: []Segment,

    fn init(rows: usize) !RowFile {
        const data = try ta.alloc(u8, rows * ROW);
        for (0..rows) |r| {
            var prng = std.Random.DefaultPrng.init(r + 1);
            prng.random().bytes(data[r * ROW ..][0..ROW]);
        }
        const n_groups = (rows + GROUP - 1) / GROUP;
        const segs = try ta.alloc(Segment, n_groups);
        for (segs, 0..) |*s, g| {
            const lo = g * GROUP * ROW;
            const hi = @min(data.len, (g + 1) * GROUP * ROW);
            s.* = .{ .bytes = data[lo..hi], .tensor = 0, .group = @intCast(g) };
        }
        return .{ .data = data, .segs = segs };
    }
    fn deinit(self: RowFile) void {
        ta.free(self.data);
        ta.free(self.segs);
    }
    fn payload(self: RowFile, kind: Kind) Payload {
        return .{ .kind = kind, .segments = self.segs };
    }
};

fn openAt(env: *const Env, opts: Options) !*Vfs {
    const root = try env.path("vfs", .{});
    defer ta.free(root);
    return Vfs.open(ta, tio, root, opts);
}

fn lessName(_: void, a: DirEntry, b: DirEntry) bool {
    return std.mem.lessThan(u8, a.name, b.name);
}

/// Every name, ino, size, nlink, mtime and content hash of the namespace, in one comparable text.
fn dump(v: *Vfs) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(ta);
    try dumpDir(v, "", &out);
    return out.toOwnedSlice(ta);
}

fn dumpDir(v: *Vfs, path: []const u8, out: *std.ArrayList(u8)) !void {
    const ents = try v.iterate(ta, path);
    defer Vfs.freeEntries(ta, ents);
    std.mem.sort(DirEntry, ents, {}, lessName);
    for (ents) |e| {
        const child = if (path.len == 0) try ta.dupe(u8, e.name) else try std.fmt.allocPrint(ta, "{s}/{s}", .{ path, e.name });
        defer ta.free(child);
        const st = v.stat(child).?;
        if (e.is_dir) {
            try out.print(ta, "{s} D ino={d}\n", .{ child, st.ino });
            try dumpDir(v, child, out);
        } else {
            const bytes = try v.readBytes(ta, child);
            defer ta.free(bytes);
            try out.print(ta, "{s} F size={d} nlink={d} ino={d} mtime={d} h={x}\n", .{ child, st.size, st.nlink, st.ino, st.mtime_ns, xxh3.hash(bytes) });
        }
    }
}

const DiskState = struct {
    journal: []u8,
    names: [][]u8,
    packs: [][]u8,

    fn read(env: *const Env) !DiskState {
        const vroot = try env.path("vfs/v", .{});
        defer ta.free(vroot);
        var vdir = try Dir.openDirAbsolute(tio, vroot, .{});
        defer vdir.close(tio);
        const journal = vdir.readFileAlloc(tio, "journal", ta, .limited(1 << 28)) catch try ta.alloc(u8, 0);
        var names: std.ArrayList([]u8) = .empty;
        var packs: std.ArrayList([]u8) = .empty;
        var pdir = try vdir.openDir(tio, "packs", .{ .iterate = true });
        defer pdir.close(tio);
        var it = pdir.iterate();
        while (try it.next(tio)) |e| {
            try names.ensureUnusedCapacity(ta, 1);
            names.appendAssumeCapacity(try ta.dupe(u8, e.name));
            try packs.append(ta, try pdir.readFileAlloc(tio, e.name, ta, .limited(1 << 28)));
        }
        return .{ .journal = journal, .names = try names.toOwnedSlice(ta), .packs = try packs.toOwnedSlice(ta) };
    }
    fn deinit(self: DiskState) void {
        ta.free(self.journal);
        for (self.names) |n| ta.free(n);
        for (self.packs) |p| ta.free(p);
        ta.free(self.names);
        ta.free(self.packs);
    }
    fn pack(self: DiskState, name: []const u8) ?[]const u8 {
        for (self.names, self.packs) |n, p| if (std.mem.eql(u8, n, name)) return p;
        return null;
    }
};

/// Writes `journal` and, for each pack name in either state, the longer of its two contents, into `<env>/vfs/v`.
fn materialize(env: *const Env, journal: []const u8, a: DiskState, b: ?DiskState) !void {
    const vroot = try env.path("vfs/v/packs", .{});
    defer ta.free(vroot);
    try io_util.makeDirPath(tio, vroot);
    const vdir_path = try env.path("vfs/v", .{});
    defer ta.free(vdir_path);
    var vdir = try Dir.openDirAbsolute(tio, vdir_path, .{});
    defer vdir.close(tio);
    try vdir.writeFile(tio, .{ .sub_path = "journal", .data = journal });
    for ([_]?DiskState{ a, b }) |maybe| {
        const s = maybe orelse continue;
        for (s.names) |name| {
            const sub = try std.fmt.allocPrint(ta, "packs/{s}", .{name});
            defer ta.free(sub);
            const mine = s.pack(name).?;
            var best = mine;
            for ([_]?DiskState{ a, b }) |other| {
                const o = other orelse continue;
                if (o.pack(name)) |p| if (p.len > best.len) {
                    best = p;
                };
            }
            try vdir.writeFile(tio, .{ .sub_path = sub, .data = best });
        }
    }
}

fn onDiskBytes(env: *const Env) !u64 {
    const vroot = try env.path("vfs/v", .{});
    defer ta.free(vroot);
    var vdir = try Dir.openDirAbsolute(tio, vroot, .{ .iterate = true });
    defer vdir.close(tio);
    var total: u64 = 0;
    var it = vdir.iterate();
    while (try it.next(tio)) |e| {
        if (e.kind == .file) total += (try vdir.statFile(tio, e.name, .{})).size;
    }
    var pdir = try vdir.openDir(tio, "packs", .{ .iterate = true });
    defer pdir.close(tio);
    var pit = pdir.iterate();
    while (try pit.next(tio)) |e| total += (try pdir.statFile(tio, e.name, .{})).size;
    return total;
}

fn packCount(env: *const Env) !usize {
    const p = try env.path("vfs/v/packs", .{});
    defer ta.free(p);
    var pdir = try Dir.openDirAbsolute(tio, p, .{ .iterate = true });
    defer pdir.close(tio);
    var n: usize = 0;
    var it = pdir.iterate();
    while (try it.next(tio)) |_| n += 1;
    return n;
}

// ---------------------------------------------------------------- differential mirror

const OpKind = enum { mkdirp, mkdir_excl, write, create, replace, append, truncate, link, unlink, rename, delete_tree, touch };
const Op = struct { kind: OpKind, p: []const u8, q: []const u8, tag: u8, len: usize, off: u64, split: u8 };

/// Data ops dominate, as they do in the tier; each namespace op appears often enough to reach its edge cases.
const op_mix = [_]OpKind{
    .write, .write,  .create, .replace,    .replace,     .append, .append, .append, .truncate, .truncate,
    .link,  .link,   .link,   .link,       .link,        .link,   .unlink, .unlink, .rename,   .rename,
    .touch, .mkdirp, .mkdirp, .mkdir_excl, .delete_tree,
};

const names_all = [_][]const u8{ "a", "b", "a/x", "f0", "f1", "a/f0", "a/f1", "b/f0", "a/x/f0", "a/x/f1", "b/y/f0" };

fn contentFor(op: Op) ![]u8 {
    const lens = [_]usize{ 0, 1, 1000, 16384, 20000, 40000 };
    const out = try blob(lens[op.len % lens.len], op.tag);
    return out;
}

fn segmentsFor(op: Op, bytes: []const u8) ![]Segment {
    if (op.split % 3 == 0) return byteSegments(ta, bytes);
    const cut = if (bytes.len == 0) 0 else bytes.len * (op.split % 3) / 3;
    const segs = try ta.alloc(Segment, if (cut == 0 or cut == bytes.len) 1 else 2);
    if (segs.len == 1) {
        segs[0] = .{ .bytes = bytes, .tensor = op.split, .group = 0 };
    } else {
        segs[0] = .{ .bytes = bytes[0..cut], .tensor = op.split, .group = 0 };
        segs[1] = .{ .bytes = bytes[cut..], .tensor = op.split, .group = 1 };
    }
    return segs;
}

fn doReal(real: Dir, op: Op) !void {
    switch (op.kind) {
        .mkdirp => try real.createDirPath(tio, op.p),
        .mkdir_excl => try real.createDir(tio, op.p, .default_dir),
        .write => {
            const bytes = try contentFor(op);
            defer ta.free(bytes);
            const f = try real.createFile(tio, op.p, .{});
            defer f.close(tio);
            try f.writePositionalAll(tio, bytes, 0);
        },
        .create => {
            const bytes = try contentFor(op);
            defer ta.free(bytes);
            const f = try real.createFile(tio, op.p, .{ .exclusive = true });
            defer f.close(tio);
            try f.writePositionalAll(tio, bytes, 0);
        },
        .replace => {
            const bytes = try contentFor(op);
            defer ta.free(bytes);
            const tmp = try std.fmt.allocPrint(ta, "{s}.tmp", .{op.p});
            defer ta.free(tmp);
            {
                const f = try real.createFile(tio, tmp, .{});
                defer f.close(tio);
                try f.writePositionalAll(tio, bytes, 0);
            }
            real.rename(tmp, real, op.p, tio) catch |e| {
                real.deleteFile(tio, tmp) catch {};
                return e;
            };
        },
        .append => {
            const bytes = try contentFor(op);
            defer ta.free(bytes);
            const f = try real.openFile(tio, op.p, .{ .mode = .write_only });
            defer f.close(tio);
            try f.writePositionalAll(tio, bytes, op.off);
        },
        .truncate => {
            const f = try real.openFile(tio, op.p, .{ .mode = .write_only });
            defer f.close(tio);
            try f.setLength(tio, op.off);
        },
        .link => try real.hardLink(op.p, real, op.q, tio, .{}),
        .unlink => try real.deleteFile(tio, op.p),
        .rename => {
            // std treats the EINVAL of a directory moved under itself as a bug and aborts.
            if (op.q.len > op.p.len and std.mem.startsWith(u8, op.q, op.p) and op.q[op.p.len] == '/') return error.InvalidPath;
            try real.rename(op.p, real, op.q, tio);
        },
        .delete_tree => try real.deleteTree(tio, op.p),
        .touch => {
            // std crashes on the ENOTDIR of utimensat, so the lookup reports it first.
            _ = try real.statFile(tio, op.p, .{});
            try real.setTimestampsNow(tio, op.p, .{});
        },
    }
}

fn doVfs(v: *Vfs, op: Op) !void {
    const kinds = [_]Kind{ .kv, .ssm, .qsa, .spec, .ring, .meta };
    const kind = kinds[op.tag % kinds.len];
    switch (op.kind) {
        .mkdirp => try v.mkdirp(op.p),
        .mkdir_excl => try v.mkdirExclusive(op.p),
        .write => {
            const bytes = try contentFor(op);
            defer ta.free(bytes);
            try v.writeBytes(op.p, kind, bytes);
        },
        .create, .replace => {
            const bytes = try contentFor(op);
            defer ta.free(bytes);
            const segs = try segmentsFor(op, bytes);
            defer ta.free(segs);
            const payload: Payload = .{ .kind = kind, .segments = segs };
            if (op.kind == .create) _ = try v.create(op.p, payload) else _ = try v.replace(op.p, payload);
        },
        .append => {
            const bytes = try contentFor(op);
            defer ta.free(bytes);
            try v.appendBytes(op.p, op.off, bytes);
        },
        .truncate => try v.setLength(op.p, op.off),
        .link => try v.link(op.p, op.q),
        .unlink => try v.unlink(op.p),
        .rename => try v.rename(op.p, op.q),
        .delete_tree => try v.deleteTree(op.p),
        .touch => try v.touch(op.p, v.nowNs()),
    }
}

fn errAgree(re: ?anyerror, ve: ?anyerror) bool {
    if (re == null and ve == null) return true;
    if (re == null or ve == null) return false;
    const strict = [_]anyerror{ error.FileNotFound, error.PathAlreadyExists, error.NotDir, error.IsDir, error.DirNotEmpty };
    // std reports a file used as a directory by `stat` as FileNotFound.
    if (re.? == error.FileNotFound) return ve.? == error.FileNotFound or ve.? == error.NotDir;
    for (strict) |s| if (re.? == s) return ve.? == s;
    return true;
}

const RInfo = struct { path: []const u8, is_dir: bool, size: u64, nlink: u64, inode: u64, mtime: i128 };

fn walkReal(arena: std.mem.Allocator, real: Dir, prefix: []const u8, out: *std.ArrayList(RInfo)) !void {
    var d = if (prefix.len == 0) try real.openDir(tio, ".", .{ .iterate = true }) else try real.openDir(tio, prefix, .{ .iterate = true });
    defer d.close(tio);
    var it = d.iterate();
    while (try it.next(tio)) |e| {
        const child = if (prefix.len == 0) try arena.dupe(u8, e.name) else try std.fmt.allocPrint(arena, "{s}/{s}", .{ prefix, e.name });
        const st = try real.statFile(tio, child, .{});
        const is_dir = e.kind == .directory;
        try out.append(arena, .{ .path = child, .is_dir = is_dir, .size = st.size, .nlink = st.nlink, .inode = st.inode, .mtime = st.mtime.nanoseconds });
        if (is_dir) try walkReal(arena, real, child, out);
    }
}

const Seen = struct { real_mtime: i128, vfs_mtime: i128, real_ino: u64, vfs_ino: u64 };

fn compareStates(real: Dir, v: *Vfs, seen: *std.StringHashMap(Seen)) !void {
    var arena_state = std.heap.ArenaAllocator.init(ta);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var infos: std.ArrayList(RInfo) = .empty;
    try walkReal(arena, real, "", &infos);

    // Listing: the same set of names with the same kinds, at every depth.
    var vpaths: std.ArrayList([]const u8) = .empty;
    try collectVfs(arena, v, "", &vpaths);
    try testing.expectEqual(infos.items.len, vpaths.items.len);

    var files: std.ArrayList(struct { r: RInfo, s: Stat }) = .empty;
    var distinct = std.AutoHashMap(u64, u64).init(arena);
    for (infos.items) |r| {
        const s = v.stat(r.path) orelse return error.MissingInVfs;
        try testing.expectEqual(r.is_dir, s.is_dir);
        if (r.is_dir) continue;
        try testing.expectEqual(r.size, s.size);
        try testing.expectEqual(r.nlink, @as(u64, s.nlink));
        const bytes = try v.readBytes(arena, r.path);
        const want = try real.readFileAlloc(tio, r.path, arena, .limited(1 << 24));
        try testing.expectEqualSlices(u8, want, bytes);
        try files.append(arena, .{ .r = r, .s = s });
        try distinct.put(r.inode, r.size);
    }
    // Free space: the logical bill is the sum over distinct inodes, as `tierBytes` counts it.
    var want_logical: u64 = 0;
    var dit = distinct.valueIterator();
    while (dit.next()) |sz| want_logical += sz.*;
    try testing.expectEqual(want_logical, v.logicalBytes());

    for (files.items, 0..) |x, i| {
        for (files.items[i + 1 ..]) |y| {
            // Inode identity classes.
            try testing.expectEqual(x.r.inode == y.r.inode, x.s.ino == y.s.ino);
            // mtime ordering, where the real clock tells two files apart.
            if (x.r.mtime < y.r.mtime) try testing.expect(x.s.mtime_ns < y.s.mtime_ns);
            if (x.r.mtime > y.r.mtime) try testing.expect(x.s.mtime_ns > y.s.mtime_ns);
        }
        // A file changes its mtime in the VFS exactly when it does on disk.
        if (seen.get(x.r.path)) |old| {
            if (old.real_ino == x.r.inode and old.vfs_ino == x.s.ino) {
                try testing.expectEqual(old.real_mtime != x.r.mtime, old.vfs_mtime != x.s.mtime_ns);
            }
        }
    }
    var kit = seen.keyIterator();
    while (kit.next()) |k| testing.allocator.free(k.*);
    seen.clearRetainingCapacity();
    for (files.items) |x| {
        const key = try testing.allocator.dupe(u8, x.r.path);
        try seen.put(key, .{ .real_mtime = x.r.mtime, .vfs_mtime = x.s.mtime_ns, .real_ino = x.r.inode, .vfs_ino = x.s.ino });
    }
}

fn collectVfs(arena: std.mem.Allocator, v: *Vfs, path: []const u8, out: *std.ArrayList([]const u8)) !void {
    const ents = try v.iterate(arena, path);
    for (ents) |e| {
        const child = if (path.len == 0) e.name else try std.fmt.allocPrint(arena, "{s}/{s}", .{ path, e.name });
        try out.append(arena, child);
        if (e.is_dir) try collectVfs(arena, v, child, out);
    }
}

fn freeSeen(seen: *std.StringHashMap(Seen)) void {
    var it = seen.keyIterator();
    while (it.next()) |k| testing.allocator.free(k.*);
    seen.deinit();
}

fn differential(seed: u64, steps: usize, opts: Options) !void {
    var env_real: Env = undefined;
    try env_real.init();
    defer env_real.deinit();
    var env_vfs: Env = undefined;
    try env_vfs.init();
    defer env_vfs.deinit();
    const v = try openAt(&env_vfs, opts);
    defer v.close();
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    var seen = std.StringHashMap(Seen).init(ta);
    defer freeSeen(&seen);
    var ok_by_kind: [std.enums.values(OpKind).len]u32 = @splat(0);

    for (0..steps) |_| {
        const op: Op = .{
            .kind = op_mix[rnd.uintLessThan(usize, op_mix.len)],
            .p = names_all[rnd.uintLessThan(usize, names_all.len)],
            .q = names_all[rnd.uintLessThan(usize, names_all.len)],
            .tag = rnd.uintLessThan(u8, 6),
            .len = rnd.uintLessThan(usize, 6),
            .off = rnd.uintLessThan(u64, 50000),
            .split = rnd.uintLessThan(u8, 6),
        };
        const re: ?anyerror = if (doReal(env_real.tmp.dir, op)) |_| null else |e| e;
        const ve: ?anyerror = if (doVfs(v, op)) |_| null else |e| e;
        if (!errAgree(re, ve)) {
            if (io_util.diagEnvOn("SUSHI_VFS_TRACE")) std.debug.print("op {s} {s} {s}: real {?} vfs {?}\n", .{ @tagName(op.kind), op.p, op.q, re, ve });
            return error.ErrorMismatch;
        }
        if (re == null) ok_by_kind[@backingInt(op.kind)] += 1;
        try compareStates(env_real.tmp.dir, v, &seen);
    }
    if (io_util.diagEnvOn("SUSHI_VFS_TRACE")) std.debug.print("seed {d}: successful ops by kind {any}\n", .{ seed, ok_by_kind });
}

fn runDifferentialParallel(seed_lo: u64, seed_hi: u64, steps: usize, opts: Options) !void {
    const total = seed_hi - seed_lo;
    const max_threads: usize = 8;
    const nthreads = @min(total, max_threads);

    var threads: [max_threads]std.Thread = undefined;
    var spawned: usize = 0;
    var errs: [max_threads]?anyerror = @splat(null);

    // Spawn workers for chunks 0 .. nthreads - 1; the final chunk runs inline.
    var i: usize = 0;
    while (i + 1 < nthreads) : (i += 1) {
        const lo = seed_lo + (total * i) / nthreads;
        const hi = seed_lo + (total * (i + 1)) / nthreads;
        if (lo >= hi) continue;
        threads[spawned] = std.Thread.spawn(.{}, struct {
            fn run(lo_: u64, hi_: u64, steps_: usize, opts_: Options, err_out: *?anyerror) void {
                var s = lo_;
                while (s < hi_) : (s += 1) {
                    differential(s, steps_, opts_) catch |e| {
                        err_out.* = e;
                        return;
                    };
                }
            }
        }.run, .{ lo, hi, steps, opts, &errs[i] }) catch {
            // Spawn failed: run this worker's range inline without poisoning errs.
            var s = lo;
            while (s < hi) : (s += 1) {
                differential(s, steps, opts) catch |e| {
                    errs[i] = e;
                    break;
                };
            }
            continue;
        };
        spawned += 1;
    }

    // Main thread runs the final range before joining.
    if (nthreads > 0) {
        const last = nthreads - 1;
        const lo = seed_lo + (total * last) / nthreads;
        const hi = seed_hi;
        var s = lo;
        while (s < hi) : (s += 1) {
            differential(s, steps, opts) catch |e| {
                errs[last] = e;
                break;
            };
        }
    }

    for (threads[0..spawned]) |th| th.join();

    for (errs[0..nthreads]) |maybe_err| if (maybe_err) |e| return e;
}

test "prefix_vfs: every operation the tier performs answers as a real directory does" {
    try runDifferentialParallel(1, 13, 300, .{ .compact_min_bytes = 1 << 30 });
}

test "prefix_vfs: the same sequences with compaction and tiny packs" {
    try runDifferentialParallel(20, 26, 250, .{ .compact_min_bytes = 3000, .pack_limit = 40000 });
}

// ---------------------------------------------------------------- dedup

test "prefix_vfs: re-creating identical bytes writes no data and both names report nlink 1" {
    var env: Env = undefined;
    try env.init();
    defer env.deinit();
    const v = try openAt(&env, .{});
    defer v.close();
    try v.mkdirp("e1");
    try v.mkdirp("e2");
    const rf = try RowFile.init(700);
    defer rf.deinit();
    _ = try v.create("e1/c.bin", rf.payload(.kv));
    const before = v.stats(.kv);
    const phys = v.physicalBytes();
    const size = try v.create("e2/c.bin", rf.payload(.kv));
    try testing.expectEqual(@as(u64, 700 * ROW), size);
    const after = v.stats(.kv);
    try testing.expectEqual(before.data_bytes, after.data_bytes);
    try testing.expect(after.dedup_blocks > before.dedup_blocks);
    // Only the journal record grew.
    const grew = v.physicalBytes() - phys;
    try testing.expect(grew < 1000);
    const a = v.stat("e1/c.bin").?;
    const b = v.stat("e2/c.bin").?;
    try testing.expectEqual(@as(u32, 1), a.nlink);
    try testing.expectEqual(@as(u32, 1), b.nlink);
    try testing.expect(a.ino != b.ino);
    // Two files, one stored copy: the logical bill counts both.
    try testing.expectEqual(@as(u64, 2 * 700 * ROW), v.logicalBytes());
    try testing.expect(v.physicalBytes() < 700 * ROW + 2000);
}

test "prefix_vfs: a file rewritten with more rows writes only the groups at or past the old partial one" {
    var env: Env = undefined;
    try env.init();
    defer env.deinit();
    const v = try openAt(&env, .{});
    defer v.close();
    try v.mkdirp("e1");
    const old = try RowFile.init(1000);
    defer old.deinit();
    _ = try v.create("e1/qsa", old.payload(.qsa));
    const written = v.stats(.qsa).data_bytes;
    try testing.expectEqual(@as(u64, 1000 * ROW), written);

    const grown = try RowFile.init(1300);
    defer grown.deinit();
    const phys = v.physicalBytes();
    _ = try v.replace("e1/qsa", grown.payload(.qsa));
    const new_bytes = v.stats(.qsa).data_bytes - written;
    // Groups 0-2 (768 rows) are full in both; group 3 grew from 232 to 256 rows, group 4 is new.
    try testing.expectEqual(@as(u64, (1300 - 768) * ROW), new_bytes);
    // Only the unchanged groups' references are shared: the journal record is small.
    try testing.expect(v.physicalBytes() - phys < new_bytes + 600);
    const got = try v.readBytes(ta, "e1/qsa");
    defer ta.free(got);
    try testing.expectEqualSlices(u8, grown.data, got);
}

test "prefix_vfs: rewriting a file with the same bytes (a restore's meta.json) writes no data" {
    var env: Env = undefined;
    try env.init();
    defer env.deinit();
    const v = try openAt(&env, .{});
    defer v.close();
    try v.mkdirp("e1");
    const meta = try blob(10000, 5);
    defer ta.free(meta);
    try v.writeBytes("e1/meta.json", .meta, meta);
    const first = v.stat("e1/meta.json").?;
    const before = v.stats(.meta).data_bytes;
    const segs = try byteSegments(ta, meta);
    defer ta.free(segs);
    _ = try v.replace("e1/meta.json", .{ .kind = .meta, .segments = segs });
    try testing.expectEqual(before, v.stats(.meta).data_bytes);
    const second = v.stat("e1/meta.json").?;
    try testing.expect(second.mtime_ns > first.mtime_ns);
    try testing.expect(second.ino != first.ino);
}

test "prefix_vfs: a tokens file appended in place stores each 16 KiB block once" {
    var env: Env = undefined;
    try env.init();
    defer env.deinit();
    const v = try openAt(&env, .{});
    defer v.close();
    const all = try blob(5 * BYTE_BLOCK + 123, 9);
    defer ta.free(all);
    try v.writeBytes("t1", .meta, all[0 .. 2 * BYTE_BLOCK + 10]);
    var off: u64 = 2 * BYTE_BLOCK + 10;
    while (off < all.len) {
        const n = @min(@as(usize, 3000), all.len - off);
        try v.appendBytes("t1", off, all[off..][0..n]);
        off += n;
    }
    const got = try v.readBytes(ta, "t1");
    defer ta.free(got);
    try testing.expectEqualSlices(u8, all, got);
    // A second file with the same prefix reuses every full block.
    const before = v.stats(.meta).data_bytes;
    try v.writeBytes("t2", .meta, all[0 .. 4 * BYTE_BLOCK]);
    try testing.expectEqual(before, v.stats(.meta).data_bytes);
}

test "prefix_vfs: payload tags and bytes round-trip, and bytes equal the file image" {
    var env: Env = undefined;
    try env.init();
    defer env.deinit();
    const v = try openAt(&env, .{});
    defer v.close();
    const a = try blob(300, 1);
    defer ta.free(a);
    const b = try blob(5000, 2);
    defer ta.free(b);
    const segs = [_]Segment{ .{ .bytes = a, .tensor = UNTAGGED, .group = 0 }, .{ .bytes = b, .tensor = 3, .group = 7 } };
    const size = try v.create("f", .{ .kind = .ssm, .segments = &segs });
    try testing.expectEqual(@as(u64, 5300), size);
    const p = try v.readPayload(ta, "f");
    defer p.deinit(ta);
    try testing.expectEqual(Kind.ssm, p.kind);
    try testing.expectEqual(@as(usize, 2), p.segments.len);
    try testing.expectEqualSlices(u8, a, p.segments[0].bytes);
    try testing.expectEqualSlices(u8, b, p.segments[1].bytes);
    try testing.expectEqual(@as(u32, 3), p.segments[1].tensor);
    try testing.expectEqual(@as(u32, 7), p.segments[1].group);
    const img = try v.readBytes(ta, "f");
    defer ta.free(img);
    try testing.expectEqualSlices(u8, b, img[300..]);
}

// ---------------------------------------------------------------- liveness

test "prefix_vfs: blocks live while any name holds them and the pack goes with its last block" {
    var env: Env = undefined;
    try env.init();
    defer env.deinit();
    const v = try openAt(&env, .{});
    defer v.close();
    const x = try blob(3000, 1);
    defer ta.free(x);
    _ = try v.create("f", onePayload(.kv, x));
    try v.link("f", "g");
    try testing.expectEqual(@as(u32, 2), v.stat("g").?.nlink);
    try testing.expectEqual(@as(usize, 1), try packCount(&env));
    try v.unlink("f");
    const got = try v.readBytes(ta, "g");
    defer ta.free(got);
    try testing.expectEqualSlices(u8, x, got);
    try testing.expectEqual(@as(usize, 1), try packCount(&env));
    try v.unlink("g");
    try testing.expectEqual(@as(usize, 0), try packCount(&env));
    try testing.expectEqual(@as(u64, 0), v.deadBytes());
    try testing.expectEqual(@as(u64, 0), v.logicalBytes());
    try testing.expectEqual(try onDiskBytes(&env), v.physicalBytes());
}

test "prefix_vfs: packs rotate at the limit, and one dies only when none of its blocks is referenced" {
    var env: Env = undefined;
    try env.init();
    defer env.deinit();
    const v = try openAt(&env, .{ .pack_limit = 4096 });
    defer v.close();
    var bufs: [6][]u8 = undefined;
    for (&bufs, 0..) |*b, i| b.* = try blob(1500, i + 1);
    defer for (bufs) |b| ta.free(b);
    const names = [_][]const u8{ "f0", "f1", "f2", "f3", "f4", "f5" };
    for (names, bufs) |n, b| _ = try v.create(n, onePayload(.kv, b));
    try testing.expectEqual(@as(usize, 3), try packCount(&env));
    try v.unlink("f0");
    try testing.expectEqual(@as(usize, 3), try packCount(&env));
    try testing.expectEqual(@as(u64, 1500), v.deadBytes());
    try v.unlink("f1");
    try testing.expectEqual(@as(usize, 2), try packCount(&env));
    try testing.expectEqual(@as(u64, 0), v.deadBytes());
    for (names[2..], bufs[2..]) |n, b| {
        const got = try v.readBytes(ta, n);
        defer ta.free(got);
        try testing.expectEqualSlices(u8, b, got);
    }
    try testing.expectEqual(try onDiskBytes(&env), v.physicalBytes());
}

test "prefix_vfs: a staged file is invisible until published; an abandoned one is dead bytes" {
    var env: Env = undefined;
    try env.init();
    defer env.deinit();
    const v = try openAt(&env, .{});
    defer v.close();
    try v.mkdirp("e1");
    const a = try blob(4000, 1);
    defer ta.free(a);
    const b = try blob(7000, 2);
    defer ta.free(b);
    const t1 = try v.stageCreate("e1/a", onePayload(.kv, a));
    const t2 = try v.stageCreate("e1/b", onePayload(.kv, b));
    try testing.expectEqual(@as(u64, 4000), t1.data_bytes);
    try testing.expectEqual(@as(u64, 4000), t1.size);
    try testing.expect(v.stat("e1/a") == null);
    const phys = v.physicalBytes();
    const landed = try v.publish(t1);
    try testing.expectEqual(@as(u64, 4000), landed.size);
    try testing.expect(v.stat("e1/a") != null);
    try testing.expectEqual(landed.journal_bytes, v.physicalBytes() - phys);
    // The abandoned ticket's bytes stay in the pack as dead space and are exactly accounted.
    v.abandon(t2);
    try testing.expect(v.stat("e1/b") == null);
    try testing.expectEqual(@as(u64, 7000), v.deadBytes());
    try testing.expectEqual(try onDiskBytes(&env), v.physicalBytes());
}

test "prefix_vfs: a staged create that lost its race to another name fails and leaves dead bytes" {
    var env: Env = undefined;
    try env.init();
    defer env.deinit();
    const v = try openAt(&env, .{});
    defer v.close();
    const a = try blob(2000, 1);
    defer ta.free(a);
    const b = try blob(3000, 2);
    defer ta.free(b);
    const t = try v.stageCreate("f", onePayload(.kv, a));
    _ = try v.create("f", onePayload(.kv, b));
    try testing.expectError(error.PathAlreadyExists, v.publish(t));
    try testing.expectEqual(@as(u64, 2000), v.deadBytes());
    const got = try v.readBytes(ta, "f");
    defer ta.free(got);
    try testing.expectEqualSlices(u8, b, got);
}

test "prefix_vfs: a path with a dot component is refused" {
    var env: Env = undefined;
    try env.init();
    defer env.deinit();
    const v = try openAt(&env, .{});
    defer v.close();
    try testing.expectError(error.InvalidPath, v.mkdirp("a/../b"));
    try testing.expectError(error.InvalidPath, v.create("./f", onePayload(.kv, "x")));
}

// ---------------------------------------------------------------- crash

/// One scripted step; the same script drives the live run and every replay's expectation.
fn script(v: *Vfs, i: usize) !void {
    const sizes = [_]usize{ 6000, 9000, 7000, 12000, 5000 };
    const data = try blob(sizes[i % sizes.len], 100 + i);
    defer ta.free(data);
    switch (i) {
        0 => try v.mkdirp("e1"),
        1 => try v.mkdirExclusive("e1/sub"),
        2 => _ = try v.create("e1/a", onePayload(.kv, data)),
        3 => try v.writeBytes("e1/tokens.bin", .meta, data[0..5000]),
        4 => try v.appendBytes("e1/tokens.bin", 5000, data[0..2000]),
        5 => try v.link("e1/a", "e1/sub/a2"),
        6 => _ = try v.create("e1/b", onePayload(.ssm, data)),
        7 => try v.mkdirExclusive("e2"),
        8 => _ = try v.replace("e1/a", onePayload(.kv, data)),
        9 => try v.setLength("e1/tokens.bin", 3000),
        10 => try v.rename("e1/b", "e2/b"),
        11 => try v.touch("e2/b", 12345),
        12 => try v.unlink("e1/sub/a2"),
        13 => try v.writeBytes("e2/tokens.bin", .meta, data[0..4000]),
        14 => try v.setLength("e2/tokens.bin", 9000),
        15 => try v.rename("e2", "e3"),
        16 => try v.deleteTree("e1"),
        17 => _ = try v.create("f16", onePayload(.qsa, data)),
        18 => _ = try v.create("f17", onePayload(.ring, data)),
        19 => try v.deleteTree("e3"),
        20 => try v.unlink("f16"),
        else => unreachable,
    }
}
const SCRIPT_LEN = 21;

test "prefix_vfs: a journal cut anywhere replays to the namespace of the operations before it" {
    var env: Env = undefined;
    try env.init();
    defer env.deinit();
    const v = try openAt(&env, .{ .pack_limit = 20000, .compact_min_bytes = 1 << 30 });

    var dumps: [SCRIPT_LEN + 1][]u8 = undefined;
    var disks: [SCRIPT_LEN + 1]DiskState = undefined;
    dumps[0] = try dump(v);
    disks[0] = try DiskState.read(&env);
    for (0..SCRIPT_LEN) |i| {
        try script(v, i);
        dumps[i + 1] = try dump(v);
        disks[i + 1] = try DiskState.read(&env);
    }
    v.close();
    defer for (0..SCRIPT_LEN + 1) |i| {
        ta.free(dumps[i]);
        disks[i].deinit();
    };

    var env2: Env = undefined;
    try env2.init();
    defer env2.deinit();
    for (1..SCRIPT_LEN + 1) |k| {
        const lo = disks[k - 1].journal.len;
        const hi = disks[k].journal.len;
        const cuts = [_]usize{ lo, lo + 1, lo + 5, lo + 11, lo + 12, lo + (hi - lo) / 2, hi - 1, hi };
        for (cuts) |cut| {
            if (cut > hi or cut < lo) continue;
            const whole = cut == hi;
            const want = if (whole) dumps[k] else dumps[k - 1];
            try materialize(&env2, disks[k].journal[0..cut], if (whole) disks[k] else disks[k - 1], if (whole) null else disks[k]);
            const r = try openAt(&env2, .{ .pack_limit = 20000, .compact_min_bytes = 1 << 30 });
            const got = try dump(r);
            defer ta.free(got);
            try testing.expectEqualStrings(want, got);
            if (!whole and cut != lo) try testing.expect(r.recovered.journal_torn_bytes > 0);
            try testing.expectEqual(try onDiskBytes(&env2), r.physicalBytes());
            r.close();
            const vdir = try env2.path("vfs", .{});
            defer ta.free(vdir);
            try Dir.cwd().deleteTree(tio, vdir);
        }
    }
}

test "prefix_vfs: a flipped byte inside a journal record drops that record and every later one" {
    var env: Env = undefined;
    try env.init();
    defer env.deinit();
    const v = try openAt(&env, .{ .compact_min_bytes = 1 << 30 });
    var dumps: [SCRIPT_LEN + 1][]u8 = undefined;
    var disks: [SCRIPT_LEN + 1]DiskState = undefined;
    dumps[0] = try dump(v);
    disks[0] = try DiskState.read(&env);
    for (0..SCRIPT_LEN) |i| {
        try script(v, i);
        dumps[i + 1] = try dump(v);
        disks[i + 1] = try DiskState.read(&env);
    }
    v.close();
    defer for (0..SCRIPT_LEN + 1) |i| {
        ta.free(dumps[i]);
        disks[i].deinit();
    };
    const j: usize = 9;
    const journal = try ta.dupe(u8, disks[SCRIPT_LEN].journal);
    defer ta.free(journal);
    const mid = disks[j - 1].journal.len + (disks[j].journal.len - disks[j - 1].journal.len) / 2;
    journal[mid] ^= 0x55;
    var env2: Env = undefined;
    try env2.init();
    defer env2.deinit();
    try materialize(&env2, journal, disks[SCRIPT_LEN], null);
    const r = try openAt(&env2, .{ .compact_min_bytes = 1 << 30 });
    defer r.close();
    const got = try dump(r);
    defer ta.free(got);
    try testing.expectEqualStrings(dumps[j - 1], got);
    try testing.expectEqual(try onDiskBytes(&env2), r.physicalBytes());
}

test "prefix_vfs: pack bytes no record references are ignored and truncated" {
    var env: Env = undefined;
    try env.init();
    defer env.deinit();
    {
        const v = try openAt(&env, .{});
        defer v.close();
        const x = try blob(5000, 1);
        defer ta.free(x);
        _ = try v.create("f", onePayload(.kv, x));
    }
    const pack_path = try env.path("vfs/v/packs/0.pack", .{});
    defer ta.free(pack_path);
    {
        const f = try Dir.openFileAbsolute(tio, pack_path, .{ .mode = .write_only });
        defer f.close(tio);
        try f.writePositionalAll(tio, "garbage-tail-of-an-unpublished-block", 5000);
    }
    const v = try openAt(&env, .{});
    defer v.close();
    try testing.expectEqual(@as(u64, 36), v.recovered.pack_tail_bytes);
    try testing.expectEqual(@as(u64, 5000), (try Dir.cwd().statFile(tio, pack_path, .{})).size);
    try testing.expectEqual(try onDiskBytes(&env), v.physicalBytes());
    // The next block lands where the garbage was.
    const y = try blob(1000, 2);
    defer ta.free(y);
    _ = try v.create("g", onePayload(.kv, y));
    const got = try v.readBytes(ta, "g");
    defer ta.free(got);
    try testing.expectEqualSlices(u8, y, got);
}

test "prefix_vfs: a pack nothing references is deleted at open" {
    var env: Env = undefined;
    try env.init();
    defer env.deinit();
    {
        const v = try openAt(&env, .{});
        v.close();
    }
    const stray = try env.path("vfs/v/packs/7.pack", .{});
    defer ta.free(stray);
    {
        const f = try Dir.createFileAbsolute(tio, stray, .{});
        defer f.close(tio);
        try f.writePositionalAll(tio, "orphan", 0);
    }
    const v = try openAt(&env, .{});
    defer v.close();
    try testing.expectEqual(@as(usize, 0), try packCount(&env));
    try testing.expectEqual(try onDiskBytes(&env), v.physicalBytes());
}

// ---------------------------------------------------------------- checksum

test "prefix_vfs: a flipped pack byte fails that block's first read and no other" {
    var env: Env = undefined;
    try env.init();
    defer env.deinit();
    const a = try blob(1000, 1);
    defer ta.free(a);
    const b = try blob(1000, 2);
    defer ta.free(b);
    const c = try blob(1000, 3);
    defer ta.free(c);
    {
        const v = try openAt(&env, .{});
        defer v.close();
        const segs = [_]Segment{ .{ .bytes = a }, .{ .bytes = b }, .{ .bytes = c } };
        _ = try v.create("f1", .{ .kind = .kv, .segments = &segs });
        _ = try v.create("f2", onePayload(.kv, a));
        _ = try v.create("f3", onePayload(.kv, c));
        // Blocks written by this process were hashed on the way in.
        const ok = try v.readBytes(ta, "f1");
        ta.free(ok);
        try testing.expectEqual(@as(u64, 0), v.verify_count);
    }
    const pack_path = try env.path("vfs/v/packs/0.pack", .{});
    defer ta.free(pack_path);
    {
        const f = try Dir.openFileAbsolute(tio, pack_path, .{ .mode = .read_write });
        defer f.close(tio);
        var one: [1]u8 = undefined;
        _ = try f.readPositionalAll(tio, &one, 1500);
        one[0] ^= 0xff;
        try f.writePositionalAll(tio, &one, 1500);
    }
    const v = try openAt(&env, .{});
    defer v.close();
    try testing.expectError(error.VfsCorrupt, v.readBytes(ta, "f1"));
    try testing.expectError(error.VfsCorrupt, v.readBytes(ta, "f1"));
    const got2 = try v.readBytes(ta, "f2");
    defer ta.free(got2);
    try testing.expectEqualSlices(u8, a, got2);
    const got3 = try v.readBytes(ta, "f3");
    defer ta.free(got3);
    try testing.expectEqualSlices(u8, c, got3);
}

test "prefix_vfs: a block already verified in this process is not hashed again" {
    var env: Env = undefined;
    try env.init();
    defer env.deinit();
    const a = try blob(1000, 1);
    defer ta.free(a);
    const b = try blob(2000, 2);
    defer ta.free(b);
    {
        const v = try openAt(&env, .{});
        defer v.close();
        const segs = [_]Segment{ .{ .bytes = a }, .{ .bytes = b } };
        _ = try v.create("f", .{ .kind = .kv, .segments = &segs });
    }
    const v = try openAt(&env, .{});
    defer v.close();
    for (0..3) |_| {
        const got = try v.readBytes(ta, "f");
        ta.free(got);
    }
    try testing.expectEqual(@as(u64, 2), v.verify_count);
}

// ---------------------------------------------------------------- accounting and compaction

test "prefix_vfs: physical bytes are the pack, journal and snapshot sizes; logical are the sizes given" {
    var env: Env = undefined;
    try env.init();
    defer env.deinit();
    const v = try openAt(&env, .{ .pack_limit = 30000, .compact_min_bytes = 1 << 30 });
    defer v.close();
    var logical: u64 = 0;
    for (0..SCRIPT_LEN) |i| {
        try script(v, i);
        try testing.expectEqual(try onDiskBytes(&env), v.physicalBytes());
    }
    const rf = try RowFile.init(600);
    defer rf.deinit();
    logical += try v.create("rows", rf.payload(.kv));
    try testing.expectEqual(@as(u64, 600 * ROW), logical);
    try v.compact();
    try testing.expectEqual(try onDiskBytes(&env), v.physicalBytes());
    // Dead = pack bytes - the distinct live blocks' bytes.
    try testing.expect(v.deadBytes() <= v.physicalBytes());
}

test "prefix_vfs: compaction keeps the namespace, empties the journal and survives a reopen" {
    var env: Env = undefined;
    try env.init();
    defer env.deinit();
    var before: []u8 = undefined;
    {
        const v = try openAt(&env, .{ .compact_min_bytes = 1 << 30 });
        defer v.close();
        for (0..SCRIPT_LEN) |i| try script(v, i);
        before = try dump(v);
        try v.compact();
        const after = try dump(v);
        defer ta.free(after);
        try testing.expectEqualStrings(before, after);
        const st = try DiskState.read(&env);
        defer st.deinit();
        try testing.expectEqual(@as(usize, 0), st.journal.len);
        const snap = try env.path("vfs/v/snapshot", .{});
        defer ta.free(snap);
        _ = try Dir.cwd().statFile(tio, snap, .{});
    }
    defer ta.free(before);
    var want: []u8 = undefined;
    {
        const v = try openAt(&env, .{ .compact_min_bytes = 1 << 30 });
        defer v.close();
        const got = try dump(v);
        defer ta.free(got);
        try testing.expectEqualStrings(before, got);
        // Operations after the snapshot replay on top of it.
        try v.mkdirp("later/dir");
        _ = try v.create("later/dir/f", onePayload(.kv, "payload"));
        want = try dump(v);
    }
    defer ta.free(want);
    const r = try openAt(&env, .{ .compact_min_bytes = 1 << 30 });
    defer r.close();
    const again = try dump(r);
    defer ta.free(again);
    try testing.expectEqualStrings(want, again);
}

test "prefix_vfs: a crash during compaction keeps the old snapshot and the journal" {
    var env: Env = undefined;
    try env.init();
    defer env.deinit();
    var want: []u8 = undefined;
    var old_journal: []u8 = undefined;
    var old_snapshot: []u8 = undefined;
    const spath = try env.path("vfs/v/snapshot", .{});
    defer ta.free(spath);
    {
        const v = try openAt(&env, .{ .compact_min_bytes = 1 << 30 });
        defer v.close();
        for (0..10) |i| try script(v, i);
        try v.compact();
        old_snapshot = try Dir.cwd().readFileAlloc(tio, spath, ta, .limited(1 << 24));
        for (10..SCRIPT_LEN) |i| try script(v, i);
        want = try dump(v);
        const st = try DiskState.read(&env);
        old_journal = try ta.dupe(u8, st.journal);
        st.deinit();
        try v.compact();
    }
    defer ta.free(want);
    defer ta.free(old_journal);
    defer ta.free(old_snapshot);
    const jpath = try env.path("vfs/v/journal", .{});
    defer ta.free(jpath);
    const tmp_snap = try env.path("vfs/v/snapshot.tmp", .{});
    defer ta.free(tmp_snap);
    // Cut after the rename, before the journal was emptied, then cut before the rename.
    for ([_]bool{ false, true }) |before_rename| {
        try Dir.cwd().writeFile(tio, .{ .sub_path = jpath, .data = old_journal });
        try Dir.cwd().writeFile(tio, .{ .sub_path = tmp_snap, .data = "half a snapshot" });
        if (before_rename) try Dir.cwd().writeFile(tio, .{ .sub_path = spath, .data = old_snapshot });
        const v = try openAt(&env, .{ .compact_min_bytes = 1 << 30 });
        defer v.close();
        const got = try dump(v);
        defer ta.free(got);
        try testing.expectEqualStrings(want, got);
        try testing.expectError(error.FileNotFound, Dir.cwd().statFile(tio, tmp_snap, .{}));
        try testing.expectEqual(try onDiskBytes(&env), v.physicalBytes());
    }
}

test "prefix_vfs: an unreadable snapshot is dropped and reported, and the tier stays usable" {
    var env: Env = undefined;
    try env.init();
    defer env.deinit();
    {
        const v = try openAt(&env, .{});
        defer v.close();
        for (0..5) |i| try script(v, i);
        try v.compact();
    }
    const snap = try env.path("vfs/v/snapshot", .{});
    defer ta.free(snap);
    {
        const f = try Dir.openFileAbsolute(tio, snap, .{ .mode = .write_only });
        defer f.close(tio);
        try f.writePositionalAll(tio, "xx", 20);
    }
    const v = try openAt(&env, .{});
    defer v.close();
    try testing.expect(v.recovered.snapshot_dropped);
    _ = try v.create("fresh", onePayload(.kv, "ok"));
    try testing.expectEqual(try onDiskBytes(&env), v.physicalBytes());
}

test "prefix_vfs: the journal compacts by itself once it outgrows the threshold" {
    var env: Env = undefined;
    try env.init();
    defer env.deinit();
    var want: []u8 = undefined;
    {
        const v = try openAt(&env, .{ .compact_min_bytes = 2000 });
        defer v.close();
        try v.mkdirp("d");
        for (0..60) |i| {
            const name = try std.fmt.allocPrint(ta, "d/f{d}", .{i});
            defer ta.free(name);
            const x = try blob(100, i);
            defer ta.free(x);
            _ = try v.create(name, onePayload(.kv, x));
        }
        want = try dump(v);
        const snap = try env.path("vfs/v/snapshot", .{});
        defer ta.free(snap);
        _ = try Dir.cwd().statFile(tio, snap, .{});
        const st = try DiskState.read(&env);
        defer st.deinit();
        const snap_len = (try Dir.cwd().statFile(tio, snap, .{})).size;
        try testing.expect(st.journal.len < @max(2000, 2 * snap_len) + 600);
    }
    defer ta.free(want);
    const v = try openAt(&env, .{ .compact_min_bytes = 2000 });
    defer v.close();
    const got = try dump(v);
    defer ta.free(got);
    try testing.expectEqualStrings(want, got);
}

// ---------------------------------------------------------------- the writer's four steps

/// The shape the writer's op sink takes; assigning the Vfs functions to it checks the signatures.
const SinkShape = struct {
    ctx: *anyopaque,
    hashBlocks: *const fn (ctx: *anyopaque, ticket: u64) anyerror!void,
    appendBlocks: *const fn (ctx: *anyopaque, ticket: u64) anyerror!u64,
    fillBlocks: *const fn (ctx: *anyopaque, ticket: u64) anyerror!void,
    journalRecord: *const fn (ctx: *anyopaque, ticket: u64) anyerror!u64,
    publish: *const fn (ctx: *anyopaque, ticket: u64) void,
    abort: *const fn (ctx: *anyopaque, ticket: u64) void,
};

fn sinkOf(v: *Vfs) SinkShape {
    return .{ .ctx = v, .hashBlocks = Vfs.opHashBlocks, .appendBlocks = Vfs.opAppendBlocks, .fillBlocks = Vfs.opFillBlocks, .journalRecord = Vfs.opJournalRecord, .publish = Vfs.opPublish, .abort = Vfs.opAbort };
}

/// `hashBlocks` then `appendBlocks`, as the writer runs them.
fn appendStep(sink: SinkShape, ticket: u64) !u64 {
    try sink.hashBlocks(sink.ctx, ticket);
    return sink.appendBlocks(sink.ctx, ticket);
}

/// A payload of one segment whose bytes the Vfs will own.
fn ownedOne(kind: Kind, bytes: []const u8) !OwnedPayload {
    const segs = try ta.alloc(Segment, 1);
    segs[0] = .{ .bytes = try ta.dupe(u8, bytes) };
    return .{ .kind = kind, .segments = segs };
}

test "prefix_vfs: the writer's steps are separate and only the last shows the file" {
    var env: Env = undefined;
    try env.init();
    defer env.deinit();
    const v = try openAt(&env, .{});
    defer v.close();
    const sink = sinkOf(v);
    try v.mkdirp("e1");
    const x = try blob(5000, 1);
    defer ta.free(x);
    const t = try v.hold("e1/a", .create, try ownedOne(.kv, x));
    try testing.expectEqual(@as(u64, 5000), t.size);
    try testing.expect(v.stat("e1/a") == null);
    const phys = v.physicalBytes();
    try testing.expectEqual(@as(u64, 5000), try appendStep(sink, t.id));
    try sink.fillBlocks(sink.ctx, t.id);
    try testing.expect(v.stat("e1/a") == null);
    try testing.expectEqual(@as(u64, 5000), v.physicalBytes() - phys);
    const journal = try sink.journalRecord(sink.ctx, t.id);
    sink.publish(sink.ctx, t.id);
    try testing.expectEqual(@as(u64, 5000), v.stat("e1/a").?.size);
    try testing.expectEqual(5000 + journal, v.physicalBytes() - phys);
    const got = try v.readBytes(ta, "e1/a");
    defer ta.free(got);
    try testing.expectEqualSlices(u8, x, got);

    // The same bytes under another name append nothing.
    const t2 = try v.hold("e1/b", .create, try ownedOne(.kv, x));
    try testing.expectEqual(@as(u64, 0), try appendStep(sink, t2.id));
    try sink.fillBlocks(sink.ctx, t2.id);
    _ = try sink.journalRecord(sink.ctx, t2.id);
    sink.publish(sink.ctx, t2.id);
    try testing.expectEqual(@as(u32, 1), v.stat("e1/b").?.nlink);
}

test "prefix_vfs: a ticket aborted at any step leaves no file, frees its payload and keeps the lock free" {
    var env: Env = undefined;
    try env.init();
    defer env.deinit();
    const v = try openAt(&env, .{});
    defer v.close();
    const sink = sinkOf(v);
    const live = try blob(1000, 1);
    defer ta.free(live);
    _ = try v.create("live", onePayload(.kv, live));
    const x = try blob(4000, 2);
    defer ta.free(x);

    const held = try v.hold("a", .create, try ownedOne(.kv, x));
    sink.abort(sink.ctx, held.id);
    try testing.expectError(error.UnknownTicket, appendStep(sink, held.id));
    try testing.expectEqual(@as(u64, 0), v.deadBytes());

    const appended = try v.hold("a", .create, try ownedOne(.kv, x));
    _ = try appendStep(sink, appended.id);
    sink.abort(sink.ctx, appended.id);
    try testing.expect(v.stat("a") == null);
    try testing.expectEqual(@as(u64, 4000), v.deadBytes());

    // A record that fails validation releases the lock; the ticket is then aborted.
    const y = try blob(3000, 3);
    defer ta.free(y);
    const clash = try v.hold("live", .create, try ownedOne(.kv, y));
    _ = try appendStep(sink, clash.id);
    try sink.fillBlocks(sink.ctx, clash.id);
    try testing.expectError(error.PathAlreadyExists, sink.journalRecord(sink.ctx, clash.id));
    try testing.expectEqual(@as(u64, 1000), v.stat("live").?.size);
    sink.abort(sink.ctx, clash.id);
    try testing.expectEqual(@as(u64, 4000 + 3000), v.deadBytes());

    const early = try v.hold("b", .create, try ownedOne(.kv, x));
    try testing.expectError(error.NotAppended, sink.journalRecord(sink.ctx, early.id));
    sink.abort(sink.ctx, early.id);
    try testing.expectEqual(try onDiskBytes(&env), v.physicalBytes());
}

test "prefix_vfs: a file held in parts lands as their bytes in order, journals once all are appended, and an abort frees every part" {
    var env: Env = undefined;
    try env.init();
    defer env.deinit();
    const v = try openAt(&env, .{});
    defer v.close();
    const sink = sinkOf(v);
    const x = try blob(5000, 1);
    defer ta.free(x);
    const y = try blob(3000, 2);
    defer ta.free(y);
    const z = try blob(700, 3);
    defer ta.free(z);

    const t = try v.hold("a", .replace, try ownedOne(.kv, x));
    const phys = v.physicalBytes();
    try testing.expectEqual(@as(u64, 3000), try v.holdPart(t.id, try ownedOne(.kv, y)));
    // One part per call, in the order they were held.
    try testing.expectEqual(@as(u64, 5000), try appendStep(sink, t.id));
    try sink.fillBlocks(sink.ctx, t.id);
    try testing.expectError(error.NotAppended, sink.journalRecord(sink.ctx, t.id));
    try testing.expectEqual(@as(u64, 700), try v.holdPart(t.id, try ownedOne(.kv, z)));
    try testing.expectEqual(@as(u64, 3000), try appendStep(sink, t.id));
    try sink.fillBlocks(sink.ctx, t.id);
    try testing.expectEqual(@as(u64, 700), try appendStep(sink, t.id));
    try sink.fillBlocks(sink.ctx, t.id);
    try testing.expect(v.stat("a") == null);
    const journal = try sink.journalRecord(sink.ctx, t.id);
    sink.publish(sink.ctx, t.id);
    try testing.expectEqual(@as(u64, 8700), v.stat("a").?.size);
    try testing.expectEqual(8700 + journal, v.physicalBytes() - phys);
    const got = try v.readBytes(ta, "a");
    defer ta.free(got);
    try testing.expectEqualSlices(u8, x, got[0..5000]);
    try testing.expectEqualSlices(u8, y, got[5000..8000]);
    try testing.expectEqualSlices(u8, z, got[8000..]);

    // A part held for a ticket the writer already dropped is freed, not kept.
    const gone = try v.hold("b", .replace, try ownedOne(.kv, y));
    sink.abort(sink.ctx, gone.id);
    try testing.expectEqual(@as(u64, 0), try v.holdPart(gone.id, try ownedOne(.kv, z)));

    // An abort between parts frees the parts still held and leaves the appended one dead.
    const c1 = try blob(4000, 9);
    defer ta.free(c1);
    const c2 = try blob(2000, 8);
    defer ta.free(c2);
    const cut = try v.hold("c", .replace, try ownedOne(.ssm, c1));
    _ = try v.holdPart(cut.id, try ownedOne(.ssm, c2));
    _ = try appendStep(sink, cut.id);
    sink.abort(sink.ctx, cut.id);
    try testing.expect(v.stat("c") == null);
    try testing.expectEqual(@as(u64, 4000), v.deadBytes());
}

test "prefix_vfs: a read-only open beside a writing one replays its namespace and changes no file" {
    var env: Env = undefined;
    try env.init();
    defer env.deinit();
    const v = try openAt(&env, .{});
    defer v.close();
    const sink = sinkOf(v);
    const x = try blob(5000, 1);
    defer ta.free(x);
    const y = try blob(3000, 2);
    defer ta.free(y);
    try v.mkdirp("e1");
    _ = try v.create("e1/a", onePayload(.kv, x));
    // Blocks appended but not yet journaled: the tail a normal open trims.
    const t = try v.hold("e1/b", .create, try ownedOne(.kv, y));
    _ = try appendStep(sink, t.id);
    try sink.fillBlocks(sink.ctx, t.id);
    const before = try onDiskBytes(&env);

    const r = try openAt(&env, .{ .read_only = true });
    try testing.expectEqual(@as(u64, 5000), r.stat("e1/a").?.size);
    try testing.expect(r.stat("e1/b") == null);
    r.close();
    try testing.expectEqual(before, try onDiskBytes(&env));

    _ = try sink.journalRecord(sink.ctx, t.id);
    sink.publish(sink.ctx, t.id);
    const got = try v.readBytes(ta, "e1/b");
    defer ta.free(got);
    try testing.expectEqualSlices(u8, y, got);
}

test "prefix_vfs: tickets landed in order replay to the same namespace" {
    var env: Env = undefined;
    try env.init();
    defer env.deinit();
    var want: []u8 = undefined;
    {
        const v = try openAt(&env, .{});
        defer v.close();
        const sink = sinkOf(v);
        const a = try blob(3000, 1);
        defer ta.free(a);
        const b = try blob(3000, 2);
        defer ta.free(b);
        // Both are held and their blocks appended before either is journaled, as the writer's queue does.
        const t1 = try v.hold("f", .create, try ownedOne(.kv, a));
        const t2 = try v.hold("f", .replace, try ownedOne(.kv, b));
        _ = try appendStep(sink, t1.id);
        try sink.fillBlocks(sink.ctx, t1.id);
        _ = try appendStep(sink, t2.id);
        try sink.fillBlocks(sink.ctx, t2.id);
        for ([_]Ticket{ t1, t2 }) |t| {
            _ = try sink.journalRecord(sink.ctx, t.id);
            sink.publish(sink.ctx, t.id);
        }
        want = try dump(v);
    }
    defer ta.free(want);
    const r = try openAt(&env, .{});
    defer r.close();
    const got = try dump(r);
    defer ta.free(got);
    try testing.expectEqualStrings(want, got);
}

/// Bytes the pack files hold on the volume (`du`), not their lengths.
fn packAllocated(env: *const Env) !u64 {
    const p = try env.path("vfs/v/packs", .{});
    defer ta.free(p);
    var pdir = try Dir.openDirAbsolute(tio, p, .{ .iterate = true });
    defer pdir.close(tio);
    var total: u64 = 0;
    var it = pdir.iterate();
    while (try it.next(tio)) |e| {
        var zb: [Dir.max_path_bytes + 1]u8 = undefined;
        const z = try std.fmt.bufPrintSentinel(&zb, "{s}/{s}", .{ p, e.name }, 0);
        var st: std.c.Stat = undefined;
        if (std.c.stat(z.ptr, &st) != 0) return error.TestUnexpectedResult;
        total += @as(u64, @intCast(st.blocks)) * 512;
    }
    return total;
}

const six_names = [_][]const u8{ "f0", "f1", "f2", "f3", "f4", "f5" };

/// Six files of 20,000 to 25,000 bytes back to back in one pack; f1, f2 and f4 then die, leaving it partly live.
fn sixThenThreeDie(v: *Vfs, bufs: *[6][]u8) !void {
    for (bufs, 0..) |*b, i| b.* = try blob(20_000 + 1000 * i, i + 1);
    for (six_names, bufs) |n, b| _ = try v.create(n, onePayload(.kv, b));
    for ([_][]const u8{ "f1", "f2", "f4" }) |n| try v.unlink(n);
}

test "prefix_vfs: reclaim gives the volume a partly live pack's dead pages, and the files beside them read back whole" {
    var env: Env = undefined;
    try env.init();
    defer env.deinit();
    const v = try openAt(&env, .{});
    defer v.close();
    var bufs: [6][]u8 = undefined;
    try sixThenThreeDie(v, &bufs);
    defer for (bufs) |b| ta.free(b);
    // The dead bytes stay on the volume until the reclaim: the pack still holds live blocks.
    const full = try packAllocated(&env);
    try testing.expectEqual(@as(u64, 21_000 + 22_000 + 24_000), v.deadBytes());
    const phys = v.physicalBytes();
    const freed = v.reclaim();
    // f1 and f2 died apart and joined: their run frees every whole page inside it.
    try testing.expectEqual(@as(u64, (61440 - 20480) + (106496 - 86016)), freed);
    try testing.expectEqual(full - freed, try packAllocated(&env));
    try testing.expectEqual(try v.testLivePageBytes(), try packAllocated(&env));
    try testing.expectEqual(phys - freed, v.physicalBytes());
    try testing.expectEqual(try onDiskBytes(&env) - freed, v.physicalBytes());
    try testing.expectEqual(@as(u64, 21_000 + 22_000 + 24_000) - freed, v.deadBytes());
    try testing.expectEqual(@as(u64, 0), v.reclaim());
    for ([_]usize{ 0, 3, 5 }) |i| {
        const got = try v.readBytes(ta, six_names[i]);
        defer ta.free(got);
        try testing.expectEqualSlices(u8, bufs[i], got);
    }
    // The pack still goes with its last block.
    for ([_][]const u8{ "f0", "f3", "f5" }) |n| try v.unlink(n);
    try testing.expectEqual(@as(usize, 0), try packCount(&env));
    try testing.expectEqual(try onDiskBytes(&env), v.physicalBytes());
}

test "prefix_vfs: dead runs that meet join, so a page two dead blocks share goes too" {
    var env: Env = undefined;
    try env.init();
    defer env.deinit();
    const v = try openAt(&env, .{});
    defer v.close();
    // Four 3,000-byte blocks at 0, 3000, 6000 and 9000: no one of them covers a whole page.
    var bufs: [4][]u8 = undefined;
    for (&bufs, 0..) |*b, i| b.* = try blob(3000, i + 1);
    defer for (bufs) |b| ta.free(b);
    for (six_names[0..4], bufs) |n, b| _ = try v.create(n, onePayload(.kv, b));
    try testing.expectEqual(@as(u64, 12288), try packAllocated(&env));
    const steps = [_]struct { name: []const u8, freed: u64, held: u64 }{
        .{ .name = "f1", .freed = 0, .held = 12288 },
        .{ .name = "f2", .freed = 4096, .held = 8192 },
        .{ .name = "f0", .freed = 4096, .held = 4096 },
    };
    for (steps) |st| {
        try v.unlink(st.name);
        try testing.expectEqual(st.freed, v.reclaim());
        try testing.expectEqual(st.held, try packAllocated(&env));
        try testing.expectEqual(try v.testLivePageBytes(), try packAllocated(&env));
    }
    const got = try v.readBytes(ta, "f3");
    defer ta.free(got);
    try testing.expectEqualSlices(u8, bufs[3], got);
}

test "prefix_vfs: a block that dies just before a dead run joins it once, live and after a compaction and a reopen" {
    var env: Env = undefined;
    try env.init();
    defer env.deinit();
    // Twelve 1,000-byte blocks back to back; b11 keeps the pack.
    const names = [_][]const u8{ "b0", "b1", "b2", "b3", "b4", "b5", "b6", "b7", "b8", "b9", "b10", "b11" };
    var bufs: [names.len][]u8 = undefined;
    for (&bufs, 0..) |*b, i| b.* = try blob(1000, i + 1);
    defer for (bufs) |b| ta.free(b);
    {
        const v = try openAt(&env, .{ .compact_min_bytes = 1 << 30 });
        defer v.close();
        for (names, bufs) |n, b| _ = try v.create(n, onePayload(.kv, b));
        // b1 and b0 each die just before a run, b3 and b4 just after one.
        for ([_][]const u8{ "b2", "b1", "b0", "b3", "b4" }) |n| {
            try v.unlink(n);
            try v.testCheckDeadRuns();
            _ = v.reclaim();
            try testing.expectEqual(try v.testLivePageBytes(), try packAllocated(&env));
        }
        try v.compact();
        try v.testCheckDeadRuns();
    }
    const v = try openAt(&env, .{ .compact_min_bytes = 1 << 30 });
    defer v.close();
    try v.testCheckDeadRuns();
    _ = v.reclaim();
    // b7 joins runs on both sides, then b5 does.
    for ([_][]const u8{ "b9", "b8", "b6", "b7", "b5" }) |n| {
        try v.unlink(n);
        try v.testCheckDeadRuns();
        _ = v.reclaim();
        try testing.expectEqual(try v.testLivePageBytes(), try packAllocated(&env));
    }
    for ([_]usize{ 10, 11 }) |i| {
        const got = try v.readBytes(ta, names[i]);
        defer ta.free(got);
        try testing.expectEqualSlices(u8, bufs[i], got);
    }
}

test "prefix_vfs: a crash before, between or after a reclaim's punches reopens to the same files, and the open frees the rest" {
    for (0..4) |done| {
        var env: Env = undefined;
        try env.init();
        defer env.deinit();
        const v = try openAt(&env, .{});
        defer v.close();
        var bufs: [6][]u8 = undefined;
        try sixThenThreeDie(v, &bufs);
        defer for (bufs) |b| ta.free(b);
        // Three runs' pages are queued; the crash comes after `done` of them were punched (0: right after the
        // records that killed the blocks were journaled).
        v.punch_limit = done;
        _ = v.reclaim();
        const want = try dump(v);
        defer ta.free(want);
        const clean = try v.testLivePageBytes();

        const r = try openAt(&env, .{});
        defer r.close();
        const got = try dump(r);
        defer ta.free(got);
        // The dump reads every file: a replayed block is checked against its hash on that first read.
        try testing.expectEqualStrings(want, got);
        _ = r.reclaim();
        try testing.expectEqual(clean, try packAllocated(&env));
        try testing.expectEqual(clean, try r.testLivePageBytes());
        try testing.expectEqual(try onDiskBytes(&env) - (21_000 + 22_000 + 24_000 - r.deadBytes()), r.physicalBytes());
    }
}

test "prefix_vfs: a punched block that a lost journal tail brings back fails its read, never reads as zeros" {
    var env: Env = undefined;
    try env.init();
    defer env.deinit();
    var bufs: [6][]u8 = undefined;
    defer for (bufs) |b| ta.free(b);
    var before: []u8 = undefined;
    {
        const v = try openAt(&env, .{});
        defer v.close();
        for (&bufs, 0..) |*b, i| b.* = try blob(20_000 + 1000 * i, i + 1);
        for (six_names, bufs) |n, b| _ = try v.create(n, onePayload(.kv, b));
        const st = try DiskState.read(&env);
        defer st.deinit();
        before = try ta.dupe(u8, st.journal);
        for ([_][]const u8{ "f1", "f2", "f4" }) |n| try v.unlink(n);
        try testing.expect(v.reclaim() > 0);
    }
    defer ta.free(before);
    // A power loss kept the punches and lost the records that killed the blocks.
    const jpath = try env.path("vfs/v/journal", .{});
    defer ta.free(jpath);
    try Dir.cwd().writeFile(tio, .{ .sub_path = jpath, .data = before });
    const r = try openAt(&env, .{});
    defer r.close();
    for (bufs, six_names, 0..) |b, n, i| {
        if (i == 1 or i == 2 or i == 4) {
            try testing.expectError(error.VfsCorrupt, r.readBytes(ta, n));
            continue;
        }
        const got = try r.readBytes(ta, n);
        defer ta.free(got);
        try testing.expectEqualSlices(u8, b, got);
    }
}

test "prefix_vfs: a volume that refuses a punch keeps its dead bytes counted and is not asked again" {
    var env: Env = undefined;
    try env.init();
    defer env.deinit();
    const v = try openAt(&env, .{});
    defer v.close();
    var bufs: [6][]u8 = undefined;
    try sixThenThreeDie(v, &bufs);
    defer for (bufs) |b| ta.free(b);
    const dead = v.deadBytes();
    const phys = v.physicalBytes();
    const full = try packAllocated(&env);
    // A read-only handle stands for a volume without holes: the punch fails as it would there.
    const id = v.active.?;
    const pack_path = try env.path("vfs/v/packs/{d}.pack", .{id});
    defer ta.free(pack_path);
    const ro = try Dir.openFileAbsolute(tio, pack_path, .{});
    defer ro.close(tio);
    const rw = v.testSwapPackFile(id, ro);
    try testing.expectEqual(@as(u64, 0), v.reclaim());
    _ = v.testSwapPackFile(id, rw);
    try testing.expect(v.holes_refused);
    try testing.expectEqual(dead, v.deadBytes());
    try testing.expectEqual(phys, v.physicalBytes());
    try testing.expectEqual(full, try packAllocated(&env));
    try v.unlink("f3");
    try testing.expectEqual(@as(usize, 0), v.holes.items.len);
    try testing.expectEqual(@as(u64, 0), v.reclaim());
    const got = try v.readBytes(ta, "f5");
    defer ta.free(got);
    try testing.expectEqualSlices(u8, bufs[5], got);
}

/// The descriptors this process holds open, probed one by one below 4096.
fn openFds() usize {
    var n: usize = 0;
    for (0..4096) |fd| {
        if (std.c.fcntl(@intCast(fd), std.c.F.GETFD) != -1) n += 1;
    }
    return n;
}

fn highestFd(limit: u64) usize {
    var top: usize = 0;
    for (0..@min(limit, 4096)) |fd| {
        if (std.c.fcntl(@intCast(fd), std.c.F.GETFD) != -1) top = fd;
    }
    return top;
}

/// Takes every free descriptor number below `top` (a soft limit counts numbers, not open descriptors), so the next
/// open past `top` meets the quota; `closeFilled` gives them back.
fn fillFdGaps(top: usize, filled: *std.ArrayList(c_int)) !void {
    for (0..top) |fd| {
        if (std.c.fcntl(@intCast(fd), std.c.F.GETFD) != -1) continue;
        const d = std.c.dup2(2, @intCast(fd));
        if (d < 0) return error.FdGapNotFilled;
        try filled.append(ta, d);
    }
}

fn closeFilled(filled: *std.ArrayList(c_int)) void {
    for (filled.items) |d| _ = std.c.close(d);
    filled.deinit(ta);
}

fn packFileName(buf: []u8, i: usize) []const u8 {
    return std.fmt.bufPrint(buf, "f{d}", .{i}) catch unreachable;
}

test "prefix_vfs: the open pack descriptors stay bounded whatever the number of packs" {
    var env: Env = undefined;
    try env.init();
    defer env.deinit();
    const packs = 3 * max_open_packs;
    var bufs: [packs][2][]u8 = undefined;
    for (&bufs, 0..) |*b, i| b.* = .{ try blob(4096, 2 * i + 1), try blob(4096, 2 * i + 2) };
    defer for (bufs) |b| for (b) |x| ta.free(x);
    var name_buf: [16]u8 = undefined;

    const v = try openAt(&env, .{ .pack_limit = 8192 });
    var reopened = false;
    defer if (!reopened) v.close();
    const bound = openFds() + max_open_packs;
    for (bufs, 0..) |b, i| {
        const segs = [_]Segment{ .{ .bytes = b[0] }, .{ .bytes = b[1] } };
        _ = try v.create(packFileName(&name_buf, i), .{ .kind = .kv, .segments = &segs });
        try testing.expect(openFds() <= bound);
    }
    try testing.expectEqual(@as(usize, packs), try packCount(&env));
    // Every pack read, under the layer's lock and with none held, then written: its second block dies and is punched.
    for (bufs, 0..) |b, i| {
        const name = packFileName(&name_buf, i);
        const got = try v.readBytes(ta, name);
        defer ta.free(got);
        try testing.expectEqualSlices(u8, b[0], got[0..4096]);
        try testing.expect(openFds() <= bound);
    }
    for (bufs, 0..) |b, i| {
        const pf = try v.pinFile(ta, packFileName(&name_buf, i));
        defer v.unpinFile(ta, pf, &.{});
        var got: [4096]u8 = undefined;
        try v.readPlaced(pf.placed[1], 0, &got);
        try testing.expectEqualSlices(u8, b[1], &got);
        try testing.expect(openFds() <= bound);
    }
    for (bufs, 0..) |b, i| {
        _ = try v.replace(packFileName(&name_buf, i), onePayload(.kv, b[0]));
        try testing.expect(v.reclaim() > 0);
        try testing.expect(openFds() <= bound);
    }
    v.close();
    reopened = true;

    const r = try openAt(&env, .{ .pack_limit = 8192 });
    defer r.close();
    try testing.expect(openFds() <= bound);
    for (bufs, 0..) |b, i| {
        const got = try r.readBytes(ta, packFileName(&name_buf, i));
        defer ta.free(got);
        try testing.expectEqualSlices(u8, b[0], got);
        try testing.expect(openFds() <= bound);
    }
}

test "prefix_vfs: a layer of more packs than the soft descriptor limit writes, reads and reopens" {
    var env: Env = undefined;
    try env.init();
    defer env.deinit();
    const saved = try std.posix.getrlimit(.NOFILE);
    defer std.posix.setrlimit(.NOFILE, saved) catch {};
    // Room for the layer's directory, its journal and a listing beside the packs it keeps open.
    const soft = highestFd(saved.cur) + 1 + 8 + max_open_packs;
    try std.posix.setrlimit(.NOFILE, .{ .cur = soft, .max = saved.max });
    const packs = soft + 8;
    var name_buf: [16]u8 = undefined;

    {
        const w = try openAt(&env, .{ .pack_limit = 4096 });
        defer w.close();
        for (0..packs) |i| {
            const b = try blob(4096, i + 1);
            defer ta.free(b);
            _ = try w.create(packFileName(&name_buf, i), onePayload(.kv, b));
        }
    }
    const v = try openAt(&env, .{ .pack_limit = 4096 });
    defer v.close();
    try testing.expectEqual(@as(usize, packs), try packCount(&env));
    for (0..packs) |i| {
        const want = try blob(4096, i + 1);
        defer ta.free(want);
        const got = try v.readBytes(ta, packFileName(&name_buf, i));
        defer ta.free(got);
        try testing.expectEqualSlices(u8, want, got);
    }
}

test "prefix_vfs: a pack open past the descriptor quota closes the least recently used idle pack and tries once more" {
    var env: Env = undefined;
    try env.init();
    defer env.deinit();
    var name_buf: [16]u8 = undefined;
    var bufs: [3][]u8 = undefined;
    for (&bufs, 0..) |*b, i| b.* = try blob(4096, i + 1);
    defer for (bufs) |b| ta.free(b);
    {
        const w = try openAt(&env, .{ .pack_limit = 4096 });
        defer w.close();
        for (bufs, 0..) |b, i| _ = try w.create(packFileName(&name_buf, i), onePayload(.kv, b));
    }
    const v = try openAt(&env, .{ .pack_limit = 4096 });
    defer v.close();
    const saved = try std.posix.getrlimit(.NOFILE);
    defer std.posix.setrlimit(.NOFILE, saved) catch {};
    for (0..2) |i| ta.free(try v.readBytes(ta, packFileName(&name_buf, i)));

    // A gap below the highest descriptor, as tests that ran before leave one.
    const gap = std.c.dup(2);
    const above = std.c.dup(2);
    defer _ = std.c.close(above);
    _ = std.c.close(gap);

    // No descriptor left: pack 2 opens in place of pack 0, the least recently used.
    const top = highestFd(saved.cur) + 1;
    var filled: std.ArrayList(c_int) = .empty;
    defer closeFilled(&filled);
    try fillFdGaps(top, &filled);
    try std.posix.setrlimit(.NOFILE, .{ .cur = top, .max = saved.max });
    const got = try v.readBytes(ta, packFileName(&name_buf, 2));
    defer ta.free(got);
    try testing.expectEqualSlices(u8, bufs[2], got);
    try testing.expect(!v.testPackOpen(0) and v.testPackOpen(1) and v.testPackOpen(2));

    // Closing one pack frees no descriptor under the limit: the second try fails, and the open says why.
    try std.posix.setrlimit(.NOFILE, .{ .cur = 3, .max = saved.max });
    try testing.expectError(error.ProcessFdQuotaExceeded, v.readBytes(ta, packFileName(&name_buf, 0)));
    try testing.expect(!v.testPackOpen(1) and v.testPackOpen(2));
}

test "prefix_vfs: read_only open reads data and pins extents without modifying disk and rejects mutations" {
    var env: Env = undefined;
    try env.init();
    defer env.deinit();
    const x = try blob(5000, 11);
    defer ta.free(x);
    {
        const w = try openAt(&env, .{});
        defer w.close();
        try w.mkdirp("e1");
        _ = try w.create("e1/a", onePayload(.kv, x));
    }
    const before = try onDiskBytes(&env);

    const r = try openAt(&env, .{ .read_only = true });
    defer r.close();
    const got = try r.readBytes(ta, "e1/a");
    defer ta.free(got);
    try testing.expectEqualSlices(u8, x, got);

    const pf = try r.pinFile(ta, "e1/a");
    defer r.unpinFile(ta, pf, &.{});
    var buf: [64]u8 = undefined;
    try r.readPlaced(pf.placed[0], 0, &buf);
    try testing.expectEqualSlices(u8, x[0..64], &buf);
    try testing.expect(r.physicalBytes() >= 5000);

    try testing.expectError(error.AccessDenied, r.compact());
    try testing.expectError(error.AccessDenied, r.mkdirp("ro_fail"));
    try testing.expectEqual(before, try onDiskBytes(&env));
}

test "prefix_vfs: corrupt journal unlink on dir and cyclic rename fail cleanly without leaking or recursing" {
    // Part 1: corrupt .unlink targeting a directory must not detach/leak the directory.
    {
        var env: Env = undefined;
        try env.init();
        defer env.deinit();
        const x = try blob(256, 21);
        defer ta.free(x);
        {
            const w = try openAt(&env, .{});
            defer w.close();
            try w.mkdirp("d");
            _ = try w.create("d/f", onePayload(.kv, x));
            var e: Enc = .{ .a = ta };
            defer e.list.deinit(ta);
            try encodeRec(&e, w.seq + 1, .{ .unlink = "d" });
            try w.journal.writePositionalAll(tio, e.list.items, w.journal_len);
        }
        const v = try openAt(&env, .{});
        defer v.close();
        try testing.expect(v.stat("d") != null);
        try testing.expect(v.stat("d/f") != null);
        try testing.expect(v.recovered.journal_torn_bytes > 0);
    }

    // Part 2: corrupt .rename moving a dir into itself must not create a cycle or leak.
    {
        var env: Env = undefined;
        try env.init();
        defer env.deinit();
        {
            const w = try openAt(&env, .{});
            defer w.close();
            try w.mkdirp("d");
            var e: Enc = .{ .a = ta };
            defer e.list.deinit(ta);
            try encodeRec(&e, w.seq + 1, .{ .rename = .{ .from = "d", .to = "d/self" } });
            try w.journal.writePositionalAll(tio, e.list.items, w.journal_len);
        }
        const v = try openAt(&env, .{});
        defer v.close();
        try testing.expect(v.stat("d") != null);
        try testing.expect(v.stat("d/self") == null);
    }
}

test "prefix_vfs: corrupt journal u32 block offset overflow does not panic in markGaps or leave orphan blocks" {
    var env: Env = undefined;
    try env.init();
    defer env.deinit();
    const ok_data = try blob(512, 31);
    defer ta.free(ok_data);
    {
        const w = try openAt(&env, .{});
        defer w.close();
        _ = try w.create("ok", onePayload(.kv, ok_data));
        var e: Enc = .{ .a = ta };
        defer e.list.deinit(ta);
        const bad_refs = [_]Ref{
            .{ .ext = .{ .addr = .{ .xxh = 0x1111, .wy = 0x2222 }, .len = 64, .tensor = UNTAGGED, .group = UNTAGGED }, .pack = 99, .off = 0, .kind = .kv },
            .{ .ext = .{ .addr = .{ .xxh = 0x3333, .wy = 0x4444 }, .len = 64, .tensor = UNTAGGED, .group = UNTAGGED }, .pack = 0, .off = std.math.maxInt(u32) - 16, .kind = .kv },
        };
        try encodeRec(&e, w.seq + 1, .{ .put = .{ .path = "bad", .ino = w.next_ino, .mtime = 1, .kind = .kv, .keep = 0, .refs = &bad_refs } });
        try w.journal.writePositionalAll(tio, e.list.items, w.journal_len);
    }
    const v = try openAt(&env, .{});
    defer v.close();
    try testing.expect(v.stat("bad") == null);
    const got = try v.readBytes(ta, "ok");
    defer ta.free(got);
    try testing.expectEqualSlices(u8, ok_data, got);
    // No 0-ref orphan block from the rejected frame should remain in self.blocks.
    try testing.expect(!v.blocks.contains(.{ .addr = .{ .xxh = 0x1111, .wy = 0x2222 }, .len = 64 }));
}

test "prefix_vfs: truncated pack and readPlaced overflow do not underflow accounting or panic" {
    var env: Env = undefined;
    try env.init();
    defer env.deinit();
    const a = try blob(32768, 41);
    defer ta.free(a);
    const b = try blob(32768, 42);
    defer ta.free(b);
    {
        const w = try openAt(&env, .{});
        defer w.close();
        _ = try w.create("a", onePayload(.kv, a));
        _ = try w.create("b", onePayload(.kv, b));
        try w.unlink("a");
    }
    // Truncate pack 0 below block b's offset and live_bytes.
    {
        const p0 = try env.path("vfs/v/packs/0.pack", .{});
        defer ta.free(p0);
        const f = try Dir.openFileAbsolute(tio, p0, .{ .mode = .read_write });
        defer f.close(tio);
        try f.setLength(tio, 4096);
    }
    const v = try openAt(&env, .{});
    defer v.close();
    _ = v.reclaim();
    _ = v.physicalBytes();
    _ = v.deadBytes();
    _ = v.bytesBeyondEmpty();

    const pf = try v.pinFile(ta, "b");
    defer v.unpinFile(ta, pf, &.{});
    var dst: [8]u8 = undefined;
    try testing.expectError(error.VfsCorrupt, v.readPlaced(pf.placed[0], std.math.maxInt(u64), &dst));
    try testing.expectError(error.VfsCorrupt, v.readPlaced(.{ .pack = pf.placed[0].pack, .off = std.math.maxInt(u64), .len = 32, .tensor = UNTAGGED, .group = UNTAGGED, .xxh = 0, .verified = true }, 4, &dst));
}

test "prefix_vfs: truncated pack is not reused as active and markDead clamps to pack size" {
    var env: Env = undefined;
    try env.init();
    defer env.deinit();
    const a = try blob(16384, 51);
    defer ta.free(a);
    const b = try blob(16384, 52);
    defer ta.free(b);
    const c = try blob(16384, 53);
    defer ta.free(c);
    {
        const w = try openAt(&env, .{});
        defer w.close();
        _ = try w.create("a", onePayload(.kv, a));
        _ = try w.create("b", onePayload(.kv, b));
    }
    // Truncate pack 0 so b's extent lies past EOF.
    {
        const p0 = try env.path("vfs/v/packs/0.pack", .{});
        defer ta.free(p0);
        const f = try Dir.openFileAbsolute(tio, p0, .{ .mode = .read_write });
        defer f.close(tio);
        try f.setLength(tio, 4096);
    }
    const v = try openAt(&env, .{});
    defer v.close();
    // Truncated pack 0 must NOT be selected as active (appending would collide with b's offsets).
    try testing.expect(v.active == null);
    // Writing a new file opens a fresh pack (pack 1), leaving pack 0 untouched, and reads back cleanly.
    _ = try v.create("c", onePayload(.kv, c));
    try testing.expect(v.active != null and v.active.? != 0);
    const got_c = try v.readBytes(ta, "c");
    defer ta.free(got_c);
    try testing.expectEqualSlices(u8, c, got_c);
    // Unlinking b on the truncated pack must not queue holes past pack 0's on-disk size.
    try v.unlink("b");
    _ = v.reclaim();
    if (v.packs.get(0)) |p0| try testing.expect(p0.holes <= p0.size);
}

test "prefix_vfs: recover propagates OutOfMemory without deleting snapshot or truncating journal" {
    var env: Env = undefined;
    try env.init();
    defer env.deinit();
    const a = try blob(4096, 61);
    defer ta.free(a);
    const b = try blob(4096, 62);
    defer ta.free(b);
    {
        const w = try openAt(&env, .{});
        defer w.close();
        _ = try w.create("a", onePayload(.kv, a));
        try w.compact();
        _ = try w.create("b", onePayload(.kv, b));
    }
    const root = try env.path("vfs", .{});
    defer ta.free(root);
    // Walk failing allocations during Vfs.open: every failure must be OutOfMemory and must never destroy the on-disk state.
    var fail_idx: usize = 0;
    while (fail_idx < 64) : (fail_idx += 1) {
        var fa = testing.FailingAllocator.init(ta, .{ .fail_index = fail_idx });
        const opened = Vfs.open(fa.allocator(), tio, root, .{});
        if (opened) |vfs| {
            vfs.close();
            break;
        } else |err| {
            try testing.expectEqual(error.OutOfMemory, err);
        }
    }
    // Reopen cleanly with real allocator: snapshot and journal must both still be intact (both a and b exist).
    const v = try openAt(&env, .{});
    defer v.close();
    try testing.expect(!v.recovered.snapshot_dropped);
    try testing.expectEqual(@as(u64, 0), v.recovered.journal_torn_bytes);
    const got_a = try v.readBytes(ta, "a");
    defer ta.free(got_a);
    const got_b = try v.readBytes(ta, "b");
    defer ta.free(got_b);
    try testing.expectEqualSlices(u8, a, got_a);
    try testing.expectEqualSlices(u8, b, got_b);
}

test "prefix_vfs: OOM during journalRecord or commit leaves journal and in-memory tree consistent" {
    var env: Env = undefined;
    try env.init();
    defer env.deinit();
    const root = try env.path("vfs", .{});
    defer ta.free(root);
    const x = try blob(2048, 71);
    defer ta.free(x);
    const y = try blob(2048, 72);
    defer ta.free(y);

    var fa = testing.FailingAllocator.init(ta, .{});
    const v = try Vfs.open(fa.allocator(), tio, root, .{});
    defer v.close();
    _ = try v.create("x", onePayload(.kv, x));

    // Hold a ticket for "y", hash/append/fill with real capacity, then fail allocations during journalRecord.
    const t = try v.stageReplace("y", onePayload(.kv, y));
    // Trigger OOM on the first allocation inside journalRecord (prepareRec / buildRec).
    fa.fail_index = fa.alloc_index;
    const jres = v.journalRecord(t.id);
    fa.fail_index = std.math.maxInt(usize);
    try testing.expectError(error.OutOfMemory, jres);
    // Ticket must still be abortable and "y" must NOT be in the tree or journal.
    v.abortTicket(t.id);
    try testing.expect(v.stat("y") == null);

    // Reopen from disk to confirm no orphan journal record for "y" was written.
    const v2 = try openAt(&env, .{ .read_only = true });
    defer v2.close();
    try testing.expect(v2.stat("x") != null);
    try testing.expect(v2.stat("y") == null);
}

test "prefix_vfs: compaction failures in publishTicket and settle increment compact_failures cleanly" {
    var env: Env = undefined;
    try env.init();
    defer env.deinit();

    const v = try openAt(&env, .{ .compact_min_bytes = 1 });
    defer v.close();
    try testing.expectEqual(@as(u64, 0), v.compactFailures());

    // Block `snapshot.tmp` creation with a directory so `compactLocked` fails with a real OS error (`error.IsDir`).
    const blocker = try env.path("vfs/v/snapshot.tmp", .{});
    defer ta.free(blocker);
    try io_util.makeDirPath(tio, blocker);
    var blocker_removed = false;
    defer if (!blocker_removed) {
        if (Dir.openDirAbsolute(tio, std.fs.path.dirname(blocker).?, .{})) |d| {
            var vdir = d;
            defer vdir.close(tio);
            vdir.deleteTree(tio, "snapshot.tmp") catch {};
        } else |_| {}
    };

    // 1) `settle` auto-compaction path (`mkdirp` -> `commit` -> `settle` -> `compactLocked`).
    try v.mkdirp("d1");
    try testing.expectEqual(@as(u64, 1), v.compactFailures());
    try testing.expect(v.journal_len > 0);

    // 2) `publishTicket` auto-compaction path (`create` -> `publish` -> `publishTicket` -> `compactLocked`).
    const payload = try blob(512, 81);
    defer ta.free(payload);
    _ = try v.create("d1/f", onePayload(.kv, payload));
    try testing.expectEqual(@as(u64, 2), v.compactFailures());
    try testing.expect(v.journal_len > 0);

    // Removing the blocker allows the next auto-compaction to succeed without incrementing failures further.
    {
        var vdir = try Dir.openDirAbsolute(tio, std.fs.path.dirname(blocker).?, .{});
        defer vdir.close(tio);
        try vdir.deleteTree(tio, "snapshot.tmp");
        blocker_removed = true;
    }
    try v.mkdirp("d2");
    try testing.expectEqual(@as(u64, 2), v.compactFailures());
    try testing.expectEqual(@as(u64, 0), v.journal_len);

    // Rate-limit helper logs on failure 1, powers of two up to 1024, then every 1024th.
    try testing.expect(!shouldWarnFailure(0));
    try testing.expect(shouldWarnFailure(1));
    try testing.expect(shouldWarnFailure(2));
    try testing.expect(!shouldWarnFailure(3));
    try testing.expect(shouldWarnFailure(4));
    try testing.expect(shouldWarnFailure(1024));
    try testing.expect(!shouldWarnFailure(1025));
    try testing.expect(shouldWarnFailure(2048));
}

test "prefix_vfs: pack delete failures in dropPack and stray recovery increment pack_delete_failures" {
    var env: Env = undefined;
    try env.init();
    defer env.deinit();

    const packs_dir = try env.path("vfs/v/packs", .{});
    defer ta.free(packs_dir);
    var packs_z_buf: [Dir.max_path_bytes + 1]u8 = undefined;
    @memcpy(packs_z_buf[0..packs_dir.len], packs_dir);
    packs_z_buf[packs_dir.len] = 0;
    const packs_z: [*:0]const u8 = @ptrCast(&packs_z_buf);
    defer _ = std.c.chmod(packs_z, 0o700);

    // 1) `dropPack` delete failure when `packs/` denies unlink.
    {
        const v = try openAt(&env, .{});
        defer v.close();
        const data = try blob(4096, 82);
        defer ta.free(data);
        _ = try v.create("a", onePayload(.kv, data));
        try testing.expectEqual(@as(u64, 0), v.packDeleteFailures());
        try testing.expectEqual(@as(c_int, 0), std.c.chmod(packs_z, 0o500));
        try v.unlink("a");
        try testing.expectEqual(@as(u64, 1), v.packDeleteFailures());
        _ = std.c.chmod(packs_z, 0o700);
    }

    // 2) `attachPacks` stray pack cleanup delete failure on open.
    {
        var pdir = try Dir.openDirAbsolute(tio, packs_dir, .{});
        defer pdir.close(tio);
        try pdir.writeFile(tio, .{ .sub_path = "99.pack", .data = "stray" });
    }
    try testing.expectEqual(@as(c_int, 0), std.c.chmod(packs_z, 0o500));
    {
        const v2 = try openAt(&env, .{});
        defer v2.close();
        try testing.expect(v2.packDeleteFailures() >= 1);
    }
    try testing.expectEqual(@as(c_int, 0), std.c.chmod(packs_z, 0o700));

    // 3) Clean reopen deletes stray packs with 0 pack delete failures (and ignores already-deleted dead packs).
    {
        const v3 = try openAt(&env, .{});
        defer v3.close();
        try testing.expectEqual(@as(u64, 0), v3.packDeleteFailures());
        try testing.expectEqual(@as(usize, 0), try packCount(&env));
    }
}

test "prefix_vfs: failed apply with failed rollback setLength marks VFS broken and rejects subsequent commits with VfsBroken" {
    var env: Env = undefined;
    try env.init();
    defer env.deinit();

    const v = try openAt(&env, .{});
    defer v.close();
    const ok_bytes = try blob(2048, 83);
    defer ta.free(ok_bytes);
    _ = try v.create("ok", onePayload(.kv, ok_bytes));

    // Part 1: apply fails, rollback `setLength` SUCCEEDS -> VFS stays healthy and subsequent commits work.
    const len_before = v.journal_len;
    v.fail_apply_once = true;
    try testing.expectError(error.OutOfMemory, v.mkdirp("rolled_back"));
    try testing.expect(!v.isBroken());
    try testing.expect(v.stat("rolled_back") == null);
    try testing.expectEqual(len_before, v.journal_len);
    try v.mkdirp("after_ok");
    try testing.expect(v.stat("after_ok") != null);

    // Part 2: apply fails AND rollback `setLength` fails -> VFS is marked broken and all subsequent writes return VfsBroken.
    v.fail_apply_once = true;
    v.fail_rollback_set_length = true;
    try testing.expectError(error.OutOfMemory, v.mkdirp("doomed"));
    try testing.expect(v.isBroken());
    try testing.expect(v.stat("doomed") == null);

    try testing.expectError(error.VfsBroken, v.mkdirp("next"));
    try testing.expectError(error.VfsBroken, v.mkdirExclusive("next2"));
    try testing.expectError(error.VfsBroken, v.create("f", onePayload(.kv, ok_bytes)));
    try testing.expectError(error.VfsBroken, v.replace("ok", onePayload(.kv, ok_bytes)));
    try testing.expectError(error.VfsBroken, v.writeBytes("w", .meta, ok_bytes));
    try testing.expectError(error.VfsBroken, v.appendBytes("ok", 0, "abc"));
    try testing.expectError(error.VfsBroken, v.setLength("ok", 16));
    try testing.expectError(error.VfsBroken, v.link("ok", "ok_link"));
    try testing.expectError(error.VfsBroken, v.unlink("ok"));
    try testing.expectError(error.VfsBroken, v.rename("ok", "ok_moved"));
    try testing.expectError(error.VfsBroken, v.deleteTree("after_ok"));
    try testing.expectError(error.VfsBroken, v.touch("ok", v.nowNs()));
    try testing.expectError(error.VfsBroken, v.compact());
    {
        const seg_copy = try ta.dupe(u8, "held");
        const segs = try ta.alloc(Segment, 1);
        segs[0] = .{ .bytes = seg_copy };
        try testing.expectError(error.VfsBroken, v.hold("h", .replace, .{ .kind = .meta, .segments = segs }));
    }
    try testing.expectEqual(@as(u64, 0), v.reclaim());

    // Existing committed data remains readable while writes stay disabled.
    const got = try v.readBytes(ta, "ok");
    defer ta.free(got);
    try testing.expectEqualSlices(u8, ok_bytes, got);
}

test "prefix_vfs: concurrent mutators racing markBroken see VfsBroken under lock without writing packs or punching holes" {
    var env: Env = undefined;
    try env.init();
    defer env.deinit();

    const v = try openAt(&env, .{});
    defer v.close();

    try v.mkdirp("existing_dir");
    const ok_bytes = try blob(4096, 91);
    defer ta.free(ok_bytes);
    _ = try v.create("ok", onePayload(.kv, ok_bytes));

    // Queue at least one whole punchable dead page so a raced `reclaim()` would punch if not gated under lock.
    const dead_bytes = try blob(65536, 92);
    defer ta.free(dead_bytes);
    const keep_bytes = try blob(4096, 93);
    defer ta.free(keep_bytes);
    _ = try v.create("dead", onePayload(.kv, dead_bytes));
    _ = try v.create("keep", onePayload(.kv, keep_bytes));
    try v.unlink("dead");
    try testing.expect(v.holes.items.len > 0);

    // Hold two live tickets: one for `holdPart` and one parked in unlocked `hashBlocks` via `Gate`.
    const t_part = blk: {
        const seg_copy = try ta.dupe(u8, "part0");
        errdefer ta.free(seg_copy);
        const segs = try ta.alloc(Segment, 1);
        errdefer ta.free(segs);
        segs[0] = .{ .bytes = seg_copy };
        break :blk try v.hold("held_target", .create, .{ .kind = .meta, .segments = segs });
    };
    defer v.abortTicket(t_part.id);

    const t_hash = blk: {
        const seg_copy = try ta.dupe(u8, "hash_target_bytes");
        errdefer ta.free(seg_copy);
        const segs = try ta.alloc(Segment, 1);
        errdefer ta.free(segs);
        segs[0] = .{ .bytes = seg_copy };
        break :blk try v.hold("hash_target", .create, .{ .kind = .meta, .segments = segs });
    };
    defer v.abortTicket(t_hash.id);

    const fresh_stage = try blob(4096, 94);
    defer ta.free(fresh_stage);
    const fresh_append = try blob(2048, 95);
    defer ta.free(fresh_append);

    const owned_hold = blk: {
        const seg_copy = try ta.dupe(u8, "raced_hold_bytes");
        errdefer ta.free(seg_copy);
        const segs = try ta.alloc(Segment, 1);
        errdefer ta.free(segs);
        segs[0] = .{ .bytes = seg_copy };
        break :blk OwnedPayload{ .kind = .meta, .segments = segs };
    };
    const owned_part = blk: {
        const seg_copy = try ta.dupe(u8, "raced_part_bytes");
        errdefer ta.free(seg_copy);
        const segs = try ta.alloc(Segment, 1);
        errdefer ta.free(segs);
        segs[0] = .{ .bytes = seg_copy };
        break :blk OwnedPayload{ .kind = .meta, .segments = segs };
    };

    const packTotal = struct {
        fn run(vfs: *Vfs) u64 {
            var total: u64 = 0;
            var it = vfs.packs.valueIterator();
            while (it.next()) |p| total += p.size;
            return total;
        }
    }.run;

    const blocks_before = v.blocks.count();
    const holes_before = v.holes.items.len;
    const tickets_before = v.tickets.count();
    const pack_bytes_before = packTotal(v);

    const Shared = struct {
        v: *Vfs,
        started: std.atomic.Value(usize) = .init(0),
        fresh_stage: []const u8,
        fresh_append: []const u8,
        ok_len: u64,
        part_ticket: u64,
        hash_ticket: u64,
        owned_hold: OwnedPayload,
        owned_part: OwnedPayload,

        res_stage: anyerror!Ticket = error.Unexpected,
        res_reclaim: u64 = std.math.maxInt(u64),
        res_hold: anyerror!Ticket = error.Unexpected,
        res_hold_part: anyerror!u64 = error.Unexpected,
        res_hash: anyerror!void = error.Unexpected,
        res_append: anyerror!void = error.Unexpected,
        res_set_len: anyerror!void = error.Unexpected,
        res_mkdirp: anyerror!void = error.Unexpected,
        res_deltree: anyerror!void = error.Unexpected,
        res_rename: anyerror!void = error.Unexpected,
        res_touch: anyerror!void = error.Unexpected,
        res_link: anyerror!void = error.Unexpected,
        res_unlink: anyerror!void = error.Unexpected,
        res_mkdir_excl: anyerror!void = error.Unexpected,

        fn wStage(s: *@This()) void {
            _ = s.started.fetchAdd(1, .release);
            s.res_stage = s.v.stageCreate("raced_stage", onePayload(.kv, s.fresh_stage));
        }
        fn wReclaim(s: *@This()) void {
            _ = s.started.fetchAdd(1, .release);
            s.res_reclaim = s.v.reclaim();
        }
        fn wHold(s: *@This()) void {
            _ = s.started.fetchAdd(1, .release);
            s.res_hold = s.v.hold("raced_hold", .create, s.owned_hold);
        }
        fn wHoldPart(s: *@This()) void {
            _ = s.started.fetchAdd(1, .release);
            s.res_hold_part = s.v.holdPart(s.part_ticket, s.owned_part);
        }
        fn wHash(s: *@This()) void {
            s.res_hash = s.v.hashBlocks(s.hash_ticket);
        }
        fn wAppend(s: *@This()) void {
            _ = s.started.fetchAdd(1, .release);
            s.res_append = s.v.appendBytes("ok", 0, s.fresh_append);
        }
        fn wSetLen(s: *@This()) void {
            _ = s.started.fetchAdd(1, .release);
            s.res_set_len = s.v.setLength("ok", s.ok_len);
        }
        fn wMkdirp(s: *@This()) void {
            _ = s.started.fetchAdd(1, .release);
            s.res_mkdirp = s.v.mkdirp("existing_dir");
        }
        fn wDeltree(s: *@This()) void {
            _ = s.started.fetchAdd(1, .release);
            s.res_deltree = s.v.deleteTree("missing");
        }
        fn wRename(s: *@This()) void {
            _ = s.started.fetchAdd(1, .release);
            s.res_rename = s.v.rename("ok", "ok");
        }
        fn wTouch(s: *@This()) void {
            _ = s.started.fetchAdd(1, .release);
            s.res_touch = s.v.touch("existing_dir", 12345);
        }
        fn wLink(s: *@This()) void {
            _ = s.started.fetchAdd(1, .release);
            s.res_link = s.v.link("missing", "raced_link");
        }
        fn wUnlink(s: *@This()) void {
            _ = s.started.fetchAdd(1, .release);
            s.res_unlink = s.v.unlink("existing_dir");
        }
        fn wMkdirExcl(s: *@This()) void {
            _ = s.started.fetchAdd(1, .release);
            s.res_mkdir_excl = s.v.mkdirExclusive("existing_dir");
        }
    };

    var sh: Shared = .{
        .v = v,
        .fresh_stage = fresh_stage,
        .fresh_append = fresh_append,
        .ok_len = ok_bytes.len,
        .part_ticket = t_part.id,
        .hash_ticket = t_hash.id,
        .owned_hold = owned_hold,
        .owned_part = owned_part,
    };

    // Park `hashBlocks` inside its unlocked hashing phase before acquiring `v.lock()`.
    var hash_gate: Gate = .{ .at = .hash };
    v.gate = &hash_gate;
    const hash_thread = try std.Thread.spawn(.{}, Shared.wHash, .{&sh});
    while (!hash_gate.entered.load(.acquire)) {
        std.Io.sleep(tio, .fromMilliseconds(1), .real) catch {};
    }

    // Hold the VFS lock so every spawned worker passes any unlocked `isBroken()` pre-check and blocks on `v.lock()`.
    v.lock();
    var locked = true;
    defer if (locked) v.unlock();
    hash_gate.open.store(true, .release);

    const threads = [_]std.Thread{
        try std.Thread.spawn(.{}, Shared.wStage, .{&sh}),
        try std.Thread.spawn(.{}, Shared.wReclaim, .{&sh}),
        try std.Thread.spawn(.{}, Shared.wHold, .{&sh}),
        try std.Thread.spawn(.{}, Shared.wHoldPart, .{&sh}),
        try std.Thread.spawn(.{}, Shared.wAppend, .{&sh}),
        try std.Thread.spawn(.{}, Shared.wSetLen, .{&sh}),
        try std.Thread.spawn(.{}, Shared.wMkdirp, .{&sh}),
        try std.Thread.spawn(.{}, Shared.wDeltree, .{&sh}),
        try std.Thread.spawn(.{}, Shared.wRename, .{&sh}),
        try std.Thread.spawn(.{}, Shared.wTouch, .{&sh}),
        try std.Thread.spawn(.{}, Shared.wLink, .{&sh}),
        try std.Thread.spawn(.{}, Shared.wUnlink, .{&sh}),
        try std.Thread.spawn(.{}, Shared.wMkdirExcl, .{&sh}),
    };

    while (sh.started.load(.acquire) < threads.len) {
        std.Io.sleep(tio, .fromMilliseconds(1), .real) catch {};
    }
    // Give workers time to complete unlocked pre-work (hashing/allocs) and park on `v.mutex`.
    std.Io.sleep(tio, .fromMilliseconds(20), .real) catch {};

    // Trigger failed apply + failed rollback `setLength` while holding `v.lock()` -> marks VFS broken.
    v.fail_apply_once = true;
    v.fail_rollback_set_length = true;
    try testing.expectError(error.OutOfMemory, v.commit(.{ .mkdir = .{ .path = "doomed", .ino = v.next_ino } }));
    try testing.expect(v.isBroken());

    v.unlock();
    locked = false;

    hash_thread.join();
    for (threads) |t| t.join();

    // Clean up any accidentally-created tickets before assertions so RED failures don't also trigger leak noise.
    if (sh.res_stage) |t| v.abortTicket(t.id) else |_| {}
    if (sh.res_hold) |t| v.abortTicket(t.id) else |_| {}

    try testing.expectError(error.VfsBroken, sh.res_stage);
    try testing.expectEqual(@as(u64, 0), sh.res_reclaim);
    try testing.expectError(error.VfsBroken, sh.res_hold);
    try testing.expectError(error.VfsBroken, sh.res_hold_part);
    try testing.expectError(error.VfsBroken, sh.res_hash);
    try testing.expectError(error.VfsBroken, sh.res_append);
    try testing.expectError(error.VfsBroken, sh.res_set_len);
    try testing.expectError(error.VfsBroken, sh.res_mkdirp);
    try testing.expectError(error.VfsBroken, sh.res_deltree);
    try testing.expectError(error.VfsBroken, sh.res_rename);
    try testing.expectError(error.VfsBroken, sh.res_touch);
    try testing.expectError(error.VfsBroken, sh.res_link);
    try testing.expectError(error.VfsBroken, sh.res_unlink);
    try testing.expectError(error.VfsBroken, sh.res_mkdir_excl);

    try testing.expectEqual(blocks_before, v.blocks.count());
    try testing.expectEqual(holes_before, v.holes.items.len);
    try testing.expectEqual(tickets_before, v.tickets.count());
    try testing.expectEqual(pack_bytes_before, packTotal(v));
    try testing.expect(v.tickets.get(t_hash.id).?.hashed == null);
}
