//! The engine's Metal pipeline recipes on disk, so a load makes its pipelines without running a forward to find them.
//! A manifest lists every pipeline a complete warm made: the kernel's source text and entry point, or the metallib
//! function and its constants. It lives in `<root>/<scope>-<build>/manifest.bin`: `scope` names the pack and the shape
//! of its warm, `build` the binary, metal library, GPU and OS that turn a recipe into code. This file reads and writes
//! the format and the directory; it touches no MLX and no GPU.

const std = @import("std");
const metal = @import("metal.zig");
const expectError = @import("test_expect.zig").expectError;
const shared_cell = @import("shared_cell.zig");

pub const version: u32 = 3;
const magic = "SUSHIPLM";
pub const file_name = "manifest.bin";
pub const archive_file_name = "archive.bin";
pub const archives_dir_name = "archives";
/// Process-wide pipeline manifest root and unique temp-file counter, shared across units.
const ManifestState = struct {
    temp_seq: std.atomic.Value(u32) = .init(0),
    configured_buf: [std.fs.max_path_bytes]u8 = @splat(0),
    configured_len: usize = 0,
};
pub const state_cell = shared_cell.SharedOwned(.cooler, ManifestState, "pipeline_manifest_state", .{});

pub const Kind = enum(u8) {
    /// A function of `sushi.metallib` made as it is: `function` is its name and `key` the engine's table key.
    stock = 1,
    /// A metallib function specialised by boolean and int constants: `key` is MLX's name for the set.
    stock_flags = 2,
    /// A kernel compiled from `text`, whose entry point is `function`.
    source = 3,
    /// No pipeline: `key` names a warm that the recipes before it make whole, so a load that made them all can skip it.
    marker = 4,
};

pub const Recipe = struct {
    kind: Kind,
    function: []const u8,
    key: []const u8 = "",
    text: []const u8 = "",
    flags: []const metal.Flag = &.{},
    ints: []const metal.IntConstant = &.{},

    pub fn eql(a: Recipe, b: Recipe) bool {
        if (a.kind != b.kind or a.flags.len != b.flags.len or a.ints.len != b.ints.len) return false;
        if (!std.mem.eql(u8, a.function, b.function) or !std.mem.eql(u8, a.key, b.key) or !std.mem.eql(u8, a.text, b.text)) return false;
        for (a.flags, b.flags) |x, y| if (x.index != y.index or x.value != y.value) return false;
        for (a.ints, b.ints) |x, y| if (x.index != y.index or x.value != y.value) return false;
        return true;
    }
};

pub const DecodeError = error{ ManifestTruncated, ManifestMagic, ManifestVersion, ManifestChecksum, ManifestCorrupt, ManifestKey, OutOfMemory };

const Sha256 = std.crypto.hash.sha2.Sha256;
const digest_len = Sha256.digest_length;

fn putU32(list: *std.ArrayList(u8), a: std.mem.Allocator, v: u32) !void {
    var b: [4]u8 = undefined;
    std.mem.writeInt(u32, &b, v, .little);
    try list.appendSlice(a, &b);
}

fn putU64(list: *std.ArrayList(u8), a: std.mem.Allocator, v: u64) !void {
    var b: [8]u8 = undefined;
    std.mem.writeInt(u64, &b, v, .little);
    try list.appendSlice(a, &b);
}

fn putBytes(list: *std.ArrayList(u8), a: std.mem.Allocator, bytes: []const u8) !void {
    try putU32(list, a, @intCast(bytes.len));
    try list.appendSlice(a, bytes);
}

/// What `encode` writes, to the byte.
fn encodedLen(key: []const u8, recipes: []const Recipe) usize {
    var n: usize = magic.len + 4 + 4 + key.len + 4 + digest_len;
    for (recipes) |r| n += 1 + 3 * 4 + r.function.len + r.key.len + r.text.len + 4 + 5 * r.flags.len + 4 + 8 * r.ints.len;
    return n;
}

/// The file's bytes: header, `key`, the recipes, and a SHA-256 of everything before it. The buffer is allocated once at
/// its size: a manifest is megabytes, and the freed steps of a growing buffer stay resident in the process.
pub fn encode(a: std.mem.Allocator, key: []const u8, recipes: []const Recipe) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    try out.ensureTotalCapacityPrecise(a, encodedLen(key, recipes));
    try out.appendSlice(a, magic);
    try putU32(&out, a, version);
    try putBytes(&out, a, key);
    try putU32(&out, a, @intCast(recipes.len));
    for (recipes) |r| {
        try out.append(a, @backingInt(r.kind));
        try putBytes(&out, a, r.function);
        try putBytes(&out, a, r.key);
        try putBytes(&out, a, r.text);
        try putU32(&out, a, @intCast(r.flags.len));
        for (r.flags) |f| {
            try putU32(&out, a, @intCast(f.index));
            try out.append(a, @intFromBool(f.value));
        }
        try putU32(&out, a, @intCast(r.ints.len));
        for (r.ints) |c| {
            try putU32(&out, a, @intCast(c.index));
            try putU32(&out, a, @bitCast(c.value));
        }
    }
    var sum: [digest_len]u8 = undefined;
    Sha256.hash(out.items, &sum, .{});
    try out.appendSlice(a, &sum);
    return out.toOwnedSlice(a);
}

const Reader = struct {
    bytes: []const u8,
    at: usize = 0,

    fn take(r: *Reader, n: usize) DecodeError![]const u8 {
        if (n > r.bytes.len - r.at) return error.ManifestCorrupt;
        defer r.at += n;
        return r.bytes[r.at..][0..n];
    }

    fn u32_(r: *Reader) DecodeError!u32 {
        return std.mem.readInt(u32, (try r.take(4))[0..4], .little);
    }

    fn slice(r: *Reader) DecodeError![]const u8 {
        return r.take(try r.u32_());
    }
};

/// What a manifest file held; its strings point into `bytes`, which the arena keeps.
pub const Loaded = struct {
    arena: std.heap.ArenaAllocator,
    key: []const u8,
    recipes: []Recipe,

    pub fn deinit(l: *Loaded) void {
        l.arena.deinit();
    }
};

/// Reads the file `bytes` (copied into the result). Any damage is an error, never a partial list.
pub fn decode(a: std.mem.Allocator, bytes: []const u8) DecodeError!Loaded {
    if (bytes.len < magic.len + 4 + digest_len) return error.ManifestTruncated;
    if (!std.mem.eql(u8, bytes[0..magic.len], magic)) return error.ManifestMagic;
    const body = bytes[0 .. bytes.len - digest_len];
    var sum: [digest_len]u8 = undefined;
    Sha256.hash(body, &sum, .{});
    if (!std.mem.eql(u8, &sum, bytes[body.len..])) return error.ManifestChecksum;
    var loaded: Loaded = .{ .arena = .init(a), .key = "", .recipes = &.{} };
    errdefer loaded.arena.deinit();
    const arena = loaded.arena.allocator();
    const own = try arena.dupe(u8, body);
    var r: Reader = .{ .bytes = own, .at = magic.len };
    if (try r.u32_() != version) return error.ManifestVersion;
    loaded.key = try r.slice();
    const n = try r.u32_();
    // Every recipe is at least its kind byte and five lengths.
    if (n > own.len / 21) return error.ManifestCorrupt;
    const recipes = try arena.alloc(Recipe, n);
    for (recipes) |*rec| {
        const kind = std.enums.fromInt(Kind, (try r.take(1))[0]) orelse return error.ManifestCorrupt;
        rec.* = .{ .kind = kind, .function = try r.slice(), .key = try r.slice(), .text = try r.slice() };
        const nf = try r.u32_();
        if (nf > (own.len - r.at) / 5) return error.ManifestCorrupt;
        const flags = try arena.alloc(metal.Flag, nf);
        for (flags) |*f| {
            f.index = try r.u32_();
            f.value = (try r.take(1))[0] != 0;
        }
        rec.flags = flags;
        const ni = try r.u32_();
        if (ni > (own.len - r.at) / 8) return error.ManifestCorrupt;
        const ints = try arena.alloc(metal.IntConstant, ni);
        for (ints) |*c| {
            c.index = try r.u32_();
            c.value = @bitCast(try r.u32_());
        }
        rec.ints = ints;
    }
    if (r.at != own.len) return error.ManifestCorrupt;
    loaded.recipes = recipes;
    return loaded;
}

/// What a key is built from: labelled, length-prefixed values, so two lists that differ in where a value ends differ.
pub const Digest = struct {
    h: Sha256 = .init(.{}),

    pub fn add(d: *Digest, label: []const u8, value: []const u8) void {
        var len: [8]u8 = undefined;
        for ([_][]const u8{ label, value }) |part| {
            std.mem.writeInt(u64, &len, part.len, .little);
            d.h.update(&len);
            d.h.update(part);
        }
    }

    pub fn addInt(d: *Digest, label: []const u8, value: u64) void {
        var b: [8]u8 = undefined;
        std.mem.writeInt(u64, &b, value, .little);
        d.add(label, &b);
    }

    /// Validates at comptime that every type reachable from `T` is supported by `addStruct`:
    /// ints, bools, enums, void, optionals, nested value structs, and fixed byte arrays `[N]u8`.
    /// Rejects raw pointers, slices, floats, unions, and non-`u8` arrays (even inside inactive
    /// optionals or nested structs) so no key field can be hashed ambiguously or by pointer address.
    pub fn validateStructFieldType(comptime T: type) ?[]const u8 {
        return switch (@typeInfo(T)) {
            .void, .bool, .int, .@"enum" => null,
            .optional => |info| validateStructFieldType(info.child),
            .array => |info| if (info.child == u8)
                null
            else
                "manifest.Digest.addStruct: only fixed [N]u8 arrays are supported, got " ++ @typeName(T),
            .@"struct" => |info| {
                inline for (info.field_types) |F| {
                    if (validateStructFieldType(F)) |err| return err;
                }
                return null;
            },
            .pointer => "manifest.Digest.addStruct: pointer/slice type " ++ @typeName(T) ++ " cannot be hashed; pre-hash into a fixed [N]u8 array",
            .float => "manifest.Digest.addStruct: float type " ++ @typeName(T) ++ " cannot be hashed directly",
            else => "manifest.Digest.addStruct: unsupported type " ++ @typeName(T),
        };
    }

    /// Deterministically hashes every field of struct `value` by field name and value without
    /// reading padding bytes. Rejects pointers, slices, floats, unions, and non-`u8` arrays at comptime.
    pub fn addStruct(d: *Digest, value: anytype) void {
        const T = @TypeOf(value);
        if (@typeInfo(T) != .@"struct") {
            @compileError("manifest.Digest.addStruct requires a struct, got " ++ @typeName(T));
        }
        if (comptime validateStructFieldType(T)) |err| @compileError(err);
        d.add("struct_v1", &.{});
        inline for (@typeInfo(T).@"struct".field_names) |name| {
            d.addField(name, @field(value, name));
        }
    }

    fn addField(d: *Digest, label: []const u8, value: anytype) void {
        const T = @TypeOf(value);
        switch (@typeInfo(T)) {
            .void => d.add(label, &.{0}),
            .bool => d.add(label, &.{@intFromBool(value)}),
            .int => |info| {
                if (info.bits == 0) {
                    d.add(label, &.{0});
                    return;
                }
                const nbytes = (info.bits + 7) / 8;
                const RawU = @Int(.unsigned, info.bits);
                const WideU = @Int(.unsigned, nbytes * 8);
                const raw: RawU = @bitCast(value);
                const wide: WideU = raw;
                var buf: [nbytes]u8 = undefined;
                std.mem.writeInt(WideU, &buf, wide, .little);
                d.add(label, &buf);
            },
            .@"enum" => d.addField(label, @backingInt(value)),
            .optional => {
                if (value) |payload| {
                    d.add(label, &.{1});
                    d.addField(label, payload);
                } else {
                    d.add(label, &.{0});
                }
            },
            .array => |info| {
                comptime std.debug.assert(info.child == u8);
                d.add(label, &value);
            },
            .@"struct" => |info| {
                d.add(label, "{");
                inline for (info.field_names) |name| {
                    d.addField(name, @field(value, name));
                }
                d.add(label, "}");
            },
            else => unreachable,
        }
    }

    /// Full 32-byte SHA-256 digest; the digest is spent.
    pub fn final(d: *Digest) [digest_len]u8 {
        var sum: [digest_len]u8 = undefined;
        d.h.final(&sum);
        return sum;
    }

    /// The first 16 hex digits of the digest; the digest is spent.
    pub fn hex(d: *Digest) [16]u8 {
        const sum = d.final();
        return std.fmt.bytesToHex(sum[0..8].*, .lower);
    }
};

pub const Key = struct {
    scope: [16]u8,
    build: [16]u8,

    pub const dir_len = 33;

    pub fn dirName(k: *const Key, buf: *[dir_len]u8) []const u8 {
        return std.fmt.bufPrint(buf, "{s}-{s}", .{ k.scope, k.build }) catch unreachable;
    }
};

extern "c" fn sysctlbyname(name: [*:0]const u8, oldp: ?*anyopaque, oldlenp: ?*usize, newp: ?*const anyopaque, newlen: usize) c_int;

const mh_magic_64: u32 = 0xfeedfacf;
const lc_uuid: u32 = 0x1b;
const mach_header_64_size: usize = 32;

const dyld = if (@import("builtin").os.tag == .macos) struct {
    extern "c" fn _dyld_get_image_header(image_index: u32) ?[*]const u8;
} else struct {};

/// Parses the 16-byte Mach-O `LC_UUID` from a 64-bit Mach-O header and its load commands (`base[0..32 + sizeofcmds]`).
/// Returns null on non-64-bit magic, any load-command bounds violation, missing `LC_UUID`, or an all-zero UUID.
fn parseMachoUuid(base: [*]const u8, max_len: ?usize) ?[16]u8 {
    if (max_len) |m| if (m < mach_header_64_size) return null;
    if (std.mem.readInt(u32, base[0..4], .little) != mh_magic_64) return null;
    const ncmds = std.mem.readInt(u32, base[16..20], .little);
    const sizeofcmds: usize = std.mem.readInt(u32, base[20..24], .little);
    if (max_len) |m| if (sizeofcmds > m - mach_header_64_size) return null;
    const cmds = (base + mach_header_64_size)[0..sizeofcmds];
    var off: usize = 0;
    for (0..ncmds) |_| {
        if (sizeofcmds - off < 8) return null;
        const cmd = std.mem.readInt(u32, cmds[off..][0..4], .little);
        const cmdsize: usize = std.mem.readInt(u32, cmds[off + 4 ..][0..4], .little);
        if (cmdsize < 8 or cmdsize > sizeofcmds - off) return null;
        if (cmd == lc_uuid) {
            if (cmdsize != 24) return null;
            const uuid = cmds[off + 8 ..][0..16].*;
            for (uuid) |b| if (b != 0) return uuid;
            return null;
        }
        off += cmdsize;
    }
    return null;
}

/// The running executable's 16-byte Mach-O `LC_UUID` read directly from memory on macOS (zero file I/O),
/// or null on non-macOS targets or when the image header lacks a valid `LC_UUID`.
pub fn binaryUuid() ?[16]u8 {
    if (comptime @import("builtin").os.tag != .macos) return null;
    const hdr = dyld._dyld_get_image_header(0) orelse return null;
    return parseMachoUuid(hdr, null);
}

/// Identity for host-sized arenas only. The physical directory still uses the pipeline build.
/// The host digest covers dispatch and layout code. Shader bodies cannot size a dry host allocation.
pub fn planIdentity(key: Key, engine: []const u8, gpu: []const u8, profile: @import("sushi_device").Profile, pack: [32]u8) !Key {
    if (gpu.len == 0 or profile.generation == 0 or profile.ram_bytes == 0 or profile.gpu_cores == 0 or profile.os.major == 0)
        return error.PlanDeviceUnknown;
    var d: Digest = .{};
    d.addInt("plan schema", envelope_version);
    d.add("engine", engine);
    d.add("gpu", gpu);
    d.addInt("os major", profile.os.major);
    d.addInt("os minor", profile.os.minor);
    d.addInt("ram", profile.ram_bytes);
    d.addInt("cores", profile.gpu_cores);
    d.addInt("withheld", @intFromBool(profile.withheld));
    d.add("pack", &pack);
    try addOsBuild(&d);
    return .{ .scope = key.scope, .build = d.final()[0..16].* };
}

pub fn planPack(a: std.mem.Allocator, io: std.Io, cat: anytype) ![32]u8 {
    var d: Digest = .{};
    try addPackFromCatalog(&d, a, io, cat);
    for (cat.shards) |shard| {
        d.add("shard", shard.name);
        for (shard.meta) |pair| {
            d.add("key", pair.key);
            d.add("value", pair.value);
        }
    }
    for (cat.tensors) |t| {
        d.add("tensor", t.name);
        d.addInt("shard", t.shard_idx);
        d.add("dtype", @tagName(t.wire_dtype));
        d.addInt("offset", t.file_offset);
        d.add("shape", std.mem.sliceAsBytes(t.shapeSlice()));
    }
    return d.final();
}

/// What turns a recipe into code: the build-time deterministic `engine_digest` (covering non-test engine,
/// dispatch, billing, and target-arch source files, replacing host-binary Mach-O `LC_UUID`), the metal
/// library's bytes (SHA-256: a kernel whose body changed under its name, or a function that left, changes
/// the key, where the file's size and mtime need not), the GPU architecture and the OS build.
pub fn addBuild(d: *Digest, io: std.Io, engine_digest: []const u8, gpu_arch: []const u8, metallib_path: []const u8) !void {
    d.addInt("manifest version", version);
    d.add("engine digest", engine_digest);
    d.add("metallib", &try fileSha256(io, metallib_path));
    d.add("gpu", gpu_arch);
    try addOsBuild(d);
}

fn addOsBuild(d: *Digest) !void {
    var os: [64]u8 = undefined;
    var len: usize = os.len;
    if (sysctlbyname("kern.osversion", &os, &len, null, 0) != 0) return error.OsBuildUnknown;
    d.add("os build", os[0..len]);
}

/// What turns a `sushi.metallib` recipe into GPU machine code inside an `MTLBinaryArchive`:
/// ONLY the metal library bytes (SHA-256), GPU architecture, and OS build — NEVER the host
/// executable's Mach-O `LC_UUID`. Rebuilding `sushi` with an identical `sushi.metallib` keeps
/// the exact same archive build key and gets 100% `MTLBinaryArchive` hit rate.
pub fn addArchiveBuild(d: *Digest, io: std.Io, gpu_arch: []const u8, metallib_path: []const u8) !void {
    d.addInt("archive version", version);
    d.add("metallib", &try fileSha256(io, metallib_path));
    d.add("gpu", gpu_arch);
    var os: [64]u8 = undefined;
    var len: usize = os.len;
    if (sysctlbyname("kern.osversion", &os, &len, null, 0) != 0) return error.OsBuildUnknown;
    d.add("os build", os[0..len]);
}

/// SHA-256 of the file at `path`, read in pieces with no allocation.
fn fileSha256(io: std.Io, path: []const u8) ![digest_len]u8 {
    const file = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer file.close(io);
    var buf: [1 << 16]u8 = undefined;
    var reader = file.reader(io, &buf);
    var h = Sha256.init(.{});
    while (true) {
        reader.interface.fillMore() catch |e| switch (e) {
            error.EndOfStream => break,
            error.ReadFailed => return reader.err orelse e,
        };
        const chunk = reader.interface.buffered();
        h.update(chunk);
        reader.interface.tossBuffered();
    }
    var sum: [digest_len]u8 = undefined;
    h.final(&sum);
    return sum;
}

/// Lightweight read-only view over an open checkpoint catalog, decoupling `pipeline_manifest`
/// from `checkpoint_catalog.zig` so the `cooler` unit has zero dependency on checkpoint loading.
pub const PackCatalogView = struct {
    ctx: *const anyopaque,
    dir_path: []const u8,
    index_raw: ?[]const u8,
    shardSizeFn: *const fn (ctx: *const anyopaque, name_ptr: [*]const u8, name_len: usize, out_size: *u64) callconv(.c) bool,

    pub fn shardSize(self: PackCatalogView, rel_name: []const u8) ?u64 {
        var size: u64 = 0;
        if (!self.shardSizeFn(self.ctx, rel_name.ptr, rel_name.len, &size)) return null;
        return size;
    }
};

pub const active_pack_catalog_tls = shared_cell.SharedThreadLocalOwned(.cooler, ?PackCatalogView, "pipeline_manifest_active_catalog", null);

pub const PackCatalogScope = struct {
    prev: ?PackCatalogView,

    pub fn end(self: PackCatalogScope) void {
        active_pack_catalog_tls.get().* = self.prev;
    }
};

pub fn enterPackCatalog(view: PackCatalogView) PackCatalogScope {
    const slot = active_pack_catalog_tls.get();
    const prev = slot.*;
    slot.* = view;
    return .{ .prev = prev };
}

fn trimTrailingSlashes(path: []const u8) []const u8 {
    var end = path.len;
    while (end > 1 and path[end - 1] == '/') : (end -= 1) {}
    return path[0..end];
}

fn currentCatalogViewFor(dir_path: []const u8) ?PackCatalogView {
    const view = active_pack_catalog_tls.get().* orelse return null;
    if (std.mem.eql(u8, trimTrailingSlashes(view.dir_path), trimTrailingSlashes(dir_path))) return view;
    return null;
}

/// Catalog-backed equivalent of `addPack`: reuses `catalog.index_raw` and pre-stat'd shard sizes
/// instead of re-reading `model.safetensors.index.json` or re-statting indexed shards on disk, while
/// producing a bit-exact identical digest to `addPack` across root shards, depth-1 subdirs, stray files, and symlinks.
pub fn addPackFromView(d: *Digest, a: std.mem.Allocator, io: std.Io, view: PackCatalogView) !void {
    try addPackImpl(d, a, io, view.dir_path, view);
}

pub fn addPackFromCatalog(d: *Digest, a: std.mem.Allocator, io: std.Io, catalog: anytype) !void {
    try addPackFromView(d, a, io, catalog.packCatalogView());
}

/// Which pack: its config.json (which carries the pack revision), its index, and the name and size of each shard.
/// Not the shards' bytes.
pub fn addPack(d: *Digest, a: std.mem.Allocator, io: std.Io, dir_path: []const u8) !void {
    if (currentCatalogViewFor(dir_path)) |view| {
        return addPackImpl(d, a, io, dir_path, view);
    }
    return addPackImpl(d, a, io, dir_path, null);
}

fn addPackImpl(d: *Digest, a: std.mem.Allocator, io: std.Io, dir_path: []const u8, catalog: ?PackCatalogView) !void {
    var dir = try std.Io.Dir.cwd().openDir(io, dir_path, .{ .iterate = true });
    defer dir.close(io);
    const cfg_bytes: ?[]u8 = dir.readFileAlloc(io, "config.json", a, .limited(64 << 20)) catch |e| switch (e) {
        error.FileNotFound => null,
        else => return e,
    };
    if (cfg_bytes) |bytes| {
        defer a.free(bytes);
        d.add("config.json", bytes);
    } else {
        d.add("config.json", "absent");
    }
    if (catalog) |cat| {
        d.add("model.safetensors.index.json", cat.index_raw orelse "absent");
    } else {
        const idx_bytes: ?[]u8 = dir.readFileAlloc(io, "model.safetensors.index.json", a, .limited(64 << 20)) catch |e| switch (e) {
            error.FileNotFound => null,
            else => return e,
        };
        if (idx_bytes) |bytes| {
            defer a.free(bytes);
            d.add("model.safetensors.index.json", bytes);
        } else {
            d.add("model.safetensors.index.json", "absent");
        }
    }
    var shards: std.ArrayList(ShardInfo) = .empty;
    defer {
        for (shards.items) |s| a.free(s.name);
        shards.deinit(a);
    }
    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        switch (entry.kind) {
            .file => try addShard(a, io, dir, "", entry.name, false, catalog, &shards),
            .directory => try addSubdirShards(a, io, dir, entry.name, catalog, &shards),
            .sym_link => {
                if (std.mem.endsWith(u8, entry.name, ".safetensors")) {
                    try addShard(a, io, dir, "", entry.name, true, catalog, &shards);
                } else {
                    try addSubdirShards(a, io, dir, entry.name, catalog, &shards);
                }
            },
            else => {},
        }
    }
    std.mem.sortUnstable(ShardInfo, shards.items, {}, struct {
        fn less(_: void, x: ShardInfo, y: ShardInfo) bool {
            return std.mem.lessThan(u8, x.name, y.name);
        }
    }.less);
    for (shards.items) |s| {
        d.add("shard", s.name);
        d.addInt("shard size", s.size);
    }
}

const ShardInfo = struct { name: []u8, size: u64 };

fn addSubdirShards(a: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, name: []const u8, catalog: ?PackCatalogView, shards: *std.ArrayList(ShardInfo)) !void {
    var sub = dir.openDir(io, name, .{ .iterate = true }) catch return;
    defer sub.close(io);
    var sit = sub.iterate();
    while (try sit.next(io)) |se| switch (se.kind) {
        .file => try addShard(a, io, sub, name, se.name, false, catalog, shards),
        .sym_link => try addShard(a, io, sub, name, se.name, true, catalog, shards),
        else => {},
    };
}

fn addShard(a: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, parent: []const u8, name: []const u8, is_symlink: bool, catalog: ?PackCatalogView, shards: *std.ArrayList(ShardInfo)) !void {
    if (!std.mem.endsWith(u8, name, ".safetensors")) return;
    const shown = if (parent.len == 0) try a.dupe(u8, name) else try std.fmt.allocPrint(a, "{s}/{s}", .{ parent, name });
    errdefer a.free(shown);
    const size = if (catalog) |cat|
        cat.shardSize(shown) orelse (try shardStatSize(io, dir, name, is_symlink) orelse {
            a.free(shown);
            return;
        })
    else
        (try shardStatSize(io, dir, name, is_symlink) orelse {
            a.free(shown);
            return;
        });
    try shards.append(a, .{ .name = shown, .size = size });
}

fn shardStatSize(io: std.Io, dir: std.Io.Dir, name: []const u8, is_symlink: bool) !?u64 {
    const st = dir.statFile(io, name, .{}) catch |e| {
        if (is_symlink) return null;
        return e;
    };
    if (is_symlink and st.kind != .file) return null;
    return st.size;
}

/// `<home>/.sushi/cache/pipelines`.
pub fn rootPath(buf: []u8, home: []const u8) ![]const u8 {
    return std.fmt.bufPrint(buf, "{s}/.sushi/cache/pipelines", .{home});
}

/// `<root>/<scope>-<build>/archive.bin`, legacy per-binary archive path.
pub fn archivePath(buf: []u8, root_path: []const u8, key: Key) ![:0]const u8 {
    var name_buf: [Key.dir_len]u8 = undefined;
    return std.fmt.bufPrintSentinel(buf, "{s}/{s}/{s}", .{ root_path, key.dirName(&name_buf), archive_file_name }, 0);
}

/// `<root>/archives/<scope>-<archive_build>.bin`, keyed by `(scope, metallib+GPU+OS)` without host `LC_UUID`.
pub fn archiveKeyPath(buf: []u8, root_path: []const u8, scope: [16]u8, archive_build: [16]u8) ![:0]const u8 {
    return std.fmt.bufPrintSentinel(buf, "{s}/{s}/{s}-{s}.bin", .{ root_path, archives_dir_name, scope, archive_build }, 0);
}

/// Gives the process its manifest root, `rootPath(home)`: the server does this at start. Until then there is none, and
/// a load reads and writes no manifest.
pub fn setRootFromHome(home: []const u8) !void {
    const st = state_cell.get();
    st.configured_len = (try rootPath(&st.configured_buf, home)).len;
}

/// TEST-ONLY: the process has no root again.
pub fn clearRootForTest() void {
    comptime std.debug.assert(@import("build_options").test_seams);
    state_cell.get().configured_len = 0;
}

pub fn configuredRoot() ?[]const u8 {
    const st = state_cell.get();
    return if (st.configured_len == 0) null else st.configured_buf[0..st.configured_len];
}

pub const Lookup = union(enum) {
    none,
    /// The manifest of this very key.
    same: Loaded,
    /// The newest manifest of the same scope under another build.
    other: Loaded,
    /// A manifest that could not be trusted: its directory and why.
    unreadable: struct { dir: [Key.dir_len]u8, same: bool, reason: []const u8 },

    pub fn deinit(l: *Lookup) void {
        switch (l.*) {
            .same, .other => |*loaded| loaded.deinit(),
            else => {},
        }
    }
};

const max_manifest_bytes = 1 << 30;

fn readManifest(a: std.mem.Allocator, io: std.Io, root: std.Io.Dir, dir: []const u8) (DecodeError || error{ManifestMissing})!Loaded {
    var sub: [Key.dir_len + 1 + file_name.len]u8 = undefined;
    const path = std.fmt.bufPrint(&sub, "{s}/{s}", .{ dir, file_name }) catch unreachable;
    const bytes = root.readFileAlloc(io, path, a, .limited(max_manifest_bytes)) catch |e| switch (e) {
        error.FileNotFound => return error.ManifestMissing,
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.ManifestCorrupt,
    };
    defer a.free(bytes);
    return decode(a, bytes);
}

/// The manifest to start a load from: this key's, else the newest of the same scope, else none.
pub fn lookup(a: std.mem.Allocator, io: std.Io, root: std.Io.Dir, key: Key) !Lookup {
    var name_buf: [Key.dir_len]u8 = undefined;
    const mine = key.dirName(&name_buf);
    if (readManifest(a, io, root, mine)) |loaded_in| {
        var loaded = loaded_in;
        errdefer loaded.deinit();
        if (std.mem.eql(u8, loaded.key, mine)) return .{ .same = loaded };
        loaded.deinit();
        return .{ .unreadable = .{ .dir = name_buf, .same = true, .reason = @errorName(error.ManifestKey) } };
    } else |e| switch (e) {
        error.ManifestMissing => {},
        error.OutOfMemory => return error.OutOfMemory,
        else => return .{ .unreadable = .{ .dir = name_buf, .same = true, .reason = @errorName(e) } },
    }
    var newest: ?[Key.dir_len]u8 = null;
    var newest_ns: i96 = std.math.minInt(i96);
    var it = root.iterate();
    while (try it.next(io)) |entry| {
        if (entry.kind != .directory or entry.name.len != Key.dir_len) continue;
        if (!std.mem.startsWith(u8, entry.name, &key.scope) or entry.name[16] != '-') continue;
        var path_buf: [Key.dir_len + 1 + file_name.len]u8 = undefined;
        const path = std.fmt.bufPrint(&path_buf, "{s}/{s}", .{ entry.name, file_name }) catch unreachable;
        const st = root.statFile(io, path, .{}) catch continue;
        if (st.mtime.toNanoseconds() > newest_ns) {
            newest_ns = st.mtime.toNanoseconds();
            newest = entry.name[0..Key.dir_len].*;
        }
    }
    const dir = newest orelse return .none;
    const loaded = readManifest(a, io, root, &dir) catch |e| switch (e) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return .{ .unreadable = .{ .dir = dir, .same = false, .reason = @errorName(e) } },
    };
    if (!std.mem.eql(u8, loaded.key, &dir)) {
        var invalid = loaded;
        invalid.deinit();
        return .{ .unreadable = .{ .dir = dir, .same = false, .reason = @errorName(error.ManifestKey) } };
    }
    return .{ .other = loaded };
}

/// Writes the manifest of `key` through a temp file, so a reader sees the old file or the whole new one.
pub fn write(a: std.mem.Allocator, io: std.Io, root: std.Io.Dir, key: Key, recipes: []const Recipe) !void {
    var name_buf: [Key.dir_len]u8 = undefined;
    const dir_name = key.dirName(&name_buf);
    const bytes = try encode(a, dir_name, recipes);
    defer a.free(bytes);
    var dir = try root.createDirPathOpen(io, dir_name, .{});
    defer dir.close(io);
    var temp_buf: [64]u8 = undefined;
    const temp_name = std.fmt.bufPrint(&temp_buf, "{s}.{d}-{d}.tmp", .{ file_name, std.c.getpid(), state_cell.get().temp_seq.fetchAdd(1, .monotonic) }) catch unreachable;
    errdefer dir.deleteFile(io, temp_name) catch {};
    try dir.writeFile(io, .{ .sub_path = temp_name, .data = bytes });
    try dir.rename(temp_name, dir, file_name, io);
}

/// How old a manifest-less build directory of the same scope must be (newest mtime across the directory and its
/// entries) before `prune` treats it as an abandoned or failed build rather than a live concurrent writer.
pub const orphan_grace_ns: i96 = 60 * 60 * std.time.ns_per_s;

const max_orphan_stat_depth: usize = 4;

fn latestDirMtimeNs(io: std.Io, parent: std.Io.Dir, dir_name: []const u8, depth: usize) ?i96 {
    if (depth > max_orphan_stat_depth) return null;
    var dir = parent.openDir(io, dir_name, .{ .follow_symlinks = false, .iterate = true }) catch return null;
    defer dir.close(io);
    const dir_st = dir.stat(io) catch return null;
    var latest = dir_st.mtime.toNanoseconds();
    var it = dir.iterate();
    while (it.next(io) catch return null) |sub| {
        const sub_st = dir.statFile(io, sub.name, .{ .follow_symlinks = false }) catch return null;
        latest = @max(latest, sub_st.mtime.toNanoseconds());
        if (sub_st.kind == .directory) {
            const nested = latestDirMtimeNs(io, dir, sub.name, depth + 1) orelse return null;
            latest = @max(latest, nested);
        }
    }
    return latest;
}

fn latestMtimeNs(io: std.Io, root: std.Io.Dir, dir_name: []const u8) ?i96 {
    return latestDirMtimeNs(io, root, dir_name, 0);
}

/// Removes the other builds of `key`'s scope except the most recently written manifest, plus any manifest-less
/// directory of `key`'s scope whose directory and contents are at least `orphan_grace_ns` old; the names removed
/// go to `removed` (owned by the caller).
pub fn prune(a: std.mem.Allocator, io: std.Io, root: std.Io.Dir, key: Key, removed: *std.ArrayList([Key.dir_len]u8)) !void {
    try pruneAt(a, io, root, key, removed, std.Io.Timestamp.now(io, .real).toNanoseconds(), orphan_grace_ns);
}

fn pruneAt(
    a: std.mem.Allocator,
    io: std.Io,
    root: std.Io.Dir,
    key: Key,
    removed: *std.ArrayList([Key.dir_len]u8),
    now_ns: i96,
    grace_ns: i96,
) !void {
    var name_buf: [Key.dir_len]u8 = undefined;
    const mine = key.dirName(&name_buf);
    const Other = struct { name: [Key.dir_len]u8, written: i96 };
    var found: std.ArrayList(Other) = .empty;
    defer found.deinit(a);
    var orphans: std.ArrayList([Key.dir_len]u8) = .empty;
    defer orphans.deinit(a);
    var it = root.iterate();
    while (try it.next(io)) |entry| {
        if (entry.kind != .directory or entry.name.len != Key.dir_len) continue;
        if (!std.mem.startsWith(u8, entry.name, &key.scope) or entry.name[16] != '-') continue;
        if (std.mem.eql(u8, entry.name, mine)) continue;
        var path_buf: [Key.dir_len + 1 + file_name.len]u8 = undefined;
        const path = std.fmt.bufPrint(&path_buf, "{s}/{s}", .{ entry.name, file_name }) catch unreachable;
        const st = root.statFile(io, path, .{}) catch |err| switch (err) {
            error.FileNotFound => {
                // A manifest-less directory may be a build in progress; prune only once its dir and contents are stale.
                const latest = latestMtimeNs(io, root, entry.name) orelse continue;
                if (now_ns - latest >= grace_ns) try orphans.append(a, entry.name[0..Key.dir_len].*);
                continue;
            },
            else => continue,
        };
        try found.append(a, .{ .name = entry.name[0..Key.dir_len].*, .written = st.mtime.toNanoseconds() });
    }
    var newest: ?usize = null;
    for (found.items, 0..) |o, i| {
        if (newest == null or o.written > found.items[newest.?].written) newest = i;
    }
    for (found.items, 0..) |o, i| {
        if (i == newest) continue;
        try root.deleteTree(io, &o.name);
        try removed.append(a, o.name);
    }
    for (orphans.items) |name| {
        // Re-verify before deletion so a concurrent writer finishing `manifest.bin` or touching a file is spared,
        // and a directory already deleted by another pruner is not reported as removed twice.
        var path_buf: [Key.dir_len + 1 + file_name.len]u8 = undefined;
        const path = std.fmt.bufPrint(&path_buf, "{s}/{s}", .{ name, file_name }) catch unreachable;
        if (root.statFile(io, path, .{})) |_| {
            continue;
        } else |err| if (err != error.FileNotFound) {
            continue;
        }
        const latest = latestMtimeNs(io, root, &name) orelse continue;
        if (now_ns - latest < grace_ns) continue;
        try root.deleteTree(io, &name);
        try removed.append(a, name);
    }
}

// ── Cached Static-Bill Plan Envelopes ──

pub const envelope_magic = "SUSHIPLN";
pub const envelope_version: u32 = 2;
pub const envelope_suffix = ".plan.bin";
pub const envelope_file_name_len = 32 + envelope_suffix.len;
pub const max_envelope_arch_bytes: usize = 256;
pub const max_envelope_wide_entries: usize = 256;
pub const max_envelope_extra_bytes: usize = 1 << 20;
const max_envelope_file_bytes: usize = 4 << 20;

pub const EnvelopeDecodeError = error{
    EnvelopeTruncated,
    EnvelopeMagic,
    EnvelopeVersion,
    EnvelopeChecksum,
    EnvelopeCorrupt,
    EnvelopeKey,
    EnvelopeArch,
    OutOfMemory,
};

pub const EnvelopeNeed = struct {
    scratch: u64 = 0,
    host: u64 = 0,
};

pub const WideEntry = struct {
    rows: u64,
    need: EnvelopeNeed,
};

pub const PlanEnvelope = struct {
    arch: []const u8,
    key: [digest_len]u8,
    narrow: EnvelopeNeed,
    encode: EnvelopeNeed,
    wide: []const WideEntry = &.{},
    /// Optional arch-private payload (e.g. latched GPU kernel grants).
    extra: []const u8 = &.{},
};

pub const LoadedPlanEnvelope = struct {
    key: [digest_len]u8,
    narrow: EnvelopeNeed,
    encode: EnvelopeNeed,
    wide: []WideEntry,
    extra: []u8,

    pub fn deinit(l: *LoadedPlanEnvelope, a: std.mem.Allocator) void {
        a.free(l.wide);
        a.free(l.extra);
        l.* = undefined;
    }
};

/// `<32-hex-chars>.plan.bin`, sitting beside `manifest.bin` inside `<root>/<scope>-<build>/`.
pub fn planEnvelopeFileName(buf: *[envelope_file_name_len]u8, key: [digest_len]u8) []const u8 {
    const hex_key = std.fmt.bytesToHex(key[0..16].*, .lower);
    return std.fmt.bufPrint(buf, "{s}{s}", .{ hex_key, envelope_suffix }) catch unreachable;
}

fn encodedEnvelopeLen(env: PlanEnvelope) usize {
    return envelope_magic.len + 4 + digest_len + 4 + env.arch.len + 32 + 4 + env.wide.len * 24 + 4 + env.extra.len + digest_len;
}

/// Encodes a static-bill plan envelope with its exact 32-byte key and trailing SHA-256 checksum.
pub fn encodePlanEnvelope(a: std.mem.Allocator, env: PlanEnvelope) ![]u8 {
    if (env.arch.len == 0 or env.arch.len > max_envelope_arch_bytes or env.wide.len > max_envelope_wide_entries or env.extra.len > max_envelope_extra_bytes) return error.EnvelopeCorrupt;
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    try out.ensureTotalCapacityPrecise(a, encodedEnvelopeLen(env));
    try out.appendSlice(a, envelope_magic);
    try putU32(&out, a, envelope_version);
    try out.appendSlice(a, &env.key);
    try putBytes(&out, a, env.arch);
    try putU64(&out, a, env.narrow.scratch);
    try putU64(&out, a, env.narrow.host);
    try putU64(&out, a, env.encode.scratch);
    try putU64(&out, a, env.encode.host);
    try putU32(&out, a, @intCast(env.wide.len));
    for (env.wide) |w| {
        try putU64(&out, a, w.rows);
        try putU64(&out, a, w.need.scratch);
        try putU64(&out, a, w.need.host);
    }
    try putBytes(&out, a, env.extra);
    var sum: [digest_len]u8 = undefined;
    Sha256.hash(out.items, &sum, .{});
    try out.appendSlice(a, &sum);
    return out.toOwnedSlice(a);
}

const EnvReader = struct {
    bytes: []const u8,
    at: usize = 0,

    fn take(r: *EnvReader, n: usize) EnvelopeDecodeError![]const u8 {
        if (n > r.bytes.len - r.at) return error.EnvelopeCorrupt;
        defer r.at += n;
        return r.bytes[r.at..][0..n];
    }

    fn u32_(r: *EnvReader) EnvelopeDecodeError!u32 {
        return std.mem.readInt(u32, (try r.take(4))[0..4], .little);
    }

    fn u64_(r: *EnvReader) EnvelopeDecodeError!u64 {
        return std.mem.readInt(u64, (try r.take(8))[0..8], .little);
    }

    fn slice(r: *EnvReader) EnvelopeDecodeError![]const u8 {
        return r.take(try r.u32_());
    }
};

/// Decodes and verifies a plan envelope against `expected_arch` and `expected_key`. Any truncation, corruption,
/// version drift, checksum failure, arch mismatch, or key mismatch is rejected cleanly.
pub fn decodePlanEnvelope(
    a: std.mem.Allocator,
    bytes: []const u8,
    expected_arch: []const u8,
    expected_key: [digest_len]u8,
) EnvelopeDecodeError!LoadedPlanEnvelope {
    return decodePlanEnvelopeInner(a, bytes, expected_arch, expected_key);
}

/// Decodes and verifies a plan envelope's magic, SHA-256 checksum, version, and `expected_arch`
/// (returning its embedded 32-byte key) for read-only inspection (`sushi memory-bill`).
pub fn inspectPlanEnvelope(
    a: std.mem.Allocator,
    bytes: []const u8,
    expected_arch: []const u8,
) EnvelopeDecodeError!LoadedPlanEnvelope {
    return decodePlanEnvelopeInner(a, bytes, expected_arch, null);
}

fn decodePlanEnvelopeInner(
    a: std.mem.Allocator,
    bytes: []const u8,
    expected_arch: []const u8,
    expected_key: ?[digest_len]u8,
) EnvelopeDecodeError!LoadedPlanEnvelope {
    const min_len = envelope_magic.len + 4 + digest_len + 4 + 32 + 4 + 4 + digest_len;
    if (bytes.len < min_len) return error.EnvelopeTruncated;
    if (!std.mem.eql(u8, bytes[0..envelope_magic.len], envelope_magic)) return error.EnvelopeMagic;
    const body = bytes[0 .. bytes.len - digest_len];
    var sum: [digest_len]u8 = undefined;
    Sha256.hash(body, &sum, .{});
    if (!std.mem.eql(u8, &sum, bytes[body.len..])) return error.EnvelopeChecksum;

    var r: EnvReader = .{ .bytes = body, .at = envelope_magic.len };
    if (try r.u32_() != envelope_version) return error.EnvelopeVersion;
    const key_bytes = try r.take(digest_len);
    var stored_key: [digest_len]u8 = undefined;
    @memcpy(&stored_key, key_bytes);
    if (expected_key) |want| if (!std.mem.eql(u8, &stored_key, &want)) return error.EnvelopeKey;
    const arch = try r.slice();
    if (!std.mem.eql(u8, arch, expected_arch)) return error.EnvelopeArch;

    const narrow: EnvelopeNeed = .{ .scratch = try r.u64_(), .host = try r.u64_() };
    const encode_need: EnvelopeNeed = .{ .scratch = try r.u64_(), .host = try r.u64_() };
    const n_wide = try r.u32_();
    if (n_wide > max_envelope_wide_entries or n_wide > (body.len - r.at) / 24) return error.EnvelopeCorrupt;
    const wide = try a.alloc(WideEntry, n_wide);
    errdefer a.free(wide);
    for (wide) |*w| {
        w.* = .{
            .rows = try r.u64_(),
            .need = .{ .scratch = try r.u64_(), .host = try r.u64_() },
        };
    }
    const extra_raw = try r.slice();
    if (extra_raw.len > max_envelope_extra_bytes or r.at != body.len) return error.EnvelopeCorrupt;
    const extra = try a.dupe(u8, extra_raw);
    return .{
        .key = stored_key,
        .narrow = narrow,
        .encode = encode_need,
        .wide = wide,
        .extra = extra,
    };
}

/// Atomically writes `env` beside `manifest.bin` inside `<root>/<scope>-<build>/<key_hex32>.plan.bin`.
pub fn writePlanEnvelope(a: std.mem.Allocator, io: std.Io, root: std.Io.Dir, manifest_key: Key, env: PlanEnvelope) !void {
    var dir_buf: [Key.dir_len]u8 = undefined;
    const dir_name = manifest_key.dirName(&dir_buf);
    var file_buf: [envelope_file_name_len]u8 = undefined;
    const final_name = planEnvelopeFileName(&file_buf, env.key);
    const bytes = try encodePlanEnvelope(a, env);
    defer a.free(bytes);
    var dir = try root.createDirPathOpen(io, dir_name, .{});
    defer dir.close(io);
    var temp_buf: [envelope_file_name_len + 32]u8 = undefined;
    const temp_name = std.fmt.bufPrint(&temp_buf, "{s}.{d}-{d}.tmp", .{ final_name, std.c.getpid(), state_cell.get().temp_seq.fetchAdd(1, .monotonic) }) catch unreachable;
    errdefer dir.deleteFile(io, temp_name) catch {};
    try dir.writeFile(io, .{ .sub_path = temp_name, .data = bytes });
    try dir.rename(temp_name, dir, final_name, io);
}

/// Reads and verifies `<root>/<scope>-<build>/<key_hex32>.plan.bin`.
pub fn readPlanEnvelope(
    a: std.mem.Allocator,
    io: std.Io,
    root: std.Io.Dir,
    manifest_key: Key,
    expected_arch: []const u8,
    envelope_key: [digest_len]u8,
) (EnvelopeDecodeError || error{EnvelopeMissing})!LoadedPlanEnvelope {
    var dir_buf: [Key.dir_len]u8 = undefined;
    var file_buf: [envelope_file_name_len]u8 = undefined;
    var sub_buf: [Key.dir_len + 1 + envelope_file_name_len]u8 = undefined;
    const sub = std.fmt.bufPrint(&sub_buf, "{s}/{s}", .{ manifest_key.dirName(&dir_buf), planEnvelopeFileName(&file_buf, envelope_key) }) catch unreachable;
    const bytes = root.readFileAlloc(io, sub, a, .limited(max_envelope_file_bytes)) catch |e| switch (e) {
        error.FileNotFound => return error.EnvelopeMissing,
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.EnvelopeCorrupt,
    };
    defer a.free(bytes);
    return decodePlanEnvelope(a, bytes, expected_arch, envelope_key);
}

// ── Tests ──

const testing = std.testing;

/// TEST-ONLY: the manifest of `key` written at `second` seconds past the epoch, so a test states which build is newer.
pub fn setWrittenForTest(io: std.Io, root: std.Io.Dir, key: Key, second: i64) !void {
    comptime std.debug.assert(@import("build_options").test_seams);
    var name_buf: [Key.dir_len]u8 = undefined;
    var path_buf: [Key.dir_len + 1 + file_name.len]u8 = undefined;
    const path = std.fmt.bufPrint(&path_buf, "{s}/{s}", .{ key.dirName(&name_buf), file_name }) catch unreachable;
    try root.setTimestamps(io, path, .{ .modify_timestamp = .{ .new = .{ .nanoseconds = @as(i96, second) * std.time.ns_per_s } } });
}

const sample_ints = [_]metal.IntConstant{.{ .index = 26, .value = 128 }};

fn sample(flags: []const metal.Flag) [4]Recipe {
    return .{
        .{ .kind = .stock, .function = "rmsbfloat16", .key = "rmsbfloat16" },
        .{ .kind = .stock_flags, .function = "steel_gemm", .key = "steel_gemm_hash", .flags = flags },
        .{ .kind = .stock_flags, .function = "sdpa_vector_2pass_1", .key = "sdpa_vector_2pass_1_128", .flags = flags, .ints = &sample_ints },
        .{ .kind = .source, .function = "custom_kernel_x", .text = "#include <metal_stdlib>\nkernel void custom_kernel_x() {}\n" },
    };
}

test "pipeline manifest: recipes come back from the file's bytes as they went in" {
    const flags = [_]metal.Flag{ .{ .index = 200, .value = true }, .{ .index = 201, .value = false } };
    const recipes = sample(&flags);
    const bytes = try encode(testing.allocator, "scope-build", &recipes);
    defer testing.allocator.free(bytes);
    var loaded = try decode(testing.allocator, bytes);
    defer loaded.deinit();
    try testing.expectEqualStrings("scope-build", loaded.key);
    try testing.expectEqual(recipes.len, loaded.recipes.len);
    for (recipes, loaded.recipes) |want, got| try testing.expect(want.eql(got));
    // An int constant is part of a recipe's identity: another value is another pipeline.
    var other = recipes[2];
    other.ints = &.{.{ .index = 26, .value = 64 }};
    try testing.expect(!recipes[2].eql(other));
    try testing.expectEqual(@as(i32, 128), loaded.recipes[2].ints[0].value);
}

test "pipeline manifest: a marker recipe and a manifest of the format before int constants" {
    const marker: Recipe = .{ .kind = .marker, .function = "vision tower", .key = "tower:1024:16" };
    const bytes = try encode(testing.allocator, "k", &.{marker});
    defer testing.allocator.free(bytes);
    var loaded = try decode(testing.allocator, bytes);
    defer loaded.deinit();
    try testing.expect(loaded.recipes[0].eql(marker));
    // The format number is in the file and in the build key: a file of the older format is refused, and its key differs.
    try testing.expectEqual(@as(u32, 3), version);
    const old = try testing.allocator.dupe(u8, bytes);
    defer testing.allocator.free(old);
    std.mem.writeInt(u32, old[magic.len..][0..4], 2, .little);
    var sum: [digest_len]u8 = undefined;
    Sha256.hash(old[0 .. old.len - digest_len], &sum, .{});
    @memcpy(old[old.len - digest_len ..], &sum);
    try expectError(error.ManifestVersion, decode(testing.allocator, old));
    var now: Digest = .{};
    now.addInt("manifest version", version);
    var before: Digest = .{};
    before.addInt("manifest version", version - 1);
    try testing.expect(!std.mem.eql(u8, &now.hex(), &before.hex()));
}

test "pipeline manifest: a file cut short, changed in one byte or not a manifest is refused by name" {
    const flags = [_]metal.Flag{.{ .index = 1, .value = true }};
    const recipes = sample(&flags);
    const bytes = try encode(testing.allocator, "k", &recipes);
    defer testing.allocator.free(bytes);
    for (0..bytes.len) |cut| {
        const got = decode(testing.allocator, bytes[0..cut]);
        if (got) |*ok| {
            var l = ok.*;
            l.deinit();
            return error.TruncatedFileAccepted;
        } else |e| try testing.expect(e == error.ManifestTruncated or e == error.ManifestChecksum or e == error.ManifestMagic);
    }
    const copy = try testing.allocator.dupe(u8, bytes);
    defer testing.allocator.free(copy);
    copy[copy.len / 2] ^= 1;
    try expectError(error.ManifestChecksum, decode(testing.allocator, copy));
    copy[copy.len / 2] ^= 1;
    copy[0] = 'X';
    try expectError(error.ManifestMagic, decode(testing.allocator, copy));
    try expectError(error.ManifestTruncated, decode(testing.allocator, "SUSHIPLM"));
}

test "pipeline manifest: a count that outruns the file is corrupt even when its checksum is right" {
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(testing.allocator);
    try out.appendSlice(testing.allocator, magic);
    try putU32(&out, testing.allocator, version);
    try putBytes(&out, testing.allocator, "k");
    try putU32(&out, testing.allocator, 1 << 30);
    var sum: [digest_len]u8 = undefined;
    Sha256.hash(out.items, &sum, .{});
    try out.appendSlice(testing.allocator, &sum);
    try expectError(error.ManifestCorrupt, decode(testing.allocator, out.items));
}

test "pipeline manifest: a key digest differs in any part, and in where a part ends" {
    var a: Digest = .{};
    a.add("ab", "c");
    var b: Digest = .{};
    b.add("a", "bc");
    var c: Digest = .{};
    c.add("ab", "c");
    const ha = a.hex();
    try testing.expect(!std.mem.eql(u8, &ha, &b.hex()));
    try testing.expectEqualSlices(u8, &ha, &c.hex());
    var d: Digest = .{};
    d.addInt("n", 1);
    var e: Digest = .{};
    e.addInt("n", 2);
    try testing.expect(!std.mem.eql(u8, &d.hex(), &e.hex()));
}

fn testKey(scope: []const u8, build: []const u8) Key {
    var k: Key = undefined;
    @memcpy(&k.scope, scope[0..16]);
    @memcpy(&k.build, build[0..16]);
    return k;
}

test "pipeline manifest: a lookup finds this key's file, else the newest build of the scope, else nothing" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const flags = [_]metal.Flag{};
    const recipes = sample(&flags);
    const mine = testKey("aaaaaaaaaaaaaaaa", "1111111111111111");
    var none = try lookup(testing.allocator, io, tmp.dir, mine);
    defer none.deinit();
    try testing.expect(none == .none);

    try write(testing.allocator, io, tmp.dir, testKey("aaaaaaaaaaaaaaaa", "2222222222222222"), &recipes);
    try write(testing.allocator, io, tmp.dir, testKey("bbbbbbbbbbbbbbbb", "1111111111111111"), &recipes);
    var other = try lookup(testing.allocator, io, tmp.dir, mine);
    defer other.deinit();
    try testing.expect(other == .other);
    try testing.expectEqual(recipes.len, other.other.recipes.len);

    try write(testing.allocator, io, tmp.dir, mine, recipes[0..1]);
    var same = try lookup(testing.allocator, io, tmp.dir, mine);
    defer same.deinit();
    try testing.expect(same == .same);
    try testing.expectEqual(@as(usize, 1), same.same.recipes.len);
}

test "pipeline manifest: a damaged file is reported with its reason and its directory, never read as a manifest" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const flags = [_]metal.Flag{};
    const recipes = sample(&flags);
    const mine = testKey("aaaaaaaaaaaaaaaa", "1111111111111111");
    try write(testing.allocator, io, tmp.dir, mine, &recipes);
    var name_buf: [Key.dir_len]u8 = undefined;
    const dir = mine.dirName(&name_buf);
    var path: [64]u8 = undefined;
    const file = try std.fmt.bufPrint(&path, "{s}/{s}", .{ dir, file_name });
    const whole = try tmp.dir.readFileAlloc(io, file, testing.allocator, .limited(1 << 20));
    defer testing.allocator.free(whole);
    try tmp.dir.writeFile(io, .{ .sub_path = file, .data = whole[0 .. whole.len - 7] });
    var got = try lookup(testing.allocator, io, tmp.dir, mine);
    defer got.deinit();
    try testing.expect(got == .unreadable);
    try testing.expect(got.unreadable.same);
    try testing.expectEqualStrings(dir, &got.unreadable.dir);
    try testing.expectEqualStrings("ManifestChecksum", got.unreadable.reason);
}

test "pipeline manifest: a write leaves no temp file, and a prune removes the other builds of the scope but the newest" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const flags = [_]metal.Flag{};
    const recipes = sample(&flags);
    const mine = testKey("aaaaaaaaaaaaaaaa", "1111111111111111");
    const older = testKey("aaaaaaaaaaaaaaaa", "3333333333333333");
    const old = testKey("aaaaaaaaaaaaaaaa", "2222222222222222");
    const foreign = testKey("bbbbbbbbbbbbbbbb", "2222222222222222");
    for ([_]Key{ older, old, foreign, mine }, 1..) |k, second| {
        try write(testing.allocator, io, tmp.dir, k, &recipes);
        try setWrittenForTest(io, tmp.dir, k, @intCast(second * 1000));
    }
    var name_buf: [Key.dir_len]u8 = undefined;
    var left = try tmp.dir.openDir(io, mine.dirName(&name_buf), .{ .iterate = true });
    defer left.close(io);
    var it = left.iterate();
    while (try it.next(io)) |entry| try testing.expectEqualStrings(file_name, entry.name);

    var removed: std.ArrayList([Key.dir_len]u8) = .empty;
    defer removed.deinit(testing.allocator);
    try prune(testing.allocator, io, tmp.dir, mine, &removed);
    try testing.expectEqual(@as(usize, 1), removed.items.len);
    try testing.expectEqualStrings(older.dirName(&name_buf), &removed.items[0]);
    for ([_]Key{ old, foreign, mine }) |k| {
        var kept = try lookup(testing.allocator, io, tmp.dir, k);
        defer kept.deinit();
        try testing.expect(kept == .same);
    }
}

test "pipeline manifest: two builds that write and prune in turn each keep their manifest" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const flags = [_]metal.Flag{};
    const recipes = sample(&flags);
    const a = testKey("aaaaaaaaaaaaaaaa", "1111111111111111");
    const b = testKey("aaaaaaaaaaaaaaaa", "2222222222222222");
    var removed: std.ArrayList([Key.dir_len]u8) = .empty;
    defer removed.deinit(testing.allocator);
    for ([_]Key{ a, b, a, b }, 1..) |k, second| {
        try write(testing.allocator, io, tmp.dir, k, &recipes);
        try setWrittenForTest(io, tmp.dir, k, @intCast(second * 1000));
        try prune(testing.allocator, io, tmp.dir, k, &removed);
    }
    try testing.expectEqual(@as(usize, 0), removed.items.len);
    for ([_]Key{ a, b }) |k| {
        var kept = try lookup(testing.allocator, io, tmp.dir, k);
        defer kept.deinit();
        try testing.expect(kept == .same);
    }
}

test "pipeline manifest: prune removes stale manifest-less directories of the scope while sparing active ones and foreign scopes" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const flags = [_]metal.Flag{};
    const recipes = sample(&flags);
    const mine = testKey("aaaaaaaaaaaaaaaa", "1111111111111111");
    const other_valid = testKey("aaaaaaaaaaaaaaaa", "2222222222222222");
    const stale_empty = testKey("aaaaaaaaaaaaaaaa", "3333333333333333");
    const stale_legacy = testKey("aaaaaaaaaaaaaaaa", "4444444444444444");
    const active_fresh = testKey("aaaaaaaaaaaaaaaa", "5555555555555555");
    const active_by_file = testKey("aaaaaaaaaaaaaaaa", "6666666666666666");
    const foreign_stale = testKey("bbbbbbbbbbbbbbbb", "7777777777777777");

    try write(testing.allocator, io, tmp.dir, mine, &recipes);
    try write(testing.allocator, io, tmp.dir, other_valid, &recipes);
    try setWrittenForTest(io, tmp.dir, other_valid, 1000);

    var n_stale_empty: [Key.dir_len]u8 = undefined;
    var n_stale_legacy: [Key.dir_len]u8 = undefined;
    var n_active_fresh: [Key.dir_len]u8 = undefined;
    var n_active_by_file: [Key.dir_len]u8 = undefined;
    var n_foreign_stale: [Key.dir_len]u8 = undefined;
    const d_stale_empty = stale_empty.dirName(&n_stale_empty);
    const d_stale_legacy = stale_legacy.dirName(&n_stale_legacy);
    const d_active_fresh = active_fresh.dirName(&n_active_fresh);
    const d_active_by_file = active_by_file.dirName(&n_active_by_file);
    const d_foreign_stale = foreign_stale.dirName(&n_foreign_stale);

    const old_ts: std.Io.Timestamp = .{ .nanoseconds = @as(i96, 100) * std.time.ns_per_s };
    const fresh_ts: std.Io.Timestamp = .{ .nanoseconds = @as(i96, 4950) * std.time.ns_per_s };

    try tmp.dir.createDirPath(io, d_stale_empty);
    try tmp.dir.setTimestamps(io, d_stale_empty, .{ .modify_timestamp = .{ .new = old_ts } });

    try tmp.dir.createDirPath(io, d_stale_legacy);
    var fbuf: [80]u8 = undefined;
    const legacy_file = try std.fmt.bufPrint(&fbuf, "{s}/book-old.bin", .{d_stale_legacy});
    try tmp.dir.writeFile(io, .{ .sub_path = legacy_file, .data = "stale legacy book" });
    try tmp.dir.setTimestamps(io, legacy_file, .{ .modify_timestamp = .{ .new = old_ts } });
    try tmp.dir.setTimestamps(io, d_stale_legacy, .{ .modify_timestamp = .{ .new = old_ts } });

    try tmp.dir.createDirPath(io, d_active_fresh);
    try tmp.dir.setTimestamps(io, d_active_fresh, .{ .modify_timestamp = .{ .new = fresh_ts } });

    try tmp.dir.createDirPath(io, d_active_by_file);
    const active_file = try std.fmt.bufPrint(&fbuf, "{s}/partial.plan.bin", .{d_active_by_file});
    try tmp.dir.writeFile(io, .{ .sub_path = active_file, .data = "in-flight" });
    try tmp.dir.setTimestamps(io, active_file, .{ .modify_timestamp = .{ .new = fresh_ts } });
    try tmp.dir.setTimestamps(io, d_active_by_file, .{ .modify_timestamp = .{ .new = old_ts } });

    try tmp.dir.createDirPath(io, d_foreign_stale);
    try tmp.dir.setTimestamps(io, d_foreign_stale, .{ .modify_timestamp = .{ .new = old_ts } });

    var removed: std.ArrayList([Key.dir_len]u8) = .empty;
    defer removed.deinit(testing.allocator);
    try pruneAt(testing.allocator, io, tmp.dir, mine, &removed, @as(i96, 5000) * std.time.ns_per_s, orphan_grace_ns);

    try testing.expectEqual(@as(usize, 2), removed.items.len);
    var saw_empty = false;
    var saw_legacy = false;
    for (removed.items) |name| {
        if (std.mem.eql(u8, &name, d_stale_empty)) saw_empty = true;
        if (std.mem.eql(u8, &name, d_stale_legacy)) saw_legacy = true;
    }
    try testing.expect(saw_empty);
    try testing.expect(saw_legacy);

    // Stale orphans are gone; valid other build, active manifest-less dirs, and foreign stale dir remain.
    try expectError(error.FileNotFound, tmp.dir.openDir(io, d_stale_empty, .{}));
    try expectError(error.FileNotFound, tmp.dir.openDir(io, d_stale_legacy, .{}));
    for ([_][]const u8{ d_active_fresh, d_active_by_file, d_foreign_stale }) |kept_dir| {
        var d = try tmp.dir.openDir(io, kept_dir, .{});
        d.close(io);
    }
    var kept_other = try lookup(testing.allocator, io, tmp.dir, other_valid);
    defer kept_other.deinit();
    try testing.expect(kept_other == .same);
}

test "pipeline manifest: prune handles nested subdirs, broken symlinks, clock skew, and exact grace boundary" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const flags = [_]metal.Flag{};
    const recipes = sample(&flags);
    const mine = testKey("aaaaaaaaaaaaaaaa", "1111111111111111");
    const stale_nested = testKey("aaaaaaaaaaaaaaaa", "2222222222222222");
    const active_nested = testKey("aaaaaaaaaaaaaaaa", "3333333333333333");
    const stale_dangling_link = testKey("aaaaaaaaaaaaaaaa", "4444444444444444");
    const future_skew = testKey("aaaaaaaaaaaaaaaa", "5555555555555555");
    const just_under_grace = testKey("aaaaaaaaaaaaaaaa", "6666666666666666");
    const exact_grace = testKey("aaaaaaaaaaaaaaaa", "7777777777777777");

    try write(testing.allocator, io, tmp.dir, mine, &recipes);

    var n1: [Key.dir_len]u8 = undefined;
    var n2: [Key.dir_len]u8 = undefined;
    var n3: [Key.dir_len]u8 = undefined;
    var n4: [Key.dir_len]u8 = undefined;
    var n5: [Key.dir_len]u8 = undefined;
    var n6: [Key.dir_len]u8 = undefined;
    const d_stale_nested = stale_nested.dirName(&n1);
    const d_active_nested = active_nested.dirName(&n2);
    const d_stale_link = stale_dangling_link.dirName(&n3);
    const d_future = future_skew.dirName(&n4);
    const d_under = just_under_grace.dirName(&n5);
    const d_exact = exact_grace.dirName(&n6);

    const now_ns: i96 = @as(i96, 10_000) * std.time.ns_per_s;
    const old_ts: std.Io.Timestamp = .{ .nanoseconds = @as(i96, 100) * std.time.ns_per_s };
    const fresh_ts: std.Io.Timestamp = .{ .nanoseconds = now_ns - 60 * std.time.ns_per_s };
    const future_ts: std.Io.Timestamp = .{ .nanoseconds = now_ns + 600 * std.time.ns_per_s };
    const under_ts: std.Io.Timestamp = .{ .nanoseconds = now_ns - orphan_grace_ns + 1 };
    const exact_ts: std.Io.Timestamp = .{ .nanoseconds = now_ns - orphan_grace_ns };

    var pbuf: [96]u8 = undefined;
    // Stale nested subdir with stale file -> pruned.
    const stale_sub = try std.fmt.bufPrint(&pbuf, "{s}/sub", .{d_stale_nested});
    try tmp.dir.createDirPath(io, stale_sub);
    const stale_nested_file = try std.fmt.bufPrint(&pbuf, "{s}/sub/old.tmp", .{d_stale_nested});
    try tmp.dir.writeFile(io, .{ .sub_path = stale_nested_file, .data = "old" });
    try tmp.dir.setTimestamps(io, stale_nested_file, .{ .modify_timestamp = .{ .new = old_ts } });
    const stale_sub2 = try std.fmt.bufPrint(&pbuf, "{s}/sub", .{d_stale_nested});
    try tmp.dir.setTimestamps(io, stale_sub2, .{ .modify_timestamp = .{ .new = old_ts } });
    try tmp.dir.setTimestamps(io, d_stale_nested, .{ .modify_timestamp = .{ .new = old_ts } });

    // Stale parent and subdir containing a fresh nested file -> spared.
    const active_sub = try std.fmt.bufPrint(&pbuf, "{s}/sub", .{d_active_nested});
    try tmp.dir.createDirPath(io, active_sub);
    const active_nested_file = try std.fmt.bufPrint(&pbuf, "{s}/sub/new.tmp", .{d_active_nested});
    try tmp.dir.writeFile(io, .{ .sub_path = active_nested_file, .data = "new" });
    try tmp.dir.setTimestamps(io, active_nested_file, .{ .modify_timestamp = .{ .new = fresh_ts } });
    const active_sub2 = try std.fmt.bufPrint(&pbuf, "{s}/sub", .{d_active_nested});
    try tmp.dir.setTimestamps(io, active_sub2, .{ .modify_timestamp = .{ .new = old_ts } });
    try tmp.dir.setTimestamps(io, d_active_nested, .{ .modify_timestamp = .{ .new = old_ts } });

    // Broken symlink inside stale orphan dir -> still pruned (not wedged by FileNotFound on symlink follow).
    try tmp.dir.createDirPath(io, d_stale_link);
    const link_path = try std.fmt.bufPrint(&pbuf, "{s}/dangling", .{d_stale_link});
    try tmp.dir.symLink(io, "/nonexistent/target/path", link_path, .{});
    try tmp.dir.setTimestamps(io, link_path, .{ .modify_timestamp = .{ .new = old_ts }, .follow_symlinks = false });
    try tmp.dir.setTimestamps(io, d_stale_link, .{ .modify_timestamp = .{ .new = old_ts } });

    // Future mtime (clock skew) -> spared.
    try tmp.dir.createDirPath(io, d_future);
    try tmp.dir.setTimestamps(io, d_future, .{ .modify_timestamp = .{ .new = future_ts } });

    // Exact boundary: grace_ns - 1ns spared; grace_ns pruned.
    try tmp.dir.createDirPath(io, d_under);
    try tmp.dir.setTimestamps(io, d_under, .{ .modify_timestamp = .{ .new = under_ts } });
    try tmp.dir.createDirPath(io, d_exact);
    try tmp.dir.setTimestamps(io, d_exact, .{ .modify_timestamp = .{ .new = exact_ts } });

    var removed: std.ArrayList([Key.dir_len]u8) = .empty;
    defer removed.deinit(testing.allocator);
    try pruneAt(testing.allocator, io, tmp.dir, mine, &removed, now_ns, orphan_grace_ns);

    try testing.expectEqual(@as(usize, 3), removed.items.len);
    for ([_][]const u8{ d_stale_nested, d_stale_link, d_exact }) |gone| {
        try expectError(error.FileNotFound, tmp.dir.openDir(io, gone, .{}));
    }
    for ([_][]const u8{ d_active_nested, d_future, d_under }) |kept_dir| {
        var d = try tmp.dir.openDir(io, kept_dir, .{});
        d.close(io);
    }
}

test "pipeline manifest: a write never touches a temp file another writer of the same manifest has open" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const flags = [_]metal.Flag{};
    const recipes = sample(&flags);
    const mine = testKey("aaaaaaaaaaaaaaaa", "1111111111111111");
    var name_buf: [Key.dir_len]u8 = undefined;
    const dir_name = mine.dirName(&name_buf);
    try tmp.dir.createDirPath(io, dir_name);
    // A peer process mid-write: its temp file stays whole until it renames it itself.
    var peer_path: [64]u8 = undefined;
    const peer = try std.fmt.bufPrint(&peer_path, "{s}/manifest.bin.tmp", .{dir_name});
    try tmp.dir.writeFile(io, .{ .sub_path = peer, .data = "peer's half-written bytes" });
    try write(testing.allocator, io, tmp.dir, mine, &recipes);
    const kept = try tmp.dir.readFileAlloc(io, peer, testing.allocator, .limited(1 << 10));
    defer testing.allocator.free(kept);
    try testing.expectEqualStrings("peer's half-written bytes", kept);
    var found = try lookup(testing.allocator, io, tmp.dir, mine);
    defer found.deinit();
    try testing.expect(found == .same);
    try testing.expectEqual(recipes.len, found.same.recipes.len);
}

test "pipeline manifest: a pack's key part follows its config and the size of each shard, not other files" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"a\":1}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "model-1.safetensors", .data = "12345" });
    try tmp.dir.createDirPath(io, "mtp");
    try tmp.dir.writeFile(io, .{ .sub_path = "mtp/head.safetensors", .data = "xyz" });
    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const n = try tmp.dir.realPath(io, &root_buf);
    const root = root_buf[0..n];

    const first = try packKey(root);
    try tmp.dir.writeFile(io, .{ .sub_path = "notes.txt", .data = "not part of the pack" });
    try testing.expectEqualSlices(u8, &first, &(try packKey(root)));
    try tmp.dir.writeFile(io, .{ .sub_path = "mtp/head.safetensors", .data = "xyzw" });
    try testing.expect(!std.mem.eql(u8, &first, &(try packKey(root))));
    try tmp.dir.writeFile(io, .{ .sub_path = "mtp/head.safetensors", .data = "xyz" });
    try testing.expectEqualSlices(u8, &first, &(try packKey(root)));
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"a\":2}" });
    try testing.expect(!std.mem.eql(u8, &first, &(try packKey(root))));
}

fn packKey(root: []const u8) ![16]u8 {
    var d: Digest = .{};
    try addPack(&d, testing.allocator, testing.io, root);
    return d.hex();
}

test "pipeline manifest: the build part of a key is stable in one process and follows the GPU and the metal library" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "sushi.metallib", .data = "lib" });
    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const n = try tmp.dir.realPath(io, &root_buf);
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const lib = try std.fmt.bufPrint(&path_buf, "{s}/sushi.metallib", .{root_buf[0..n]});
    const keys = [_][16]u8{ try buildKey("applegpu_g17s", lib), try buildKey("applegpu_g17s", lib), try buildKey("applegpu_g16s", lib) };
    try testing.expectEqualSlices(u8, &keys[0], &keys[1]);
    try testing.expect(!std.mem.eql(u8, &keys[0], &keys[2]));
    try tmp.dir.writeFile(io, .{ .sub_path = "sushi.metallib", .data = "longer lib" });
    try testing.expect(!std.mem.eql(u8, &keys[0], &(try buildKey("applegpu_g17s", lib))));
}

extern "c" fn utimes(path: [*:0]const u8, times: *const [2]std.c.timeval) c_int;

test "pipeline manifest: the build part of a key follows the metal library's bytes, at one size and one mtime" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const n = try tmp.dir.realPath(io, &root_buf);
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const lib = try std.fmt.bufPrintSentinel(&path_buf, "{s}/sushi.metallib", .{root_buf[0..n]}, 0);
    // A kernel whose body changed under the same name: the same size, and a build that stamps one time on its outputs.
    const stamp = [2]std.c.timeval{ .{ .sec = 1_700_000_000, .usec = 0 }, .{ .sec = 1_700_000_000, .usec = 0 } };
    var keys: [2][16]u8 = undefined;
    for ([_][]const u8{ "kernel body one", "kernel body two" }, &keys) |body, *key| {
        try tmp.dir.writeFile(io, .{ .sub_path = "sushi.metallib", .data = body });
        try testing.expectEqual(@as(c_int, 0), utimes(lib.ptr, &stamp));
        key.* = try buildKey("applegpu_g17s", lib);
    }
    try testing.expect(!std.mem.eql(u8, &keys[0], &keys[1]));
}

test "pipeline manifest: a library's hash is its whole bytes' SHA-256, empty, one read long, and a byte past a read" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const n = try tmp.dir.realPath(io, &root_buf);
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const lib = try std.fmt.bufPrint(&path_buf, "{s}/lib.bin", .{root_buf[0..n]});
    const bytes = try testing.allocator.alloc(u8, (2 << 16) + 1);
    defer testing.allocator.free(bytes);
    for (bytes, 0..) |*b, i| b.* = @truncate(i *% 31 +% (i >> 9));
    for ([_]usize{ 0, 1, 1 << 16, (1 << 16) + 1, 2 << 16, (2 << 16) + 1 }) |len| {
        try tmp.dir.writeFile(io, .{ .sub_path = "lib.bin", .data = bytes[0..len] });
        var want: [digest_len]u8 = undefined;
        Sha256.hash(bytes[0..len], &want, .{});
        try testing.expectEqualSlices(u8, &want, &try fileSha256(io, lib));
    }
}

fn buildKey(arch: []const u8, lib: []const u8) ![16]u8 {
    return buildKeyWithDigest("engine-digest-test-v1", arch, lib);
}

fn buildKeyWithDigest(engine_digest: []const u8, arch: []const u8, lib: []const u8) ![16]u8 {
    var d: Digest = .{};
    try addBuild(&d, testing.io, engine_digest, arch, lib);
    return d.hex();
}

test "pipeline manifest: a process has no root until it is given the home" {
    try testing.expect(configuredRoot() == null);
    try setRootFromHome("/home/someone");
    defer state_cell.get().configured_len = 0;
    try testing.expectEqualStrings("/home/someone/.sushi/cache/pipelines", configuredRoot().?);
}

/// Counts the bytes an allocator was ever asked for, over the testing allocator.
const Asked = struct {
    var bytes: usize = 0;
    const vt: std.mem.Allocator.VTable = .{ .alloc = alloc, .resize = resize, .remap = remap, .free = free };
    fn alloc(_: *anyopaque, len: usize, al: std.mem.Alignment, ra: usize) ?[*]u8 {
        bytes += len;
        return testing.allocator.rawAlloc(len, al, ra);
    }
    fn resize(_: *anyopaque, mem: []u8, al: std.mem.Alignment, new_len: usize, ra: usize) bool {
        if (!testing.allocator.rawResize(mem, al, new_len, ra)) return false;
        bytes += new_len -| mem.len;
        return true;
    }
    fn remap(_: *anyopaque, mem: []u8, al: std.mem.Alignment, new_len: usize, ra: usize) ?[*]u8 {
        const p = testing.allocator.rawRemap(mem, al, new_len, ra) orelse return null;
        bytes += new_len -| mem.len;
        return p;
    }
    fn free(_: *anyopaque, mem: []u8, al: std.mem.Alignment, ra: usize) void {
        testing.allocator.rawFree(mem, al, ra);
    }
};

test "pipeline manifest: encoding a large manifest asks for its one buffer, never a growing chain of them" {
    const text: [64 * 1024]u8 = @splat('k');
    var recipes: [48]Recipe = undefined;
    for (&recipes) |*r| r.* = .{ .kind = .source, .function = "big_kernel", .text = &text };
    Asked.bytes = 0;
    const out = try encode(.{ .ptr = undefined, .vtable = &Asked.vt }, "key", &recipes);
    defer testing.allocator.free(out);
    try testing.expect(out.len > 3 * 1024 * 1024);
    try testing.expectEqual(out.len, Asked.bytes);
}

// CheckpointCatalog parity tests live in `checkpoint_catalog.zig` so `pipeline_manifest.zig`
// stays decoupled from checkpoint loading inside the `cooler` compilation unit.

test "pipeline manifest: binaryUuid is non-zero on macOS and addBuild is zero-allocation and tracks engine_digest" {
    if (comptime @import("builtin").os.tag != .macos) return;
    const uuid_a = binaryUuid() orelse return error.MissingBinaryUuid;
    const uuid_b = binaryUuid() orelse return error.MissingBinaryUuid;
    try testing.expectEqualSlices(u8, &uuid_a, &uuid_b);
    var any_nonzero = false;
    for (uuid_a) |b| if (b != 0) {
        any_nonzero = true;
    };
    try testing.expect(any_nonzero);

    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "sushi.metallib", .data = "lib" });
    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const n = try tmp.dir.realPath(io, &root_buf);
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const lib = try std.fmt.bufPrint(&path_buf, "{s}/sushi.metallib", .{root_buf[0..n]});

    const k1 = try buildKeyWithDigest("digest-a", "applegpu_g17s", lib);
    const k2 = try buildKeyWithDigest("digest-a", "applegpu_g17s", lib);
    const k3 = try buildKeyWithDigest("digest-b", "applegpu_g17s", lib);
    try testing.expectEqualSlices(u8, &k1, &k2);
    try testing.expect(!std.mem.eql(u8, &k1, &k3));
}

test "pipeline manifest: parseMachoUuid validates header magic, load-command bounds, and non-zero LC_UUID" {
    // Valid 64-bit Mach-O with one dummy command (16 B) followed by LC_UUID (24 B).
    var buf: [mach_header_64_size + 40]u8 = @splat(0);
    std.mem.writeInt(u32, buf[0..4], mh_magic_64, .little);
    std.mem.writeInt(u32, buf[16..20], 2, .little); // ncmds
    std.mem.writeInt(u32, buf[20..24], 40, .little); // sizeofcmds
    // cmd 0: dummy LC_SEGMENT_64 (0x19), size 16
    std.mem.writeInt(u32, buf[32..36], 0x19, .little);
    std.mem.writeInt(u32, buf[36..40], 16, .little);
    // cmd 1: LC_UUID, size 24
    std.mem.writeInt(u32, buf[48..52], lc_uuid, .little);
    std.mem.writeInt(u32, buf[52..56], 24, .little);
    const want = [16]u8{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 };
    @memcpy(buf[56..72], &want);

    try testing.expectEqualSlices(u8, &want, &(parseMachoUuid(&buf, buf.len) orelse return error.ExpectedUuid));
    // Truncated buffer or wrong magic -> null.
    try testing.expect(parseMachoUuid(&buf, 16) == null);
    try testing.expect(parseMachoUuid(&buf, buf.len - 1) == null);
    var bad = buf;
    bad[0] = 0;
    try testing.expect(parseMachoUuid(&bad, bad.len) == null);
    // cmdsize < 8 -> null.
    bad = buf;
    std.mem.writeInt(u32, bad[36..40], 4, .little);
    try testing.expect(parseMachoUuid(&bad, bad.len) == null);
    // cmdsize overruns sizeofcmds -> null.
    bad = buf;
    std.mem.writeInt(u32, bad[36..40], 100, .little);
    try testing.expect(parseMachoUuid(&bad, bad.len) == null);
    // LC_UUID cmdsize != 24 -> null (both too short and oversized).
    bad = buf;
    std.mem.writeInt(u32, bad[52..56], 16, .little);
    try testing.expect(parseMachoUuid(&bad, bad.len) == null);
    var wide_uuid: [mach_header_64_size + 28]u8 = @splat(0);
    std.mem.writeInt(u32, wide_uuid[0..4], mh_magic_64, .little);
    std.mem.writeInt(u32, wide_uuid[16..20], 1, .little);
    std.mem.writeInt(u32, wide_uuid[20..24], 28, .little);
    std.mem.writeInt(u32, wide_uuid[32..36], lc_uuid, .little);
    std.mem.writeInt(u32, wide_uuid[36..40], 28, .little);
    @memcpy(wide_uuid[40..56], &want);
    try testing.expect(parseMachoUuid(&wide_uuid, wide_uuid.len) == null);
    // Unaligned preceding cmdsize (9 B) parses safely without alignment UB.
    var unaligned: [mach_header_64_size + 33]u8 = @splat(0);
    std.mem.writeInt(u32, unaligned[0..4], mh_magic_64, .little);
    std.mem.writeInt(u32, unaligned[16..20], 2, .little);
    std.mem.writeInt(u32, unaligned[20..24], 33, .little);
    std.mem.writeInt(u32, unaligned[32..36], 0x19, .little);
    std.mem.writeInt(u32, unaligned[36..40], 9, .little);
    std.mem.writeInt(u32, unaligned[41..45], lc_uuid, .little);
    std.mem.writeInt(u32, unaligned[45..49], 24, .little);
    @memcpy(unaligned[49..65], &want);
    try testing.expectEqualSlices(u8, &want, &(parseMachoUuid(&unaligned, unaligned.len) orelse return error.ExpectedUuid));
    // Huge ncmds or sizeofcmds terminates cleanly without overflow.
    bad = buf;
    std.mem.writeInt(u32, bad[16..20], std.math.maxInt(u32), .little);
    std.mem.writeInt(u32, bad[48..52], 0x20, .little);
    try testing.expect(parseMachoUuid(&bad, bad.len) == null);
    bad = buf;
    std.mem.writeInt(u32, bad[20..24], std.math.maxInt(u32), .little);
    try testing.expect(parseMachoUuid(&bad, bad.len) == null);
    // All-zero UUID -> null (forces full-file fallback).
    bad = buf;
    @memset(bad[56..72], 0);
    try testing.expect(parseMachoUuid(&bad, bad.len) == null);
    // No LC_UUID present -> null.
    bad = buf;
    std.mem.writeInt(u32, bad[48..52], 0x20, .little);
    try testing.expect(parseMachoUuid(&bad, bad.len) == null);
}

test "pipeline manifest: plan envelope round-trips bit-exact and rejects corruption, truncation, wrong key or wrong arch" {
    const a = testing.allocator;
    var key: [digest_len]u8 = undefined;
    for (&key, 0..) |*b, i| b.* = @intCast(i + 0x11);
    const wide = [_]WideEntry{
        .{ .rows = 1024, .need = .{ .scratch = 128 << 20, .host = 4 << 20 } },
        .{ .rows = 4096, .need = .{ .scratch = 512 << 20, .host = 16 << 20 } },
    };
    const extra = [_]u8{ 0xde, 0xad, 0xbe, 0xef, 0x42 };
    const env: PlanEnvelope = .{
        .arch = "test_arch",
        .key = key,
        .narrow = .{ .scratch = 64 << 20, .host = 2 << 20 },
        .encode = .{ .scratch = 96 << 20, .host = 1 << 20 },
        .wide = &wide,
        .extra = &extra,
    };

    const bytes = try encodePlanEnvelope(a, env);
    defer a.free(bytes);

    var loaded = try decodePlanEnvelope(a, bytes, "test_arch", key);
    defer loaded.deinit(a);
    try testing.expectEqualSlices(u8, &key, &loaded.key);
    try testing.expectEqual(env.narrow, loaded.narrow);
    try testing.expectEqual(env.encode, loaded.encode);
    try testing.expectEqual(wide.len, loaded.wide.len);
    for (wide, loaded.wide) |w, g| try testing.expectEqual(w, g);
    try testing.expectEqualSlices(u8, &extra, loaded.extra);

    // Every truncation is refused cleanly.
    for (0..bytes.len) |cut| {
        const res = decodePlanEnvelope(a, bytes[0..cut], "test_arch", key);
        if (res) |*ok| {
            var l = ok.*;
            l.deinit(a);
            return error.TruncatedEnvelopeAccepted;
        } else |e| try testing.expect(e == error.EnvelopeTruncated or e == error.EnvelopeChecksum or e == error.EnvelopeMagic);
    }

    // Wrong key & wrong arch refused cleanly.
    var bad_key = key;
    bad_key[0] ^= 1;
    try expectError(error.EnvelopeKey, decodePlanEnvelope(a, bytes, "test_arch", bad_key));
    try expectError(error.EnvelopeArch, decodePlanEnvelope(a, bytes, "other_arch", key));

    // Bit flip -> checksum failure; bad magic -> EnvelopeMagic; bad version -> EnvelopeVersion.
    const copy = try a.dupe(u8, bytes);
    defer a.free(copy);
    copy[copy.len / 2] ^= 0x80;
    try expectError(error.EnvelopeChecksum, decodePlanEnvelope(a, copy, "test_arch", key));
    copy[copy.len / 2] ^= 0x80;
    copy[0] = 'X';
    try expectError(error.EnvelopeMagic, decodePlanEnvelope(a, copy, "test_arch", key));
    copy[0] = envelope_magic[0];
    std.mem.writeInt(u32, copy[envelope_magic.len..][0..4], envelope_version + 1, .little);
    var sum: [digest_len]u8 = undefined;
    Sha256.hash(copy[0 .. copy.len - digest_len], &sum, .{});
    @memcpy(copy[copy.len - digest_len ..], &sum);
    try expectError(error.EnvelopeVersion, decodePlanEnvelope(a, copy, "test_arch", key));

    // Sidecar write + read + truncation on disk.
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const mk = testKey("aaaaaaaaaaaaaaaa", "1111111111111111");
    try expectError(error.EnvelopeMissing, readPlanEnvelope(a, io, tmp.dir, mk, "test_arch", key));
    try writePlanEnvelope(a, io, tmp.dir, mk, env);
    var disk = try readPlanEnvelope(a, io, tmp.dir, mk, "test_arch", key);
    defer disk.deinit(a);
    try testing.expectEqual(env.narrow, disk.narrow);
    try testing.expectEqual(env.encode, disk.encode);
    try testing.expectEqualSlices(u8, &extra, disk.extra);

    // No temp files left beside the sidecar.
    var dir_buf: [Key.dir_len]u8 = undefined;
    var sub_dir = try tmp.dir.openDir(io, mk.dirName(&dir_buf), .{ .iterate = true });
    defer sub_dir.close(io);
    var file_buf: [envelope_file_name_len]u8 = undefined;
    const expected_name = planEnvelopeFileName(&file_buf, key);
    var it = sub_dir.iterate();
    while (try it.next(io)) |entry| try testing.expectEqualStrings(expected_name, entry.name);

    // Encoder rejects empty or oversized arch names.
    var bad_env = env;
    bad_env.arch = "";
    try expectError(error.EnvelopeCorrupt, encodePlanEnvelope(a, bad_env));
    const long_arch: [max_envelope_arch_bytes + 1]u8 = @splat('a');
    bad_env.arch = &long_arch;
    try expectError(error.EnvelopeCorrupt, encodePlanEnvelope(a, bad_env));

    // Crafted valid-checksum payloads with unbounded wide_count, extra_len, or trailing bytes are rejected cleanly.
    const finalize = struct {
        fn go(list: *std.ArrayList(u8), alloc: std.mem.Allocator) !void {
            var s: [digest_len]u8 = undefined;
            Sha256.hash(list.items, &s, .{});
            try list.appendSlice(alloc, &s);
        }
    }.go;

    // 1. Huge wide_count (1 << 30) with valid checksum -> EnvelopeCorrupt before alloc.
    {
        var raw: std.ArrayList(u8) = .empty;
        defer raw.deinit(a);
        try raw.appendSlice(a, envelope_magic);
        try putU32(&raw, a, envelope_version);
        try raw.appendSlice(a, &key);
        try putBytes(&raw, a, "test_arch");
        for (0..4) |_| try putU64(&raw, a, 0);
        try putU32(&raw, a, 1 << 30);
        try putU32(&raw, a, 0);
        try finalize(&raw, a);
        try expectError(error.EnvelopeCorrupt, decodePlanEnvelope(a, raw.items, "test_arch", key));
    }
    // 2. Trailing byte after extra with valid checksum -> EnvelopeCorrupt.
    {
        var raw: std.ArrayList(u8) = .empty;
        defer raw.deinit(a);
        try raw.appendSlice(a, bytes[0 .. bytes.len - digest_len]);
        try raw.append(a, 0x00);
        try finalize(&raw, a);
        try expectError(error.EnvelopeCorrupt, decodePlanEnvelope(a, raw.items, "test_arch", key));
    }
    // 3. Oversized extra (> max_envelope_extra_bytes) with valid checksum -> EnvelopeCorrupt.
    {
        var raw: std.ArrayList(u8) = .empty;
        defer raw.deinit(a);
        try raw.appendSlice(a, envelope_magic);
        try putU32(&raw, a, envelope_version);
        try raw.appendSlice(a, &key);
        try putBytes(&raw, a, "test_arch");
        for (0..4) |_| try putU64(&raw, a, 0);
        try putU32(&raw, a, 0);
        try putU32(&raw, a, max_envelope_extra_bytes + 1);
        try raw.appendNTimes(a, 0, max_envelope_extra_bytes + 1);
        try finalize(&raw, a);
        try expectError(error.EnvelopeCorrupt, decodePlanEnvelope(a, raw.items, "test_arch", key));
    }
}

test "pipeline manifest: symlinked shard size changes pack key across root, subdir, symlinked subdir, and catalog parity" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "blobs");
    try tmp.dir.createDirPath(io, "extdir");
    try tmp.dir.createDirPath(io, "snap/sub");
    try tmp.dir.writeFile(io, .{ .sub_path = "snap/config.json", .data = "{\"a\":1}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "blobs/w1", .data = "12345" });
    try tmp.dir.writeFile(io, .{ .sub_path = "blobs/w2", .data = "abcdef" });
    try tmp.dir.writeFile(io, .{ .sub_path = "extdir/ext-1.safetensors", .data = "xyz" });
    try tmp.dir.symLink(io, "../blobs/w1", "snap/model-1.safetensors", .{});
    try tmp.dir.symLink(io, "../../blobs/w2", "snap/sub/sub-1.safetensors", .{});
    try tmp.dir.symLink(io, "../extdir", "snap/linkdir", .{});
    try tmp.dir.symLink(io, "../extdir", "snap/dirlink.safetensors", .{});
    try tmp.dir.symLink(io, "../blobs/missing", "snap/dangling.safetensors", .{});
    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const n = try tmp.dir.realPath(io, &root_buf);
    var snap_buf: [std.fs.max_path_bytes]u8 = undefined;
    const snap = try std.fmt.bufPrint(&snap_buf, "{s}/snap", .{root_buf[0..n]});
    const first = try packKey(snap);

    // Growing root symlinked shard changes packKey.
    try tmp.dir.writeFile(io, .{ .sub_path = "blobs/w1", .data = "1234567890" });
    const second = try packKey(snap);
    try testing.expect(!std.mem.eql(u8, &first, &second));

    // Growing depth-1 subdir symlinked shard changes packKey.
    try tmp.dir.writeFile(io, .{ .sub_path = "blobs/w2", .data = "abcdefghijkl" });
    const third = try packKey(snap);
    try testing.expect(!std.mem.eql(u8, &second, &third));

    // Growing shard inside a symlinked subdir changes packKey.
    try tmp.dir.writeFile(io, .{ .sub_path = "extdir/ext-1.safetensors", .data = "xyz123" });
    const fourth = try packKey(snap);
    try testing.expect(!std.mem.eql(u8, &third, &fourth));
}

test "pipeline manifest: addArchiveBuild excludes LC_UUID, tracks metallib/gpu/os, and archiveKeyPath isolates archives dir" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "lib_a.metallib", .data = "metallib-v1" });
    try tmp.dir.writeFile(io, .{ .sub_path = "lib_b.metallib", .data = "metallib-v2" });
    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const n = try tmp.dir.realPath(io, &root_buf);
    var a_buf: [std.fs.max_path_bytes]u8 = undefined;
    var b_buf: [std.fs.max_path_bytes]u8 = undefined;
    const lib_a = try std.fmt.bufPrint(&a_buf, "{s}/lib_a.metallib", .{root_buf[0..n]});
    const lib_b = try std.fmt.bufPrint(&b_buf, "{s}/lib_b.metallib", .{root_buf[0..n]});

    // Zero heap allocations and deterministic for identical (metallib, gpu, os).
    var d1: Digest = .{};
    try addArchiveBuild(&d1, io, "applegpu_g13d", lib_a);
    const k1 = d1.hex();
    var d2: Digest = .{};
    try addArchiveBuild(&d2, io, "applegpu_g13d", lib_a);
    try testing.expectEqualSlices(u8, &k1, &d2.hex());

    // Changing metallib bytes or GPU arch invalidates the archive build key.
    var d_lib: Digest = .{};
    try addArchiveBuild(&d_lib, io, "applegpu_g13d", lib_b);
    try testing.expect(!std.mem.eql(u8, &k1, &d_lib.hex()));

    var d_gpu: Digest = .{};
    try addArchiveBuild(&d_gpu, io, "applegpu_g17s", lib_a);
    try testing.expect(!std.mem.eql(u8, &k1, &d_gpu.hex()));

    // Differs from `addBuild` (which includes `engine_digest`), and changing `engine_digest` leaves `addArchiveBuild` unchanged.
    var d_full_a: Digest = .{};
    try addBuild(&d_full_a, io, "digest-a", "applegpu_g13d", lib_a);
    const full_a = d_full_a.hex();
    var d_full_b: Digest = .{};
    try addBuild(&d_full_b, io, "digest-b", "applegpu_g13d", lib_a);
    const full_b = d_full_b.hex();
    try testing.expect(!std.mem.eql(u8, &k1, &full_a));
    try testing.expect(!std.mem.eql(u8, &full_a, &full_b));

    // `archiveKeyPath` isolates under `<root>/archives/<scope>-<archive_build>.bin`.
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const scope: [16]u8 = @splat('a');
    const apath = try archiveKeyPath(&pbuf, "/tmp/root", scope, k1);
    const expected = try std.fmt.allocPrint(testing.allocator, "/tmp/root/archives/{s}-{s}.bin", .{ scope, k1 });
    defer testing.allocator.free(expected);
    try testing.expectEqualStrings(expected, apath);
}

test "plan identity ignores pipeline builds but binds scope, engine, hardware and pack" {
    const a = testKey("aaaaaaaaaaaaaaaa", "1111111111111111");
    var b = a;
    b.build = @splat('2');
    const pack: [32]u8 = @splat(1);
    const profile = @import("sushi_device").Profile.fromProbes(.{ .arch = "g17s", .os = "26.2", .ram_bytes = 64, .gpu_cores = 40 });
    inline for (.{ "generation", "ram_bytes", "gpu_cores", "os" }) |field| {
        var unknown = profile;
        @field(unknown, field) = std.mem.zeroes(@TypeOf(@field(unknown, field)));
        try expectError(error.PlanDeviceUnknown, planIdentity(a, "engine", "g17s", unknown, pack));
    }
    try expectError(error.PlanDeviceUnknown, planIdentity(a, "engine", "", profile, pack));
    const key = try planIdentity(a, "engine", "g17s", profile, pack);
    try testing.expectEqual(key, try planIdentity(b, "engine", "g17s", profile, pack));
    b.scope = @splat('b');
    var held = profile;
    held.withheld = true;
    var ram = profile;
    ram.ram_bytes = 96;
    var cores = profile;
    cores.gpu_cores = 64;
    var os = profile;
    os.os.minor = 1;
    for ([_]Key{
        try planIdentity(a, "engine", "g17s", held, pack),
        try planIdentity(b, "engine", "g17s", profile, pack),
        try planIdentity(a, "changed", "g17s", profile, pack),
        try planIdentity(a, "engine", "g17d", profile, pack),
        try planIdentity(a, "engine", "g17s", ram, pack),
        try planIdentity(a, "engine", "g17s", cores, pack),
        try planIdentity(a, "engine", "g17s", os, pack),
        try planIdentity(a, "engine", "g17s", profile, @splat(2)),
    }) |changed| try testing.expect(!std.meta.eql(key, changed));
}

test "pipeline manifest: Digest.addStruct hashes every field, ignores padding, and rejects pointers/slices/floats" {
    const Mode = enum(u8) { off, fast, exact };
    const Inner = struct { a: u16 = 7, flag: bool = false };
    const KeyStruct = struct {
        scope: [4]u8 = .{ 'a', 'b', 'c', 'd' },
        flag: bool = true,
        u8_v: u8 = 3,
        u32_v: u32 = 42,
        i32_v: i32 = -7,
        u64_v: u64 = 0x1234_5678_9abc_def0,
        usize_v: usize = 1024,
        mode: Mode = .fast,
        opt_u32: ?u32 = null,
        opt_inner: ?Inner = .{ .a = 11, .flag = true },
        nested: Inner = .{ .a = 5, .flag = false },
    };

    const hashOf = struct {
        fn run(v: KeyStruct) [16]u8 {
            var d: Digest = .{};
            d.addStruct(v);
            return d.hex();
        }
    }.run;

    const base: KeyStruct = .{};
    const h0 = hashOf(base);
    try testing.expectEqualSlices(u8, &h0, &hashOf(base));

    // Padding bytes must never affect the digest.
    const Padded = struct { a: u8, b: u64, c: bool };
    var p1: Padded = undefined;
    @memset(std.mem.asBytes(&p1), 0xaa);
    p1.a = 1;
    p1.b = 2;
    p1.c = true;
    var p2: Padded = undefined;
    @memset(std.mem.asBytes(&p2), 0x55);
    p2.a = 1;
    p2.b = 2;
    p2.c = true;
    var dp1: Digest = .{};
    dp1.addStruct(p1);
    var dp2: Digest = .{};
    dp2.addStruct(p2);
    try testing.expectEqualSlices(u8, &dp1.final(), &dp2.final());

    // Optional null vs zero payload must differ.
    var opt_zero = base;
    opt_zero.opt_u32 = 0;
    try testing.expect(!std.mem.eql(u8, &h0, &hashOf(opt_zero)));

    // Mutating every field changes the digest.
    const mutations = [_]KeyStruct{
        blk: {
            var v = base;
            v.scope[0] = 'z';
            break :blk v;
        },
        blk: {
            var v = base;
            v.flag = false;
            break :blk v;
        },
        blk: {
            var v = base;
            v.u8_v = 4;
            break :blk v;
        },
        blk: {
            var v = base;
            v.u32_v = 43;
            break :blk v;
        },
        blk: {
            var v = base;
            v.i32_v = -8;
            break :blk v;
        },
        blk: {
            var v = base;
            v.u64_v += 1;
            break :blk v;
        },
        blk: {
            var v = base;
            v.usize_v += 1;
            break :blk v;
        },
        blk: {
            var v = base;
            v.mode = .exact;
            break :blk v;
        },
        opt_zero,
        blk: {
            var v = base;
            v.opt_inner = null;
            break :blk v;
        },
        blk: {
            var v = base;
            v.opt_inner.?.a = 12;
            break :blk v;
        },
        blk: {
            var v = base;
            v.opt_inner.?.flag = false;
            break :blk v;
        },
        blk: {
            var v = base;
            v.nested.a = 6;
            break :blk v;
        },
        blk: {
            var v = base;
            v.nested.flag = true;
            break :blk v;
        },
    };
    for (mutations) |mut| try testing.expect(!std.mem.eql(u8, &h0, &hashOf(mut)));

    // Comptime validator accepts supported value types and rejects pointers, slices, floats, non-u8 arrays, and unions.
    try testing.expect(Digest.validateStructFieldType(KeyStruct) == null);
    try testing.expect(Digest.validateStructFieldType([16]u8) == null);
    try testing.expect(Digest.validateStructFieldType(struct { p: *const u8 }) != null);
    try testing.expect(Digest.validateStructFieldType(struct { s: []const u8 }) != null);
    try testing.expect(Digest.validateStructFieldType(struct { f: f32 }) != null);
    try testing.expect(Digest.validateStructFieldType(struct { f: f64 }) != null);
    try testing.expect(Digest.validateStructFieldType(struct { a: [4]u32 }) != null);
    try testing.expect(Digest.validateStructFieldType(struct { o: ?[]const u8 }) != null);
    try testing.expect(Digest.validateStructFieldType(struct { o: ?f32 }) != null);
    try testing.expect(Digest.validateStructFieldType(struct { n: struct { p: ?*u32 } }) != null);
    try testing.expect(Digest.validateStructFieldType(union(enum) { a: u32, b: bool }) != null);
}
