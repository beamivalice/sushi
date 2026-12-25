//! Shared loop-bundle directory resolution, manifest JSON parsing, SHA-256 verification,
//! safetensors header/tensor reading, and recurrent visit-schedule helpers.
//!
//! Pure MLX-free leaf module with zero global mutable state so host-tier tests validate it
//! directly. Architecture-specific adapter schemas, LoRA targets, and runtime math stay in
//! each architecture's `*_loop.zig`.
const std = @import("std");
const loop_spec = @import("loop_spec.zig");
const expectError = @import("test_expect.zig").expectError;

pub const LoopSpec = loop_spec.LoopSpec;
pub const baked_subdir = loop_spec.baked_subdir;

// ── Recurrent Visit Schedule ─────────────────────────────────────────────

/// Extra core layer slots held past the backbone's `layers` slots at pass count `depth_t`:
/// `0` when `depth_t <= 1`, else `(depth_t - 1) * (core_end - core_start)`.
pub fn extraLayers(core_start: u32, core_end: u32, depth_t: usize) usize {
    if (depth_t <= 1) return 0;
    return (depth_t - 1) * @as(usize, core_end - core_start);
}

/// Total layer visits of one forward at `depth_t` passes over a backbone of `layers`.
pub fn visits(core_start: u32, core_end: u32, layers: usize, depth_t: usize) usize {
    return layers + extraLayers(core_start, core_end, depth_t);
}

/// Physical layer index run at visit `v`.
pub fn visitLayer(core_start: u32, core_end: u32, depth_t: usize, v: usize) usize {
    if (depth_t <= 1) return v;
    const cs: usize = core_start;
    const n: usize = core_end - core_start;
    if (v < cs) return v;
    if (v < cs + depth_t * n) return cs + (v - cs) % n;
    return v - (depth_t - 1) * n;
}

/// Visit index of physical layer `li` in pass `q` (`q` counts only inside the core).
pub fn visitOf(core_start: u32, core_end: u32, depth_t: usize, q: usize, li: usize) usize {
    if (depth_t <= 1) return li;
    if (li < core_start) return li;
    const n: usize = core_end - core_start;
    if (li < core_end) return li + q * n;
    return li + (depth_t - 1) * n;
}

// ── Common Spec Flag Refusals ────────────────────────────────────────────

pub const SpecDecision = union(enum) {
    stop: ?[]const u8,
    active,
};

/// Validates architecture-agnostic `--loop` / `--no-loop` / `--loop-depth` / `--loopcd-*`
/// (and optional `--loop-exit-cos`) flag combinations before consulting any loaded manifest.
pub fn checkCommonRefusal(spec: LoopSpec, check_exit_cos: bool) SpecDecision {
    if (spec.no_loop) {
        if (spec.depth) |d| if (d >= 2) return .{ .stop = "--loop-depth >= 2 cannot be combined with --no-loop or --loop off" };
        if (spec.cd_omega != 0 or spec.cd_omega_given or spec.cd_ref_given) return .{ .stop = "--loopcd-omega and --loopcd-ref cannot be combined with --no-loop" };
        if (check_exit_cos and (spec.exit_cos != loop_spec.default_exit_cos or spec.exit_cos_given)) return .{ .stop = "--loop-exit-cos cannot be combined with --no-loop" };
        return .{ .stop = null };
    }
    if (!spec.isRequested()) {
        if (spec.cd_omega != 0 or spec.cd_omega_given or spec.cd_ref_given) return .{ .stop = "--loopcd-omega and --loopcd-ref need --loop" };
        if (check_exit_cos and (spec.exit_cos != loop_spec.default_exit_cos or spec.exit_cos_given)) return .{ .stop = "--loop-exit-cos needs --loop" };
        return .{ .stop = null };
    }
    if (spec.cd_omega != 0) if (spec.depth) |d| if (d < 2) {
        return .{ .stop = "--loopcd-omega acts between passes: it needs --loop-depth 2 or more" };
    };
    return .active;
}

// ── Directory Resolution & File I/O ──────────────────────────────────────

/// Validates that `sub_path` is a clean relative sub-path inside a directory:
/// non-empty, no absolute prefix, no backslash or NUL byte, and no `.`, `..`,
/// or empty (`//` / trailing `/`) segments. Prevents path traversal when
/// opening filenames parsed from untrusted index or manifest files.
pub fn isSafeSubPath(sub_path: []const u8) bool {
    if (sub_path.len == 0) return false;
    if (sub_path[0] == '/' or sub_path[0] == '\\') return false;
    for (sub_path) |ch| {
        if (ch == '\\' or ch == 0) return false;
    }
    var it = std.mem.splitScalar(u8, sub_path, '/');
    while (it.next()) |seg| {
        if (seg.len == 0 or std.mem.eql(u8, seg, ".") or std.mem.eql(u8, seg, "..")) return false;
    }
    return true;
}

/// Reads `filename` inside `dir_path` up to `max_bytes`.
pub fn readDirFile(
    gpa: std.mem.Allocator,
    io: std.Io,
    dir_path: []const u8,
    filename: []const u8,
    max_bytes: usize,
) error{ Missing, OutOfMemory }![]u8 {
    if (!isSafeSubPath(filename)) return error.Missing;
    var d = std.Io.Dir.cwd().openDir(io, dir_path, .{}) catch return error.Missing;
    defer d.close(io);
    const st = d.statFile(io, filename, .{}) catch return error.Missing;
    if (st.kind != .file) return error.Missing;
    return d.readFileAlloc(io, filename, gpa, .limited(max_bytes)) catch |e| switch (e) {
        error.OutOfMemory => error.OutOfMemory,
        else => error.Missing,
    };
}

/// Resolves and validates a loop bundle directory:
/// - If `explicit_dir` is set: validates `<explicit_dir>` via `validate` and returns an owned copy.
/// - Else: checks `<model_dir>/loop/<manifest_filename>`; returns `null` if absent, or validates and
///   returns an owned `<model_dir>/loop` path if present.
pub fn resolveDir(
    comptime Err: type,
    allocator: std.mem.Allocator,
    io: std.Io,
    model_dir: []const u8,
    explicit_dir: ?[]const u8,
    manifest_filename: []const u8,
    comptime validate: fn (std.mem.Allocator, std.Io, []const u8) Err!void,
) Err!?[]u8 {
    if (explicit_dir) |d| {
        try validate(allocator, io, d);
        return try allocator.dupe(u8, d);
    }
    if (!loop_spec.hasBakedManifestFile(io, model_dir, manifest_filename)) return null;
    const baked = try std.fs.path.join(allocator, &.{ model_dir, baked_subdir });
    errdefer allocator.free(baked);
    try validate(allocator, io, baked);
    return baked;
}

/// Resolves the loop directory for `spec`, honoring the default-off invariant: returns `null`
/// immediately with zero allocations and zero filesystem probes when `!spec.isRequested()`.
pub fn resolveDirForSpec(
    comptime Err: type,
    allocator: std.mem.Allocator,
    io: std.Io,
    model_dir: []const u8,
    spec: LoopSpec,
    manifest_filename: []const u8,
    comptime validate: fn (std.mem.Allocator, std.Io, []const u8) Err!void,
) Err!?[]u8 {
    if (!spec.isRequested()) return null;
    return resolveDir(Err, allocator, io, model_dir, spec.dir, manifest_filename, validate);
}

// ── JSON / Metadata / Env Helpers ────────────────────────────────────────

pub fn jsonU32(v: ?std.json.Value) ?u32 {
    const x = v orelse return null;
    return switch (x) {
        .integer => |i| std.math.cast(u32, i),
        else => null,
    };
}

pub fn jsonF64(v: ?std.json.Value) ?f64 {
    const x = v orelse return null;
    return switch (x) {
        .integer => |i| @floatFromInt(i),
        .float => |f| f,
        else => null,
    };
}

pub fn jsonBoolOpt(o: std.json.ObjectMap, key: []const u8) error{Malformed}!bool {
    const v = o.get(key) orelse return false;
    return if (v == .bool) v.bool else error.Malformed;
}

pub fn jsonHex32(o: std.json.ObjectMap, key: []const u8) ?[32]u8 {
    const v = o.get(key) orelse return null;
    if (v != .string or v.string.len != 64) return null;
    var out: [32]u8 = undefined;
    _ = std.fmt.hexToBytes(&out, v.string) catch return null;
    return out;
}

pub fn metaStr(obj: std.json.ObjectMap, key: []const u8) ?[]const u8 {
    const v = obj.get(key) orelse return null;
    return if (v == .string) v.string else null;
}

pub fn metaU32(obj: std.json.ObjectMap, key: []const u8) ?u32 {
    const s = metaStr(obj, key) orelse return null;
    return std.fmt.parseInt(u32, s, 10) catch null;
}

pub fn metaU64(obj: std.json.ObjectMap, key: []const u8) ?u64 {
    const s = metaStr(obj, key) orelse return null;
    return std.fmt.parseInt(u64, s, 10) catch null;
}

pub fn metaF32(obj: std.json.ObjectMap, key: []const u8) ?f32 {
    const s = metaStr(obj, key) orelse return null;
    const x = std.fmt.parseFloat(f64, s) catch return null;
    if (!std.math.isFinite(x)) return null;
    const f: f32 = @floatCast(x);
    if (!std.math.isFinite(f)) return null;
    return f;
}

pub fn metaBool(obj: std.json.ObjectMap, key: []const u8) ?bool {
    const s = metaStr(obj, key) orelse return null;
    if (std.mem.eql(u8, s, "true") or std.mem.eql(u8, s, "1")) return true;
    if (std.mem.eql(u8, s, "false") or std.mem.eql(u8, s, "0")) return false;
    return null;
}

pub fn parseUintDec(s: []const u8) ?u32 {
    if (s.len == 0) return null;
    return std.fmt.parseInt(u32, s, 10) catch null;
}

pub fn envFlagOn(name: [*:0]const u8) bool {
    const raw = std.c.getenv(name) orelse return false;
    const v = std.mem.span(raw);
    return std.mem.eql(u8, v, "1") or
        std.ascii.eqlIgnoreCase(v, "true") or
        std.ascii.eqlIgnoreCase(v, "yes") or
        std.ascii.eqlIgnoreCase(v, "on");
}

// ── SHA-256 & Digest Helpers ─────────────────────────────────────────────

pub fn verifySha256(payload: []const u8, expected: *const [32]u8) bool {
    var sha: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(payload, &sha, .{});
    return std.mem.eql(u8, &sha, expected);
}

/// Finalizes a SHA-256 state into a non-zero little-endian u64 content digest (`| 1`).
pub fn finishDigestU64(h: *std.crypto.hash.sha2.Sha256) u64 {
    var out: [32]u8 = undefined;
    h.final(&out);
    return std.mem.readInt(u64, out[0..8], .little) | 1;
}

/// Combines a base content digest with an explicit pass count `depth_t`. Never 0.
pub fn digestAt(base: u64, depth_t: usize) u64 {
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    h.update(std.mem.asBytes(&base));
    const d: u32 = @intCast(depth_t);
    h.update(std.mem.asBytes(&d));
    return finishDigestU64(&h);
}

// ── Safetensors Header & Tensor Readers ──────────────────────────────────

pub const SafetensorsHeader = struct {
    parsed: std.json.Parsed(std.json.Value),
    obj: std.json.ObjectMap,
    raw_hdr: ?[]u8 = null,
    gpa: ?std.mem.Allocator = null,
    data_start: usize,
    data_len: u64,
    file_size: u64,

    pub fn object(self: *const SafetensorsHeader) std.json.ObjectMap {
        return self.obj;
    }

    pub fn tensorCount(self: *const SafetensorsHeader) usize {
        const obj = self.object();
        return obj.count() - @as(usize, if (obj.contains("__metadata__")) 1 else 0);
    }

    pub fn headerBytes(self: *const SafetensorsHeader) []const u8 {
        return self.raw_hdr orelse &.{};
    }

    pub fn deinit(self: *SafetensorsHeader) void {
        self.parsed.deinit();
        if (self.raw_hdr) |buf| {
            if (self.gpa) |a| a.free(buf);
        }
        self.* = undefined;
    }
};

/// Parses a safetensors header JSON object from an in-memory buffer.
pub fn parseSafetensorsHeaderMemory(
    gpa: std.mem.Allocator,
    payload: []const u8,
    max_hdr_bytes: u64,
) error{ Malformed, OutOfMemory }!SafetensorsHeader {
    if (payload.len < 8) return error.Malformed;
    const hn = std.mem.readInt(u64, payload[0..8], .little);
    if (hn == 0 or hn > max_hdr_bytes or hn > payload.len - 8) return error.Malformed;
    const data_start: usize = 8 + @as(usize, @intCast(hn));
    const hp = std.json.parseFromSlice(std.json.Value, gpa, payload[8..data_start], .{ .duplicate_field_behavior = .@"error" }) catch |e| return switch (e) {
        error.OutOfMemory => error.OutOfMemory,
        else => error.Malformed,
    };
    errdefer hp.deinit();
    if (hp.value != .object) return error.Malformed;
    return .{
        .parsed = hp,
        .obj = hp.value.object,
        .data_start = data_start,
        .data_len = @intCast(payload.len - data_start),
        .file_size = @intCast(payload.len),
    };
}

pub const OpenedSafetensors = struct {
    file: std.Io.File,
    hdr: SafetensorsHeader,

    pub fn deinit(self: *OpenedSafetensors, io: std.Io) void {
        self.file.close(io);
        self.hdr.deinit();
        self.* = undefined;
    }
};

/// Returns true iff `sub_path` is a safe relative sub-path inside `dir` pointing to a regular file.
pub fn isRegularFile(io: std.Io, dir: std.Io.Dir, sub_path: []const u8) bool {
    if (!isSafeSubPath(sub_path)) return false;
    const st = dir.statFile(io, sub_path, .{}) catch return false;
    return st.kind == .file;
}

/// Parses a safetensors header JSON object from an already-open regular file `f`.
/// Keeps `raw_hdr` alive so callers can inspect or SHA-256 the exact header bytes.
pub fn readSafetensorsHeaderFromOpenFile(
    gpa: std.mem.Allocator,
    io: std.Io,
    f: std.Io.File,
    max_hdr_bytes: u64,
) error{ Missing, Malformed, OutOfMemory }!SafetensorsHeader {
    const st = f.stat(io) catch return error.Missing;
    if (st.kind != .file or st.size < 8) return error.Malformed;
    var hdr_len_buf: [8]u8 = undefined;
    if ((f.readPositionalAll(io, &hdr_len_buf, 0) catch return error.Malformed) != 8) return error.Malformed;
    const hn = std.mem.readInt(u64, &hdr_len_buf, .little);
    if (hn == 0 or hn > max_hdr_bytes or hn > st.size - 8) return error.Malformed;
    const hdr_bytes = try gpa.alloc(u8, @intCast(hn));
    errdefer gpa.free(hdr_bytes);
    if ((f.readPositionalAll(io, hdr_bytes, 8) catch return error.Malformed) != hdr_bytes.len) return error.Malformed;
    const parsed = std.json.parseFromSlice(std.json.Value, gpa, hdr_bytes, .{ .duplicate_field_behavior = .@"error" }) catch |e| return switch (e) {
        error.OutOfMemory => error.OutOfMemory,
        else => error.Malformed,
    };
    errdefer parsed.deinit();
    if (parsed.value != .object) return error.Malformed;
    return .{
        .parsed = parsed,
        .obj = parsed.value.object,
        .raw_hdr = hdr_bytes,
        .gpa = gpa,
        .data_start = 8 + hdr_bytes.len,
        .data_len = st.size - 8 - hn,
        .file_size = st.size,
    };
}

/// Opens `sub_path` inside `dir` once (rejecting path traversal and non-regular files),
/// parses its safetensors header JSON (rejecting duplicate keys), and keeps the open file
/// handle paired with the parsed header so subsequent payload reads have no TOCTOU window.
pub fn openSafetensorsHeaderFile(
    gpa: std.mem.Allocator,
    io: std.Io,
    dir: std.Io.Dir,
    sub_path: []const u8,
    max_hdr_bytes: u64,
) error{ Missing, Malformed, OutOfMemory }!OpenedSafetensors {
    if (!isSafeSubPath(sub_path)) return error.Missing;
    const f = dir.openFile(io, sub_path, .{}) catch return error.Missing;
    errdefer f.close(io);
    const hdr = try readSafetensorsHeaderFromOpenFile(gpa, io, f, max_hdr_bytes);
    return .{ .file = f, .hdr = hdr };
}

/// Reads and parses a safetensors header JSON object from a file without reading the tensor body.
/// Keeps `raw_hdr` alive so callers can inspect or SHA-256 the exact header bytes.
pub fn readSafetensorsHeaderFile(
    gpa: std.mem.Allocator,
    io: std.Io,
    dir: std.Io.Dir,
    sub_path: []const u8,
    max_hdr_bytes: u64,
) error{ Missing, Malformed, OutOfMemory }!SafetensorsHeader {
    if (!isSafeSubPath(sub_path)) return error.Missing;
    const f = dir.openFile(io, sub_path, .{}) catch return error.Missing;
    defer f.close(io);
    return readSafetensorsHeaderFromOpenFile(gpa, io, f, max_hdr_bytes);
}

/// Caches opened safetensors files + parsed headers by relative filename inside one `dir`
/// so multi-anchor fingerprints parse each shard header at most once without reopening.
pub const ShardHeaderCache = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    dir: std.Io.Dir,
    max_hdr_bytes: u64,
    map: std.StringHashMap(OpenedSafetensors),

    pub fn init(gpa: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, max_hdr_bytes: u64) ShardHeaderCache {
        return .{
            .gpa = gpa,
            .io = io,
            .dir = dir,
            .max_hdr_bytes = max_hdr_bytes,
            .map = std.StringHashMap(OpenedSafetensors).init(gpa),
        };
    }

    pub fn deinit(self: *ShardHeaderCache) void {
        var it = self.map.iterator();
        while (it.next()) |kv| {
            kv.value_ptr.deinit(self.io);
            self.gpa.free(kv.key_ptr.*);
        }
        self.map.deinit();
    }

    pub fn get(self: *ShardHeaderCache, fname: []const u8) error{ Missing, Malformed, OutOfMemory }!*const OpenedSafetensors {
        if (self.map.getPtr(fname)) |ptr| return ptr;
        try self.map.ensureUnusedCapacity(1);
        var opened = try openSafetensorsHeaderFile(self.gpa, self.io, self.dir, fname, self.max_hdr_bytes);
        errdefer opened.deinit(self.io);
        const k_owned = try self.gpa.dupe(u8, fname);
        self.map.putAssumeCapacity(k_owned, opened);
        return self.map.getPtr(k_owned).?;
    }
};

pub const TensorHeader = struct {
    dtype: []const u8,
    shape: [4]usize = @splat(0),
    ndim: usize = 0,
    start: usize,
    end: usize,
};

pub fn safetensorsElemBytes(dtype: []const u8) ?usize {
    if (std.mem.eql(u8, dtype, "F32") or std.mem.eql(u8, dtype, "I32") or std.mem.eql(u8, dtype, "U32")) return 4;
    if (std.mem.eql(u8, dtype, "BF16") or std.mem.eql(u8, dtype, "F16") or std.mem.eql(u8, dtype, "U16") or std.mem.eql(u8, dtype, "I16")) return 2;
    if (std.mem.eql(u8, dtype, "U8") or std.mem.eql(u8, dtype, "I8")) return 1;
    if (std.mem.eql(u8, dtype, "I64") or std.mem.eql(u8, dtype, "U64") or std.mem.eql(u8, dtype, "F64")) return 8;
    return null;
}

/// Parses and bounds-checks one safetensors tensor header entry against `data_len`.
pub fn parseTensorHeader(val: std.json.Value, data_len: u64) error{ HeaderMalformed, Shape }!TensorHeader {
    if (val != .object) return error.HeaderMalformed;
    const o = val.object;
    const dt_v = o.get("dtype") orelse return error.HeaderMalformed;
    if (dt_v != .string) return error.HeaderMalformed;
    const sh_v = o.get("shape") orelse return error.HeaderMalformed;
    if (sh_v != .array or sh_v.array.items.len == 0 or sh_v.array.items.len > 4) return error.Shape;
    var shape: [4]usize = @splat(0);
    var elems: usize = 1;
    for (sh_v.array.items, 0..) |dim_v, i| {
        if (dim_v != .integer or dim_v.integer <= 0) return error.Shape;
        const dim = std.math.cast(usize, dim_v.integer) orelse return error.Shape;
        shape[i] = dim;
        elems = std.math.mul(usize, elems, dim) catch return error.Shape;
    }
    const off_v = o.get("data_offsets") orelse return error.HeaderMalformed;
    if (off_v != .array or off_v.array.items.len != 2) return error.HeaderMalformed;
    if (off_v.array.items[0] != .integer or off_v.array.items[1] != .integer) return error.HeaderMalformed;
    if (off_v.array.items[0].integer < 0 or off_v.array.items[1].integer < 0) return error.HeaderMalformed;
    const start_u64 = std.math.cast(u64, off_v.array.items[0].integer) orelse return error.HeaderMalformed;
    const end_u64 = std.math.cast(u64, off_v.array.items[1].integer) orelse return error.HeaderMalformed;
    if (start_u64 > end_u64 or end_u64 > data_len) return error.HeaderMalformed;
    const elem_bytes = safetensorsElemBytes(dt_v.string) orelse return error.Shape;
    const expected_bytes = std.math.mul(usize, elems, elem_bytes) catch return error.Shape;
    const span = std.math.cast(usize, end_u64 - start_u64) orelse return error.HeaderMalformed;
    if (span != expected_bytes) return error.Shape;
    return .{
        .dtype = dt_v.string,
        .shape = shape,
        .ndim = sh_v.array.items.len,
        .start = std.math.cast(usize, start_u64) orelse return error.HeaderMalformed,
        .end = std.math.cast(usize, end_u64) orelse return error.HeaderMalformed,
    };
}

/// Reads a 2D F32 tensor from `data`, validating dtype, exact `[exp0, exp1]` shape, and finiteness.
pub fn readF32Tensor2D(
    gpa: std.mem.Allocator,
    hdr: TensorHeader,
    data: []const u8,
    exp0: usize,
    exp1: usize,
) error{ Shape, NonFinite, OutOfMemory }![]f32 {
    if (!std.mem.eql(u8, hdr.dtype, "F32")) return error.Shape;
    if (hdr.ndim != 2 or hdr.shape[0] != exp0 or hdr.shape[1] != exp1) return error.Shape;
    if (hdr.start > hdr.end or hdr.end > data.len) return error.Shape;
    const n = std.math.mul(usize, exp0, exp1) catch return error.Shape;
    const want_bytes = std.math.mul(usize, n, @sizeOf(f32)) catch return error.Shape;
    const bytes = data[hdr.start..hdr.end];
    if (bytes.len != want_bytes) return error.Shape;
    const out = try gpa.alloc(f32, n);
    errdefer gpa.free(out);
    for (out, 0..) |*dst, i| {
        const f: f32 = @bitCast(std.mem.readInt(u32, bytes[i * 4 ..][0..4], .little));
        if (!std.math.isFinite(f)) return error.NonFinite;
        dst.* = f;
    }
    return out;
}

/// Reads a 2D 16-bit word tensor (BF16/F16) from `data`, validating dtype tag, shape, and finiteness.
pub fn readWordTensor2D(
    gpa: std.mem.Allocator,
    hdr: TensorHeader,
    data: []const u8,
    dtype_tag: []const u8,
    comptime isFiniteWord: fn (u16) bool,
    exp0: usize,
    exp1: usize,
) error{ Shape, NonFinite, OutOfMemory }![]u16 {
    if (!std.mem.eql(u8, hdr.dtype, dtype_tag)) return error.Shape;
    if (hdr.ndim != 2 or hdr.shape[0] != exp0 or hdr.shape[1] != exp1) return error.Shape;
    if (hdr.start > hdr.end or hdr.end > data.len) return error.Shape;
    const n = std.math.mul(usize, exp0, exp1) catch return error.Shape;
    const want_bytes = std.math.mul(usize, n, @sizeOf(u16)) catch return error.Shape;
    const bytes = data[hdr.start..hdr.end];
    if (bytes.len != want_bytes) return error.Shape;
    const out = try gpa.alloc(u16, n);
    errdefer gpa.free(out);
    for (out, 0..) |*dst, i| {
        const bits = std.mem.readInt(u16, bytes[i * 2 ..][0..2], .little);
        if (!isFiniteWord(bits)) return error.NonFinite;
        dst.* = bits;
    }
    return out;
}

/// Header-only sum of F32 resident bytes (`elems * 4`) across all non-metadata tensors in `sub_path`.
pub fn sumSafetensorsF32ResidentBytes(
    gpa: std.mem.Allocator,
    io: std.Io,
    dir: std.Io.Dir,
    sub_path: []const u8,
    max_hdr_bytes: u64,
) error{ Missing, Malformed, OutOfMemory }!u64 {
    var hdr = try readSafetensorsHeaderFile(gpa, io, dir, sub_path, max_hdr_bytes);
    defer hdr.deinit();
    var total: u64 = 0;
    var it = hdr.object().iterator();
    while (it.next()) |kv| {
        if (std.mem.eql(u8, kv.key_ptr.*, "__metadata__")) continue;
        if (kv.value_ptr.* != .object) return error.Malformed;
        const shape_val = kv.value_ptr.object.get("shape") orelse return error.Malformed;
        if (shape_val != .array) return error.Malformed;
        var elems: u64 = 1;
        for (shape_val.array.items) |dim| {
            if (dim != .integer or dim.integer < 0) return error.Malformed;
            elems *|= @intCast(dim.integer);
        }
        total +|= elems *| @sizeOf(f32);
    }
    return total;
}

/// Appends an owned copy of `name` to `shards` if not already tracked in `seen`.
pub fn addUniqueShard(
    gpa: std.mem.Allocator,
    shards: *std.ArrayList([]u8),
    seen: *std.StringHashMap(void),
    name: []const u8,
) !void {
    if (seen.contains(name)) return;
    try seen.ensureUnusedCapacity(1);
    const owned = try gpa.dupe(u8, name);
    errdefer gpa.free(owned);
    try shards.append(gpa, owned);
    seen.putAssumeCapacity(owned, {});
}

/// Collects every `model*.safetensors` regular file (including symlinks to regular files) in `dir` into `shards`/`seen`.
pub fn collectModelShards(
    gpa: std.mem.Allocator,
    io: std.Io,
    dir: std.Io.Dir,
    shards: *std.ArrayList([]u8),
    seen: *std.StringHashMap(void),
) !void {
    var it = dir.iterate();
    while (try it.next(io)) |e| {
        if (e.kind != .file and e.kind != .sym_link) continue;
        if (!std.mem.startsWith(u8, e.name, "model") or !std.mem.endsWith(u8, e.name, ".safetensors")) continue;
        if (e.kind == .sym_link and !isRegularFile(io, dir, e.name)) continue;
        try addUniqueShard(gpa, shards, seen, e.name);
    }
}

/// Byte prefix length hashed per invariant anchor tensor in base-trunk fingerprinting.
/// Matches `loop_spec` weight probes so startup stays fast (`< 1-2 ms`).
pub const anchor_head_bytes: usize = 4096;

/// If `key` exists in `hdr`, validates its tensor header bounds, reads up to `anchor_head_bytes`
/// from its payload start in open file `f`, and feeds `(canon_name, dtype, shape, sample)` into `h`.
/// Strictly ignores `__metadata__`, `data_offsets`, and file size so metadata stamps (e.g.
/// `pack_revision`) and STQ bitwidth changes on other tensors never affect the digest.
/// Returns `false` when `key` is absent from `hdr`.
pub fn hashSafetensorsTensorHeadNamed(
    io: std.Io,
    f: std.Io.File,
    hdr: *const SafetensorsHeader,
    key: []const u8,
    canon_name: []const u8,
    h: *std.crypto.hash.sha2.Sha256,
) error{ Missing, Malformed }!bool {
    const val = hdr.object().get(key) orelse return false;
    const th = parseTensorHeader(val, hdr.data_len) catch return error.Malformed;
    const total_bytes = th.end - th.start;
    const sample_len = @min(total_bytes, anchor_head_bytes);
    var sample_buf: [anchor_head_bytes]u8 = undefined;
    if (sample_len > 0) {
        const pos = std.math.add(u64, @intCast(hdr.data_start), @intCast(th.start)) catch return error.Malformed;
        const end_pos = std.math.add(u64, pos, sample_len) catch return error.Malformed;
        if (end_pos > hdr.file_size) return error.Malformed;
        const got = f.readPositionalAll(io, sample_buf[0..sample_len], pos) catch return error.Missing;
        if (got != sample_len) return error.Malformed;
    }
    var len_buf: [8]u8 = undefined;
    std.mem.writeInt(u64, &len_buf, canon_name.len, .little);
    h.update(&len_buf);
    h.update(canon_name);
    std.mem.writeInt(u64, &len_buf, th.dtype.len, .little);
    h.update(&len_buf);
    h.update(th.dtype);
    std.mem.writeInt(u64, &len_buf, th.ndim, .little);
    h.update(&len_buf);
    for (0..th.ndim) |i| {
        std.mem.writeInt(u64, &len_buf, th.shape[i], .little);
        h.update(&len_buf);
    }
    std.mem.writeInt(u64, &len_buf, sample_len, .little);
    h.update(&len_buf);
    h.update(sample_buf[0..sample_len]);
    return true;
}

/// Probes `candidate_keys` in order inside `st`; hashes the first present key under `canon_name`.
/// Returns `false` when no candidate key exists, and propagates `error.Missing`/`error.Malformed`
/// if a present key fails header validation or payload reading.
pub fn hashFirstMatchingTensorHead(
    io: std.Io,
    st: *const OpenedSafetensors,
    candidate_keys: []const []const u8,
    canon_name: []const u8,
    h: *std.crypto.hash.sha2.Sha256,
) error{ Missing, Malformed }!bool {
    for (candidate_keys) |key| {
        if (try hashSafetensorsTensorHeadNamed(io, st.file, &st.hdr, key, canon_name, h)) return true;
    }
    return false;
}

/// Sorts shard filenames lexicographically and feeds each shard's `(name_len, name, file_size, hdr_len, hdr)`
/// into `h`.
pub fn hashSafetensorsShardHeaders(
    gpa: std.mem.Allocator,
    io: std.Io,
    dir: std.Io.Dir,
    shards: [][]u8,
    max_hdr_bytes: u64,
    h: *std.crypto.hash.sha2.Sha256,
) error{ Missing, OutOfMemory }!void {
    std.mem.sortUnstable([]u8, shards, {}, struct {
        fn lt(_: void, a: []u8, b: []u8) bool {
            return std.mem.lessThan(u8, a, b);
        }
    }.lt);
    var len_buf: [8]u8 = undefined;
    for (shards) |fname| {
        if (!isSafeSubPath(fname)) return error.Missing;
        const f = dir.openFile(io, fname, .{}) catch return error.Missing;
        defer f.close(io);
        const st = f.stat(io) catch return error.Missing;
        if (st.kind != .file or st.size < 8) return error.Missing;
        var hlen_b: [8]u8 = undefined;
        if ((f.readPositionalAll(io, &hlen_b, 0) catch return error.Missing) != 8) return error.Missing;
        const hlen = std.mem.readInt(u64, &hlen_b, .little);
        if (hlen == 0 or hlen > max_hdr_bytes or hlen > st.size - 8) return error.Missing;
        const hdr = try gpa.alloc(u8, @intCast(hlen));
        defer gpa.free(hdr);
        if ((f.readPositionalAll(io, hdr, 8) catch return error.Missing) != hdr.len) return error.Missing;

        std.mem.writeInt(u64, &len_buf, fname.len, .little);
        h.update(&len_buf);
        h.update(fname);
        std.mem.writeInt(u64, &len_buf, st.size, .little);
        h.update(&len_buf);
        std.mem.writeInt(u64, &len_buf, hlen, .little);
        h.update(&len_buf);
        h.update(hdr);
    }
}

// ── Tests ────────────────────────────────────────────────────────────────

const testing = std.testing;

test "loop_bundle: visit schedule maps prelude, repeated core, and coda bijectively" {
    try testing.expectEqual(@as(usize, 0), extraLayers(4, 8, 1));
    try testing.expectEqual(@as(usize, 4), extraLayers(4, 8, 2));
    try testing.expectEqual(@as(usize, 8), extraLayers(4, 8, 3));
    try testing.expectEqual(@as(usize, 18), visits(4, 8, 10, 3));

    const expected = [_]usize{ 0, 1, 2, 3, 4, 5, 6, 7, 4, 5, 6, 7, 4, 5, 6, 7, 8, 9 };
    for (expected, 0..) |want, v| {
        try testing.expectEqual(want, visitLayer(4, 8, 3, v));
    }
    try testing.expectEqual(@as(usize, 2), visitOf(4, 8, 3, 0, 2));
    try testing.expectEqual(@as(usize, 5), visitOf(4, 8, 3, 0, 5));
    try testing.expectEqual(@as(usize, 9), visitOf(4, 8, 3, 1, 5));
    try testing.expectEqual(@as(usize, 13), visitOf(4, 8, 3, 2, 5));
    try testing.expectEqual(@as(usize, 16), visitOf(4, 8, 3, 2, 8));
}

test "loop_bundle: commonRefusal validates --no-loop, unrequested, cd_omega, and exit_cos combinations" {
    try testing.expectEqual(SpecDecision{ .stop = null }, checkCommonRefusal(.{}, true));
    try testing.expectEqual(SpecDecision.active, checkCommonRefusal(.{ .enabled = true }, true));
    switch (checkCommonRefusal(.{ .no_loop = true, .depth = 2 }, false)) {
        .stop => |msg| try testing.expect(msg != null),
        .active => return error.TestUnexpectedResult,
    }
    switch (checkCommonRefusal(.{ .cd_omega = 0.2 }, false)) {
        .stop => |msg| try testing.expect(msg != null),
        .active => return error.TestUnexpectedResult,
    }
    switch (checkCommonRefusal(.{ .exit_cos_given = true }, true)) {
        .stop => |msg| try testing.expect(msg != null),
        .active => return error.TestUnexpectedResult,
    }
    try testing.expectEqual(SpecDecision{ .stop = null }, checkCommonRefusal(.{ .exit_cos_given = true }, false));
}

test "loop_bundle: safetensors header parsing, SHA-256 verification, and F32/word tensor readers" {
    const a = testing.allocator;
    const hdr_json = "{\"__metadata__\":{\"v\":\"1\"},\"w\":{\"dtype\":\"F32\",\"shape\":[2,2],\"data_offsets\":[0,16]}}";
    var payload = try a.alloc(u8, 8 + hdr_json.len + 16);
    defer a.free(payload);
    std.mem.writeInt(u64, payload[0..8], hdr_json.len, .little);
    @memcpy(payload[8 .. 8 + hdr_json.len], hdr_json);
    const vals = [_]f32{ 1.0, -2.5, 3.25, 0.0 };
    for (vals, 0..) |v, i| std.mem.writeInt(u32, payload[8 + hdr_json.len + i * 4 ..][0..4], @bitCast(v), .little);

    var sha: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(payload, &sha, .{});
    try testing.expect(verifySha256(payload, &sha));
    sha[0] ^= 0xff;
    try testing.expect(!verifySha256(payload, &sha));

    var st = try parseSafetensorsHeaderMemory(a, payload, 1 << 20);
    defer st.deinit();
    try testing.expectEqual(@as(usize, 1), st.tensorCount());
    const th = try parseTensorHeader(st.object().get("w").?, st.data_len);
    const got = try readF32Tensor2D(a, th, payload[st.data_start..], 2, 2);
    defer a.free(got);
    try testing.expectEqualSlices(f32, &vals, got);

    // Non-finite F32 rejected.
    std.mem.writeInt(u32, payload[8 + hdr_json.len ..][0..4], @bitCast(std.math.nan(f32)), .little);
    try expectError(error.NonFinite, readF32Tensor2D(a, th, payload[st.data_start..], 2, 2));
}

test "loop_bundle: resolveDirForSpec skips disk when unrequested and resolves baked manifest when present" {
    const a = testing.allocator;
    const io = testing.io;
    const noopValidate = struct {
        fn f(_: std.mem.Allocator, _: std.Io, _: []const u8) error{ LoopMissing, OutOfMemory }!void {}
    }.f;

    try testing.expectEqual(@as(?[]u8, null), try resolveDirForSpec(error{ LoopMissing, OutOfMemory }, a, io, "/nonexistent", .{}, "loop.json", noopValidate));

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, baked_subdir);
    try tmp.dir.writeFile(io, .{ .sub_path = baked_subdir ++ "/loop.json", .data = "{}" });
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_path = path_buf[0..try tmp.dir.realPath(io, &path_buf)];

    const got = (try resolveDirForSpec(error{ LoopMissing, OutOfMemory }, a, io, dir_path, .{ .enabled = true }, "loop.json", noopValidate)).?;
    defer a.free(got);
    try testing.expect(std.mem.endsWith(u8, got, "/loop"));
}

test "loop_bundle: rejects path traversal, non-regular files, and out-of-bounds tensor headers" {
    const a = testing.allocator;
    const io = testing.io;

    try testing.expect(isSafeSubPath("loop.json"));
    try testing.expect(isSafeSubPath("core/adapter.safetensors"));
    for ([_][]const u8{ "", "/", "/etc/passwd", "../secret", "a/../b", "./a", "a//b", "a/", "a\\b", "a\x00b" }) |bad| {
        try testing.expect(!isSafeSubPath(bad));
    }

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "sub");
    try tmp.dir.writeFile(io, .{ .sub_path = "outside.json", .data = "{}" });
    var sub_buf: [std.fs.max_path_bytes]u8 = undefined;
    var sub_dir = try tmp.dir.openDir(io, "sub", .{});
    defer sub_dir.close(io);
    const sub_path = sub_buf[0..try sub_dir.realPath(io, &sub_buf)];

    try expectError(error.Missing, readDirFile(a, io, sub_path, "../outside.json", 4096));
    try expectError(error.Missing, readSafetensorsHeaderFile(a, io, sub_dir, "../outside.json", 4096));

    // Directory entry named like a shard is rejected as non-regular file in hashSafetensorsShardHeaders.
    try tmp.dir.createDirPath(io, "sub/dir_shard");
    const bad_shard = try a.dupe(u8, "../outside.json");
    defer a.free(bad_shard);
    const dir_shard = try a.dupe(u8, "dir_shard");
    defer a.free(dir_shard);
    var bad_shards = [_][]u8{bad_shard};
    var dir_shards = [_][]u8{dir_shard};
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    try expectError(error.Missing, hashSafetensorsShardHeaders(a, io, sub_dir, &bad_shards, 4096, &h));
    try expectError(error.Missing, hashSafetensorsShardHeaders(a, io, sub_dir, &dir_shards, 4096, &h));

    // Out-of-bounds TensorHeader slices fail cleanly with error.Shape instead of panicking.
    const oob_f32: TensorHeader = .{ .dtype = "F32", .shape = .{ 2, 2, 0, 0 }, .ndim = 2, .start = 0, .end = 16 };
    try expectError(error.Shape, readF32Tensor2D(a, oob_f32, &.{ 0, 1, 2, 3 }, 2, 2));
    const rev_f32: TensorHeader = .{ .dtype = "F32", .shape = .{ 1, 1, 0, 0 }, .ndim = 2, .start = 8, .end = 4 };
    try expectError(error.Shape, readF32Tensor2D(a, rev_f32, &.{ 0, 0, 0, 0, 0, 0, 0, 0 }, 1, 1));
    const oob_u16: TensorHeader = .{ .dtype = "BF16", .shape = .{ 2, 2, 0, 0 }, .ndim = 2, .start = 0, .end = 8 };
    const alwaysFinite = struct {
        fn f(_: u16) bool {
            return true;
        }
    }.f;
    try expectError(error.Shape, readWordTensor2D(a, oob_u16, &.{ 0, 1 }, "BF16", alwaysFinite, 2, 2));
}

test "loop_bundle: metaF32 rejects f64 values that overflow f32 to infinity" {
    const a = testing.allocator;
    const parsed = try std.json.parseFromSlice(
        std.json.Value,
        a,
        \\{"ok":"0.5","pos_ovf":"1e40","neg_ovf":"-1e39","nan":"nan","inf":"inf"}
    ,
        .{},
    );
    defer parsed.deinit();
    const obj = parsed.value.object;
    try testing.expectEqual(@as(?f32, 0.5), metaF32(obj, "ok"));
    try testing.expectEqual(@as(?f32, null), metaF32(obj, "pos_ovf"));
    try testing.expectEqual(@as(?f32, null), metaF32(obj, "neg_ovf"));
    try testing.expectEqual(@as(?f32, null), metaF32(obj, "nan"));
    try testing.expectEqual(@as(?f32, null), metaF32(obj, "inf"));
}

test "loop_bundle: openSafetensorsHeaderFile, ShardHeaderCache, and hashSafetensorsTensorHeadNamed validate bounds, truncation, and OOM" {
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    const makeSt = struct {
        fn build(alloc: std.mem.Allocator, hdr_json: []const u8, payload: []const u8) ![]u8 {
            const out = try alloc.alloc(u8, 8 + hdr_json.len + payload.len);
            std.mem.writeInt(u64, out[0..8], hdr_json.len, .little);
            @memcpy(out[8 .. 8 + hdr_json.len], hdr_json);
            @memcpy(out[8 + hdr_json.len ..], payload);
            return out;
        }
    }.build;

    // 1. Tensor larger than anchor_head_bytes (4096): mutation at byte 4095 changes digest, byte 4096 does not.
    const big_len = anchor_head_bytes + 64;
    const body_a = try a.alloc(u8, big_len);
    defer a.free(body_a);
    @memset(body_a, 0x33);
    const hdr_big = try std.fmt.allocPrint(
        a,
        "{{\"__metadata__\":{{\"k\":\"4\"}},\"layers.0.anchor\":{{\"dtype\":\"U8\",\"shape\":[{d}],\"data_offsets\":[0,{d}]}}}}",
        .{ big_len, big_len },
    );
    defer a.free(hdr_big);
    const st_a = try makeSt(a, hdr_big, body_a);
    defer a.free(st_a);
    try tmp.dir.writeFile(io, .{ .sub_path = "a.safetensors", .data = st_a });

    const body_tail_mut = try a.dupe(u8, body_a);
    defer a.free(body_tail_mut);
    body_tail_mut[anchor_head_bytes] = 0x99; // past 4096 head
    const hdr_big_b = try std.fmt.allocPrint(
        a,
        "{{\"__metadata__\":{{\"k\":\"6\",\"pack_revision\":\"2.0\"}},\"model.layers.0.anchor\":{{\"dtype\":\"U8\",\"shape\":[{d}],\"data_offsets\":[0,{d}]}}}}",
        .{ big_len, big_len },
    );
    defer a.free(hdr_big_b);
    const st_b = try makeSt(a, hdr_big_b, body_tail_mut);
    defer a.free(st_b);
    try tmp.dir.writeFile(io, .{ .sub_path = "b.safetensors", .data = st_b });

    const body_head_mut = try a.dupe(u8, body_a);
    defer a.free(body_head_mut);
    body_head_mut[anchor_head_bytes - 1] = 0x77; // last byte inside 4096 head
    const st_c = try makeSt(a, hdr_big, body_head_mut);
    defer a.free(st_c);
    try tmp.dir.writeFile(io, .{ .sub_path = "c.safetensors", .data = st_c });

    const hashOne = struct {
        fn run(alloc: std.mem.Allocator, io_: std.Io, dir: std.Io.Dir, fname: []const u8, keys: []const []const u8) ![32]u8 {
            var opened = try openSafetensorsHeaderFile(alloc, io_, dir, fname, 1 << 20);
            defer opened.deinit(io_);
            var h = std.crypto.hash.sha2.Sha256.init(.{});
            const hit = try hashFirstMatchingTensorHead(io_, &opened, keys, "layers.0.anchor", &h);
            try testing.expect(hit);
            var out: [32]u8 = undefined;
            h.final(&out);
            return out;
        }
    }.run;

    const keys = [_][]const u8{ "layers.0.anchor", "model.layers.0.anchor" };
    const da = try hashOne(a, io, tmp.dir, "a.safetensors", &keys);
    const db = try hashOne(a, io, tmp.dir, "b.safetensors", &keys);
    const dc = try hashOne(a, io, tmp.dir, "c.safetensors", &keys);
    try testing.expectEqualSlices(u8, &da, &db);
    try testing.expect(!std.mem.eql(u8, &da, &dc));

    // Absent key returns false without error.
    {
        var opened = try openSafetensorsHeaderFile(a, io, tmp.dir, "a.safetensors", 1 << 20);
        defer opened.deinit(io);
        var h = std.crypto.hash.sha2.Sha256.init(.{});
        try testing.expect(!(try hashSafetensorsTensorHeadNamed(io, opened.file, &opened.hdr, "missing.key", "missing.key", &h)));
    }

    // 2. Rejects malformed headers, reversed/oob offsets, truncated payload, duplicate keys, non-regular files, and traversal.
    const bad_cases = [_][]const u8{
        "{\"w\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[8,0]}}", // lo > hi
        "{\"w\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,16]}}", // span != shape*dtype
        "{\"w\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[0,16]}}", // hi > data_len (payload is 8 B)
        "{\"w\":{\"dtype\":\"F32\",\"shape\":[0],\"data_offsets\":[0,0]}}", // zero dim
        "{\"w\":{\"dtype\":\"NOPE\",\"shape\":[2],\"data_offsets\":[0,8]}}", // unknown dtype
    };
    for (bad_cases, 0..) |bad_hdr, idx| {
        var nb: [32]u8 = undefined;
        const fname = try std.fmt.bufPrint(&nb, "bad_{d}.safetensors", .{idx});
        const raw = try makeSt(a, bad_hdr, &.{ 1, 2, 3, 4, 5, 6, 7, 8 });
        defer a.free(raw);
        try tmp.dir.writeFile(io, .{ .sub_path = fname, .data = raw });
        var opened = try openSafetensorsHeaderFile(a, io, tmp.dir, fname, 1 << 20);
        defer opened.deinit(io);
        var h = std.crypto.hash.sha2.Sha256.init(.{});
        try expectError(error.Malformed, hashSafetensorsTensorHeadNamed(io, opened.file, &opened.hdr, "w", "w", &h));
    }

    // Duplicate JSON keys rejected at open.
    const dup_st = try makeSt(a, "{\"w\":{\"dtype\":\"U8\",\"shape\":[4],\"data_offsets\":[0,4]},\"w\":{\"dtype\":\"U8\",\"shape\":[4],\"data_offsets\":[0,4]}}", &.{ 1, 2, 3, 4 });
    defer a.free(dup_st);
    try tmp.dir.writeFile(io, .{ .sub_path = "dup.safetensors", .data = dup_st });
    try expectError(error.Malformed, openSafetensorsHeaderFile(a, io, tmp.dir, "dup.safetensors", 1 << 20));

    // Directory / traversal rejected.
    try tmp.dir.createDirPath(io, "dir_as_file");
    try testing.expect(!isRegularFile(io, tmp.dir, "dir_as_file"));
    try testing.expect(!isRegularFile(io, tmp.dir, "../escape"));
    try expectError(error.Malformed, openSafetensorsHeaderFile(a, io, tmp.dir, "dir_as_file", 1 << 20));
    try expectError(error.Missing, openSafetensorsHeaderFile(a, io, tmp.dir, "../escape", 1 << 20));

    // 3. ShardHeaderCache reuses entries and releases every fd/header on every OOM path.
    try testing.checkAllAllocationFailures(a, struct {
        fn run(gpa: std.mem.Allocator, io_: std.Io, dir: std.Io.Dir) !void {
            var cache = ShardHeaderCache.init(gpa, io_, dir, 1 << 20);
            defer cache.deinit();
            const p1 = try cache.get("a.safetensors");
            const p2 = try cache.get("a.safetensors");
            try testing.expectEqual(p1, p2);
            _ = try cache.get("b.safetensors");
        }
    }.run, .{ io, tmp.dir });
}

test "loop_bundle: collectModelShards includes symlinked regular shards and skips broken or directory symlinks" {
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    // Mimic Hugging Face hub-cache layout: blobs/<hash> referenced by symlinks inside snapshots/rev/.
    try tmp.dir.createDirPath(io, "blobs");
    try tmp.dir.createDirPath(io, "snapshots/rev");
    try tmp.dir.createDirPath(io, "blobs/some_dir");
    try tmp.dir.writeFile(io, .{ .sub_path = "blobs/shard_blob", .data = "stub" });
    try tmp.dir.writeFile(io, .{ .sub_path = "snapshots/rev/model-regular.safetensors", .data = "stub" });

    var snap_dir = try tmp.dir.openDir(io, "snapshots/rev", .{ .iterate = true });
    defer snap_dir.close(io);
    try snap_dir.symLink(io, "../../blobs/shard_blob", "model-00001-of-00002.safetensors", .{});
    try snap_dir.symLink(io, "../../blobs/shard_blob", "other.safetensors", .{});
    try snap_dir.symLink(io, "../../blobs/missing_blob", "model-broken.safetensors", .{});
    try snap_dir.symLink(io, "../../blobs/some_dir", "model-dir.safetensors", .{});

    var shards: std.ArrayList([]u8) = .empty;
    defer {
        for (shards.items) |s| a.free(s);
        shards.deinit(a);
    }
    var seen = std.StringHashMap(void).init(a);
    defer seen.deinit();

    try collectModelShards(a, io, snap_dir, &shards, &seen);
    try testing.expectEqual(@as(usize, 2), shards.items.len);
    try testing.expect(seen.contains("model-00001-of-00002.safetensors"));
    try testing.expect(seen.contains("model-regular.safetensors"));
    try testing.expect(!seen.contains("other.safetensors"));
    try testing.expect(!seen.contains("model-broken.safetensors"));
    try testing.expect(!seen.contains("model-dir.safetensors"));
}
