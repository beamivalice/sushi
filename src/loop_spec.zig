//! Architecture-neutral looped-decoder launch options (`LoopSpec`), baked `<model-dir>/loop/` discovery,
//! and LoopCD-Hidden reference helpers. Pure MLX-free leaf module with zero global mutable state.
const std = @import("std");
const flag_value = @import("flag_value.zig");

/// Maximum recurrent pass count supported by any looped-decoder export.
pub const max_depth: u32 = 8;
/// Maximum LoopCD-Hidden extrapolation weight (`--loopcd-omega`).
pub const max_cd_omega: f32 = 4.0;
/// Subdirectory inside a model pack that holds a baked looped-decoder adapter.
pub const baked_subdir = "loop";
/// Recognized manifest filenames inside a loop adapter directory (checked in order).
pub const baked_manifests = [_][]const u8{ "loop.json", "loop_adapter_mlx.json" };

/// LoopCD-Hidden reference pass (`--loopcd-ref first|prev`).
pub const CdRef = enum { first, prev };

/// Parsed launch-time loop configuration. Default-initialized means loop is OFF (0 B allocated,
/// nothing probed or mapped). Carried explicitly by value rather than in global mutable state.
pub const LoopSpec = struct {
    enabled: bool = false,
    dir: ?[]const u8 = null,
    depth: ?u32 = null,
    cd_omega: f32 = 0,
    cd_omega_given: bool = false,
    cd_ref: CdRef = .prev,
    cd_ref_given: bool = false,
    loop_flag_given: bool = false,
    no_loop: bool = false,

    /// True iff the launch asked to engage looped execution (`--loop [<dir>]` or `--loop-depth >= 2`),
    /// and neither `--no-loop` nor `--loop off` disabled it. Default `LoopSpec{}` is strictly false.
    pub fn isRequested(self: LoopSpec) bool {
        if (self.no_loop) return false;
        if (self.enabled or self.dir != null) return true;
        if (self.depth) |d| return d >= 2;
        return false;
    }

    /// True iff any `--loop*`, `--no-loop`, or `--loopcd-*` flag was supplied on the command line.
    pub fn anyFlagGiven(self: LoopSpec) bool {
        return self.enabled or self.dir != null or self.loop_flag_given or self.depth != null or self.cd_omega != 0 or self.cd_omega_given or self.cd_ref_given or self.no_loop;
    }

    /// First loop flag name set on `self`, for arch-refusal diagnostics; null when no loop flag was given.
    pub fn firstFlagName(self: LoopSpec) ?[]const u8 {
        if (self.enabled or self.dir != null or self.loop_flag_given) return "--loop";
        if (self.no_loop) return "--no-loop";
        if (self.depth != null) return "--loop-depth";
        if (self.cd_omega != 0 or self.cd_omega_given) return "--loopcd-omega";
        if (self.cd_ref_given) return "--loopcd-ref";
        return null;
    }

    /// Effective pass count for an active export with `trained_passes` passes (`is_control` runs at 1 unless overridden).
    pub fn effectiveDepth(self: LoopSpec, trained_passes: u32, is_control: bool) u32 {
        if (self.depth) |d| return d;
        if (is_control) return 1;
        return trained_passes;
    }
};

pub const Parsed = union(enum) {
    applied,
    refused: struct { name: []const u8, expected: []const u8, got: []const u8 },
};

pub const Error = error{
    LoopManifestMissing,
    OutOfMemory,
};

/// Parses `--loop-depth` (`1..max_depth`).
pub fn parseDepth(value: []const u8) ?u32 {
    const n = std.fmt.parseInt(u32, value, 10) catch return null;
    if (n < 1 or n > max_depth) return null;
    return n;
}

/// Parses `--loopcd-omega` (`0..max_cd_omega`, parsed as f64 and rounded once to f32).
pub fn parseCdOmega(value: []const u8) ?f32 {
    const x = std.fmt.parseFloat(f64, value) catch return null;
    if (!std.math.isFinite(x) or x < 0 or x > max_cd_omega) return null;
    return @floatCast(x);
}

/// Parses `--loopcd-ref` (`first` or `prev`).
pub fn parseCdRef(value: []const u8) ?CdRef {
    return std.meta.stringToEnum(CdRef, value);
}

/// Parses one loop launch flag at `args[i.*]` into `spec` and advances `i.*` past any consumed value.
/// Returns `null` when `args[i.*]` is not a loop flag (or a value-taking flag has no value following it,
/// so the caller reports it as unrecognized). Never mutates global state or exits the process.
pub fn parseOption(spec: *LoopSpec, args: []const []const u8, i: *usize) ?Parsed {
    const arg = args[i.*];
    if (std.mem.eql(u8, arg, "--loop")) {
        spec.loop_flag_given = true;
        // Optional value: never consume a following short (`-p`, `-h`) or long (`--...`) flag.
        if (i.* + 1 < args.len and !std.mem.startsWith(u8, args[i.* + 1], "-")) {
            i.* += 1;
            const val = args[i.*];
            if (val.len == 0) {
                return .{ .refused = .{
                    .name = "--loop",
                    .expected = "expected a loop adapter directory or 'off'",
                    .got = val,
                } };
            }
            if (std.mem.eql(u8, val, "off")) {
                spec.enabled = false;
                spec.dir = null;
                spec.no_loop = true;
            } else {
                spec.enabled = true;
                spec.dir = val;
                spec.no_loop = false;
            }
        } else {
            // Bare `--loop` requests the model's baked `<model-dir>/loop/` adapter.
            spec.enabled = true;
            spec.dir = null;
            spec.no_loop = false;
        }
        return .applied;
    }
    if (std.mem.eql(u8, arg, "--no-loop")) {
        spec.enabled = false;
        spec.dir = null;
        spec.no_loop = true;
        return .applied;
    }
    if (std.mem.eql(u8, arg, "--loop-depth")) {
        if (!flag_value.follows(args, i.*)) return null;
        i.* += 1;
        const val = args[i.*];
        spec.depth = parseDepth(val) orelse return .{ .refused = .{
            .name = "--loop-depth",
            .expected = "expected a pass count in 1.." ++ std.fmt.comptimePrint("{d}", .{max_depth}),
            .got = val,
        } };
        return .applied;
    }
    if (std.mem.eql(u8, arg, "--loopcd-omega")) {
        if (!flag_value.follows(args, i.*)) return null;
        i.* += 1;
        const val = args[i.*];
        spec.cd_omega = parseCdOmega(val) orelse return .{ .refused = .{
            .name = "--loopcd-omega",
            .expected = "expected a LoopCD weight in 0.." ++ std.fmt.comptimePrint("{d}", .{@as(u32, @intFromFloat(max_cd_omega))}),
            .got = val,
        } };
        spec.cd_omega_given = true;
        return .applied;
    }
    if (std.mem.eql(u8, arg, "--loopcd-ref")) {
        if (!flag_value.follows(args, i.*)) return null;
        i.* += 1;
        const val = args[i.*];
        spec.cd_ref = parseCdRef(val) orelse return .{ .refused = .{
            .name = "--loopcd-ref",
            .expected = "expected first or prev",
            .got = val,
        } };
        spec.cd_ref_given = true;
        return .applied;
    }
    return null;
}

fn dirHasReadableFile(io: std.Io, dir: std.Io.Dir, name: []const u8) bool {
    const f = dir.openFile(io, name, .{}) catch return false;
    defer f.close(io);
    const st = f.stat(io) catch return false;
    return st.kind == .file;
}

/// Returns the manifest filename (`loop.json` or `loop_adapter_mlx.json`) found in `dir_path`, or null.
pub fn findManifest(io: std.Io, dir_path: []const u8) ?[]const u8 {
    if (dir_path.len == 0) return null;
    var dir = std.Io.Dir.cwd().openDir(io, dir_path, .{}) catch return null;
    defer dir.close(io);
    for (baked_manifests) |name| {
        if (dirHasReadableFile(io, dir, name)) return name;
    }
    return null;
}

/// True iff `<model_dir>/loop/` contains a recognized baked loop manifest (`loop.json` or `loop_adapter_mlx.json`).
/// Zero heap allocations.
pub fn hasBakedAdapter(io: std.Io, model_dir: []const u8) bool {
    if (model_dir.len == 0) return false;
    var root = std.Io.Dir.cwd().openDir(io, model_dir, .{}) catch return false;
    defer root.close(io);
    var sub = root.openDir(io, baked_subdir, .{}) catch return false;
    defer sub.close(io);
    for (baked_manifests) |name| {
        if (dirHasReadableFile(io, sub, name)) return true;
    }
    return false;
}

/// Resolves the loop adapter directory to load:
/// - If `explicit_dir` is set: verifies it holds a recognized manifest (`loop.json` or `loop_adapter_mlx.json`)
///   and returns an owned copy of `explicit_dir`, else `error.LoopManifestMissing`.
/// - Else: checks `<model_dir>/loop/` and returns an owned path if a baked manifest exists, else `null`.
pub fn resolveDir(
    allocator: std.mem.Allocator,
    io: std.Io,
    model_dir: []const u8,
    explicit_dir: ?[]const u8,
) Error!?[]u8 {
    if (explicit_dir) |d| {
        if (findManifest(io, d) == null) return error.LoopManifestMissing;
        return try allocator.dupe(u8, d);
    }
    if (!hasBakedAdapter(io, model_dir)) return null;
    return try std.fs.path.join(allocator, &.{ model_dir, baked_subdir });
}

/// Resolves the loop directory for `spec`, enforcing the default-off invariant: when `!spec.isRequested()`,
/// returns `null` immediately with zero allocations and zero filesystem probes.
pub fn resolveDirForSpec(
    allocator: std.mem.Allocator,
    io: std.Io,
    model_dir: []const u8,
    spec: LoopSpec,
) Error!?[]u8 {
    if (!spec.isRequested()) return null;
    return resolveDir(allocator, io, model_dir, spec.dir);
}

/// The pass (from 0) whose output LoopCD extrapolates from at `depth_t` passes; null when off (`omega == 0` or `depth_t < 2`).
pub fn cdRefPass(omega: f32, ref: CdRef, depth_t: usize) ?usize {
    if (omega == 0 or depth_t < 2) return null;
    return switch (ref) {
        .first => 0,
        .prev => depth_t - 2,
    };
}

/// Whether a forward's rows take LoopCD: a request's when it runs in thinking mode; a forward no request carries
/// (e.g. offline KLD or warm) always.
pub fn cdApplies(thinking: bool, carries_request: bool) bool {
    return thinking or !carries_request;
}

/// Reference LoopCD-Hidden over one `(row, stream)` vector in f64:
/// `h = final + omega * (final - ref)`, scaled by `rms(final) / rms(h)` where `rms(x) = sqrt(mean(x*x) + 1e-6)`.
pub fn cdReference(out: []f32, final: []const f32, ref: []const f32, omega: f32) void {
    const n: f64 = @floatFromInt(final.len);
    var sf: f64 = 0;
    var sh: f64 = 0;
    for (final, ref) |f, r| {
        const h = @as(f64, f) + @as(f64, omega) * (@as(f64, f) - @as(f64, r));
        sf += @as(f64, f) * f;
        sh += h * h;
    }
    const scale = @sqrt(sf / n + 1e-6) / @sqrt(sh / n + 1e-6);
    for (out, final, ref) |*o, f, r| o.* = @floatCast((@as(f64, f) + @as(f64, omega) * (@as(f64, f) - @as(f64, r))) * scale);
}

// ── tests ────────────────────────────────────────────────────────────────

const testing = std.testing;

test "loop spec: default is off with zero flags, bare --loop and --loop-depth >= 2 request loop, --no-loop and --loop off suppress it" {
    const def: LoopSpec = .{};
    try testing.expect(!def.isRequested());
    try testing.expect(!def.anyFlagGiven());
    try testing.expect(def.firstFlagName() == null);

    var spec: LoopSpec = .{};
    var i: usize = 0;
    try testing.expectEqual(Parsed.applied, parseOption(&spec, &.{ "--loop", "--port", "12345" }, &i).?);
    try testing.expectEqual(@as(usize, 0), i);
    try testing.expect(spec.enabled and spec.dir == null and !spec.no_loop and spec.isRequested() and spec.anyFlagGiven());
    try testing.expectEqualStrings("--loop", spec.firstFlagName().?);

    spec = .{};
    i = 0;
    try testing.expectEqual(Parsed.applied, parseOption(&spec, &.{ "--loop", "/tmp/my-loop" }, &i).?);
    try testing.expectEqual(@as(usize, 1), i);
    try testing.expect(spec.enabled and spec.isRequested());
    try testing.expectEqualStrings("/tmp/my-loop", spec.dir.?);

    spec = .{};
    i = 0;
    try testing.expectEqual(Parsed.applied, parseOption(&spec, &.{ "--loop", "off" }, &i).?);
    try testing.expectEqual(@as(usize, 1), i);
    try testing.expect(!spec.enabled and spec.dir == null and spec.no_loop and !spec.isRequested() and spec.anyFlagGiven());
    try testing.expectEqualStrings("--loop", spec.firstFlagName().?);

    // Bare `--loop` never swallows short flags (`-p`, `-h`).
    for ([_][]const []const u8{
        &.{ "--loop", "-p", "hi" },
        &.{ "--loop", "-h" },
    }) |argv| {
        spec = .{};
        i = 0;
        try testing.expectEqual(Parsed.applied, parseOption(&spec, argv, &i).?);
        try testing.expectEqual(@as(usize, 0), i);
        try testing.expect(spec.enabled and spec.dir == null and spec.isRequested());
    }

    spec = .{};
    i = 0;
    try testing.expectEqual(Parsed.applied, parseOption(&spec, &.{ "--loop-depth", "3" }, &i).?);
    try testing.expectEqual(@as(usize, 1), i);
    try testing.expectEqual(@as(?u32, 3), spec.depth);
    try testing.expect(spec.isRequested() and spec.anyFlagGiven());
    try testing.expectEqualStrings("--loop-depth", spec.firstFlagName().?);

    // `--no-loop` after `--loop-depth 3` clears request status while preserving depth for contradiction refusal.
    i = 0;
    try testing.expectEqual(Parsed.applied, parseOption(&spec, &.{"--no-loop"}, &i).?);
    try testing.expect(!spec.isRequested() and spec.no_loop and spec.depth == 3);
    try testing.expectEqualStrings("--no-loop", spec.firstFlagName().?);

    // `--loop-depth 1` alone does not request looping, but still counts as a loop flag for non-loop arch refusal.
    spec = .{};
    i = 0;
    try testing.expectEqual(Parsed.applied, parseOption(&spec, &.{ "--loop-depth", "1" }, &i).?);
    try testing.expect(!spec.isRequested() and spec.anyFlagGiven());
}

test "loop spec: depth, omega, and ref flags parse valid bounds and refuse invalid values" {
    var spec: LoopSpec = .{};
    var i: usize = 0;
    for ([_][]const u8{ "0", "9", "-1", "abc", "" }) |bad| {
        i = 0;
        const r = parseOption(&spec, &.{ "--loop-depth", bad }, &i).?.refused;
        try testing.expectEqualStrings("--loop-depth", r.name);
        try testing.expectEqualStrings(bad, r.got);
    }
    i = 0;
    try testing.expect(parseOption(&spec, &.{"--loop-depth"}, &i) == null);

    for ([_][]const u8{ "-0.1", "4.5", "nan", "inf", "x", "" }) |bad| {
        i = 0;
        const r = parseOption(&spec, &.{ "--loopcd-omega", bad }, &i).?.refused;
        try testing.expectEqualStrings("--loopcd-omega", r.name);
        try testing.expectEqualStrings(bad, r.got);
    }
    // `--loopcd-omega 0` records `cd_omega_given = true` so non-loop arches and missing-`--loop` refusals see it.
    spec = .{};
    i = 0;
    try testing.expectEqual(Parsed.applied, parseOption(&spec, &.{ "--loopcd-omega", "0" }, &i).?);
    try testing.expectEqual(@as(f32, 0), spec.cd_omega);
    try testing.expect(spec.cd_omega_given and spec.anyFlagGiven());
    try testing.expectEqualStrings("--loopcd-omega", spec.firstFlagName().?);

    i = 0;
    try testing.expectEqual(Parsed.applied, parseOption(&spec, &.{ "--loopcd-omega", "0.1" }, &i).?);
    try testing.expectEqual(@as(f32, @floatCast(@as(f64, 0.1))), spec.cd_omega);
    try testing.expectEqualStrings("--loopcd-omega", spec.firstFlagName().?);

    i = 0;
    try testing.expectEqualStrings("--loopcd-ref", parseOption(&spec, &.{ "--loopcd-ref", "last" }, &i).?.refused.name);
    i = 0;
    try testing.expectEqual(Parsed.applied, parseOption(&spec, &.{ "--loopcd-ref", "first" }, &i).?);
    try testing.expectEqual(CdRef.first, spec.cd_ref);
    try testing.expect(spec.cd_ref_given);

    // Unrelated flags return null without advancing i.
    i = 0;
    try testing.expect(parseOption(&spec, &.{ "--port", "8080" }, &i) == null);
    try testing.expectEqual(@as(usize, 0), i);
}

test "loop spec: hasBakedAdapter and resolveDir detect both loop.json and loop_adapter_mlx.json, and default-off allocates nothing" {
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = root_buf[0..try tmp.dir.realPath(io, &root_buf)];

    // Empty model dir: no baked adapter.
    try testing.expect(!hasBakedAdapter(io, root));
    try testing.expect((try resolveDir(a, io, root, null)) == null);
    try testing.expectError(error.LoopManifestMissing, resolveDir(a, io, root, root));

    // Baked `<model-dir>/loop/loop.json` is detected.
    try tmp.dir.createDirPath(io, "loop");
    try tmp.dir.writeFile(io, .{ .sub_path = "loop/loop.json", .data = "{}" });
    try testing.expect(hasBakedAdapter(io, root));
    const found1 = (try resolveDir(a, io, root, null)).?;
    defer a.free(found1);
    try testing.expect(std.mem.endsWith(u8, found1, "/loop"));

    // Default-off invariant: even with a baked adapter present, an unrequested LoopSpec returns null without allocating.
    try testing.expect((try resolveDirForSpec(testing.failing_allocator, io, root, .{})) == null);
    try testing.expect((try resolveDirForSpec(testing.failing_allocator, io, root, .{ .depth = 1 })) == null);
    try testing.expect((try resolveDirForSpec(testing.failing_allocator, io, root, .{ .enabled = true, .no_loop = true })) == null);

    // Requesting via bare `--loop` or `--loop-depth 2` resolves the baked dir.
    const found_req = (try resolveDirForSpec(a, io, root, .{ .enabled = true })).?;
    defer a.free(found_req);
    try testing.expectEqualStrings(found1, found_req);

    // Baked `<model-dir>/loop/loop_adapter_mlx.json` is also detected.
    var tmp2 = testing.tmpDir(.{});
    defer tmp2.cleanup();
    var root2_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root2 = root2_buf[0..try tmp2.dir.realPath(io, &root2_buf)];
    try tmp2.dir.createDirPath(io, "loop");
    try tmp2.dir.writeFile(io, .{ .sub_path = "loop/loop_adapter_mlx.json", .data = "{}" });
    try testing.expect(hasBakedAdapter(io, root2));
    const found2 = (try resolveDir(a, io, root2, null)).?;
    defer a.free(found2);
    try testing.expect(std.mem.endsWith(u8, found2, "/loop"));

    // Explicit dir takes precedence over model_dir's baked adapter.
    const explicit = (try resolveDir(a, io, root, found2)).?;
    defer a.free(explicit);
    try testing.expectEqualStrings(found2, explicit);
}

pub const MlxSpan = struct { passes: u32, core_start: u32, core_end: u32 };

fn jsonU32(v: ?std.json.Value) ?u32 {
    return switch (v orelse return null) {
        .integer => |i| std.math.cast(u32, i),
        else => null,
    };
}

/// Reads the pre-folded MLX loop adapter's span (`loop_adapter_mlx.json`): its trained pass count and repeated core.
/// Null when the file is missing or malformed; the arch's loader validates the full payload and its tensors.
pub fn readMlxSpan(gpa: std.mem.Allocator, io: std.Io, dir_path: []const u8) ?MlxSpan {
    var d = std.Io.Dir.cwd().openDir(io, dir_path, .{}) catch return null;
    defer d.close(io);
    const raw = d.readFileAlloc(io, "loop_adapter_mlx.json", gpa, .limited(1 << 20)) catch return null;
    defer gpa.free(raw);
    var doc = std.json.parseFromSlice(std.json.Value, gpa, raw, .{}) catch return null;
    defer doc.deinit();
    if (doc.value != .object) return null;
    const o = doc.value.object;
    const passes = jsonU32(o.get("num_passes")) orelse return null;
    const lo = jsonU32(o.get("core_start")) orelse return null;
    const hi = jsonU32(o.get("core_end")) orelse return null;
    if (passes < 2 or hi <= lo) return null;
    return .{ .passes = passes, .core_start = lo, .core_end = hi };
}

test "loop spec: LoopCD reference extrapolates past the last pass at its RMS and is identity at omega 0" {
    try testing.expectEqual(@as(?usize, 0), cdRefPass(0.25, .first, 3));
    for ([_]usize{ 2, 3, 4 }) |t| try testing.expectEqual(@as(?usize, t - 2), cdRefPass(0.15, .prev, t));
    try testing.expect(cdRefPass(0, .prev, 3) == null and cdRefPass(0.25, .first, 1) == null);
    try testing.expect(cdApplies(true, true) and !cdApplies(false, true) and cdApplies(false, false));

    const final = [_]f32{ 3, 4 };
    const ref = [_]f32{ 1, 2 };
    var out: [2]f32 = undefined;
    cdReference(&out, &final, &ref, 0.5);
    const s = @sqrt(12.5 + 1e-6) / @sqrt(20.5 + 1e-6);
    try testing.expectApproxEqRel(@as(f32, @floatCast(4 * s)), out[0], 1e-6);
    try testing.expectApproxEqRel(@as(f32, @floatCast(5 * s)), out[1], 1e-6);

    var rng = std.Random.DefaultPrng.init(7);
    var fv: [64]f32 = undefined;
    var rv: [64]f32 = undefined;
    for (&fv, &rv) |*a, *b| {
        a.* = rng.random().floatNorm(f32) * 3;
        b.* = a.* + rng.random().floatNorm(f32);
    }
    var o: [64]f32 = undefined;
    cdReference(&o, &fv, &rv, 0);
    try testing.expectEqualSlices(f32, &fv, &o);
    cdReference(&o, &fv, &rv, 0.25);
    var so: f64 = 0;
    var sf: f64 = 0;
    for (o, fv) |a, b| {
        so += @as(f64, a) * a;
        sf += @as(f64, b) * b;
    }
    try testing.expectApproxEqRel(sf, so, 1e-5);
    const k = o[0] / (fv[0] + 0.25 * (fv[0] - rv[0]));
    for (o, fv, rv) |a, b, c| try testing.expectApproxEqRel(k * (b + 0.25 * (b - c)), a, 1e-4);
}
