//! Helpers the native streamed capture paths share: atomic JSON files, content hashes, the layer-major pause file and
//! the baseline completion record.
const std = @import("std");
const kld = @import("kld.zig");
const fixture = @import("kld_fixture.zig");
const expectError = @import("test_expect.zig").expectError;
const Sha256 = std.crypto.hash.sha2.Sha256;

pub fn json(a: std.mem.Allocator, io: std.Io, directory: []const u8, name: []const u8, value: anytype) !void {
    const raw = try std.json.Stringify.valueAlloc(a, value, .{ .whitespace = .indent_2 });
    defer a.free(raw);
    var dir = try std.Io.Dir.cwd().openDir(io, directory, .{});
    defer dir.close(io);
    const tmp = try std.fmt.allocPrint(a, "{s}.tmp", .{name});
    defer a.free(tmp);
    try dir.writeFile(io, .{ .sub_path = tmp, .data = raw });
    try dir.rename(tmp, dir, name, io);
}

pub fn greedy(row: []const f32) u32 {
    return rowScan(row).chosen;
}

/// What the layer-major captures read off one logits row: is every lane finite, is any lane nonzero,
/// and which token greedy decoding picks. One 8-lane pass instead of three full-vocab walks.
pub const RowScan = struct {
    finite: bool,
    nonzero: bool,
    chosen: u32,
};

/// The fused finiteness / nonzero / argmax scan. The argmax is the scalar's: the first index of the
/// maximum, ties to the lowest index, and a NaN row keeps index 0 (`v > NaN` is false everywhere).
pub fn rowScan(row: []const f32) RowScan {
    const F = @Vector(8, f32);
    const I = @Vector(8, u32);
    const B = @Vector(8, u1);
    const inf: F = @splat(std.math.inf(f32));
    var bad: B = @splat(0);
    var nz: B = @splat(0);
    // Seeded from `row[0]` exactly as the scalar is, so a NaN head keeps index 0.
    var best_v: F = @splat(if (row.len > 0) row[0] else -std.math.inf(f32));
    var best_i: I = @splat(0);
    var lane_base: I = std.simd.iota(u32, 8);
    var i: usize = 0;
    while (i + 8 <= row.len) : (i += 8) {
        const v: F = row[i..][0..8].*;
        // NaN != v, so a NaN lane is caught here too.
        const nan: B = @bitCast(v != v);
        const infinite: B = @bitCast(@abs(v) == inf);
        const zero: B = @bitCast(v != @as(F, @splat(0)));
        bad |= nan | infinite;
        nz |= zero;
        const gt = v > best_v;
        best_i = @select(u32, gt, lane_base, best_i);
        best_v = @select(f32, gt, v, best_v);
        lane_base += @splat(@as(u32, 8));
    }
    var any_bad = @reduce(.Or, bad) != 0;
    var any_nz = @reduce(.Or, nz) != 0;
    var out: u32 = best_i[0];
    var out_v: f32 = best_v[0];
    inline for (1..8) |l| {
        const lv = best_v[l];
        const li = best_i[l];
        if (lv > out_v or (lv == out_v and li < out)) {
            out_v = lv;
            out = li;
        }
    }
    while (i < row.len) : (i += 1) {
        const v = row[i];
        if (!std.math.isFinite(v)) any_bad = true;
        if (v != 0) any_nz = true;
        if (v > out_v or (v == out_v and @as(u32, @intCast(i)) < out)) {
            out_v = v;
            out = @intCast(i);
        }
    }
    // `chosen` is the scalar `greedy`'s answer for EVERY row, non-finite included: the callers
    // check `finite` first and error out, but `greedy` itself is still asked about such rows.
    return .{ .finite = !any_bad, .nonzero = any_nz, .chosen = out };
}

pub fn shaHex(bytes: []const u8) [64]u8 {
    var digest: [32]u8 = undefined;
    Sha256.hash(bytes, &digest, .{});
    return std.fmt.bytesToHex(digest, .lower);
}

pub fn inputsSha(prompts: []const fixture.Prompt, inputs: []const []u32) [64]u8 {
    var h = Sha256.init(.{});
    for (prompts, inputs) |p, ids| {
        h.update(std.mem.asBytes(&@as(u64, p.id.len)));
        h.update(p.id);
        h.update(std.mem.asBytes(&@as(u64, ids.len)));
        h.update(std.mem.sliceAsBytes(ids));
    }
    return std.fmt.bytesToHex(h.finalResult(), .lower);
}

fn fileSha256Hex(io: std.Io, path: []const u8) ![64]u8 {
    const f = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer f.close(io);
    var rbuf: [64 * 1024]u8 = undefined;
    var fr = f.reader(io, &rbuf);
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    var chunk: [64 * 1024]u8 = undefined;
    while (true) {
        const n = try fr.interface.readSliceShort(&chunk);
        if (n == 0) break;
        h.update(chunk[0..n]);
    }
    return std.fmt.bytesToHex(h.finalResult(), .lower);
}

pub fn engineSha(a: std.mem.Allocator, io: std.Io) ![64]u8 {
    const path = try std.process.executablePathAlloc(io, a);
    defer a.free(path);
    return fileSha256Hex(io, path);
}

pub fn fsyncPath(path: []const u8) !void {
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const fd = std.c.open(try std.fmt.bufPrintSentinel(&buf, "{s}", .{path}, 0), .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    if (fd < 0) return error.LayerMajorSyncFailed;
    defer _ = std.c.close(fd);
    if (std.c.fsync(fd) != 0) return error.LayerMajorSyncFailed;
}

/// While `pause` exists the capture idles between batches, `<pause>.ack` saying so.
pub fn waitWhilePaused(a: std.mem.Allocator, io: std.Io, pause: []const u8, committed: usize, out: *kld.Out) !void {
    if (pause.len == 0) return;
    const cwd = std.Io.Dir.cwd();
    cwd.access(io, pause, .{}) catch return;
    const ack = try std.fmt.allocPrint(a, "{s}.ack", .{pause});
    defer a.free(ack);
    const body = try std.fmt.allocPrint(a, "{{\"committed_windows\":{d}}}\n", .{committed});
    defer a.free(body);
    try cwd.writeFile(io, .{ .sub_path = ack, .data = body });
    out.print("[kld] layer-major paused with {d} windows committed; remove {s} to continue\n", .{ committed, pause });
    while (true) {
        cwd.access(io, pause, .{}) catch break;
        var tick = std.c.timespec{ .sec = 0, .nsec = 250_000_000 };
        _ = std.c.nanosleep(&tick, null);
    }
    cwd.deleteFile(io, ack) catch {};
}

pub fn appendLine(fd: std.c.fd_t, line: []const u8) !void {
    for ([_][]const u8{ line, "\n" }) |part| {
        var done: usize = 0;
        while (done < part.len) {
            const got = std.c.write(fd, part[done..].ptr, part.len - done);
            if (got <= 0) return error.LayerMajorLogWriteFailed;
            done += @intCast(got);
        }
    }
}

pub fn metadataHash(a: std.mem.Allocator, io: std.Io, directory: []const u8, name: []const u8) ![64]u8 {
    var dir = try std.Io.Dir.openDirAbsolute(io, directory, .{});
    defer dir.close(io);
    const bytes = try dir.readFileAlloc(io, name, a, .limited(128 * 1024 * 1024));
    defer a.free(bytes);
    var hash: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(bytes, &hash, .{});
    return std.fmt.bytesToHex(hash, .lower);
}

pub fn completeBaseline(a: std.mem.Allocator, io: std.Io, directory: []const u8, count: usize, tokens: u32) !void {
    var dir = try std.Io.Dir.cwd().openDir(io, directory, .{});
    defer dir.close(io);
    const raw = try dir.readFileAlloc(io, "baseline.json", a, .limited(16 * 1024 * 1024));
    defer a.free(raw);
    var parsed = try std.json.parseFromSlice(std.json.Value, a, raw, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.BadBaselineJson;
    const arena = parsed.arena.allocator();
    try parsed.value.object.put(arena, "complete", .{ .bool = true });
    try parsed.value.object.put(arena, "requested_prompt_count", .{ .integer = @intCast(count) });
    try parsed.value.object.put(arena, "completed_prompt_count", .{ .integer = @intCast(count) });
    try parsed.value.object.put(arena, "requested_tokens_per_prompt", .{ .integer = tokens });
    try parsed.value.object.put(arena, "actual_positions", .{ .integer = @intCast(count * tokens) });
    try parsed.value.object.put(arena, "human_truncated", .{ .bool = false });
    try parsed.value.object.put(arena, "quality_scope", .{ .string = "Requested prompt study; full fixed-length capture. The standard release verdict requires sixteen prompts." });
    try json(a, io, directory, "baseline.json", parsed.value);
}

pub fn jsonNumber(value: std.json.Value) !f64 {
    return switch (value) {
        .float => |f| f,
        .integer => |i| @floatFromInt(i),
        else => error.NotANumber,
    };
}

pub fn envIsExplicitFalse(s: []const u8) bool {
    return std.mem.eql(u8, s, "0") or
        std.ascii.eqlIgnoreCase(s, "false") or
        std.ascii.eqlIgnoreCase(s, "off") or
        std.ascii.eqlIgnoreCase(s, "no");
}

/// Parses an on-by-default boolean env switch (e.g., `SUSHI_*_HEAD_ROWS`).
/// Unset or empty defaults to `true`; `"0"`, `"false"`, `"off"`, or `"no"` (case-insensitive) disables it.
pub fn envDefaultOnValue(raw: ?[*:0]const u8) bool {
    const ptr = raw orelse return true;
    const s = std.mem.span(ptr);
    if (s.len == 0) return true;
    return !envIsExplicitFalse(s);
}

pub fn envDefaultOn(name: [*:0]const u8) bool {
    return envDefaultOnValue(std.c.getenv(name));
}

/// Parses an off-by-default boolean env switch (e.g., `SUSHI_*_CAPTURE_LEAN`).
/// Unset, empty, `"0"`, `"false"`, `"off"`, or `"no"` (case-insensitive) is `false`; any other value is `true`.
pub fn envOptInValue(raw: ?[*:0]const u8) bool {
    const ptr = raw orelse return false;
    const s = std.mem.span(ptr);
    if (s.len == 0) return false;
    return !envIsExplicitFalse(s);
}

pub fn envOptIn(name: [*:0]const u8) bool {
    return envOptInValue(std.c.getenv(name));
}

/// Layer-major capture outputs beyond standard fixture + calib, parameterized by the arch's lean-without-head-rows error.
/// `head_rows` is ON by default so teacher head rows (`head-in.{bf16,f32}`) are captured in one pass for E2E KL tuning;
/// callers can opt out explicitly via `SUSHI_*_HEAD_ROWS=0|false|off` or `--no-head-rows`.
pub fn ModeWith(comptime lean_err: anyerror) type {
    return struct {
        head_rows: bool = true,
        lean: bool = false,

        /// Manifest mode tag that resume must match:
        /// - `"head-rows"` (default: full calib + `head-in.*`)
        /// - `"head-rows-lean"` (lean: tokens, layout, fixture, and `head-in.*` only)
        /// - `null` (explicit head-rows opt-out, matching legacy pre-default manifests)
        pub fn tag(self: @This()) ?[]const u8 {
            if (!self.head_rows) return null;
            return if (self.lean) "head-rows-lean" else "head-rows";
        }

        /// A lean run writes only head rows, so lean without head rows is refused by name.
        pub fn check(self: @This()) !@This() {
            if (self.lean and !self.head_rows) return lean_err;
            return self;
        }

        /// Resolves capture mode from env vars (`head_rows_env` default-on, `lean_env` default-off) and CLI `--no-head-rows`.
        pub fn fromEnvAndOpts(head_rows_env: [*:0]const u8, lean_env: [*:0]const u8, opts: kld.Options) !@This() {
            const head_rows = if (opts.no_head_rows) false else envDefaultOn(head_rows_env);
            const lean = envOptIn(lean_env);
            return (@This(){ .head_rows = head_rows, .lean = lean }).check();
        }
    };
}

/// The scalar `greedy` the fused scan must reproduce.
fn greedyScalar(row: []const f32) u32 {
    var best: usize = 0;
    for (row, 0..) |v, i| if (v > row[best]) {
        best = i;
    };
    return @intCast(best);
}

/// The three-pass scalar scan `rowScan` fuses.
fn rowScanScalar(row: []const f32) RowScan {
    var finite = true;
    var nonzero = false;
    for (row) |v| {
        if (!std.math.isFinite(v)) finite = false;
        nonzero = nonzero or v != 0;
    }
    return .{ .finite = finite, .nonzero = nonzero, .chosen = greedyScalar(row) };
}

test "rowScan: the fused 8-lane pass matches the three scalar passes over edge lengths and adversarial rows" {
    const t = std.testing;
    const a = t.allocator;
    const lens = [_]usize{ 0, 1, 2, 3, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 127 };
    var prng = std.Random.DefaultPrng.init(0x2c1e_9f04);
    const rnd = prng.random();
    for (lens) |n| {
        const row = try a.alloc(f32, n);
        defer a.free(row);
        for (0..7) |kind| {
            for (row, 0..) |*x, i| {
                x.* = switch (kind) {
                    0 => rnd.floatNorm(f32) * 2.5,
                    1 => @floatFromInt(rnd.intRangeAtMost(i32, -3, 3)),
                    2 => 0.0, // all zero: nonzero is false
                    3 => -1.0,
                    4 => std.math.nan(f32),
                    5 => std.math.inf(f32),
                    else => if (i % 2 == 0) 1.5 else -2.5,
                };
            }
            if (kind == 3 and n > 0) row[n - 1] = 7.5;
            if (kind == 4 and n > 3) row[3] = 1.0; // a NaN head, a finite tail
            try t.expectEqual(rowScanScalar(row), rowScan(row));
            try t.expectEqual(greedyScalar(row), greedy(row));
        }
    }
    // Ties go to the lowest index, and a NaN head keeps index 0.
    const ties = [_]f32{ 1.0, 3.0, 3.0, 3.0, 2.0 };
    try t.expectEqual(@as(u32, 1), greedy(&ties));
    const nan_head = [_]f32{ std.math.nan(f32), 1.0, 2.0 };
    try t.expectEqual(@as(u32, 0), greedy(&nan_head));
    try t.expect(!rowScan(&nan_head).finite);
    try t.expectEqual(@as(u32, 0), greedy(&[_]f32{}));
    // A non-finite lane AFTER the head: `chosen` is still the scalar greedy answer, never 0.
    const nan_tail = [_]f32{ 1.0, 5.0, std.math.nan(f32) };
    try t.expectEqual(@as(u32, 1), greedy(&nan_tail));
    try t.expectEqual(@as(u32, 1), rowScan(&nan_tail).chosen);
    try t.expect(!rowScan(&nan_tail).finite);
    const neg_inf_tail = [_]f32{ 1.0, 5.0, -std.math.inf(f32) };
    try t.expectEqual(@as(u32, 1), greedy(&neg_inf_tail));
    try t.expect(!rowScan(&neg_inf_tail).finite);
    // A NaN lane inside a full 8-lane block, past the head: NaN never wins, so 5.0 at index 1 does.
    const nan_block = [_]f32{ 1.0, 5.0, 2.0, 3.0, std.math.nan(f32), 4.0, 0.5, -1.0 };
    try t.expectEqual(@as(u32, 1), greedy(&nan_block));
    try t.expectEqual(@as(u32, 1), rowScan(&nan_block).chosen);
    try t.expect(!rowScan(&nan_block).finite);
    try t.expect(rowScan(&nan_block).nonzero);
    // A +inf lane does win: it is the maximum, and it still reports the row non-finite.
    const inf_block = [_]f32{ 1.0, 5.0, 2.0, 3.0, std.math.inf(f32), 4.0, 0.5, -1.0 };
    try t.expectEqual(@as(u32, 4), greedy(&inf_block));
    try t.expectEqual(@as(u32, 4), rowScan(&inf_block).chosen);
    try t.expect(!rowScan(&inf_block).finite);
    try t.expect(rowScan(&inf_block).nonzero);
}

extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
extern "c" fn unsetenv(name: [*:0]const u8) c_int;

test "kld capture mode: head_rows is on by default, explicit opt-outs disable it, and lean requires head_rows" {
    const t = std.testing;
    const Mode = ModeWith(error.TestLeanNeedsHeadRows);

    // Default Mode has head_rows = true and tag = "head-rows".
    const def: Mode = .{};
    try t.expect(def.head_rows);
    try t.expect(!def.lean);
    try t.expectEqual(def, try def.check());
    try t.expectEqualStrings("head-rows", def.tag().?);

    // Explicit opt-out has head_rows = false and tag = null (compatible with legacy manifests).
    const off: Mode = .{ .head_rows = false };
    try t.expectEqual(off, try off.check());
    try t.expectEqual(@as(?[]const u8, null), off.tag());

    // Lean inherits default head_rows = true -> "head-rows-lean"; lean with head_rows = false is refused.
    const lean_def: Mode = .{ .lean = true };
    try t.expect(lean_def.head_rows);
    try t.expectEqual(Mode{ .head_rows = true, .lean = true }, try lean_def.check());
    try t.expectEqualStrings("head-rows-lean", lean_def.tag().?);
    try expectError(error.TestLeanNeedsHeadRows, (Mode{ .head_rows = false, .lean = true }).check());

    // Pure env-value parser cases.
    try t.expect(envDefaultOnValue(null));
    try t.expect(envDefaultOnValue(""));
    for ([_][*:0]const u8{ "1", "true", "TRUE", "on", "ON", "yes" }) |v| {
        try t.expect(envDefaultOnValue(v));
        try t.expect(envOptInValue(v));
    }
    try t.expect(!envOptInValue(null));
    try t.expect(!envOptInValue(""));
    for ([_][*:0]const u8{ "0", "false", "FALSE", "False", "off", "OFF", "no", "NO" }) |v| {
        try t.expect(!envDefaultOnValue(v));
        try t.expect(!envOptInValue(v));
    }

    // Test fromEnvAndOpts across both arch env-var pairs.
    const pairs = [_]struct { head: [*:0]const u8, lean: [*:0]const u8 }{
        .{ .head = "SUSHI_DSV41_HEAD_ROWS", .lean = "SUSHI_DSV41_CAPTURE_LEAN" },
        .{ .head = "SUSHI_STEP5_HEAD_ROWS", .lean = "SUSHI_STEP5_CAPTURE_LEAN" },
    };
    const a = t.allocator;
    for (pairs) |pair| {
        const saved_head = if (std.c.getenv(pair.head)) |v| try a.dupeSentinel(u8, std.mem.span(v), 0) else null;
        defer if (saved_head) |v| {
            _ = setenv(pair.head, v, 1);
            a.free(v);
        } else {
            _ = unsetenv(pair.head);
        };
        const saved_lean = if (std.c.getenv(pair.lean)) |v| try a.dupeSentinel(u8, std.mem.span(v), 0) else null;
        defer if (saved_lean) |v| {
            _ = setenv(pair.lean, v, 1);
            a.free(v);
        } else {
            _ = unsetenv(pair.lean);
        };

        // Unset -> default head_rows = true, lean = false.
        _ = unsetenv(pair.head);
        _ = unsetenv(pair.lean);
        try t.expectEqual(Mode{ .head_rows = true, .lean = false }, try Mode.fromEnvAndOpts(pair.head, pair.lean, .{}));

        // Explicit env opt-outs -> head_rows = false, tag = null.
        for ([_][*:0]const u8{ "0", "false", "FALSE", "off", "OFF", "no" }) |v| {
            _ = setenv(pair.head, v, 1);
            const m = try Mode.fromEnvAndOpts(pair.head, pair.lean, .{});
            try t.expectEqual(Mode{ .head_rows = false, .lean = false }, m);
            try t.expectEqual(@as(?[]const u8, null), m.tag());
        }

        // Explicit CLI --no-head-rows disables head_rows even if env is unset or "1".
        _ = setenv(pair.head, "1", 1);
        try t.expectEqual(Mode{ .head_rows = false, .lean = false }, try Mode.fromEnvAndOpts(pair.head, pair.lean, .{ .no_head_rows = true }));
        _ = unsetenv(pair.head);
        try t.expectEqual(Mode{ .head_rows = false, .lean = false }, try Mode.fromEnvAndOpts(pair.head, pair.lean, .{ .no_head_rows = true }));

        // Lean works cleanly with default head_rows (unset env), and refuses explicit env or CLI opt-out.
        _ = setenv(pair.lean, "1", 1);
        try t.expectEqual(Mode{ .head_rows = true, .lean = true }, try Mode.fromEnvAndOpts(pair.head, pair.lean, .{}));
        try expectError(error.TestLeanNeedsHeadRows, Mode.fromEnvAndOpts(pair.head, pair.lean, .{ .no_head_rows = true }));
        for ([_][*:0]const u8{ "0", "false", "off" }) |v| {
            _ = setenv(pair.head, v, 1);
            try expectError(error.TestLeanNeedsHeadRows, Mode.fromEnvAndOpts(pair.head, pair.lean, .{}));
        }

        // Lean=false / Lean=off disables lean.
        _ = unsetenv(pair.head);
        _ = setenv(pair.lean, "false", 1);
        try t.expectEqual(Mode{ .head_rows = true, .lean = false }, try Mode.fromEnvAndOpts(pair.head, pair.lean, .{}));
        _ = setenv(pair.lean, "off", 1);
        try t.expectEqual(Mode{ .head_rows = true, .lean = false }, try Mode.fromEnvAndOpts(pair.head, pair.lean, .{}));
    }

    // CLI --no-head-rows parsing and refusal rules.
    const cap_default = try kld.parseArgs(&.{ "capture", "--model", "/m", "--prompts", "standard4", "--out", "/o", "--layer-major", "--tokens", "1" });
    try t.expect(!cap_default.no_head_rows);
    const cap_opt_out = try kld.parseArgs(&.{ "capture", "--model", "/m", "--prompts", "standard4", "--out", "/o", "--layer-major", "--tokens", "1", "--no-head-rows" });
    try t.expect(cap_opt_out.no_head_rows);
    try expectError(error.LayerMajorFlagWithoutLayerMajor, kld.parseArgs(&.{ "capture", "--model", "/m", "--prompts", "standard4", "--out", "/o", "--no-head-rows" }));
    try expectError(error.ConflictingFlags, kld.parseArgs(&.{ "compare", "--model", "/m", "--fixture", "/f", "--layer-major", "--no-head-rows" }));
    try t.expect(std.mem.indexOf(u8, kld.USAGE, "--no-head-rows") != null);
}

test "kld layer-major CalibFiles: default opens head-in.f32, opt-out omits it, lean opens only head-in.f32" {
    const t = std.testing;
    const a = t.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const lm = @import("kld_layer_major.zig");
    const Mode = ModeWith(error.TestLeanNeedsHeadRows);
    const Ctx = struct {
        fn isMoe(_: @This(), layer: usize) bool {
            return layer == 1;
        }
    };

    var path_buf: [std.fs.max_path_bytes]u8 = undefined;

    // 1. Default mode (`head_rows = true, lean = false`): opens MoE files AND head-in.f32.
    {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        const dir = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
        const m: Mode = .{};
        var files = try lm.CalibFiles.open(a, dir, 2, Ctx{}, Ctx.isMoe, true, m.head_rows, m.lean);
        defer files.close();
        try t.expect(files.head_fd >= 0);
        try t.expectEqual(@as(u64, 64 * 4), files.headRowBytes(64));
        try tmp.dir.access(io, lm.head_rows_file, .{});
        try tmp.dir.access(io, "mlp-in-01.bf16", .{});
        try tmp.dir.access(io, "route-01.u16", .{});
        try tmp.dir.access(io, "route-w-01.f32", .{});
    }

    // 2. Opt-out mode (`head_rows = false, lean = false`): omits head-in.f32, keeps MoE files.
    {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        const dir = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
        const m: Mode = .{ .head_rows = false };
        var files = try lm.CalibFiles.open(a, dir, 2, Ctx{}, Ctx.isMoe, true, m.head_rows, m.lean);
        defer files.close();
        try t.expect(files.head_fd < 0);
        try t.expectEqual(@as(u64, 0), files.headRowBytes(64));
        try expectError(error.FileNotFound, tmp.dir.access(io, lm.head_rows_file, .{}));
        try tmp.dir.access(io, "mlp-in-01.bf16", .{});
    }

    // 3. Lean mode (`head_rows = true, lean = true`): opens ONLY head-in.f32.
    {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        const dir = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
        const m: Mode = .{ .lean = true };
        var files = try lm.CalibFiles.open(a, dir, 2, Ctx{}, Ctx.isMoe, true, m.head_rows, m.lean);
        defer files.close();
        try t.expect(files.head_fd >= 0);
        try tmp.dir.access(io, lm.head_rows_file, .{});
        try expectError(error.FileNotFound, tmp.dir.access(io, "mlp-in-01.bf16", .{}));
    }
}
