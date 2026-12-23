//! Per-request directional ablation for DeepSeek-V4.1 (Arditi et al. 2024), the `mlx-serve` contract: the profiles
//! `--ablation-profiles` loads, the key `--ablation-key-file` names, a request's `"ablation": {"profile", "strength"}`
//! resolved against them, and the host reference of the projection every residual-stream write goes through.
//! A profile is a directory: `manifest.json` plus `direction.safetensors` (tensor `direction`), normalized here.
//! MLX-free and Metal-free: the forward, the server and the TP ranks consume `Active`.

const std = @import("std");
const builtin = @import("builtin");
const rpc = @import("tp/rpc_types.zig");

pub const manifest_format = "mlx-serve-ablation";
pub const manifest_version = 1;
pub const min_key_len = 32;
const max_key_file = 4096;
const max_manifest = 1 << 16;
const max_tensor = 64 << 20;
const max_hidden = 1 << 16;

pub const Profile = struct {
    name: []const u8,
    /// Unit direction `[hidden]`; empty when the profile was refused.
    direction: []const f32 = &.{},
    /// Lowercase hex sha256 of the exact `config.json` bytes of the pack the profile was computed on.
    config_sha256: [64]u8 = @splat('0'),
    /// Wyhash of the manifest bytes then the tensor bytes: the `hash=` of `X-Ablation`.
    hash: u64 = 0,
    /// Why the profile was refused at load; null = usable.
    refused: ?[]const u8 = null,
};

/// One request's ablation as the forward and the TP ranks run it. Strength is in (0, 1]: a strength of 0 is a plain
/// run (`Selected.active` is null).
pub const Active = struct {
    direction: []const f32,
    strength: f32,
    profile_idx: u32,
    hash: u64,
};

pub const KeyError = error{ NotRegular, NotOwner, GroupOrOtherAccess, TooLong, TooShort, Unreadable, Unsupported };

pub fn keyErrorReason(e: KeyError) []const u8 {
    return switch (e) {
        error.NotRegular => "not a regular file (a symlink is not followed)",
        error.NotOwner => "not owned by the server's user",
        error.GroupOrOtherAccess => "mode must be 0600 (no group or other access)",
        error.TooLong => "the file is larger than 4095 bytes",
        error.TooShort => "the key must be at least 32 bytes",
        error.Unreadable => "unreadable",
        error.Unsupported => "directional ablation needs a POSIX host",
    };
}

/// The sha256 of the key file's trimmed bytes. One open without following symlinks and every check on that
/// descriptor, so the file checked is the file read: a regular file the server's user owns, no group or other bits,
/// under 4096 bytes and at least 32 after trimming. The caller logs the reason and serves unablated on any error.
pub fn loadKeyFile(path: []const u8) KeyError![32]u8 {
    if (builtin.os.tag == .windows) return error.Unsupported;
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    if (path.len >= path_buf.len) return error.Unreadable;
    @memcpy(path_buf[0..path.len], path);
    path_buf[path.len] = 0;
    const path_z: [*:0]const u8 = @ptrCast(&path_buf);
    const fd = std.c.open(path_z, .{ .ACCMODE = .RDONLY, .NOFOLLOW = true, .NONBLOCK = true }, @as(std.c.mode_t, 0));
    if (fd < 0) return if (std.c._errno().* == @backingInt(std.c.E.LOOP)) error.NotRegular else error.Unreadable;
    defer _ = std.c.close(fd);
    var st: std.c.Stat = undefined;
    if (std.c.fstat(fd, &st) != 0) return error.Unreadable;
    const mode: u32 = @intCast(st.mode);
    if (mode & std.posix.S.IFMT != std.posix.S.IFREG) return error.NotRegular;
    if (@as(u32, @intCast(st.uid)) != std.c.getuid()) return error.NotOwner;
    if (mode & 0o7777 != 0o600) return error.GroupOrOtherAccess;
    var buf: [max_key_file]u8 = undefined;
    defer std.crypto.secureZero(u8, &buf);
    if (st.size >= buf.len) return error.TooLong;
    var len: usize = 0;
    while (len < buf.len) {
        const n = std.c.read(fd, buf[len..].ptr, buf.len - len);
        if (n < 0) {
            if (std.c._errno().* == @backingInt(std.c.E.INTR)) continue;
            return error.Unreadable;
        }
        if (n == 0) break;
        len += @intCast(n);
    }
    if (len == buf.len) return error.TooLong;
    const key = trim(buf[0..len]);
    if (key.len < min_key_len) return error.TooShort;
    var d: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(key, &d, .{});
    return d;
}

/// Header values and key files exclude surrounding ASCII whitespace alike (RFC 9110 section 5.5).
fn trim(s: []const u8) []const u8 {
    return std.mem.trim(u8, s, " \t\r\n");
}

/// The profiles and the key digest, read once at launch and never written after. Profiles stay in name order and a
/// refused one keeps its slot, so a profile's index is the same on every rank that loaded the same directory.
pub const Registry = struct {
    arena: std.heap.ArenaAllocator,
    profiles: []Profile,
    key_digest: [32]u8,

    pub const LoadError = error{ ProfilesUnreadable, OutOfMemory };

    pub fn load(gpa: std.mem.Allocator, io: std.Io, profiles_dir: []const u8, key_digest: [32]u8) LoadError!Registry {
        var reg: Registry = .{ .arena = .init(gpa), .profiles = &.{}, .key_digest = key_digest };
        errdefer reg.deinit();
        reg.profiles = loadProfiles(gpa, reg.arena.allocator(), io, profiles_dir) catch |e| return switch (e) {
            error.OutOfMemory => error.OutOfMemory,
            else => error.ProfilesUnreadable,
        };
        return reg;
    }

    pub fn deinit(self: *Registry) void {
        self.arena.deinit();
    }

    pub fn indexOf(self: *const Registry, name: []const u8) ?u32 {
        for (self.profiles, 0..) |p, i| if (std.mem.eql(u8, p.name, name)) return @intCast(i);
        return null;
    }

    /// Whether `presented` is the key: sha256 digests compared in constant time, so neither length nor content leaks.
    pub fn keyMatches(self: *const Registry, presented: []const u8) bool {
        var d: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(trim(presented), &d, .{});
        return std.crypto.timing_safe.eql([32]u8, d, self.key_digest);
    }

    /// Names, hashes and refusals of every slot, for ranks to compare before a profile index crosses the wire.
    pub fn fingerprint(self: *const Registry) [32]u8 {
        var h = std.crypto.hash.sha2.Sha256.init(.{});
        for (self.profiles) |p| {
            h.update(std.mem.asBytes(&@as(u32, @intCast(p.name.len))));
            h.update(p.name);
            h.update(std.mem.asBytes(&p.hash));
            h.update(&.{@intFromBool(p.refused != null)});
        }
        return h.finalResult();
    }
};

fn loadProfiles(gpa: std.mem.Allocator, a: std.mem.Allocator, io: std.Io, dir_path: []const u8) ![]Profile {
    var dir = try std.Io.Dir.cwd().openDir(io, dir_path, .{ .iterate = true });
    defer dir.close(io);
    var out: std.ArrayList(Profile) = .empty;
    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        if (entry.kind != .directory) continue;
        var scratch = std.heap.ArenaAllocator.init(gpa);
        defer scratch.deinit();
        if (try loadProfile(a, scratch.allocator(), io, dir, entry.name)) |p| try out.append(a, p);
    }
    std.mem.sortUnstable(Profile, out.items, {}, struct {
        fn lt(_: void, x: Profile, y: Profile) bool {
            return std.mem.lessThan(u8, x.name, y.name);
        }
    }.lt);
    return out.items;
}

/// One profile directory: file bytes and JSON trees live in `scratch`, only the name and the direction in `a`. Null
/// for a directory without `manifest.json` (not a profile); an unreadable file refuses the profile; only an
/// allocation failure fails the load.
fn loadProfile(a: std.mem.Allocator, scratch: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, entry_name: []const u8) !?Profile {
    const name = try a.dupe(u8, entry_name);
    var sub = dir.openDir(io, entry_name, .{}) catch return .{ .name = name, .refused = "profile directory is unreadable" };
    defer sub.close(io);
    const manifest = sub.readFileAlloc(io, "manifest.json", scratch, .limited(max_manifest)) catch |e| return switch (e) {
        error.FileNotFound => null,
        error.OutOfMemory => error.OutOfMemory,
        else => .{ .name = name, .refused = "manifest.json is unreadable" },
    };
    const tensor: ?[]const u8 = sub.readFileAlloc(io, "direction.safetensors", scratch, .limited(max_tensor)) catch |e| switch (e) {
        error.FileNotFound => null,
        error.OutOfMemory => return error.OutOfMemory,
        else => return .{ .name = name, .refused = "direction.safetensors is unreadable" },
    };
    return try parseProfile(a, scratch, name, manifest, tensor);
}

/// A profile from its manifest and tensor bytes; refused (with the reason) rather than failed. Only the direction is
/// allocated in `a`; parse trees go to `scratch`. Fails only with `error.OutOfMemory`.
pub fn parseProfile(a: std.mem.Allocator, scratch: std.mem.Allocator, name: []const u8, manifest: []const u8, tensor: ?[]const u8) error{OutOfMemory}!Profile {
    const parsed = std.json.parseFromSliceLeaky(std.json.Value, scratch, manifest, .{}) catch |e| return switch (e) {
        error.OutOfMemory => error.OutOfMemory,
        else => .{ .name = name, .refused = "manifest.json is not JSON" },
    };
    if (parsed != .object) return .{ .name = name, .refused = "manifest.json is not an object" };
    const root = parsed.object;
    const format = root.get("format") orelse .null;
    if (format != .string or !std.mem.eql(u8, format.string, manifest_format))
        return .{ .name = name, .refused = "manifest format is not " ++ manifest_format };
    const version = root.get("version") orelse .null;
    if (version != .integer or version.integer != manifest_version) return .{ .name = name, .refused = "unknown manifest version" };
    const hidden = root.get("hidden_size") orelse .null;
    if (hidden != .integer or hidden.integer <= 0 or hidden.integer > max_hidden)
        return .{ .name = name, .refused = "hidden_size is missing or out of range" };
    const sha = root.get("base_config_sha256") orelse .null;
    if (sha != .string or sha.string.len != 64 or !isHex(sha.string))
        return .{ .name = name, .refused = "base_config_sha256 is missing or not 64 hex digits" };
    const bytes = tensor orelse return .{ .name = name, .refused = "direction.safetensors is missing" };
    var p: Profile = .{ .name = name };
    for (&p.config_sha256, sha.string) |*o, c| o.* = std.ascii.toLower(c);
    p.direction = readDirection(a, scratch, bytes, @intCast(hidden.integer)) catch |e| return .{ .name = name, .refused = switch (e) {
        error.ZeroDirection => "the direction is zero",
        error.ShapeMismatch => "the direction's shape is not [hidden_size]",
        error.UnsupportedDtype => "the direction's dtype is not F32, F16 or BF16",
        error.OutOfMemory => return error.OutOfMemory,
        error.Malformed => "direction.safetensors is malformed",
    } };
    var h = std.hash.Wyhash.init(0);
    h.update(manifest);
    h.update(bytes);
    p.hash = h.final();
    return p;
}

fn isHex(s: []const u8) bool {
    for (s) |c| if (!std.ascii.isHex(c)) return false;
    return true;
}

fn element(raw: []const u8, i: usize, f32_dtype: bool, bf16: bool) f32 {
    if (f32_dtype) return @bitCast(std.mem.readInt(u32, raw[i * 4 ..][0..4], .little));
    const w = std.mem.readInt(u16, raw[i * 2 ..][0..2], .little);
    return if (bf16) @bitCast(@as(u32, w) << 16) else @floatCast(@as(f16, @bitCast(w)));
}

const TensorError = error{ Malformed, ShapeMismatch, UnsupportedDtype, ZeroDirection, OutOfMemory };

/// The tensor `direction` of a safetensors file as a unit f32 vector of `hidden` values (`[hidden]` or `[1, hidden]`).
fn readDirection(a: std.mem.Allocator, scratch: std.mem.Allocator, bytes: []const u8, hidden: u32) TensorError![]f32 {
    if (bytes.len < 8) return error.Malformed;
    const hlen = std.mem.readInt(u64, bytes[0..8], .little);
    if (hlen > bytes.len - 8) return error.Malformed;
    const header = bytes[8..][0..@intCast(hlen)];
    const data = bytes[8 + @as(usize, @intCast(hlen)) ..];
    const parsed = std.json.parseFromSliceLeaky(std.json.Value, scratch, header, .{}) catch |e| return switch (e) {
        error.OutOfMemory => error.OutOfMemory,
        else => error.Malformed,
    };
    if (parsed != .object) return error.Malformed;
    const t = parsed.object.get("direction") orelse return error.Malformed;
    if (t != .object) return error.Malformed;
    const dtype = t.object.get("dtype") orelse return error.Malformed;
    const shape = t.object.get("shape") orelse return error.Malformed;
    const offs = t.object.get("data_offsets") orelse return error.Malformed;
    if (dtype != .string or shape != .array or offs != .array or offs.array.items.len != 2) return error.Malformed;
    var n: u64 = 1;
    for (shape.array.items) |d| {
        if (d != .integer or d.integer < 0) return error.Malformed;
        n = std.math.mul(u64, n, @intCast(d.integer)) catch return error.Malformed;
    }
    const dims = shape.array.items;
    const shaped = (dims.len == 1 or (dims.len == 2 and dims[0].integer == 1)) and n == hidden;
    if (!shaped) return error.ShapeMismatch;
    const f32_dtype = std.mem.eql(u8, dtype.string, "F32");
    const bf16 = std.mem.eql(u8, dtype.string, "BF16");
    if (!f32_dtype and !bf16 and !std.mem.eql(u8, dtype.string, "F16")) return error.UnsupportedDtype;
    const width: usize = if (f32_dtype) 4 else 2;
    const lo = offs.array.items[0];
    const hi = offs.array.items[1];
    if (lo != .integer or hi != .integer or lo.integer < 0 or hi.integer < lo.integer or hi.integer > data.len) return error.Malformed;
    const raw = data[@intCast(lo.integer)..@intCast(hi.integer)];
    if (raw.len != hidden * width) return error.ShapeMismatch;
    var norm: f64 = 0;
    for (0..hidden) |i| {
        const v = element(raw, i, f32_dtype, bf16);
        if (!std.math.isFinite(v)) return error.Malformed;
        norm += @as(f64, v) * v;
    }
    if (norm < 1e-12) return error.ZeroDirection;
    const inv: f64 = 1.0 / @sqrt(norm);
    const out = try a.alloc(f32, hidden);
    for (out, 0..) |*o, i| o.* = @floatCast(@as(f64, element(raw, i, f32_dtype, bf16)) * inv);
    return out;
}

/// The model a request runs on, as far as a profile cares.
pub const Served = struct {
    hidden: u32,
    /// Lowercase hex sha256 of the pack's `config.json`; null when it could not be read.
    config_sha256: ?[64]u8,
};

/// A refusal: the HTTP status and a message that never holds the key.
pub const Refusal = struct { code: u16, msg: []const u8 };

pub const Selected = struct {
    profile: *const Profile,
    profile_idx: u32,
    strength: f32,

    /// Null at strength 0: that request runs plain and shares the plain caches.
    pub fn active(self: Selected) ?Active {
        if (self.strength == 0) return null;
        return .{ .direction = self.profile.direction, .strength = self.strength, .profile_idx = self.profile_idx, .hash = self.profile.hash };
    }
};

pub const Outcome = union(enum) {
    /// No `ablation` field: the byte-identical plain path, no header.
    plain,
    /// Strength 0 included: the header still reports the profile.
    selected: Selected,
    refused: Refusal,
};

const strength_msg = "ablation.strength must be a number in [0, 1]";

fn bad(msg: []const u8) Outcome {
    return .{ .refused = .{ .code = 400, .msg = msg } };
}

fn unauthorized(msg: []const u8) Outcome {
    return .{ .refused = .{ .code = 401, .msg = msg } };
}

/// Resolves a request body's `ablation` field (null: absent). Checked in order: enabled, key, shape, profile, model.
/// `msg_buf` holds a refusal message naming the profile and outlives the returned outcome.
pub fn resolve(reg: ?*const Registry, field: ?std.json.Value, presented_key: ?[]const u8, served: Served, msg_buf: []u8) Outcome {
    const v = field orelse return .plain;
    const r = reg orelse return bad("ablation is not enabled on this server");
    const presented = presented_key orelse return unauthorized("ablation key missing (X-Ablation-Key header)");
    if (!r.keyMatches(presented)) return unauthorized("ablation key rejected");
    if (v != .object) return bad("ablation must be an object {\"profile\": string, \"strength\": number}");
    var it = v.object.iterator();
    while (it.next()) |kv| {
        if (!std.mem.eql(u8, kv.key_ptr.*, "profile") and !std.mem.eql(u8, kv.key_ptr.*, "strength"))
            return bad(std.fmt.bufPrint(msg_buf, "unknown field 'ablation.{s}'", .{clip(kv.key_ptr.*)}) catch "unknown field in ablation");
    }
    const name_v = v.object.get("profile") orelse return bad("ablation.profile is required");
    if (name_v != .string) return bad("ablation.profile must be a string");
    const raw_strength: f32 = if (v.object.get("strength")) |sv| switch (sv) {
        .float => |f| if (f >= 0 and f <= 1) @as(f32, @floatCast(f)) else return bad(strength_msg),
        .number_string => |n| blk: {
            const f = std.fmt.parseFloat(f64, n) catch return bad(strength_msg);
            if (!(f >= 0 and f <= 1)) return bad(strength_msg);
            break :blk @floatCast(f);
        },
        .integer => |i| if (i >= 0 and i <= 1) @as(f32, @floatFromInt(i)) else return bad(strength_msg),
        else => return bad(strength_msg),
    } else 1.0;
    const strength: f32 = if (raw_strength == 0) 0 else raw_strength;
    const name = name_v.string;
    const idx = r.indexOf(name) orelse return bad(std.fmt.bufPrint(msg_buf, "unknown ablation profile '{s}'", .{clip(name)}) catch "unknown ablation profile");
    const p = &r.profiles[idx];
    if (p.refused) |why| return bad(std.fmt.bufPrint(msg_buf, "ablation profile '{s}' was refused at load: {s}", .{ p.name, why }) catch "ablation profile was refused at load");
    if (p.direction.len != served.hidden) return bad(std.fmt.bufPrint(msg_buf, "ablation profile '{s}' is for another model (hidden size {d}, the model's is {d})", .{ p.name, p.direction.len, served.hidden }) catch "ablation profile is for another model");
    const sha = served.config_sha256 orelse return bad("ablation: the model's config.json could not be read to check the profile");
    if (!std.mem.eql(u8, &sha, &p.config_sha256)) return bad(std.fmt.bufPrint(msg_buf, "ablation profile '{s}' is for another model (config.json digest differs)", .{p.name}) catch "ablation profile is for another model");
    return .{ .selected = .{ .profile = p, .profile_idx = idx, .strength = strength } };
}

fn clip(s: []const u8) []const u8 {
    return s[0..@min(s.len, 64)];
}

/// The `X-Ablation` response header line (CRLF-terminated) for `sel`; the profile name is a directory name the
/// operator chose, kept to header-safe bytes.
pub fn headerLine(buf: []u8, sel: Selected) []const u8 {
    var name_buf: [64]u8 = undefined;
    const name = clip(sel.profile.name);
    for (name, 0..) |c, i| name_buf[i] = if (c > 0x20 and c < 0x7f and c != ';') c else '_';
    return std.fmt.bufPrint(buf, "X-Ablation: profile={s}; strength={d:.3}; hash={x:0>16}\r\n", .{ name_buf[0..name.len], sel.strength, sel.profile.hash }) catch "";
}

/// The cache-key word of a session: zero for plain, else sha256 over the profile hash and the exact strength bits,
/// so `HotPrefixCache` and `cache_transfer` never mix plain and ablated rows or two directions or two strengths.
pub fn ablationCacheKey(active: ?Active) [32]u8 {
    var out: [32]u8 = @splat(0);
    const a = active orelse return out;
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    h.update("sushi-ablation-v1");
    h.update(std.mem.asBytes(&std.mem.nativeToLittle(u64, a.hash)));
    h.update(std.mem.asBytes(&std.mem.nativeToLittle(u32, @as(u32, @bitCast(a.strength)))));
    h.final(&out);
    return out;
}

/// What a TP step carries for an ablation: `flags` and `strength_bits` for the `rpc.Header` (its `arg` already holds
/// request-id bits), `profile_idx` as one body word.
pub const TpStep = struct { flags: u32 = 0, strength_bits: u32 = 0, profile_idx: u32 = 0 };

pub fn tpStepPayload(active: ?Active) TpStep {
    const a = active orelse return .{};
    return .{ .flags = rpc.Header.flag_ablate, .strength_bits = @bitCast(a.strength), .profile_idx = a.profile_idx };
}

pub const TpStepError = error{ AblationProfileUnknown, AblationStrength };

/// The ablation a rank rebuilds from a step's words against its own registry (checked equal by `fingerprint` at
/// startup); every rank then applies the same projection to the replicated residual stream.
pub fn tpStepActive(reg: *const Registry, flags: u32, strength_bits: u32, profile_idx: u32) TpStepError!?Active {
    if (flags & rpc.Header.flag_ablate == 0) return null;
    const strength: f32 = @bitCast(strength_bits);
    if (!(strength > 0 and strength <= 1)) return error.AblationStrength;
    if (profile_idx >= reg.profiles.len) return error.AblationProfileUnknown;
    const p = &reg.profiles[profile_idx];
    if (p.refused != null) return error.AblationProfileUnknown;
    return .{ .direction = p.direction, .strength = strength, .profile_idx = profile_idx, .hash = p.hash };
}

/// `y -= s (y . r) r` over one `[hidden]` row in f32, `r` a unit direction. Strength 0 touches no bit.
pub fn project(y: []f32, r: []const f32, s: f32) void {
    if (s == 0) return;
    const k = s * dotRow(y, r);
    for (y, r) |*a, b| a.* -= k * b;
}

/// `project` of every `hidden`-wide row of `y`: `[L, hidden]` and `[L, hc, hidden]` alike.
pub fn projectRows(y: []f32, hidden: usize, r: []const f32, s: f32) void {
    var row: usize = 0;
    while (row + hidden <= y.len) : (row += hidden) project(y[row..][0..hidden], r, s);
}

/// The projection of an FFN output an expand already wrote into the stream (`x2 = post * out + comb^T x1`, `[L, hc, hidden]`,
/// `x1` the stream copies before the write, `comb` `[L, hc, hc]`): copy k's component of the output along `r` is
/// `x2_k . r - sum_j comb[j, k] (x1_j . r)`, so the stream ends as the expand of the projected output would.
pub fn projectExpanded(x2: []f32, x1: []const f32, comb: []const f32, L: usize, hc: usize, hidden: usize, r: []const f32, s: f32) void {
    if (s == 0) return;
    var d1: [16]f32 = undefined;
    std.debug.assert(hc <= d1.len);
    for (0..L) |l| {
        for (0..hc) |j| d1[j] = dotRow(x1[(l * hc + j) * hidden ..][0..hidden], r);
        for (0..hc) |k| {
            var mixed: f32 = 0;
            for (0..hc) |j| mixed += comb[l * hc * hc + j * hc + k] * d1[j];
            const row = x2[(l * hc + k) * hidden ..][0..hidden];
            const share = (dotRow(row, r) - mixed) * s;
            for (row, r) |*a, b| a.* -= share * b;
        }
    }
}

fn dotRow(a: []const f32, b: []const f32) f32 {
    var d: f32 = 0;
    for (a, b) |x, y| d += x * y;
    return d;
}
