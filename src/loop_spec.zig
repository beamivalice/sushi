//! Architecture-neutral looped-decoder launch options (`LoopSpec`), baked `<model-dir>/loop/` discovery,
//! and LoopCD-Hidden reference helpers. Pure MLX-free leaf module with zero global mutable state.
const std = @import("std");
const flag_value = @import("flag_value.zig");
const expectError = @import("test_expect.zig").expectError;

/// Maximum recurrent pass count supported by any looped-decoder export.
pub const max_depth: u32 = 8;
/// Maximum LoopCD-Hidden extrapolation weight (`--loopcd-omega`).
pub const max_cd_omega: f32 = 4.0;
/// Minimum token-level adaptive early-exit cosine similarity threshold (`--loop-exit-cos`).
pub const min_exit_cos: f64 = 0.95;
/// Maximum token-level adaptive early-exit cosine similarity threshold (`--loop-exit-cos`; `1` = off).
pub const max_exit_cos: f64 = 1.0;
/// Maximum decimal places accepted for `--loop-exit-cos` / `loop_exit_cos` (step `0.001`).
pub const exit_cos_max_decimals: u8 = 3;
/// Default token-level adaptive early-exit cosine threshold (`1.0` = off, never skips pass 3).
pub const default_exit_cos: f32 = 1.0;
/// Subdirectory inside a model pack that holds a baked looped-decoder adapter.
pub const baked_subdir = "loop";
/// Staging subdirectory used while downloading and verifying a loop adapter before atomic rename to `loop`.
pub const staged_subdir = ".loop-download-tmp";
/// Temporary backup subdirectory used during rollback-safe atomic update swaps (`loop` -> `.loop-prev` -> deleted).
pub const prev_subdir = ".loop-prev";
/// Local version metadata sidecar written inside `<model_dir>/loop/` when Sushi installs or updates an adapter.
pub const meta_filename = ".sushi-loop-meta.json";
/// Recognized manifest filenames inside a loop adapter directory (checked in order).
pub const baked_manifests = [_][]const u8{ "loop.json", "loop_adapter_mlx.json" };
/// Startup warning printed in yellow whenever looped reasoning is requested via CLI or settings.
pub const experimental_warning = "warning: looped reasoning is an experimental feature";

/// Download lifecycle state surfaced on `/v1/settings`, `/v1/models`, and `/props` `loop` metadata.
pub const DownloadState = enum { idle, downloading, verifying, failed };

/// Fixed-capacity inline text buffer so `LoopProps` stays a trivially copyable value type with zero heap ownership.
pub fn SmallText(comptime cap: usize) type {
    return struct {
        buf: [cap]u8 = @splat(0),
        len: u16 = 0,

        pub fn from(text: []const u8) @This() {
            var out: @This() = .{};
            out.set(text);
            return out;
        }

        pub fn set(self: *@This(), text: []const u8) void {
            const n = @min(cap, text.len);
            @memcpy(self.buf[0..n], text[0..n]);
            self.len = @intCast(n);
        }

        pub fn clear(self: *@This()) void {
            self.len = 0;
        }

        pub fn slice(self: *const @This()) ?[]const u8 {
            return if (self.len > 0) self.buf[0..self.len] else null;
        }
    };
}

/// On-disk adapter bundle format for integrity verification prior to atomic installation.
pub const AdapterFormat = enum {
    /// Single manifest (`loop_adapter_mlx.json`) + single weights payload (`loop_adapter_mlx.safetensors`).
    single_bundle,
    /// Split manifest (`loop.json`) + `entry.safetensors` + `core/` and `coda/` adapter subdirs.
    split_bundle,
};

/// One file mapping inside an official loop adapter repository.
pub const CatalogFile = struct {
    /// Relative path inside the Hugging Face repository (under `resolve/main/`).
    remote_path: []const u8,
    /// Relative path inside `<model_dir>/loop/`.
    local_path: []const u8,
    /// When true, HTTP 404 during download and absence in `staged_dir` are silently skipped.
    optional: bool = false,
};

/// Computes the deterministic 64-hex content fingerprint for a split-bundle loop adapter
/// from its canonical weight hashes (`entry_sha256`, `core.adapter_sha256`, `coda.adapter_sha256`).
pub fn splitBundleFingerprint(entry_sha: []const u8, core_sha: []const u8, coda_sha: []const u8) [64]u8 {
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    h.update("split-loop-v1\n");
    updateLowerHex(&h, entry_sha);
    h.update("\n");
    updateLowerHex(&h, core_sha);
    h.update("\n");
    updateLowerHex(&h, coda_sha);
    h.update("\n");
    var digest: [32]u8 = undefined;
    h.final(&digest);
    return std.fmt.bytesToHex(digest, .lower);
}

fn updateLowerHex(h: *std.crypto.hash.sha2.Sha256, s: []const u8) void {
    var buf: [64]u8 = undefined;
    var i: usize = 0;
    while (i < s.len) {
        const n = @min(buf.len, s.len - i);
        for (0..n) |j| buf[j] = std.ascii.toLower(s[i + j]);
        h.update(buf[0..n]);
        i += n;
    }
}

/// Optional base-checkpoint weight probe on a `CatalogEntry`. When set, the catalog adapter is
/// only offered for checkpoints whose on-disk safetensors tensor matches `sha256` (e.g.
/// `DeepSeek-V4.1-Flash-1017` vs `1214`, which share identical `config.json` geometry).
pub const WeightProbe = struct {
    /// Safetensors key of an unquantized, untuned backbone tensor (e.g. `"layers.0.hc_attn_fn"`).
    tensor_name: []const u8,
    /// Optional fast-path shard filename in `<model_dir>/` checked before `model.safetensors.index.json`.
    fast_shard: ?[]const u8 = null,
    /// Number of leading raw tensor bytes hashed (`min(head_bytes, tensor_byte_len)`).
    head_bytes: u32 = 4096,
    /// Expected lowercase 64-hex SHA-256 digest of those leading bytes.
    sha256: [64]u8,
    /// Optional known-incompatible checkpoint digests (e.g. `1214` for a `1017`-only adapter).
    /// When a baked adapter identifies as this official entry on a model matching one of these
    /// digests, `hasBakedAdapter` reports `false` without breaking synthetic fixtures lacking the shard.
    incompatible_sha256s: []const [64]u8 = &.{},
};

/// Official loop adapter catalog entry keyed by architecture + exact model geometry so an
/// incompatible model (e.g. different layer count or hidden size) never receives the wrong adapter.
pub const CatalogEntry = struct {
    model_types: []const []const u8,
    num_hidden_layers: u32,
    hidden_size: u32,
    repo: []const u8,
    approx_bytes: u64,
    format: AdapterFormat,
    /// Expected `"format"` field inside the bundle's manifest JSON.
    manifest_format: []const u8,
    /// Remote path of the lightweight `< 2 KB` manifest JSON inside `repo` for upstream version checks.
    manifest_remote_path: []const u8,
    /// Built-in Tier 1 known latest version label (used offline or before a live HF check completes).
    version: []const u8,
    /// Built-in Tier 1 canonical 64-hex content fingerprint of the known latest adapter.
    fingerprint: [64]u8,
    files: []const CatalogFile,
    /// Optional base-checkpoint weight fingerprint required for this official adapter.
    weight_probe: ?WeightProbe = null,
    /// Optional known `entry_sha256` values identifying this official split-bundle adapter even without
    /// `.sushi-loop-meta.json` or adapter config fallback hashes.
    manifest_entry_sha256s: []const [64]u8 = &.{},

    pub fn matchesModelType(self: *const CatalogEntry, model_type: []const u8) bool {
        for (self.model_types) |mt| {
            if (std.mem.eql(u8, mt, model_type)) return true;
        }
        return false;
    }
};

/// Static, auditable catalog of official loop adapters declared in `src/arch/registry.zig`.
pub const official_catalog: []const CatalogEntry = @import("arch/registry.zig").loop_catalog;

/// Returns the matching official loop adapter catalog entry for `(model_type, num_hidden_layers, hidden_size)`,
/// or null if the architecture or geometry does not match any official adapter.
pub fn catalogEntryFor(model_type: []const u8, num_hidden_layers: u32, hidden_size: u32) ?*const CatalogEntry {
    for (official_catalog) |*entry| {
        if (entry.matchesModelType(model_type) and
            entry.num_hidden_layers == num_hidden_layers and
            entry.hidden_size == hidden_size)
        {
            return entry;
        }
    }
    return null;
}

/// Returns the matching official loop adapter catalog entry for a specific model directory on disk,
/// enforcing any `weight_probe` checkpoint fingerprint declared on the catalog entry.
pub fn catalogEntryForDir(
    allocator: std.mem.Allocator,
    io: std.Io,
    model_type: []const u8,
    num_hidden_layers: u32,
    hidden_size: u32,
    model_dir: []const u8,
) ?*const CatalogEntry {
    for (official_catalog) |*entry| {
        if (!entry.matchesModelType(model_type) or
            entry.num_hidden_layers != num_hidden_layers or
            entry.hidden_size != hidden_size) continue;
        if (entry.weight_probe) |wp| {
            if (!matchesWeightProbe(allocator, io, model_dir, wp)) continue;
        }
        return entry;
    }
    return null;
}

const max_index_json_bytes: usize = 32 << 20;

/// Computes the lowercase 64-hex SHA-256 of the leading `probe.head_bytes` bytes of `probe.tensor_name`
/// inside `model_dir`, or `null` if the directory, shard, or tensor is missing/unreadable/malformed.
pub fn probeTensorDigest(
    allocator: std.mem.Allocator,
    io: std.Io,
    model_dir: []const u8,
    probe: WeightProbe,
) ?[64]u8 {
    if (model_dir.len == 0 or probe.tensor_name.len == 0 or probe.head_bytes == 0) return null;
    var dir = if (std.fs.path.isAbsolute(model_dir))
        std.Io.Dir.openDirAbsolute(io, model_dir, .{}) catch return null
    else
        std.Io.Dir.cwd().openDir(io, model_dir, .{}) catch return null;
    defer dir.close(io);

    if (probe.fast_shard) |shard| {
        if (probeTensorDigestInShard(allocator, io, dir, shard, probe)) |res| return res;
    }
    if (findShardInIndex(allocator, io, dir, probe.tensor_name)) |shard| {
        defer allocator.free(shard);
        if (probeTensorDigestInShard(allocator, io, dir, shard, probe)) |res| return res;
        return null;
    }
    if (probeTensorDigestInShard(allocator, io, dir, "model.safetensors", probe)) |res| return res;
    return null;
}

/// Checks whether `model_dir` contains `probe.tensor_name` whose leading `probe.head_bytes` bytes
/// match `probe.sha256`. Fails closed (`false`) if the directory, shard, or tensor is missing,
/// unreadable, malformed, or hashes to a different digest.
pub fn matchesWeightProbe(
    allocator: std.mem.Allocator,
    io: std.Io,
    model_dir: []const u8,
    probe: WeightProbe,
) bool {
    const hex = probeTensorDigest(allocator, io, model_dir, probe) orelse return false;
    return std.ascii.eqlIgnoreCase(&hex, &probe.sha256);
}

/// Returns `true` iff `model_dir` contains `probe.tensor_name` and its leading bytes match one of
/// `probe.incompatible_sha256s`. Returns `false` if the tensor is absent or unknown.
pub fn matchesIncompatibleWeightProbe(
    allocator: std.mem.Allocator,
    io: std.Io,
    model_dir: []const u8,
    probe: WeightProbe,
) bool {
    if (probe.incompatible_sha256s.len == 0) return false;
    const hex = probeTensorDigest(allocator, io, model_dir, probe) orelse return false;
    for (probe.incompatible_sha256s) |bad| {
        if (std.ascii.eqlIgnoreCase(&hex, &bad)) return true;
    }
    return false;
}

/// Returns `true` iff `loop_dir` identifies as the official catalog adapter `entry` via its known
/// `entry_sha256`, `.sushi-loop-meta.json` `repo`, or manifest content `fingerprint`.
pub fn isOfficialAdapterDir(
    allocator: std.mem.Allocator,
    io: std.Io,
    loop_dir: []const u8,
    entry: *const CatalogEntry,
) bool {
    if (loop_dir.len == 0) return false;
    var sub = if (std.fs.path.isAbsolute(loop_dir))
        std.Io.Dir.openDirAbsolute(io, loop_dir, .{}) catch return false
    else
        std.Io.Dir.cwd().openDir(io, loop_dir, .{}) catch return false;
    defer sub.close(io);

    if (entry.format == .split_bundle) {
        if (sub.readFileAlloc(io, "loop.json", allocator, .limited(max_verify_json_bytes))) |raw| {
            defer allocator.free(raw);
            if (entry.manifest_entry_sha256s.len > 0) {
                if (std.json.parseFromSlice(std.json.Value, allocator, raw, .{})) |parsed| {
                    defer parsed.deinit();
                    if (parsed.value == .object) {
                        if (parsed.value.object.get("entry_sha256")) |ev| if (ev == .string and isHex64(ev.string)) {
                            for (entry.manifest_entry_sha256s) |known| {
                                if (std.ascii.eqlIgnoreCase(ev.string, &known)) return true;
                            }
                        };
                    }
                } else |_| {}
            }
            var core_buf: [64]u8 = undefined;
            var coda_buf: [64]u8 = undefined;
            const core_fb = readAdapterConfigSha(allocator, io, sub, "core", &core_buf);
            const coda_fb = readAdapterConfigSha(allocator, io, sub, "coda", &coda_buf);
            if (manifestIdentityFromJson(allocator, .split_bundle, raw, core_fb, coda_fb, entry)) |id| {
                if (std.ascii.eqlIgnoreCase(&id.fingerprint, &entry.fingerprint)) return true;
            }
        } else |_| {}
    } else {
        if (sub.readFileAlloc(io, "loop_adapter_mlx.json", allocator, .limited(max_verify_json_bytes))) |raw| {
            defer allocator.free(raw);
            if (manifestIdentityFromJson(allocator, .single_bundle, raw, null, null, entry)) |id| {
                if (std.ascii.eqlIgnoreCase(&id.fingerprint, &entry.fingerprint)) return true;
            }
        } else |_| {}
    }

    if (sub.readFileAlloc(io, meta_filename, allocator, .limited(64 * 1024))) |meta_raw| {
        defer allocator.free(meta_raw);
        if (std.json.parseFromSlice(std.json.Value, allocator, meta_raw, .{})) |mp| {
            defer mp.deinit();
            if (mp.value == .object) {
                if (mp.value.object.get("repo")) |rv| if (rv == .string and std.mem.eql(u8, rv.string, entry.repo)) {
                    return true;
                };
            }
        } else |_| {}
    } else |_| {}

    return false;
}

/// Returns `true` iff `loop_dir` is the official adapter `entry` AND `model_dir` is incompatible with it.
/// - When `require_known_incompatible` is `true` (used by `hasBakedAdapter`), returns `true` only when
///   `model_dir`'s probed tensor matches `entry.weight_probe.incompatible_sha256s` (e.g. `1214`).
/// - When `require_known_incompatible` is `false` (used by load-time guards), returns `true` whenever
///   `model_dir`'s probed tensor is present and fails `entry.weight_probe.sha256`.
/// Always returns `false` when the probed tensor is absent (so synthetic tiny test fixtures keep working).
pub fn isOfficialAdapterIncompatibleWithModel(
    allocator: std.mem.Allocator,
    io: std.Io,
    model_dir: []const u8,
    loop_dir: []const u8,
    entry: *const CatalogEntry,
    require_known_incompatible: bool,
) bool {
    const wp = entry.weight_probe orelse return false;
    if (!isOfficialAdapterDir(allocator, io, loop_dir, entry)) return false;
    const hex = probeTensorDigest(allocator, io, model_dir, wp) orelse return false;
    if (require_known_incompatible) {
        for (wp.incompatible_sha256s) |bad| {
            if (std.ascii.eqlIgnoreCase(&hex, &bad)) return true;
        }
        return false;
    }
    return !std.ascii.eqlIgnoreCase(&hex, &wp.sha256);
}

/// Returns the digest if `shard` exists and contains `probe.tensor_name`, or `null` if the
/// shard is absent, unreadable, malformed, or does not contain `probe.tensor_name`.
fn probeTensorDigestInShard(
    allocator: std.mem.Allocator,
    io: std.Io,
    dir: std.Io.Dir,
    shard: []const u8,
    probe: WeightProbe,
) ?[64]u8 {
    if (!safeRelativePath(shard)) return null;
    const f = dir.openFile(io, shard, .{}) catch return null;
    defer f.close(io);
    const st = f.stat(io) catch return null;
    if (st.kind != .file or st.size < 8) return null;
    var hdr_len_bytes: [8]u8 = undefined;
    if ((f.readPositionalAll(io, &hdr_len_bytes, 0) catch return null) != 8) return null;
    const hdr_len = std.mem.readInt(u64, &hdr_len_bytes, .little);
    if (hdr_len == 0 or hdr_len > max_safetensors_hdr_bytes or hdr_len > st.size - 8) return null;

    const hdr = allocator.alloc(u8, @intCast(hdr_len)) catch return null;
    defer allocator.free(hdr);
    if ((f.readPositionalAll(io, hdr, 8) catch return null) != hdr.len) return null;

    const offsets = findTensorOffsetsInHeader(allocator, hdr, probe.tensor_name) catch return null;
    const span = offsets orelse return null;
    const data_len: u64 = st.size - 8 - hdr_len;
    if (span.lo > span.hi or span.hi > data_len) return null;
    const avail = span.hi - span.lo;
    if (avail == 0) return null;
    const to_read: usize = @intCast(@min(avail, @as(u64, probe.head_bytes)));
    const buf = allocator.alloc(u8, to_read) catch return null;
    defer allocator.free(buf);
    if ((f.readPositionalAll(io, buf, 8 + hdr_len + span.lo) catch return null) != to_read) return null;

    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(buf, &digest, .{});
    return std.fmt.bytesToHex(digest, .lower);
}

const TensorSpan = struct { lo: u64, hi: u64 };

fn findTensorOffsetsInHeader(allocator: std.mem.Allocator, hdr: []const u8, tensor_name: []const u8) !?TensorSpan {
    var scanner = std.json.Scanner.initCompleteInput(allocator, hdr);
    defer scanner.deinit();
    if ((try scanner.next()) != .object_begin) return error.InvalidSafetensors;
    while (true) {
        switch (try scanner.peekNextTokenType()) {
            .object_end => {
                _ = try scanner.next();
                return null;
            },
            .string => {},
            else => return error.InvalidSafetensors,
        }
        const key_tok = try scanner.nextAlloc(allocator, .alloc_if_needed);
        const key = switch (key_tok) {
            .string => |s| s,
            .allocated_string => |s| s,
            else => return error.InvalidSafetensors,
        };
        defer if (key_tok == .allocated_string) allocator.free(key);

        if (!std.mem.eql(u8, key, tensor_name)) {
            try scanner.skipValue();
            continue;
        }
        if ((try scanner.next()) != .object_begin) return error.InvalidSafetensors;
        var span: ?TensorSpan = null;
        while (true) {
            switch (try scanner.peekNextTokenType()) {
                .object_end => {
                    _ = try scanner.next();
                    return span orelse error.InvalidSafetensors;
                },
                .string => {},
                else => return error.InvalidSafetensors,
            }
            const fk_tok = try scanner.nextAlloc(allocator, .alloc_if_needed);
            const fk = switch (fk_tok) {
                .string => |s| s,
                .allocated_string => |s| s,
                else => return error.InvalidSafetensors,
            };
            defer if (fk_tok == .allocated_string) allocator.free(fk);
            if (!std.mem.eql(u8, fk, "data_offsets")) {
                try scanner.skipValue();
                continue;
            }
            if ((try scanner.next()) != .array_begin) return error.InvalidSafetensors;
            const lo = try scanU64Token(&scanner, allocator);
            const hi = try scanU64Token(&scanner, allocator);
            if ((try scanner.next()) != .array_end) return error.InvalidSafetensors;
            span = .{ .lo = lo, .hi = hi };
        }
    }
}

fn scanU64Token(scanner: *std.json.Scanner, allocator: std.mem.Allocator) !u64 {
    if ((try scanner.peekNextTokenType()) != .number) return error.InvalidSafetensors;
    const tok = try scanner.nextAlloc(allocator, .alloc_if_needed);
    const num = switch (tok) {
        .number => |s| s,
        .allocated_number => |s| s,
        else => return error.InvalidSafetensors,
    };
    defer if (tok == .allocated_number) allocator.free(num);
    return std.fmt.parseInt(u64, num, 10) catch return error.InvalidSafetensors;
}

/// Streaming lookup of `weight_map[tensor_name]` inside `model.safetensors.index.json`.
/// Returns an owned shard filename, or `null` if absent/unreadable.
pub fn findShardInIndex(allocator: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, tensor_name: []const u8) ?[]u8 {
    const raw = dir.readFileAlloc(io, "model.safetensors.index.json", allocator, .limited(max_index_json_bytes)) catch return null;
    defer allocator.free(raw);
    var scanner = std.json.Scanner.initCompleteInput(allocator, raw);
    defer scanner.deinit();
    if ((scanner.next() catch return null) != .object_begin) return null;
    while (true) {
        switch (scanner.peekNextTokenType() catch return null) {
            .object_end => return null,
            .string => {},
            else => return null,
        }
        const key_tok = scanner.nextAlloc(allocator, .alloc_if_needed) catch return null;
        const key = switch (key_tok) {
            .string => |s| s,
            .allocated_string => |s| s,
            else => return null,
        };
        defer if (key_tok == .allocated_string) allocator.free(key);
        if (!std.mem.eql(u8, key, "weight_map")) {
            scanner.skipValue() catch return null;
            continue;
        }
        if ((scanner.next() catch return null) != .object_begin) return null;
        while (true) {
            switch (scanner.peekNextTokenType() catch return null) {
                .object_end => return null,
                .string => {},
                else => return null,
            }
            const tk_tok = scanner.nextAlloc(allocator, .alloc_if_needed) catch return null;
            const tk = switch (tk_tok) {
                .string => |s| s,
                .allocated_string => |s| s,
                else => return null,
            };
            defer if (tk_tok == .allocated_string) allocator.free(tk);
            if (!std.mem.eql(u8, tk, tensor_name)) {
                scanner.skipValue() catch return null;
                continue;
            }
            if ((scanner.peekNextTokenType() catch return null) != .string) return null;
            const val_tok = scanner.nextAlloc(allocator, .alloc_if_needed) catch return null;
            return switch (val_tok) {
                .string => |s| allocator.dupe(u8, s) catch null,
                .allocated_string => |s| s,
                else => null,
            };
        }
    }
}

/// Returns the index into `official_catalog` for `entry`, or null if `entry` is not in `official_catalog`.
pub fn catalogIndexOf(entry: *const CatalogEntry) ?usize {
    for (official_catalog, 0..) |*e, i| {
        if (e == entry or std.mem.eql(u8, e.repo, entry.repo)) return i;
    }
    return null;
}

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
    exit_cos: f32 = default_exit_cos,
    exit_cos_given: bool = false,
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
        return self.enabled or self.dir != null or self.loop_flag_given or self.depth != null or self.cd_omega != 0 or self.cd_omega_given or self.cd_ref_given or self.exit_cos != default_exit_cos or self.exit_cos_given or self.no_loop;
    }

    /// First loop flag name set on `self`, for arch-refusal diagnostics; null when no loop flag was given.
    pub fn firstFlagName(self: LoopSpec) ?[]const u8 {
        if (self.enabled or self.dir != null or self.loop_flag_given) return "--loop";
        if (self.no_loop) return "--no-loop";
        if (self.depth != null) return "--loop-depth";
        if (self.cd_omega != 0 or self.cd_omega_given) return "--loopcd-omega";
        if (self.cd_ref_given) return "--loopcd-ref";
        if (self.exit_cos != default_exit_cos or self.exit_cos_given) return "--loop-exit-cos";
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
    const n = flag_value.parseDigits(u32, value) orelse return null;
    if (n < 1 or n > max_depth) return null;
    return n;
}

/// Parses `--loopcd-omega` (`0..max_cd_omega`, parsed as f64 and rounded once to f32; `-0.0` canonicalized to `+0.0`).
pub fn parseCdOmega(value: []const u8) ?f32 {
    const x = std.fmt.parseFloat(f64, value) catch return null;
    if (!std.math.isFinite(x) or x < 0 or x > max_cd_omega) return null;
    const f: f32 = @floatCast(x);
    return if (f == 0.0) 0.0 else f;
}

/// Parses `--loopcd-ref` (`first` or `prev`).
pub fn parseCdRef(value: []const u8) ?CdRef {
    return std.meta.stringToEnum(CdRef, value);
}

/// Parses `--loop-exit-cos` (`min_exit_cos..max_exit_cos`, i.e. `0.95..1` with up to 3 decimal digits; `1` = off).
pub fn parseExitCos(value: []const u8) ?f32 {
    const x = std.fmt.parseFloat(f64, value) catch return null;
    if (!std.math.isFinite(x) or x < min_exit_cos or x > max_exit_cos) return null;
    const scaled = x * 1000.0;
    if (!std.math.isFinite(scaled)) return null;
    const rounded = @round(scaled);
    if (@abs(scaled - rounded) > 1e-9) return null;
    return @floatCast(rounded / 1000.0);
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
    if (std.mem.eql(u8, arg, "--loop-exit-cos")) {
        if (!flag_value.follows(args, i.*)) return null;
        i.* += 1;
        const val = args[i.*];
        spec.exit_cos = parseExitCos(val) orelse return .{ .refused = .{
            .name = "--loop-exit-cos",
            .expected = "expected an early-exit cosine threshold in 0.95..1 with at most 3 decimal digits (1 = off)",
            .got = val,
        } };
        spec.exit_cos_given = true;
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

/// The largest manifest `hasBakedAdapter` reads on the stack (zero heap allocations on normal manifests);
/// larger manifests up to `max_manifest_bytes` are validated via a temporary allocation so oversized corrupt
/// files never wedge Download/Update.
const max_probe_manifest_bytes = 16 * 1024;
const max_manifest_bytes = 1024 * 1024;

/// True iff `name` in `dir` is a non-empty regular file (<= 1 MiB) holding a valid JSON object.
/// A 0-byte, oversized, or unparseable manifest is no adapter, so Download can repair it instead of reporting it installed.
pub fn dirHasManifest(io: std.Io, dir: std.Io.Dir, name: []const u8) bool {
    const f = dir.openFile(io, name, .{}) catch return false;
    defer f.close(io);
    const st = f.stat(io) catch return false;
    if (st.kind != .file or st.size == 0 or st.size > max_manifest_bytes) return false;
    if (st.size <= max_probe_manifest_bytes) {
        var buf: [max_probe_manifest_bytes]u8 = undefined;
        const n = f.readPositionalAll(io, buf[0..@intCast(st.size)], 0) catch return false;
        return manifestParses(buf[0..n]);
    }
    const alloc = std.heap.page_allocator;
    const raw = alloc.alloc(u8, @intCast(st.size)) catch return false;
    defer alloc.free(raw);
    const n = f.readPositionalAll(io, raw, 0) catch return false;
    return manifestParses(raw[0..n]);
}

fn manifestParses(raw: []const u8) bool {
    const text = std.mem.trim(u8, raw, " \t\r\n");
    if (text.len < 2 or text[0] != '{') return false;
    var scratch: [4096]u8 = undefined;
    var fba: std.heap.FixedBufferAllocator = .init(&scratch);
    return std.json.validate(fba.allocator(), text) catch |err| switch (err) {
        error.OutOfMemory => std.json.validate(std.heap.page_allocator, text) catch false,
    };
}

/// True iff `<model_dir>/loop/<file_name>` exists as a non-empty regular file (regardless of JSON validity).
/// Arch `resolveDir` checks this so absent or 0-byte manifests return `null`, while non-empty corrupt manifests
/// proceed to `readMetaFromDir` and propagate `LoopMalformed` / `LoopFormat`.
pub fn hasBakedManifestFile(io: std.Io, model_dir: []const u8, file_name: []const u8) bool {
    if (model_dir.len == 0) return false;
    var root = std.Io.Dir.cwd().openDir(io, model_dir, .{}) catch return false;
    defer root.close(io);
    var sub = root.openDir(io, baked_subdir, .{}) catch return false;
    defer sub.close(io);
    const f = sub.openFile(io, file_name, .{}) catch return false;
    defer f.close(io);
    const st = f.stat(io) catch return false;
    return st.kind == .file and st.size > 0;
}

/// True iff `<model_dir>/loop/<file_name>` exists as a non-empty regular file holding a valid JSON object.
pub fn hasBakedManifest(io: std.Io, model_dir: []const u8, file_name: []const u8) bool {
    if (model_dir.len == 0) return false;
    var root = std.Io.Dir.cwd().openDir(io, model_dir, .{}) catch return false;
    defer root.close(io);
    var sub = root.openDir(io, baked_subdir, .{}) catch return false;
    defer sub.close(io);
    return dirHasManifest(io, sub, file_name);
}

/// Returns the manifest filename (`loop.json` or `loop_adapter_mlx.json`) found in `dir_path`, or null.
pub fn findManifest(io: std.Io, dir_path: []const u8) ?[]const u8 {
    if (dir_path.len == 0) return null;
    var dir = std.Io.Dir.cwd().openDir(io, dir_path, .{}) catch return null;
    defer dir.close(io);
    for (baked_manifests) |name| {
        if (dirHasManifest(io, dir, name)) return name;
    }
    return null;
}

/// True iff `<model_dir>/loop/` contains a recognized baked loop manifest (`loop.json` or `loop_adapter_mlx.json`)
/// that is non-empty (<= 1 MiB) and parses as a valid JSON object (zero heap allocations for <= 16 KiB shallow manifests),
/// and is not an official adapter known to be incompatible with `model_dir` (e.g. `1017` adapter inside a `1214` pack).
pub fn hasBakedAdapter(io: std.Io, model_dir: []const u8) bool {
    if (model_dir.len == 0) return false;
    var found = false;
    {
        var root = std.Io.Dir.cwd().openDir(io, model_dir, .{}) catch return false;
        defer root.close(io);
        var sub = root.openDir(io, baked_subdir, .{}) catch return false;
        defer sub.close(io);
        for (baked_manifests) |name| {
            if (dirHasManifest(io, sub, name)) {
                found = true;
                break;
            }
        }
    }
    if (!found) return false;
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const loop_dir = std.fmt.bufPrint(&buf, "{s}/{s}", .{ std.mem.trimEnd(u8, model_dir, "/"), baked_subdir }) catch return true;
    for (official_catalog) |*entry| {
        const wp = entry.weight_probe orelse continue;
        if (wp.incompatible_sha256s.len == 0) continue;
        if (isOfficialAdapterIncompatibleWithModel(std.heap.page_allocator, io, model_dir, loop_dir, entry, true)) {
            return false;
        }
    }
    return true;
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

/// One arm of an in-process zero-reload loop sweep (`sushi kld ... --loop-sweep <spec>`).
pub const SweepArm = struct {
    label: []u8,
    depth: u32,
    cd_omega: f32 = 0,
    cd_ref: CdRef = .prev,
    exit_cos: f32 = default_exit_cos,
    /// Optional per-arm override of `--think` / `--no-think`; `null` inherits the command's flag.
    think: ?bool = null,

    pub fn deinit(self: SweepArm, allocator: std.mem.Allocator) void {
        allocator.free(self.label);
    }
};

pub const SweepList = struct {
    allocator: std.mem.Allocator,
    items: []SweepArm = &.{},

    pub fn deinit(self: *SweepList) void {
        for (self.items) |arm| arm.deinit(self.allocator);
        self.allocator.free(self.items);
        self.items = &.{};
    }

    /// Maximum pass depth across all arms (`1` if empty). Used to load the loop adapter once at the
    /// sweep's highest depth before running every arm in-place without reloading the model.
    pub fn maxDepth(self: *const SweepList) u32 {
        var hi: u32 = 1;
        for (self.items) |arm| if (arm.depth > hi) {
            hi = arm.depth;
        };
        return hi;
    }

    /// True when any arm requests `depth >= 2` (so the model must load its loop adapter once upfront).
    pub fn needsLoopAdapter(self: *const SweepList) bool {
        return self.maxDepth() >= 2;
    }
};

pub const SweepParseError = error{
    EmptySweep,
    BadSweepArm,
    DuplicateSweepLabel,
    SweepFileUnreadable,
    OutOfMemory,
};

fn isValidSweepLabel(s: []const u8) bool {
    if (s.len == 0 or s.len > 128) return false;
    if (std.mem.eql(u8, s, ".") or std.mem.eql(u8, s, "..")) return false;
    for (s) |c| {
        const ok = (c >= 'a' and c <= 'z') or (c >= 'A' and c <= 'Z') or (c >= '0' and c <= '9') or
            c == '_' or c == '-' or c == '.';
        if (!ok) return false;
    }
    return true;
}

/// Parses one arm descriptor into a `SweepArm`:
/// - `stock` (shorthand for `depth=1, cd_omega=0`)
/// - `[label:]d=<1..8>[:w=<0..4>][:ref=<first|prev>][:exit=<0.95..1>][:think=<0|1>]`
///   (`depth=`, `omega=`, `cd_omega=`, `cd_ref=`, `exit_cos=` are accepted aliases).
pub fn parseSweepArm(allocator: std.mem.Allocator, raw: []const u8) SweepParseError!SweepArm {
    const trimmed = std.mem.trim(u8, raw, " \t\r\n");
    if (trimmed.len == 0) return error.BadSweepArm;
    if (std.mem.eql(u8, trimmed, "stock")) {
        return .{
            .label = try allocator.dupe(u8, "stock"),
            .depth = 1,
        };
    }

    var label_opt: ?[]const u8 = null;
    var depth_opt: ?u32 = null;
    var cd_omega: f32 = 0;
    var cd_omega_given = false;
    var cd_ref: CdRef = .prev;
    var cd_ref_given = false;
    var exit_cos: f32 = default_exit_cos;
    var exit_cos_given = false;
    var think: ?bool = null;

    var part_idx: usize = 0;
    var it = std.mem.splitScalar(u8, trimmed, ':');
    while (it.next()) |raw_part| : (part_idx += 1) {
        const part = std.mem.trim(u8, raw_part, " \t");
        if (part.len == 0) return error.BadSweepArm;
        if (std.mem.indexOfScalar(u8, part, '=')) |eq| {
            const k = part[0..eq];
            const v = part[eq + 1 ..];
            if (k.len == 0 or v.len == 0) return error.BadSweepArm;
            if (std.mem.eql(u8, k, "d") or std.mem.eql(u8, k, "depth")) {
                depth_opt = parseDepth(v) orelse return error.BadSweepArm;
            } else if (std.mem.eql(u8, k, "w") or std.mem.eql(u8, k, "omega") or std.mem.eql(u8, k, "cd_omega")) {
                cd_omega = parseCdOmega(v) orelse return error.BadSweepArm;
                cd_omega_given = true;
            } else if (std.mem.eql(u8, k, "ref") or std.mem.eql(u8, k, "cd_ref")) {
                cd_ref = parseCdRef(v) orelse return error.BadSweepArm;
                cd_ref_given = true;
            } else if (std.mem.eql(u8, k, "exit") or std.mem.eql(u8, k, "exit_cos")) {
                exit_cos = parseExitCos(v) orelse return error.BadSweepArm;
                exit_cos_given = true;
            } else if (std.mem.eql(u8, k, "think")) {
                if (std.mem.eql(u8, v, "1") or std.mem.eql(u8, v, "true") or std.mem.eql(u8, v, "on")) {
                    think = true;
                } else if (std.mem.eql(u8, v, "0") or std.mem.eql(u8, v, "false") or std.mem.eql(u8, v, "off")) {
                    think = false;
                } else {
                    return error.BadSweepArm;
                }
            } else {
                return error.BadSweepArm;
            }
        } else if (part_idx == 0) {
            if (!isValidSweepLabel(part)) return error.BadSweepArm;
            label_opt = part;
        } else {
            return error.BadSweepArm;
        }
    }

    const depth = depth_opt orelse return error.BadSweepArm;
    if (depth == 1) {
        if ((cd_omega_given and cd_omega > 0) or cd_ref_given) return error.BadSweepArm;
        if (exit_cos_given and exit_cos < default_exit_cos) return error.BadSweepArm;
    }
    if (depth < 3 and exit_cos_given and exit_cos < default_exit_cos) return error.BadSweepArm;

    const label = if (label_opt) |l|
        try allocator.dupe(u8, l)
    else if (depth == 1)
        try allocator.dupe(u8, "stock")
    else if (cd_omega == 0)
        try std.fmt.allocPrint(allocator, "loop{d}", .{depth})
    else if (cd_ref_given)
        try std.fmt.allocPrint(allocator, "loop{d}_w{d:.2}_{s}", .{ depth, cd_omega, @tagName(cd_ref) })
    else
        try std.fmt.allocPrint(allocator, "loop{d}_w{d:.2}", .{ depth, cd_omega });

    return .{
        .label = label,
        .depth = depth,
        .cd_omega = if (depth > 1) cd_omega else 0,
        .cd_ref = cd_ref,
        .exit_cos = if (depth >= 3) exit_cos else default_exit_cos,
        .think = think,
    };
}

/// Parses comma-, semicolon-, or newline-separated sweep arms (ignoring blank lines and `#` comments)
/// and appends them into `out`, refusing duplicate labels.
pub fn appendSweepText(allocator: std.mem.Allocator, text: []const u8, out: *std.ArrayList(SweepArm)) SweepParseError!void {
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |raw_line| {
        const no_comment = if (std.mem.indexOfScalar(u8, raw_line, '#')) |hash| raw_line[0..hash] else raw_line;
        var it = std.mem.tokenizeAny(u8, no_comment, ",;\r");
        while (it.next()) |tok| {
            const item = std.mem.trim(u8, tok, " \t");
            if (item.len == 0) continue;
            const arm = try parseSweepArm(allocator, item);
            errdefer arm.deinit(allocator);
            for (out.items) |existing| {
                if (std.mem.eql(u8, existing.label, arm.label)) return error.DuplicateSweepLabel;
            }
            try out.append(allocator, arm);
        }
    }
}

/// Loads one or more `--loop-sweep` specs (inline comma-separated lists or `@<path>` files) into a `SweepList`.
pub fn loadSweepSpecs(allocator: std.mem.Allocator, io: std.Io, specs: []const []const u8) SweepParseError!SweepList {
    var list: std.ArrayList(SweepArm) = .empty;
    errdefer {
        for (list.items) |arm| arm.deinit(allocator);
        list.deinit(allocator);
    }
    for (specs) |spec| {
        const s = std.mem.trim(u8, spec, " \t\r\n");
        if (s.len == 0) return error.BadSweepArm;
        if (s[0] == '@') {
            const path = s[1..];
            if (path.len == 0) return error.BadSweepArm;
            const body = std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(1 << 20)) catch return error.SweepFileUnreadable;
            defer allocator.free(body);
            try appendSweepText(allocator, body, &list);
        } else {
            try appendSweepText(allocator, s, &list);
        }
    }
    if (list.items.len == 0) return error.EmptySweep;
    return .{
        .allocator = allocator,
        .items = try list.toOwnedSlice(allocator),
    };
}

/// True iff `path` is a safe relative path (no leading `/`, no empty segments, no `.` / `..`, no backslashes).
pub fn safeRelativePath(path: []const u8) bool {
    if (path.len == 0 or path[0] == '/') return false;
    if (std.mem.indexOfScalar(u8, path, '\\') != null) return false;
    var it = std.mem.splitScalar(u8, path, '/');
    while (it.next()) |part| {
        if (part.len == 0 or std.mem.eql(u8, part, ".") or std.mem.eql(u8, part, "..")) return false;
    }
    return true;
}

pub const VerifyError = error{
    MissingFile,
    InvalidManifest,
    GeometryMismatch,
    InvalidSafetensors,
    ChecksumMismatch,
    OutOfMemory,
};

pub fn describeVerifyError(err: VerifyError) []const u8 {
    return switch (err) {
        error.MissingFile => "downloaded loop adapter is missing a required file",
        error.InvalidManifest => "downloaded loop adapter manifest is invalid or corrupted",
        error.GeometryMismatch => "downloaded loop adapter does not match this model's layer count or hidden size",
        error.InvalidSafetensors => "downloaded loop adapter weights file is truncated or malformed",
        error.ChecksumMismatch => "SHA-256 verification failed: downloaded loop adapter file is corrupted",
        error.OutOfMemory => "out of memory while verifying loop adapter",
    };
}

const max_verify_json_bytes: usize = 1 << 20;
const max_safetensors_hdr_bytes: u64 = 16 << 20;

fn parseHexSha256(val: ?std.json.Value) ?[32]u8 {
    const v = val orelse return null;
    if (v != .string or v.string.len != 64) return null;
    var out: [32]u8 = undefined;
    _ = std.fmt.hexToBytes(&out, v.string) catch return null;
    return out;
}

fn jsonPositiveU32(val: ?std.json.Value) ?u32 {
    const v = val orelse return null;
    return switch (v) {
        .integer => |i| blk: {
            const u = std.math.cast(u32, i) orelse return null;
            break :blk if (u > 0) u else null;
        },
        else => null,
    };
}

fn jsonU32(val: ?std.json.Value) ?u32 {
    const v = val orelse return null;
    return switch (v) {
        .integer => |i| std.math.cast(u32, i),
        else => null,
    };
}

/// Validates safetensors header framing and computes the streaming SHA-256 digest of `sub_path` inside `dir`.
fn verifySafetensorsSha256(allocator: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, sub_path: []const u8, expected: [32]u8) VerifyError!void {
    if (!safeRelativePath(sub_path)) return error.InvalidManifest;
    const f = dir.openFile(io, sub_path, .{}) catch return error.MissingFile;
    defer f.close(io);
    const st = f.stat(io) catch return error.MissingFile;
    if (st.kind != .file) return error.MissingFile;
    if (st.size < 8) return error.InvalidSafetensors;

    var hdr_len_bytes: [8]u8 = undefined;
    const n_hdr = f.readPositionalAll(io, &hdr_len_bytes, 0) catch return error.InvalidSafetensors;
    if (n_hdr != 8) return error.InvalidSafetensors;
    const hdr_len = std.mem.readInt(u64, &hdr_len_bytes, .little);
    if (hdr_len == 0 or hdr_len > max_safetensors_hdr_bytes or hdr_len > st.size - 8) return error.InvalidSafetensors;

    var rbuf: [4096]u8 = undefined;
    var reader = f.reader(io, &rbuf);
    const chunk = try allocator.alloc(u8, 64 * 1024);
    defer allocator.free(chunk);
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    while (true) {
        const n = reader.interface.readSliceShort(chunk) catch return error.InvalidSafetensors;
        if (n == 0) break;
        h.update(chunk[0..n]);
    }
    var got: [32]u8 = undefined;
    h.final(&got);
    if (!std.mem.eql(u8, &got, &expected)) return error.ChecksumMismatch;
}

fn verifySplitLoraDir(
    allocator: std.mem.Allocator,
    io: std.Io,
    root: std.Io.Dir,
    sub_name: []const u8,
    manifest_adapter_val: std.json.Value,
) VerifyError!void {
    if (manifest_adapter_val != .object) return error.InvalidManifest;
    const manifest_sha = parseHexSha256(manifest_adapter_val.object.get("adapter_sha256")) orelse return error.InvalidManifest;

    var sub = root.openDir(io, sub_name, .{}) catch return error.MissingFile;
    defer sub.close(io);
    const raw = sub.readFileAlloc(io, "adapter_config.json", allocator, .limited(max_verify_json_bytes)) catch |err| return switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        error.StreamTooLong => error.InvalidManifest,
        else => error.MissingFile,
    };
    defer allocator.free(raw);
    const parsed = std.json.parseFromSlice(std.json.Value, allocator, raw, .{ .duplicate_field_behavior = .@"error" }) catch |err| return switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        else => error.InvalidManifest,
    };
    defer parsed.deinit();
    if (parsed.value != .object) return error.InvalidManifest;
    const expected = parseHexSha256(parsed.value.object.get("adapter_sha256")) orelse return error.InvalidManifest;
    if (!std.mem.eql(u8, &manifest_sha, &expected)) return error.ChecksumMismatch;
    try verifySafetensorsSha256(allocator, io, sub, "adapter.safetensors", expected);
}

/// Validates safetensors header framing, JSON structure, and tensor `data_offsets` bounds
/// of `sub_path` inside `dir` (without hashing the body).
fn verifySafetensorsFraming(allocator: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, sub_path: []const u8) VerifyError!void {
    if (!safeRelativePath(sub_path)) return error.InvalidManifest;
    const f = dir.openFile(io, sub_path, .{}) catch return error.MissingFile;
    defer f.close(io);
    const st = f.stat(io) catch return error.MissingFile;
    if (st.kind != .file) return error.MissingFile;
    if (st.size < 8) return error.InvalidSafetensors;
    var hdr_len_bytes: [8]u8 = undefined;
    const n_hdr = f.readPositionalAll(io, &hdr_len_bytes, 0) catch return error.InvalidSafetensors;
    if (n_hdr != 8) return error.InvalidSafetensors;
    const hdr_len = std.mem.readInt(u64, &hdr_len_bytes, .little);
    if (hdr_len == 0 or hdr_len > max_safetensors_hdr_bytes or hdr_len > st.size - 8) return error.InvalidSafetensors;

    const hdr = try allocator.alloc(u8, @intCast(hdr_len));
    defer allocator.free(hdr);
    if ((f.readPositionalAll(io, hdr, 8) catch return error.InvalidSafetensors) != hdr.len) return error.InvalidSafetensors;

    const parsed = std.json.parseFromSlice(std.json.Value, allocator, hdr, .{ .duplicate_field_behavior = .@"error" }) catch |err| return switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        else => error.InvalidSafetensors,
    };
    defer parsed.deinit();
    if (parsed.value != .object) return error.InvalidSafetensors;

    const data_len: u64 = st.size - 8 - hdr_len;
    var it = parsed.value.object.iterator();
    while (it.next()) |kv| {
        if (std.mem.eql(u8, kv.key_ptr.*, "__metadata__")) {
            if (kv.value_ptr.* != .object) return error.InvalidSafetensors;
            continue;
        }
        if (kv.value_ptr.* != .object) return error.InvalidSafetensors;
        const entry = kv.value_ptr.object;
        const dt = entry.get("dtype") orelse return error.InvalidSafetensors;
        if (dt != .string or dt.string.len == 0) return error.InvalidSafetensors;
        const sh = entry.get("shape") orelse return error.InvalidSafetensors;
        if (sh != .array) return error.InvalidSafetensors;
        for (sh.array.items) |dim_v| {
            if (dim_v != .integer or dim_v.integer < 0) return error.InvalidSafetensors;
        }
        const off = entry.get("data_offsets") orelse return error.InvalidSafetensors;
        if (off != .array or off.array.items.len != 2) return error.InvalidSafetensors;
        if (off.array.items[0] != .integer or off.array.items[1] != .integer) return error.InvalidSafetensors;
        const lo = std.math.cast(u64, off.array.items[0].integer) orelse return error.InvalidSafetensors;
        const hi = std.math.cast(u64, off.array.items[1].integer) orelse return error.InvalidSafetensors;
        if (lo > hi or hi > data_len) return error.InvalidSafetensors;
    }
}

/// Validates every downloaded file in `staged_dir` against `entry`'s expected format, model geometry,
/// safetensors framing, and manifest SHA-256 digests (`sha256` for single-bundle; `entry_sha256` +
/// cross-checked `adapter_sha256` for split-bundle) before the staging directory is atomically renamed
/// to `<model_dir>/loop`.
pub fn verifyStagedDir(allocator: std.mem.Allocator, io: std.Io, staged_dir: []const u8, entry: *const CatalogEntry) VerifyError!void {
    if (staged_dir.len == 0 or !std.fs.path.isAbsolute(staged_dir)) return error.MissingFile;
    var dir = std.Io.Dir.openDirAbsolute(io, staged_dir, .{}) catch return error.MissingFile;
    defer dir.close(io);

    for (entry.files) |f| {
        if (!safeRelativePath(f.local_path)) return error.InvalidManifest;
        if (!dirHasReadableFile(io, dir, f.local_path)) {
            if (f.optional) continue;
            return error.MissingFile;
        }
        if (f.optional and std.mem.endsWith(u8, f.local_path, ".safetensors")) {
            try verifySafetensorsFraming(allocator, io, dir, f.local_path);
        }
    }

    switch (entry.format) {
        .single_bundle => {
            const raw = dir.readFileAlloc(io, "loop_adapter_mlx.json", allocator, .limited(max_verify_json_bytes)) catch |err| return switch (err) {
                error.OutOfMemory => error.OutOfMemory,
                error.StreamTooLong => error.InvalidManifest,
                else => error.MissingFile,
            };
            defer allocator.free(raw);
            const parsed = std.json.parseFromSlice(std.json.Value, allocator, raw, .{ .duplicate_field_behavior = .@"error" }) catch |err| return switch (err) {
                error.OutOfMemory => error.OutOfMemory,
                else => error.InvalidManifest,
            };
            defer parsed.deinit();
            if (parsed.value != .object) return error.InvalidManifest;
            const o = parsed.value.object;
            const fmt_v = o.get("format") orelse return error.InvalidManifest;
            if (fmt_v != .string or !std.mem.eql(u8, fmt_v.string, entry.manifest_format)) return error.InvalidManifest;
            const num_passes = jsonPositiveU32(o.get("num_passes")) orelse return error.InvalidManifest;
            if (num_passes < 2 or num_passes > max_depth) return error.InvalidManifest;
            const cs = jsonU32(o.get("core_start")) orelse return error.InvalidManifest;
            const ce = jsonPositiveU32(o.get("core_end")) orelse return error.InvalidManifest;
            const hidden = jsonPositiveU32(o.get("hidden_size")) orelse return error.InvalidManifest;
            if (cs >= ce or ce > entry.num_hidden_layers or hidden != entry.hidden_size) return error.GeometryMismatch;
            const sha = parseHexSha256(o.get("sha256")) orelse return error.InvalidManifest;
            try verifySafetensorsSha256(allocator, io, dir, "loop_adapter_mlx.safetensors", sha);
        },
        .split_bundle => {
            const raw = dir.readFileAlloc(io, "loop.json", allocator, .limited(max_verify_json_bytes)) catch |err| return switch (err) {
                error.OutOfMemory => error.OutOfMemory,
                error.StreamTooLong => error.InvalidManifest,
                else => error.MissingFile,
            };
            defer allocator.free(raw);
            const parsed = std.json.parseFromSlice(std.json.Value, allocator, raw, .{ .duplicate_field_behavior = .@"error" }) catch |err| return switch (err) {
                error.OutOfMemory => error.OutOfMemory,
                else => error.InvalidManifest,
            };
            defer parsed.deinit();
            if (parsed.value != .object) return error.InvalidManifest;
            const o = parsed.value.object;
            const fmt_v = o.get("format") orelse return error.InvalidManifest;
            if (fmt_v != .string or !std.mem.eql(u8, fmt_v.string, entry.manifest_format)) return error.InvalidManifest;
            const passes = jsonPositiveU32(o.get("passes")) orelse return error.InvalidManifest;
            if (passes < 2 or passes > max_depth) return error.InvalidManifest;
            const core = o.get("core") orelse return error.InvalidManifest;
            if (core != .array or core.array.items.len != 2) return error.InvalidManifest;
            const cs = jsonU32(core.array.items[0]) orelse return error.InvalidManifest;
            const ce = jsonPositiveU32(core.array.items[1]) orelse return error.InvalidManifest;
            const hidden = jsonPositiveU32(o.get("hidden")) orelse return error.InvalidManifest;
            if (cs >= ce or ce > entry.num_hidden_layers or hidden != entry.hidden_size) return error.GeometryMismatch;
            const entry_sha = parseHexSha256(o.get("entry_sha256")) orelse return error.InvalidManifest;
            const adapters = o.get("adapters") orelse return error.InvalidManifest;
            if (adapters != .object) return error.InvalidManifest;
            try verifySafetensorsSha256(allocator, io, dir, "entry.safetensors", entry_sha);

            // Require every downloaded split LoRA weight file in `entry.files` to be declared in `loop.json`
            // and cross-checked against both `loop.json` and `<sub_name>/adapter_config.json`.
            const suffix = "/adapter.safetensors";
            var verified_any_file = false;
            for (entry.files) |f| {
                if (!std.mem.endsWith(u8, f.local_path, suffix)) continue;
                const sub_name = f.local_path[0 .. f.local_path.len - suffix.len];
                if (!safeRelativePath(sub_name)) return error.InvalidManifest;
                const sub_meta = adapters.object.get(sub_name) orelse return error.InvalidManifest;
                try verifySplitLoraDir(allocator, io, dir, sub_name, sub_meta);
                verified_any_file = true;
            }
            if (!verified_any_file) {
                for ([_][]const u8{ "core", "coda" }) |sub_name| {
                    if (adapters.object.get(sub_name)) |sub_meta| {
                        try verifySplitLoraDir(allocator, io, dir, sub_name, sub_meta);
                    }
                }
            }
        },
    }
}

/// Removes `<model_dir>/.loop-download-tmp` if present; ignores missing directory.
pub fn removeStagedDir(io: std.Io, model_dir: []const u8) void {
    if (model_dir.len == 0 or !std.fs.path.isAbsolute(model_dir)) return;
    var root = std.Io.Dir.openDirAbsolute(io, model_dir, .{}) catch return;
    defer root.close(io);
    root.deleteTree(io, staged_subdir) catch {};
}

/// Deterministic content identity + human-readable version label extracted from a loop adapter manifest.
pub const ManifestIdentity = struct {
    fingerprint: [64]u8,
    version_buf: [64]u8 = @splat(0),
    version_len: u8 = 0,

    pub fn version(self: *const ManifestIdentity) []const u8 {
        return self.version_buf[0..self.version_len];
    }

    pub fn setVersion(self: *ManifestIdentity, text: []const u8) void {
        const n = @min(self.version_buf.len, text.len);
        @memcpy(self.version_buf[0..n], text[0..n]);
        self.version_len = @intCast(n);
    }
};

fn isHex64(s: []const u8) bool {
    if (s.len != 64) return false;
    for (s) |c| if (!std.ascii.isHex(c)) return false;
    return true;
}

fn lowerHex64(s: []const u8) ?[64]u8 {
    if (!isHex64(s)) return null;
    var out: [64]u8 = undefined;
    for (s, 0..) |c, i| out[i] = std.ascii.toLower(c);
    return out;
}

fn extractSplitSourceVersion(buf: []u8, o: std.json.ObjectMap) ?[]const u8 {
    const src_v = o.get("source") orelse return null;
    if (src_v != .object) return null;
    const src = src_v.object;
    const step = jsonU32(src.get("step"));
    if (src.get("run")) |rv| if (rv == .string and rv.string.len > 0) {
        if (step) |st| return std.fmt.bufPrint(buf, "{s}-{d:0>6}", .{ rv.string, st }) catch null;
        return std.fmt.bufPrint(buf, "{s}", .{rv.string}) catch null;
    };
    if (src.get("source")) |sv| if (sv == .string and sv.string.len > 0) {
        const raw = sv.string;
        // Extract e.g. "v41_graft_train/ckpt/step-000060/loop" -> "v41-000060"
        // or "r5a/ckpt/step-000300" -> "r5a-000300".
        var tag: []const u8 = "";
        const trimmed = std.mem.trimStart(u8, raw, "/");
        if (std.mem.indexOfAny(u8, trimmed, "_/")) |sep| {
            const head = trimmed[0..sep];
            if (head.len > 0 and head.len <= 16 and !std.mem.eql(u8, head, "workspace") and !std.mem.eql(u8, head, "ckpt")) {
                tag = head;
            }
        }
        if (std.mem.indexOf(u8, raw, "step-")) |idx| {
            const rest = raw[idx + "step-".len ..];
            var end: usize = 0;
            while (end < rest.len and std.ascii.isDigit(rest[end])) : (end += 1) {}
            if (end > 0) {
                if (tag.len > 0) return std.fmt.bufPrint(buf, "{s}-{s}", .{ tag, rest[0..end] }) catch null;
                return std.fmt.bufPrint(buf, "step-{s}", .{rest[0..end]}) catch null;
            }
        }
    };
    if (step) |st| return std.fmt.bufPrint(buf, "step-{d:0>6}", .{st}) catch null;
    return null;
}

/// Computes the deterministic content fingerprint and a clean version label from a manifest JSON buffer
/// (`loop_adapter_mlx.json` for `.qwen4_mlx`, `loop.json` for `.dsv41_loop`). Works identically on both
/// local `/loop` folders (including manually placed folders with no sidecar) and remote HF manifests.
pub fn manifestIdentityFromJson(
    allocator: std.mem.Allocator,
    format: AdapterFormat,
    manifest_json: []const u8,
    core_sha_fallback: ?[]const u8,
    coda_sha_fallback: ?[]const u8,
    catalog_hint: ?*const CatalogEntry,
) ?ManifestIdentity {
    const parsed = std.json.parseFromSlice(std.json.Value, allocator, manifest_json, .{}) catch return null;
    defer parsed.deinit();
    if (parsed.value != .object) return null;
    const o = parsed.value.object;

    var out: ManifestIdentity = .{ .fingerprint = @splat(0) };
    var vbuf: [64]u8 = undefined;

    switch (format) {
        .single_bundle => {
            const sha_v = o.get("sha256") orelse return null;
            if (sha_v != .string) return null;
            out.fingerprint = lowerHex64(sha_v.string) orelse return null;

            if (o.get("version")) |vv| if (vv == .string and vv.string.len > 0) {
                out.setVersion(vv.string);
                return out;
            };
            if (catalog_hint) |cat| if (std.ascii.eqlIgnoreCase(&out.fingerprint, &cat.fingerprint)) {
                out.setVersion(cat.version);
                return out;
            };
            if (o.get("source_schema")) |sv| if (sv == .string and sv.string.len > 0) {
                if (jsonPositiveU32(o.get("num_passes"))) |np| {
                    if (std.fmt.bufPrint(&vbuf, "{s}-t{d}", .{ sv.string, np })) |lbl| {
                        out.setVersion(lbl);
                        return out;
                    } else |_| {}
                }
            };
            out.setVersion(out.fingerprint[0..8]);
            return out;
        },
        .split_bundle => {
            const entry_v = o.get("entry_sha256") orelse return null;
            if (entry_v != .string or !isHex64(entry_v.string)) return null;

            var core_sha: []const u8 = core_sha_fallback orelse "";
            var coda_sha: []const u8 = coda_sha_fallback orelse "";
            if (o.get("adapters")) |ad_v| if (ad_v == .object) {
                if (ad_v.object.get("core")) |cv| if (cv == .object) {
                    if (cv.object.get("adapter_sha256")) |sv| if (sv == .string and isHex64(sv.string)) {
                        core_sha = sv.string;
                    };
                };
                if (ad_v.object.get("coda")) |cv| if (cv == .object) {
                    if (cv.object.get("adapter_sha256")) |sv| if (sv == .string and isHex64(sv.string)) {
                        coda_sha = sv.string;
                    };
                };
            };
            out.fingerprint = splitBundleFingerprint(entry_v.string, core_sha, coda_sha);

            if (o.get("version")) |vv| if (vv == .string and vv.string.len > 0) {
                out.setVersion(vv.string);
                return out;
            };
            if (catalog_hint) |cat| if (std.ascii.eqlIgnoreCase(&out.fingerprint, &cat.fingerprint)) {
                out.setVersion(cat.version);
                return out;
            };
            if (extractSplitSourceVersion(&vbuf, o)) |lbl| {
                out.setVersion(lbl);
                return out;
            }
            out.setVersion(out.fingerprint[0..8]);
            return out;
        },
    }
}

fn readAdapterConfigSha(allocator: std.mem.Allocator, io: std.Io, loop_dir: std.Io.Dir, sub_name: []const u8, out: *[64]u8) ?[]const u8 {
    var sub = loop_dir.openDir(io, sub_name, .{}) catch return null;
    defer sub.close(io);
    const raw = sub.readFileAlloc(io, "adapter_config.json", allocator, .limited(max_verify_json_bytes)) catch return null;
    defer allocator.free(raw);
    const parsed = std.json.parseFromSlice(std.json.Value, allocator, raw, .{}) catch return null;
    defer parsed.deinit();
    if (parsed.value != .object) return null;
    const sv = parsed.value.object.get("adapter_sha256") orelse return null;
    if (sv != .string) return null;
    out.* = lowerHex64(sv.string) orelse return null;
    return out[0..64];
}

/// Reads the installed `<model_dir>/loop/` adapter's deterministic content fingerprint and version label.
/// Always derives the fingerprint directly from the installed manifest (`loop.json` or `loop_adapter_mlx.json`)
/// so manually placed or pre-existing `/loop` folders without `.sushi-loop-meta.json` are fingerprinted too.
/// When `.sushi-loop-meta.json` exists AND its stored fingerprint matches the manifest's fingerprint, prefers
/// its recorded `version` (or short `revision`) label.
pub fn readInstalledInfo(
    allocator: std.mem.Allocator,
    io: std.Io,
    model_dir: []const u8,
    catalog_hint: ?*const CatalogEntry,
) ?ManifestIdentity {
    if (model_dir.len == 0) return null;
    var root = std.Io.Dir.cwd().openDir(io, model_dir, .{}) catch return null;
    defer root.close(io);
    var sub = root.openDir(io, baked_subdir, .{}) catch return null;
    defer sub.close(io);

    // The catalog's own format first, so a stray manifest of the other format never shadows the installed one.
    const order: [2]AdapterFormat = if (catalog_hint) |cat| switch (cat.format) {
        .single_bundle => .{ .single_bundle, .split_bundle },
        .split_bundle => .{ .split_bundle, .single_bundle },
    } else .{ .split_bundle, .single_bundle };
    var id: ManifestIdentity = blk: {
        for (order) |fmt| {
            const name = switch (fmt) {
                .split_bundle => "loop.json",
                .single_bundle => "loop_adapter_mlx.json",
            };
            if (sub.readFileAlloc(io, name, allocator, .limited(max_verify_json_bytes))) |raw| {
                defer allocator.free(raw);
                var core_buf: [64]u8 = undefined;
                var coda_buf: [64]u8 = undefined;
                const core_fb = if (fmt == .split_bundle) readAdapterConfigSha(allocator, io, sub, "core", &core_buf) else null;
                const coda_fb = if (fmt == .split_bundle) readAdapterConfigSha(allocator, io, sub, "coda", &coda_buf) else null;
                // An unreadable manifest of one format leaves the other to answer.
                if (manifestIdentityFromJson(allocator, fmt, raw, core_fb, coda_fb, catalog_hint)) |found| break :blk found;
            } else |_| {}
        }
        return null;
    };

    // Enrich version label from `.sushi-loop-meta.json` ONLY if its stored fingerprint matches the actual manifest.
    if (sub.readFileAlloc(io, meta_filename, allocator, .limited(64 * 1024))) |meta_raw| {
        defer allocator.free(meta_raw);
        if (std.json.parseFromSlice(std.json.Value, allocator, meta_raw, .{})) |mp| {
            defer mp.deinit();
            if (mp.value == .object) {
                const mo = mp.value.object;
                const fp_ok = if (mo.get("fingerprint")) |fv|
                    (fv == .string and std.ascii.eqlIgnoreCase(fv.string, &id.fingerprint))
                else
                    false;
                if (fp_ok) {
                    if (mo.get("version")) |vv| if (vv == .string and vv.string.len > 0) {
                        id.setVersion(vv.string);
                        return id;
                    };
                    if (mo.get("revision")) |rv| if (rv == .string and rv.string.len > 0) {
                        id.setVersion(rv.string[0..@min(8, rv.string.len)]);
                        return id;
                    };
                }
            }
        } else |_| {}
    } else |_| {}

    return id;
}

/// Writes `<dir_path>/.sushi-loop-meta.json` atomically (`tmp` + rename).
pub fn writeLoopMeta(
    allocator: std.mem.Allocator,
    io: std.Io,
    dir_path: []const u8,
    repo: []const u8,
    revision: ?[]const u8,
    fingerprint: []const u8,
    version: []const u8,
    installed_at: i64,
) !void {
    if (dir_path.len == 0 or !std.fs.path.isAbsolute(dir_path)) return error.InvalidModelPath;
    var out: std.Io.Writer.Allocating = .init(allocator);
    defer out.deinit();
    try std.json.Stringify.value(.{
        .repo = repo,
        .revision = revision,
        .fingerprint = fingerprint,
        .version = version,
        .installed_at = installed_at,
    }, .{}, &out.writer);
    try out.writer.writeByte('\n');

    var dir = try std.Io.Dir.openDirAbsolute(io, dir_path, .{});
    defer dir.close(io);
    try dir.writeFile(io, .{ .sub_path = meta_filename ++ ".tmp", .data = out.written() });
    errdefer dir.deleteFile(io, meta_filename ++ ".tmp") catch {};
    try dir.rename(meta_filename ++ ".tmp", dir, meta_filename, io);
}

/// Extracts the `X-Repo-Commit` header value from the final HTTP response block in `headers`, or null.
pub fn parseRepoCommitHeader(headers: []const u8) ?[]const u8 {
    var block_start: usize = 0;
    var pos: usize = 0;
    while (pos < headers.len) {
        const line_end = std.mem.indexOfScalarPos(u8, headers, pos, '\n') orelse headers.len;
        const line = std.mem.trimEnd(u8, headers[pos..line_end], "\r");
        if (std.ascii.startsWithIgnoreCase(line, "HTTP/")) block_start = pos;
        pos = if (line_end < headers.len) line_end + 1 else headers.len;
    }
    var lines = std.mem.splitScalar(u8, headers[block_start..], '\n');
    while (lines.next()) |raw_line| {
        const line = std.mem.trimEnd(u8, raw_line, "\r");
        const prefix = "x-repo-commit:";
        if (!std.ascii.startsWithIgnoreCase(line, prefix)) continue;
        const val = std.mem.trim(u8, line[prefix.len..], " \t");
        if (val.len >= 7 and val.len <= 64) {
            var ok = true;
            for (val) |c| if (!std.ascii.isHex(c)) {
                ok = false;
                break;
            };
            if (ok) return val;
        }
    }
    return null;
}

/// Whether every entry of `<root>/loop/` is macOS metadata (`.DS_Store`, `._*`) or a name an official adapter installs
/// (its files' top-level names, a manifest, the meta sidecar): what a fresh install may replace.
fn holdsOnlyAdapterFiles(io: std.Io, root: std.Io.Dir) bool {
    var dir = root.openDir(io, baked_subdir, .{ .iterate = true }) catch return false;
    defer dir.close(io);
    var it = dir.iterate();
    while (it.next(io) catch return false) |e| {
        if (!isAdapterFileName(e.name)) return false;
    }
    return true;
}

fn isAdapterFileName(name: []const u8) bool {
    if (std.mem.eql(u8, name, ".DS_Store") or std.mem.startsWith(u8, name, "._")) return true;
    if (std.mem.eql(u8, name, meta_filename)) return true;
    for (baked_manifests) |m| if (std.mem.eql(u8, name, m)) return true;
    for (official_catalog) |*entry| for (entry.files) |f| {
        const top = if (std.mem.indexOfScalar(u8, f.local_path, '/')) |i| f.local_path[0..i] else f.local_path;
        if (std.mem.eql(u8, name, top)) return true;
    };
    return false;
}

/// Atomically installs a verified `<model_dir>/.loop-download-tmp` into `<model_dir>/loop`.
/// - When `allow_replace == false` (fresh install): renames `.loop-download-tmp` -> `loop`,
///   cleaning up `.loop-download-tmp` on any failure (and succeeding idempotently if `loop` appeared concurrently).
///   A `loop` that holds no valid adapter and only adapter files or macOS metadata is replaced as an update is.
/// - When `allow_replace == true` (update): performs a rollback-safe swap:
///   `loop` -> `.loop-prev`, `.loop-download-tmp` -> `loop`, then removes `.loop-prev`.
///   If installing `.loop-download-tmp` -> `loop` fails, `.loop-prev` is restored back to `loop`.
pub fn installStagedDir(io: std.Io, model_dir: []const u8, allow_replace: bool) !void {
    if (model_dir.len == 0 or !std.fs.path.isAbsolute(model_dir)) return error.InvalidModelPath;
    var root = try std.Io.Dir.openDirAbsolute(io, model_dir, .{});
    defer root.close(io);
    errdefer root.deleteTree(io, staged_subdir) catch {};

    if (!allow_replace) {
        if (root.rename(staged_subdir, root, baked_subdir, io)) |_| return else |err| {
            if (hasBakedAdapter(io, model_dir)) {
                root.deleteTree(io, staged_subdir) catch {};
                return;
            }
            // A `loop/` with no adapter in it (only `.DS_Store`, or a corrupt manifest beside adapter files) is replaced
            // below; one holding anything else is the person's, and is left alone.
            if (err != error.DirNotEmpty or !holdsOnlyAdapterFiles(io, root)) return err;
        }
    }

    // Rollback-safe replacement of an existing `<model_dir>/loop`.
    root.deleteTree(io, prev_subdir) catch {};
    const moved_old = if (root.rename(baked_subdir, root, prev_subdir, io)) |_| true else |err| switch (err) {
        error.FileNotFound => false,
        else => return err,
    };
    root.rename(staged_subdir, root, baked_subdir, io) catch |err| {
        if (moved_old) root.rename(prev_subdir, root, baked_subdir, io) catch {};
        return err;
    };
    if (moved_old) root.deleteTree(io, prev_subdir) catch {};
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

    for ([_][]const u8{ "0", "0.94", "0.9499", "0.9995", "0.9855", "0.999999999", "-0.01", "1.001", "1.01", "2", "nan", "inf", "x", "" }) |bad| {
        i = 0;
        const r = parseOption(&spec, &.{ "--loop-exit-cos", bad }, &i).?.refused;
        try testing.expectEqualStrings("--loop-exit-cos", r.name);
        try testing.expectEqualStrings(bad, r.got);
    }
    i = 0;
    try testing.expect(parseOption(&spec, &.{"--loop-exit-cos"}, &i) == null);

    // `--loop-exit-cos 1` records `exit_cos_given = true` (off) so non-loop arches and missing-`--loop` refusals see it.
    spec = .{};
    i = 0;
    try testing.expectEqual(Parsed.applied, parseOption(&spec, &.{ "--loop-exit-cos", "1" }, &i).?);
    try testing.expectEqual(@as(f32, 1.0), spec.exit_cos);
    try testing.expect(spec.exit_cos_given and spec.anyFlagGiven());
    try testing.expectEqualStrings("--loop-exit-cos", spec.firstFlagName().?);

    i = 0;
    try testing.expectEqual(Parsed.applied, parseOption(&spec, &.{ "--loop-exit-cos", "0.999" }, &i).?);
    try testing.expectEqual(@as(f32, @floatCast(@as(f64, 0.999))), spec.exit_cos);
    try testing.expect(spec.exit_cos_given and spec.anyFlagGiven());
    try testing.expectEqualStrings("--loop-exit-cos", spec.firstFlagName().?);

    i = 0;
    try testing.expectEqual(Parsed.applied, parseOption(&spec, &.{ "--loop-exit-cos", "0.98" }, &i).?);
    try testing.expectEqual(@as(f32, @floatCast(@as(f64, 0.98))), spec.exit_cos);

    i = 0;
    try testing.expectEqual(Parsed.applied, parseOption(&spec, &.{ "--loop-exit-cos", "0.95" }, &i).?);
    try testing.expectEqual(@as(f32, @floatCast(@as(f64, 0.95))), spec.exit_cos);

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
    try expectError(error.LoopManifestMissing, resolveDir(a, io, root, root));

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

fn minimalSafetensors(allocator: std.mem.Allocator, body: []const u8) ![]u8 {
    const hdr = "{}";
    const buf = try allocator.alloc(u8, 8 + hdr.len + body.len);
    std.mem.writeInt(u64, buf[0..8], hdr.len, .little);
    @memcpy(buf[8 .. 8 + hdr.len], hdr);
    @memcpy(buf[8 + hdr.len ..], body);
    return buf;
}

fn sha256Hex(data: []const u8) [64]u8 {
    var d: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(data, &d, .{});
    return std.fmt.bytesToHex(d, .lower);
}

test "loop spec: official catalog matches exact arch + layer + hidden geometry and rejects mismatches" {
    if (catalogEntryFor("qwen4_moe", 40, 2048)) |qwen_moe| {
        try testing.expectEqualStrings("sliderforthewin/Looped-Qwen4-35B-A3B", qwen_moe.repo);
        try testing.expectEqual(@as(u64, 23_924_759), qwen_moe.approx_bytes);
        try testing.expectEqual(@as(usize, 3), qwen_moe.files.len);
        try testing.expect(qwen_moe.files[2].optional);
        try testing.expectEqualStrings("folded_trunk.safetensors", qwen_moe.files[2].local_path);
        try testing.expectEqual(qwen_moe, catalogEntryFor("qwen4_moe_text", 40, 2048).?);
    }
    if (catalogEntryFor("qwen4_exp", 48, 2560)) |qwen_exp| {
        try testing.expectEqualStrings("sliderforthewin/Looped-Qwen3.8-Flash-Next", qwen_exp.repo);
        try testing.expectEqual(@as(u64, 157_095_622), qwen_exp.approx_bytes);
        try testing.expectEqual(@as(usize, 3), qwen_exp.files.len);
        try testing.expect(qwen_exp.files[2].optional);
        try testing.expectEqualStrings("folded_trunk.safetensors", qwen_exp.files[2].local_path);
        try testing.expectEqual(qwen_exp, catalogEntryFor("qwen4_exp_text", 48, 2560).?);
    }
    if (catalogEntryFor("deepseek_v41", 40, 5120)) |dsv41| {
        try testing.expectEqualStrings("sliderforthewin/Looped-DeepSeek-V4.1-Flash", dsv41.repo);
        try testing.expectEqual(@as(u64, 125_976_981), dsv41.approx_bytes);
        try testing.expectEqual(@as(usize, 8), dsv41.files.len);
        try testing.expect(dsv41.files[6].optional);
        try testing.expectEqualStrings("folded_trunk.safetensors", dsv41.files[6].local_path);
        try testing.expect(dsv41.files[7].optional);
        try testing.expectEqualStrings("folded_dspark.safetensors", dsv41.files[7].local_path);
        const computed = splitBundleFingerprint(
            "43b2cfce02f110b6c94ccb67b1bae4610973c45cc4c176c4ae0c6c627c8df251",
            "c9e819bbc5da53267afc221b971edd38e34d9fa1f6a49cbbb48f27ea54c1facd",
            "83e16cf07321d0af1a066a51c054f05f4cdd4d52ac6a8dcf9422a08eb7227cd2",
        );
        try testing.expectEqualSlices(u8, &computed, &dsv41.fingerprint);
    }

    // Wrong layer count, wrong hidden size, or unsupported architecture must return null.
    try testing.expect(catalogEntryFor("qwen4_moe", 48, 2048) == null);
    try testing.expect(catalogEntryFor("qwen4_moe", 40, 2560) == null);
    try testing.expect(catalogEntryFor("qwen4_exp", 48, 4096) == null);
    try testing.expect(catalogEntryFor("qwen4_exp", 40, 2560) == null);
    try testing.expect(catalogEntryFor("deepseek_v41", 40, 2560) == null);
    try testing.expect(catalogEntryFor("deepseek_v41", 32, 5120) == null);
    try testing.expect(catalogEntryFor("glm5_next", 45, 4096) == null);
    try testing.expect(catalogEntryFor("", 0, 0) == null);

    // Every catalog file path must be safe relative.
    for (official_catalog) |e| {
        for (e.files) |f| {
            try testing.expect(safeRelativePath(f.remote_path));
            try testing.expect(safeRelativePath(f.local_path));
        }
    }
    try testing.expect(!safeRelativePath(""));
    try testing.expect(!safeRelativePath("/etc/passwd"));
    try testing.expect(!safeRelativePath("../escape"));
    try testing.expect(!safeRelativePath("a/../b"));
    try testing.expect(!safeRelativePath("a\\b"));
}

test "loop spec: verifyStagedDir validates qwen4 SHA-256 and geometry, rejects corrupt files, and installStagedDir atomically enables hasBakedAdapter" {
    const a = testing.allocator;
    const io = testing.io;
    const entry = catalogEntryFor("qwen4_moe", 40, 2048) orelse return error.SkipZigTest;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = root_buf[0..try tmp.dir.realPath(io, &root_buf)];
    const staged = try std.fs.path.join(a, &.{ root, staged_subdir });
    defer a.free(staged);

    const st_bytes = try minimalSafetensors(a, "weights-qwen4");
    defer a.free(st_bytes);
    const sha = sha256Hex(st_bytes);

    try tmp.dir.createDirPath(io, staged_subdir);
    try tmp.dir.writeFile(io, .{ .sub_path = staged_subdir ++ "/loop_adapter_mlx.safetensors", .data = st_bytes });
    const manifest = try std.fmt.allocPrint(a, "{{\"format\":\"mlx_serve_looped_qwen4_exp_v1\",\"sha256\":\"{s}\",\"num_passes\":3,\"core_start\":12,\"core_end\":28,\"hidden_size\":2048}}", .{&sha});
    defer a.free(manifest);
    try tmp.dir.writeFile(io, .{ .sub_path = staged_subdir ++ "/loop_adapter_mlx.json", .data = manifest });

    // Valid staged bundle verifies cleanly, and hasBakedAdapter is still false until atomic install.
    try verifyStagedDir(a, io, staged, entry);
    try testing.expect(!hasBakedAdapter(io, root));

    // Corrupt weights fail checksum verification; cleanup removes .loop-download-tmp and leaves hasBakedAdapter false.
    var corrupt = try a.dupe(u8, st_bytes);
    defer a.free(corrupt);
    corrupt[corrupt.len - 1] ^= 0xFF;
    try tmp.dir.writeFile(io, .{ .sub_path = staged_subdir ++ "/loop_adapter_mlx.safetensors", .data = corrupt });
    try expectError(error.ChecksumMismatch, verifyStagedDir(a, io, staged, entry));

    // Truncated safetensors fails InvalidSafetensors.
    try tmp.dir.writeFile(io, .{ .sub_path = staged_subdir ++ "/loop_adapter_mlx.safetensors", .data = "tiny" });
    try expectError(error.InvalidSafetensors, verifyStagedDir(a, io, staged, entry));

    // Geometry mismatch (wrong hidden_size) fails GeometryMismatch.
    try tmp.dir.writeFile(io, .{ .sub_path = staged_subdir ++ "/loop_adapter_mlx.safetensors", .data = st_bytes });
    const bad_geom = try std.fmt.allocPrint(a, "{{\"format\":\"mlx_serve_looped_qwen4_exp_v1\",\"sha256\":\"{s}\",\"num_passes\":3,\"core_start\":12,\"core_end\":28,\"hidden_size\":2560}}", .{&sha});
    defer a.free(bad_geom);
    try tmp.dir.writeFile(io, .{ .sub_path = staged_subdir ++ "/loop_adapter_mlx.json", .data = bad_geom });
    try expectError(error.GeometryMismatch, verifyStagedDir(a, io, staged, entry));

    // Cleanup removes staged dir without touching loop/.
    removeStagedDir(io, root);
    try expectError(error.FileNotFound, tmp.dir.openDir(io, staged_subdir, .{}));
    try testing.expect(!hasBakedAdapter(io, root));

    // Re-stage valid bundle and atomically swap into place: hasBakedAdapter flips false -> true!
    try tmp.dir.createDirPath(io, staged_subdir);
    try tmp.dir.writeFile(io, .{ .sub_path = staged_subdir ++ "/loop_adapter_mlx.safetensors", .data = st_bytes });
    try tmp.dir.writeFile(io, .{ .sub_path = staged_subdir ++ "/loop_adapter_mlx.json", .data = manifest });
    try verifyStagedDir(a, io, staged, entry);
    try installStagedDir(io, root, false);
    try testing.expect(hasBakedAdapter(io, root));
    try expectError(error.FileNotFound, tmp.dir.openDir(io, staged_subdir, .{}));
}

test "loop spec: verifyStagedDir validates deepseek_v41 entry_sha256 and core/coda adapter_sha256" {
    const a = testing.allocator;
    const io = testing.io;
    const entry = catalogEntryFor("deepseek_v41", 40, 5120) orelse return error.SkipZigTest;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = root_buf[0..try tmp.dir.realPath(io, &root_buf)];
    const staged = try std.fs.path.join(a, &.{ root, staged_subdir });
    defer a.free(staged);

    const entry_st = try minimalSafetensors(a, "entry-data");
    defer a.free(entry_st);
    const core_st = try minimalSafetensors(a, "core-data");
    defer a.free(core_st);
    const coda_st = try minimalSafetensors(a, "coda-data");
    defer a.free(coda_st);
    const entry_sha = sha256Hex(entry_st);
    const core_sha = sha256Hex(core_st);
    const coda_sha = sha256Hex(coda_st);

    try tmp.dir.createDirPath(io, staged_subdir ++ "/core");
    try tmp.dir.createDirPath(io, staged_subdir ++ "/coda");
    try tmp.dir.writeFile(io, .{ .sub_path = staged_subdir ++ "/entry.safetensors", .data = entry_st });
    try tmp.dir.writeFile(io, .{ .sub_path = staged_subdir ++ "/core/adapter.safetensors", .data = core_st });
    try tmp.dir.writeFile(io, .{ .sub_path = staged_subdir ++ "/coda/adapter.safetensors", .data = coda_st });

    const loop_json = try std.fmt.allocPrint(a, "{{\"format\":\"sushi-dsv41-loop-v1\",\"core\":[24,32],\"passes\":3,\"hidden\":5120,\"entry_sha256\":\"{s}\",\"adapters\":{{\"core\":{{\"adapter_sha256\":\"{s}\"}},\"coda\":{{\"adapter_sha256\":\"{s}\"}}}}}}", .{ &entry_sha, &core_sha, &coda_sha });
    defer a.free(loop_json);
    const core_cfg = try std.fmt.allocPrint(a, "{{\"adapter_sha256\":\"{s}\"}}", .{&core_sha});
    defer a.free(core_cfg);
    const coda_cfg = try std.fmt.allocPrint(a, "{{\"adapter_sha256\":\"{s}\"}}", .{&coda_sha});
    defer a.free(coda_cfg);

    try tmp.dir.writeFile(io, .{ .sub_path = staged_subdir ++ "/loop.json", .data = loop_json });
    try tmp.dir.writeFile(io, .{ .sub_path = staged_subdir ++ "/core/adapter_config.json", .data = core_cfg });
    try tmp.dir.writeFile(io, .{ .sub_path = staged_subdir ++ "/coda/adapter_config.json", .data = coda_cfg });

    try verifyStagedDir(a, io, staged, entry);

    // Mid-push HF version skew (loop.json expects a different core adapter_sha256 than core/adapter_config.json) fails ChecksumMismatch.
    const skew_json = try std.fmt.allocPrint(a, "{{\"format\":\"sushi-dsv41-loop-v1\",\"core\":[24,32],\"passes\":3,\"hidden\":5120,\"entry_sha256\":\"{s}\",\"adapters\":{{\"core\":{{\"adapter_sha256\":\"0000000000000000000000000000000000000000000000000000000000000000\"}},\"coda\":{{\"adapter_sha256\":\"{s}\"}}}}}}", .{ &entry_sha, &coda_sha });
    defer a.free(skew_json);
    try tmp.dir.writeFile(io, .{ .sub_path = staged_subdir ++ "/loop.json", .data = skew_json });
    try expectError(error.ChecksumMismatch, verifyStagedDir(a, io, staged, entry));

    // Malformed adapter_sha256 in loop.json fails InvalidManifest.
    const bad_hex_json = try std.fmt.allocPrint(a, "{{\"format\":\"sushi-dsv41-loop-v1\",\"core\":[24,32],\"passes\":3,\"hidden\":5120,\"entry_sha256\":\"{s}\",\"adapters\":{{\"core\":{{\"adapter_sha256\":\"not-hex\"}},\"coda\":{{\"adapter_sha256\":\"{s}\"}}}}}}", .{ &entry_sha, &coda_sha });
    defer a.free(bad_hex_json);
    try tmp.dir.writeFile(io, .{ .sub_path = staged_subdir ++ "/loop.json", .data = bad_hex_json });
    try expectError(error.InvalidManifest, verifyStagedDir(a, io, staged, entry));

    // Empty `"adapters": {}` must NOT silently skip downloaded core/coda LoRA files.
    const empty_adapters_json = try std.fmt.allocPrint(a, "{{\"format\":\"sushi-dsv41-loop-v1\",\"core\":[24,32],\"passes\":3,\"hidden\":5120,\"entry_sha256\":\"{s}\",\"adapters\":{{}}}}", .{&entry_sha});
    defer a.free(empty_adapters_json);
    try tmp.dir.writeFile(io, .{ .sub_path = staged_subdir ++ "/loop.json", .data = empty_adapters_json });
    try expectError(error.InvalidManifest, verifyStagedDir(a, io, staged, entry));

    // Oversized loop.json (> max_verify_json_bytes) maps StreamTooLong -> InvalidManifest (not MissingFile).
    const huge = try a.alloc(u8, max_verify_json_bytes + 16);
    defer a.free(huge);
    @memset(huge, ' ');
    try tmp.dir.writeFile(io, .{ .sub_path = staged_subdir ++ "/loop.json", .data = huge });
    try expectError(error.InvalidManifest, verifyStagedDir(a, io, staged, entry));

    // Restore valid loop.json; corrupting coda/adapter.safetensors must fail ChecksumMismatch!
    try tmp.dir.writeFile(io, .{ .sub_path = staged_subdir ++ "/loop.json", .data = loop_json });
    var bad_coda = try a.dupe(u8, coda_st);
    defer a.free(bad_coda);
    bad_coda[bad_coda.len - 1] ^= 0x55;
    try tmp.dir.writeFile(io, .{ .sub_path = staged_subdir ++ "/coda/adapter.safetensors", .data = bad_coda });
    try expectError(error.ChecksumMismatch, verifyStagedDir(a, io, staged, entry));

    // Restoring coda and installing makes hasBakedAdapter flip to true.
    try tmp.dir.writeFile(io, .{ .sub_path = staged_subdir ++ "/coda/adapter.safetensors", .data = coda_st });
    try verifyStagedDir(a, io, staged, entry);
    try installStagedDir(io, root, false);
    try testing.expect(hasBakedAdapter(io, root));
}

test "loop spec: fingerprint and version extraction detect older manual /loop installs and support rollback-safe atomic update swaps" {
    const a = testing.allocator;
    const io = testing.io;
    const ds_entry = catalogEntryFor("deepseek_v41", 40, 5120) orelse return error.SkipZigTest;
    const qwen_entry = catalogEntryFor("qwen4_moe", 40, 2048) orelse return error.SkipZigTest;

    // 1. DSv4.1: pre-existing manual r5a-000300 folder (no .sushi-loop-meta.json) has distinct fingerprint from v41-000060.
    const old_ds_json =
        \\{"format":"sushi-dsv41-loop-v1","core":[24,36],"passes":3,"hidden":5120,
        \\"entry_sha256":"1111111111111111111111111111111111111111111111111111111111111111",
        \\"adapters":{"core":{"adapter_sha256":"2222222222222222222222222222222222222222222222222222222222222222"},
        \\"coda":{"adapter_sha256":"3333333333333333333333333333333333333333333333333333333333333333"}},
        \\"source":{"run":"r5a","step":300}}
    ;
    const old_id = manifestIdentityFromJson(a, .split_bundle, old_ds_json, null, null, ds_entry).?;
    try testing.expectEqualStrings("r5a-000300", old_id.version());
    try testing.expect(!std.mem.eql(u8, &old_id.fingerprint, &ds_entry.fingerprint));

    // Official v41-000060 manifest matches built-in Tier 1 catalog fingerprint and version.
    const new_ds_json =
        \\{"format":"sushi-dsv41-loop-v1","core":[24,36],"passes":3,"hidden":5120,
        \\"entry_sha256":"43b2cfce02f110b6c94ccb67b1bae4610973c45cc4c176c4ae0c6c627c8df251",
        \\"adapters":{"core":{"adapter_sha256":"c9e819bbc5da53267afc221b971edd38e34d9fa1f6a49cbbb48f27ea54c1facd"},
        \\"coda":{"adapter_sha256":"83e16cf07321d0af1a066a51c054f05f4cdd4d52ac6a8dcf9422a08eb7227cd2"}},
        \\"source":{"source":"v41_graft_train/ckpt/step-000060/loop","step":60}}
    ;
    const new_id = manifestIdentityFromJson(a, .split_bundle, new_ds_json, null, null, ds_entry).?;
    try testing.expectEqualStrings("v41-000060", new_id.version());
    try testing.expectEqualSlices(u8, &ds_entry.fingerprint, &new_id.fingerprint);

    // 2. Qwen4: matching official sha256 yields built-in version; different sha256 yields distinct fingerprint.
    const qwen_official =
        \\{"format":"mlx_serve_looped_qwen4_exp_v1","sha256":"c589e2b94a15703f52f79410dc7d0029502c104d46b4e9c2e6e691ca350ac8fc","num_passes":3,"core_start":12,"core_end":28,"hidden_size":2048}
    ;
    const q_id = manifestIdentityFromJson(a, .single_bundle, qwen_official, null, null, qwen_entry).?;
    try testing.expectEqualStrings("v1.0-t3", q_id.version());
    try testing.expectEqualSlices(u8, &qwen_entry.fingerprint, &q_id.fingerprint);

    // 3. Local folder with `.sushi-loop-meta.json` + rollback-safe atomic update swap.
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = root_buf[0..try tmp.dir.realPath(io, &root_buf)];
    const loop_dir = try std.fs.path.join(a, &.{ root, baked_subdir });
    defer a.free(loop_dir);
    const staged_dir = try std.fs.path.join(a, &.{ root, staged_subdir });
    defer a.free(staged_dir);

    // Plant old manual /loop (v1)
    try tmp.dir.createDirPath(io, baked_subdir);
    const old_st = try minimalSafetensors(a, "old-qwen-weights");
    defer a.free(old_st);
    const old_sha = sha256Hex(old_st);
    const old_m = try std.fmt.allocPrint(a, "{{\"format\":\"mlx_serve_looped_qwen4_exp_v1\",\"sha256\":\"{s}\",\"num_passes\":3,\"core_start\":12,\"core_end\":28,\"hidden_size\":2048}}", .{&old_sha});
    defer a.free(old_m);
    try tmp.dir.writeFile(io, .{ .sub_path = baked_subdir ++ "/loop_adapter_mlx.json", .data = old_m });
    try tmp.dir.writeFile(io, .{ .sub_path = baked_subdir ++ "/loop_adapter_mlx.safetensors", .data = old_st });

    const info_before = readInstalledInfo(a, io, root, qwen_entry).?;
    try testing.expectEqualSlices(u8, &old_sha, &info_before.fingerprint);
    try testing.expectEqualStrings(old_sha[0..8], info_before.version());

    // Write matching .sushi-loop-meta.json -> version label comes from sidecar.
    try writeLoopMeta(a, io, loop_dir, qwen_entry.repo, "deadbeef1234", &old_sha, "v0.9-beta", 1_700_000_000);
    const info_meta = readInstalledInfo(a, io, root, qwen_entry).?;
    try testing.expectEqualStrings("v0.9-beta", info_meta.version());

    // Corrupt staged update fails verification; existing /loop stays 100% untouched!
    try tmp.dir.createDirPath(io, staged_subdir);
    const new_st = try minimalSafetensors(a, "new-qwen-weights-v2");
    defer a.free(new_st);
    const new_sha = sha256Hex(new_st);
    const new_m = try std.fmt.allocPrint(a, "{{\"format\":\"mlx_serve_looped_qwen4_exp_v1\",\"sha256\":\"{s}\",\"num_passes\":3,\"core_start\":12,\"core_end\":28,\"hidden_size\":2048}}", .{&new_sha});
    defer a.free(new_m);
    try tmp.dir.writeFile(io, .{ .sub_path = staged_subdir ++ "/loop_adapter_mlx.json", .data = new_m });
    try tmp.dir.writeFile(io, .{ .sub_path = staged_subdir ++ "/loop_adapter_mlx.safetensors", .data = old_st }); // wrong bytes!
    try expectError(error.ChecksumMismatch, verifyStagedDir(a, io, staged_dir, qwen_entry));
    removeStagedDir(io, root);
    // Old /loop is still intact with old_sha and v0.9-beta!
    const still_old = readInstalledInfo(a, io, root, qwen_entry).?;
    try testing.expectEqualSlices(u8, &old_sha, &still_old.fingerprint);
    try testing.expectEqualStrings("v0.9-beta", still_old.version());

    // Valid staged update + sidecar + rollback-safe swap replaces /loop cleanly and removes .loop-prev!
    try tmp.dir.createDirPath(io, staged_subdir);
    try tmp.dir.writeFile(io, .{ .sub_path = staged_subdir ++ "/loop_adapter_mlx.json", .data = new_m });
    try tmp.dir.writeFile(io, .{ .sub_path = staged_subdir ++ "/loop_adapter_mlx.safetensors", .data = new_st });
    try verifyStagedDir(a, io, staged_dir, qwen_entry);
    try writeLoopMeta(a, io, staged_dir, qwen_entry.repo, "cafebabe9999", &new_sha, "v2.0-t3", 1_700_000_500);
    try installStagedDir(io, root, true);
    try testing.expect(hasBakedAdapter(io, root));
    try expectError(error.FileNotFound, tmp.dir.openDir(io, staged_subdir, .{}));
    try expectError(error.FileNotFound, tmp.dir.openDir(io, prev_subdir, .{}));
    const after_swap = readInstalledInfo(a, io, root, qwen_entry).?;
    try testing.expectEqualSlices(u8, &new_sha, &after_swap.fingerprint);
    try testing.expectEqualStrings("v2.0-t3", after_swap.version());

    // 4. parseRepoCommitHeader reads X-Repo-Commit from the final HTTP response block.
    const hdrs = "HTTP/1.1 302 Found\r\nX-Repo-Commit: aaaaaaa\r\n\r\nHTTP/2 200\r\ncontent-type: application/json\r\nx-repo-commit: d5e365f06811171207f852a415678db3db4d2b28\r\n\r\n";
    try testing.expectEqualStrings("d5e365f06811171207f852a415678db3db4d2b28", parseRepoCommitHeader(hdrs).?);
    try testing.expect(parseRepoCommitHeader("HTTP/2 200\r\nx-repo-commit: not-hex!\r\n") == null);
}

test "loop spec: an empty, unparseable or adapter-less loop folder never wedges install, and the catalog's format is read first" {
    const io = testing.io;
    const a = testing.allocator;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = root_buf[0..try tmp.dir.realPath(io, &root_buf)];
    const loop_dir = try std.fs.path.join(a, &.{ root, baked_subdir });
    defer a.free(loop_dir);
    const sha = "abababababababababababababababababababababababababababababababab";
    const valid = "{\"sha256\":\"" ++ sha ++ "\"}";

    // (a) A 0-byte, unparseable or non-object manifest is no adapter.
    try tmp.dir.createDirPath(io, baked_subdir);
    for ([_][]const u8{ "", "  \n", "not json{", "{\"sha256\":", "[1]" }) |body| {
        try tmp.dir.writeFile(io, .{ .sub_path = baked_subdir ++ "/loop_adapter_mlx.json", .data = body });
        try testing.expect(!hasBakedAdapter(io, root));
        try testing.expect(findManifest(io, loop_dir) == null);
    }
    try tmp.dir.writeFile(io, .{ .sub_path = baked_subdir ++ "/loop_adapter_mlx.json", .data = "{}" });
    try testing.expect(hasBakedAdapter(io, root));

    // (b) A fresh install replaces a `loop/` holding no adapter (only macOS metadata) instead of failing DirNotEmpty;
    // one holding a file no adapter installs is left alone.
    try tmp.dir.deleteTree(io, baked_subdir);
    try tmp.dir.createDirPath(io, baked_subdir);
    try tmp.dir.writeFile(io, .{ .sub_path = baked_subdir ++ "/.DS_Store", .data = "x" });
    try tmp.dir.writeFile(io, .{ .sub_path = baked_subdir ++ "/notes.txt", .data = "mine" });
    try tmp.dir.createDirPath(io, staged_subdir);
    try tmp.dir.writeFile(io, .{ .sub_path = staged_subdir ++ "/loop_adapter_mlx.json", .data = valid });
    try expectError(error.DirNotEmpty, installStagedDir(io, root, false));
    _ = try tmp.dir.statFile(io, baked_subdir ++ "/notes.txt", .{});
    try expectError(error.FileNotFound, tmp.dir.statFile(io, staged_subdir, .{}));
    try tmp.dir.deleteFile(io, baked_subdir ++ "/notes.txt");
    try tmp.dir.createDirPath(io, staged_subdir);
    try tmp.dir.writeFile(io, .{ .sub_path = staged_subdir ++ "/loop_adapter_mlx.json", .data = valid });
    try installStagedDir(io, root, false);
    try testing.expect(hasBakedAdapter(io, root));
    try expectError(error.FileNotFound, tmp.dir.statFile(io, baked_subdir ++ "/.DS_Store", .{}));
    try expectError(error.FileNotFound, tmp.dir.statFile(io, staged_subdir, .{}));
    try expectError(error.FileNotFound, tmp.dir.statFile(io, prev_subdir, .{}));
    // A fresh install over an installed adapter keeps it and drops the staged copy.
    try tmp.dir.createDirPath(io, staged_subdir);
    try tmp.dir.writeFile(io, .{ .sub_path = staged_subdir ++ "/loop_adapter_mlx.json", .data = "{\"sha256\":\"" ++ "cdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcd" ++ "\"}" });
    try installStagedDir(io, root, false);
    try expectError(error.FileNotFound, tmp.dir.statFile(io, staged_subdir, .{}));

    // (c) A stray `loop.json` beside the single-bundle manifest does not shadow it for a single-bundle catalog entry.
    try tmp.dir.writeFile(io, .{ .sub_path = baked_subdir ++ "/loop.json", .data = "{}" });
    const entry: CatalogEntry = .{
        .model_types = &.{"single_arch"},
        .num_hidden_layers = 4,
        .hidden_size = 64,
        .repo = "org/adapter",
        .approx_bytes = 1,
        .format = .single_bundle,
        .manifest_format = "single_v1",
        .manifest_remote_path = "loop_adapter_mlx.json",
        .version = "v1",
        .fingerprint = "efefefefefefefefefefefefefefefefefefefefefefefefefefefefefefefef".*,
        .files = &.{},
    };
    const info = readInstalledInfo(a, io, root, &entry) orelse return error.TestExpectedInstalledInfo;
    try testing.expectEqualStrings(sha, &info.fingerprint);
    // With no catalog hint, the unreadable stray `loop.json` leaves the single-bundle manifest to answer.
    const unhinted = readInstalledInfo(a, io, root, null) orelse return error.TestExpectedInstalledInfo;
    try testing.expectEqualStrings(sha, &unhinted.fingerprint);

    // (d) Oversized (>16 KiB) corrupt manifests are rejected by hasBakedAdapter and repaired by installStagedDir,
    // while oversized (>16 KiB, <=1 MiB) valid JSON manifests still parse as present.
    const big_corrupt = try a.alloc(u8, max_probe_manifest_bytes + 512);
    defer a.free(big_corrupt);
    @memset(big_corrupt, 'x');
    try tmp.dir.deleteTree(io, baked_subdir);
    try tmp.dir.createDirPath(io, baked_subdir);
    try tmp.dir.writeFile(io, .{ .sub_path = baked_subdir ++ "/loop.json", .data = big_corrupt });
    try testing.expect(!hasBakedAdapter(io, root));
    try tmp.dir.createDirPath(io, staged_subdir);
    try tmp.dir.writeFile(io, .{ .sub_path = staged_subdir ++ "/loop_adapter_mlx.json", .data = valid });
    try installStagedDir(io, root, false);
    try testing.expect(hasBakedAdapter(io, root));

    // A >16 KiB valid JSON object is accepted; >1 MiB is rejected.
    const big_valid = try a.alloc(u8, max_probe_manifest_bytes + 128);
    defer a.free(big_valid);
    @memset(big_valid, ' ');
    big_valid[0] = '{';
    big_valid[big_valid.len - 1] = '}';
    try tmp.dir.deleteTree(io, baked_subdir);
    try tmp.dir.createDirPath(io, baked_subdir);
    try tmp.dir.writeFile(io, .{ .sub_path = baked_subdir ++ "/loop.json", .data = big_valid });
    try testing.expect(hasBakedAdapter(io, root));

    const over_cap = try a.alloc(u8, max_manifest_bytes + 16);
    defer a.free(over_cap);
    @memset(over_cap, ' ');
    over_cap[0] = '{';
    over_cap[over_cap.len - 1] = '}';
    try tmp.dir.writeFile(io, .{ .sub_path = baked_subdir ++ "/loop.json", .data = over_cap });
    try testing.expect(!hasBakedAdapter(io, root));

    // Deeply nested corrupt JSON (exhausting the 4 KiB stack validator scratch) is still rejected.
    var deep: [5000]u8 = undefined;
    @memset(&deep, '{');
    try tmp.dir.writeFile(io, .{ .sub_path = baked_subdir ++ "/loop.json", .data = &deep });
    try testing.expect(!hasBakedAdapter(io, root));

    // Digit-only `--loop-depth` rejects `+N` and `N_N`.
    try testing.expectEqual(@as(?u32, 3), parseDepth("3"));
    try testing.expectEqual(@as(?u32, null), parseDepth("+3"));
    try testing.expectEqual(@as(?u32, null), parseDepth("0_3"));
}

test "loop spec: optional CatalogFile is skipped when absent, validated when present, and rejected when truncated" {
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = root_buf[0..try tmp.dir.realPath(io, &root_buf)];

    const opt_files = [_]CatalogFile{
        .{ .remote_path = "loop_adapter_mlx.json", .local_path = "loop_adapter_mlx.json" },
        .{ .remote_path = "loop_adapter_mlx.safetensors", .local_path = "loop_adapter_mlx.safetensors" },
        .{ .remote_path = "folded_trunk.safetensors", .local_path = "folded_trunk.safetensors", .optional = true },
    };
    const st_hdr = "{}";
    var st_buf: [8 + st_hdr.len]u8 = undefined;
    std.mem.writeInt(u64, st_buf[0..8], st_hdr.len, .little);
    @memcpy(st_buf[8..], st_hdr);
    var sha: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(&st_buf, &sha, .{});
    const sha_hex = std.fmt.bytesToHex(sha, .lower);
    const manifest = try std.fmt.allocPrint(
        a,
        "{{\"format\":\"opt-v1\",\"num_passes\":2,\"core_start\":2,\"core_end\":4,\"hidden_size\":64,\"sha256\":\"{s}\"}}",
        .{&sha_hex},
    );
    defer a.free(manifest);

    try tmp.dir.createDirPath(io, staged_subdir);
    try tmp.dir.writeFile(io, .{ .sub_path = staged_subdir ++ "/loop_adapter_mlx.json", .data = manifest });
    try tmp.dir.writeFile(io, .{ .sub_path = staged_subdir ++ "/loop_adapter_mlx.safetensors", .data = &st_buf });

    const staged = try std.fs.path.join(a, &.{ root, staged_subdir });
    defer a.free(staged);
    const entry: CatalogEntry = .{
        .model_types = &.{"opt_arch"},
        .num_hidden_layers = 8,
        .hidden_size = 64,
        .repo = "org/opt",
        .approx_bytes = 10,
        .format = .single_bundle,
        .manifest_format = "opt-v1",
        .manifest_remote_path = "loop_adapter_mlx.json",
        .version = "v1",
        .fingerprint = sha_hex,
        .files = &opt_files,
    };

    // Absent optional file passes cleanly.
    try verifyStagedDir(a, io, staged, &entry);

    // Valid optional safetensors file (both empty and with tensor payload) passes cleanly.
    try tmp.dir.writeFile(io, .{ .sub_path = staged_subdir ++ "/folded_trunk.safetensors", .data = &st_buf });
    try verifyStagedDir(a, io, staged, &entry);

    const ten_hdr = "{\"w\":{\"dtype\":\"U16\",\"shape\":[2],\"data_offsets\":[0,4]}}";
    var ten_ok: [8 + ten_hdr.len + 4]u8 = @splat(0);
    std.mem.writeInt(u64, ten_ok[0..8], ten_hdr.len, .little);
    @memcpy(ten_ok[8 .. 8 + ten_hdr.len], ten_hdr);
    try tmp.dir.writeFile(io, .{ .sub_path = staged_subdir ++ "/folded_trunk.safetensors", .data = &ten_ok });
    try verifyStagedDir(a, io, staged, &entry);

    // Body-truncated optional safetensors (valid header length, tensor data_offsets[1] past EOF) is refused.
    try tmp.dir.writeFile(io, .{ .sub_path = staged_subdir ++ "/folded_trunk.safetensors", .data = ten_ok[0 .. 8 + ten_hdr.len + 2] });
    try expectError(error.InvalidSafetensors, verifyStagedDir(a, io, staged, &entry));

    // Corrupt JSON header (valid 8-byte header length framing) is refused.
    const bad_json = "{not-json";
    var bad_json_buf: [8 + bad_json.len]u8 = undefined;
    std.mem.writeInt(u64, bad_json_buf[0..8], bad_json.len, .little);
    @memcpy(bad_json_buf[8..], bad_json);
    try tmp.dir.writeFile(io, .{ .sub_path = staged_subdir ++ "/folded_trunk.safetensors", .data = &bad_json_buf });
    try expectError(error.InvalidSafetensors, verifyStagedDir(a, io, staged, &entry));

    // Inverted data_offsets is refused.
    const inv_hdr = "{\"w\":{\"dtype\":\"U16\",\"shape\":[2],\"data_offsets\":[4,2]}}";
    var inv_buf: [8 + inv_hdr.len + 4]u8 = @splat(0);
    std.mem.writeInt(u64, inv_buf[0..8], inv_hdr.len, .little);
    @memcpy(inv_buf[8 .. 8 + inv_hdr.len], inv_hdr);
    try tmp.dir.writeFile(io, .{ .sub_path = staged_subdir ++ "/folded_trunk.safetensors", .data = &inv_buf });
    try expectError(error.InvalidSafetensors, verifyStagedDir(a, io, staged, &entry));

    // Truncated header-length optional safetensors file is refused before atomic install.
    try tmp.dir.writeFile(io, .{ .sub_path = staged_subdir ++ "/folded_trunk.safetensors", .data = "tiny" });
    try expectError(error.InvalidSafetensors, verifyStagedDir(a, io, staged, &entry));
}

test "loop_spec: parseSweepArm and loadSweepSpecs parse valid arms and refuse invalid or duplicate specs" {
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();

    {
        var list = try loadSweepSpecs(a, io, &.{
            "stock,loop2:d=2:w=0,loop2_cd015:d=2:w=0.15,loop3_cd015_first:d=3:w=0.15:ref=first,loop3_cd015_prev:d=3:w=0.15:ref=prev:exit=0.995:think=1",
        });
        defer list.deinit();
        try testing.expectEqual(@as(usize, 5), list.items.len);
        try testing.expectEqual(@as(u32, 3), list.maxDepth());
        try testing.expect(list.needsLoopAdapter());

        try testing.expectEqualStrings("stock", list.items[0].label);
        try testing.expectEqual(@as(u32, 1), list.items[0].depth);
        try testing.expectEqual(@as(f32, 0), list.items[0].cd_omega);

        try testing.expectEqualStrings("loop2", list.items[1].label);
        try testing.expectEqual(@as(u32, 2), list.items[1].depth);
        try testing.expectEqual(@as(f32, 0), list.items[1].cd_omega);

        try testing.expectEqualStrings("loop2_cd015", list.items[2].label);
        try testing.expectEqual(@as(u32, 2), list.items[2].depth);
        try testing.expectApproxEqAbs(@as(f32, 0.15), list.items[2].cd_omega, 1e-6);

        try testing.expectEqualStrings("loop3_cd015_first", list.items[3].label);
        try testing.expectEqual(@as(u32, 3), list.items[3].depth);
        try testing.expectEqual(CdRef.first, list.items[3].cd_ref);
        try testing.expectEqual(default_exit_cos, list.items[3].exit_cos);

        try testing.expectEqualStrings("loop3_cd015_prev", list.items[4].label);
        try testing.expectEqual(@as(u32, 3), list.items[4].depth);
        try testing.expectEqual(CdRef.prev, list.items[4].cd_ref);
        try testing.expectApproxEqAbs(@as(f32, 0.995), list.items[4].exit_cos, 1e-6);
        try testing.expectEqual(@as(?bool, true), list.items[4].think);
    }

    // File-backed `@path` sweep with comments and auto-generated labels.
    {
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        try tmp.dir.writeFile(io, .{
            .sub_path = "sweep.txt",
            .data =
            \\# LoopCD ablation
            \\stock
            \\d=2
            \\d=3:w=0.10:ref=first
            \\
            ,
        });
        var root_buf: [std.fs.max_path_bytes]u8 = undefined;
        const root = root_buf[0..try tmp.dir.realPath(io, &root_buf)];
        const at_path = try std.fmt.allocPrint(a, "@{s}/sweep.txt", .{root});
        defer a.free(at_path);
        var list = try loadSweepSpecs(a, io, &.{at_path});
        defer list.deinit();
        try testing.expectEqual(@as(usize, 3), list.items.len);
        try testing.expectEqualStrings("stock", list.items[0].label);
        try testing.expectEqualStrings("loop2", list.items[1].label);
        try testing.expectEqualStrings("loop3_w0.10_first", list.items[2].label);
    }

    // Refusals: empty, duplicate label, d=1 with omega>0, d=2 with exit<1, traversal label, missing file.
    try expectError(error.EmptySweep, loadSweepSpecs(a, io, &.{"# only comment"}));
    try expectError(error.DuplicateSweepLabel, loadSweepSpecs(a, io, &.{"stock,stock"}));
    try expectError(error.BadSweepArm, loadSweepSpecs(a, io, &.{"bad:d=1:w=0.1"}));
    try expectError(error.BadSweepArm, loadSweepSpecs(a, io, &.{"bad:d=2:exit=0.98"}));
    try expectError(error.BadSweepArm, loadSweepSpecs(a, io, &.{"../evil:d=2"}));
    try expectError(error.SweepFileUnreadable, loadSweepSpecs(a, io, &.{"@/nonexistent/sweep.txt"}));
}

test "loop_spec: an explicit ref gets its own auto-label instead of colliding with the default" {
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    // `d=3:w=0.15` and `d=3:w=0.15:ref=prev` are the same arm; only the explicit ref is labelled.
    var list = try loadSweepSpecs(a, io, &.{"d=3:w=0.15,d=3:w=0.15:ref=prev"});
    defer list.deinit();
    try testing.expectEqual(@as(usize, 2), list.items.len);
    try testing.expectEqualStrings("loop3_w0.15", list.items[0].label);
    try testing.expectEqualStrings("loop3_w0.15_prev", list.items[1].label);
    try testing.expectEqual(CdRef.prev, list.items[0].cd_ref);
    try testing.expectEqual(CdRef.prev, list.items[1].cd_ref);
    try testing.expectEqual(@as(u32, 3), list.items[0].depth);
    try testing.expectEqual(@as(u32, 3), list.items[1].depth);
}

fn buildTestSafetensorsForProbe(a: std.mem.Allocator, tensor_name: []const u8, payload: []const u8) ![]u8 {
    const hdr = try std.fmt.allocPrint(a, "{{\"{s}\":{{\"dtype\":\"F32\",\"shape\":[{d}],\"data_offsets\":[0,{d}]}}}}", .{
        tensor_name,
        payload.len / 4,
        payload.len,
    });
    defer a.free(hdr);
    const out = try a.alloc(u8, 8 + hdr.len + payload.len);
    std.mem.writeInt(u64, out[0..8], hdr.len, .little);
    @memcpy(out[8 .. 8 + hdr.len], hdr);
    @memcpy(out[8 + hdr.len ..], payload);
    return out;
}

test "loop_spec: matchesWeightProbe and catalogEntryForDir gate checkpoints by unquantized tensor digest" {
    const a = testing.allocator;
    const io = testing.io;
    const good_bytes = "1017-checkpoint-hc-attn-fn-probe-bytes-0123456789abcdef";
    const other_bytes = "1214-checkpoint-hc-attn-fn-probe-bytes-0123456789abcdef";
    var good_digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(good_bytes, &good_digest, .{});
    const probe: WeightProbe = .{
        .tensor_name = "layers.0.hc_attn_fn",
        .fast_shard = "model-trunk-00.safetensors",
        .head_bytes = 4096,
        .sha256 = std.fmt.bytesToHex(good_digest, .lower),
    };

    const good_st = try buildTestSafetensorsForProbe(a, "layers.0.hc_attn_fn", good_bytes);
    defer a.free(good_st);
    const other_st = try buildTestSafetensorsForProbe(a, "layers.0.hc_attn_fn", other_bytes);
    defer a.free(other_st);

    // 1. Empty directory fails closed.
    {
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        var pbuf: [std.fs.max_path_bytes]u8 = undefined;
        const dir = pbuf[0..try tmp.dir.realPath(io, &pbuf)];
        try testing.expect(!matchesWeightProbe(a, io, dir, probe));
        try testing.expect(catalogEntryForDir(a, io, "deepseek_v41", 40, 5120, dir) == null);
        // Unprobed architectures (e.g. qwen4_moe) still match without weights.
        if (catalogEntryFor("qwen4_moe", 40, 2048)) |qw| {
            try testing.expectEqual(qw, catalogEntryForDir(a, io, "qwen4_moe", 40, 2048, dir).?);
        }
    }

    // 2. Fast-shard path (STQ pack `model-trunk-00.safetensors`): matches good bytes, rejects 1214 bytes.
    {
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        var pbuf: [std.fs.max_path_bytes]u8 = undefined;
        const dir = pbuf[0..try tmp.dir.realPath(io, &pbuf)];
        try tmp.dir.writeFile(io, .{ .sub_path = "model-trunk-00.safetensors", .data = good_st });
        try testing.expect(matchesWeightProbe(a, io, dir, probe));
        try tmp.dir.writeFile(io, .{ .sub_path = "model-trunk-00.safetensors", .data = other_st });
        try testing.expect(!matchesWeightProbe(a, io, dir, probe));
    }

    // 3. Index-map path (raw HF checkpoint `model.safetensors.index.json` -> shard): matches good, rejects mismatch & path traversal.
    {
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        var pbuf: [std.fs.max_path_bytes]u8 = undefined;
        const dir = pbuf[0..try tmp.dir.realPath(io, &pbuf)];
        try tmp.dir.writeFile(io, .{
            .sub_path = "model.safetensors.index.json",
            .data = "{\"metadata\":{},\"weight_map\":{\"other.w\":\"model-00001.safetensors\",\"layers.0.hc_attn_fn\":\"model-00003-of-00048.safetensors\"}}",
        });
        try tmp.dir.writeFile(io, .{ .sub_path = "model-00003-of-00048.safetensors", .data = good_st });
        try testing.expect(matchesWeightProbe(a, io, dir, probe));
        try tmp.dir.writeFile(io, .{ .sub_path = "model-00003-of-00048.safetensors", .data = other_st });
        try testing.expect(!matchesWeightProbe(a, io, dir, probe));
        // Path traversal in weight_map is rejected.
        try tmp.dir.writeFile(io, .{
            .sub_path = "model.safetensors.index.json",
            .data = "{\"weight_map\":{\"layers.0.hc_attn_fn\":\"../outside.safetensors\"}}",
        });
        try testing.expect(!matchesWeightProbe(a, io, dir, probe));
    }

    // 4. Single-file `model.safetensors` fallback.
    {
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        var pbuf: [std.fs.max_path_bytes]u8 = undefined;
        const dir = pbuf[0..try tmp.dir.realPath(io, &pbuf)];
        try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = good_st });
        try testing.expect(matchesWeightProbe(a, io, dir, probe));
    }

    // 5. Malformed escaped-string `data_offsets` and non-string `weight_map` values fail closed without leaking.
    {
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        var pbuf: [std.fs.max_path_bytes]u8 = undefined;
        const dir = pbuf[0..try tmp.dir.realPath(io, &pbuf)];
        const bad_hdr = "{\"layers.0.hc_attn_fn\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[\"bad\\nescaped\",16]}}";
        const bad_st = try a.alloc(u8, 8 + bad_hdr.len + 16);
        defer a.free(bad_st);
        std.mem.writeInt(u64, bad_st[0..8], bad_hdr.len, .little);
        @memcpy(bad_st[8 .. 8 + bad_hdr.len], bad_hdr);
        @memset(bad_st[8 + bad_hdr.len ..], 0);
        try tmp.dir.writeFile(io, .{ .sub_path = "model-trunk-00.safetensors", .data = bad_st });
        try testing.expect(!matchesWeightProbe(a, io, dir, probe));

        try tmp.dir.deleteFile(io, "model-trunk-00.safetensors");
        try tmp.dir.writeFile(io, .{
            .sub_path = "model.safetensors.index.json",
            .data = "{\"weight_map\":{\"layers.0.hc_attn_fn\":12345678901234567890}}",
        });
        try testing.expect(!matchesWeightProbe(a, io, dir, probe));
    }
}

test "loop spec: parseCdOmega canonicalizes -0.0 to +0.0" {
    const v = parseCdOmega("-0.0") orelse return error.TestUnexpectedResult;
    try testing.expectEqual(@as(u32, 0), @as(u32, @bitCast(v)));
    try testing.expectEqual(@as(u32, 0), @as(u32, @bitCast(parseCdOmega("0").?)));
}
