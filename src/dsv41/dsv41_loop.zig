//! The DeepSeek-V4.1 looped decoder's export (`--loop [<dir|off>]`, `--no-loop`, `--loop-depth T`): a span of
//! ratio-1 consumer layers (the core, `[core_start, core_end)`) runs T times, each pass after the first entered
//! through a gated workspace entry from the anchor (the stream entering the core) and the previous pass's output,
//! with a core LoRA on passes >= 1 and a coda LoRA on the layers after the core when T > 1 (stem layout). T = 1 is
//! the stock model bit for bit, unless the export is a `control` run, whose two adapters apply at T = 1.
//!
//! The directory holds `loop.json`, `entry.safetensors` (F32 `entry.p<q>.{gs, gm}` `[hc, dim]`, `.a` `[2 dim, r]`,
//! `.b` `[r, dim]` for q = 1..passes-1) and the adapter dirs `core/` and `coda/` (`dsv41_lora`). Nothing is trusted
//! that the payload does not prove. Pure MLX-free leaf module with zero global mutable state.
const std = @import("std");
const loop_spec = @import("../loop_spec.zig");
const bundle = @import("../loop_bundle.zig");
const lora = @import("dsv41_lora.zig");
const expectError = @import("../test_expect.zig").expectError;

pub const format = "sushi-dsv41-loop-v1";
pub const folded_filename = "folded_trunk.safetensors";
pub const folded_format = "sushi-dsv41-loop-folded-trunk-v1";
pub const folded_dspark_filename = "folded_dspark.safetensors";
pub const folded_dspark_format = "sushi-dsv41-folded-dspark-v1";
pub const folded_dspark_default_rate_n: u32 = 80;
/// Maximum folded DSpark block size override (`ring_slack - 1 = 15`, so `block + 1 <= 16` verify rows
/// stays strictly inside the narrow decode-MLA/MoE/sampler/policy path).
pub const folded_dspark_max_block: u32 = 15;
pub const folded_codec = "spec1-w15";
pub const folded_quantizer = "ldlq";
pub const folded_default_rate_n: u32 = 80;
pub const folded_matrix_tails = [8][]const u8{
    "attn.wq_a",
    "attn.wkv",
    "attn.wq_b",
    "attn.wo_a",
    "attn.wo_b",
    "ffn.shared_experts.w1",
    "ffn.shared_experts.w3",
    "ffn.shared_experts.w2",
};
/// Maximum pass count supported: every pass past the first holds a window ring per core layer.
pub const max_depth = loop_spec.max_depth;
pub const max_cd_omega = loop_spec.max_cd_omega;
/// Default recurrent pass count for DeepSeek-V4.1 when `--loop` is enabled without an explicit
/// `--loop-depth` or `model-settings.json` `loop_depth`.
pub const default_depth: u32 = 3;
/// Default LoopCD-Hidden extrapolation weight for DeepSeek-V4.1 when `--loop` is enabled without
/// an explicit `--loopcd-omega` / `loop_cd_omega`. Explicit `0` disables LoopCD.
pub const default_cd_omega: f32 = 0.15;
/// Default LoopCD-Hidden reference pass for DeepSeek-V4.1 (`prev` = pass `T - 2`).
pub const default_cd_ref: loop_spec.CdRef = .prev;
pub const baked_subdir = loop_spec.baked_subdir;
/// Internal opt-in env var for token-level adaptive early exit (`(0.0, 1.0)` active; unset, `0`, or `1` = disabled).
pub const early_exit_cos_env = "SUSHI_LOOP_EXIT_COS";
/// Maximum row count eligible for unanimous token-level early exit (matches `loop_ops.joined_rows_cap`).
pub const early_exit_max_rows: usize = 32;

pub const EarlyExitCosParse = union(enum) {
    off,
    active: f32,
    invalid,
};

/// Parses `SUSHI_LOOP_EXIT_COS`: empty, `0`, or `1` (`1.0`) is `.off`, finite `(0.0, 1.0)` is `.active`,
/// and negative, `> 1.0`, non-finite, or non-numeric values are `.invalid` (caller keeps disabled).
pub fn parseEarlyExitCos(raw: []const u8) EarlyExitCosParse {
    const trimmed = std.mem.trim(u8, raw, " \t\r\n");
    if (trimmed.len == 0) return .off;
    const v = std.fmt.parseFloat(f64, trimmed) catch return .invalid;
    if (!std.math.isFinite(v)) return .invalid;
    if (v == 0.0 or v == 1.0) return .off;
    if (v < 0.0 or v > 1.0) return .invalid;
    const f: f32 = @floatCast(v);
    return if (f > 0.0 and f < 1.0) .{ .active = f } else .off;
}

/// Reads the raw `SUSHI_LOOP_EXIT_COS` environment variable slice, or null when unset.
pub fn rawEarlyExitCosEnv() ?[]const u8 {
    const raw = std.c.getenv(early_exit_cos_env) orelse return null;
    return std.mem.span(raw);
}

pub const EarlyExitSource = enum {
    none,
    cli,
    env,
    env_invalid,
    setting,
};

pub const EarlyExitResolution = struct {
    cos: f32 = 0,
    source: EarlyExitSource = .none,
};

/// Pure precedence resolver for DeepSeek-V4.1 adaptive early exit:
///   1. CLI `--loop-exit-cos <v>` (`spec.exit_cos_given`) -> `spec.exit_cos` if in `(0, 1)`, else `0` (disabled; `1` forces off over env & settings).
///   2. `SUSHI_LOOP_EXIT_COS` env var (when non-empty: valid `(0, 1)` enables, `0` or `1` forces off over settings, invalid disables).
///   3. `model-settings.json` `loop_exit_cos` (`spec.exit_cos` in `(0, 1)` when `!spec.exit_cos_given`).
///   4. Default `0` (disabled).
pub fn resolveEarlyExitCosDetailed(spec: LoopSpec, env_raw: ?[]const u8) EarlyExitResolution {
    if (spec.exit_cos_given) {
        const f = if (std.math.isFinite(spec.exit_cos) and spec.exit_cos > 0.0 and spec.exit_cos < 1.0) spec.exit_cos else 0.0;
        return .{ .cos = f, .source = .cli };
    }
    if (env_raw) |raw| {
        const trimmed = std.mem.trim(u8, raw, " \t\r\n");
        if (trimmed.len > 0) {
            return switch (parseEarlyExitCos(trimmed)) {
                .active => |thr| .{ .cos = thr, .source = .env },
                .off => .{ .cos = 0, .source = .env },
                .invalid => .{ .cos = 0, .source = .env_invalid },
            };
        }
    }
    if (std.math.isFinite(spec.exit_cos) and spec.exit_cos > 0.0 and spec.exit_cos < 1.0) {
        return .{ .cos = spec.exit_cos, .source = .setting };
    }
    return .{ .cos = 0, .source = .none };
}

/// Resolves the effective early-exit cosine threshold for `spec` against the process environment
/// (`CLI --loop-exit-cos` > `SUSHI_LOOP_EXIT_COS` > `model-settings.json` `loop_exit_cos` > `0`).
pub fn resolveEarlyExitCos(spec: LoopSpec) f32 {
    return resolveEarlyExitCosDetailed(spec, rawEarlyExitCosEnv()).cos;
}
pub const CdRef = loop_spec.CdRef;
pub const LoopKvMode = loop_spec.LoopKvMode;
pub const LoopRouteReuse = loop_spec.LoopRouteReuse;
pub const LoopSpec = loop_spec.LoopSpec;
pub const cdRefPass = loop_spec.cdRefPass;
pub const cdApplies = loop_spec.cdApplies;
pub const cdReference = loop_spec.cdReference;

/// Opt-in env var for last-loop KV caching (`rings` or `last`).
pub const kv_mode_env = "SUSHI_LOOP_KV";
/// Opt-in env var for first-loop MoE expert route reuse (`off`, `full`, `indices`, `1`/`true` -> `full`, `0`/`false` -> `off`).
pub const route_reuse_env = "SUSHI_LOOP_ROUTE_REUSE";

pub const EnvSource = enum {
    none,
    cli,
    env,
    env_invalid,
    setting,
};

pub const KvModeResolution = struct {
    mode: LoopKvMode = .rings,
    source: EnvSource = .none,
};

pub const RouteReuseResolution = struct {
    mode: LoopRouteReuse = .off,
    source: EnvSource = .none,
};

pub const KvModeEnvParse = union(enum) {
    mode: LoopKvMode,
    invalid,
};

pub const RouteReuseEnvParse = union(enum) {
    mode: LoopRouteReuse,
    invalid,
};

pub fn parseKvModeEnv(raw: []const u8) KvModeEnvParse {
    const t = std.mem.trim(u8, raw, " \t\r\n");
    if (t.len == 0 or std.ascii.eqlIgnoreCase(t, "rings") or std.mem.eql(u8, t, "0")) return .{ .mode = .rings };
    if (std.ascii.eqlIgnoreCase(t, "last") or std.mem.eql(u8, t, "1")) return .{ .mode = .last };
    return .invalid;
}

pub fn parseRouteReuseEnv(raw: []const u8) RouteReuseEnvParse {
    const t = std.mem.trim(u8, raw, " \t\r\n");
    if (t.len == 0 or std.ascii.eqlIgnoreCase(t, "off") or std.mem.eql(u8, t, "0") or std.ascii.eqlIgnoreCase(t, "false")) return .{ .mode = .off };
    if (std.ascii.eqlIgnoreCase(t, "full") or std.mem.eql(u8, t, "1") or std.ascii.eqlIgnoreCase(t, "true")) return .{ .mode = .full };
    if (std.ascii.eqlIgnoreCase(t, "indices")) return .{ .mode = .indices };
    return .invalid;
}

pub fn rawKvModeEnv() ?[]const u8 {
    const raw = std.c.getenv(kv_mode_env) orelse return null;
    return std.mem.span(raw);
}

pub fn rawRouteReuseEnv() ?[]const u8 {
    const raw = std.c.getenv(route_reuse_env) orelse return null;
    return std.mem.span(raw);
}

/// Precedence: CLI `--loop-kv` (`spec.kv_mode_given`) > `SUSHI_LOOP_KV` > `model-settings.json` `loop_kv` > `.rings`.
pub fn resolveKvModeDetailed(spec: LoopSpec, env_raw: ?[]const u8) KvModeResolution {
    if (spec.kv_mode_given) return .{ .mode = spec.kv_mode, .source = .cli };
    if (env_raw) |raw| {
        const trimmed = std.mem.trim(u8, raw, " \t\r\n");
        if (trimmed.len > 0) {
            return switch (parseKvModeEnv(trimmed)) {
                .mode => |m| .{ .mode = m, .source = .env },
                .invalid => .{ .mode = .rings, .source = .env_invalid },
            };
        }
    }
    if (spec.kv_mode != loop_spec.default_kv_mode) return .{ .mode = spec.kv_mode, .source = .setting };
    return .{ .mode = .rings, .source = .none };
}

pub fn resolveKvMode(spec: LoopSpec) LoopKvMode {
    return resolveKvModeDetailed(spec, rawKvModeEnv()).mode;
}

/// Precedence: CLI `--loop-route-reuse` (`spec.route_reuse_given`) > `SUSHI_LOOP_ROUTE_REUSE` > `model-settings.json` `loop_route_reuse` > `.off`.
pub fn resolveRouteReuseDetailed(spec: LoopSpec, env_raw: ?[]const u8) RouteReuseResolution {
    if (spec.route_reuse_given) return .{ .mode = spec.route_reuse, .source = .cli };
    if (env_raw) |raw| {
        const trimmed = std.mem.trim(u8, raw, " \t\r\n");
        if (trimmed.len > 0) {
            return switch (parseRouteReuseEnv(trimmed)) {
                .mode => |m| .{ .mode = m, .source = .env },
                .invalid => .{ .mode = .off, .source = .env_invalid },
            };
        }
    }
    if (spec.route_reuse != loop_spec.default_route_reuse) return .{ .mode = spec.route_reuse, .source = .setting };
    return .{ .mode = .off, .source = .none };
}

pub fn resolveRouteReuse(spec: LoopSpec) LoopRouteReuse {
    return resolveRouteReuseDetailed(spec, rawRouteReuseEnv()).mode;
}

/// Mixes A/B inference mode knobs (`kv_mode`, `route_reuse`) into `base_digest`.
/// Bit-identical to `base_digest` when `kv_mode == .rings and route_reuse == .off`, and strictly
/// distinct for every non-default combination so prefix caches and sealed plans never collide.
pub fn mixAbDigest(base_digest: u64, kv_mode: LoopKvMode, route_reuse: LoopRouteReuse) u64 {
    if (kv_mode == .rings and route_reuse == .off) return base_digest;
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    h.update("sushi-dsv41-loop-ab-v1\x00");
    h.update(std.mem.asBytes(&base_digest));
    h.update(&[_]u8{ @backingInt(kv_mode), @backingInt(route_reuse) });
    return bundle.finishDigestU64(&h);
}

const dsv41_loop_files = [_]loop_spec.CatalogFile{
    .{ .remote_path = "loop.json", .local_path = "loop.json" },
    .{ .remote_path = "entry.safetensors", .local_path = "entry.safetensors" },
    .{ .remote_path = "core/adapter.safetensors", .local_path = "core/adapter.safetensors" },
    .{ .remote_path = "core/adapter_config.json", .local_path = "core/adapter_config.json" },
    .{ .remote_path = "coda/adapter.safetensors", .local_path = "coda/adapter.safetensors" },
    .{ .remote_path = "coda/adapter_config.json", .local_path = "coda/adapter_config.json" },
    .{ .remote_path = folded_filename, .local_path = folded_filename, .optional = true },
    .{ .remote_path = folded_dspark_filename, .local_path = folded_dspark_filename, .optional = true },
};

pub const official_1017_repo = "sliderforthewin/Looped-DeepSeek-V4.1-Flash";
pub const official_1017_entry_sha256 = "43b2cfce02f110b6c94ccb67b1bae4610973c45cc4c176c4ae0c6c627c8df251";
pub const dsv41_1214_hc_attn_fn_sha256_hex: [64]u8 = "5204b5e06db2eba8520c56baf83045e5a5e1296fb093f836f875046be5ea95dd".*;

const dsv41_1017_entry_sha256s = [_][64]u8{
    official_1017_entry_sha256.*,
};
const dsv41_incompatible_hc_attn_fn_sha256s = [_][64]u8{
    dsv41_1214_hc_attn_fn_sha256_hex,
};

/// Official `sliderforthewin` Hugging Face loop adapter for DeepSeek-V4.1-Flash (`1017` checkpoint).
/// Gated by the unquantized, untuned `layers.0.hc_attn_fn` head SHA-256 so later checkpoints with
/// identical `config.json` geometry (e.g. `1214`) are never offered or allowed to load the incompatible `1017` adapter.
pub const catalog_entries = [_]loop_spec.CatalogEntry{
    .{
        .model_types = &.{"deepseek_v41"},
        .num_hidden_layers = 40,
        .hidden_size = 5120,
        .repo = official_1017_repo,
        .approx_bytes = 125_976_981,
        .format = .split_bundle,
        .manifest_format = format,
        .manifest_remote_path = "loop.json",
        .version = "v41-000060",
        .fingerprint = "11c3b8b53a8fe9d2ae7c76bb38d1c21a2b07aa53710dc59c7fee615603646bca".*,
        .files = &dsv41_loop_files,
        .manifest_entry_sha256s = &dsv41_1017_entry_sha256s,
        .weight_probe = .{
            .tensor_name = "layers.0.hc_attn_fn",
            .fast_shard = "model-trunk-00.safetensors",
            .head_bytes = 4096,
            .sha256 = "7c5f65a3060ab620180b0c68b296deb6073ba6870ac6003c6d2fa540f234e37e".*,
            .incompatible_sha256s = &dsv41_incompatible_hc_attn_fn_sha256s,
        },
    },
};

const max_json_bytes = 1 << 20;
const max_entry_bytes = 1 << 30;

/// How a LoRA site rounds: `trainer` = `(base_f32 + scale z)` rounded once to the activation dtype (the loop
/// trainer's default); `sushi` = `bf16(base) + bf16(scale z)`.
pub const Round = enum { trainer, sushi };

/// What `loop.json` says, checked: read before the model binds weights, so bills and ring counts know the core.
pub const Meta = struct {
    core_start: u32,
    core_end: u32,
    /// The trained passes: pass p >= passes reuses entry passes - 1.
    passes: u32,
    entry_rank: u32,
    dim: u32,
    hc: u32,
    lora_scale: f32,
    round: Round,
    control: bool,
    delta_rms_match: bool = false,
    entry_sha256: [32]u8,
    has_core: bool,
    has_coda: bool,

    pub fn coreLen(self: Meta) u32 {
        return self.core_end - self.core_start;
    }

    /// The entry a pass p >= 1 runs: clamped to the last trained slot past the trained depth.
    pub fn entryOf(self: Meta, pass: usize) usize {
        return @min(pass, self.passes - 1);
    }

    /// Effective pass count for a DeepSeek-V4.1 loop export: `1` for control exports, explicit
    /// `--loop-depth` / `loop_depth`, otherwise `min(passes, default_depth)` (`3`).
    pub fn effectiveDepth(self: Meta, spec: LoopSpec) u32 {
        if (self.control) return 1;
        if (spec.depth) |d| return d;
        return @min(self.passes, default_depth);
    }

    /// Effective LoopCD-Hidden omega: `0` when `depth_t < 2` or control export; explicit
    /// `--loopcd-omega` / `loop_cd_omega` (`spec.cd_omega_given`) wins (including `0` to disable);
    /// otherwise `default_cd_omega` (`0.15`).
    pub fn effectiveCdOmega(self: Meta, spec: LoopSpec, depth_t: usize) f32 {
        if (depth_t < 2 or self.control) return 0.0;
        if (spec.cd_omega_given or spec.cd_omega != 0) return spec.cd_omega;
        return default_cd_omega;
    }

    /// Effective LoopCD-Hidden reference pass: explicit `--loopcd-ref` / `loop_cd_ref` wins,
    /// otherwise `default_cd_ref` (`.prev`).
    pub fn effectiveCdRef(_: Meta, spec: LoopSpec) CdRef {
        return if (spec.cd_ref_given) spec.cd_ref else default_cd_ref;
    }
};

/// Extra window rings held past the backbone's `layers` rings: one per core layer for every pass past the first.
pub fn extraLayers(mt: Meta, depth_t: usize) usize {
    return bundle.extraLayers(mt.core_start, mt.core_end, depth_t);
}

/// Extra window rings taking `LoopKvMode` into account: `0` under `.last` (single shared ring overwritten in place).
pub fn extraLayersWithMode(mt: Meta, depth_t: usize, kv_mode: LoopKvMode) usize {
    if (kv_mode == .last) return 0;
    return extraLayers(mt, depth_t);
}

/// The logical ring index of core layer `j`'s window ring in pass `q`: the layer's own in pass 0; past the
/// backbone's `layers` rings, one per core layer for each later pass (`extraLayers`).
pub fn passRing(mt: Meta, layers: usize, q: usize, j: usize) usize {
    return if (q == 0) mt.core_start + j else layers + (q - 1) * mt.coreLen() + j;
}

/// The layer visits of one forward at `depth_t` passes over a backbone of `layers`: the prelude, the core `depth_t`
/// times, the coda. A visit, not a layer, is what routes: pass q of a core layer picks experts of its own.
pub fn visits(mt: Meta, layers: usize, depth_t: usize) usize {
    return bundle.visits(mt.core_start, mt.core_end, layers, depth_t);
}

/// The physical layer visit `v` runs.
pub fn visitLayer(mt: Meta, depth_t: usize, v: usize) usize {
    return bundle.visitLayer(mt.core_start, mt.core_end, depth_t, v);
}

/// The visit index of physical layer `li` in pass `q` (`q` counts only inside the core).
pub fn visitOf(mt: Meta, depth_t: usize, q: usize, li: usize) usize {
    return bundle.visitOf(mt.core_start, mt.core_end, depth_t, q, li);
}

/// The layer whose picks visit `v`'s router input predicts for the expert prefetch, `lead` visits on; null past the
/// forward's last visit, or where that layer runs again before then (a core shorter than the lead): its pool would be
/// read ahead while a queued chain of an earlier visit of it may still read it.
pub fn prefetchLayer(mt: Meta, layers: usize, depth_t: usize, v: usize, lead: usize) ?usize {
    const t = v + lead;
    if (lead == 0 or t >= visits(mt, layers, depth_t)) return null;
    const j = visitLayer(mt, depth_t, t);
    for (v..t) |w| if (visitLayer(mt, depth_t, w) == j) return null;
    return j;
}

/// Returns `true` iff `loop_dir` holds the official `1017` loop adapter and `model_dir` contains a
/// `layers.0.hc_attn_fn` tensor that does NOT match `1017` (such as `1214`). Returns `false` when the
/// tensor is absent (synthetic unit-test fixtures) or matches `1017`.
pub fn isIncompatible1017AdapterForModel(
    allocator: std.mem.Allocator,
    io: std.Io,
    model_dir: []const u8,
    loop_dir: []const u8,
) bool {
    return loop_spec.isOfficialAdapterIncompatibleWithModel(allocator, io, model_dir, loop_dir, &catalog_entries[0], false);
}

/// True iff `<model_dir>/loop/loop.json` exists as a non-empty regular file holding a valid JSON object,
/// and is not the official `1017` adapter placed inside a known-incompatible `1214` checkpoint.
pub fn hasBakedAdapter(io: std.Io, model_dir: []const u8) bool {
    if (!loop_spec.hasBakedManifest(io, model_dir, "loop.json")) return false;
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const loop_dir = std.fmt.bufPrint(&buf, "{s}/{s}", .{ std.mem.trimEnd(u8, model_dir, "/"), baked_subdir }) catch return true;
    return !loop_spec.isOfficialAdapterIncompatibleWithModel(std.heap.page_allocator, io, model_dir, loop_dir, &catalog_entries[0], true);
}

fn validateDir(allocator: std.mem.Allocator, io: std.Io, dir_path: []const u8) Error!void {
    _ = try readMetaFromDir(allocator, io, dir_path);
}

/// Resolves and validates the DeepSeek-V4.1 loop export directory:
/// - If `explicit_dir` is set: reads & validates `<explicit_dir>/loop.json`, returning an owned copy of `explicit_dir`.
/// - Else: checks `<model_dir>/loop/loop.json`; if absent returns `null`; if present validates `loop.json` and
///   returns an owned `<model_dir>/loop` path.
pub fn resolveDir(
    allocator: std.mem.Allocator,
    io: std.Io,
    model_dir: []const u8,
    explicit_dir: ?[]const u8,
) Error!?[]u8 {
    return bundle.resolveDir(Error, allocator, io, model_dir, explicit_dir, "loop.json", validateDir);
}

/// Resolves the loop directory for `spec`, honoring the default-off invariant: when `!spec.isRequested()`,
/// returns `null` with zero allocations and zero filesystem probes.
pub fn resolveDirForSpec(
    allocator: std.mem.Allocator,
    io: std.Io,
    model_dir: []const u8,
    spec: LoopSpec,
) Error!?[]u8 {
    return bundle.resolveDirForSpec(Error, allocator, io, model_dir, spec, "loop.json", validateDir);
}

/// Reads and validates `loop.json` from `dir_path`.
pub fn readMetaFromDir(gpa: std.mem.Allocator, io: std.Io, dir_path: []const u8) Error!Meta {
    const raw = bundle.readDirFile(gpa, io, dir_path, "loop.json", max_json_bytes) catch |e| return switch (e) {
        error.OutOfMemory => error.OutOfMemory,
        error.Missing => error.LoopMissing,
    };
    defer gpa.free(raw);
    return parseMeta(gpa, raw);
}

/// Validates a `LoopSpec` against an optional loaded `Meta` and backbone `layers`. Returns null when valid,
/// or a launch refusal message naming the offending flag combination.
pub fn refusal(spec: LoopSpec, meta_opt: ?Meta, layers: usize) ?[]const u8 {
    switch (bundle.checkCommonRefusal(spec, true)) {
        .stop => |msg| return msg,
        .active => {},
    }
    const mt = meta_opt orelse return null;
    if (layers > 0 and mt.core_end > layers) return "--loop: the export's core runs past this model's layers";
    const eff_depth = spec.effectiveDepth(mt.passes, mt.control);
    if (mt.control and eff_depth > 1) return "--loop: a control export runs at --loop-depth 1 only (its adapters are the T = 1 arm)";
    if (spec.cd_omega != 0 and eff_depth < 2) return "--loopcd-omega acts between passes: it needs --loop-depth 2 or more";
    return null;
}

pub const Error = error{
    LoopMissing,
    LoopFormat,
    LoopMalformed,
    LoopCore,
    LoopPasses,
    LoopRound,
    LoopScale,
    LoopEntryMissing,
    LoopEntryChecksum,
    LoopEntryKeys,
    LoopEntryShape,
    LoopEntryNonFinite,
    LoopAdapterScale,
    LoopAdapterLayers,
    LoopCheckpointMismatch,
    OutOfMemory,
};

pub fn describe(err: anyerror) []const u8 {
    return switch (err) {
        error.LoopMissing => "no readable loop.json in the loop directory",
        error.LoopFormat => "loop.json format is not " ++ format,
        error.LoopMalformed => "loop.json is not a JSON object with the exporter's fields",
        error.LoopCore => "loop.json core is not [start, end) with start < end",
        error.LoopPasses => "loop.json passes is not 2.." ++ std.fmt.comptimePrint("{d}", .{max_depth}),
        error.LoopRound => "loop.json lora_round is neither trainer nor sushi",
        error.LoopScale => "loop.json lora_scale is not a finite positive number",
        error.LoopEntryMissing => "no readable entry.safetensors in the loop directory",
        error.LoopEntryChecksum => "entry.safetensors does not match loop.json entry_sha256",
        error.LoopEntryKeys => "entry.safetensors does not hold exactly entry.p<q>.{gs,gm,a,b} for q = 1..passes-1",
        error.LoopEntryShape => "an entry tensor's shape does not fit loop.json (gates [hc, dim], a [2 dim, r], b [r, dim]) or is not F32",
        error.LoopEntryNonFinite => "an entry tensor holds a NaN or an infinity",
        error.LoopAdapterScale => "an adapter's alpha / rank is not loop.json lora_scale",
        error.LoopAdapterLayers => "the core adapter names a layer outside the core, or the coda adapter one inside it or before it",
        error.LoopCheckpointMismatch => "the official 1017 loop adapter is incompatible with this checkpoint (e.g. DeepSeek-V4.1-Flash-1214)",
        error.OutOfMemory => "out of memory reading the loop export",
        else => lora.describe(err),
    };
}

const uint = bundle.jsonU32;

pub fn parseMeta(gpa: std.mem.Allocator, raw: []const u8) Error!Meta {
    const p = std.json.parseFromSlice(std.json.Value, gpa, raw, .{ .duplicate_field_behavior = .@"error" }) catch |e| return switch (e) {
        error.OutOfMemory => error.OutOfMemory,
        else => error.LoopMalformed,
    };
    defer p.deinit();
    if (p.value != .object) return error.LoopMalformed;
    const o = p.value.object;
    const f = o.get("format") orelse return error.LoopFormat;
    if (f != .string or !std.mem.eql(u8, f.string, format)) return error.LoopFormat;
    const core = o.get("core") orelse return error.LoopCore;
    if (core != .array or core.array.items.len != 2) return error.LoopCore;
    const cs = uint(core.array.items[0]) orelse return error.LoopCore;
    const ce = uint(core.array.items[1]) orelse return error.LoopCore;
    if (cs >= ce) return error.LoopCore;
    const passes = uint(o.get("passes")) orelse return error.LoopPasses;
    if (passes < 2 or passes > max_depth) return error.LoopPasses;
    const rv = o.get("lora_round") orelse return error.LoopRound;
    if (rv != .string) return error.LoopRound;
    const round = std.meta.stringToEnum(Round, rv.string) orelse return error.LoopRound;
    const scale = bundle.jsonF64(o.get("lora_scale")) orelse return error.LoopScale;
    if (!std.math.isFinite(scale) or scale <= 0) return error.LoopScale;
    const scale_f32: f32 = @floatCast(scale);
    if (!std.math.isFinite(scale_f32) or scale_f32 <= 0) return error.LoopScale;
    const control = bundle.jsonBoolOpt(o, "control") catch return error.LoopMalformed;
    const delta_rms_match = bundle.jsonBoolOpt(o, "delta_rms_match") catch return error.LoopMalformed;
    const sha = bundle.jsonHex32(o, "entry_sha256") orelse return error.LoopMalformed;
    const ad = o.get("adapters") orelse return error.LoopMalformed;
    if (ad != .object) return error.LoopMalformed;
    const entry_rank = uint(o.get("entry_rank")) orelse return error.LoopMalformed;
    const dim = uint(o.get("hidden")) orelse return error.LoopMalformed;
    const hc = uint(o.get("hc_mult")) orelse return error.LoopMalformed;
    if (entry_rank == 0 or dim == 0 or hc == 0) return error.LoopMalformed;
    return .{
        .core_start = cs,
        .core_end = ce,
        .passes = passes,
        .entry_rank = entry_rank,
        .dim = dim,
        .hc = hc,
        .lora_scale = scale_f32,
        .round = round,
        .control = control,
        .delta_rms_match = delta_rms_match,
        .entry_sha256 = sha,
        .has_core = ad.object.contains("core"),
        .has_coda = ad.object.contains("coda"),
    };
}

/// One pass's entry, F32 as stored: gs, gm `[hc, dim]`, a `[2 dim, r]`, b `[r, dim]`. `zero`: both gates are
/// exactly zero, so the entry is the anchor itself.
pub const Entry = struct {
    gs: []f32,
    gm: []f32,
    a: []f32,
    b: []f32,
    zero: bool,

    pub fn residentBytes(self: Entry) u64 {
        return (@as(u64, self.gs.len) + self.gm.len + self.a.len + self.b.len) * @sizeOf(f32);
    }
};

/// A whole loaded loop export: checked `Meta`, parsed `entry.safetensors` entries for passes `1..passes-1`,
/// and the optional `core/` and `coda/` LoRA adapters.
pub const Loaded = struct {
    gpa: std.mem.Allocator,
    meta: Meta,
    entries: []Entry,
    core: ?lora.Adapter = null,
    coda: ?lora.Adapter = null,

    pub fn deinit(self: *Loaded) void {
        for (self.entries) |e| for ([_][]f32{ e.gs, e.gm, e.a, e.b }) |t| self.gpa.free(t);
        self.gpa.free(self.entries);
        if (self.core) |*c| c.deinit();
        if (self.coda) |*c| c.deinit();
        self.* = undefined;
    }

    /// Combined content digest of `entry.safetensors`, `core/`, `coda/`, scale, rounding, and core span. Never 0.
    pub fn digest(self: *const Loaded) u64 {
        var h = std.crypto.hash.sha2.Sha256.init(.{});
        h.update(format ++ "\x00");
        h.update(&self.meta.entry_sha256);
        for ([_]?lora.Adapter{ self.core, self.coda }) |a| {
            h.update(&[_]u8{@intFromBool(a != null)});
            if (a) |x| h.update(&x.sha256);
        }
        h.update(std.mem.asBytes(&self.meta.core_start));
        h.update(std.mem.asBytes(&self.meta.core_end));
        h.update(std.mem.asBytes(&self.meta.passes));
        h.update(std.mem.asBytes(&self.meta.lora_scale));
        h.update(@tagName(self.meta.round));
        h.update(&[_]u8{@intFromBool(self.meta.control)});
        if (self.meta.delta_rms_match) h.update("delta_rms_match\x00");
        return bundle.finishDigestU64(&h);
    }

    /// Content digest combined with an explicit pass count `depth_t`. Never 0.
    pub fn digestAt(self: *const Loaded, depth_t: usize) u64 {
        return bundle.digestAt(self.digest(), depth_t);
    }

    /// Content digest combined with `depth_t` and an optional verified folded-trunk digest.
    /// Bit-identical to `digestAt(depth_t)` when `folded_digest == null` (live LoRA), and strictly
    /// distinct whenever a folded trunk is active so prefix-cache entries and sealed plans never collide.
    pub fn digestWithFolded(self: *const Loaded, depth_t: usize, folded_digest: ?u64) u64 {
        return digestForDepth(self.digest(), depth_t, folded_digest, null);
    }

    fn foldedBase(content: u64, depth_t: usize, folded_digest: ?u64) u64 {
        const base = bundle.digestAt(content, depth_t);
        const fd = folded_digest orelse return base;
        var h = std.crypto.hash.sha2.Sha256.init(.{});
        h.update(folded_format ++ "\x00");
        h.update(std.mem.asBytes(&base));
        h.update(std.mem.asBytes(&fd));
        return bundle.finishDigestU64(&h);
    }

    /// Content digest combined with `depth_t`, optional verified folded-trunk digest, and optional verified
    /// folded-DSpark digest. Bit-identical to `digestWithFolded(depth_t, folded_digest)` when
    /// `folded_dspark_digest == null`, and strictly distinct whenever `folded_dspark.safetensors` is active
    /// so DSpark stage windows in prefix caches and sealed plans never collide.
    pub fn digestWithFoldedAll(self: *const Loaded, depth_t: usize, folded_digest: ?u64, folded_dspark_digest: ?u64) u64 {
        return digestForDepth(self.digest(), depth_t, folded_digest, folded_dspark_digest);
    }

    pub fn digestForDepth(content: u64, depth_t: usize, folded_digest: ?u64, folded_dspark_digest: ?u64) u64 {
        const base = foldedBase(content, depth_t, folded_digest);
        const dd = folded_dspark_digest orelse return base;
        var h = std.crypto.hash.sha2.Sha256.init(.{});
        h.update(folded_dspark_format ++ "\x00");
        h.update(std.mem.asBytes(&base));
        h.update(std.mem.asBytes(&dd));
        return bundle.finishDigestU64(&h);
    }

    /// Total F32 resident device weight bytes across all entry tensors plus `core/` and `coda/` adapters.
    pub fn residentBytes(self: *const Loaded) u64 {
        var total: u64 = 0;
        for (self.entries) |e| total += e.residentBytes();
        if (self.core) |*c| total += c.residentBytes();
        if (self.coda) |*c| total += c.residentBytes();
        return total;
    }
};

fn safetensorsF32ResidentBytes(gpa: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, sub_path: []const u8) Error!u64 {
    return bundle.sumSafetensorsF32ResidentBytes(gpa, io, dir, sub_path, max_json_bytes) catch |e| switch (e) {
        error.Missing => error.LoopEntryMissing,
        error.Malformed => error.LoopMalformed,
        error.OutOfMemory => error.OutOfMemory,
    };
}

/// Fast header-only estimate of F32 resident GPU weight bytes across `entry.safetensors`, `core/`, and `coda/`
/// for pre-load budget solving and Stage-1 cold-load billing (`< 1 ms`, skips reading tensor bodies).
pub fn estimateResidentBytesFromDir(gpa: std.mem.Allocator, io: std.Io, dir_path: []const u8, mt: Meta) Error!u64 {
    var d = std.Io.Dir.cwd().openDir(io, dir_path, .{}) catch return error.LoopMissing;
    defer d.close(io);
    var total = try safetensorsF32ResidentBytes(gpa, io, d, "entry.safetensors");
    if (mt.has_core) total +|= try safetensorsF32ResidentBytes(gpa, io, d, "core/adapter.safetensors");
    if (mt.has_coda) total +|= try safetensorsF32ResidentBytes(gpa, io, d, "coda/adapter.safetensors");
    return total;
}

/// Conservative upper-bound GPU weight bytes for non-destructive `shared_gu` STQ banks built during
/// `attachLoop` (one stacked `[dim, 2 * moe_inter]` bank per potentially adapted core/coda layer at max 8 bpw
/// plus f16 `suh`/`svh`). Returns 0 on non-STQ trunks (where `shared_gu` is never built).
pub fn estimateSharedGuBytes(dim: u32, moe_inter: u32, layers: u32, has_stq_trunk: bool, mt: Meta) u64 {
    if (!has_stq_trunk or dim == 0 or moe_inter == 0) return 0;
    const core_n: u64 = if (mt.has_core and mt.core_end > mt.core_start) @intCast(mt.core_end - mt.core_start) else 0;
    const coda_n: u64 = if (mt.has_coda and layers > mt.core_end) @intCast(layers - mt.core_end) else 0;
    const adapted_layers = core_n +| coda_n;
    if (adapted_layers == 0) return 0;
    const trellis_max = @as(u64, dim) *| @as(u64, moe_inter) *| 2;
    const scales = (@as(u64, dim) +| @as(u64, moe_inter)) *| 4;
    return adapted_layers *| (trellis_max +| scales);
}

// ── calibrated LDLQ folded trunk (`folded_trunk.safetensors`) ────────────

const max_folded_hdr_bytes: u64 = 16 << 20;
const envFlagOn = bundle.envFlagOn;

/// True when `SUSHI_LOOP_LIVE` requests live LoRA (bypassing any `folded_trunk.safetensors`).
pub fn liveOverrideOn() bool {
    return envFlagOn("SUSHI_LOOP_LIVE");
}

/// True when `SUSHI_LOOP_LIVE=1` or `SUSHI_LOOP_DSPARK_OFF=1` disables `folded_dspark.safetensors`.
pub fn foldedDsparkDisabledByEnv() bool {
    return liveOverrideOn() or envFlagOn("SUSHI_LOOP_DSPARK_OFF");
}

/// Internal opt-in sliding/capped KV window for extra loop passes (`q >= 1`), parsed from
/// `SUSHI_LOOP_RING_WINDOW=<N>`. `0` (default when unset, `"0"`, or invalid) keeps full-context
/// behavior 100% unchanged.
pub fn ringWindow() u32 {
    const raw = std.c.getenv("SUSHI_LOOP_RING_WINDOW") orelse return 0;
    return parseRingWindow(std.mem.span(raw));
}

pub fn parseRingWindow(raw: []const u8) u32 {
    const trimmed = std.mem.trim(u8, raw, " \t\r\n");
    if (trimmed.len == 0) return 0;
    return std.fmt.parseInt(u32, trimmed, 10) catch 0;
}

/// Effective sliding-window length for an extra loop pass (`q >= 1`): capped at `ring_window`
/// when `ring_window > 0` and smaller than `cfg_window`, otherwise identical to `cfg_window`.
pub fn extraRingWindow(cfg_window: usize, ring_window: u32) usize {
    if (ring_window == 0) return cfg_window;
    return @min(cfg_window, @as(usize, ring_window));
}

/// Fast (`< 2 ms`) deterministic SHA-256 over the pack's base trunk for `adapted_layers`.
/// Prefers invariant unquantized, untuned checkpoint anchors (`layers.{li}.hc_attn_fn` and
/// `layers.{li}.hc_ffn_fn`, hashing `(canon_name, dtype, shape, first 4 KB)`) so the digest is:
/// - **identical** across safetensors `__metadata__` stamps (e.g. `pack_revision: "2.0"`),
/// - **identical** across STQ bitwidths (`1.75bpw`, `2.7bpw`, `3.5bpw`, BF16) of the same checkpoint,
/// - **distinct** across different checkpoints (`1017` vs `1214`) or mutated anchor weights.
/// Falls back to `v1` shard-header hashing only for synthetic header-only fixtures lacking anchors;
/// malformed, truncated, partial, or unsafe-path anchor shards fail closed with `error.BaseTrunkMissing`.
pub fn computeBaseTrunkSha256(
    gpa: std.mem.Allocator,
    io: std.Io,
    pack_dir: []const u8,
    adapted_layers: []const u32,
) ![32]u8 {
    if (pack_dir.len == 0 or adapted_layers.len == 0) return error.BaseTrunkMissing;
    var dir = std.Io.Dir.cwd().openDir(io, pack_dir, .{ .iterate = true }) catch return error.BaseTrunkMissing;
    defer dir.close(io);

    const sorted_layers = try gpa.dupe(u32, adapted_layers);
    defer gpa.free(sorted_layers);
    std.mem.sortUnstable(u32, sorted_layers, {}, std.sort.asc(u32));

    // Try invariant anchor fingerprint (v2) first; fail closed on malformed/corrupt shards.
    if (computeInvariantTrunkAnchorSha256(gpa, io, dir, sorted_layers) catch |e| return switch (e) {
        error.OutOfMemory => error.OutOfMemory,
        error.Malformed => error.BaseTrunkMissing,
    }) |digest| {
        return digest;
    }

    return computeBaseTrunkSha256V1(gpa, io, dir, sorted_layers);
}

/// Verifies `want` against `pack_dir`'s `v2` invariant trunk anchor digest first, falling back to
/// legacy `v1` shard-header verification for already-folded bundles on their exact pack.
/// Malformed/corrupt anchor shards fail closed without consulting `v1`.
fn matchesBaseTrunkSha256(
    gpa: std.mem.Allocator,
    io: std.Io,
    pack_dir: []const u8,
    adapted_layers: []const u32,
    want: *const [32]u8,
) error{ BaseTrunkMissing, OutOfMemory }!bool {
    if (pack_dir.len == 0 or adapted_layers.len == 0) return error.BaseTrunkMissing;
    var dir = std.Io.Dir.cwd().openDir(io, pack_dir, .{ .iterate = true }) catch return error.BaseTrunkMissing;
    defer dir.close(io);

    const sorted_layers = try gpa.dupe(u32, adapted_layers);
    defer gpa.free(sorted_layers);
    std.mem.sortUnstable(u32, sorted_layers, {}, std.sort.asc(u32));

    const v2_opt = computeInvariantTrunkAnchorSha256(gpa, io, dir, sorted_layers) catch |e| return switch (e) {
        error.OutOfMemory => error.OutOfMemory,
        error.Malformed => error.BaseTrunkMissing,
    };
    if (v2_opt) |v2| {
        if (std.mem.eql(u8, &v2, want)) return true;
        // Legacy v1 compatibility for already-shipped folded_trunk.safetensors on their exact pack.
        const v1 = computeBaseTrunkSha256V1(gpa, io, dir, sorted_layers) catch |e| return switch (e) {
            error.OutOfMemory => error.OutOfMemory,
            else => false,
        };
        return std.mem.eql(u8, &v1, want);
    }
    const v1 = try computeBaseTrunkSha256V1(gpa, io, dir, sorted_layers);
    return std.mem.eql(u8, &v1, want);
}

/// Legacy `v1` shard-header + file-size SHA-256 over the pack's base trunk shards for `sorted_layers`.
fn computeBaseTrunkSha256V1(
    gpa: std.mem.Allocator,
    io: std.Io,
    dir: std.Io.Dir,
    sorted_layers: []const u32,
) error{ BaseTrunkMissing, OutOfMemory }![32]u8 {
    var shards: std.ArrayList([]u8) = .empty;
    defer {
        for (shards.items) |s| gpa.free(s);
        shards.deinit(gpa);
    }
    var seen = std.StringHashMap(void).init(gpa);
    defer seen.deinit();

    // 1. Prefer per-layer `model-trunk-LL.safetensors` when present for every adapted layer.
    var all_per_layer = true;
    for (sorted_layers) |li| {
        var nb: [48]u8 = undefined;
        const name = std.fmt.bufPrint(&nb, "model-trunk-{d:0>2}.safetensors", .{li}) catch return error.BaseTrunkMissing;
        if (!bundle.isRegularFile(io, dir, name)) {
            all_per_layer = false;
            break;
        }
    }
    if (all_per_layer) {
        for (sorted_layers) |li| {
            var nb: [48]u8 = undefined;
            const name = std.fmt.bufPrint(&nb, "model-trunk-{d:0>2}.safetensors", .{li}) catch return error.BaseTrunkMissing;
            try bundle.addUniqueShard(gpa, &shards, &seen, name);
        }
    } else if (dir.readFileAlloc(io, "model.safetensors.index.json", gpa, .limited(64 << 20))) |idx_raw| {
        defer gpa.free(idx_raw);
        const parsed = std.json.parseFromSlice(std.json.Value, gpa, idx_raw, .{ .duplicate_field_behavior = .@"error" }) catch |e| return switch (e) {
            error.OutOfMemory => error.OutOfMemory,
            else => error.BaseTrunkMissing,
        };
        defer parsed.deinit();
        if (parsed.value != .object) return error.BaseTrunkMissing;
        const wm_v = parsed.value.object.get("weight_map") orelse return error.BaseTrunkMissing;
        if (wm_v != .object) return error.BaseTrunkMissing;
        const wm = wm_v.object;
        for (sorted_layers) |li| {
            for (folded_matrix_tails) |tail| {
                var kb: [128]u8 = undefined;
                var found_file: ?[]const u8 = null;
                const probes = [_][]const u8{
                    "layers.{d}.{s}.trellis",
                    "model.layers.{d}.{s}.trellis",
                    "layers.{d}.{s}.weight",
                    "model.layers.{d}.{s}.weight",
                };
                inline for (probes) |fmt_str| {
                    if (found_file == null) {
                        const k = std.fmt.bufPrint(&kb, fmt_str, .{ li, tail }) catch "";
                        if (wm.get(k)) |fv| if (fv == .string) {
                            found_file = fv.string;
                        };
                    }
                }
                const fname = found_file orelse return error.BaseTrunkMissing;
                try bundle.addUniqueShard(gpa, &shards, &seen, fname);
            }
        }
    } else |e| switch (e) {
        error.OutOfMemory => return error.OutOfMemory,
        else => {
            bundle.collectModelShards(gpa, io, dir, &shards, &seen) catch |ce| return switch (ce) {
                error.OutOfMemory => error.OutOfMemory,
                else => error.BaseTrunkMissing,
            };
        },
    }
    if (shards.items.len == 0) return error.BaseTrunkMissing;

    var h = std.crypto.hash.sha2.Sha256.init(.{});
    h.update("sushi-dsv41-base-trunk-v1\n");
    var len_buf: [8]u8 = undefined;
    std.mem.writeInt(u64, &len_buf, sorted_layers.len, .little);
    h.update(&len_buf);
    for (sorted_layers) |li| {
        var lb: [4]u8 = undefined;
        std.mem.writeInt(u32, &lb, li, .little);
        h.update(&lb);
    }
    bundle.hashSafetensorsShardHeaders(gpa, io, dir, shards.items, max_folded_hdr_bytes, &h) catch |e| return switch (e) {
        error.OutOfMemory => error.OutOfMemory,
        error.Missing => error.BaseTrunkMissing,
    };
    var out: [32]u8 = undefined;
    h.final(&out);
    return out;
}

const AnchorKind = enum { trunk, dspark };

/// Computes the `v2` checkpoint-invariant SHA-256 over unquantized, untuned `hc_{attn,ffn}_fn`
/// anchors for trunk layers (`layers.{li}.*`) or DSpark stages (`mtp.{si}.*`).
/// Returns `null` ONLY when anchors are cleanly absent (synthetic header-only fixtures); returns
/// `error.Malformed` on corrupted headers, truncated payloads, unsafe paths, or partial anchors.
fn computeInvariantAnchorsDsv41(
    gpa: std.mem.Allocator,
    io: std.Io,
    dir: std.Io.Dir,
    indices: []const u32,
    kind: AnchorKind,
    base_h: std.crypto.hash.sha2.Sha256,
) error{ OutOfMemory, Malformed }!?[32]u8 {
    const anchor_tails = [_][]const u8{ "hc_attn_fn", "hc_ffn_fn" };
    const canon_pfx = switch (kind) {
        .trunk => "layers",
        .dspark => "mtp",
    };
    const alt_pfx = switch (kind) {
        .trunk => "model.layers",
        .dspark => "model.mtp",
    };

    // 1. Fast path: per-layer `model-trunk-LL.safetensors` / per-stage `model-mtp-trunk-S.safetensors`.
    var per_unit_partial = false;
    var all_per_unit = true;
    for (indices) |idx| {
        var nb: [48]u8 = undefined;
        const name = switch (kind) {
            .trunk => std.fmt.bufPrint(&nb, "model-trunk-{d:0>2}.safetensors", .{idx}),
            .dspark => std.fmt.bufPrint(&nb, "model-mtp-trunk-{d}.safetensors", .{idx}),
        } catch {
            all_per_unit = false;
            break;
        };
        if (!bundle.isRegularFile(io, dir, name)) {
            all_per_unit = false;
            break;
        }
    }
    if (all_per_unit) {
        var h = base_h;
        var any_found = false;
        var any_missing = false;
        for (indices) |idx| {
            var nb: [48]u8 = undefined;
            const fname = switch (kind) {
                .trunk => std.fmt.bufPrint(&nb, "model-trunk-{d:0>2}.safetensors", .{idx}),
                .dspark => std.fmt.bufPrint(&nb, "model-mtp-trunk-{d}.safetensors", .{idx}),
            } catch return error.Malformed;
            var opened = bundle.openSafetensorsHeaderFile(gpa, io, dir, fname, max_folded_hdr_bytes) catch |e| return switch (e) {
                error.OutOfMemory => error.OutOfMemory,
                error.Missing, error.Malformed => error.Malformed,
            };
            defer opened.deinit(io);
            for (anchor_tails) |tail| {
                var cb: [128]u8 = undefined;
                const canon = std.fmt.bufPrint(&cb, "{s}.{d}.{s}", .{ canon_pfx, idx, tail }) catch return error.Malformed;
                var kb: [144]u8 = undefined;
                const alt = std.fmt.bufPrint(&kb, "{s}.{d}.{s}", .{ alt_pfx, idx, tail }) catch return error.Malformed;
                const hit = bundle.hashFirstMatchingTensorHead(io, &opened, &.{ canon, alt }, canon, &h) catch return error.Malformed;
                if (hit) any_found = true else any_missing = true;
            }
        }
        if (!any_missing) {
            var out: [32]u8 = undefined;
            h.final(&out);
            return out;
        }
        if (any_found) per_unit_partial = true;
    }

    // 2. Indexed pack path: `model.safetensors.index.json` via cached single-open shards.
    if (dir.readFileAlloc(io, "model.safetensors.index.json", gpa, .limited(64 << 20))) |idx_raw| {
        defer gpa.free(idx_raw);
        const parsed = std.json.parseFromSlice(std.json.Value, gpa, idx_raw, .{ .duplicate_field_behavior = .@"error" }) catch |e| return switch (e) {
            error.OutOfMemory => error.OutOfMemory,
            else => error.Malformed,
        };
        defer parsed.deinit();
        if (parsed.value != .object) return error.Malformed;
        const wm_v = parsed.value.object.get("weight_map") orelse return error.Malformed;
        if (wm_v != .object) return error.Malformed;
        const wm = wm_v.object;

        var h = base_h;
        var cache = bundle.ShardHeaderCache.init(gpa, io, dir, max_folded_hdr_bytes);
        defer cache.deinit();
        var any_found = false;
        var any_missing = false;
        for (indices) |idx| {
            for (anchor_tails) |tail| {
                var cb: [128]u8 = undefined;
                const canon = std.fmt.bufPrint(&cb, "{s}.{d}.{s}", .{ canon_pfx, idx, tail }) catch return error.Malformed;
                var kb: [144]u8 = undefined;
                const alt = std.fmt.bufPrint(&kb, "{s}.{d}.{s}", .{ alt_pfx, idx, tail }) catch return error.Malformed;
                const match: ?struct { []const u8, []const u8 } = blk: {
                    if (wm.get(canon)) |fv| {
                        if (fv != .string) return error.Malformed;
                        break :blk .{ canon, fv.string };
                    }
                    if (wm.get(alt)) |fv| {
                        if (fv != .string) return error.Malformed;
                        break :blk .{ alt, fv.string };
                    }
                    break :blk null;
                };
                if (match) |kv| {
                    any_found = true;
                    if (any_missing) return error.Malformed;
                    const key, const fname = kv;
                    if (!bundle.isSafeSubPath(fname)) return error.Malformed;
                    const opened = cache.get(fname) catch |e| return switch (e) {
                        error.OutOfMemory => error.OutOfMemory,
                        error.Missing, error.Malformed => error.Malformed,
                    };
                    const hit = bundle.hashSafetensorsTensorHeadNamed(io, opened.file, &opened.hdr, key, canon, &h) catch return error.Malformed;
                    if (!hit) return error.Malformed;
                } else {
                    any_missing = true;
                    if (any_found) return error.Malformed;
                }
            }
        }
        if (!any_missing) {
            var out: [32]u8 = undefined;
            h.final(&out);
            return out;
        }
    } else |e| switch (e) {
        error.OutOfMemory => return error.OutOfMemory,
        error.FileNotFound => {},
        else => return error.Malformed,
    }

    // 3. Single un-indexed `model.safetensors` fallback (e.g. single-file BF16 checkpoint).
    if (bundle.isRegularFile(io, dir, "model.safetensors")) {
        var opened = bundle.openSafetensorsHeaderFile(gpa, io, dir, "model.safetensors", max_folded_hdr_bytes) catch |e| return switch (e) {
            error.OutOfMemory => error.OutOfMemory,
            error.Missing, error.Malformed => error.Malformed,
        };
        defer opened.deinit(io);
        var h = base_h;
        var any_found = false;
        var any_missing = false;
        for (indices) |idx| {
            for (anchor_tails) |tail| {
                var cb: [128]u8 = undefined;
                const canon = std.fmt.bufPrint(&cb, "{s}.{d}.{s}", .{ canon_pfx, idx, tail }) catch return error.Malformed;
                var kb: [144]u8 = undefined;
                const alt = std.fmt.bufPrint(&kb, "{s}.{d}.{s}", .{ alt_pfx, idx, tail }) catch return error.Malformed;
                const hit = bundle.hashFirstMatchingTensorHead(io, &opened, &.{ canon, alt }, canon, &h) catch return error.Malformed;
                if (hit) any_found = true else any_missing = true;
            }
        }
        if (!any_missing) {
            var out: [32]u8 = undefined;
            h.final(&out);
            return out;
        }
        if (any_found) return error.Malformed;
    }

    if (per_unit_partial) return error.Malformed;
    return null;
}

fn computeInvariantTrunkAnchorSha256(
    gpa: std.mem.Allocator,
    io: std.Io,
    dir: std.Io.Dir,
    sorted_layers: []const u32,
) error{ OutOfMemory, Malformed }!?[32]u8 {
    var base_h = std.crypto.hash.sha2.Sha256.init(.{});
    base_h.update("sushi-dsv41-base-trunk-v2\n");
    var len_buf: [8]u8 = undefined;
    std.mem.writeInt(u64, &len_buf, sorted_layers.len, .little);
    base_h.update(&len_buf);
    for (sorted_layers) |li| {
        var lb: [4]u8 = undefined;
        std.mem.writeInt(u32, &lb, li, .little);
        base_h.update(&lb);
    }
    return computeInvariantAnchorsDsv41(gpa, io, dir, sorted_layers, .trunk, base_h);
}

fn computeInvariantDsparkAnchorSha256(
    gpa: std.mem.Allocator,
    io: std.Io,
    dir: std.Io.Dir,
    n_mtp: u32,
) error{ OutOfMemory, Malformed }!?[32]u8 {
    const stages = try gpa.alloc(u32, n_mtp);
    defer gpa.free(stages);
    for (stages, 0..) |*slot, si| slot.* = @intCast(si);
    var base_h = std.crypto.hash.sha2.Sha256.init(.{});
    base_h.update("sushi-dsv41-base-dspark-v2\n");
    var n_buf: [4]u8 = undefined;
    std.mem.writeInt(u32, &n_buf, n_mtp, .little);
    base_h.update(&n_buf);
    return computeInvariantAnchorsDsv41(gpa, io, dir, stages, .dspark, base_h);
}

/// Verified header metadata of `<loop_dir>/folded_trunk.safetensors`.
pub const FoldedMeta = struct {
    adapter_core_sha256: [32]u8,
    has_core_sha: bool,
    adapter_coda_sha256: [32]u8,
    has_coda_sha: bool,
    base_trunk_sha256: [32]u8,
    rate_n: u32,
    lora_scale: f32,
    core_start: u32,
    core_end: u32,
    coda_layers: u32,
    calib_rows: u64,
    header_sha256: [32]u8,
    resident_bytes: u64,

    pub fn digest(self: *const FoldedMeta) u64 {
        var h = std.crypto.hash.sha2.Sha256.init(.{});
        h.update(folded_format ++ "\x00");
        h.update(&self.header_sha256);
        h.update(std.mem.asBytes(&self.rate_n));
        var out: [32]u8 = undefined;
        h.final(&out);
        return std.mem.readInt(u64, out[0..8], .little) | 1;
    }
};

/// Result of verifying `<loop_dir>/folded_trunk.safetensors` against a loaded loop export and base pack.
pub const FoldedCheck = union(enum) {
    absent,
    skipped_live_env,
    verified: FoldedMeta,
    mismatch: []const u8,
};

const parseMetaHex32 = bundle.jsonHex32;
const parseMetaStr = bundle.metaStr;
const parseMetaU32 = bundle.metaU32;
const parseMetaU64 = bundle.metaU64;
const parseMetaF32 = bundle.metaF32;
const parseMetaBool = bundle.metaBool;

fn validStqRateN(n: u32) bool {
    // Valid EXL3/STQ packed column widths: 1.5..8.0 bpw in 0.125 steps (`n = k * 16`, even in 24..128).
    return n >= 24 and n <= 128 and (n % 2 == 0);
}

fn checkSafetensorsEntry(root: std.json.ObjectMap, name: []const u8, want_dtype: []const u8, want_shape: []const usize, data_len: u64, bytes_out: *u64) bool {
    const tv = root.get(name) orelse return false;
    if (tv != .object) return false;
    const t = tv.object;
    const dt = t.get("dtype") orelse return false;
    if (dt != .string or !std.mem.eql(u8, dt.string, want_dtype)) return false;
    const sh = t.get("shape") orelse return false;
    if (sh != .array or sh.array.items.len != want_shape.len) return false;
    var elems: u64 = 1;
    for (sh.array.items, want_shape) |got_d, want_d| {
        if (got_d != .integer or got_d.integer < 0) return false;
        const d_u: u64 = @intCast(got_d.integer);
        if (d_u != want_d) return false;
        elems = std.math.mul(u64, elems, d_u) catch return false;
    }
    const item_bytes: u64 = if (std.mem.eql(u8, want_dtype, "F32") or std.mem.eql(u8, want_dtype, "U32") or std.mem.eql(u8, want_dtype, "I32"))
        4
    else
        2; // U16, F16, and BF16 are all 2 bytes
    const want_bytes = std.math.mul(u64, elems, item_bytes) catch return false;
    const off = t.get("data_offsets") orelse return false;
    if (off != .array or off.array.items.len != 2) return false;
    if (off.array.items[0] != .integer or off.array.items[1] != .integer) return false;
    if (off.array.items[0].integer < 0 or off.array.items[1].integer < 0) return false;
    const lo: u64 = @intCast(off.array.items[0].integer);
    const hi: u64 = @intCast(off.array.items[1].integer);
    if (lo > hi or hi > data_len or hi - lo != want_bytes) return false;
    bytes_out.* +|= want_bytes;
    return true;
}

fn verifyFoldedTensors(root: std.json.ObjectMap, adapted: []const u32, geom: lora.Geometry, rate_n: u32, data_len: u64) ?u64 {
    if (geom.dim % 128 != 0 or geom.q_lora % 128 != 0 or geom.q_out % 128 != 0 or geom.kv_out % 128 != 0 or
        geom.o_groups == 0 or geom.gin % 128 != 0 or geom.o_lora % 128 != 0 or geom.o_in % 128 != 0 or geom.inter % 128 != 0)
        return null;
    var total_bytes: u64 = 0;
    const rn: usize = rate_n;
    const shapes = [8][2]usize{
        .{ geom.dim, geom.q_lora }, // wq_a
        .{ geom.dim, geom.kv_out }, // wkv
        .{ geom.q_lora, geom.q_out }, // wq_b
        .{ geom.gin, geom.o_lora }, // wo_a (grouped by o_groups)
        .{ geom.o_in, geom.dim }, // wo_b
        .{ geom.dim, geom.inter }, // shared w1
        .{ geom.dim, geom.inter }, // shared w3
        .{ geom.inter, geom.dim }, // shared w2
    };
    for (adapted) |li| {
        for (folded_matrix_tails, shapes, 0..) |tail, sh, mi| {
            var kb: [128]u8 = undefined;
            const t_name = std.fmt.bufPrint(&kb, "model.layers.{d}.{s}.trellis", .{ li, tail }) catch return null;
            var ub: [128]u8 = undefined;
            const u_name = std.fmt.bufPrint(&ub, "model.layers.{d}.{s}.suh", .{ li, tail }) catch return null;
            var vb: [128]u8 = undefined;
            const v_name = std.fmt.bufPrint(&vb, "model.layers.{d}.{s}.svh", .{ li, tail }) catch return null;
            const grouped = mi == 3; // attn.wo_a
            if (grouped) {
                const t_sh = [4]usize{ geom.o_groups, sh[0] / 16, sh[1] / 16, rn };
                const u_sh = [2]usize{ geom.o_groups, sh[0] };
                const v_sh = [2]usize{ geom.o_groups, sh[1] };
                if (!checkSafetensorsEntry(root, t_name, "U16", &t_sh, data_len, &total_bytes) or
                    !checkSafetensorsEntry(root, u_name, "F16", &u_sh, data_len, &total_bytes) or
                    !checkSafetensorsEntry(root, v_name, "F16", &v_sh, data_len, &total_bytes))
                    return null;
            } else {
                const t_sh = [3]usize{ sh[0] / 16, sh[1] / 16, rn };
                const u_sh = [1]usize{sh[0]};
                const v_sh = [1]usize{sh[1]};
                if (!checkSafetensorsEntry(root, t_name, "U16", &t_sh, data_len, &total_bytes) or
                    !checkSafetensorsEntry(root, u_name, "F16", &u_sh, data_len, &total_bytes) or
                    !checkSafetensorsEntry(root, v_name, "F16", &v_sh, data_len, &total_bytes))
                    return null;
            }
        }
    }
    return total_bytes;
}

/// Verifies `<loop_dir>/folded_trunk.safetensors` against `ex`, `geom`, and `pack_dir`.
/// Never fails catastrophically: returns `.absent`, `.skipped_live_env`, `.verified`, or `.mismatch`
/// with a human-readable diagnostic so callers cleanly fall back to live LoRA.
pub fn inspectFoldedTrunk(
    gpa: std.mem.Allocator,
    io: std.Io,
    loop_dir: []const u8,
    pack_dir: []const u8,
    ex: *const Loaded,
    geom: lora.Geometry,
) FoldedCheck {
    if (liveOverrideOn()) return .skipped_live_env;
    var ldir = std.Io.Dir.cwd().openDir(io, loop_dir, .{}) catch return .absent;
    defer ldir.close(io);
    const f = ldir.openFile(io, folded_filename, .{}) catch |e| {
        return if (e == error.FileNotFound) .absent else .{ .mismatch = "cannot open folded_trunk.safetensors" };
    };
    defer f.close(io);
    const st = f.stat(io) catch return .{ .mismatch = "cannot stat folded_trunk.safetensors" };
    if (st.kind != .file or st.size < 8) return .{ .mismatch = "folded_trunk.safetensors is truncated" };
    var hlen_b: [8]u8 = undefined;
    if ((f.readPositionalAll(io, &hlen_b, 0) catch return .{ .mismatch = "failed reading folded_trunk.safetensors header length" }) != 8)
        return .{ .mismatch = "folded_trunk.safetensors header length truncated" };
    const hlen = std.mem.readInt(u64, &hlen_b, .little);
    if (hlen == 0 or hlen > max_folded_hdr_bytes or hlen > st.size - 8)
        return .{ .mismatch = "folded_trunk.safetensors header length out of bounds" };
    const hdr = gpa.alloc(u8, @intCast(hlen)) catch return .{ .mismatch = "out of memory reading folded_trunk.safetensors header" };
    defer gpa.free(hdr);
    if ((f.readPositionalAll(io, hdr, 8) catch return .{ .mismatch = "failed reading folded_trunk.safetensors header" }) != hdr.len)
        return .{ .mismatch = "folded_trunk.safetensors header truncated" };
    const data_len: u64 = st.size - 8 - hlen;

    const parsed = std.json.parseFromSlice(std.json.Value, gpa, hdr, .{ .duplicate_field_behavior = .@"error" }) catch
        return .{ .mismatch = "folded_trunk.safetensors header is not valid JSON" };
    defer parsed.deinit();
    if (parsed.value != .object) return .{ .mismatch = "folded_trunk.safetensors header is not a JSON object" };
    const root = parsed.value.object;
    const meta_v = root.get("__metadata__") orelse return .{ .mismatch = "folded_trunk.safetensors missing __metadata__" };
    if (meta_v != .object) return .{ .mismatch = "folded_trunk.safetensors __metadata__ is not an object" };
    const md = meta_v.object;

    const fmt_s = parseMetaStr(md, "format") orelse return .{ .mismatch = "folded_trunk.safetensors missing format" };
    if (!std.mem.eql(u8, fmt_s, folded_format)) return .{ .mismatch = "folded_trunk.safetensors format version mismatch" };
    const codec_s = parseMetaStr(md, "codec") orelse return .{ .mismatch = "folded_trunk.safetensors missing codec" };
    if (!std.mem.eql(u8, codec_s, folded_codec)) return .{ .mismatch = "folded_trunk.safetensors codec is not spec1-w15" };
    const quant_s = parseMetaStr(md, "quantizer") orelse return .{ .mismatch = "folded_trunk.safetensors missing quantizer" };
    if (!std.mem.eql(u8, quant_s, folded_quantizer)) return .{ .mismatch = "folded_trunk.safetensors quantizer is not ldlq" };

    const rate_n = parseMetaU32(md, "rate_n") orelse return .{ .mismatch = "folded_trunk.safetensors invalid rate_n" };
    if (!validStqRateN(rate_n)) return .{ .mismatch = "folded_trunk.safetensors unsupported rate_n" };
    const lora_scale = parseMetaF32(md, "lora_scale") orelse return .{ .mismatch = "folded_trunk.safetensors invalid lora_scale" };
    if (@abs(lora_scale - ex.meta.lora_scale) > 1e-5 * @max(@as(f32, 1.0), @abs(ex.meta.lora_scale)))
        return .{ .mismatch = "folded_trunk.safetensors lora_scale does not match loop.json" };
    const core_start = parseMetaU32(md, "core_start") orelse return .{ .mismatch = "folded_trunk.safetensors invalid core_start" };
    const core_end = parseMetaU32(md, "core_end") orelse return .{ .mismatch = "folded_trunk.safetensors invalid core_end" };
    const coda_layers = parseMetaU32(md, "coda_layers") orelse return .{ .mismatch = "folded_trunk.safetensors invalid coda_layers" };
    const calib_rows = parseMetaU64(md, "calib_rows") orelse return .{ .mismatch = "folded_trunk.safetensors invalid calib_rows" };
    if (core_start != ex.meta.core_start or core_end != ex.meta.core_end)
        return .{ .mismatch = "folded_trunk.safetensors core span does not match loop.json" };
    const expected_coda: u32 = if (ex.coda) |c| @intCast(c.layers.len) else 0;
    if (coda_layers != expected_coda)
        return .{ .mismatch = "folded_trunk.safetensors coda_layers does not match coda adapter" };

    // Verify adapter SHA-256 bindings.
    var core_sha: [32]u8 = @splat(0);
    if (ex.core) |c| {
        core_sha = parseMetaHex32(md, "adapter_core_sha256") orelse return .{ .mismatch = "folded_trunk.safetensors missing adapter_core_sha256" };
        if (!std.mem.eql(u8, &core_sha, &c.sha256))
            return .{ .mismatch = "folded_trunk.safetensors adapter_core_sha256 does not match core/adapter.safetensors" };
    } else if (parseMetaStr(md, "adapter_core_sha256")) |s| {
        if (s.len != 0) return .{ .mismatch = "folded_trunk.safetensors expects a core adapter that is absent" };
    }

    var coda_sha: [32]u8 = @splat(0);
    if (ex.coda) |c| {
        coda_sha = parseMetaHex32(md, "adapter_coda_sha256") orelse return .{ .mismatch = "folded_trunk.safetensors missing adapter_coda_sha256" };
        if (!std.mem.eql(u8, &coda_sha, &c.sha256))
            return .{ .mismatch = "folded_trunk.safetensors adapter_coda_sha256 does not match coda/adapter.safetensors" };
    } else if (parseMetaStr(md, "adapter_coda_sha256")) |s| {
        if (s.len != 0) return .{ .mismatch = "folded_trunk.safetensors expects a coda adapter that is absent" };
    }

    const want_base_sha = parseMetaHex32(md, "base_trunk_sha256") orelse return .{ .mismatch = "folded_trunk.safetensors missing base_trunk_sha256" };

    // Collect all adapted layers from core + coda.
    var adapted: std.ArrayList(u32) = .empty;
    defer adapted.deinit(gpa);
    if (ex.core) |c| for (c.layers) |al| adapted.append(gpa, al.index) catch return .{ .mismatch = "out of memory verifying folded_trunk.safetensors" };
    if (ex.coda) |c| for (c.layers) |al| adapted.append(gpa, al.index) catch return .{ .mismatch = "out of memory verifying folded_trunk.safetensors" };
    if (adapted.items.len == 0) return .{ .mismatch = "no adapted layers to bind from folded_trunk.safetensors" };

    if (pack_dir.len == 0) return .{ .mismatch = "missing base pack directory to verify folded_trunk.safetensors base_trunk_sha256" };
    const base_ok = matchesBaseTrunkSha256(gpa, io, pack_dir, adapted.items, &want_base_sha) catch
        return .{ .mismatch = "could not hash base pack trunk shards for folded_trunk.safetensors" };
    if (!base_ok)
        return .{ .mismatch = "folded_trunk.safetensors base_trunk_sha256 does not match this pack" };

    // Verify every expected tensor key, dtype, shape, and offset for every adapted layer.
    const total_bytes = verifyFoldedTensors(root, adapted.items, geom, rate_n, data_len) orelse
        return .{ .mismatch = "folded_trunk.safetensors missing or mismatched trunk tensor shape" };

    var hdr_sha: [32]u8 = undefined;
    var hh = std.crypto.hash.sha2.Sha256.init(.{});
    hh.update(hdr);
    var sz_b: [8]u8 = undefined;
    std.mem.writeInt(u64, &sz_b, st.size, .little);
    hh.update(&sz_b);
    hh.final(&hdr_sha);

    return .{ .verified = .{
        .adapter_core_sha256 = core_sha,
        .has_core_sha = ex.core != null,
        .adapter_coda_sha256 = coda_sha,
        .has_coda_sha = ex.coda != null,
        .base_trunk_sha256 = want_base_sha,
        .rate_n = rate_n,
        .lora_scale = lora_scale,
        .core_start = core_start,
        .core_end = core_end,
        .coda_layers = coda_layers,
        .calib_rows = calib_rows,
        .header_sha256 = hdr_sha,
        .resident_bytes = total_bytes,
    } };
}

const AdapterConfigHeader = struct {
    sha256: [32]u8,
    layers: []u32,
};

fn readAdapterConfigHeader(gpa: std.mem.Allocator, io: std.Io, loop_dir: std.Io.Dir, sub_dir: []const u8) ?AdapterConfigHeader {
    var sub = loop_dir.openDir(io, sub_dir, .{}) catch return null;
    defer sub.close(io);
    const raw = sub.readFileAlloc(io, "adapter_config.json", gpa, .limited(max_json_bytes)) catch return null;
    defer gpa.free(raw);
    const parsed = std.json.parseFromSlice(std.json.Value, gpa, raw, .{ .duplicate_field_behavior = .@"error" }) catch return null;
    defer parsed.deinit();
    if (parsed.value != .object) return null;
    const o = parsed.value.object;
    const sha = parseMetaHex32(o, "adapter_sha256") orelse return null;
    const lv = o.get("adapter_layers") orelse return null;
    if (lv != .array or lv.array.items.len == 0) return null;
    const layers = gpa.alloc(u32, lv.array.items.len) catch return null;
    for (lv.array.items, 0..) |item, i| {
        layers[i] = uint(item) orelse {
            gpa.free(layers);
            return null;
        };
    }
    return .{ .sha256 = sha, .layers = layers };
}

pub const FoldedProbe = struct {
    resident_bytes: u64,
    rate_n: u32,
};

pub const LoadEstimate = struct {
    resident_bytes: u64,
    folded_rate_n: u32 = 0,
};

/// Fast header-only verification of `<loop_dir>/folded_trunk.safetensors` for pre-load budget estimation
/// and pipeline manifest `scopeKey` stamping: verifies all `__metadata__` bindings (format, codec, quantizer,
/// `rate_n`, `lora_scale`, core/coda geometry, `adapter_{core,coda}_sha256` via `adapter_config.json`,
/// `base_trunk_sha256` against `pack_dir`) and every tensor's shape & `data_offsets` bounds.
/// Returns `null` when absent, disabled by `SUSHI_LOOP_LIVE=1`, or on any mismatch/truncation so callers
/// bill live LoRA + `shared_gu` and keep `folded_rate_n = 0`.
pub fn probeFoldedTrunk(
    gpa: std.mem.Allocator,
    io: std.Io,
    loop_dir: []const u8,
    pack_dir: []const u8,
    mt: Meta,
    geom: lora.Geometry,
) ?FoldedProbe {
    if (liveOverrideOn()) return null;
    if (pack_dir.len == 0) return null;
    var d = std.Io.Dir.cwd().openDir(io, loop_dir, .{}) catch return null;
    defer d.close(io);
    var st_hdr = bundle.readSafetensorsHeaderFile(gpa, io, d, folded_filename, max_folded_hdr_bytes) catch return null;
    defer st_hdr.deinit();
    const data_len: u64 = st_hdr.data_len;
    const root = st_hdr.object();
    const md_v = root.get("__metadata__") orelse return null;
    if (md_v != .object) return null;
    const md = md_v.object;

    const fmt_s = parseMetaStr(md, "format") orelse return null;
    if (!std.mem.eql(u8, fmt_s, folded_format)) return null;
    const codec_s = parseMetaStr(md, "codec") orelse return null;
    if (!std.mem.eql(u8, codec_s, folded_codec)) return null;
    const quant_s = parseMetaStr(md, "quantizer") orelse return null;
    if (!std.mem.eql(u8, quant_s, folded_quantizer)) return null;

    const rate_n = parseMetaU32(md, "rate_n") orelse return null;
    if (!validStqRateN(rate_n)) return null;
    const lora_scale = parseMetaF32(md, "lora_scale") orelse return null;
    if (@abs(lora_scale - mt.lora_scale) > 1e-5 * @max(@as(f32, 1.0), @abs(mt.lora_scale))) return null;
    const cs = parseMetaU32(md, "core_start") orelse return null;
    const ce = parseMetaU32(md, "core_end") orelse return null;
    const coda_layers = parseMetaU32(md, "coda_layers") orelse return null;
    _ = parseMetaU64(md, "calib_rows") orelse return null;
    if (cs != mt.core_start or ce != mt.core_end) return null;

    var adapted: std.ArrayList(u32) = .empty;
    defer adapted.deinit(gpa);
    if (mt.has_core) {
        const core_hdr = readAdapterConfigHeader(gpa, io, d, "core") orelse return null;
        defer gpa.free(core_hdr.layers);
        const want_core = parseMetaHex32(md, "adapter_core_sha256") orelse return null;
        if (!std.mem.eql(u8, &want_core, &core_hdr.sha256)) return null;
        for (core_hdr.layers) |li| {
            if (li < mt.core_start or li >= mt.core_end) return null;
            adapted.append(gpa, li) catch return null;
        }
    } else if (parseMetaStr(md, "adapter_core_sha256")) |s| {
        if (s.len != 0) return null;
    }

    var expected_coda: u32 = 0;
    if (mt.has_coda) {
        const coda_hdr = readAdapterConfigHeader(gpa, io, d, "coda") orelse return null;
        defer gpa.free(coda_hdr.layers);
        const want_coda = parseMetaHex32(md, "adapter_coda_sha256") orelse return null;
        if (!std.mem.eql(u8, &want_coda, &coda_hdr.sha256)) return null;
        expected_coda = @intCast(coda_hdr.layers.len);
        for (coda_hdr.layers) |li| {
            if (li < mt.core_end or li >= geom.layers) return null;
            adapted.append(gpa, li) catch return null;
        }
    } else if (parseMetaStr(md, "adapter_coda_sha256")) |s| {
        if (s.len != 0) return null;
    }
    if (coda_layers != expected_coda or adapted.items.len == 0) return null;

    const want_base_sha = parseMetaHex32(md, "base_trunk_sha256") orelse return null;
    const base_ok = matchesBaseTrunkSha256(gpa, io, pack_dir, adapted.items, &want_base_sha) catch return null;
    if (!base_ok) return null;

    const total_bytes = verifyFoldedTensors(root, adapted.items, geom, rate_n, data_len) orelse return null;
    return .{ .resident_bytes = total_bytes, .rate_n = rate_n };
}

/// Fast header-only estimate of resident GPU bytes across `entry.safetensors` plus either the verified
/// `folded_trunk.safetensors` payload (when present and not disabled by `SUSHI_LOOP_LIVE`) or live
/// `core/` + `coda/` adapters + non-destructive `shared_gu`. Also returns `folded_rate_n` (`0` for live LoRA)
/// so pre-load pipeline manifest keys match post-load `warmup.warmLoad`.
pub fn estimateResidentBytesForLoad(
    gpa: std.mem.Allocator,
    io: std.Io,
    dir_path: []const u8,
    pack_dir: []const u8,
    mt: Meta,
    geom: lora.Geometry,
    has_stq_trunk: bool,
) Error!LoadEstimate {
    if (has_stq_trunk) {
        if (probeFoldedTrunk(gpa, io, dir_path, pack_dir, mt, geom)) |fp| {
            var d = std.Io.Dir.cwd().openDir(io, dir_path, .{}) catch return error.LoopMissing;
            defer d.close(io);
            const entry_bytes = try safetensorsF32ResidentBytes(gpa, io, d, "entry.safetensors");
            return .{ .resident_bytes = entry_bytes +| fp.resident_bytes, .folded_rate_n = fp.rate_n };
        }
    }
    var bytes = try estimateResidentBytesFromDir(gpa, io, dir_path, mt);
    bytes +|= estimateSharedGuBytes(@intCast(geom.dim), @intCast(geom.inter), @intCast(geom.layers), has_stq_trunk, mt);
    return .{ .resident_bytes = bytes, .folded_rate_n = 0 };
}

// ── calibrated LDLQ folded DSpark (`folded_dspark.safetensors`) ──────────

/// Model-agnostic DSpark geometry for verifying `<loop_dir>/folded_dspark.safetensors` without importing `dsv41_config`.
pub const DsparkGeometry = struct {
    lora: lora.Geometry,
    n_mtp: u32,
    n_targets: u32,
    vocab: u32,
    markov_rank: u32,
    heads: u32 = 0,
    head_dim: u32 = 0,
    hc_mult: u32 = 0,
    dspark_experts: u32 = 0,

    pub fn of(c: anytype) DsparkGeometry {
        return .{
            .lora = lora.Geometry.of(c),
            .n_mtp = c.n_mtp,
            .n_targets = c.dspark.n_targets,
            .vocab = c.vocab,
            .markov_rank = c.dspark.rank,
            .heads = c.heads,
            .head_dim = c.head_dim,
            .hc_mult = c.hc_mult,
            .dspark_experts = c.dspark.experts,
        };
    }
};

/// Verified header metadata of `<loop_dir>/folded_dspark.safetensors`.
pub const FoldedDsparkMeta = struct {
    base_dspark_sha256: [32]u8,
    adapter_sha256: [32]u8,
    rate_n: u32,
    n_mtp: u32,
    has_markov: bool,
    has_extras: bool = false,
    /// Optional block size override (`0` = inherit base pack, `1..=folded_dspark_max_block`).
    block_size: u32 = 0,
    lora_scale: f32,
    used_grams: bool,
    header_sha256: [32]u8,
    resident_bytes: u64,

    pub fn digest(self: *const FoldedDsparkMeta) u64 {
        var h = std.crypto.hash.sha2.Sha256.init(.{});
        h.update(folded_dspark_format ++ "\x00");
        h.update(&self.header_sha256);
        h.update(std.mem.asBytes(&self.rate_n));
        h.update(&[_]u8{@intFromBool(self.has_markov)});
        if (self.has_extras or self.block_size != 0) {
            h.update(&[_]u8{@intFromBool(self.has_extras)});
            h.update(std.mem.asBytes(&self.block_size));
        }
        var out: [32]u8 = undefined;
        h.final(&out);
        return std.mem.readInt(u64, out[0..8], .little) | 1;
    }
};

/// Header-only probe result for `<loop_dir>/folded_dspark.safetensors`.
pub const FoldedDsparkProbe = struct {
    resident_bytes: u64,
    rate_n: u32,
    has_extras: bool = false,
    block_size: u32 = 0,
};

/// Result of verifying `<loop_dir>/folded_dspark.safetensors` against a base pack.
pub const FoldedDsparkCheck = union(enum) {
    absent,
    skipped_env,
    verified: FoldedDsparkMeta,
    mismatch: []const u8,
};

/// Fast (`< 2 ms`) deterministic SHA-256 over the pack's base DSpark stages (`0..n_mtp-1`).
/// Prefers invariant unquantized, untuned checkpoint anchors (`mtp.{si}.hc_attn_fn` and
/// `mtp.{si}.hc_ffn_fn`, hashing `(canon_name, dtype, shape, first 4 KB)`) so the digest is:
/// - **identical** across safetensors `__metadata__` stamps (e.g. `pack_revision: "2.0"`),
/// - **identical** across MTP STQ bitwidths (`1.75bpw` `k=4`, `2.7bpw` `k=5`, BF16) of the same checkpoint,
/// - **distinct** across different checkpoints (`1017` vs `1214`) or mutated anchor weights.
/// Falls back to `v1` shard-header hashing only for synthetic header-only fixtures lacking anchors;
/// malformed, truncated, partial, or unsafe-path anchor shards fail closed with `error.BaseDsparkMissing`.
pub fn computeBaseDsparkSha256(
    gpa: std.mem.Allocator,
    io: std.Io,
    pack_dir: []const u8,
    n_mtp: u32,
) ![32]u8 {
    if (pack_dir.len == 0 or n_mtp == 0) return error.BaseDsparkMissing;
    var dir = std.Io.Dir.cwd().openDir(io, pack_dir, .{ .iterate = true }) catch return error.BaseDsparkMissing;
    defer dir.close(io);

    if (computeInvariantDsparkAnchorSha256(gpa, io, dir, n_mtp) catch |e| return switch (e) {
        error.OutOfMemory => error.OutOfMemory,
        error.Malformed => error.BaseDsparkMissing,
    }) |digest| {
        return digest;
    }

    return computeBaseDsparkSha256V1(gpa, io, dir, n_mtp);
}

/// Verifies `want` against `pack_dir`'s `v2` invariant DSpark anchor digest first, falling back to
/// legacy `v1` shard-header verification for already-folded bundles on their exact pack.
/// Malformed/corrupt anchor shards fail closed without consulting `v1`.
fn matchesBaseDsparkSha256(
    gpa: std.mem.Allocator,
    io: std.Io,
    pack_dir: []const u8,
    n_mtp: u32,
    want: *const [32]u8,
) error{ BaseDsparkMissing, OutOfMemory }!bool {
    if (pack_dir.len == 0 or n_mtp == 0) return error.BaseDsparkMissing;
    var dir = std.Io.Dir.cwd().openDir(io, pack_dir, .{ .iterate = true }) catch return error.BaseDsparkMissing;
    defer dir.close(io);

    const v2_opt = computeInvariantDsparkAnchorSha256(gpa, io, dir, n_mtp) catch |e| return switch (e) {
        error.OutOfMemory => error.OutOfMemory,
        error.Malformed => error.BaseDsparkMissing,
    };
    if (v2_opt) |v2| {
        if (std.mem.eql(u8, &v2, want)) return true;
        const v1 = computeBaseDsparkSha256V1(gpa, io, dir, n_mtp) catch |e| return switch (e) {
            error.OutOfMemory => error.OutOfMemory,
            else => false,
        };
        return std.mem.eql(u8, &v1, want);
    }
    const v1 = try computeBaseDsparkSha256V1(gpa, io, dir, n_mtp);
    return std.mem.eql(u8, &v1, want);
}

/// Legacy `v1` shard-header + file-size SHA-256 over the pack's base DSpark shards (`0..n_mtp-1`).
fn computeBaseDsparkSha256V1(
    gpa: std.mem.Allocator,
    io: std.Io,
    dir: std.Io.Dir,
    n_mtp: u32,
) error{ BaseDsparkMissing, OutOfMemory }![32]u8 {
    var shards: std.ArrayList([]u8) = .empty;
    defer {
        for (shards.items) |s| gpa.free(s);
        shards.deinit(gpa);
    }
    var seen = std.StringHashMap(void).init(gpa);
    defer seen.deinit();

    // 1. Prefer per-stage `model-mtp-trunk-{si}.safetensors` when present for every stage.
    var all_per_stage = true;
    for (0..n_mtp) |si| {
        var nb: [48]u8 = undefined;
        const name = std.fmt.bufPrint(&nb, "model-mtp-trunk-{d}.safetensors", .{si}) catch return error.BaseDsparkMissing;
        if (!bundle.isRegularFile(io, dir, name)) {
            all_per_stage = false;
            break;
        }
    }
    if (all_per_stage) {
        for (0..n_mtp) |si| {
            var nb: [48]u8 = undefined;
            const name = std.fmt.bufPrint(&nb, "model-mtp-trunk-{d}.safetensors", .{si}) catch return error.BaseDsparkMissing;
            try bundle.addUniqueShard(gpa, &shards, &seen, name);
        }
    } else if (dir.readFileAlloc(io, "model.safetensors.index.json", gpa, .limited(64 << 20))) |idx_raw| {
        defer gpa.free(idx_raw);
        const parsed = std.json.parseFromSlice(std.json.Value, gpa, idx_raw, .{ .duplicate_field_behavior = .@"error" }) catch |e| return switch (e) {
            error.OutOfMemory => error.OutOfMemory,
            else => error.BaseDsparkMissing,
        };
        defer parsed.deinit();
        if (parsed.value != .object) return error.BaseDsparkMissing;
        const wm_v = parsed.value.object.get("weight_map") orelse return error.BaseDsparkMissing;
        if (wm_v != .object) return error.BaseDsparkMissing;
        const wm = wm_v.object;

        // main_proj
        {
            var found_file: ?[]const u8 = null;
            for ([_][]const u8{ "mtp.0.main_proj.trellis", "mtp.0.main_proj.weight" }) |k| {
                if (found_file == null) if (wm.get(k)) |fv| if (fv == .string) {
                    found_file = fv.string;
                };
            }
            const fname = found_file orelse return error.BaseDsparkMissing;
            try bundle.addUniqueShard(gpa, &shards, &seen, fname);
        }
        // Per-stage 8 trunk linears
        for (0..n_mtp) |si| {
            for (folded_matrix_tails) |tail| {
                var kb: [128]u8 = undefined;
                var found_file: ?[]const u8 = null;
                inline for (.{ "mtp.{d}.{s}.trellis", "mtp.{d}.{s}.weight" }) |fmt_str| {
                    if (found_file == null) {
                        const k = std.fmt.bufPrint(&kb, fmt_str, .{ si, tail }) catch "";
                        if (wm.get(k)) |fv| if (fv == .string) {
                            found_file = fv.string;
                        };
                    }
                }
                const fname = found_file orelse return error.BaseDsparkMissing;
                try bundle.addUniqueShard(gpa, &shards, &seen, fname);
            }
        }
    } else |e| switch (e) {
        error.OutOfMemory => return error.OutOfMemory,
        else => {
            bundle.collectModelShards(gpa, io, dir, &shards, &seen) catch |ce| return switch (ce) {
                error.OutOfMemory => error.OutOfMemory,
                else => error.BaseDsparkMissing,
            };
        },
    }
    if (shards.items.len == 0) return error.BaseDsparkMissing;

    var h = std.crypto.hash.sha2.Sha256.init(.{});
    h.update("sushi-dsv41-base-dspark-v1\n");
    var n_buf: [4]u8 = undefined;
    std.mem.writeInt(u32, &n_buf, n_mtp, .little);
    h.update(&n_buf);
    bundle.hashSafetensorsShardHeaders(gpa, io, dir, shards.items, max_folded_hdr_bytes, &h) catch |e| return switch (e) {
        error.OutOfMemory => error.OutOfMemory,
        error.Missing => error.BaseDsparkMissing,
    };
    var out: [32]u8 = undefined;
    h.final(&out);
    return out;
}

fn verifyFoldedDsparkTensors(root: std.json.ObjectMap, dgeom: DsparkGeometry, rate_n: u32, has_markov: bool, has_extras: bool, data_len: u64) ?u64 {
    const geom = dgeom.lora;
    if (dgeom.n_mtp == 0 or dgeom.n_targets == 0) return null;
    if (geom.dim % 128 != 0 or geom.q_lora % 128 != 0 or geom.q_out % 128 != 0 or geom.kv_out % 128 != 0 or
        geom.o_groups == 0 or geom.gin % 128 != 0 or geom.o_lora % 128 != 0 or geom.o_in % 128 != 0 or geom.inter % 128 != 0)
        return null;
    const main_in = std.math.mul(usize, dgeom.n_targets, geom.dim) catch return null;
    if (main_in % 128 != 0) return null;

    var total_bytes: u64 = 0;
    const rn: usize = rate_n;

    // 1. mtp.0.main_proj.{trellis,suh,svh}
    {
        const t_sh = [3]usize{ main_in / 16, geom.dim / 16, rn };
        const u_sh = [1]usize{main_in};
        const v_sh = [1]usize{geom.dim};
        if (!checkSafetensorsEntry(root, "mtp.0.main_proj.trellis", "U16", &t_sh, data_len, &total_bytes) or
            !checkSafetensorsEntry(root, "mtp.0.main_proj.suh", "F16", &u_sh, data_len, &total_bytes) or
            !checkSafetensorsEntry(root, "mtp.0.main_proj.svh", "F16", &v_sh, data_len, &total_bytes))
            return null;
    }

    // 2. Per-stage 8 dense trunk linears for si in 0..n_mtp
    const shapes = [8][2]usize{
        .{ geom.dim, geom.q_lora }, // wq_a
        .{ geom.dim, geom.kv_out }, // wkv
        .{ geom.q_lora, geom.q_out }, // wq_b
        .{ geom.gin, geom.o_lora }, // wo_a (grouped by o_groups)
        .{ geom.o_in, geom.dim }, // wo_b
        .{ geom.dim, geom.inter }, // shared w1
        .{ geom.dim, geom.inter }, // shared w3
        .{ geom.inter, geom.dim }, // shared w2
    };
    for (0..dgeom.n_mtp) |si| {
        for (folded_matrix_tails, shapes, 0..) |tail, sh, mi| {
            var kb: [128]u8 = undefined;
            const t_name = std.fmt.bufPrint(&kb, "mtp.{d}.{s}.trellis", .{ si, tail }) catch return null;
            var ub: [128]u8 = undefined;
            const u_name = std.fmt.bufPrint(&ub, "mtp.{d}.{s}.suh", .{ si, tail }) catch return null;
            var vb: [128]u8 = undefined;
            const v_name = std.fmt.bufPrint(&vb, "mtp.{d}.{s}.svh", .{ si, tail }) catch return null;
            if (mi == 3) {
                const t_sh = [4]usize{ geom.o_groups, sh[0] / 16, sh[1] / 16, rn };
                const u_sh = [2]usize{ geom.o_groups, sh[0] };
                const v_sh = [2]usize{ geom.o_groups, sh[1] };
                if (!checkSafetensorsEntry(root, t_name, "U16", &t_sh, data_len, &total_bytes) or
                    !checkSafetensorsEntry(root, u_name, "F16", &u_sh, data_len, &total_bytes) or
                    !checkSafetensorsEntry(root, v_name, "F16", &v_sh, data_len, &total_bytes))
                    return null;
            } else {
                const t_sh = [3]usize{ sh[0] / 16, sh[1] / 16, rn };
                const u_sh = [1]usize{sh[0]};
                const v_sh = [1]usize{sh[1]};
                if (!checkSafetensorsEntry(root, t_name, "U16", &t_sh, data_len, &total_bytes) or
                    !checkSafetensorsEntry(root, u_name, "F16", &u_sh, data_len, &total_bytes) or
                    !checkSafetensorsEntry(root, v_name, "F16", &v_sh, data_len, &total_bytes))
                    return null;
            }
        }
    }

    // 3. Optional merged Markov head [vocab, markov_rank] BF16 on final stage (n_mtp - 1)
    if (has_markov) {
        if (dgeom.vocab == 0 or dgeom.markov_rank == 0) return null;
        const last = dgeom.n_mtp - 1;
        var eb: [128]u8 = undefined;
        var hb: [128]u8 = undefined;
        const e_name = std.fmt.bufPrint(&eb, "mtp.{d}.markov_head.embed.weight", .{last}) catch return null;
        const h_name = std.fmt.bufPrint(&hb, "mtp.{d}.markov_head.head.weight", .{last}) catch return null;
        const mk_sh = [2]usize{ dgeom.vocab, dgeom.markov_rank };
        if (!checkSafetensorsEntry(root, e_name, "BF16", &mk_sh, data_len, &total_bytes) or
            !checkSafetensorsEntry(root, h_name, "BF16", &mk_sh, data_len, &total_bytes))
            return null;
    }

    // 4. Optional v2 DSpark extras (3 global + 13 per stage)
    if (has_extras) {
        if (dgeom.heads == 0 or dgeom.head_dim == 0 or dgeom.hc_mult == 0 or dgeom.dspark_experts == 0 or dgeom.markov_rank == 0)
            return null;
        const last = dgeom.n_mtp - 1;
        const conf_in = std.math.add(usize, geom.dim, dgeom.markov_rank) catch return null;
        const hc_mix = std.math.mul(usize, std.math.add(usize, 2, dgeom.hc_mult) catch return null, dgeom.hc_mult) catch return null;
        const hc_in = std.math.mul(usize, dgeom.hc_mult, geom.dim) catch return null;
        var nb: [128]u8 = undefined;

        const conf_name = std.fmt.bufPrint(&nb, "mtp.{d}.confidence_head.proj.weight", .{last}) catch return null;
        if (!checkSafetensorsEntry(root, conf_name, "F32", &.{ 1, conf_in }, data_len, &total_bytes)) return null;
        if (!checkSafetensorsEntry(root, "mtp.0.main_norm.weight", "BF16", &.{geom.dim}, data_len, &total_bytes)) return null;
        const fn_name = std.fmt.bufPrint(&nb, "mtp.{d}.norm.weight", .{last}) catch return null;
        if (!checkSafetensorsEntry(root, fn_name, "BF16", &.{geom.dim}, data_len, &total_bytes)) return null;

        for (0..dgeom.n_mtp) |si| {
            const k_attn_norm = std.fmt.bufPrint(&nb, "mtp.{d}.attn_norm.weight", .{si}) catch return null;
            if (!checkSafetensorsEntry(root, k_attn_norm, "BF16", &.{geom.dim}, data_len, &total_bytes)) return null;
            const k_ffn_norm = std.fmt.bufPrint(&nb, "mtp.{d}.ffn_norm.weight", .{si}) catch return null;
            if (!checkSafetensorsEntry(root, k_ffn_norm, "BF16", &.{geom.dim}, data_len, &total_bytes)) return null;
            const k_q_norm = std.fmt.bufPrint(&nb, "mtp.{d}.attn.q_norm.weight", .{si}) catch return null;
            if (!checkSafetensorsEntry(root, k_q_norm, "BF16", &.{geom.q_lora}, data_len, &total_bytes)) return null;
            const k_kv_norm = std.fmt.bufPrint(&nb, "mtp.{d}.attn.kv_norm.weight", .{si}) catch return null;
            if (!checkSafetensorsEntry(root, k_kv_norm, "BF16", &.{dgeom.head_dim}, data_len, &total_bytes)) return null;
            const k_sink = std.fmt.bufPrint(&nb, "mtp.{d}.attn.attn_sink", .{si}) catch return null;
            if (!checkSafetensorsEntry(root, k_sink, "F32", &.{ 1, dgeom.heads, 1 }, data_len, &total_bytes)) return null;
            const k_gate_w = std.fmt.bufPrint(&nb, "mtp.{d}.ffn.gate.weight", .{si}) catch return null;
            if (!checkSafetensorsEntry(root, k_gate_w, "BF16", &.{ dgeom.dspark_experts, geom.dim }, data_len, &total_bytes)) return null;
            const k_gate_b = std.fmt.bufPrint(&nb, "mtp.{d}.ffn.gate.bias", .{si}) catch return null;
            if (!checkSafetensorsEntry(root, k_gate_b, "F32", &.{ 1, dgeom.dspark_experts }, data_len, &total_bytes)) return null;
            const k_hc_afn = std.fmt.bufPrint(&nb, "mtp.{d}.hc_attn_fn", .{si}) catch return null;
            if (!checkSafetensorsEntry(root, k_hc_afn, "F32", &.{ hc_mix, hc_in }, data_len, &total_bytes)) return null;
            const k_hc_asc = std.fmt.bufPrint(&nb, "mtp.{d}.hc_attn_scale", .{si}) catch return null;
            if (!checkSafetensorsEntry(root, k_hc_asc, "F32", &.{3}, data_len, &total_bytes)) return null;
            const k_hc_aba = std.fmt.bufPrint(&nb, "mtp.{d}.hc_attn_base", .{si}) catch return null;
            if (!checkSafetensorsEntry(root, k_hc_aba, "F32", &.{hc_mix}, data_len, &total_bytes)) return null;
            const k_hc_ffn = std.fmt.bufPrint(&nb, "mtp.{d}.hc_ffn_fn", .{si}) catch return null;
            if (!checkSafetensorsEntry(root, k_hc_ffn, "F32", &.{ hc_mix, hc_in }, data_len, &total_bytes)) return null;
            const k_hc_fsc = std.fmt.bufPrint(&nb, "mtp.{d}.hc_ffn_scale", .{si}) catch return null;
            if (!checkSafetensorsEntry(root, k_hc_fsc, "F32", &.{3}, data_len, &total_bytes)) return null;
            const k_hc_fba = std.fmt.bufPrint(&nb, "mtp.{d}.hc_ffn_base", .{si}) catch return null;
            if (!checkSafetensorsEntry(root, k_hc_fba, "F32", &.{hc_mix}, data_len, &total_bytes)) return null;
        }
    }
    return total_bytes;
}

/// Verifies `<loop_dir>/folded_dspark.safetensors` against `dgeom` and `pack_dir`.
/// Never fails catastrophically: returns `.absent`, `.skipped_env`, `.verified`, or `.mismatch`
/// with a human-readable diagnostic so callers cleanly keep stock DSpark.
pub fn verifyFoldedDspark(
    gpa: std.mem.Allocator,
    io: std.Io,
    loop_dir: []const u8,
    pack_dir: []const u8,
    dgeom: DsparkGeometry,
) FoldedDsparkCheck {
    if (foldedDsparkDisabledByEnv()) return .skipped_env;
    var ldir = std.Io.Dir.cwd().openDir(io, loop_dir, .{}) catch return .absent;
    defer ldir.close(io);
    const f = ldir.openFile(io, folded_dspark_filename, .{}) catch |e| {
        return if (e == error.FileNotFound) .absent else .{ .mismatch = "cannot open folded_dspark.safetensors" };
    };
    defer f.close(io);
    const st = f.stat(io) catch return .{ .mismatch = "cannot stat folded_dspark.safetensors" };
    if (st.kind != .file or st.size < 8) return .{ .mismatch = "folded_dspark.safetensors is truncated" };
    var hlen_b: [8]u8 = undefined;
    if ((f.readPositionalAll(io, &hlen_b, 0) catch return .{ .mismatch = "failed reading folded_dspark.safetensors header length" }) != 8)
        return .{ .mismatch = "folded_dspark.safetensors header length truncated" };
    const hlen = std.mem.readInt(u64, &hlen_b, .little);
    if (hlen == 0 or hlen > max_folded_hdr_bytes or hlen > st.size - 8)
        return .{ .mismatch = "folded_dspark.safetensors header length out of bounds" };
    const hdr = gpa.alloc(u8, @intCast(hlen)) catch return .{ .mismatch = "out of memory reading folded_dspark.safetensors header" };
    defer gpa.free(hdr);
    if ((f.readPositionalAll(io, hdr, 8) catch return .{ .mismatch = "failed reading folded_dspark.safetensors header" }) != hdr.len)
        return .{ .mismatch = "folded_dspark.safetensors header truncated" };
    const data_len: u64 = st.size - 8 - hlen;

    const parsed = std.json.parseFromSlice(std.json.Value, gpa, hdr, .{ .duplicate_field_behavior = .@"error" }) catch
        return .{ .mismatch = "folded_dspark.safetensors header is not valid JSON" };
    defer parsed.deinit();
    if (parsed.value != .object) return .{ .mismatch = "folded_dspark.safetensors header is not a JSON object" };
    const root = parsed.value.object;
    const meta_v = root.get("__metadata__") orelse return .{ .mismatch = "folded_dspark.safetensors missing __metadata__" };
    if (meta_v != .object) return .{ .mismatch = "folded_dspark.safetensors __metadata__ is not an object" };
    const md = meta_v.object;

    const fmt_s = parseMetaStr(md, "format") orelse return .{ .mismatch = "folded_dspark.safetensors missing format" };
    if (!std.mem.eql(u8, fmt_s, folded_dspark_format)) return .{ .mismatch = "folded_dspark.safetensors format version mismatch" };
    const codec_s = parseMetaStr(md, "codec") orelse return .{ .mismatch = "folded_dspark.safetensors missing codec" };
    if (!std.mem.eql(u8, codec_s, folded_codec)) return .{ .mismatch = "folded_dspark.safetensors codec is not spec1-w15" };
    const quant_s = parseMetaStr(md, "quantizer") orelse return .{ .mismatch = "folded_dspark.safetensors missing quantizer" };
    if (!std.mem.eql(u8, quant_s, folded_quantizer)) return .{ .mismatch = "folded_dspark.safetensors quantizer is not ldlq" };

    const rate_n = parseMetaU32(md, "rate_n") orelse return .{ .mismatch = "folded_dspark.safetensors invalid rate_n" };
    if (!validStqRateN(rate_n)) return .{ .mismatch = "folded_dspark.safetensors unsupported rate_n" };
    const n_mtp = parseMetaU32(md, "n_mtp") orelse return .{ .mismatch = "folded_dspark.safetensors invalid n_mtp" };
    if (n_mtp == 0 or n_mtp != dgeom.n_mtp) return .{ .mismatch = "folded_dspark.safetensors n_mtp does not match model config" };

    const want_base_sha = parseMetaHex32(md, "base_dspark_sha256") orelse return .{ .mismatch = "folded_dspark.safetensors missing base_dspark_sha256" };
    const adapter_sha = parseMetaHex32(md, "adapter_sha256") orelse return .{ .mismatch = "folded_dspark.safetensors missing adapter_sha256" };
    const has_markov = parseMetaBool(md, "has_markov") orelse return .{ .mismatch = "folded_dspark.safetensors invalid has_markov" };
    const has_extras = if (md.contains("has_extras"))
        parseMetaBool(md, "has_extras") orelse return .{ .mismatch = "folded_dspark.safetensors invalid has_extras" }
    else
        false;
    const block_size: u32 = if (md.contains("block_size")) blk: {
        const bs = parseMetaU32(md, "block_size") orelse return .{ .mismatch = "folded_dspark.safetensors invalid block_size" };
        if (bs > folded_dspark_max_block) return .{ .mismatch = "folded_dspark.safetensors block_size exceeds max_block" };
        break :blk bs;
    } else 0;
    const lora_scale = parseMetaF32(md, "lora_scale") orelse return .{ .mismatch = "folded_dspark.safetensors invalid lora_scale" };
    if (!(lora_scale > 0)) return .{ .mismatch = "folded_dspark.safetensors lora_scale must be positive" };
    const used_grams = parseMetaBool(md, "used_grams") orelse return .{ .mismatch = "folded_dspark.safetensors invalid used_grams" };

    if (pack_dir.len == 0) return .{ .mismatch = "missing base pack directory to verify folded_dspark.safetensors base_dspark_sha256" };
    const base_ok = matchesBaseDsparkSha256(gpa, io, pack_dir, dgeom.n_mtp, &want_base_sha) catch
        return .{ .mismatch = "could not hash base pack DSpark shards for folded_dspark.safetensors" };
    if (!base_ok)
        return .{ .mismatch = "folded_dspark.safetensors base_dspark_sha256 does not match this pack" };

    const total_bytes = verifyFoldedDsparkTensors(root, dgeom, rate_n, has_markov, has_extras, data_len) orelse
        return .{ .mismatch = "folded_dspark.safetensors missing or mismatched tensor shape" };

    var hdr_sha: [32]u8 = undefined;
    var hh = std.crypto.hash.sha2.Sha256.init(.{});
    hh.update(hdr);
    var sz_b: [8]u8 = undefined;
    std.mem.writeInt(u64, &sz_b, st.size, .little);
    hh.update(&sz_b);
    hh.final(&hdr_sha);

    return .{ .verified = .{
        .base_dspark_sha256 = want_base_sha,
        .adapter_sha256 = adapter_sha,
        .rate_n = rate_n,
        .n_mtp = n_mtp,
        .has_markov = has_markov,
        .has_extras = has_extras,
        .block_size = block_size,
        .lora_scale = lora_scale,
        .used_grams = used_grams,
        .header_sha256 = hdr_sha,
        .resident_bytes = total_bytes,
    } };
}

/// Fast header-only probe of `<loop_dir>/folded_dspark.safetensors` for pre-load PSO pipeline manifest `scopeKey`.
/// Returns `null` when absent, disabled by env, or on any mismatch/truncation.
pub fn probeFoldedDspark(
    gpa: std.mem.Allocator,
    io: std.Io,
    loop_dir: []const u8,
    pack_dir: []const u8,
    dgeom: DsparkGeometry,
) ?FoldedDsparkProbe {
    return switch (verifyFoldedDspark(gpa, io, loop_dir, pack_dir, dgeom)) {
        .verified => |fm| .{
            .resident_bytes = fm.resident_bytes,
            .rate_n = fm.rate_n,
            .has_extras = fm.has_extras,
            .block_size = fm.block_size,
        },
        else => null,
    };
}

/// Reads the export in `dir_path` against the model's adapter geometry.
pub fn load(gpa: std.mem.Allocator, io: std.Io, dir_path: []const u8, geom: lora.Geometry) !Loaded {
    var d = std.Io.Dir.cwd().openDir(io, dir_path, .{}) catch return error.LoopMissing;
    defer d.close(io);
    const raw = d.readFileAlloc(io, "loop.json", gpa, .limited(max_json_bytes)) catch |e| return switch (e) {
        error.OutOfMemory => error.OutOfMemory,
        else => error.LoopMissing,
    };
    defer gpa.free(raw);
    const mt = try parseMeta(gpa, raw);
    if (mt.core_end > geom.layers) return error.LoopCore;
    if (mt.dim != geom.dim) return error.LoopEntryShape;
    const payload = d.readFileAlloc(io, "entry.safetensors", gpa, .limited(max_entry_bytes)) catch |e| return switch (e) {
        error.OutOfMemory => error.OutOfMemory,
        else => error.LoopEntryMissing,
    };
    defer gpa.free(payload);
    var ex: Loaded = .{ .gpa = gpa, .meta = mt, .entries = try parseEntries(gpa, mt, payload) };
    errdefer ex.deinit();
    const sub = [2]struct { []const u8, bool, *?lora.Adapter }{ .{ "core", mt.has_core, &ex.core }, .{ "coda", mt.has_coda, &ex.coda } };
    for (sub) |s| if (s[1]) {
        const path = try std.fs.path.join(gpa, &.{ dir_path, s[0] });
        defer gpa.free(path);
        s[2].* = try lora.load(gpa, io, path, geom);
    };
    try checkAdapters(&ex);
    return ex;
}

/// The adapters' scale is loop.json's, the core adapter's layers lie in the core and the coda's after it.
pub fn checkAdapters(ex: *const Loaded) Error!void {
    const mt = ex.meta;
    if (ex.core) |a| {
        if (a.scale != mt.lora_scale) return error.LoopAdapterScale;
        for (a.layers) |l| if (l.index < mt.core_start or l.index >= mt.core_end) return error.LoopAdapterLayers;
    }
    if (ex.coda) |a| {
        if (a.scale != mt.lora_scale) return error.LoopAdapterScale;
        for (a.layers) |l| if (l.index < mt.core_end) return error.LoopAdapterLayers;
    }
}

/// The entries of `entry.safetensors`, checked whole against `mt` (sha256, the exact key set, shapes, F32, finite).
pub fn parseEntries(gpa: std.mem.Allocator, mt: Meta, payload: []const u8) Error![]Entry {
    if (!bundle.verifySha256(payload, &mt.entry_sha256)) return error.LoopEntryChecksum;
    var st_hdr = bundle.parseSafetensorsHeaderMemory(gpa, payload, max_json_bytes) catch |e| return switch (e) {
        error.OutOfMemory => error.OutOfMemory,
        error.Malformed => error.LoopEntryKeys,
    };
    defer st_hdr.deinit();
    const h = st_hdr.object();
    const n = mt.passes - 1;
    if (st_hdr.tensorCount() != 4 * n) return error.LoopEntryKeys;
    const data = payload[st_hdr.data_start..];
    const out = try gpa.alloc(Entry, n);
    var made: usize = 0;
    errdefer {
        for (out[0..made]) |e| for ([_][]f32{ e.gs, e.gm, e.a, e.b }) |t| gpa.free(t);
        gpa.free(out);
    }
    const D: usize = mt.dim;
    const two_d = std.math.mul(usize, 2, D) catch return error.LoopEntryShape;
    const shapes = [4][2]usize{ .{ mt.hc, D }, .{ mt.hc, D }, .{ two_d, mt.entry_rank }, .{ mt.entry_rank, D } };
    const names = [4][]const u8{ "gs", "gm", "a", "b" };
    for (out, 1..) |*e, q| {
        var ts: [4][]f32 = undefined;
        var got: usize = 0;
        errdefer for (ts[0..got]) |t| gpa.free(t);
        for (names, shapes, 0..) |nm, sh, i| {
            var kb: [48]u8 = undefined;
            const k = std.fmt.bufPrint(&kb, "entry.p{d}.{s}", .{ q, nm }) catch return error.LoopEntryKeys;
            ts[i] = try readF32(gpa, h, data, k, sh);
            got += 1;
        }
        var zero = true;
        for ([_][]f32{ ts[0], ts[1] }) |t| for (t) |v| {
            zero = zero and v == 0;
        };
        e.* = .{ .gs = ts[0], .gm = ts[1], .a = ts[2], .b = ts[3], .zero = zero };
        made += 1;
    }
    return out;
}

fn readF32(gpa: std.mem.Allocator, h: std.json.ObjectMap, data: []const u8, key: []const u8, shape: [2]usize) Error![]f32 {
    const t = h.get(key) orelse return error.LoopEntryKeys;
    if (t != .object) return error.LoopEntryKeys;
    const th = bundle.parseTensorHeader(t, data.len) catch return error.LoopEntryShape;
    return bundle.readF32Tensor2D(gpa, th, data, shape[0], shape[1]) catch |e| switch (e) {
        error.Shape => error.LoopEntryShape,
        error.NonFinite => error.LoopEntryNonFinite,
        error.OutOfMemory => error.OutOfMemory,
    };
}

// ── tests ────────────────────────────────────────────────────────────────

const testing = std.testing;

/// Tests: an export's `loop.json` and `entry.safetensors` at `hc` x `dim`, rank `r`, `passes` trained, the gates of
/// pass q all `gate * q` (0 = an identity entry). The caller frees both.
pub const FakeLoop = struct {
    json: []u8,
    entry: []u8,

    pub fn deinit(self: FakeLoop, a: std.mem.Allocator) void {
        a.free(self.json);
        a.free(self.entry);
    }
};

/// Tests: the value fakeLoop writes at element `j` of pass `q`'s tensor `t` (0 gs, 1 gm, 2 a, 3 b).
pub fn fakeValue(q: usize, t: usize, j: usize, gate: f32) f32 {
    if (t < 2) return gate * @as(f32, @floatFromInt(q)) * (if (t == 0) @as(f32, 1) else -0.5) * (1 + 0.01 * @as(f32, @floatFromInt(j % 11)));
    return 0.02 * @as(f32, @floatFromInt((j * 7 + q * 3 + t) % 13)) - 0.12;
}

pub fn fakeLoop(a: std.mem.Allocator, core: [2]u32, passes: u32, hc: usize, dim: usize, r: usize, gate: f32, extra: []const u8) !FakeLoop {
    var hdr: std.ArrayList(u8) = .empty;
    defer hdr.deinit(a);
    var data: std.ArrayList(u8) = .empty;
    defer data.deinit(a);
    try hdr.append(a, '{');
    const shapes = [4][2]usize{ .{ hc, dim }, .{ hc, dim }, .{ 2 * dim, r }, .{ r, dim } };
    const names = [4][]const u8{ "a", "b", "gm", "gs" }; // sorted, as the exporter writes them
    const order = [4]usize{ 2, 3, 1, 0 };
    for (1..passes) |q| for (names, order) |nm, t| {
        const lo = data.items.len;
        for (0..shapes[t][0] * shapes[t][1]) |j| {
            var b: [4]u8 = undefined;
            std.mem.writeInt(u32, &b, @bitCast(fakeValue(q, t, j, gate)), .little);
            try data.appendSlice(a, &b);
        }
        if (hdr.items.len > 1) try hdr.append(a, ',');
        try hdr.print(a, "\"entry.p{d}.{s}\":{{\"dtype\":\"F32\",\"shape\":[{d},{d}],\"data_offsets\":[{d},{d}]}}", .{ q, nm, shapes[t][0], shapes[t][1], lo, data.items.len });
    };
    try hdr.append(a, '}');
    while (hdr.items.len % 8 != 0) try hdr.append(a, ' ');
    const entry = try a.alloc(u8, 8 + hdr.items.len + data.items.len);
    errdefer a.free(entry);
    std.mem.writeInt(u64, entry[0..8], hdr.items.len, .little);
    @memcpy(entry[8 .. 8 + hdr.items.len], hdr.items);
    @memcpy(entry[8 + hdr.items.len ..], data.items);
    var sha: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(entry, &sha, .{});
    const hex = std.fmt.bytesToHex(sha, .lower);
    const json = try std.fmt.allocPrint(a, "{{\"format\":\"{s}\",\"core\":[{d},{d}],\"passes\":{d},\"entry_rank\":{d},\"hidden\":{d},\"hc_mult\":{d},\"lora_rank\":2,\"lora_scale\":16.0,\"lora_round\":\"trainer\",\"control\":false,\"entry_sha256\":\"{s}\",\"adapters\":{{{s}}}}}", .{ format, core[0], core[1], passes, r, dim, hc, &hex, extra });
    return .{ .json = json, .entry = entry };
}

test "dsv41 loop: an export's meta and entries parse, a zero gate pair is flagged, and the trained slot is clamped" {
    const a = testing.allocator;
    const f = try fakeLoop(a, .{ 6, 8 }, 3, 4, 8, 2, 0.5, "");
    defer f.deinit(a);
    const mt = try parseMeta(a, f.json);
    try testing.expect(mt.core_start == 6 and mt.core_end == 8 and mt.passes == 3 and mt.coreLen() == 2);
    try testing.expect(mt.round == .trainer and mt.lora_scale == 16.0 and !mt.control and !mt.has_core);
    try testing.expectEqual(@as(usize, 0), extraLayers(mt, 1));
    try testing.expectEqual(@as(usize, 2), extraLayers(mt, 2));
    try testing.expectEqual(@as(usize, 4), extraLayers(mt, 3));
    try testing.expectEqual(@as(usize, 1), mt.entryOf(1));
    try testing.expectEqual(@as(usize, 2), mt.entryOf(2));
    try testing.expectEqual(@as(usize, 2), mt.entryOf(5));
    try testing.expectEqual(@as(u32, 0), parseRingWindow(""));
    try testing.expectEqual(@as(u32, 0), parseRingWindow("0"));
    try testing.expectEqual(@as(u32, 0), parseRingWindow("bogus"));
    try testing.expectEqual(@as(u32, 0), parseRingWindow("-64"));
    try testing.expectEqual(@as(u32, 4096), parseRingWindow("4096"));
    try testing.expectEqual(@as(u32, 8192), parseRingWindow(" 8192\n"));
    try testing.expectEqual(@as(usize, 128), extraRingWindow(128, 0));
    try testing.expectEqual(@as(usize, 64), extraRingWindow(128, 64));
    try testing.expectEqual(@as(usize, 128), extraRingWindow(128, 4096));
    const es = try parseEntries(a, mt, f.entry);
    defer {
        for (es) |e| for ([_][]f32{ e.gs, e.gm, e.a, e.b }) |t| a.free(t);
        a.free(es);
    }
    try testing.expectEqual(@as(usize, 2), es.len);
    try testing.expect(!es[0].zero and es[1].a.len == 16 * 2 and es[1].b.len == 2 * 8 and es[0].gs.len == 32);
    try testing.expectEqual(fakeValue(2, 2, 5, 0.5), es[1].a[5]);
    try testing.expectEqual(fakeValue(1, 1, 7, 0.5), es[0].gm[7]);
    const z = try fakeLoop(a, .{ 6, 8 }, 2, 4, 8, 2, 0, "");
    defer z.deinit(a);
    const zes = try parseEntries(a, try parseMeta(a, z.json), z.entry);
    defer {
        for (zes) |e| for ([_][]f32{ e.gs, e.gm, e.a, e.b }) |t| a.free(t);
        a.free(zes);
    }
    try testing.expect(zes.len == 1 and zes[0].zero);
}

test "dsv41 loop: load reads entries plus core/coda adapters, checks layer spans & scales, and computes exact digest & residentBytes" {
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    const f = try fakeLoop(a, .{ 1, 3 }, 3, 4, 8, 2, 0.5, "\"core\":{},\"coda\":{}");
    defer f.deinit(a);
    const core_ad = try lora.fakeAdapter(2, &.{ 1, 2 }, false, "");
    defer core_ad.deinit();
    const coda_ad = try lora.fakeAdapter(2, &.{3}, false, "");
    defer coda_ad.deinit();

    try tmp.dir.createDirPath(io, "exp/core");
    try tmp.dir.createDirPath(io, "exp/coda");
    try tmp.dir.writeFile(io, .{ .sub_path = "exp/loop.json", .data = f.json });
    try tmp.dir.writeFile(io, .{ .sub_path = "exp/entry.safetensors", .data = f.entry });
    try tmp.dir.writeFile(io, .{ .sub_path = "exp/core/adapter_config.json", .data = core_ad.config });
    try tmp.dir.writeFile(io, .{ .sub_path = "exp/core/adapter.safetensors", .data = core_ad.payload });
    try tmp.dir.writeFile(io, .{ .sub_path = "exp/coda/adapter_config.json", .data = coda_ad.config });
    try tmp.dir.writeFile(io, .{ .sub_path = "exp/coda/adapter.safetensors", .data = coda_ad.payload });

    const exp_dir = try tmp.dir.realPathFileAlloc(io, "exp", a);
    defer a.free(exp_dir);
    var loaded = try load(a, io, exp_dir, lora.toy);
    defer loaded.deinit();

    try testing.expect(loaded.core != null and loaded.coda != null);
    const entry_bytes = 2 * @sizeOf(f32) * (4 * 8 + 4 * 8 + 16 * 2 + 2 * 8);
    try testing.expectEqual(entry_bytes + loaded.core.?.residentBytes() + loaded.coda.?.residentBytes(), loaded.residentBytes());
    try testing.expect(loaded.digest() != 0);
    try testing.expect(loaded.digestAt(2) != loaded.digestAt(3));

    // digest() distinguishes (core=X, coda=null) from (core=null, coda=X) for identical adapter payloads.
    const only_core: Loaded = .{ .gpa = a, .meta = loaded.meta, .entries = loaded.entries, .core = loaded.core, .coda = null };
    const only_coda: Loaded = .{ .gpa = a, .meta = loaded.meta, .entries = loaded.entries, .core = null, .coda = loaded.core };
    try testing.expect(only_core.digest() != only_coda.digest());

    // load() validates geom.dim and geom.layers even for entry-only exports (no core/coda adapters).
    const entry_only = try fakeLoop(a, .{ 1, 3 }, 2, 4, 8, 2, 0.5, "");
    defer entry_only.deinit(a);
    try tmp.dir.createDirPath(io, "entry_only");
    try tmp.dir.writeFile(io, .{ .sub_path = "entry_only/loop.json", .data = entry_only.json });
    try tmp.dir.writeFile(io, .{ .sub_path = "entry_only/entry.safetensors", .data = entry_only.entry });
    const eo_dir = try tmp.dir.realPathFileAlloc(io, "entry_only", a);
    defer a.free(eo_dir);
    var eo_ok = try load(a, io, eo_dir, lora.toy);
    eo_ok.deinit();
    var bad_dim_geom = lora.toy;
    bad_dim_geom.dim = 16;
    try expectError(error.LoopEntryShape, load(a, io, eo_dir, bad_dim_geom));
    var bad_layers_geom = lora.toy;
    bad_layers_geom.layers = 2;
    try expectError(error.LoopCore, load(a, io, eo_dir, bad_layers_geom));

    // Core adapter referencing a layer outside [1, 3) is refused.
    const bad_core = try lora.fakeAdapter(2, &.{0}, false, "");
    defer bad_core.deinit();
    try tmp.dir.writeFile(io, .{ .sub_path = "exp/core/adapter_config.json", .data = bad_core.config });
    try tmp.dir.writeFile(io, .{ .sub_path = "exp/core/adapter.safetensors", .data = bad_core.payload });
    try expectError(error.LoopAdapterLayers, load(a, io, exp_dir, lora.toy));
}

test "dsv41 loop: every mismatch between loop.json and entry.safetensors is refused by name" {
    const a = testing.allocator;
    const f = try fakeLoop(a, .{ 6, 8 }, 3, 4, 8, 2, 0.5, "");
    defer f.deinit(a);
    const Case = struct { from: []const u8, to: []const u8, err: anyerror };
    for ([_]Case{
        .{ .from = format, .to = "sushi-dsv41-loop-v0", .err = error.LoopFormat },
        .{ .from = "\"core\":[6,8]", .to = "\"core\":[8,6]", .err = error.LoopCore },
        .{ .from = "\"passes\":3", .to = "\"passes\":1", .err = error.LoopPasses },
        .{ .from = "\"passes\":3", .to = "\"passes\":9", .err = error.LoopPasses },
        .{ .from = "\"lora_round\":\"trainer\"", .to = "\"lora_round\":\"twice\"", .err = error.LoopRound },
        .{ .from = "\"lora_scale\":16.0", .to = "\"lora_scale\":-1", .err = error.LoopScale },
        .{ .from = "\"control\":false", .to = "\"control\":0", .err = error.LoopMalformed },
        .{ .from = "\"entry_rank\":2", .to = "\"entry_rank\":0", .err = error.LoopMalformed },
        .{ .from = "\"hidden\":8", .to = "\"hidden\":0", .err = error.LoopMalformed },
        .{ .from = "\"hc_mult\":4", .to = "\"hc_mult\":0", .err = error.LoopMalformed },
    }) |cs| {
        const j = try std.mem.replaceOwned(u8, a, f.json, cs.from, cs.to);
        defer a.free(j);
        try testing.expect(!std.mem.eql(u8, j, f.json));
        try expectError(cs.err, parseMeta(a, j));
    }
    const mt = try parseMeta(a, f.json);
    for ([_]struct { Meta, anyerror }{
        .{ blk: {
            var m = mt;
            m.dim = 16;
            break :blk m;
        }, error.LoopEntryShape },
        .{ blk: {
            var m = mt;
            m.passes = 2;
            break :blk m;
        }, error.LoopEntryKeys },
        .{ blk: {
            var m = mt;
            m.entry_rank = 4;
            break :blk m;
        }, error.LoopEntryShape },
    }) |cs| try expectError(cs[1], parseEntries(a, cs[0], f.entry));
    const bad = try a.dupe(u8, f.entry);
    defer a.free(bad);
    bad[bad.len - 1] ^= 0x7f;
    try expectError(error.LoopEntryChecksum, parseEntries(a, mt, bad));
    std.mem.writeInt(u32, bad[bad.len - 4 ..][0..4], 0x7fc00000, .little);
    var m2 = mt;
    std.crypto.hash.sha2.Sha256.hash(bad, &m2.entry_sha256, .{});
    try expectError(error.LoopEntryNonFinite, parseEntries(a, m2, bad));

    // Crafted u32 dimensions whose `shape[0] * shape[1] * 4` overflows usize return LoopEntryShape (no ReleaseSafe panic).
    const big: u32 = std.math.maxInt(u32);
    const ovf_hdr = try std.fmt.allocPrint(
        a,
        "{{\"entry.p1.gs\":{{\"dtype\":\"F32\",\"shape\":[{d},{d}],\"data_offsets\":[0,0]}}," ++
            "\"entry.p1.gm\":{{\"dtype\":\"F32\",\"shape\":[{d},{d}],\"data_offsets\":[0,0]}}," ++
            "\"entry.p1.a\":{{\"dtype\":\"F32\",\"shape\":[{d},{d}],\"data_offsets\":[0,0]}}," ++
            "\"entry.p1.b\":{{\"dtype\":\"F32\",\"shape\":[{d},{d}],\"data_offsets\":[0,0]}}}}",
        .{ big, big, big, big, @as(u64, 2) * big, big, big, big },
    );
    defer a.free(ovf_hdr);
    const ovf_payload = try a.alloc(u8, 8 + ovf_hdr.len);
    defer a.free(ovf_payload);
    std.mem.writeInt(u64, ovf_payload[0..8], ovf_hdr.len, .little);
    @memcpy(ovf_payload[8..], ovf_hdr);
    var m_ovf = mt;
    m_ovf.passes = 2;
    m_ovf.hc = big;
    m_ovf.dim = big;
    m_ovf.entry_rank = big;
    std.crypto.hash.sha2.Sha256.hash(ovf_payload, &m_ovf.entry_sha256, .{});
    try expectError(error.LoopEntryShape, parseEntries(a, m_ovf, ovf_payload));
}

test "dsv41 loop: baked <model-dir>/loop/ discovery, hasBakedAdapter, explicit override, and default-off invariant" {
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = root_buf[0..try tmp.dir.realPath(io, &root_buf)];

    const f = try fakeLoop(a, .{ 24, 36 }, 3, 4, 5120, 128, 0.5, "");
    defer f.deinit(a);

    // Absent `<model-dir>/loop/loop.json` or 0-byte manifest: hasBakedAdapter is false and resolveDir returns null.
    try testing.expect(!hasBakedAdapter(io, root));
    try testing.expect((try resolveDir(a, io, root, null)) == null);
    try tmp.dir.createDirPath(io, "loop");
    try tmp.dir.writeFile(io, .{ .sub_path = "loop/loop.json", .data = "" });
    try testing.expect(!hasBakedAdapter(io, root));
    try testing.expect((try resolveDir(a, io, root, null)) == null);

    // Non-empty corrupt baked manifest: hasBakedAdapter stays false while resolveDir propagates LoopMalformed / LoopFormat.
    try tmp.dir.writeFile(io, .{ .sub_path = "loop/loop.json", .data = "{not json" });
    try testing.expect(!hasBakedAdapter(io, root));
    try expectError(error.LoopMalformed, resolveDir(a, io, root, null));
    try tmp.dir.writeFile(io, .{ .sub_path = "loop/loop.json", .data = "{\"format\":\"wrong\"}" });
    try expectError(error.LoopFormat, resolveDir(a, io, root, null));

    // Baked `<model-dir>/loop/loop.json`: discovered when requested, untouched when loop is OFF.
    try tmp.dir.writeFile(io, .{ .sub_path = "loop/loop.json", .data = f.json });
    try testing.expect(hasBakedAdapter(io, root));
    try testing.expect((try resolveDirForSpec(testing.failing_allocator, io, root, .{})) == null);
    try testing.expect((try resolveDirForSpec(testing.failing_allocator, io, root, .{ .depth = 1 })) == null);
    try testing.expect((try resolveDirForSpec(testing.failing_allocator, io, root, .{ .enabled = true, .no_loop = true })) == null);

    const baked = (try resolveDir(a, io, root, null)).?;
    defer a.free(baked);
    try testing.expect(std.mem.endsWith(u8, baked, "/loop"));

    const via_depth = (try resolveDirForSpec(a, io, root, .{ .depth = 2 })).?;
    defer a.free(via_depth);
    try testing.expectEqualStrings(baked, via_depth);

    // Explicit dir validates loop.json and overrides baked dir.
    try tmp.dir.createDirPath(io, "custom");
    try tmp.dir.writeFile(io, .{ .sub_path = "custom/loop.json", .data = f.json });
    const custom_dir = try std.fs.path.join(a, &.{ root, "custom" });
    defer a.free(custom_dir);
    const chosen = (try resolveDir(a, io, root, custom_dir)).?;
    defer a.free(chosen);
    try testing.expectEqualStrings(custom_dir, chosen);

    // Invalid explicit dir fails by name.
    try tmp.dir.createDirPath(io, "corrupt");
    try tmp.dir.writeFile(io, .{ .sub_path = "corrupt/loop.json", .data = "{\"format\":\"wrong\"}" });
    const corrupt_dir = try std.fs.path.join(a, &.{ root, "corrupt" });
    defer a.free(corrupt_dir);
    try expectError(error.LoopFormat, resolveDir(a, io, root, corrupt_dir));
}

test "dsv41 loop: refusal validates LoopSpec against Meta and layers without global state" {
    const f = try fakeLoop(testing.allocator, .{ 24, 32 }, 3, 4, 8, 2, 0.5, "");
    defer f.deinit(testing.allocator);
    var mt = try parseMeta(testing.allocator, f.json);

    try testing.expect(refusal(.{}, null, 40) == null);
    try testing.expect(refusal(.{ .enabled = true }, mt, 40) == null);
    try testing.expect(refusal(.{ .enabled = true }, mt, 30) != null);
    try testing.expectEqualStrings("--loopcd-omega and --loopcd-ref need --loop", refusal(.{ .cd_omega = 0.25 }, null, 40).?);
    try testing.expectEqualStrings("--loopcd-omega and --loopcd-ref need --loop", refusal(.{ .cd_omega = 0, .cd_omega_given = true }, null, 40).?);
    try testing.expectEqualStrings("--loopcd-omega and --loopcd-ref need --loop", refusal(.{ .cd_ref_given = true }, null, 40).?);
    try testing.expectEqualStrings("--loopcd-omega and --loopcd-ref cannot be combined with --no-loop", refusal(.{ .no_loop = true, .cd_omega = 0.2 }, null, 40).?);
    try testing.expectEqualStrings("--loopcd-omega and --loopcd-ref cannot be combined with --no-loop", refusal(.{ .no_loop = true, .cd_omega = 0, .cd_omega_given = true }, null, 40).?);
    try testing.expectEqualStrings("--loop-depth >= 2 cannot be combined with --no-loop or --loop off", refusal(.{ .no_loop = true, .depth = 3 }, null, 40).?);
    try testing.expect(refusal(.{ .no_loop = true, .depth = 1 }, null, 40) == null);
    try testing.expectEqualStrings("--loopcd-omega acts between passes: it needs --loop-depth 2 or more", refusal(.{ .enabled = true, .depth = 1, .cd_omega = 0.25 }, mt, 40).?);
    try testing.expect(refusal(.{ .enabled = true, .depth = 1, .cd_omega = 0, .cd_omega_given = true }, mt, 40) == null);
    try testing.expect(refusal(.{ .enabled = true, .depth = 2, .cd_omega = 0.25 }, mt, 40) == null);
    try testing.expectEqualStrings("--loop-exit-cos needs --loop", refusal(.{ .exit_cos = 0.98 }, null, 40).?);
    try testing.expectEqualStrings("--loop-exit-cos needs --loop", refusal(.{ .exit_cos = 1.0, .exit_cos_given = true }, null, 40).?);
    try testing.expectEqualStrings("--loop-exit-cos cannot be combined with --no-loop", refusal(.{ .no_loop = true, .exit_cos = 0.98 }, null, 40).?);
    try testing.expectEqualStrings("--loop-exit-cos cannot be combined with --no-loop", refusal(.{ .no_loop = true, .exit_cos = 1.0, .exit_cos_given = true }, null, 40).?);
    // Saved `loop_exit_cos` with `loop_depth: 2` must NOT fail load in `dsv41_loop.refusal` (gracefully inactive at runtime).
    try testing.expect(refusal(.{ .enabled = true, .depth = 2, .exit_cos = 0.98 }, mt, 40) == null);
    try testing.expect(refusal(.{ .enabled = true, .depth = 3, .exit_cos = 0.98 }, mt, 40) == null);

    mt.control = true;
    try testing.expect(refusal(.{ .enabled = true }, mt, 40) == null);
    try testing.expect(refusal(.{ .enabled = true, .depth = 2 }, mt, 40) != null);
}

test "dsv41 loop: resolveEarlyExitCosDetailed enforces CLI > env > model-settings > 0 precedence" {
    const r_none = resolveEarlyExitCosDetailed(.{}, null);
    try testing.expectEqual(@as(f32, 0), r_none.cos);
    try testing.expectEqual(EarlyExitSource.none, r_none.source);

    const r_set = resolveEarlyExitCosDetailed(.{ .exit_cos = 0.98 }, null);
    try testing.expectEqual(@as(f32, 0.98), r_set.cos);
    try testing.expectEqual(EarlyExitSource.setting, r_set.source);

    // Setting `1.0` is disabled (0 internally).
    const r_set_one = resolveEarlyExitCosDetailed(.{ .exit_cos = 1.0 }, null);
    try testing.expectEqual(@as(f32, 0), r_set_one.cos);
    try testing.expectEqual(EarlyExitSource.none, r_set_one.source);

    // Empty env falls through to model-settings.
    const r_empty_env = resolveEarlyExitCosDetailed(.{ .exit_cos = 0.98 }, "   ");
    try testing.expectEqual(@as(f32, 0.98), r_empty_env.cos);
    try testing.expectEqual(EarlyExitSource.setting, r_empty_env.source);

    // Non-empty env outranks model-settings, including explicit "0" or "1" forcing off.
    const r_env = resolveEarlyExitCosDetailed(.{ .exit_cos = 0.98 }, "0.95");
    try testing.expectEqual(@as(f32, 0.95), r_env.cos);
    try testing.expectEqual(EarlyExitSource.env, r_env.source);

    const r_env_zero = resolveEarlyExitCosDetailed(.{ .exit_cos = 0.98 }, "0");
    try testing.expectEqual(@as(f32, 0), r_env_zero.cos);
    try testing.expectEqual(EarlyExitSource.env, r_env_zero.source);

    const r_env_one = resolveEarlyExitCosDetailed(.{ .exit_cos = 0.98 }, "1");
    try testing.expectEqual(@as(f32, 0), r_env_one.cos);
    try testing.expectEqual(EarlyExitSource.env, r_env_one.source);

    const r_env_bad = resolveEarlyExitCosDetailed(.{ .exit_cos = 0.98 }, "1.5");
    try testing.expectEqual(@as(f32, 0), r_env_bad.cos);
    try testing.expectEqual(EarlyExitSource.env_invalid, r_env_bad.source);

    // CLI flag (`exit_cos_given = true`) outranks both env and model-settings, including CLI 1 (off).
    const r_cli = resolveEarlyExitCosDetailed(.{ .exit_cos = 0.99, .exit_cos_given = true }, "0.95");
    try testing.expectEqual(@as(f32, 0.99), r_cli.cos);
    try testing.expectEqual(EarlyExitSource.cli, r_cli.source);

    const r_cli_one = resolveEarlyExitCosDetailed(.{ .exit_cos = 1.0, .exit_cos_given = true }, "0.95");
    try testing.expectEqual(@as(f32, 0), r_cli_one.cos);
    try testing.expectEqual(EarlyExitSource.cli, r_cli_one.source);
}

test "dsv41 loop: DSpark rounds that give rows back leave every pass's window ring as one-row steps leave it" {
    const cfg = @import("dsv41_config.zig");
    const c = try cfg.parseText(cfg.release_config);
    const mt: Meta = .{ .core_start = 24, .core_end = 32, .passes = 3, .entry_rank = 64, .dim = 5120, .hc = 4, .lora_scale = 2, .round = .trainer, .control = false, .entry_sha256 = @splat(0), .has_core = true, .has_coda = true };
    const a = testing.allocator;
    const depth_t = max_depth;
    const window: usize = c.window;
    const cap: usize = window + cfg.ring_slack;
    const rings = c.layers + extraLayers(mt, depth_t);
    const max_pos = 1024;
    const Row = struct { pos: usize = std.math.maxInt(usize), pass: usize = 0, tag: u32 = 0 };
    const slots = try a.alloc(Row, rings * cap);
    defer a.free(slots);
    @memset(slots, .{});
    const kept = try a.alloc(u32, depth_t * max_pos);
    defer a.free(kept);
    const Sim = struct {
        fn write(s: []Row, mt_: Meta, layers: usize, cap_: usize, q: usize, p0: usize, n: usize, tag: u32) void {
            const first = p0 + n - @min(n, cap_);
            for (0..mt_.coreLen()) |j| for (first..p0 + n) |p| {
                s[passRing(mt_, layers, q, j) * cap_ + (p % cap_)] = .{ .pos = p, .pass = q, .tag = tag + @as(u32, @intCast(p - p0)) };
            };
        }
    };
    var rng = std.Random.DefaultPrng.init(0x5eed);
    const r = rng.random();
    var n: usize = 200;
    for (0..depth_t) |q| {
        Sim.write(slots, mt, c.layers, cap, q, 0, n, 0);
        for (0..n) |p| kept[q * max_pos + p] = @intCast(p);
    }
    var round: u32 = 1;
    while (n + cfg.ring_slack < max_pos) : (round += 1) {
        const rows = r.intRangeAtMost(usize, 1, cfg.ring_slack);
        const keep = r.intRangeAtMost(usize, 1, rows);
        const tag = round << 8;
        for (0..depth_t) |q| {
            Sim.write(slots, mt, c.layers, cap, q, n, rows, tag);
            for (0..rows) |i| for (0..mt.coreLen()) |j| for ((n + i + 1) -| window..n + i + 1) |p| {
                const got = slots[passRing(mt, c.layers, q, j) * cap + (p % cap)];
                const want: u32 = if (p >= n) tag + @as(u32, @intCast(p - n)) else kept[q * max_pos + p];
                try testing.expect(got.pos == p and got.pass == q and got.tag == want);
            };
            for (0..keep) |i| kept[q * max_pos + n + i] = tag + @as(u32, @intCast(i));
        }
        n += keep;
    }
    for (1..depth_t) |q| for (0..mt.coreLen()) |j| {
        const at = passRing(mt, c.layers, q, j);
        try testing.expect(at >= c.layers and at < rings);
        for (0..q) |q0| for (0..mt.coreLen()) |j0| try testing.expect(passRing(mt, c.layers, q0, j0) != at);
    };
}

test "dsv41 loop: a forward visits the prelude, the core once a pass and the coda in order, and prefetch skips repeating core layers" {
    const mt: Meta = .{ .core_start = 24, .core_end = 36, .passes = 3, .entry_rank = 128, .dim = 5120, .hc = 4, .lora_scale = 2, .round = .trainer, .control = false, .entry_sha256 = @splat(0), .has_core = true, .has_coda = true };
    const layers = 40;
    for (1..max_depth + 1) |t| {
        var order: [layers + (max_depth - 1) * 12]usize = undefined;
        var n: usize = 0;
        for (0..24) |li| {
            order[n] = li;
            n += 1;
        }
        for (0..t) |_| for (24..36) |li| {
            order[n] = li;
            n += 1;
        };
        for (36..layers) |li| {
            order[n] = li;
            n += 1;
        }
        try testing.expectEqual(n, visits(mt, layers, t));
        for (order[0..n], 0..) |li, v| try testing.expectEqual(li, visitLayer(mt, t, v));
        var v: usize = 0;
        for (0..24) |li| {
            try testing.expectEqual(v, visitOf(mt, t, 0, li));
            v += 1;
        }
        for (0..t) |q| for (24..36) |li| {
            try testing.expectEqual(v, visitOf(mt, t, q, li));
            v += 1;
        };
        for (36..layers) |li| {
            try testing.expectEqual(v, visitOf(mt, t, t - 1, li));
            v += 1;
        }
        for (0..n) |w| for ([_]usize{ 1, 3, 5 }) |lead| {
            const got = prefetchLayer(mt, layers, t, w, lead);
            if (w + lead >= n) {
                try testing.expect(got == null);
                continue;
            }
            try testing.expectEqual(@as(?usize, order[w + lead]), got);
            if (t == 1) try testing.expectEqual(@as(?usize, w + lead), got);
        };
    }
    try testing.expect(prefetchLayer(mt, layers, 2, 10, 0) == null);
    try testing.expectEqual(@as(?usize, 24), prefetchLayer(mt, layers, 2, visitOf(mt, 2, 0, 33), 3));
    try testing.expectEqual(@as(?usize, 37), prefetchLayer(mt, layers, 2, visitOf(mt, 2, 1, 34), 3));

    const short: Meta = .{ .core_start = 6, .core_end = 8, .passes = 3, .entry_rank = 4, .dim = 8, .hc = 4, .lora_scale = 2, .round = .trainer, .control = false, .entry_sha256 = @splat(0), .has_core = false, .has_coda = false };
    try testing.expectEqual(@as(usize, 12), visits(short, 8, 3));
    const want = [12]?usize{ 3, 4, 5, 6, 7, null, null, null, null, null, null, null };
    for (want, 0..) |j, w| try testing.expectEqual(j, prefetchLayer(short, 8, 3, w, 3));
}

test "R2L-08: dsv41_loop parseMeta rejects lora_scale overflowing f32 to +inf or underflowing to 0" {
    const a = testing.allocator;
    const json_inf =
        \\{"format":"sushi-dsv41-loop-v1","core":[0,2],"passes":2,"lora_round":"trainer","lora_scale":1e300,
        \\"entry_sha256":"0000000000000000000000000000000000000000000000000000000000000000",
        \\"adapters":{},"entry_rank":4,"hidden":8,"hc_mult":4}
    ;
    try expectError(error.LoopScale, parseMeta(a, json_inf));

    const json_zero =
        \\{"format":"sushi-dsv41-loop-v1","core":[0,2],"passes":2,"lora_round":"trainer","lora_scale":1e-100,
        \\"entry_sha256":"0000000000000000000000000000000000000000000000000000000000000000",
        \\"adapters":{},"entry_rank":4,"hidden":8,"hc_mult":4}
    ;
    try expectError(error.LoopScale, parseMeta(a, json_zero));
}

test "dsv41 loop: .sushi-loop-meta.json sidecar does not interfere with load" {
    const a = testing.allocator;
    const io = testing.io;
    const f = try fakeLoop(a, .{ 6, 8 }, 3, 4, 8, 2, 0.5, "");
    defer f.deinit(a);

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "loop.json", .data = f.json });
    try tmp.dir.writeFile(io, .{ .sub_path = "entry.safetensors", .data = f.entry });

    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const loop_dir = dir_buf[0..try tmp.dir.realPath(io, &dir_buf)];

    var sha_raw: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(f.entry, &sha_raw, .{});
    const sha_hex = std.fmt.bytesToHex(sha_raw, .lower);
    try loop_spec.writeLoopMeta(a, io, loop_dir, catalog_entries[0].repo, "cafebabe5678", &sha_hex, "v41-000060", 1_700_000_000);

    const geom: lora.Geometry = .{
        .dim = 8,
        .q_lora = 4,
        .o_in = 4,
        .layers = 10,
    };
    var loaded = try load(a, io, loop_dir, geom);
    defer loaded.deinit();
    try testing.expectEqual(@as(u32, 3), loaded.meta.passes);
    try testing.expectEqual(@as(u32, 8), loaded.meta.dim);
}

test "dsv41 loop: computeBaseTrunkSha256 and inspectFoldedTrunk verify hashes, reject mismatches, and separate digests" {
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = root_buf[0..try tmp.dir.realPath(io, &root_buf)];

    // Create a minimal pack dir with per-layer model-trunk-LL.safetensors headers.
    try tmp.dir.createDirPath(io, "pack");
    const mkSt = struct {
        fn make(alloc: std.mem.Allocator, hdr: []const u8, body_len: usize) ![]u8 {
            const out = try alloc.alloc(u8, 8 + hdr.len + body_len);
            std.mem.writeInt(u64, out[0..8], hdr.len, .little);
            @memcpy(out[8 .. 8 + hdr.len], hdr);
            @memset(out[8 + hdr.len ..], 0);
            return out;
        }
    }.make;
    const t6 = try mkSt(a, "{\"__metadata__\":{\"k\":\"4\",\"encoder\":\"t\"}}", 16);
    defer a.free(t6);
    const t7 = try mkSt(a, "{\"__metadata__\":{\"k\":\"4\",\"encoder\":\"t\"}}", 32);
    defer a.free(t7);
    try tmp.dir.writeFile(io, .{ .sub_path = "pack/model-trunk-06.safetensors", .data = t6 });
    try tmp.dir.writeFile(io, .{ .sub_path = "pack/model-trunk-07.safetensors", .data = t7 });

    const pack_dir = try std.fs.path.join(a, &.{ root, "pack" });
    defer a.free(pack_dir);
    const sha_a = try computeBaseTrunkSha256(a, io, pack_dir, &.{ 6, 7 });
    const sha_b = try computeBaseTrunkSha256(a, io, pack_dir, &.{ 7, 6 });
    try testing.expectEqualSlices(u8, &sha_a, &sha_b);

    // Mutating shard size invalidates base_trunk_sha256.
    const t7_diff = try mkSt(a, "{\"__metadata__\":{\"k\":\"4\",\"encoder\":\"t\"}}", 64);
    defer a.free(t7_diff);
    try tmp.dir.writeFile(io, .{ .sub_path = "pack/model-trunk-07.safetensors", .data = t7_diff });
    const sha_c = try computeBaseTrunkSha256(a, io, pack_dir, &.{ 6, 7 });
    try testing.expect(!std.mem.eql(u8, &sha_a, &sha_c));
    try tmp.dir.writeFile(io, .{ .sub_path = "pack/model-trunk-07.safetensors", .data = t7 });

    // Build a valid 128-grid fake loop export for inspectFoldedTrunk testing.
    const geom: lora.Geometry = .{
        .dim = 128,
        .q_lora = 128,
        .o_in = 128,
        .layers = 8,
        .q_out = 128,
        .kv_out = 128,
        .o_groups = 1,
        .o_lora = 128,
        .gin = 128,
        .inter = 128,
    };
    const fl = try fakeLoop(a, .{ 6, 7 }, 3, 2, 128, 2, 0.5, "");
    defer fl.deinit(a);
    try tmp.dir.createDirPath(io, "loop");
    try tmp.dir.writeFile(io, .{ .sub_path = "loop/loop.json", .data = fl.json });
    try tmp.dir.writeFile(io, .{ .sub_path = "loop/entry.safetensors", .data = fl.entry });
    const loop_dir = try std.fs.path.join(a, &.{ root, "loop" });
    defer a.free(loop_dir);

    var ex = try load(a, io, loop_dir, geom);
    defer ex.deinit();
    // Inject synthetic core (layer 6) & coda (layer 7) adapter descriptors for inspectFoldedTrunk.
    const core_layers = try a.alloc(lora.Layer, 1);
    core_layers[0] = .{ .index = 6, .q = undefined, .o = undefined };
    const coda_layers = try a.alloc(lora.Layer, 1);
    coda_layers[0] = .{ .index = 7, .q = undefined, .o = undefined };
    defer a.free(core_layers);
    defer a.free(coda_layers);
    const core_sha: [32]u8 = @splat(0xAA);
    const coda_sha: [32]u8 = @splat(0xBB);
    const core_hex = std.fmt.bytesToHex(core_sha, .lower);
    const coda_hex = std.fmt.bytesToHex(coda_sha, .lower);
    try tmp.dir.createDirPath(io, "loop/core");
    try tmp.dir.createDirPath(io, "loop/coda");
    const core_cfg_json = try std.fmt.allocPrint(a, "{{\"adapter_sha256\":\"{s}\",\"adapter_layers\":[6]}}", .{&core_hex});
    defer a.free(core_cfg_json);
    const coda_cfg_json = try std.fmt.allocPrint(a, "{{\"adapter_sha256\":\"{s}\",\"adapter_layers\":[7]}}", .{&coda_hex});
    defer a.free(coda_cfg_json);
    try tmp.dir.writeFile(io, .{ .sub_path = "loop/core/adapter_config.json", .data = core_cfg_json });
    try tmp.dir.writeFile(io, .{ .sub_path = "loop/coda/adapter_config.json", .data = coda_cfg_json });
    var ex_full = ex;
    ex_full.core = .{ .gpa = a, .rank = 2, .alpha = 32, .scale = 16, .layers = core_layers, .sha256 = core_sha };
    ex_full.coda = .{ .gpa = a, .rank = 2, .alpha = 32, .scale = 16, .layers = coda_layers, .sha256 = coda_sha };
    ex_full.meta.has_core = true;
    ex_full.meta.has_coda = true;

    // Absent folded_trunk.safetensors -> .absent.
    try testing.expect(inspectFoldedTrunk(a, io, loop_dir, pack_dir, &ex_full, geom) == .absent);

    // Construct a matching folded_trunk.safetensors header & payload for layers 6 and 7 at rate_n = 80.
    const buildFolded = struct {
        fn build(alloc: std.mem.Allocator, fmt: []const u8, csha: [32]u8, dsha: [32]u8, bsha: [32]u8, rate_n: u32, scale_str: []const u8) ![]u8 {
            const c_hex = std.fmt.bytesToHex(csha, .lower);
            const d_hex = std.fmt.bytesToHex(dsha, .lower);
            const b_hex = std.fmt.bytesToHex(bsha, .lower);
            var hdr: std.ArrayList(u8) = .empty;
            defer hdr.deinit(alloc);
            try hdr.print(
                alloc,
                "{{\"__metadata__\":{{\"format\":\"{s}\",\"adapter_core_sha256\":\"{s}\",\"adapter_coda_sha256\":\"{s}\",\"base_trunk_sha256\":\"{s}\",\"codec\":\"spec1-w15\",\"rate_n\":\"{d}\",\"quantizer\":\"ldlq\",\"lora_scale\":\"{s}\",\"core_start\":\"6\",\"core_end\":\"7\",\"coda_layers\":\"1\",\"calib_rows\":\"16\"}}",
                .{ fmt, &c_hex, &d_hex, &b_hex, rate_n, scale_str },
            );
            var off: usize = 0;
            for ([_]u32{ 6, 7 }) |li| {
                for (folded_matrix_tails, 0..) |tail, mi| {
                    const grouped = mi == 3;
                    const t_bytes: usize = 8 * 8 * rate_n * 2;
                    const s_bytes: usize = 128 * 2;
                    if (grouped) {
                        try hdr.print(alloc, ",\"model.layers.{d}.{s}.trellis\":{{\"dtype\":\"U16\",\"shape\":[1,8,8,{d}],\"data_offsets\":[{d},{d}]}}", .{ li, tail, rate_n, off, off + t_bytes });
                        off += t_bytes;
                        try hdr.print(alloc, ",\"model.layers.{d}.{s}.suh\":{{\"dtype\":\"F16\",\"shape\":[1,128],\"data_offsets\":[{d},{d}]}}", .{ li, tail, off, off + s_bytes });
                        off += s_bytes;
                        try hdr.print(alloc, ",\"model.layers.{d}.{s}.svh\":{{\"dtype\":\"F16\",\"shape\":[1,128],\"data_offsets\":[{d},{d}]}}", .{ li, tail, off, off + s_bytes });
                        off += s_bytes;
                    } else {
                        try hdr.print(alloc, ",\"model.layers.{d}.{s}.trellis\":{{\"dtype\":\"U16\",\"shape\":[8,8,{d}],\"data_offsets\":[{d},{d}]}}", .{ li, tail, rate_n, off, off + t_bytes });
                        off += t_bytes;
                        try hdr.print(alloc, ",\"model.layers.{d}.{s}.suh\":{{\"dtype\":\"F16\",\"shape\":[128],\"data_offsets\":[{d},{d}]}}", .{ li, tail, off, off + s_bytes });
                        off += s_bytes;
                        try hdr.print(alloc, ",\"model.layers.{d}.{s}.svh\":{{\"dtype\":\"F16\",\"shape\":[128],\"data_offsets\":[{d},{d}]}}", .{ li, tail, off, off + s_bytes });
                        off += s_bytes;
                    }
                }
            }
            try hdr.append(alloc, '}');
            const out = try alloc.alloc(u8, 8 + hdr.items.len + off);
            std.mem.writeInt(u64, out[0..8], hdr.items.len, .little);
            @memcpy(out[8 .. 8 + hdr.items.len], hdr.items);
            @memset(out[8 + hdr.items.len ..], 0);
            return out;
        }
    }.build;

    const good_bin = try buildFolded(a, folded_format, core_sha, coda_sha, sha_a, 80, "16.0");
    defer a.free(good_bin);
    try tmp.dir.writeFile(io, .{ .sub_path = "loop/" ++ folded_filename, .data = good_bin });

    const res_ok = inspectFoldedTrunk(a, io, loop_dir, pack_dir, &ex_full, geom);
    switch (res_ok) {
        .verified => |fm| {
            try testing.expectEqual(@as(u32, 80), fm.rate_n);
            try testing.expectEqual(@as(u64, 16), fm.calib_rows);
            try testing.expect(fm.resident_bytes > 0);
            const live_d = ex_full.digestAt(3);
            const fold_d = ex_full.digestWithFolded(3, fm.digest());
            try testing.expectEqual(live_d, ex_full.digestWithFolded(3, null));
            try testing.expect(live_d != fold_d);
        },
        else => return error.TestUnexpectedResult,
    }
    const probed_ok = probeFoldedTrunk(a, io, loop_dir, pack_dir, ex_full.meta, geom) orelse return error.TestUnexpectedResult;
    try testing.expectEqual(@as(u32, 80), probed_ok.rate_n);
    try testing.expect(probed_ok.resident_bytes > 0);

    // Truncated body fails both inspectFoldedTrunk and probeFoldedTrunk.
    try tmp.dir.writeFile(io, .{ .sub_path = "loop/" ++ folded_filename, .data = good_bin[0 .. good_bin.len - 4] });
    try testing.expect(inspectFoldedTrunk(a, io, loop_dir, pack_dir, &ex_full, geom) == .mismatch);
    try testing.expect(probeFoldedTrunk(a, io, loop_dir, pack_dir, ex_full.meta, geom) == null);

    // Mismatched base_trunk_sha256 -> .mismatch & probeFoldedTrunk null (never crashes or underbills).
    var bad_base = sha_a;
    bad_base[0] ^= 0xFF;
    const bad_base_bin = try buildFolded(a, folded_format, core_sha, coda_sha, bad_base, 80, "16.0");
    defer a.free(bad_base_bin);
    try tmp.dir.writeFile(io, .{ .sub_path = "loop/" ++ folded_filename, .data = bad_base_bin });
    try testing.expect(inspectFoldedTrunk(a, io, loop_dir, pack_dir, &ex_full, geom) == .mismatch);
    try testing.expect(probeFoldedTrunk(a, io, loop_dir, pack_dir, ex_full.meta, geom) == null);

    // Mismatched adapter_core_sha256 -> .mismatch & probeFoldedTrunk null.
    var bad_core = core_sha;
    bad_core[0] ^= 0xFF;
    const bad_core_bin = try buildFolded(a, folded_format, bad_core, coda_sha, sha_a, 80, "16.0");
    defer a.free(bad_core_bin);
    try tmp.dir.writeFile(io, .{ .sub_path = "loop/" ++ folded_filename, .data = bad_core_bin });
    try testing.expect(inspectFoldedTrunk(a, io, loop_dir, pack_dir, &ex_full, geom) == .mismatch);
    try testing.expect(probeFoldedTrunk(a, io, loop_dir, pack_dir, ex_full.meta, geom) == null);

    // Mismatched lora_scale -> .mismatch & probeFoldedTrunk null.
    const bad_scale_bin = try buildFolded(a, folded_format, core_sha, coda_sha, sha_a, 80, "8.0");
    defer a.free(bad_scale_bin);
    try tmp.dir.writeFile(io, .{ .sub_path = "loop/" ++ folded_filename, .data = bad_scale_bin });
    try testing.expect(inspectFoldedTrunk(a, io, loop_dir, pack_dir, &ex_full, geom) == .mismatch);
    try testing.expect(probeFoldedTrunk(a, io, loop_dir, pack_dir, ex_full.meta, geom) == null);

    // Multi-shard model.safetensors.index.json: mutating a second shard holding ffn.shared_experts.w2 invalidates base_trunk_sha256.
    try tmp.dir.createDirPath(io, "pack_idx");
    const s_attn = try mkSt(a, "{\"__metadata__\":{\"p\":\"a\"}}", 16);
    defer a.free(s_attn);
    const s_ffn1 = try mkSt(a, "{\"__metadata__\":{\"p\":\"f1\"}}", 24);
    defer a.free(s_ffn1);
    const s_ffn2 = try mkSt(a, "{\"__metadata__\":{\"p\":\"f2\"}}", 40);
    defer a.free(s_ffn2);
    try tmp.dir.writeFile(io, .{ .sub_path = "pack_idx/model-00001-of-00002.safetensors", .data = s_attn });
    try tmp.dir.writeFile(io, .{ .sub_path = "pack_idx/model-00002-of-00002.safetensors", .data = s_ffn1 });
    var idx_json: std.ArrayList(u8) = .empty;
    defer idx_json.deinit(a);
    try idx_json.appendSlice(a, "{\"weight_map\":{");
    for (folded_matrix_tails, 0..) |tail, mi| {
        if (mi > 0) try idx_json.append(a, ',');
        const shard = if (mi < 5) "model-00001-of-00002.safetensors" else "model-00002-of-00002.safetensors";
        try idx_json.print(a, "\"layers.6.{s}.trellis\":\"{s}\"", .{ tail, shard });
    }
    try idx_json.appendSlice(a, "}}");
    try tmp.dir.writeFile(io, .{ .sub_path = "pack_idx/model.safetensors.index.json", .data = idx_json.items });
    const pack_idx_dir = try std.fs.path.join(a, &.{ root, "pack_idx" });
    defer a.free(pack_idx_dir);
    const idx_sha1 = try computeBaseTrunkSha256(a, io, pack_idx_dir, &.{6});
    try tmp.dir.writeFile(io, .{ .sub_path = "pack_idx/model-00002-of-00002.safetensors", .data = s_ffn2 });
    const idx_sha2 = try computeBaseTrunkSha256(a, io, pack_idx_dir, &.{6});
    try testing.expect(!std.mem.eql(u8, &idx_sha1, &idx_sha2));
}

test "dsv41 loop: computeBaseTrunkSha256 v2 ignores pack_revision metadata and STQ bitwidth changes but detects mutated anchor weights" {
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = root_buf[0..try tmp.dir.realPath(io, &root_buf)];
    try tmp.dir.createDirPath(io, "pack_a");
    try tmp.dir.createDirPath(io, "pack_b");
    try tmp.dir.createDirPath(io, "pack_c");
    try tmp.dir.createDirPath(io, "pack_idx");

    const buildShard = struct {
        fn make(alloc: std.mem.Allocator, meta_json: []const u8, layer: u32, key_prefix: []const u8, trellis_n: usize, anchor_byte: u8) ![]u8 {
            const tr_bytes = trellis_n * 2;
            const hdr = try std.fmt.allocPrint(
                alloc,
                "{{\"__metadata__\":{s},\"{s}layers.{d}.hc_attn_fn\":{{\"dtype\":\"F32\",\"shape\":[2,2],\"data_offsets\":[0,16]}},\"{s}layers.{d}.hc_ffn_fn\":{{\"dtype\":\"F32\",\"shape\":[2,2],\"data_offsets\":[16,32]}},\"{s}layers.{d}.attn.wq_a.trellis\":{{\"dtype\":\"U16\",\"shape\":[1,1,{d}],\"data_offsets\":[32,{d}]}}}}",
                .{ meta_json, key_prefix, layer, key_prefix, layer, key_prefix, layer, trellis_n, 32 + tr_bytes },
            );
            defer alloc.free(hdr);
            const out = try alloc.alloc(u8, 8 + hdr.len + 32 + tr_bytes);
            std.mem.writeInt(u64, out[0..8], hdr.len, .little);
            @memcpy(out[8 .. 8 + hdr.len], hdr);
            @memset(out[8 + hdr.len ..], anchor_byte);
            // Put distinct trellis payload bytes so ignoring them is genuinely tested.
            @memset(out[8 + hdr.len + 32 ..], @as(u8, @truncate(trellis_n)));
            return out;
        }
    }.make;

    // pack_a: unstamped 2.7bpw (trellis_n=48)
    const a_l6 = try buildShard(a, "{\"k\":\"6\"}", 6, "", 48, 0x11);
    defer a.free(a_l6);
    try tmp.dir.writeFile(io, .{ .sub_path = "pack_a/model-trunk-06.safetensors", .data = a_l6 });

    // pack_b: stamped pack_revision="2.0" + different STQ bitwidth (1.75bpw, trellis_n=32) + model.layers prefix
    const b_l6 = try buildShard(a, "{\"k\":\"4\",\"pack_revision\":\"2.0\"}", 6, "model.", 32, 0x11);
    defer a.free(b_l6);
    try tmp.dir.writeFile(io, .{ .sub_path = "pack_b/model-trunk-06.safetensors", .data = b_l6 });

    // pack_c: same metadata & trellis_n as pack_a, but mutated anchor weights (0x12)
    const c_l6 = try buildShard(a, "{\"k\":\"6\"}", 6, "", 48, 0x12);
    defer a.free(c_l6);
    try tmp.dir.writeFile(io, .{ .sub_path = "pack_c/model-trunk-06.safetensors", .data = c_l6 });

    // pack_idx: indexed layout with same anchor bytes & different metadata/trellis
    try tmp.dir.writeFile(io, .{ .sub_path = "pack_idx/shard.safetensors", .data = b_l6 });
    try tmp.dir.writeFile(io, .{ .sub_path = "pack_idx/model.safetensors.index.json", .data = "{\"weight_map\":{\"model.layers.6.hc_attn_fn\":\"shard.safetensors\",\"model.layers.6.hc_ffn_fn\":\"shard.safetensors\"}}" });

    const dir_a = try std.fs.path.join(a, &.{ root, "pack_a" });
    defer a.free(dir_a);
    const dir_b = try std.fs.path.join(a, &.{ root, "pack_b" });
    defer a.free(dir_b);
    const dir_c = try std.fs.path.join(a, &.{ root, "pack_c" });
    defer a.free(dir_c);
    const dir_idx = try std.fs.path.join(a, &.{ root, "pack_idx" });
    defer a.free(dir_idx);

    const sha_a = try computeBaseTrunkSha256(a, io, dir_a, &.{6});
    const sha_b = try computeBaseTrunkSha256(a, io, dir_b, &.{6});
    const sha_c = try computeBaseTrunkSha256(a, io, dir_c, &.{6});
    const sha_idx = try computeBaseTrunkSha256(a, io, dir_idx, &.{6});

    try testing.expectEqualSlices(u8, &sha_a, &sha_b);
    try testing.expectEqualSlices(u8, &sha_a, &sha_idx);
    try testing.expect(!std.mem.eql(u8, &sha_a, &sha_c));

    // Single un-indexed model.safetensors produces the exact same v2 digest.
    try tmp.dir.createDirPath(io, "pack_single");
    try tmp.dir.writeFile(io, .{ .sub_path = "pack_single/model.safetensors", .data = a_l6 });
    const dir_single = try std.fs.path.join(a, &.{ root, "pack_single" });
    defer a.free(dir_single);
    const sha_single = try computeBaseTrunkSha256(a, io, dir_single, &.{6});
    try testing.expectEqualSlices(u8, &sha_a, &sha_single);

    // matchesBaseTrunkSha256 accepts BOTH v2 and legacy v1 on pack_a, while rejecting mutated anchor bytes on v2.
    var dir_a_h = try tmp.dir.openDir(io, "pack_a", .{ .iterate = true });
    defer dir_a_h.close(io);
    const sha_a_v1 = try computeBaseTrunkSha256V1(a, io, dir_a_h, &.{6});
    try testing.expect(!std.mem.eql(u8, &sha_a, &sha_a_v1));
    try testing.expect(try matchesBaseTrunkSha256(a, io, dir_a, &.{6}, &sha_a));
    try testing.expect(try matchesBaseTrunkSha256(a, io, dir_a, &.{6}, &sha_a_v1));
    try testing.expect(!(try matchesBaseTrunkSha256(a, io, dir_c, &.{6}, &sha_a)));

    // Fail-closed: truncated anchor payload, partial anchors, and unsafe weight_map paths MUST NOT silently fall back to v1!
    try tmp.dir.createDirPath(io, "pack_trunc");
    const dir_trunc = try std.fs.path.join(a, &.{ root, "pack_trunc" });
    defer a.free(dir_trunc);
    // Truncating into hc_ffn_fn (payload bytes [16..32], followed by trellis_n*2 bytes) must fail closed.
    const trunc_into_anchor = a_l6[0 .. a_l6.len - 48 * 2 - 4];
    try tmp.dir.writeFile(io, .{ .sub_path = "pack_trunc/model-trunk-06.safetensors", .data = trunc_into_anchor });
    try expectError(error.BaseTrunkMissing, computeBaseTrunkSha256(a, io, dir_trunc, &.{6}));
    try expectError(error.BaseTrunkMissing, matchesBaseTrunkSha256(a, io, dir_trunc, &.{6}, &sha_a));

    try tmp.dir.createDirPath(io, "pack_partial");
    const hdr_partial = "{\"layers.6.hc_attn_fn\":{\"dtype\":\"F32\",\"shape\":[2,2],\"data_offsets\":[0,16]}}";
    const part_buf = try a.alloc(u8, 8 + hdr_partial.len + 16);
    defer a.free(part_buf);
    std.mem.writeInt(u64, part_buf[0..8], hdr_partial.len, .little);
    @memcpy(part_buf[8 .. 8 + hdr_partial.len], hdr_partial);
    @memset(part_buf[8 + hdr_partial.len ..], 0x11);
    try tmp.dir.writeFile(io, .{ .sub_path = "pack_partial/model-trunk-06.safetensors", .data = part_buf });
    const dir_partial = try std.fs.path.join(a, &.{ root, "pack_partial" });
    defer a.free(dir_partial);
    try expectError(error.BaseTrunkMissing, computeBaseTrunkSha256(a, io, dir_partial, &.{6}));

    try tmp.dir.createDirPath(io, "pack_unsafe");
    try tmp.dir.writeFile(io, .{ .sub_path = "pack_unsafe/model.safetensors.index.json", .data = "{\"weight_map\":{\"layers.6.hc_attn_fn\":\"../pack_a/model-trunk-06.safetensors\",\"layers.6.hc_ffn_fn\":\"../pack_a/model-trunk-06.safetensors\"}}" });
    const dir_unsafe = try std.fs.path.join(a, &.{ root, "pack_unsafe" });
    defer a.free(dir_unsafe);
    try expectError(error.BaseTrunkMissing, computeBaseTrunkSha256(a, io, dir_unsafe, &.{6}));

    // OOM safety across both per-layer and indexed v2 paths (zero leaked fds or headers).
    try testing.checkAllAllocationFailures(a, struct {
        fn run(gpa: std.mem.Allocator, io_: std.Io, d_per: []const u8, d_idx: []const u8) !void {
            _ = try computeBaseTrunkSha256(gpa, io_, d_per, &.{6});
            _ = try computeBaseTrunkSha256(gpa, io_, d_idx, &.{6});
        }
    }.run, .{ io, dir_a, dir_idx });
}

test "dsv41 loop: computeBaseDsparkSha256 v2 ignores pack_revision and MTP bitwidth changes, detects mutations, and keeps legacy v1 compat" {
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = root_buf[0..try tmp.dir.realPath(io, &root_buf)];
    try tmp.dir.createDirPath(io, "dp_a");
    try tmp.dir.createDirPath(io, "dp_b");
    try tmp.dir.createDirPath(io, "dp_c");
    try tmp.dir.createDirPath(io, "dp_idx");

    const buildMtp = struct {
        fn make(alloc: std.mem.Allocator, meta_json: []const u8, stage: u32, trellis_n: usize, anchor_byte: u8) ![]u8 {
            const tr_bytes = trellis_n * 2;
            const hdr = try std.fmt.allocPrint(
                alloc,
                "{{\"__metadata__\":{s},\"mtp.{d}.hc_attn_fn\":{{\"dtype\":\"F32\",\"shape\":[2,2],\"data_offsets\":[0,16]}},\"mtp.{d}.hc_ffn_fn\":{{\"dtype\":\"F32\",\"shape\":[2,2],\"data_offsets\":[16,32]}},\"mtp.{d}.attn.wq_a.trellis\":{{\"dtype\":\"U16\",\"shape\":[1,1,{d}],\"data_offsets\":[32,{d}]}}}}",
                .{ meta_json, stage, stage, stage, trellis_n, 32 + tr_bytes },
            );
            defer alloc.free(hdr);
            const out = try alloc.alloc(u8, 8 + hdr.len + 32 + tr_bytes);
            std.mem.writeInt(u64, out[0..8], hdr.len, .little);
            @memcpy(out[8 .. 8 + hdr.len], hdr);
            @memset(out[8 + hdr.len ..], anchor_byte);
            @memset(out[8 + hdr.len + 32 ..], @as(u8, @truncate(trellis_n)));
            return out;
        }
    }.make;

    // dp_a: 2.7bpw (k=5, trellis_n=80) unstamped; dp_b: 1.75bpw (k=4, trellis_n=64) stamped pack_revision=2.0
    const a0 = try buildMtp(a, "{\"k\":\"5\"}", 0, 80, 0x41);
    defer a.free(a0);
    const a1 = try buildMtp(a, "{\"k\":\"5\"}", 1, 80, 0x42);
    defer a.free(a1);
    const b0 = try buildMtp(a, "{\"k\":\"4\",\"pack_revision\":\"2.0\"}", 0, 64, 0x41);
    defer a.free(b0);
    const b1 = try buildMtp(a, "{\"k\":\"4\",\"pack_revision\":\"2.0\"}", 1, 64, 0x42);
    defer a.free(b1);
    const c1 = try buildMtp(a, "{\"k\":\"5\"}", 1, 80, 0x43);
    defer a.free(c1);

    try tmp.dir.writeFile(io, .{ .sub_path = "dp_a/model-mtp-trunk-0.safetensors", .data = a0 });
    try tmp.dir.writeFile(io, .{ .sub_path = "dp_a/model-mtp-trunk-1.safetensors", .data = a1 });
    try tmp.dir.writeFile(io, .{ .sub_path = "dp_b/model-mtp-trunk-0.safetensors", .data = b0 });
    try tmp.dir.writeFile(io, .{ .sub_path = "dp_b/model-mtp-trunk-1.safetensors", .data = b1 });
    try tmp.dir.writeFile(io, .{ .sub_path = "dp_c/model-mtp-trunk-0.safetensors", .data = a0 });
    try tmp.dir.writeFile(io, .{ .sub_path = "dp_c/model-mtp-trunk-1.safetensors", .data = c1 });

    // dp_idx: BF16-style indexed layout
    try tmp.dir.writeFile(io, .{ .sub_path = "dp_idx/s0.safetensors", .data = b0 });
    try tmp.dir.writeFile(io, .{ .sub_path = "dp_idx/s1.safetensors", .data = b1 });
    try tmp.dir.writeFile(io, .{ .sub_path = "dp_idx/model.safetensors.index.json", .data = "{\"weight_map\":{\"mtp.0.hc_attn_fn\":\"s0.safetensors\",\"mtp.0.hc_ffn_fn\":\"s0.safetensors\",\"mtp.1.hc_attn_fn\":\"s1.safetensors\",\"mtp.1.hc_ffn_fn\":\"s1.safetensors\"}}" });

    const dir_a = try std.fs.path.join(a, &.{ root, "dp_a" });
    defer a.free(dir_a);
    const dir_b = try std.fs.path.join(a, &.{ root, "dp_b" });
    defer a.free(dir_b);
    const dir_c = try std.fs.path.join(a, &.{ root, "dp_c" });
    defer a.free(dir_c);
    const dir_idx = try std.fs.path.join(a, &.{ root, "dp_idx" });
    defer a.free(dir_idx);

    const sha_a = try computeBaseDsparkSha256(a, io, dir_a, 2);
    const sha_b = try computeBaseDsparkSha256(a, io, dir_b, 2);
    const sha_c = try computeBaseDsparkSha256(a, io, dir_c, 2);
    const sha_idx = try computeBaseDsparkSha256(a, io, dir_idx, 2);

    try testing.expectEqualSlices(u8, &sha_a, &sha_b);
    try testing.expectEqualSlices(u8, &sha_a, &sha_idx);
    try testing.expect(!std.mem.eql(u8, &sha_a, &sha_c));

    // Legacy v1 digest still matches on exact pack dp_a, while v2 rejects mutated dp_c.
    var dir_a_h = try tmp.dir.openDir(io, "dp_a", .{ .iterate = true });
    defer dir_a_h.close(io);
    const sha_a_v1 = try computeBaseDsparkSha256V1(a, io, dir_a_h, 2);
    try testing.expect(!std.mem.eql(u8, &sha_a, &sha_a_v1));
    try testing.expect(try matchesBaseDsparkSha256(a, io, dir_a, 2, &sha_a));
    try testing.expect(try matchesBaseDsparkSha256(a, io, dir_a, 2, &sha_a_v1));
    try testing.expect(!(try matchesBaseDsparkSha256(a, io, dir_c, 2, &sha_a)));

    // Truncated MTP anchor fails closed (no silent v1 fallback).
    try tmp.dir.createDirPath(io, "dp_trunc");
    try tmp.dir.writeFile(io, .{ .sub_path = "dp_trunc/model-mtp-trunk-0.safetensors", .data = a0 });
    try tmp.dir.writeFile(io, .{ .sub_path = "dp_trunc/model-mtp-trunk-1.safetensors", .data = a1[0 .. a1.len - 80 * 2 - 4] });
    const dir_trunc = try std.fs.path.join(a, &.{ root, "dp_trunc" });
    defer a.free(dir_trunc);
    try expectError(error.BaseDsparkMissing, computeBaseDsparkSha256(a, io, dir_trunc, 2));
}

test "dsv41 loop: parseEarlyExitCos validates default-off, (0, 1) active range, and invalid inputs" {
    try testing.expectEqual(EarlyExitCosParse.off, parseEarlyExitCos(""));
    try testing.expectEqual(EarlyExitCosParse.off, parseEarlyExitCos("   \t\n"));
    try testing.expectEqual(EarlyExitCosParse.off, parseEarlyExitCos("0"));
    try testing.expectEqual(EarlyExitCosParse.off, parseEarlyExitCos("0.0"));
    try testing.expectEqual(EarlyExitCosParse.off, parseEarlyExitCos("-0.0"));
    try testing.expectEqual(EarlyExitCosParse.off, parseEarlyExitCos("1"));
    try testing.expectEqual(EarlyExitCosParse.off, parseEarlyExitCos(" 1.0 "));

    switch (parseEarlyExitCos("0.985")) {
        .active => |v| try testing.expectApproxEqAbs(@as(f32, 0.985), v, 1e-6),
        else => return error.TestUnexpectedResult,
    }
    switch (parseEarlyExitCos("0.01")) {
        .active => |v| try testing.expectApproxEqAbs(@as(f32, 0.01), v, 1e-6),
        else => return error.TestUnexpectedResult,
    }

    try testing.expectEqual(EarlyExitCosParse.invalid, parseEarlyExitCos("-0.1"));
    try testing.expectEqual(EarlyExitCosParse.invalid, parseEarlyExitCos("1.01"));
    try testing.expectEqual(EarlyExitCosParse.invalid, parseEarlyExitCos("nan"));
    try testing.expectEqual(EarlyExitCosParse.invalid, parseEarlyExitCos("inf"));
    try testing.expectEqual(EarlyExitCosParse.invalid, parseEarlyExitCos("-inf"));
    try testing.expectEqual(EarlyExitCosParse.invalid, parseEarlyExitCos("fast"));
}

test "dsv41 loop: delta_rms_match manifest parsing and backward-compatible digest isolation" {
    const a = testing.allocator;
    const f = try fakeLoop(a, .{ 6, 8 }, 3, 4, 8, 2, 0.5, "");
    defer f.deinit(a);

    // Absent delta_rms_match defaults to false (100% backward-compatible with r5a-000300 / v41-000060).
    const mt_absent = try parseMeta(a, f.json);
    try testing.expect(!mt_absent.delta_rms_match);

    // Explicit false parses as false.
    const j_false = try std.mem.replaceOwned(u8, a, f.json, "\"control\":false", "\"control\":false,\"delta_rms_match\":false");
    defer a.free(j_false);
    const mt_false = try parseMeta(a, j_false);
    try testing.expect(!mt_false.delta_rms_match);

    // Explicit true parses as true.
    const j_true = try std.mem.replaceOwned(u8, a, f.json, "\"control\":false", "\"control\":false,\"delta_rms_match\":true");
    defer a.free(j_true);
    const mt_true = try parseMeta(a, j_true);
    try testing.expect(mt_true.delta_rms_match);

    // Non-bool values are rejected with error.LoopMalformed.
    for ([_][]const u8{
        "\"control\":false,\"delta_rms_match\":1",
        "\"control\":false,\"delta_rms_match\":0",
        "\"control\":false,\"delta_rms_match\":\"true\"",
        "\"control\":false,\"delta_rms_match\":null",
        "\"control\":false,\"delta_rms_match\":[]",
    }) |bad| {
        const j_bad = try std.mem.replaceOwned(u8, a, f.json, "\"control\":false", bad);
        defer a.free(j_bad);
        try expectError(error.LoopMalformed, parseMeta(a, j_bad));
    }

    // Digest: absent and explicit false match the unsalted historical digest identically,
    // while true produces a distinct digest across digest(), digestAt(), and digestWithFolded().
    const loaded_absent: Loaded = .{ .gpa = a, .meta = mt_absent, .entries = &.{} };
    const loaded_false: Loaded = .{ .gpa = a, .meta = mt_false, .entries = &.{} };
    const loaded_true: Loaded = .{ .gpa = a, .meta = mt_true, .entries = &.{} };

    var h_legacy = std.crypto.hash.sha2.Sha256.init(.{});
    h_legacy.update(format ++ "\x00");
    h_legacy.update(&mt_absent.entry_sha256);
    h_legacy.update(&[_]u8{ 0, 0 });
    h_legacy.update(std.mem.asBytes(&mt_absent.core_start));
    h_legacy.update(std.mem.asBytes(&mt_absent.core_end));
    h_legacy.update(std.mem.asBytes(&mt_absent.passes));
    h_legacy.update(std.mem.asBytes(&mt_absent.lora_scale));
    h_legacy.update(@tagName(mt_absent.round));
    h_legacy.update(&[_]u8{@intFromBool(mt_absent.control)});
    var legacy_out: [32]u8 = undefined;
    h_legacy.final(&legacy_out);
    const legacy_digest = std.mem.readInt(u64, legacy_out[0..8], .little) | 1;

    try testing.expectEqual(legacy_digest, loaded_absent.digest());
    try testing.expectEqual(legacy_digest, loaded_false.digest());
    try testing.expect(loaded_true.digest() != legacy_digest);
    try testing.expect(loaded_true.digestAt(3) != loaded_false.digestAt(3));
    try testing.expect(loaded_true.digestWithFolded(3, 0x1234_5679) != loaded_false.digestWithFolded(3, 0x1234_5679));
}

extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
extern "c" fn unsetenv(name: [*:0]const u8) c_int;

test "dsv41 loop: computeBaseDsparkSha256 and verifyFoldedDspark validate metadata, shapes, markov, env bypass, and digest isolation" {
    const a = testing.allocator;
    const io = testing.io;
    _ = unsetenv("SUSHI_LOOP_LIVE");
    _ = unsetenv("SUSHI_LOOP_DSPARK_OFF");
    defer _ = unsetenv("SUSHI_LOOP_LIVE");
    defer _ = unsetenv("SUSHI_LOOP_DSPARK_OFF");

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = root_buf[0..try tmp.dir.realPath(io, &root_buf)];

    const mkSt = struct {
        fn make(alloc: std.mem.Allocator, hdr: []const u8, body_len: usize) ![]u8 {
            const out = try alloc.alloc(u8, 8 + hdr.len + body_len);
            std.mem.writeInt(u64, out[0..8], hdr.len, .little);
            @memcpy(out[8 .. 8 + hdr.len], hdr);
            @memset(out[8 + hdr.len ..], 0);
            return out;
        }
    }.make;

    // 1. Per-stage model-mtp-trunk-{si}.safetensors hashing & mutation sensitivity.
    try tmp.dir.createDirPath(io, "pack");
    const m0 = try mkSt(a, "{\"__metadata__\":{\"k\":\"5\"}}", 16);
    defer a.free(m0);
    const m1 = try mkSt(a, "{\"__metadata__\":{\"k\":\"5\"}}", 24);
    defer a.free(m1);
    try tmp.dir.writeFile(io, .{ .sub_path = "pack/model-mtp-trunk-0.safetensors", .data = m0 });
    try tmp.dir.writeFile(io, .{ .sub_path = "pack/model-mtp-trunk-1.safetensors", .data = m1 });
    const pack_dir = try std.fs.path.join(a, &.{ root, "pack" });
    defer a.free(pack_dir);

    const sha_base = try computeBaseDsparkSha256(a, io, pack_dir, 2);
    const m1_mod = try mkSt(a, "{\"__metadata__\":{\"k\":\"5\"}}", 40);
    defer a.free(m1_mod);
    try tmp.dir.writeFile(io, .{ .sub_path = "pack/model-mtp-trunk-1.safetensors", .data = m1_mod });
    const sha_mod = try computeBaseDsparkSha256(a, io, pack_dir, 2);
    try testing.expect(!std.mem.eql(u8, &sha_base, &sha_mod));
    try tmp.dir.writeFile(io, .{ .sub_path = "pack/model-mtp-trunk-1.safetensors", .data = m1 });

    // 2. Build a 128-grid DsparkGeometry for verifyFoldedDspark.
    const dgeom: DsparkGeometry = .{
        .lora = .{
            .dim = 128,
            .q_lora = 128,
            .o_in = 128,
            .layers = 8,
            .q_out = 128,
            .kv_out = 128,
            .o_groups = 1,
            .o_lora = 128,
            .gin = 128,
            .inter = 128,
        },
        .n_mtp = 2,
        .n_targets = 2,
        .vocab = 64,
        .markov_rank = 16,
    };

    try tmp.dir.createDirPath(io, "loop");
    const loop_dir = try std.fs.path.join(a, &.{ root, "loop" });
    defer a.free(loop_dir);

    // Absent -> .absent & probeFoldedDspark null.
    try testing.expect(verifyFoldedDspark(a, io, loop_dir, pack_dir, dgeom) == .absent);
    try testing.expect(probeFoldedDspark(a, io, loop_dir, pack_dir, dgeom) == null);

    const buildDspark = struct {
        fn build(
            alloc: std.mem.Allocator,
            fmt: []const u8,
            codec: []const u8,
            quantizer: []const u8,
            bsha: [32]u8,
            rate_n: u32,
            n_mtp: u32,
            has_markov: bool,
            include_markov_tensors: bool,
            markov_dtype: []const u8,
        ) ![]u8 {
            const b_hex = std.fmt.bytesToHex(bsha, .lower);
            const ad_hex = "1234567890abcdef1234567890abcdef1234567890abcdef1234567890abcdef";
            var hdr: std.ArrayList(u8) = .empty;
            defer hdr.deinit(alloc);
            try hdr.print(
                alloc,
                "{{\"__metadata__\":{{\"format\":\"{s}\",\"codec\":\"{s}\",\"quantizer\":\"{s}\",\"rate_n\":\"{d}\",\"n_mtp\":\"{d}\",\"base_dspark_sha256\":\"{s}\",\"adapter_sha256\":\"{s}\",\"has_markov\":\"{s}\",\"lora_scale\":\"2.0\",\"used_grams\":\"true\"}}",
                .{ fmt, codec, quantizer, rate_n, n_mtp, &b_hex, ad_hex, if (has_markov) "true" else "false" },
            );
            var off: usize = 0;
            // main_proj: [256, 128] -> trellis [16, 8, rate_n]
            const mp_t: usize = 16 * 8 * rate_n * 2;
            const mp_u: usize = 256 * 2;
            const mp_v: usize = 128 * 2;
            try hdr.print(alloc, ",\"mtp.0.main_proj.trellis\":{{\"dtype\":\"U16\",\"shape\":[16,8,{d}],\"data_offsets\":[{d},{d}]}}", .{ rate_n, off, off + mp_t });
            off += mp_t;
            try hdr.print(alloc, ",\"mtp.0.main_proj.suh\":{{\"dtype\":\"F16\",\"shape\":[256],\"data_offsets\":[{d},{d}]}}", .{ off, off + mp_u });
            off += mp_u;
            try hdr.print(alloc, ",\"mtp.0.main_proj.svh\":{{\"dtype\":\"F16\",\"shape\":[128],\"data_offsets\":[{d},{d}]}}", .{ off, off + mp_v });
            off += mp_v;

            for (0..n_mtp) |si| {
                for (folded_matrix_tails, 0..) |tail, mi| {
                    const t_bytes: usize = 8 * 8 * rate_n * 2;
                    const s_bytes: usize = 128 * 2;
                    if (mi == 3) {
                        try hdr.print(alloc, ",\"mtp.{d}.{s}.trellis\":{{\"dtype\":\"U16\",\"shape\":[1,8,8,{d}],\"data_offsets\":[{d},{d}]}}", .{ si, tail, rate_n, off, off + t_bytes });
                        off += t_bytes;
                        try hdr.print(alloc, ",\"mtp.{d}.{s}.suh\":{{\"dtype\":\"F16\",\"shape\":[1,128],\"data_offsets\":[{d},{d}]}}", .{ si, tail, off, off + s_bytes });
                        off += s_bytes;
                        try hdr.print(alloc, ",\"mtp.{d}.{s}.svh\":{{\"dtype\":\"F16\",\"shape\":[1,128],\"data_offsets\":[{d},{d}]}}", .{ si, tail, off, off + s_bytes });
                        off += s_bytes;
                    } else {
                        try hdr.print(alloc, ",\"mtp.{d}.{s}.trellis\":{{\"dtype\":\"U16\",\"shape\":[8,8,{d}],\"data_offsets\":[{d},{d}]}}", .{ si, tail, rate_n, off, off + t_bytes });
                        off += t_bytes;
                        try hdr.print(alloc, ",\"mtp.{d}.{s}.suh\":{{\"dtype\":\"F16\",\"shape\":[128],\"data_offsets\":[{d},{d}]}}", .{ si, tail, off, off + s_bytes });
                        off += s_bytes;
                        try hdr.print(alloc, ",\"mtp.{d}.{s}.svh\":{{\"dtype\":\"F16\",\"shape\":[128],\"data_offsets\":[{d},{d}]}}", .{ si, tail, off, off + s_bytes });
                        off += s_bytes;
                    }
                }
            }
            if (include_markov_tensors) {
                const mk_bytes: usize = 64 * 16 * 2;
                try hdr.print(alloc, ",\"mtp.{d}.markov_head.embed.weight\":{{\"dtype\":\"{s}\",\"shape\":[64,16],\"data_offsets\":[{d},{d}]}}", .{ n_mtp - 1, markov_dtype, off, off + mk_bytes });
                off += mk_bytes;
                try hdr.print(alloc, ",\"mtp.{d}.markov_head.head.weight\":{{\"dtype\":\"{s}\",\"shape\":[64,16],\"data_offsets\":[{d},{d}]}}", .{ n_mtp - 1, markov_dtype, off, off + mk_bytes });
                off += mk_bytes;
            }
            try hdr.append(alloc, '}');
            const out = try alloc.alloc(u8, 8 + hdr.items.len + off);
            std.mem.writeInt(u64, out[0..8], hdr.items.len, .little);
            @memcpy(out[8 .. 8 + hdr.items.len], hdr.items);
            @memset(out[8 + hdr.items.len ..], 0);
            return out;
        }
    }.build;

    // 3. Valid without markov & valid with merged BF16 markov.
    const good_no_mk = try buildDspark(a, folded_dspark_format, folded_codec, folded_quantizer, sha_base, 80, 2, false, false, "BF16");
    defer a.free(good_no_mk);
    try tmp.dir.writeFile(io, .{ .sub_path = "loop/" ++ folded_dspark_filename, .data = good_no_mk });
    switch (verifyFoldedDspark(a, io, loop_dir, pack_dir, dgeom)) {
        .verified => |dm| {
            try testing.expectEqual(@as(u32, 80), dm.rate_n);
            try testing.expectEqual(@as(u32, 2), dm.n_mtp);
            try testing.expect(!dm.has_markov);
            try testing.expect(dm.used_grams);
            try testing.expect(dm.resident_bytes > 0);
        },
        else => return error.TestUnexpectedResult,
    }
    const pr = probeFoldedDspark(a, io, loop_dir, pack_dir, dgeom) orelse return error.TestUnexpectedResult;
    try testing.expectEqual(@as(u32, 80), pr.rate_n);

    const good_mk = try buildDspark(a, folded_dspark_format, folded_codec, folded_quantizer, sha_base, 80, 2, true, true, "BF16");
    defer a.free(good_mk);
    try tmp.dir.writeFile(io, .{ .sub_path = "loop/" ++ folded_dspark_filename, .data = good_mk });
    var dm_mk_digest: u64 = 0;
    switch (verifyFoldedDspark(a, io, loop_dir, pack_dir, dgeom)) {
        .verified => |dm| {
            try testing.expect(dm.has_markov);
            dm_mk_digest = dm.digest();
        },
        else => return error.TestUnexpectedResult,
    }

    // digestWithFoldedAll isolates folded_dspark cleanly and matches digestWithFolded when null.
    const fl = try fakeLoop(a, .{ 6, 7 }, 3, 2, 128, 2, 0.5, "");
    defer fl.deinit(a);
    const mt = try parseMeta(a, fl.json);
    const loaded_dummy: Loaded = .{ .gpa = a, .meta = mt, .entries = &.{} };
    const d_base = loaded_dummy.digestWithFolded(3, 0xABCD);
    try testing.expectEqual(d_base, loaded_dummy.digestWithFoldedAll(3, 0xABCD, null));
    const content = loaded_dummy.digest();
    try testing.expectEqual(d_base, Loaded.digestForDepth(content, 3, 0xABCD, null));
    try testing.expect(Loaded.digestForDepth(content, 2, 0xABCD, null) != d_base);
    try testing.expect(loaded_dummy.digestWithFoldedAll(3, 0xABCD, dm_mk_digest) != d_base);

    // 4. Env bypasses: SUSHI_LOOP_DSPARK_OFF=1 and SUSHI_LOOP_LIVE=1.
    try testing.expectEqual(@as(c_int, 0), setenv("SUSHI_LOOP_DSPARK_OFF", "1", 1));
    try testing.expect(verifyFoldedDspark(a, io, loop_dir, pack_dir, dgeom) == .skipped_env);
    try testing.expect(probeFoldedDspark(a, io, loop_dir, pack_dir, dgeom) == null);
    _ = unsetenv("SUSHI_LOOP_DSPARK_OFF");

    try testing.expectEqual(@as(c_int, 0), setenv("SUSHI_LOOP_LIVE", "1", 1));
    try testing.expect(verifyFoldedDspark(a, io, loop_dir, pack_dir, dgeom) == .skipped_env);
    _ = unsetenv("SUSHI_LOOP_LIVE");

    // 5. Reject mismatches: truncated body, wrong base sha, wrong format, wrong codec, bad rate_n, wrong n_mtp,
    //    missing markov tensor when has_markov=true, wrong markov dtype.
    try tmp.dir.writeFile(io, .{ .sub_path = "loop/" ++ folded_dspark_filename, .data = good_mk[0 .. good_mk.len - 4] });
    try testing.expect(verifyFoldedDspark(a, io, loop_dir, pack_dir, dgeom) == .mismatch);

    var bad_sha = sha_base;
    bad_sha[0] ^= 0xFF;
    const bad_cases = [_][]u8{
        try buildDspark(a, folded_dspark_format, folded_codec, folded_quantizer, bad_sha, 80, 2, false, false, "BF16"),
        try buildDspark(a, "sushi-dsv41-folded-dspark-v0", folded_codec, folded_quantizer, sha_base, 80, 2, false, false, "BF16"),
        try buildDspark(a, folded_dspark_format, "pair1-w16-v1", folded_quantizer, sha_base, 80, 2, false, false, "BF16"),
        try buildDspark(a, folded_dspark_format, folded_codec, "rtn", sha_base, 80, 2, false, false, "BF16"),
        try buildDspark(a, folded_dspark_format, folded_codec, folded_quantizer, sha_base, 13, 2, false, false, "BF16"),
        try buildDspark(a, folded_dspark_format, folded_codec, folded_quantizer, sha_base, 80, 1, false, false, "BF16"),
        try buildDspark(a, folded_dspark_format, folded_codec, folded_quantizer, sha_base, 80, 2, true, false, "BF16"),
        try buildDspark(a, folded_dspark_format, folded_codec, folded_quantizer, sha_base, 80, 2, true, true, "F16"),
    };
    defer for (bad_cases) |bc| a.free(bc);
    for (bad_cases) |bc| {
        try tmp.dir.writeFile(io, .{ .sub_path = "loop/" ++ folded_dspark_filename, .data = bc });
        try testing.expect(verifyFoldedDspark(a, io, loop_dir, pack_dir, dgeom) == .mismatch);
        try testing.expect(probeFoldedDspark(a, io, loop_dir, pack_dir, dgeom) == null);
    }
}

test "dsv41 loop: readAdapterConfigHeader frees its layers slice when an adapter_layers entry is not an integer" {
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "core");
    const sha_hex = "0000000000000000000000000000000000000000000000000000000000000000";
    const cfg = try std.fmt.allocPrint(a, "{{\"adapter_sha256\":\"{s}\",\"adapter_layers\":[6,\"not-a-layer\"]}}", .{sha_hex});
    defer a.free(cfg);
    try tmp.dir.writeFile(io, .{ .sub_path = "core/adapter_config.json", .data = cfg });
    // The allocator is the leak detector: the rejected entry must free the slice it filled.
    try testing.expect(readAdapterConfigHeader(a, io, tmp.dir, "core") == null);
}

test "dsv41 loop: computeBaseTrunkSha256 frees every shard name exactly once on every OOM path" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = root_buf[0..try tmp.dir.realPath(io, &root_buf)];
    try tmp.dir.createDirPath(io, "pack");
    const mkSt = struct {
        fn make(alloc: std.mem.Allocator, hdr: []const u8, body_len: usize) ![]u8 {
            const out = try alloc.alloc(u8, 8 + hdr.len + body_len);
            std.mem.writeInt(u64, out[0..8], hdr.len, .little);
            @memcpy(out[8 .. 8 + hdr.len], hdr);
            @memset(out[8 + hdr.len ..], 0);
            return out;
        }
    }.make;
    const t6 = try mkSt(testing.allocator, "{\"__metadata__\":{\"k\":\"4\",\"encoder\":\"t\"}}", 16);
    defer testing.allocator.free(t6);
    const t7 = try mkSt(testing.allocator, "{\"__metadata__\":{\"k\":\"4\",\"encoder\":\"t\"}}", 32);
    defer testing.allocator.free(t7);
    try tmp.dir.writeFile(io, .{ .sub_path = "pack/model-trunk-06.safetensors", .data = t6 });
    try tmp.dir.writeFile(io, .{ .sub_path = "pack/model-trunk-07.safetensors", .data = t7 });
    const pack_dir = try std.fs.path.join(testing.allocator, &.{ root, "pack" });
    defer testing.allocator.free(pack_dir);

    // Every allocation the hash makes can fail: each duped shard name must be freed exactly once
    // (the backing testing allocator reports a leak or panics on a double free).
    var fail_index: usize = 0;
    while (fail_index < 16) : (fail_index += 1) {
        var failing = std.testing.FailingAllocator.init(testing.allocator, .{ .fail_index = fail_index });
        _ = computeBaseTrunkSha256(failing.allocator(), io, pack_dir, &.{ 6, 7 }) catch {};
    }
}

test "dsv41 loop: verifyFoldedDspark v2 extras and block_size validate shapes, isolate digests, and keep v1 backwards compatibility" {
    const a = testing.allocator;
    const io = testing.io;
    _ = unsetenv("SUSHI_LOOP_LIVE");
    _ = unsetenv("SUSHI_LOOP_DSPARK_OFF");
    defer _ = unsetenv("SUSHI_LOOP_LIVE");
    defer _ = unsetenv("SUSHI_LOOP_DSPARK_OFF");

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = root_buf[0..try tmp.dir.realPath(io, &root_buf)];

    const mkSt = struct {
        fn make(alloc: std.mem.Allocator, hdr: []const u8, body_len: usize) ![]u8 {
            const out = try alloc.alloc(u8, 8 + hdr.len + body_len);
            std.mem.writeInt(u64, out[0..8], hdr.len, .little);
            @memcpy(out[8 .. 8 + hdr.len], hdr);
            @memset(out[8 + hdr.len ..], 0);
            return out;
        }
    }.make;

    try tmp.dir.createDirPath(io, "pack");
    try tmp.dir.createDirPath(io, "loop");
    const m0 = try mkSt(a, "{\"__metadata__\":{\"k\":\"5\"}}", 16);
    defer a.free(m0);
    const m1 = try mkSt(a, "{\"__metadata__\":{\"k\":\"5\"}}", 24);
    defer a.free(m1);
    try tmp.dir.writeFile(io, .{ .sub_path = "pack/model-mtp-trunk-0.safetensors", .data = m0 });
    try tmp.dir.writeFile(io, .{ .sub_path = "pack/model-mtp-trunk-1.safetensors", .data = m1 });
    const pack_dir = try std.fs.path.join(a, &.{ root, "pack" });
    defer a.free(pack_dir);
    const loop_dir = try std.fs.path.join(a, &.{ root, "loop" });
    defer a.free(loop_dir);

    const sha_base = try computeBaseDsparkSha256(a, io, pack_dir, 2);
    const dgeom: DsparkGeometry = .{
        .lora = .{
            .dim = 128,
            .q_lora = 128,
            .o_in = 128,
            .layers = 8,
            .q_out = 128,
            .kv_out = 128,
            .o_groups = 1,
            .o_lora = 128,
            .gin = 128,
            .inter = 128,
        },
        .n_mtp = 2,
        .n_targets = 2,
        .vocab = 64,
        .markov_rank = 16,
        .heads = 4,
        .head_dim = 32,
        .hc_mult = 4,
        .dspark_experts = 8,
    };

    const buildV2 = struct {
        fn build(
            alloc: std.mem.Allocator,
            bsha: [32]u8,
            has_extras_str: ?[]const u8,
            block_size_str: ?[]const u8,
            include_extras: bool,
            drop_one_extra: bool,
            bad_gate_dtype: bool,
        ) ![]u8 {
            const b_hex = std.fmt.bytesToHex(bsha, .lower);
            const ad_hex = "abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789";
            var hdr: std.ArrayList(u8) = .empty;
            defer hdr.deinit(alloc);
            try hdr.print(
                alloc,
                "{{\"__metadata__\":{{\"format\":\"{s}\",\"codec\":\"{s}\",\"quantizer\":\"{s}\",\"rate_n\":\"80\",\"n_mtp\":\"2\",\"base_dspark_sha256\":\"{s}\",\"adapter_sha256\":\"{s}\",\"has_markov\":\"false\",\"lora_scale\":\"1.0\",\"used_grams\":\"false\"",
                .{ folded_dspark_format, folded_codec, folded_quantizer, &b_hex, ad_hex },
            );
            if (has_extras_str) |es| try hdr.print(alloc, ",\"has_extras\":\"{s}\"", .{es});
            if (block_size_str) |bs| try hdr.print(alloc, ",\"block_size\":\"{s}\"", .{bs});
            try hdr.append(alloc, '}');

            var off: usize = 0;
            const mp_t: usize = 16 * 8 * 80 * 2;
            try hdr.print(alloc, ",\"mtp.0.main_proj.trellis\":{{\"dtype\":\"U16\",\"shape\":[16,8,80],\"data_offsets\":[{d},{d}]}}", .{ off, off + mp_t });
            off += mp_t;
            try hdr.print(alloc, ",\"mtp.0.main_proj.suh\":{{\"dtype\":\"F16\",\"shape\":[256],\"data_offsets\":[{d},{d}]}}", .{ off, off + 256 * 2 });
            off += 256 * 2;
            try hdr.print(alloc, ",\"mtp.0.main_proj.svh\":{{\"dtype\":\"F16\",\"shape\":[128],\"data_offsets\":[{d},{d}]}}", .{ off, off + 128 * 2 });
            off += 128 * 2;

            for (0..2) |si| {
                for (folded_matrix_tails, 0..) |tail, mi| {
                    const t_bytes: usize = 8 * 8 * 80 * 2;
                    const s_bytes: usize = 128 * 2;
                    if (mi == 3) {
                        try hdr.print(alloc, ",\"mtp.{d}.{s}.trellis\":{{\"dtype\":\"U16\",\"shape\":[1,8,8,80],\"data_offsets\":[{d},{d}]}}", .{ si, tail, off, off + t_bytes });
                        off += t_bytes;
                        try hdr.print(alloc, ",\"mtp.{d}.{s}.suh\":{{\"dtype\":\"F16\",\"shape\":[1,128],\"data_offsets\":[{d},{d}]}}", .{ si, tail, off, off + s_bytes });
                        off += s_bytes;
                        try hdr.print(alloc, ",\"mtp.{d}.{s}.svh\":{{\"dtype\":\"F16\",\"shape\":[1,128],\"data_offsets\":[{d},{d}]}}", .{ si, tail, off, off + s_bytes });
                        off += s_bytes;
                    } else {
                        try hdr.print(alloc, ",\"mtp.{d}.{s}.trellis\":{{\"dtype\":\"U16\",\"shape\":[8,8,80],\"data_offsets\":[{d},{d}]}}", .{ si, tail, off, off + t_bytes });
                        off += t_bytes;
                        try hdr.print(alloc, ",\"mtp.{d}.{s}.suh\":{{\"dtype\":\"F16\",\"shape\":[128],\"data_offsets\":[{d},{d}]}}", .{ si, tail, off, off + s_bytes });
                        off += s_bytes;
                        try hdr.print(alloc, ",\"mtp.{d}.{s}.svh\":{{\"dtype\":\"F16\",\"shape\":[128],\"data_offsets\":[{d},{d}]}}", .{ si, tail, off, off + s_bytes });
                        off += s_bytes;
                    }
                }
            }

            if (include_extras) {
                // 3 global extras: conf_proj [1, 144] F32, main_norm [128] BF16, norm [128] BF16
                try hdr.print(alloc, ",\"mtp.1.confidence_head.proj.weight\":{{\"dtype\":\"F32\",\"shape\":[1,144],\"data_offsets\":[{d},{d}]}}", .{ off, off + 144 * 4 });
                off += 144 * 4;
                try hdr.print(alloc, ",\"mtp.0.main_norm.weight\":{{\"dtype\":\"BF16\",\"shape\":[128],\"data_offsets\":[{d},{d}]}}", .{ off, off + 128 * 2 });
                off += 128 * 2;
                try hdr.print(alloc, ",\"mtp.1.norm.weight\":{{\"dtype\":\"BF16\",\"shape\":[128],\"data_offsets\":[{d},{d}]}}", .{ off, off + 128 * 2 });
                off += 128 * 2;

                // 13 per-stage extras (hc_mix = 24, hc_in = 512, heads = 4, head_dim = 32, experts = 8)
                for (0..2) |si| {
                    try hdr.print(alloc, ",\"mtp.{d}.attn_norm.weight\":{{\"dtype\":\"BF16\",\"shape\":[128],\"data_offsets\":[{d},{d}]}}", .{ si, off, off + 128 * 2 });
                    off += 128 * 2;
                    try hdr.print(alloc, ",\"mtp.{d}.ffn_norm.weight\":{{\"dtype\":\"BF16\",\"shape\":[128],\"data_offsets\":[{d},{d}]}}", .{ si, off, off + 128 * 2 });
                    off += 128 * 2;
                    try hdr.print(alloc, ",\"mtp.{d}.attn.q_norm.weight\":{{\"dtype\":\"BF16\",\"shape\":[128],\"data_offsets\":[{d},{d}]}}", .{ si, off, off + 128 * 2 });
                    off += 128 * 2;
                    try hdr.print(alloc, ",\"mtp.{d}.attn.kv_norm.weight\":{{\"dtype\":\"BF16\",\"shape\":[32],\"data_offsets\":[{d},{d}]}}", .{ si, off, off + 32 * 2 });
                    off += 32 * 2;
                    try hdr.print(alloc, ",\"mtp.{d}.attn.attn_sink\":{{\"dtype\":\"F32\",\"shape\":[1,4,1],\"data_offsets\":[{d},{d}]}}", .{ si, off, off + 4 * 4 });
                    off += 4 * 4;
                    const gw_dt: []const u8 = if (bad_gate_dtype and si == 0) "F32" else "BF16";
                    const gw_bytes: usize = if (bad_gate_dtype and si == 0) 8 * 128 * 4 else 8 * 128 * 2;
                    try hdr.print(alloc, ",\"mtp.{d}.ffn.gate.weight\":{{\"dtype\":\"{s}\",\"shape\":[8,128],\"data_offsets\":[{d},{d}]}}", .{ si, gw_dt, off, off + gw_bytes });
                    off += gw_bytes;
                    try hdr.print(alloc, ",\"mtp.{d}.ffn.gate.bias\":{{\"dtype\":\"F32\",\"shape\":[1,8],\"data_offsets\":[{d},{d}]}}", .{ si, off, off + 8 * 4 });
                    off += 8 * 4;
                    try hdr.print(alloc, ",\"mtp.{d}.hc_attn_fn\":{{\"dtype\":\"F32\",\"shape\":[24,512],\"data_offsets\":[{d},{d}]}}", .{ si, off, off + 24 * 512 * 4 });
                    off += 24 * 512 * 4;
                    try hdr.print(alloc, ",\"mtp.{d}.hc_attn_scale\":{{\"dtype\":\"F32\",\"shape\":[3],\"data_offsets\":[{d},{d}]}}", .{ si, off, off + 3 * 4 });
                    off += 3 * 4;
                    try hdr.print(alloc, ",\"mtp.{d}.hc_attn_base\":{{\"dtype\":\"F32\",\"shape\":[24],\"data_offsets\":[{d},{d}]}}", .{ si, off, off + 24 * 4 });
                    off += 24 * 4;
                    try hdr.print(alloc, ",\"mtp.{d}.hc_ffn_fn\":{{\"dtype\":\"F32\",\"shape\":[24,512],\"data_offsets\":[{d},{d}]}}", .{ si, off, off + 24 * 512 * 4 });
                    off += 24 * 512 * 4;
                    try hdr.print(alloc, ",\"mtp.{d}.hc_ffn_scale\":{{\"dtype\":\"F32\",\"shape\":[3],\"data_offsets\":[{d},{d}]}}", .{ si, off, off + 3 * 4 });
                    off += 3 * 4;
                    if (!(drop_one_extra and si == 1)) {
                        try hdr.print(alloc, ",\"mtp.{d}.hc_ffn_base\":{{\"dtype\":\"F32\",\"shape\":[24],\"data_offsets\":[{d},{d}]}}", .{ si, off, off + 24 * 4 });
                        off += 24 * 4;
                    }
                }
            }
            try hdr.append(alloc, '}');
            const out = try alloc.alloc(u8, 8 + hdr.items.len + off);
            std.mem.writeInt(u64, out[0..8], hdr.items.len, .little);
            @memcpy(out[8 .. 8 + hdr.items.len], hdr.items);
            @memset(out[8 + hdr.items.len ..], 0);
            return out;
        }
    }.build;

    // 1. v1 backwards compatibility: absent has_extras & block_size load cleanly as false / 0.
    const v1 = try buildV2(a, sha_base, null, null, false, false, false);
    defer a.free(v1);
    try tmp.dir.writeFile(io, .{ .sub_path = "loop/" ++ folded_dspark_filename, .data = v1 });
    var d_v1: u64 = 0;
    switch (verifyFoldedDspark(a, io, loop_dir, pack_dir, dgeom)) {
        .verified => |dm| {
            try testing.expect(!dm.has_extras);
            try testing.expectEqual(@as(u32, 0), dm.block_size);
            d_v1 = dm.digest();
        },
        else => return error.TestUnexpectedResult,
    }
    const p_v1 = probeFoldedDspark(a, io, loop_dir, pack_dir, dgeom) orelse return error.TestUnexpectedResult;
    try testing.expect(!p_v1.has_extras);
    try testing.expectEqual(@as(u32, 0), p_v1.block_size);

    // 2. v2 with has_extras="1" and block_size="12" vs block_size="15": verified, probed, and distinct digests.
    const v2_b12 = try buildV2(a, sha_base, "1", "12", true, false, false);
    defer a.free(v2_b12);
    try tmp.dir.writeFile(io, .{ .sub_path = "loop/" ++ folded_dspark_filename, .data = v2_b12 });
    var d_v2_12: u64 = 0;
    switch (verifyFoldedDspark(a, io, loop_dir, pack_dir, dgeom)) {
        .verified => |dm| {
            try testing.expect(dm.has_extras);
            try testing.expectEqual(@as(u32, 12), dm.block_size);
            d_v2_12 = dm.digest();
        },
        else => return error.TestUnexpectedResult,
    }
    const p_v2_12 = probeFoldedDspark(a, io, loop_dir, pack_dir, dgeom) orelse return error.TestUnexpectedResult;
    try testing.expect(p_v2_12.has_extras);
    try testing.expectEqual(@as(u32, 12), p_v2_12.block_size);

    const v2_b15 = try buildV2(a, sha_base, "true", "15", true, false, false);
    defer a.free(v2_b15);
    try tmp.dir.writeFile(io, .{ .sub_path = "loop/" ++ folded_dspark_filename, .data = v2_b15 });
    var d_v2_15: u64 = 0;
    switch (verifyFoldedDspark(a, io, loop_dir, pack_dir, dgeom)) {
        .verified => |dm| {
            try testing.expect(dm.has_extras);
            try testing.expectEqual(@as(u32, 15), dm.block_size);
            d_v2_15 = dm.digest();
        },
        else => return error.TestUnexpectedResult,
    }
    try testing.expect(d_v1 != d_v2_12);
    try testing.expect(d_v2_12 != d_v2_15);
    try testing.expect(d_v1 != d_v2_15);

    // 3. Reject invalid v2 cases: block_size > 15 (16, 17), bad has_extras, missing extra tensor, wrong gate_w dtype.
    const bads = [_][]u8{
        try buildV2(a, sha_base, "true", "16", true, false, false),
        try buildV2(a, sha_base, "true", "17", true, false, false),
        try buildV2(a, sha_base, "yes", "12", true, false, false),
        try buildV2(a, sha_base, "true", "bad", true, false, false),
        try buildV2(a, sha_base, "true", "12", true, true, false),
        try buildV2(a, sha_base, "true", "12", true, false, true),
        try buildV2(a, sha_base, "true", "12", false, false, false),
    };
    defer for (bads) |bc| a.free(bc);
    for (bads) |bc| {
        try tmp.dir.writeFile(io, .{ .sub_path = "loop/" ++ folded_dspark_filename, .data = bc });
        try testing.expect(verifyFoldedDspark(a, io, loop_dir, pack_dir, dgeom) == .mismatch);
        try testing.expect(probeFoldedDspark(a, io, loop_dir, pack_dir, dgeom) == null);
    }
}

test "dsv41 loop: 1017 official adapter guard matches 1214 constant, refuses non-1017 checkpoints, and preserves synthetic fixtures" {
    const a = testing.allocator;
    const io = testing.io;
    const cfg = @import("dsv41_config.zig");

    // 1. Keep dsv41_loop's pure-host 1214 hex digest locked to dsv41_config.NonBosMask.
    const cfg_hex = std.fmt.bytesToHex(cfg.NonBosMask.dsv41_1214_hc_attn_fn_sha256, .lower);
    try testing.expectEqualStrings(&cfg_hex, &dsv41_1214_hc_attn_fn_sha256_hex);

    const makeShard = struct {
        fn build(alloc: std.mem.Allocator, payload: []const u8) ![]u8 {
            var hdr_buf: [128]u8 = undefined;
            const hdr = try std.fmt.bufPrint(&hdr_buf, "{{\"layers.0.hc_attn_fn\":{{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[0,{d}]}}}}", .{payload.len});
            const out = try alloc.alloc(u8, 8 + hdr.len + payload.len);
            std.mem.writeInt(u64, out[0..8], hdr.len, .little);
            @memcpy(out[8 .. 8 + hdr.len], hdr);
            @memcpy(out[8 + hdr.len ..], payload);
            return out;
        }
    }.build;

    const p_good = "checkpoint-1017-bytes";
    const p_bad = "checkpoint-1214-bytes";
    var d_good: [32]u8 = undefined;
    var d_bad: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(p_good, &d_good, .{});
    std.crypto.hash.sha2.Sha256.hash(p_bad, &d_bad, .{});
    const hex_good = std.fmt.bytesToHex(d_good, .lower);
    const hex_bad = std.fmt.bytesToHex(d_bad, .lower);

    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "model/loop");
    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = root_buf[0..try tmp.dir.realPath(io, &root_buf)];
    const model_dir = try std.fmt.allocPrint(a, "{s}/model", .{root});
    defer a.free(model_dir);
    const loop_dir = try std.fmt.allocPrint(a, "{s}/model/loop", .{root});
    defer a.free(loop_dir);

    // 2. Real catalog entry rejects synthetic non-1017 shard at load-guard time when loop dir
    //    matches by entry_sha256, by .sushi-loop-meta.json repo, or by manifest fingerprint.
    const bad_shard = try makeShard(a, p_bad);
    defer a.free(bad_shard);
    try tmp.dir.writeFile(io, .{ .sub_path = "model/model-trunk-00.safetensors", .data = bad_shard });

    // (a) Matched by official 1017 entry_sha256.
    try tmp.dir.writeFile(io, .{
        .sub_path = "model/loop/loop.json",
        .data = "{\"format\":\"sushi-dsv41-loop-v1\",\"entry_sha256\":\"" ++ official_1017_entry_sha256 ++ "\"}",
    });
    try testing.expect(isIncompatible1017AdapterForModel(a, io, model_dir, loop_dir));

    // (b) Matched by .sushi-loop-meta.json repo.
    try tmp.dir.writeFile(io, .{
        .sub_path = "model/loop/loop.json",
        .data = "{\"format\":\"sushi-dsv41-loop-v1\",\"entry_sha256\":\"0000000000000000000000000000000000000000000000000000000000000000\"}",
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "model/loop/" ++ loop_spec.meta_filename,
        .data = "{\"repo\":\"" ++ official_1017_repo ++ "\"}",
    });
    try testing.expect(isIncompatible1017AdapterForModel(a, io, model_dir, loop_dir));

    // (c) Custom non-official adapter is NOT rejected.
    try tmp.dir.deleteFile(io, "model/loop/" ++ loop_spec.meta_filename);
    try testing.expect(!isIncompatible1017AdapterForModel(a, io, model_dir, loop_dir));

    // (d) Synthetic tiny fixture without model-trunk-00.safetensors is NOT rejected by either guard.
    try tmp.dir.writeFile(io, .{
        .sub_path = "model/loop/loop.json",
        .data = "{\"format\":\"sushi-dsv41-loop-v1\",\"entry_sha256\":\"" ++ official_1017_entry_sha256 ++ "\"}",
    });
    try tmp.dir.deleteFile(io, "model/model-trunk-00.safetensors");
    try testing.expect(!isIncompatible1017AdapterForModel(a, io, model_dir, loop_dir));
    try testing.expect(hasBakedAdapter(io, model_dir));
    try testing.expect(@import("../loop_catalog.zig").hasBakedAdapter(io, model_dir));

    // 3. Synthetic catalog entry proves both require_known_incompatible=true (hasBakedAdapter)
    //    and require_known_incompatible=false (load guard) distinguish good (1017) vs bad (1214).
    const bad_list = [_][64]u8{hex_bad};
    const synth_entry: loop_spec.CatalogEntry = .{
        .model_types = &.{"deepseek_v41"},
        .num_hidden_layers = 40,
        .hidden_size = 5120,
        .repo = official_1017_repo,
        .approx_bytes = 1,
        .format = .split_bundle,
        .manifest_format = format,
        .manifest_remote_path = "loop.json",
        .version = "test",
        .fingerprint = catalog_entries[0].fingerprint,
        .files = &dsv41_loop_files,
        .manifest_entry_sha256s = &dsv41_1017_entry_sha256s,
        .weight_probe = .{
            .tensor_name = "layers.0.hc_attn_fn",
            .fast_shard = "model-trunk-00.safetensors",
            .head_bytes = 4096,
            .sha256 = hex_good,
            .incompatible_sha256s = &bad_list,
        },
    };
    const good_shard = try makeShard(a, p_good);
    defer a.free(good_shard);
    try tmp.dir.writeFile(io, .{ .sub_path = "model/model-trunk-00.safetensors", .data = good_shard });
    try testing.expect(!loop_spec.isOfficialAdapterIncompatibleWithModel(a, io, model_dir, loop_dir, &synth_entry, true));
    try testing.expect(!loop_spec.isOfficialAdapterIncompatibleWithModel(a, io, model_dir, loop_dir, &synth_entry, false));

    try tmp.dir.writeFile(io, .{ .sub_path = "model/model-trunk-00.safetensors", .data = bad_shard });
    try testing.expect(loop_spec.isOfficialAdapterIncompatibleWithModel(a, io, model_dir, loop_dir, &synth_entry, true));
    try testing.expect(loop_spec.isOfficialAdapterIncompatibleWithModel(a, io, model_dir, loop_dir, &synth_entry, false));
}

test "dsv41 loop: kv_mode and route_reuse env parsing, precedence, extraLayers, digest uniqueness, and refusal" {
    const mt: Meta = .{
        .core_start = 4,
        .core_end = 12,
        .passes = 3,
        .entry_rank = 16,
        .dim = 64,
        .hc = 4,
        .lora_scale = 1.0,
        .round = .trainer,
        .control = false,
        .entry_sha256 = @splat(0),
        .has_core = true,
        .has_coda = true,
    };
    try testing.expectEqual(@as(usize, 16), extraLayersWithMode(mt, 3, .rings));
    try testing.expectEqual(@as(usize, 0), extraLayersWithMode(mt, 3, .last));
    try testing.expectEqual(@as(usize, 0), extraLayersWithMode(mt, 1, .rings));

    // All 6 (kv_mode x route_reuse) combinations produce strictly distinct digests; (rings, off) is unchanged.
    const base_d: u64 = 0x1234_5678_9abc_def0;
    try testing.expectEqual(base_d, mixAbDigest(base_d, .rings, .off));
    var seen: [6]u64 = undefined;
    var k: usize = 0;
    for ([_]LoopKvMode{ .rings, .last }) |km| {
        for ([_]LoopRouteReuse{ .off, .full, .indices }) |rr| {
            const d = mixAbDigest(base_d, km, rr);
            try testing.expect(d != 0);
            for (seen[0..k]) |prev| try testing.expect(prev != d);
            seen[k] = d;
            k += 1;
        }
    }

    // Env parsers.
    try testing.expectEqual(KvModeEnvParse{ .mode = .last }, parseKvModeEnv(" last "));
    try testing.expectEqual(KvModeEnvParse{ .mode = .last }, parseKvModeEnv("1"));
    try testing.expectEqual(KvModeEnvParse{ .mode = .rings }, parseKvModeEnv("rings"));
    try testing.expectEqual(KvModeEnvParse{ .mode = .rings }, parseKvModeEnv("0"));
    try testing.expectEqual(KvModeEnvParse.invalid, parseKvModeEnv("bogus"));

    try testing.expectEqual(RouteReuseEnvParse{ .mode = .full }, parseRouteReuseEnv("1"));
    try testing.expectEqual(RouteReuseEnvParse{ .mode = .full }, parseRouteReuseEnv("TRUE"));
    try testing.expectEqual(RouteReuseEnvParse{ .mode = .full }, parseRouteReuseEnv("full"));
    try testing.expectEqual(RouteReuseEnvParse{ .mode = .indices }, parseRouteReuseEnv("indices"));
    try testing.expectEqual(RouteReuseEnvParse{ .mode = .off }, parseRouteReuseEnv("0"));
    try testing.expectEqual(RouteReuseEnvParse{ .mode = .off }, parseRouteReuseEnv("false"));
    try testing.expectEqual(RouteReuseEnvParse{ .mode = .off }, parseRouteReuseEnv("off"));
    try testing.expectEqual(RouteReuseEnvParse.invalid, parseRouteReuseEnv("maybe"));

    // Precedence: CLI > env > model-settings > default.
    const r_cli = resolveKvModeDetailed(.{ .kv_mode = .rings, .kv_mode_given = true }, "last");
    try testing.expectEqual(LoopKvMode.rings, r_cli.mode);
    try testing.expectEqual(EnvSource.cli, r_cli.source);
    const r_env = resolveKvModeDetailed(.{ .kv_mode = .rings }, "last");
    try testing.expectEqual(LoopKvMode.last, r_env.mode);
    try testing.expectEqual(EnvSource.env, r_env.source);
    const r_set = resolveKvModeDetailed(.{ .kv_mode = .last }, null);
    try testing.expectEqual(LoopKvMode.last, r_set.mode);
    try testing.expectEqual(EnvSource.setting, r_set.source);
    const r_bad = resolveKvModeDetailed(.{ .kv_mode = .last }, "nope");
    try testing.expectEqual(LoopKvMode.rings, r_bad.mode);
    try testing.expectEqual(EnvSource.env_invalid, r_bad.source);

    const rr_cli = resolveRouteReuseDetailed(.{ .route_reuse = .indices, .route_reuse_given = true }, "full");
    try testing.expectEqual(LoopRouteReuse.indices, rr_cli.mode);
    try testing.expectEqual(EnvSource.cli, rr_cli.source);
    const rr_env = resolveRouteReuseDetailed(.{ .route_reuse = .off }, "1");
    try testing.expectEqual(LoopRouteReuse.full, rr_env.mode);
    try testing.expectEqual(EnvSource.env, rr_env.source);
    const rr_set = resolveRouteReuseDetailed(.{ .route_reuse = .indices }, null);
    try testing.expectEqual(LoopRouteReuse.indices, rr_set.mode);
    try testing.expectEqual(EnvSource.setting, rr_set.source);

    // Refusals.
    try testing.expectEqualStrings("--loop-kv cannot be combined with --no-loop", refusal(.{ .no_loop = true, .kv_mode = .last }, null, 40).?);
    try testing.expectEqualStrings("--loop-route-reuse cannot be combined with --no-loop", refusal(.{ .no_loop = true, .route_reuse = .full }, null, 40).?);
    try testing.expectEqualStrings("--loop-kv needs --loop", refusal(.{ .kv_mode = .last }, null, 40).?);
    try testing.expectEqualStrings("--loop-route-reuse needs --loop", refusal(.{ .route_reuse = .indices }, null, 40).?);
    try testing.expect(refusal(.{ .enabled = true, .kv_mode = .last, .kv_mode_given = true, .route_reuse = .full, .route_reuse_given = true }, mt, 40) == null);
}
