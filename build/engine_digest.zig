//! Deterministic fail-closed build-time source digests for Cooler pipeline manifests & plan envelopes.
//!
//! Replaces host-binary Mach-O `LC_UUID` in `pipeline_manifest.addBuild()` so rebuilding `sushi` after
//! editing non-engine surfaces (WebUI, MCP, HTTP/SSE/API routes, CLI, chat/templates/tokenizer, metrics,
//! tests, or another model arch) preserves `.same` manifest hits (`0` warm forwards, `0` dry plan probes),
//! while ANY edit to shared engine/kernel/billing/arena code or the target arch invalidates the digest.
//!
//! Host-sized plans also get a digest omitting only shader source from these inputs.
//! Fail-closed invariant:
//! - Every `.zig`, `.metal`, `.h`, `.c`, and `.json` file under `src/` is hashed BY DEFAULT unless it is a test/fixture
//!   file or matches the explicitly audited non-engine allowlist below.
//! - Any future engine file added under `src/` is automatically included without touching this file.
//! - Arch folders (`src/<arch>/` containing `arch.zig`, plus `src/kernels/<arch>/`) are discovered dynamically
//!   and hashed per-arch on top of `common`, so editing `src/qwen4/` never invalidates `dsv41`.
const std = @import("std");
const deps = @import("deps_check.zig");
const units_manifest = @import("units.zig");

const Sha256 = std.crypto.hash.sha2.Sha256;

const tree_domain = "sushi-engine-tree-v1\x00";
const common_domain = "sushi-engine-common-v1\x00";
const arch_domain = "sushi-engine-arch-v1\x00";
const all_domain = "sushi-engine-all-v1\x00";

/// Explicitly audited non-engine directories directly under `src/` that cannot affect Metal kernel
/// dispatch, function-constant specialization, or D97 static-bill arena planning.
pub const excluded_top_dirs = [_][]const u8{
    "assets",
    "bento",
    "trellis_ubench",
    "fixtures",
    "litegpu",
    "mcp",
    "prefix",
    "sushibar",
    "template",
    "text",
    "tool_calls",
    "webp",
    "webui",
};

/// Explicitly audited non-engine top-level files directly under `src/` that cannot affect Metal kernel
/// dispatch, function-constant specialization, or D97 static-bill arena planning.
/// Note: `setting_source.zig`, `model_settings.zig`, `settings_schema.zig`, `settings_resolve.zig`,
/// `runtime_state.zig`, `status.zig`, `ablation.zig`, `arm_trial.zig`, `expert_usage.zig`,
/// `round_meter.zig`, `imatrix.zig`, `kv_disk_*`, and `prefix_cache_*` are deliberately KEPT IN THE
/// DIGEST (fail-closed); HTTP/MCP/scheduler-only `server_state.zig` is excluded.
pub const excluded_top_files = [_][]const u8{
    // HTTP / SSE / WS / OpenAI / Anthropic / Gemini / WebUI routes & request parsing
    "anthropic.zig",
    "chat.zig",
    "chat_completions.zig",
    "completions.zig",
    "gemini.zig",
    "gemini_api.zig",
    "http.zig",
    "http_client_bridge.zig",
    "http_conn.zig",
    "http_head.zig",
    "http_routes.zig",
    "host_http_call.zig",
    "host_http_unit.zig",
    "host_net_tls_backend.zig",
    "host_net_tls_exports.zig",
    "host_net_tls_unit.zig",
    "mcp_backend.zig",
    "mcp_call.zig",
    "mcp_exports.zig",
    "mcp_types.zig",
    "mcp_unit.zig",
    "models_api.zig",
    "reply.zig",
    "reply_pump.zig",
    "reply_stream.zig",
    "reply_tags.zig",
    "request_fields.zig",
    "request_ingress.zig",
    "request_log.zig",
    "request_model.zig",
    "request_parse.zig",
    "request_policy.zig",
    "responses.zig",
    "responses_api.zig",
    "server.zig",
    "server_admin_handlers.zig",
    "server_api_admin_backend.zig",
    "server_api_admin_call.zig",
    "server_api_admin_exports.zig",
    "server_api_admin_unit.zig",
    "server_api_infer_backend.zig",
    "server_api_infer_call.zig",
    "server_api_infer_exports.zig",
    "server_api_infer_unit.zig",
    "server_api_types.zig",
    "server_state.zig",
    "settings_api.zig",
    "stream_pump.zig",
    "webui.zig",
    "ws.zig",
    // CLI / Help / Launch / Downloads / Updates / REPL / Tools / Sushibar / Bento / Version
    "bento_abi.zig",
    "bento_host.zig",
    "bento_link_host.zig",
    "bento_main.zig",
    "bento_unit_host_cli.zig",
    "bento_unit_host_core.zig",
    "bento_unit_host_dsv41.zig",
    "bento_unit_host_hy4.zig",
    "bento_unit_host_mistral5.zig",
    "bento_unit_host_qwen4.zig",
    "bento_unit_host_tune.zig",
    "cli.zig",
    "cli_dispatch.zig",
    "cli_error.zig",
    "cli_flags.zig",
    "cli_offline.zig",
    "cli_ops_backend.zig",
    "cli_ops_call.zig",
    "cli_ops_exports.zig",
    "cli_ops_types.zig",
    "cli_parse.zig",
    "cli_serve.zig",
    "default_port.zig",
    "download_progress.zig",
    "downloads.zig",
    "help.zig",
    "hf_pull.zig",
    "host_cli_ops_unit.zig",
    "hy4flash_aux_unit.zig",
    "launch.zig",
    "loop_catalog.zig",
    "loop_download.zig",
    "opencode_persist.zig",
    "pack_update.zig",
    "pack_update_types.zig",
    "repl_input.zig",
    "repl_tools.zig",
    "sleep_inhibit.zig",
    "sushibar_main.zig",
    "tool_root.zig",
    "update.zig",
    "version.zig",
    "web_fetch_types.zig",
    "web_tools.zig",
    "workspace_fs.zig",
    "zcode_launch.zig",
    // Metrics / Telemetry / Logging
    "cache_stats.zig",
    "disk_write_stats.zig",
    "energy.zig",
    "expert_stats.zig",
    "gpu_clock.zig",
    "gpu_clock_live.zig",
    "load_clock.zig",
    "log.zig",
    "metrics.zig",
    "metrics_history.zig",
    "spec_stats.zig",
    // Chat / Tool parsing / Reasoning / Stop / Effort
    "effort.zig",
    "reasoning_protocol.zig",
    "stop_sequences.zig",
    "text_chat.zig",
    "text_chat_abi.zig",
    "text_chat_backend.zig",
    "text_chat_call.zig",
    "text_chat_exports.zig",
    "text_chat_unit.zig",
    "think_tags.zig",
    "tool_calls.zig",
    "tool_progress.zig",
    "tool_reading.zig",
    "tool_schema.zig",
    "tool_syntax.zig",
    // Offline bench / ubench / KLD / repack (never executed in serving warm or plan paths)
    "bench.zig",
    "bench_box.zig",
    "kld.zig",
    "kld_calib.zig",
    "kld_capture_util.zig",
    "kld_fixture.zig",
    "kld_layer_major.zig",
    "repack.zig",
    "repack_stamp.zig",
    "litegpu_main.zig",
    "ubench_main.zig",
    "ubench_report.zig",
    "ubench_shared.zig",
};

/// Explicitly audited offline-only files under `src/<arch>/` that are never executed in
/// serving warm or plan paths (single source of truth in `build/units.zig`).
pub const excluded_rel_files = units_manifest.arch_excluded_rel_files;

comptime {
    @setEvalBranchQuota(20000);
    // Lockstep check: every non-engine unit root and `bento_unit_host_*.zig` declared in
    // `build/units.zig` must stay in `excluded_top_files` so adding a unit never breaks digest isolation.
    for (units_manifest.units) |u| {
        if (u.digest_excluded_root) {
            const rel = u.root["src/".len..];
            if (!isExcludedTopFile(rel)) {
                @compileError("build/engine_digest.zig: digest-excluded unit root missing from excluded_top_files: " ++ rel);
            }
        }
        if (u.bento_host) |bh| {
            const rel = bh["src/".len..];
            if (!isExcludedTopFile(rel)) {
                @compileError("build/engine_digest.zig: bento_host missing from excluded_top_files: " ++ rel);
            }
        }
    }
}

pub const BuildKnobs = struct {
    host_tier: bool = false,
    include_test_kernels: bool = false,
};

pub const ArchHash = struct {
    name: []const u8,
    hash: [Sha256.digest_length]u8,
    plan: [Sha256.digest_length]u8,
};

pub const TreeHashes = struct {
    common: [Sha256.digest_length]u8,
    plan_common: [Sha256.digest_length]u8,
    arches: []ArchHash,
    watched_dirs: [][]const u8,
    watched_files: [][]const u8,

    pub fn deinit(self: *TreeHashes, allocator: std.mem.Allocator) void {
        for (self.arches) |entry| allocator.free(entry.name);
        allocator.free(self.arches);
        for (self.watched_dirs) |d| allocator.free(d);
        allocator.free(self.watched_dirs);
        for (self.watched_files) |f| allocator.free(f);
        allocator.free(self.watched_files);
        self.* = undefined;
    }
};

pub const ResolvedDigests = struct {
    common: [Sha256.digest_length * 2]u8,
    all: [Sha256.digest_length * 2]u8,
    arch_names: [][]const u8,
    arch_digests: [][Sha256.digest_length * 2]u8,

    pub fn deinit(self: *ResolvedDigests, allocator: std.mem.Allocator) void {
        for (self.arch_names) |n| allocator.free(n);
        allocator.free(self.arch_names);
        allocator.free(self.arch_digests);
        self.* = undefined;
    }

    pub fn forArch(self: *const ResolvedDigests, arch_name: ?[]const u8) []const u8 {
        const name = arch_name orelse return &self.all;
        for (self.arch_names, self.arch_digests) |n, *d| {
            if (std.mem.eql(u8, n, name)) return d;
        }
        return &self.all;
    }
};

/// Scans and hashes `src/` once at configure time and registers build-system directory & file
/// dependencies for every non-excluded directory and hashed source file.
pub fn scan(b: *std.Build) TreeHashes {
    const tree = computeTree(b.graph.io, b.allocator, deps.buildRootHandle(b)) catch |err| {
        std.debug.panic("[engine-digest] failed to hash src/: {t}", .{err});
    };
    for (tree.watched_dirs) |dir_rel| {
        b.dependOnDirectoryContents(b.path(dir_rel));
    }
    for (tree.watched_files) |file_rel| {
        b.dependOnFileContents(b.path(file_rel));
    }
    return tree;
}

/// Exposes the deterministic common, fallback (`all`), and per-arch digests as a dedicated
/// `b.addOptions()` module (`engine_digest`).
pub fn addOptionsModule(
    b: *std.Build,
    tree: *const TreeHashes,
    knobs: BuildKnobs,
    strip: bool,
) *std.Build.Module {
    return addOptionsModuleForArches(b, tree, knobs, strip, null);
}

/// Like `addOptionsModule`, but restricts `arch_names`, `arch_digests`, `plan_digests`, and
/// the fallback `all` hash to `selected_arches` (when non-null). Individual arch and plan
/// digests stay bit-for-bit identical to the full build so shared pipeline manifests match,
/// while binaries that only link a subset of arches (e.g. `bento`) stay cache-warm when an
/// unlinked arch changes.
pub fn addOptionsModuleForArches(
    b: *std.Build,
    tree: *const TreeHashes,
    knobs: BuildKnobs,
    strip: bool,
    selected_arches: ?[]const []const u8,
) *std.Build.Module {
    const resolved = resolveForArches(b.allocator, tree, knobs, selected_arches) catch @panic("OOM");
    const opts = b.addOptions();
    opts.addOption([]const u8, "common", b.dupe(&resolved.common));
    opts.addOption([]const u8, "all", b.dupe(&resolved.all));

    const names = b.allocator.alloc([]const u8, resolved.arch_names.len) catch @panic("OOM");
    const digests = b.allocator.alloc([]const u8, resolved.arch_digests.len) catch @panic("OOM");
    const plans = b.allocator.alloc([]const u8, resolved.arch_names.len) catch @panic("OOM");
    var out_i: usize = 0;
    for (tree.arches, 0..) |entry, tree_i| {
        if (!archSelected(entry.name, selected_arches)) continue;
        names[out_i] = b.dupe(resolved.arch_names[out_i]);
        digests[out_i] = b.dupe(&resolved.arch_digests[out_i]);
        plans[out_i] = b.dupe(&planDigest(tree, knobs, tree_i));
        out_i += 1;
    }
    std.debug.assert(out_i == resolved.arch_names.len);
    opts.addOption([]const []const u8, "arch_names", names);
    opts.addOption([]const []const u8, "arch_digests", digests);
    opts.addOption([]const []const u8, "plan_digests", plans);

    const mod = opts.createModule();
    mod.strip = strip;
    return mod;
}

/// Computes deterministic raw SHA-256 tree hashes over `root_dir/src`:
/// - `common`: all included non-arch files
/// - `arches[i]`: all included files under `src/<arch>/` and `src/kernels/<arch>/`
pub fn computeTree(io: std.Io, allocator: std.mem.Allocator, root_dir: std.Io.Dir) !TreeHashes {
    var src_dir = try root_dir.openDir(io, "src", .{ .iterate = true });
    defer src_dir.close(io);

    // 1. Discover arch directories dynamically: any direct child `src/<name>` containing `arch.zig`.
    var arch_names: std.ArrayList([]const u8) = .empty;
    defer {
        for (arch_names.items) |n| allocator.free(n);
        arch_names.deinit(allocator);
    }
    {
        var it = src_dir.iterate();
        while (try it.next(io)) |entry| {
            if (entry.name.len == 0 or entry.name[0] == '.') continue;
            if (entry.kind != .directory and entry.kind != .sym_link) continue;
            if (isExcludedTopDir(entry.name)) continue;
            const probe = try std.fmt.allocPrint(allocator, "{s}/arch.zig", .{entry.name});
            defer allocator.free(probe);
            src_dir.access(io, probe, .{}) catch |e| switch (e) {
                error.FileNotFound => continue,
                else => return e,
            };
            const name_copy = try allocator.dupe(u8, entry.name);
            errdefer allocator.free(name_copy);
            try arch_names.append(allocator, name_copy);
        }
    }
    sortStrings(arch_names.items);

    // 2. Recursively collect all included source files and watched directories.
    var watched_dirs: std.ArrayList([]const u8) = .empty;
    errdefer {
        for (watched_dirs.items) |d| allocator.free(d);
        watched_dirs.deinit(allocator);
    }
    var watched_files: std.ArrayList([]const u8) = .empty;
    errdefer {
        for (watched_files.items) |f| allocator.free(f);
        watched_files.deinit(allocator);
    }
    var common_files: std.ArrayList([]const u8) = .empty;
    defer {
        for (common_files.items) |f| allocator.free(f);
        common_files.deinit(allocator);
    }
    const arch_file_lists = try allocator.alloc(std.ArrayList([]const u8), arch_names.items.len);
    for (arch_file_lists) |*l| l.* = .empty;
    defer {
        for (arch_file_lists) |*l| {
            for (l.items) |f| allocator.free(f);
            l.deinit(allocator);
        }
        allocator.free(arch_file_lists);
    }

    {
        const root_dir_label = try allocator.dupe(u8, "src");
        errdefer allocator.free(root_dir_label);
        try watched_dirs.append(allocator, root_dir_label);
    }
    try walkSrc(
        io,
        allocator,
        src_dir,
        "",
        arch_names.items,
        &watched_dirs,
        &common_files,
        arch_file_lists,
    );

    sortStrings(watched_dirs.items);
    sortStrings(common_files.items);
    for (arch_file_lists) |*l| sortStrings(l.items);

    // Collect every hashed file (relative to repo root: "src/<rel>") in sorted order for build cache deps.
    for (common_files.items) |rel| {
        const full = try std.fmt.allocPrint(allocator, "src/{s}", .{rel});
        errdefer allocator.free(full);
        try watched_files.append(allocator, full);
    }
    for (arch_file_lists) |l| {
        for (l.items) |rel| {
            const full = try std.fmt.allocPrint(allocator, "src/{s}", .{rel});
            errdefer allocator.free(full);
            try watched_files.append(allocator, full);
        }
    }
    sortStrings(watched_files.items);

    // 3. Hash common files and each arch's files using a single reusable read buffer.
    var read_buf: std.ArrayList(u8) = .empty;
    defer read_buf.deinit(allocator);

    var plan_common: [Sha256.digest_length]u8 = undefined;
    const common_hash = try hashFileList(io, allocator, src_dir, common_files.items, &read_buf, &plan_common);
    var arches = try allocator.alloc(ArchHash, arch_names.items.len);
    var arches_init: usize = 0;
    errdefer {
        for (arches[0..arches_init]) |entry| allocator.free(entry.name);
        allocator.free(arches);
    }
    for (arch_names.items, arch_file_lists, 0..) |name, l, i| {
        const duped = try allocator.dupe(u8, name);
        errdefer allocator.free(duped);
        var plan: [Sha256.digest_length]u8 = undefined;
        const h = try hashFileList(io, allocator, src_dir, l.items, &read_buf, &plan);
        arches[i] = .{ .name = duped, .hash = h, .plan = plan };
        arches_init += 1;
    }

    const owned_dirs = try watched_dirs.toOwnedSlice(allocator);
    errdefer {
        for (owned_dirs) |d| allocator.free(d);
        allocator.free(owned_dirs);
    }
    const owned_files = try watched_files.toOwnedSlice(allocator);
    return .{
        .common = common_hash,
        .plan_common = plan_common,
        .arches = arches,
        .watched_dirs = owned_dirs,
        .watched_files = owned_files,
    };
}

/// Combines raw tree hashes with build knobs into final hex digests (`common`, per-arch, and `all`).
pub fn resolve(
    allocator: std.mem.Allocator,
    tree: *const TreeHashes,
    knobs: BuildKnobs,
) !ResolvedDigests {
    return resolveForArches(allocator, tree, knobs, null);
}

/// Like `resolve`, but includes only arches in `selected_arches` (when non-null).
/// `common` and each included arch's digest are identical to `resolve`.
pub fn resolveForArches(
    allocator: std.mem.Allocator,
    tree: *const TreeHashes,
    knobs: BuildKnobs,
    selected_arches: ?[]const []const u8,
) !ResolvedDigests {
    var common_raw: [Sha256.digest_length]u8 = undefined;
    {
        var h = Sha256.init(.{});
        h.update(common_domain);
        updateKnobs(&h, knobs);
        h.update(&tree.common);
        h.final(&common_raw);
    }

    var count: usize = 0;
    for (tree.arches) |entry| {
        if (archSelected(entry.name, selected_arches)) count += 1;
    }

    var arch_names = try allocator.alloc([]const u8, count);
    var names_init: usize = 0;
    errdefer {
        for (arch_names[0..names_init]) |n| allocator.free(n);
        allocator.free(arch_names);
    }
    const arch_digests = try allocator.alloc([Sha256.digest_length * 2]u8, count);
    errdefer allocator.free(arch_digests);

    var all_h = Sha256.init(.{});
    all_h.update(all_domain);
    all_h.update(&common_raw);

    var out_i: usize = 0;
    for (tree.arches) |entry| {
        if (!archSelected(entry.name, selected_arches)) continue;
        arch_names[out_i] = try allocator.dupe(u8, entry.name);
        names_init += 1;

        var ah = Sha256.init(.{});
        ah.update(arch_domain);
        ah.update(entry.name);
        ah.update("\x00");
        ah.update(&common_raw);
        ah.update(&entry.hash);
        var arch_raw: [Sha256.digest_length]u8 = undefined;
        ah.final(&arch_raw);

        arch_digests[out_i] = std.fmt.bytesToHex(arch_raw, .lower);
        out_i += 1;

        all_h.update(entry.name);
        all_h.update("\x00");
        all_h.update(&arch_raw);
    }

    var all_raw: [Sha256.digest_length]u8 = undefined;
    all_h.final(&all_raw);

    return .{
        .common = std.fmt.bytesToHex(common_raw, .lower),
        .all = std.fmt.bytesToHex(all_raw, .lower),
        .arch_names = arch_names,
        .arch_digests = arch_digests,
    };
}

fn archSelected(name: []const u8, selected_arches: ?[]const []const u8) bool {
    const filter = selected_arches orelse return true;
    for (filter) |want| {
        if (std.mem.eql(u8, name, want)) return true;
    }
    return false;
}

fn updateKnobs(h: *Sha256, knobs: BuildKnobs) void {
    const flags = [2]u8{ @intFromBool(knobs.host_tier), @intFromBool(knobs.include_test_kernels) };
    h.update(&flags);
}

fn walkSrc(
    io: std.Io,
    allocator: std.mem.Allocator,
    dir: std.Io.Dir,
    rel_prefix: []const u8,
    arch_names: []const []const u8,
    watched_dirs: *std.ArrayList([]const u8),
    common_files: *std.ArrayList([]const u8),
    arch_file_lists: []std.ArrayList([]const u8),
) !void {
    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        if (entry.name.len == 0 or entry.name[0] == '.') continue;
        const is_top = rel_prefix.len == 0;
        const rel = if (is_top)
            try allocator.dupe(u8, entry.name)
        else
            try std.fmt.allocPrint(allocator, "{s}/{s}", .{ rel_prefix, entry.name });
        errdefer allocator.free(rel);

        // Resolve symlinks via `statFile` so symlinked directories (e.g. an arch folder) are walked
        // recursively and broken symlinks fail closed instead of silently hashing zero files.
        const kind: std.Io.File.Kind = switch (entry.kind) {
            .sym_link => (try dir.statFile(io, entry.name, .{})).kind,
            else => entry.kind,
        };
        switch (kind) {
            .directory => {
                if (isExcludedDir(entry.name, is_top)) {
                    allocator.free(rel);
                    continue;
                }
                const dir_label = try std.fmt.allocPrint(allocator, "src/{s}", .{rel});
                errdefer allocator.free(dir_label);
                try watched_dirs.append(allocator, dir_label);
                var sub = try dir.openDir(io, entry.name, .{ .iterate = true });
                defer sub.close(io);
                try walkSrc(io, allocator, sub, rel, arch_names, watched_dirs, common_files, arch_file_lists);
                allocator.free(rel);
            },
            .file => {
                if (!shouldHashFile(rel)) {
                    allocator.free(rel);
                    continue;
                }
                if (archIndexForPath(rel, arch_names)) |idx| {
                    try arch_file_lists[idx].append(allocator, rel);
                } else {
                    try common_files.append(allocator, rel);
                }
            },
            else => allocator.free(rel),
        }
    }
}

pub fn isExcludedDir(name: []const u8, is_top_level: bool) bool {
    if (std.mem.eql(u8, name, "fixtures") or std.mem.eql(u8, name, "tests")) return true;
    if (is_top_level) return isExcludedTopDir(name);
    return false;
}

fn isExcludedTopDir(name: []const u8) bool {
    for (excluded_top_dirs) |d| {
        if (std.mem.eql(u8, name, d)) return true;
    }
    return false;
}

fn isExcludedTopFile(name: []const u8) bool {
    for (excluded_top_files) |f| {
        if (std.mem.eql(u8, name, f)) return true;
    }
    return false;
}

fn isExcludedRelFile(rel_under_src: []const u8) bool {
    for (excluded_rel_files) |f| {
        if (std.mem.eql(u8, rel_under_src, f)) return true;
    }
    return false;
}

pub fn isSourceExtension(name: []const u8) bool {
    return std.mem.endsWith(u8, name, ".zig") or
        std.mem.endsWith(u8, name, ".metal") or
        std.mem.endsWith(u8, name, ".h") or
        std.mem.endsWith(u8, name, ".c") or
        std.mem.endsWith(u8, name, ".json");
}

pub fn isTestFile(rel_under_src: []const u8) bool {
    const base = std.fs.path.basename(rel_under_src);
    if (std.mem.endsWith(u8, base, "_test.zig")) return true;
    if (std.mem.eql(u8, base, "arch_tests.zig")) return true;
    if (std.mem.indexOfScalar(u8, rel_under_src, '/') == null) {
        if (std.mem.eql(u8, base, "tests.zig")) return true;
        if (std.mem.startsWith(u8, base, "tests_")) return true;
        if (std.mem.startsWith(u8, base, "test_")) return true;
    }
    return false;
}

pub fn shouldHashFile(rel_under_src: []const u8) bool {
    if (!isSourceExtension(rel_under_src)) return false;
    if (isTestFile(rel_under_src)) return false;
    if (std.mem.indexOfScalar(u8, rel_under_src, '/') == null) {
        if (isExcludedTopFile(rel_under_src)) return false;
    } else if (isExcludedRelFile(rel_under_src)) {
        return false;
    }
    return true;
}

fn archIndexForPath(rel_under_src: []const u8, arch_names: []const []const u8) ?usize {
    const slash = std.mem.indexOfScalar(u8, rel_under_src, '/') orelse return null;
    const first = rel_under_src[0..slash];
    if (findArch(first, arch_names)) |idx| return idx;
    if (std.mem.eql(u8, first, "kernels")) {
        const rest = rel_under_src[slash + 1 ..];
        const slash2 = std.mem.indexOfScalar(u8, rest, '/') orelse return null;
        return findArch(rest[0..slash2], arch_names);
    }
    return null;
}

fn findArch(name: []const u8, arch_names: []const []const u8) ?usize {
    for (arch_names, 0..) |arch, i| {
        if (std.mem.eql(u8, arch, name)) return i;
    }
    return null;
}

fn planDigest(tree: *const TreeHashes, knobs: BuildKnobs, index: usize) [64]u8 {
    const arch = tree.arches[index];
    var h = Sha256.init(.{});
    h.update("sushi-host-plan-v1\x00");
    updateKnobs(&h, knobs);
    h.update(&tree.plan_common);
    h.update(arch.name);
    h.update(&arch.plan);
    var sum: [Sha256.digest_length]u8 = undefined;
    h.final(&sum);
    return std.fmt.bytesToHex(sum, .lower);
}

// Pin the Zig surrounding the audited Metal runs. A new multiline host
// value (e.g. a parsed tile size) must be hashed until the module is re-audited.
const embedded_metal = [_]struct { []const u8, []const u8 }{
    .{ "trellis/sources/project_rows_source.zig", "8e19d923d5fa8ddac8973def4801fbb392d349bfc2353cbe38af7eb707df38d7" },
    .{ "trellis/sources/kernels_source_i8.zig", "75373504c83d8d8d6c026faf6e41503e505508424965862315e61d7612f2e398" },
    .{ "trellis/sources/rate_groups_kernels.zig", "1e7007a909adde21443b139ac349ae7cf011aef176ec7b376fee1d6132a543e5" },
    .{ "tensor/metallib_trellis_rg.zig", "c0b7d1555b5ee8603fbbaf029dd8e3e0f5625a2d295fac73cd1a7b48da258ef3" },
};

fn hashHostFile(host: *Sha256, rel: []const u8, bytes: []u8) void {
    for (embedded_metal) |entry| {
        if (!std.mem.eql(u8, rel, entry[0])) continue;
        var full = host.*;
        hashFile(&full, rel, bytes);
        const compact = hostSource(bytes);
        var sum: [32]u8 = undefined;
        Sha256.hash(compact, &sum, .{});
        if (std.mem.eql(u8, &std.fmt.bytesToHex(sum, .lower), entry[1])) {
            hashFile(host, rel, compact);
        } else {
            host.* = full;
        }
        return;
    }
    hashFile(host, rel, bytes);
}

// Compact in place AFTER hashing the original bytes for PSO trust. A Zig
// multiline string occupies consecutive lines starting with two backslashes.
// Keep one empty literal per run so moving a shader across host code is visible.
fn hostSource(bytes: []u8) []const u8 {
    var used: usize = 0;
    var in_shader = false;
    var lines = std.mem.splitScalar(u8, bytes, '\n');
    while (lines.next()) |line| {
        const shader = std.mem.startsWith(u8, std.mem.trimStart(u8, line, " \t"), "\\\\");
        if (shader and in_shader) continue;
        in_shader = shader;
        const kept = if (shader) "\\\\" else line;
        std.mem.copyForwards(u8, bytes[used..][0..kept.len], kept);
        used += kept.len;
        if (lines.index != null) {
            bytes[used] = '\n';
            used += 1;
        }
    }
    return bytes[0..used];
}

fn hashFile(digest: *Sha256, rel: []const u8, bytes: []const u8) void {
    var len_le: [8]u8 = undefined;
    std.mem.writeInt(u64, &len_le, bytes.len, .little);
    digest.update(rel);
    digest.update("\x00");
    digest.update(&len_le);
    digest.update(bytes);
}

fn hashFileList(
    io: std.Io,
    allocator: std.mem.Allocator,
    src_dir: std.Io.Dir,
    rel_paths: []const []const u8,
    read_buf: *std.ArrayList(u8),
    plan: *[Sha256.digest_length]u8,
) ![Sha256.digest_length]u8 {
    var h = Sha256.init(.{});
    h.update(tree_domain);
    var host = h;
    var io_buf: [64 * 1024]u8 = undefined;
    for (rel_paths) |rel| {
        read_buf.clearRetainingCapacity();
        const file = try src_dir.openFile(io, rel, .{});
        defer file.close(io);
        var reader = file.reader(io, &io_buf);
        while (true) {
            reader.interface.fillMore() catch |e| switch (e) {
                error.EndOfStream => break,
                error.ReadFailed => return reader.err orelse e,
            };
            const chunk = reader.interface.buffered();
            try read_buf.appendSlice(allocator, chunk);
            reader.interface.tossBuffered();
        }

        hashFile(&h, rel, read_buf.items);
        if (std.mem.endsWith(u8, rel, ".metal")) continue;
        hashHostFile(&host, rel, read_buf.items);
    }
    host.final(plan);
    var sum: [Sha256.digest_length]u8 = undefined;
    h.final(&sum);
    return sum;
}

fn sortStrings(items: [][]const u8) void {
    std.mem.sortUnstable([]const u8, items, {}, struct {
        fn lt(_: void, a: []const u8, b: []const u8) bool {
            return std.mem.lessThan(u8, a, b);
        }
    }.lt);
}

fn writeTestFile(io: std.Io, dir: std.Io.Dir, rel_path: []const u8, data: []const u8) !void {
    if (std.fs.path.dirname(rel_path)) |parent| {
        try dir.createDirPath(io, parent);
    }
    try dir.writeFile(io, .{ .sub_path = rel_path, .data = data });
}

test "engine digest: fail-closed common/per-arch isolation, non-engine exclusion, and collision-free framing" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();

    // Seed a mini src/ tree with shared engine, two arches, arch kernel dir, and non-engine/test files.
    try writeTestFile(io, tmp.dir, "src/tensor/kernel.zig", "pub const k = 1;\n");
    try writeTestFile(io, tmp.dir, "src/dsv41/arch.zig", "pub const a = 1;\n");
    try writeTestFile(io, tmp.dir, "src/dsv41/dsv41_plan.zig", "pub const p = 1;\n");
    try writeTestFile(io, tmp.dir, "src/dsv41/dsv41_plan_test.zig", "test {}\n");
    try writeTestFile(io, tmp.dir, "src/kernels/dsv41/attn.metal", "kernel void k() {}\n");
    try writeTestFile(io, tmp.dir, "src/qwen4/arch.zig", "pub const q = 1;\n");
    try writeTestFile(io, tmp.dir, "src/webui/js/board.js", "console.log(1);\n");
    try writeTestFile(io, tmp.dir, "src/mcp/board.zig", "pub const m = 1;\n");
    try writeTestFile(io, tmp.dir, "src/http.zig", "pub const h = 1;\n");
    try writeTestFile(io, tmp.dir, "src/cli_serve.zig", "pub const c = 1;\n");
    try writeTestFile(io, tmp.dir, "src/tests.zig", "test {}\n");

    const knobs: BuildKnobs = .{ .host_tier = false, .include_test_kernels = false };

    var t0 = try computeTree(io, a, tmp.dir);
    defer t0.deinit(a);
    var r0 = try resolve(a, &t0, knobs);
    defer r0.deinit(a);

    // Determinism across repeated runs.
    var t0b = try computeTree(io, a, tmp.dir);
    defer t0b.deinit(a);
    var r0b = try resolve(a, &t0b, knobs);
    defer r0b.deinit(a);
    try std.testing.expectEqualStrings(&r0.common, &r0b.common);
    try std.testing.expectEqualStrings(&r0.all, &r0b.all);
    try std.testing.expectEqualStrings(r0.forArch("dsv41"), r0b.forArch("dsv41"));
    try std.testing.expectEqualStrings(r0.forArch("qwen4"), r0b.forArch("qwen4"));
    try std.testing.expect(!std.mem.eql(u8, r0.forArch("dsv41"), r0.forArch("qwen4")));

    // Editing excluded non-engine & test files must NOT change common, all, or any arch digest.
    try writeTestFile(io, tmp.dir, "src/webui/js/board.js", "console.log(999);\n");
    try writeTestFile(io, tmp.dir, "src/mcp/board.zig", "pub const m = 999;\n");
    try writeTestFile(io, tmp.dir, "src/http.zig", "pub const h = 999;\n");
    try writeTestFile(io, tmp.dir, "src/cli_serve.zig", "pub const c = 999;\n");
    try writeTestFile(io, tmp.dir, "src/text_chat.zig", "pub const tc = 999;\n");
    try writeTestFile(io, tmp.dir, "src/text_chat_abi.zig", "pub const tca = 999;\n");
    try writeTestFile(io, tmp.dir, "src/text_chat_backend.zig", "pub const tcb = 999;\n");
    try writeTestFile(io, tmp.dir, "src/text_chat_call.zig", "pub const tcc = 999;\n");
    try writeTestFile(io, tmp.dir, "src/text_chat_exports.zig", "pub const tce = 999;\n");
    try writeTestFile(io, tmp.dir, "src/text_chat_unit.zig", "pub const tcu = 999;\n");
    try writeTestFile(io, tmp.dir, "src/dsv41/dsv41_plan_test.zig", "test { _ = 999; }\n");
    try writeTestFile(io, tmp.dir, "src/tests.zig", "test { _ = 999; }\n");
    var t_non = try computeTree(io, a, tmp.dir);
    defer t_non.deinit(a);
    var r_non = try resolve(a, &t_non, knobs);
    defer r_non.deinit(a);
    try std.testing.expectEqualStrings(&r0.common, &r_non.common);
    try std.testing.expectEqualStrings(&r0.all, &r_non.all);
    try std.testing.expectEqualStrings(r0.forArch("dsv41"), r_non.forArch("dsv41"));
    try std.testing.expectEqualStrings(r0.forArch("qwen4"), r_non.forArch("qwen4"));

    // Editing src/dsv41/* changes ONLY dsv41 and all (common and qwen4 stay identical).
    try writeTestFile(io, tmp.dir, "src/dsv41/dsv41_plan.zig", "pub const p = 2;\n");
    var t_ds = try computeTree(io, a, tmp.dir);
    defer t_ds.deinit(a);
    var r_ds = try resolve(a, &t_ds, knobs);
    defer r_ds.deinit(a);
    try std.testing.expectEqualStrings(&r0.common, &r_ds.common);
    try std.testing.expectEqualStrings(r0.forArch("qwen4"), r_ds.forArch("qwen4"));
    try std.testing.expect(!std.mem.eql(u8, r0.forArch("dsv41"), r_ds.forArch("dsv41")));
    try std.testing.expect(!std.mem.eql(u8, &r0.all, &r_ds.all));

    // Editing src/kernels/dsv41/* also changes ONLY dsv41 and all.
    try writeTestFile(io, tmp.dir, "src/kernels/dsv41/attn.metal", "kernel void k() { /* v2 */ }\n");
    var t_dsk = try computeTree(io, a, tmp.dir);
    defer t_dsk.deinit(a);
    var r_dsk = try resolve(a, &t_dsk, knobs);
    defer r_dsk.deinit(a);
    try std.testing.expectEqualStrings(&r_ds.common, &r_dsk.common);
    try std.testing.expectEqualStrings(r_ds.forArch("qwen4"), r_dsk.forArch("qwen4"));
    try std.testing.expect(!std.mem.eql(u8, r_ds.forArch("dsv41"), r_dsk.forArch("dsv41")));

    try std.testing.expect(!std.mem.eql(u8, &planDigest(&t0, knobs, 0), &planDigest(&t_ds, knobs, 0)));
    try std.testing.expectEqual(planDigest(&t_ds, knobs, 0), planDigest(&t_dsk, knobs, 0));

    // Editing src/tensor/* changes common, all, AND every arch.
    try writeTestFile(io, tmp.dir, "src/tensor/kernel.zig", "pub const k = 2;\n");
    var t_shared = try computeTree(io, a, tmp.dir);
    defer t_shared.deinit(a);
    try std.testing.expect(!std.mem.eql(u8, &planDigest(&t_shared, knobs, 0), &planDigest(&t_dsk, knobs, 0)));
    var r_shared = try resolve(a, &t_shared, knobs);
    defer r_shared.deinit(a);
    try std.testing.expect(!std.mem.eql(u8, &r_dsk.common, &r_shared.common));
    try std.testing.expect(!std.mem.eql(u8, r_dsk.forArch("dsv41"), r_shared.forArch("dsv41")));
    try std.testing.expect(!std.mem.eql(u8, r_dsk.forArch("qwen4"), r_shared.forArch("qwen4")));

    // Fail-closed: adding a brand-new unknown source file under src/ changes common and every arch.
    try writeTestFile(io, tmp.dir, "src/new_engine_subsystem.zig", "pub const x = 42;\n");
    var t_new = try computeTree(io, a, tmp.dir);
    defer t_new.deinit(a);
    var r_new = try resolve(a, &t_new, knobs);
    defer r_new.deinit(a);
    try std.testing.expect(!std.mem.eql(u8, &r_shared.common, &r_new.common));
    try std.testing.expect(!std.mem.eql(u8, r_shared.forArch("dsv41"), r_new.forArch("dsv41")));
    try std.testing.expect(!std.mem.eql(u8, r_shared.forArch("qwen4"), r_new.forArch("qwen4")));

    // Build knobs (include_test_kernels / host_tier) change resolved digests.
    var r_test_k = try resolve(a, &t_new, .{ .host_tier = false, .include_test_kernels = true });
    defer r_test_k.deinit(a);
    try std.testing.expect(!std.mem.eql(u8, r_new.forArch("dsv41"), r_test_k.forArch("dsv41")));

    // Unknown arch falls back cleanly to `all`.
    try std.testing.expectEqualStrings(&r_new.all, r_new.forArch("unknown_arch"));
    try std.testing.expectEqualStrings(&r_new.all, r_new.forArch(null));
}

test "engine digest: framing prevents rename and boundary collisions" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var tmp1 = std.testing.tmpDir(.{ .iterate = true });
    defer tmp1.cleanup();
    try writeTestFile(io, tmp1.dir, "src/a.zig", "ab");
    try writeTestFile(io, tmp1.dir, "src/b.zig", "c");

    var tmp2 = std.testing.tmpDir(.{ .iterate = true });
    defer tmp2.cleanup();
    try writeTestFile(io, tmp2.dir, "src/a.zig", "a");
    try writeTestFile(io, tmp2.dir, "src/b.zig", "bc");

    var tmp3 = std.testing.tmpDir(.{ .iterate = true });
    defer tmp3.cleanup();
    try writeTestFile(io, tmp3.dir, "src/a_renamed.zig", "ab");
    try writeTestFile(io, tmp3.dir, "src/b.zig", "c");

    var t1 = try computeTree(io, a, tmp1.dir);
    defer t1.deinit(a);
    var t2 = try computeTree(io, a, tmp2.dir);
    defer t2.deinit(a);
    var t3 = try computeTree(io, a, tmp3.dir);
    defer t3.deinit(a);

    try std.testing.expect(!std.mem.eql(u8, &t1.common, &t2.common));
    try std.testing.expect(!std.mem.eql(u8, &t1.common, &t3.common));
}

test "engine digest: real repository src/ scans cleanly with expected arches and exclusions" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tree = try computeTree(io, a, std.Io.Dir.cwd());
    defer tree.deinit(a);
    var resolved = try resolve(a, &tree, .{});
    defer resolved.deinit(a);

    // Every registered arch with an arch.zig is discovered dynamically and gets a distinct digest.
    try std.testing.expect(tree.arches.len >= 3);
    try std.testing.expect(!std.mem.eql(u8, resolved.forArch("dsv41"), &resolved.all));
    try std.testing.expect(!std.mem.eql(u8, resolved.forArch("qwen4"), &resolved.all));
    try std.testing.expect(!std.mem.eql(u8, resolved.forArch("dsv41"), resolved.forArch("qwen4")));

    // Sanity check watched_files includes real engine + settings files and excludes non-engine & test files.
    var saw_tensor = false;
    var saw_dsv41 = false;
    var saw_setting_source = false;
    var saw_model_settings = false;
    var saw_settings_schema = false;
    var saw_hy4_model = false;
    var saw_excluded = false;
    for (tree.watched_files) |f| {
        if (std.mem.eql(u8, f, "src/tensor/kernel.zig")) saw_tensor = true;
        if (std.mem.eql(u8, f, "src/dsv41/dsv41_plan.zig")) saw_dsv41 = true;
        if (std.mem.eql(u8, f, "src/setting_source.zig")) saw_setting_source = true;
        if (std.mem.eql(u8, f, "src/model_settings.zig")) saw_model_settings = true;
        if (std.mem.eql(u8, f, "src/settings_schema.zig")) saw_settings_schema = true;
        if (std.mem.eql(u8, f, "src/hy4flash/hy4_model.zig")) saw_hy4_model = true;
        if (std.mem.startsWith(u8, f, "src/webui/") or
            std.mem.startsWith(u8, f, "src/mcp/") or
            std.mem.eql(u8, f, "src/http.zig") or
            std.mem.eql(u8, f, "src/hy4flash_aux_unit.zig") or
            std.mem.eql(u8, f, "src/hy4flash/hy4_kld_capture.zig") or
            std.mem.eql(u8, f, "src/hy4flash/hy4_layer_major.zig") or
            std.mem.eql(u8, f, "src/hy4flash/aux_unit.zig") or
            std.mem.eql(u8, f, "src/hy4flash/aux_exports.zig") or
            std.mem.eql(u8, f, "src/hy4flash/ubench.zig") or
            std.mem.endsWith(u8, f, "_test.zig"))
        {
            saw_excluded = true;
        }
    }
    try std.testing.expect(saw_tensor);
    try std.testing.expect(saw_dsv41);
    try std.testing.expect(saw_setting_source);
    try std.testing.expect(saw_model_settings);
    try std.testing.expect(saw_settings_schema);
    try std.testing.expect(saw_hy4_model);
    try std.testing.expect(!saw_excluded);
}

test "engine digest: resolveForArches keeps selected digests identical and ignores unlinked arches" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();

    try writeTestFile(io, tmp.dir, "src/tensor/kernel.zig", "pub const k = 1;\n");
    try writeTestFile(io, tmp.dir, "src/dsv41/arch.zig", "pub const d = 1;\n");
    try writeTestFile(io, tmp.dir, "src/qwen4/arch.zig", "pub const q = 1;\n");
    try writeTestFile(io, tmp.dir, "src/hy4flash/arch.zig", "pub const h = 1;\n");
    try writeTestFile(io, tmp.dir, "src/hy4flash/hy4_model.zig", "pub const m = 1;\n");
    try writeTestFile(io, tmp.dir, "src/hy4flash/hy4_kld_capture.zig", "pub const c = 1;\n");
    try writeTestFile(io, tmp.dir, "src/hy4flash/hy4_layer_major.zig", "pub const l = 1;\n");
    try writeTestFile(io, tmp.dir, "src/hy4flash/aux_unit.zig", "pub const u = 1;\n");
    try writeTestFile(io, tmp.dir, "src/hy4flash/aux_exports.zig", "pub const e = 1;\n");
    try writeTestFile(io, tmp.dir, "src/hy4flash/ubench.zig", "pub const b = 1;\n");
    try writeTestFile(io, tmp.dir, "src/hy4flash_aux_unit.zig", "pub const s = 1;\n");

    const filter: []const []const u8 = &.{ "qwen4", "dsv41" };
    var t0 = try computeTree(io, a, tmp.dir);
    defer t0.deinit(a);
    var full0 = try resolve(a, &t0, .{});
    defer full0.deinit(a);
    var bento0 = try resolveForArches(a, &t0, .{}, filter);
    defer bento0.deinit(a);

    try std.testing.expectEqual(@as(usize, 2), bento0.arch_names.len);
    try std.testing.expectEqualStrings("dsv41", bento0.arch_names[0]);
    try std.testing.expectEqualStrings("qwen4", bento0.arch_names[1]);
    try std.testing.expectEqualStrings(&full0.common, &bento0.common);
    try std.testing.expectEqualStrings(full0.forArch("dsv41"), bento0.forArch("dsv41"));
    try std.testing.expectEqualStrings(full0.forArch("qwen4"), bento0.forArch("qwen4"));
    try std.testing.expect(!std.mem.eql(u8, &full0.all, &bento0.all));

    // Offline-only hy4flash files must NOT change full or hy4flash digests.
    try writeTestFile(io, tmp.dir, "src/hy4flash/hy4_kld_capture.zig", "pub const c = 2;\n");
    try writeTestFile(io, tmp.dir, "src/hy4flash/hy4_layer_major.zig", "pub const l = 2;\n");
    try writeTestFile(io, tmp.dir, "src/hy4flash/aux_unit.zig", "pub const u = 2;\n");
    try writeTestFile(io, tmp.dir, "src/hy4flash/aux_exports.zig", "pub const e = 2;\n");
    try writeTestFile(io, tmp.dir, "src/hy4flash/ubench.zig", "pub const b = 2;\n");
    try writeTestFile(io, tmp.dir, "src/hy4flash_aux_unit.zig", "pub const s = 2;\n");
    var t_off = try computeTree(io, a, tmp.dir);
    defer t_off.deinit(a);
    var full_off = try resolve(a, &t_off, .{});
    defer full_off.deinit(a);
    try std.testing.expectEqualStrings(&full0.all, &full_off.all);
    try std.testing.expectEqualStrings(full0.forArch("hy4flash"), full_off.forArch("hy4flash"));

    // Serving hy4flash edit changes full `all` and `hy4flash`, NOT bento's `all`, `dsv41`, or `qwen4`.
    try writeTestFile(io, tmp.dir, "src/hy4flash/hy4_model.zig", "pub const m = 2;\n");
    var t1 = try computeTree(io, a, tmp.dir);
    defer t1.deinit(a);
    var full1 = try resolve(a, &t1, .{});
    defer full1.deinit(a);
    var bento1 = try resolveForArches(a, &t1, .{}, filter);
    defer bento1.deinit(a);
    try std.testing.expect(!std.mem.eql(u8, &full0.all, &full1.all));
    try std.testing.expect(!std.mem.eql(u8, full0.forArch("hy4flash"), full1.forArch("hy4flash")));
    try std.testing.expectEqualStrings(&bento0.all, &bento1.all);
    try std.testing.expectEqualStrings(bento0.forArch("dsv41"), bento1.forArch("dsv41"));
    try std.testing.expectEqualStrings(bento0.forArch("qwen4"), bento1.forArch("qwen4"));
}

test "engine digest: symlinked arch dirs are hashed recursively and broken symlinks fail closed" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();

    try writeTestFile(io, tmp.dir, "src/tensor/kernel.zig", "pub const k = 1;\n");
    try writeTestFile(io, tmp.dir, "ext_arch/arch.zig", "pub const a = 1;\n");
    try writeTestFile(io, tmp.dir, "ext_arch/plan.zig", "pub const p = 1;\n");
    try tmp.dir.symLink(io, "../ext_arch", "src/symarch", .{});

    var t0 = try computeTree(io, a, tmp.dir);
    defer t0.deinit(a);
    var r0 = try resolve(a, &t0, .{});
    defer r0.deinit(a);
    try std.testing.expect(!std.mem.eql(u8, r0.forArch("symarch"), &r0.all));

    // Editing a file inside the symlinked arch directory must change symarch's digest.
    try writeTestFile(io, tmp.dir, "ext_arch/plan.zig", "pub const p = 2;\n");
    var t1 = try computeTree(io, a, tmp.dir);
    defer t1.deinit(a);
    var r1 = try resolve(a, &t1, .{});
    defer r1.deinit(a);
    try std.testing.expectEqualStrings(&r0.common, &r1.common);
    try std.testing.expect(!std.mem.eql(u8, r0.forArch("symarch"), r1.forArch("symarch")));

    // A broken symlink inside src/ must fail closed rather than silently hashing zero files.
    try tmp.dir.symLink(io, "does_not_exist.zig", "src/broken.zig", .{});
    try std.testing.expectError(error.FileNotFound, computeTree(io, a, tmp.dir));
}

test "host plan digest separates embedded Metal from host dispatch in the same Zig file" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    for ([_][]const u8{
        "src/trellis/sources/project_rows_source.zig",
        "src/trellis/sources/kernels_source_i8.zig",
        "src/trellis/sources/rate_groups_kernels.zig",
        "src/tensor/metallib_trellis_rg.zig",
        "src/trellis/sources/unknown_source.zig",
    }) |path| {
        var tmp = std.testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();
        try writeTestFile(io, tmp.dir, "src/dsv41/arch.zig", "");
        const unknown = std.mem.endsWith(u8, path, "unknown_source.zig");
        const before = try std.Io.Dir.cwd().readFileAlloc(io, if (unknown) "src/trellis/sources/project_rows_source.zig" else path, a, .limited(1 << 20));
        defer a.free(before);
        const at = std.mem.indexOf(u8, before, "\\\\") orelse return error.MissingShader;
        const after = try std.mem.concat(a, u8, &.{ before[0..at], "\\\\// shader edit\n    ", before[at..] });
        defer a.free(after);
        const host = try std.mem.concat(a, u8, &.{ after, "\npub const dispatch_rows = 12;\n" });
        defer a.free(host);
        var plans: [3][64]u8 = undefined;
        var engines: [3][64]u8 = undefined;
        for ([_][]const u8{ before, after, host }, 0..) |data, j| {
            try writeTestFile(io, tmp.dir, path, data);
            var tree = try computeTree(io, a, tmp.dir);
            defer tree.deinit(a);
            var resolved = try resolve(a, &tree, .{});
            defer resolved.deinit(a);
            plans[j] = planDigest(&tree, .{}, 0);
            engines[j] = resolved.forArch("dsv41")[0..64].*;
        }
        try std.testing.expectEqual(!unknown, std.mem.eql(u8, &plans[0], &plans[1]));
        try std.testing.expect(!std.mem.eql(u8, &plans[1], &plans[2]));
        try std.testing.expect(!std.mem.eql(u8, &engines[0], &engines[1]));
        try std.testing.expect(!std.mem.eql(u8, &engines[1], &engines[2]));
    }
}

test "engine digest: every excluded_top_files entry exists on disk and text_chat*.zig is excluded" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var src_dir = try std.Io.Dir.cwd().openDir(io, "src", .{});
    defer src_dir.close(io);

    // Every excluded top-level file, dir, and relative file must exist on disk (no stale dead names).
    for (excluded_top_files, 0..) |name, i| {
        const st = try src_dir.statFile(io, name, .{});
        try std.testing.expectEqual(std.Io.File.Kind.file, st.kind);
        for (excluded_top_files[0..i]) |prev| {
            try std.testing.expect(!std.mem.eql(u8, prev, name));
        }
    }
    for (excluded_top_dirs, 0..) |name, i| {
        const st = try src_dir.statFile(io, name, .{});
        try std.testing.expectEqual(std.Io.File.Kind.directory, st.kind);
        for (excluded_top_dirs[0..i]) |prev| {
            try std.testing.expect(!std.mem.eql(u8, prev, name));
        }
    }
    for (excluded_rel_files, 0..) |name, i| {
        const st = try src_dir.statFile(io, name, .{});
        try std.testing.expectEqual(std.Io.File.Kind.file, st.kind);
        for (excluded_rel_files[0..i]) |prev| {
            try std.testing.expect(!std.mem.eql(u8, prev, name));
        }
    }

    // All 6 text_chat*.zig files must be excluded from shouldHashFile and from real repo watched_files.
    const text_chat_files = [_][]const u8{
        "text_chat.zig",
        "text_chat_abi.zig",
        "text_chat_backend.zig",
        "text_chat_call.zig",
        "text_chat_exports.zig",
        "text_chat_unit.zig",
    };
    for (text_chat_files) |name| {
        try std.testing.expect(!shouldHashFile(name));
    }

    var tree = try computeTree(io, a, std.Io.Dir.cwd());
    defer tree.deinit(a);
    for (tree.watched_files) |f| {
        try std.testing.expect(!std.mem.startsWith(u8, f, "src/text_chat"));
    }

    // Synthetic tree: adding and mutating all 6 text_chat*.zig files preserves common, all, per-arch, and plan digests.
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    try writeTestFile(io, tmp.dir, "src/tensor/kernel.zig", "pub const k = 1;\n");
    try writeTestFile(io, tmp.dir, "src/dsv41/arch.zig", "pub const d = 1;\n");
    for (text_chat_files) |name| {
        const rel = try std.fmt.allocPrint(a, "src/{s}", .{name});
        defer a.free(rel);
        try writeTestFile(io, tmp.dir, rel, "pub const v = 1;\n");
    }
    var t0 = try computeTree(io, a, tmp.dir);
    defer t0.deinit(a);
    var r0 = try resolve(a, &t0, .{});
    defer r0.deinit(a);
    const p0 = planDigest(&t0, .{}, 0);

    for (text_chat_files) |name| {
        const rel = try std.fmt.allocPrint(a, "src/{s}", .{name});
        defer a.free(rel);
        try writeTestFile(io, tmp.dir, rel, "pub const v = 2; // chat edit\n");
    }
    var t1 = try computeTree(io, a, tmp.dir);
    defer t1.deinit(a);
    var r1 = try resolve(a, &t1, .{});
    defer r1.deinit(a);
    const p1 = planDigest(&t1, .{}, 0);

    try std.testing.expectEqualStrings(&r0.common, &r1.common);
    try std.testing.expectEqualStrings(&r0.all, &r1.all);
    try std.testing.expectEqualStrings(r0.forArch("dsv41"), r1.forArch("dsv41"));
    try std.testing.expectEqualStrings(&p0, &p1);
}

test "host plan digest retains unaudited multiline scratch sizing in a shader module" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var plans: [2][32]u8 = undefined;
    for ([_][]const u8{ "16", "128" }, 0..) |size, i| {
        const data = try std.fmt.allocPrint(a, "const size =\n    \\\\{s}\n;\npub const scratch = @import(\"std\").fmt.parseInt(usize, size, 10) catch unreachable;\n", .{size});
        defer a.free(data);
        try writeTestFile(io, tmp.dir, "src/trellis/sources/project_rows_source.zig", data);
        var tree = try computeTree(io, a, tmp.dir);
        defer tree.deinit(a);
        plans[i] = tree.plan_common;
    }
    try std.testing.expect(!std.mem.eql(u8, &plans[0], &plans[1]));
}
