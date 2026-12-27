//! The config side of the arch seam: the arch a parsed config carries, each arch's parse, and what a config states
//! about its arch without loading it. Dispatches via `arch/vtable.zig` and `arch/meta.zig` (zero `registry.zig`).
const std = @import("std");
const expert_geometry = @import("../expert_geometry.zig");
const model = @import("../model.zig");
const model_settings = @import("../model_settings.zig");
const model_weights_types = @import("../model_weights_types.zig");
const meta = @import("meta.zig");
const handles = @import("handles.zig");
const config_types = @import("config_types.zig");
const chat_vtable = @import("chat_vtable.zig");
const vtable = @import("vtable.zig");
const traits = @import("traits.zig");

pub const Tag = meta.Tag;
pub const MoeStandin = traits.MoeStandin;

/// Lightweight runtime view pairing an architecture tag with its config.
pub const Spec = struct {
    tag: Tag,
    config: *const model.ModelConfig,
};

pub const ArchSpec = config_types.ArchSpec;
pub const CostLayout = config_types.CostLayout;
pub const ExpertSource = config_types.ExpertSource;
pub const Facts = config_types.Facts;
pub const Repack = config_types.Repack;
pub const TokenLookup = config_types.TokenLookup;
pub const PackLayout = config_types.PackLayout;
pub const Alias = config_types.Alias;
pub const ExpertStreamTraits = config_types.ExpertStreamTraits;

/// For tests of shared code at an arch's geometry: populates an `OwnConfigBox` with the release checkpoint's config;
/// null where the arch is not built or declares no `releaseOwn`.
pub fn releaseOwnBox(comptime name: []const u8) !?handles.OwnConfigBox {
    if (comptime !@hasField(Tag, name)) return null;
    const vt = vtable.getOpt(@field(Tag, name)) orelse return null;
    const f = vt.config.release_own orelse return null;
    var box: handles.OwnConfigBox = .{};
    try f(&box).unwrap();
    return box;
}

/// Populates `config.own_cfg` with the release config for the enabled arch `name`.
pub fn populateReleaseOwn(config: *model.ModelConfig, comptime name: []const u8) !void {
    if (comptime !@hasField(Tag, name)) return;
    if (try releaseOwnBox(name)) |box| config.own_cfg = box;
}

/// Populates `config.own_cfg` with `releaseStqForTest` for the enabled arch `name`.
pub fn populateReleaseStqForTest(config: *model.ModelConfig, comptime name: []const u8) !void {
    if (comptime !@hasField(Tag, name)) return;
    if (try releaseStqBoxForTest(name)) |box| config.own_cfg = box;
}

/// For tests of shared code at an arch's geometry: populates an `OwnConfigBox` with `releaseStqForTest`.
pub fn releaseStqBoxForTest(comptime name: []const u8) !?handles.OwnConfigBox {
    if (comptime !@hasField(Tag, name)) return null;
    const vt = vtable.getOpt(@field(Tag, name)) orelse return null;
    const f = vt.config.release_stq_for_test orelse return null;
    var box: handles.OwnConfigBox = .{};
    try f(&box).unwrap();
    return box;
}

/// For tests of shared code at an arch's geometry: what the arch serves with no flag or setting.
pub fn releaseServeDefaults(comptime name: []const u8) model.ServeDefaults {
    if (comptime !@hasField(Tag, name)) return .{};
    const vt = vtable.getOpt(@field(Tag, name)) orelse return .{};
    return vt.config.serve_defaults;
}

/// Optional `release_config` JSON string of the arch named `name`, or null when omitted.
pub fn releaseConfigText(comptime name: []const u8) ?[]const u8 {
    if (comptime !@hasField(Tag, name)) return null;
    const vt = vtable.getOpt(@field(Tag, name)) orelse return null;
    return vt.config.release_config;
}

pub fn hyperConnected(config: *const model.ModelConfig) bool {
    return if (facts(config)) |f| f.hyper_connected else false;
}

pub fn fact(config: *const model.ModelConfig, comptime name: []const u8) bool {
    return if (facts(config)) |f| @field(f, name) else false;
}

pub fn exclusiveDecode(config: *const model.ModelConfig) bool {
    const f = facts(config) orelse return false;
    if (f.exclusive_decode_of) |fn_of| return fn_of(config);
    return f.exclusive_decode;
}

pub fn coolerGap(config: *const model.ModelConfig) ?[]const u8 {
    const tag = tagOf(config) orelse return null;
    if (vtable.get(tag).config.cooler_gap) |f| return f(config);
    return null;
}

pub fn hasCoolerGap(config: *const model.ModelConfig) bool {
    const tag = tagOf(config) orelse return false;
    return vtable.get(tag).config.has_cooler_gap;
}

pub fn hasLedgerTerms(config: *const model.ModelConfig) bool {
    const tag = tagOf(config) orelse return false;
    return vtable.get(tag).billing.ledger_terms != null;
}

pub fn hasDraftRerank(config: *const model.ModelConfig) bool {
    const tag = tagOf(config) orelse return false;
    return vtable.get(tag).config.has_draft_rerank;
}

pub fn staticChunkMax(config: *const model.ModelConfig) u32 {
    return if (facts(config)) |f| f.static_chunk_max else 0;
}

pub fn prefillChunkCeiling(config: *const model.ModelConfig) u32 {
    return if (facts(config)) |f| f.prefill_chunk_ceiling else 0;
}

pub fn interleaveChunk(config: *const model.ModelConfig) u32 {
    return if (facts(config)) |f| f.interleave_chunk else 0;
}

pub fn decouplesLruSeats(config: *const model.ModelConfig) bool {
    return if (facts(config)) |f| f.decouples_lru_seats else false;
}

pub fn staticChunkDefault(config: *const model.ModelConfig) u32 {
    const f = facts(config) orelse return 0;
    return if (f.static_chunk_default != 0) f.static_chunk_default else f.static_chunk_max;
}

/// The `mtp_head_markers` of every built arch that declares any.
pub fn mtpHeadMarkers() []const []const u8 {
    return vtable.allMtpHeadMarkers();
}

pub fn tagOf(config: *const model.ModelConfig) ?Tag {
    if (config.arch.tag) |tag| return if (vtable.getOpt(tag) != null) tag else null;
    return tagOfType(config.model_type);
}

pub fn servedTagOfType(model_type: []const u8) ?Tag {
    const tag = meta.ofModelType(model_type) orelse return null;
    return if (vtable.getOpt(tag) != null) tag else null;
}

pub fn tagOfType(model_type: []const u8) ?Tag {
    const tag = meta.ofModelType(model_type) orelse meta.ofConfigType(model_type) orelse return null;
    return if (vtable.getOpt(tag) != null) tag else null;
}

pub fn isOf(config: anytype, comptime name: []const u8) bool {
    return switch (@typeInfo(@TypeOf(config))) {
        .pointer => is(config, name),
        else => is(&config, name),
    };
}

pub fn is(config: *const model.ModelConfig, comptime name: []const u8) bool {
    const want = comptime std.meta.stringToEnum(Tag, name);
    return want != null and tagOf(config) == want.?;
}

pub fn ofConfigType(model_type: []const u8) ?Tag {
    const tag = meta.ofConfigType(model_type) orelse return null;
    return if (vtable.getOpt(tag) != null) tag else null;
}

/// Infers `model_type` for a `config.json`/`params.json` object that omits `"model_type"`,
/// checking only architectures that are both compiled and runtime-registered in `vtable`.
pub fn inferModelType(root: std.json.ObjectMap) ?[]const u8 {
    inline for (meta.infer_rules) |rule| {
        if (comptime meta.has(rule.arch)) {
            if (vtable.getOpt(@field(Tag, rule.arch)) != null) {
                var matched = true;
                for (rule.keys) |k| {
                    if (root.get(k) == null) {
                        matched = false;
                        break;
                    }
                }
                if (matched) return rule.model_type;
            }
        }
    }
    return null;
}

pub fn readsYarn(model_type: []const u8) bool {
    const tag = ofConfigType(model_type) orelse return false;
    return factsOf(tag).reads_yarn;
}

pub fn discovers(model_type: []const u8) bool {
    for (vtable.all()) |vt| {
        for (vt.discovery_types) |t| if (std.mem.eql(u8, t, model_type)) return true;
    }
    return false;
}

pub fn discoveredType(model_type: []const u8) ?[]const u8 {
    for (vtable.all()) |vt| {
        for (vt.discovery_types) |t| if (std.mem.eql(u8, t, model_type)) return t;
    }
    return null;
}

pub fn repackOf(model_type: []const u8) ?Repack {
    const tag = servedTagOfType(model_type) orelse return null;
    return vtable.get(tag).config.repack;
}

pub fn factsOfType(model_type: []const u8) ?Facts {
    const tag = tagOfType(model_type) orelse return null;
    return factsOf(tag);
}

pub fn servedFactsOfType(model_type: []const u8) ?Facts {
    const tag = servedTagOfType(model_type) orelse return null;
    return factsOf(tag);
}

fn factsOf(tag: Tag) Facts {
    return vtable.get(tag).config.facts;
}

pub fn facts(config: *const model.ModelConfig) ?Facts {
    return factsOf(tagOf(config) orelse return null);
}

pub fn expertPoolBytes(config: *const model.ModelConfig) u64 {
    const tag = tagOf(config) orelse return 0;
    const cfg_vt = vtable.get(tag).config;
    if (cfg_vt.expert_pool_bytes) |f| return f(config);
    return cfg_vt.facts.expert_pool_bytes;
}

pub fn expertKeepsScales(config: *const model.ModelConfig) bool {
    const tag = tagOf(config) orelse return false;
    if (vtable.get(tag).config.expert_keeps_scales) |f| return f(config);
    return false;
}

pub fn snapshotBackoff(config: *const model.ModelConfig, tok: TokenLookup, prompt_ids: []const u32) ?usize {
    const tag = tagOf(config) orelse return null;
    if (vtable.get(tag).config.snapshot_backoff) |f| return f(tok, prompt_ids);
    return null;
}

pub fn parseFamily(config: *model.ModelConfig, tag: Tag, root: std.json.ObjectMap, cfg_obj: std.json.ObjectMap) !void {
    config.arch = .{ .tag = tag };
    try vtable.get(tag).config.parse_config(config, root, cfg_obj).unwrap();
}

pub fn parseDir(config: *model.ModelConfig, allocator: std.mem.Allocator, model_dir: []const u8) !void {
    const tag = tagOf(config) orelse return;
    if (vtable.get(tag).config.parse_dir) |f| try f(config, allocator, model_dir).unwrap();
}

pub fn adoptLayout(config: *model.ModelConfig) void {
    const tag = tagOf(config) orelse return;
    if (vtable.get(tag).config.adopt_layout) |f| f(config);
}

pub fn adoptPlan(config: *model.ModelConfig) void {
    const tag = tagOf(config) orelse return;
    if (vtable.get(tag).config.adopt_plan) |f| f(config);
}

pub fn adoptLoaded(config: *model.ModelConfig, loaded: *const model.ModelConfig) void {
    if (loaded.engram_host_bytes) |bytes| config.engram_host_bytes = bytes;
    const tag = tagOf(config) orelse return;
    if (vtable.get(tag).config.adopt_loaded) |f| f(config, loaded);
}

pub fn samplingDefaults(config: *model.ModelConfig) void {
    const tag = tagOf(config) orelse return;
    if (vtable.get(tag).config.sampling_defaults) |f| f(config);
}

pub fn cacheLayoutNamespace(config: *const model.ModelConfig) ?[]const u8 {
    const tag = tagOf(config) orelse return null;
    if (vtable.get(tag).config.cache_layout_namespace) |f| return f(config);
    return null;
}

pub fn kvBytesPerToken(config: *const model.ModelConfig) ?u64 {
    const tag = tagOf(config) orelse return null;
    if (vtable.get(tag).config.kv_bytes_per_token) |f| return f(config);
    return null;
}

pub fn perLayerRopeTheta(tag: Tag) bool {
    const vt = vtable.getOpt(tag) orelse return false;
    return vt.config.per_layer_rope_theta;
}

pub fn drafterOn(config: *const model.ModelConfig) bool {
    const tag = tagOf(config) orelse return false;
    if (vtable.get(tag).config.drafter_on) |f| return f(config);
    return false;
}

pub fn streamedResidentSplit(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8, config: *const model.ModelConfig) !?model_weights_types.ResidentSplit {
    const tag = tagOf(config) orelse return null;
    if (vtable.get(tag).config.streamed_resident_split) |f| return try f(io, allocator, model_dir, config).unwrap();
    return null;
}

pub fn trailingPackLayers(config: *const model.ModelConfig) u32 {
    const tag = tagOf(config) orelse return 0;
    if (vtable.get(tag).config.trailing_pack_layers) |f| return f(config);
    return 0;
}

pub fn packLayout(config: *const model.ModelConfig) PackLayout {
    const tag = tagOf(config) orelse return .{};
    return vtable.get(tag).config.pack_layout;
}

/// The committed config of the arch registered as `name` (`fixtures.config` in its chat face); null when omitted.
pub fn fixtureConfig(comptime name: []const u8) ?[]const u8 {
    if (comptime !@hasField(Tag, name)) return null;
    const cvt = chat_vtable.getOpt(@field(Tag, name)) orelse return null;
    return cvt.fixture_config;
}

pub const unbuilt_config = "{\"model_type\":\"unbuilt\",\"hidden_size\":64,\"vocab_size\":32}";

pub const gate_order = meta.gate_order;
pub const gate_text = meta.gate_text;
pub const served_list = meta.served_list;
pub const served_types_or = meta.served_types_or;
pub const pull_short_names = meta.pull_short_names;
pub const mtp_unsupported = meta.mtp_unsupported;
pub const isPublished = meta.isPublished;
pub const max_aliases = vtable.max_aliases;

/// Every enabled arch's packs, in gate order.
pub fn aliases() []const Alias {
    return vtable.allAliases();
}

pub fn of(config: *const model.ModelConfig) ?Spec {
    const tag = tagOf(config) orelse return null;
    return .{ .tag = tag, .config = config };
}

pub fn smallerPack(dir: []const u8) ?bool {
    const base = std.fs.path.basename(std.mem.trimEnd(u8, dir, "/"));
    const list = aliases();
    const own = for (list) |a| {
        if (std.ascii.eqlIgnoreCase(std.fs.path.basename(a.repo), base)) break a;
    } else return null;
    for (list) |a| if (std.mem.eql(u8, a.name, own.name) and bitsPerWeight(a) < bitsPerWeight(own)) return true;
    return false;
}

fn bitsPerWeight(a: Alias) f64 {
    if (std.mem.eql(u8, a.tag, "lossless")) return 4.5;
    return std.fmt.parseFloat(f64, a.tag[0 .. std.mem.indexOf(u8, a.tag, "bpw") orelse a.tag.len]) catch std.math.inf(f64);
}

pub fn residentExtra(config: *const model.ModelConfig) u64 {
    const tag = tagOf(config) orelse return 0;
    if (vtable.get(tag).config.resident_extra) |f| return f(config);
    return 0;
}

/// Pure CPU host-RAM bytes planned for Engram/N-gram tables (excluding GPU loop adapter weights).
pub fn engramHostBytes(config: *const model.ModelConfig) u64 {
    if (billingFor(config).engram_host_bytes) |f| return f(config);
    return 0;
}

pub fn streamedMtpHead(config: *const model.ModelConfig, layout: expert_geometry.Layout) bool {
    const tag = tagOf(config) orelse return false;
    if (vtable.get(tag).config.streamed_mtp_supported) |f| return f(layout);
    return false;
}

pub fn expertStream(config: *const model.ModelConfig) ExpertStreamTraits {
    const tag = tagOf(config) orelse return .{};
    return vtable.get(tag).config.expert_stream(config);
}

pub fn cacheBiasScale(config: *const model.ModelConfig) ?model_settings.CacheBiasScale {
    const tag = tagOf(config) orelse return null;
    return vtable.get(tag).config.cache_bias_scale;
}

/// Returns the typed `BillingTraits` contract for `config`'s architecture, or an all-null default when unclaimed.
pub fn billingFor(config: *const model.ModelConfig) traits.BillingTraits {
    const tag = tagOf(config) orelse return .{};
    return vtable.get(tag).billing;
}

/// Returns the typed `KernelTraits` contract for `config`'s architecture, or an all-null default when unclaimed.
pub fn kernelsFor(config: *const model.ModelConfig) traits.KernelTraits {
    const tag = tagOf(config) orelse return .{};
    return vtable.get(tag).kernels;
}

// ============================================================================
// Kernel-sizing & diagnostic hooks (typed via KernelTraits)
// ============================================================================

pub fn batchedGatherOn(config: *const model.ModelConfig, seq_len: c_int) bool {
    return if (kernelsFor(config).batched_gather_on) |f| f(seq_len) else false;
}

pub fn batchedGatherFloor(config: *const model.ModelConfig, seq_len: c_int, quantized: bool) c_int {
    return if (kernelsFor(config).batched_gather_floor) |f| f(seq_len, quantized) else 0;
}

pub fn scoreFusedFor(config: *const model.ModelConfig, batch: c_int, n_idx: c_int, idx_hd: c_int) bool {
    return if (kernelsFor(config).score_fused_for) |f| f(batch, n_idx, idx_hd) else false;
}

pub fn moeStandin() MoeStandin {
    for (vtable.all()) |vt| {
        if (vt.kernels.moe_standin) |f| return f();
    }
    return .{};
}

pub fn sharedFoldEngaged() void {
    for (vtable.all()) |vt| {
        if (vt.kernels.shared_fold_engaged) |f| f();
    }
}

pub fn diagArmed() bool {
    for (vtable.all()) |vt| {
        if (vt.kernels.diag_armed) |f| if (f()) return true;
    }
    return false;
}

pub fn warmEnvCaches() void {
    for (vtable.all()) |vt| {
        if (vt.kernels.warm_env_caches) |f| f();
    }
}

test "traits: every enabled architecture exposes MLX-free BillingTraits and KernelTraits" {
    for (vtable.all()) |vt| {
        const bt: traits.BillingTraits = vt.billing;
        const kt: traits.KernelTraits = vt.kernels;
        _ = .{ bt, kt };
    }
}

test "every enabled arch declares its config side" {
    for (vtable.all()) |vt| {
        for (vt.model_types) |t| {
            var in_cfg = false;
            for (vt.config_types) |c| if (std.mem.eql(u8, c, t)) {
                in_cfg = true;
                break;
            };
            var in_disc = false;
            for (vt.discovery_types) |d| if (std.mem.eql(u8, d, t)) {
                in_disc = true;
                break;
            };
            try std.testing.expect(in_cfg and in_disc);
        }
    }
}

test "the arch gate text lists every enabled arch's model types and no other" {
    for (meta.served_model_types) |t| try std.testing.expect(std.mem.indexOf(u8, gate_text, t) != null);
    for (meta.registered_model_types) |t| {
        if (meta.ofModelType(t) == null) try std.testing.expect(std.mem.indexOf(u8, gate_text, t) == null);
    }
}

test "a config type resolves to the arch that parses it and an unknown one to none" {
    try std.testing.expectEqual(@as(?Tag, null), ofConfigType("mistral"));
    try std.testing.expectEqual(@as(?Tag, null), ofConfigType(""));
    for (vtable.all()) |vt| {
        for (vt.config_types) |t| try std.testing.expectEqual(@as(?Tag, vt.tag), ofConfigType(t));
    }
}

test "a text-only config type keeps its arch through tagOf and factsOfType" {
    try std.testing.expectEqual(@as(?Tag, null), tagOfType("mistral"));
    try std.testing.expect(factsOfType("mistral") == null);
    for (vtable.all()) |vt| {
        for (vt.config_types) |t| {
            try std.testing.expectEqual(@as(?Tag, vt.tag), tagOfType(t));
            try std.testing.expect(factsOfType(t) != null);
            const cfg: model.ModelConfig = .{ .model_type = t };
            try std.testing.expectEqual(@as(?Tag, vt.tag), tagOf(&cfg));
        }
    }
}

test "the arch gate text keeps the order its refusal has always listed" {
    if (meta.served_model_types.len != 5) return;
    try std.testing.expectEqualStrings("qwen4_exp, qwen4_moe, deepseek_v41, mistral5, mistral_large5", gate_text);
}

test "guest_model_types lists every enabled guest arch's model types in gate_order regardless of rank gaps" {
    var expected: usize = 0;
    var idx: usize = 0;
    inline for (meta.gate_order) |t| {
        const A = @field(meta.archs, @tagName(t));
        if (A.guest) {
            for (A.model_types) |m| {
                try std.testing.expect(idx < meta.guest_model_types.len);
                try std.testing.expectEqualStrings(m, meta.guest_model_types[idx]);
                idx += 1;
                expected += 1;
            }
        }
    }
    try std.testing.expectEqual(expected, meta.guest_model_types.len);
}

test "every published pack's tag names its bits per weight" {
    for (aliases()) |a| try std.testing.expect(std.math.isFinite(bitsPerWeight(a)));
}

test "a published pack knows whether a smaller pack of its model exists" {
    if (comptime @hasField(Tag, "qwen4")) {
        try std.testing.expectEqual(@as(?bool, false), smallerPack("/models/Qwen3.8-Flash-Next-Sushi-STQ-2bpw"));
        try std.testing.expectEqual(@as(?bool, true), smallerPack("/models/Qwen3.8-Flash-Next-Sushi-STQ-2.75bpw"));
    }
    if (comptime @hasField(Tag, "dsv41")) {
        try std.testing.expectEqual(@as(?bool, false), smallerPack("/models/DeepSeek-V4.1-Flash-1214-Sushi-STQ-1.75bpw/"));
        try std.testing.expectEqual(@as(?bool, true), smallerPack("DeepSeek-V4.1-Flash-1214-Sushi-STQ-2.7bpw"));
    }
    if (comptime @hasField(Tag, "mistral5")) {
        try std.testing.expectEqual(@as(?bool, false), smallerPack("beamster/NemoChonk-Nano-95B-A7B-Preview-Sushi-STQ-2bpw"));
        try std.testing.expectEqual(@as(?bool, true), smallerPack("beamster/NemoChonk-Nano-95B-A7B-Preview-Sushi-STQ-2.75bpw"));
        try std.testing.expectEqual(@as(?bool, true), smallerPack("beamster/NemoChonk-Nano-95B-A7B-Preview-Sushi"));
        try std.testing.expectEqual(@as(?bool, false), smallerPack("beamster/NemoChonk-Flash-422B-A24B-Preview-Sushi-STQ-2.4bpw"));
        try std.testing.expectEqual(@as(?bool, true), smallerPack("beamster/NemoChonk-Flash-422B-A24B-Preview-Sushi"));
    }
    if (comptime @hasField(Tag, "hy4flash")) {
        try std.testing.expectEqual(@as(?bool, false), smallerPack("beamster/Hy4.1-Flash-Sushi-STQ-2.25bpw"));
        try std.testing.expectEqual(@as(?bool, true), smallerPack("beamster/Hy4.1-Flash-Sushi-STQ"));
    }
    try std.testing.expectEqual(@as(?bool, null), smallerPack("/models/My-Own-Quant"));
}

test "inferModelType honors runtime arch registration and omits unregistered arches" {
    vtable.ensureRegistered();
    const tbl: *vtable.Table = @ptrCast(@alignCast(vtable.table_cell.get().load(.acquire).?));
    inline for (meta.infer_rules) |rule| {
        if (comptime meta.has(rule.arch)) {
            var json_buf = std.ArrayList(u8).empty;
            defer json_buf.deinit(std.testing.allocator);
            try json_buf.append(std.testing.allocator, '{');
            for (rule.keys, 0..) |k, i| {
                if (i > 0) try json_buf.append(std.testing.allocator, ',');
                try json_buf.print(std.testing.allocator, "\"{s}\":{{}}", .{k});
            }
            try json_buf.append(std.testing.allocator, '}');
            const parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, json_buf.items, .{});
            defer parsed.deinit();

            // Registered: infers rule.model_type.
            try std.testing.expectEqualStrings(rule.model_type, inferModelType(parsed.value.object).?);

            // Unregistered at runtime (simulating `-Dunits=true -Darchs=<subset>`): returns null.
            const saved_entries = tbl.entries;
            const saved_ordered = tbl.ordered;
            const saved_count = tbl.count;
            defer {
                tbl.entries = saved_entries;
                tbl.ordered = saved_ordered;
                tbl.count = saved_count;
            }
            tbl.entries[@intFromEnum(@field(Tag, rule.arch))] = null;
            var n: usize = 0;
            for (tbl.entries) |opt| {
                if (opt) |vt| {
                    tbl.ordered[n] = vt;
                    n += 1;
                }
            }
            tbl.count = n;
            try std.testing.expectEqual(@as(?[]const u8, null), inferModelType(parsed.value.object));
        }
    }
}

test "trims_pool_per_layer_wide is enabled strictly for arches with per-layer wide trimFreeAbove" {
    for (vtable.all()) |vt| {
        const want = std.mem.eql(u8, vt.name, "mistral5");
        try std.testing.expectEqual(want, vt.config.facts.trims_pool_per_layer_wide);
    }
    const unknown: model.ModelConfig = .{ .model_type = "unknown_dense" };
    try std.testing.expect(!fact(&unknown, "trims_pool_per_layer_wide"));
}
