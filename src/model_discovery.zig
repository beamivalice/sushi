//! Plan 05 — model discovery (Phase 1 minimal).
//!
//! Walks a directory looking for subdirectories that contain `config.json`,
//! treats each as a discoverable model. Used by `--model-dir` to enumerate
//! candidate models for `/v1/models` listing without loading them.
//!
//! v1 scope: discovery + listing only. Request routing still goes to the
//! single `--model` loaded at startup; if the user passes `--model-dir`
//! WITHOUT `--model`, we pick the first discovered model as the loaded one
//! and surface the rest as `loaded:false` siblings.
//!
//! On-demand load + LRU eviction live in plan 05 phases 2-5 and depend on
//! plan 01 Phase 0 (detangling Trunk state).

const arch_packs = @import("arch/config.zig");
const disk_placement = @import("disk_placement.zig");
const FolderId = @import("folder_identity.zig").FolderId;
const std = @import("std");
const test_note = @import("test_note.zig");
const log = @import("log.zig");
const pack_state = @import("pack_state.zig");
// Only the pure JSON contract predicate is referenced — lazy analysis keeps
// dflash.zig's mlx FFI out of this filesystem-only module.
const dflash = @import("dflash.zig");
const model_settings = @import("model_settings.zig");
const mtp = @import("mtp.zig");
const expert_stream_store = @import("expert_stream/store.zig");
const expert_stream_fixtures = @import("expert_stream_fixtures_test.zig");
const ngram_store = @import("ngram_store.zig");
const expert_quant = @import("expert_quant.zig");
const expert_io = @import("expert_io.zig");
const sushi_exl3 = @import("sushi_exl3");
const arch_config = @import("arch/config.zig");
const expectError = @import("test_expect.zig").expectError;

/// Discovery silently skips any subdirectory whose `config.json` declares a `model_type` no served arch lists, so
/// `--model-dir` never picks up a partially-downloaded or unsupported checkpoint that would crash the tokenizer load.
fn isSupportedModelType(model_type: []const u8) bool {
    return arch_config.discovers(model_type);
}

fn factsOf(model_type: []const u8) arch_config.Facts {
    return arch_config.factsOfType(model_type) orelse .{};
}

/// Quantization modes the MLX loader supports. Must stay in sync with
/// `model.zig:QuantMode` (discovery deliberately avoids importing model.zig,
/// which would drag the mlx FFI into this filesystem-only module).
const supported_quant_modes = [_][]const u8{ "affine", "mxfp4", "mxfp8" };

fn isSupportedQuantMode(mode: []const u8) bool {
    for (supported_quant_modes) |m| {
        if (std.mem.eql(u8, mode, m)) return true;
    }
    return false;
}

/// Outcome of reading a candidate's config.json. Discovery treats any
/// non-`.supported` result as "skip this directory."
const ConfigPeek = union(enum) {
    supported: []const u8, // static (`arch_config.discoveredType`)
    unsupported_arch: []const u8, // owned dupe of model_type
    unsupported_quant: []const u8, // owned dupe of quantization.mode
    /// Declares the DFlash config contract — a spec-decode sidecar whatever
    /// its `model_type` says (DFlash2 ships a bare "qwen3" with no embed
    /// weights; registering it as chat dies at cold load).
    drafter,
    missing_or_unparseable,
};

/// Peek at a candidate's `config.json`: classify by `model_type` and
/// `quantization.mode`. Discovery uses this to filter out:
///   - unsupported archs (which crash the tokenizer)
///   - unsupported quantization modes (anything outside
///     `supported_quant_modes` — affine, mxfp4, mxfp8).
///
/// Returned strings are owned by `allocator`; the caller frees them via
/// the helpers in `freeConfigPeek`.
fn openConfigOrParams(io: std.Io, sub: std.Io.Dir) !std.Io.File {
    return sub.openFile(io, "config.json", .{}) catch |err| {
        if (err == error.FileNotFound) return sub.openFile(io, "params.json", .{});
        return err;
    };
}

fn hasConfigOrParams(io: std.Io, sub: std.Io.Dir) bool {
    if (sub.statFile(io, "config.json", .{})) |st| if (st.kind == .file) return true else {} else |_| {}
    if (sub.statFile(io, "params.json", .{})) |st| if (st.kind == .file) return true else {} else |_| {}
    return false;
}

fn peekConfig(io: std.Io, allocator: std.mem.Allocator, dir: std.Io.Dir, entry_name: []const u8) ConfigPeek {
    var sub = dir.openDir(io, entry_name, .{}) catch return .missing_or_unparseable;
    defer sub.close(io);
    var file = openConfigOrParams(io, sub) catch return .missing_or_unparseable;
    defer file.close(io);
    var rbuf: [4096]u8 = undefined;
    var rs = file.reader(io, &rbuf);
    const bytes = rs.interface.allocRemaining(allocator, .limited(4 * 1024 * 1024)) catch return .missing_or_unparseable;
    defer allocator.free(bytes);
    const parsed = std.json.parseFromSlice(std.json.Value, allocator, bytes, .{}) catch return .missing_or_unparseable;
    defer parsed.deinit();
    if (parsed.value != .object) return .missing_or_unparseable;
    const root = parsed.value.object;
    // The DFlash contract outranks model_type: a DFlash2 sidecar is
    // config-indistinguishable from its trunk family without this probe (one
    // predicate, shared with the loader's own detection).
    if (dflash.isDflashConfigJson(root)) return .drafter;
    const mt_str: []const u8 = if (root.get("model_type")) |mt_val| blk: {
        if (mt_val != .string) return .missing_or_unparseable;
        break :blk mt_val.string;
    } else if (root.get("hybrid_layer_pattern") != null and root.get("gdp") != null)
        "mistral5"
    else
        return .missing_or_unparseable;
    const supported = arch_config.discoveredType(mt_str) orelse {
        const dup = allocator.dupe(u8, mt_str) catch return .missing_or_unparseable;
        return .{ .unsupported_arch = dup };
    };
    // Quantization gate: if a model declares a `quantization.mode`, accept
    // only the schemes the loader supports. Models without a quantization
    // block (bf16 / unquantized) pass through.
    if (root.get("quantization")) |q_val| {
        if (q_val == .object) {
            if (q_val.object.get("mode")) |mode_val| {
                if (mode_val == .string and !isSupportedQuantMode(mode_val.string)) {
                    const dup = allocator.dupe(u8, mode_val.string) catch return .missing_or_unparseable;
                    return .{ .unsupported_quant = dup };
                }
            }
        }
    }
    return .{ .supported = supported };
}

/// The set of shard basenames in `model.safetensors.index.json`'s `weight_map`,
/// or null when there is no usable index (single-file packs, media packs).
pub const indexShardSet = disk_placement.indexShardSet;

/// The shards every tensor of which names one of `fragments`, read from the index when `index_usable`, else from each
/// top-level shard's header (the way the Engram reader finds a table); null when there are no fragments. A shard whose
/// header cannot be read is not one. Free with `freeShardSet`.
fn ssdTableShards(io: std.Io, dir: std.Io.Dir, fragments: []const []const u8, index_usable: bool) ?std.StringHashMapUnmanaged(void) {
    if (fragments.len == 0) return null;
    if (!index_usable) return ssdTableShardsByHeader(io, dir, fragments);
    return ssdTableShardsByIndex(io, dir, fragments);
}

fn namesFragment(name: []const u8, fragments: []const []const u8) bool {
    for (fragments) |f| if (std.mem.indexOf(u8, name, f) != null) return true;
    return false;
}

fn ssdTableShardsByHeader(io: std.Io, dir: std.Io.Dir, fragments: []const []const u8) ?std.StringHashMapUnmanaged(void) {
    const a = std.heap.page_allocator;
    var set: std.StringHashMapUnmanaged(void) = .empty;
    var it = dir.iterate();
    while (it.next(io) catch null) |entry| {
        if (entry.kind != .file and entry.kind != .sym_link) continue;
        if (!std.mem.endsWith(u8, entry.name, ".safetensors")) continue;
        var file = dir.openFile(io, entry.name, .{}) catch continue;
        defer file.close(io);
        var header = expert_io.SafetensorsHeader.read(a, file.handle) catch continue;
        defer header.deinit();
        if (header.parsed.value != .object) continue;
        var tensors: usize = 0;
        const only_tables = for (header.parsed.value.object.keys()) |k| {
            if (std.mem.eql(u8, k, "__metadata__")) continue;
            if (!namesFragment(k, fragments)) break false;
            tensors += 1;
        } else tensors > 0;
        if (!only_tables) continue;
        const key = a.dupe(u8, entry.name) catch continue;
        set.put(a, key, {}) catch a.free(key);
    }
    return set;
}

fn ssdTableShardsByIndex(io: std.Io, dir: std.Io.Dir, fragments: []const []const u8) ?std.StringHashMapUnmanaged(void) {
    const a = std.heap.page_allocator;
    const raw = dir.readFileAlloc(io, "model.safetensors.index.json", a, .limited(16 * 1024 * 1024)) catch return null;
    defer a.free(raw);
    var parsed = std.json.parseFromSlice(std.json.Value, a, raw, .{}) catch return null;
    defer parsed.deinit();
    if (parsed.value != .object) return null;
    const wm = parsed.value.object.get("weight_map") orelse return null;
    if (wm != .object) return null;
    var table: std.StringHashMapUnmanaged(bool) = .empty;
    defer table.deinit(a);
    var it = wm.object.iterator();
    while (it.next()) |e| {
        if (e.value_ptr.* != .string) continue;
        const is_table = namesFragment(e.key_ptr.*, fragments);
        const got = table.getOrPut(a, e.value_ptr.string) catch return null;
        got.value_ptr.* = if (got.found_existing) got.value_ptr.* and is_table else is_table;
    }
    var set: std.StringHashMapUnmanaged(void) = .empty;
    var t = table.iterator();
    while (t.next()) |e| {
        if (!e.value_ptr.*) continue;
        const key = a.dupe(u8, e.key_ptr.*) catch continue;
        set.put(a, key, {}) catch a.free(key);
    }
    return set;
}

/// Free a set from `indexShardSet`.
pub const freeShardSet = disk_placement.freeShardSet;

/// The routed-expert layout this index declares, or null when it declares
/// neither. A dense (fused) index must also name every PLE shard; the quantized
/// pack keeps its PLE table in `ngram_table.bin` and has none.
pub fn streamingIndexLayout(allocator: std.mem.Allocator, model_type: []const u8, raw: []const u8, layers: u16, ple_shards: u16) ?expert_quant.Layout {
    return streamingIndexLayoutWithFirstMoe(allocator, model_type, raw, layers, factsOf(model_type).stub_first_moe, ple_shards);
}

fn streamingIndexLayoutRange(allocator: std.mem.Allocator, model_type: []const u8, raw: []const u8, layers: u16, first_moe: u16, last_moe_excl: ?u16, ple_shards: u16) ?expert_quant.Layout {
    const layout = expert_quant.layoutFromIndexJsonRange(allocator, model_type, raw, layers, first_moe, last_moe_excl) orelse return null;
    if (layout != .bf16_fused) return layout;
    if (ple_shards > 0 and !fusedPleShardsComplete(allocator, raw, ple_shards)) return null;
    return layout;
}

fn streamingIndexLayoutWithFirstMoe(allocator: std.mem.Allocator, model_type: []const u8, raw: []const u8, layers: u16, first_moe: u16, ple_shards: u16) ?expert_quant.Layout {
    return streamingIndexLayoutRange(allocator, model_type, raw, layers, first_moe, null, ple_shards);
}

fn fusedPleShardsComplete(allocator: std.mem.Allocator, raw: []const u8, ple_shards: u16) bool {
    const parsed = std.json.parseFromSlice(std.json.Value, allocator, raw, .{}) catch return false;
    defer parsed.deinit();
    if (parsed.value != .object) return false;
    const weight_map_value = parsed.value.object.get("weight_map") orelse return false;
    if (weight_map_value != .object) return false;
    const weight_map = weight_map_value.object;
    const seen = allocator.alloc(bool, ple_shards) catch return false;
    defer allocator.free(seen);
    @memset(seen, false);
    const middle = ".ple.ple_embedding.ngram_embedding.shard_";
    const suffix = ".weight";
    var ple_layer: ?u16 = null;
    var found: usize = 0;
    var it = weight_map.iterator();
    while (it.next()) |entry| {
        const key = entry.key_ptr.*;
        const prefix: []const u8 = if (std.mem.startsWith(u8, key, "model.language_model.layers."))
            "model.language_model.layers."
        else if (std.mem.startsWith(u8, key, "language_model.model.layers."))
            "language_model.model.layers."
        else
            continue;
        if (!std.mem.endsWith(u8, key, suffix)) continue;
        const body = key[prefix.len .. key.len - suffix.len];
        const split = std.mem.indexOf(u8, body, middle) orelse continue;
        const layer = std.fmt.parseInt(u16, body[0..split], 10) catch return false;
        const shard = std.fmt.parseInt(u16, body[split + middle.len ..], 10) catch return false;
        if (shard >= ple_shards or seen[shard] or entry.value_ptr.* != .string) return false;
        if (ple_layer) |known| {
            if (known != layer) return false;
        } else ple_layer = layer;
        seen[shard] = true;
        found += 1;
    }
    return found == ple_shards;
}

pub fn streamingIndexComplete(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8) ?expert_quant.Layout {
    const meta = readStubMeta(io, allocator, model_dir);
    if (!expert_quant.isExpertStreamingArch(meta.modelType())) return null;
    if (!meta.found or meta.num_hidden_layers == 0 or meta.num_experts == 0 or
        meta.hidden_size == 0 or meta.moe_intermediate_size == 0) return null;
    if (meta.num_hidden_layers > std.math.maxInt(u16) or meta.num_experts > std.math.maxInt(u16)) return null;
    const geometry = expert_quant.Geometry{
        .layers = @intCast(meta.num_hidden_layers),
        .experts = @intCast(meta.num_experts),
        .hidden = if (meta.expert_hidden > 0) meta.expert_hidden else meta.hidden_size,
        .intermediate = meta.moe_intermediate_size,
        .first_moe_layer = @intCast(meta.first_moe_layer),
        .last_moe_layer_excl = meta.last_moe_layer_excl,
        .exl3_n = if (meta.expert_quant_rate) |r| r.n else 64,
        .exl3_rates = meta.expert_quant_rates,
        .tile_order = meta.expert_tile_order,
    };
    var dir = std.Io.Dir.openDirAbsolute(io, model_dir, .{}) catch return null;
    defer dir.close(io);
    const raw = dir.readFileAlloc(io, "model.safetensors.index.json", allocator, .limited(64 * 1024 * 1024)) catch |err| switch (err) {
        error.FileNotFound => dir.readFileAlloc(io, "consolidated.safetensors.index.json", allocator, .limited(64 * 1024 * 1024)) catch return null,
        else => return null,
    };
    defer allocator.free(raw);
    const ple_shards: u16 = if (meta.has_ple) meta.split_ngram_parts else 0;
    const layout = streamingIndexLayoutRange(allocator, meta.modelType(), raw, geometry.layers, geometry.first_moe_layer, geometry.last_moe_layer_excl, ple_shards) orelse return null;
    var shards = indexShardSet(io, dir) orelse return null;
    defer freeShardSet(&shards);
    var keys = shards.keyIterator();
    while (keys.next()) |name| {
        const stat = dir.statFile(io, name.*, .{}) catch return null;
        if (stat.kind != .file) return null;
    }
    switch (layout) {
        .bf16_fused => {
            var experts = expert_stream_store.ExpertStore.open(allocator, model_dir, .{
                .layers = geometry.layers,
                .experts = geometry.experts,
                .hidden = geometry.hidden,
                .intermediate = geometry.intermediate,
            }) catch return null;
            experts.deinit();
            if (meta.has_ple) {
                var table = ngram_store.Bf16NgramStore.open(allocator, model_dir) catch return null;
                defer table.deinit();
                if (table.rows == 0 or table.dim == 0) return null;
                if (meta.ple_n_heads > 0 and meta.ple_embed_dim > 0) {
                    if (@as(u64, table.dim) * @as(u64, meta.ple_n_heads) != @as(u64, meta.ple_embed_dim)) return null;
                } else if (table.dim != 160 or table.rows != 320_001_536) {
                    return null;
                }
            }
        },
        .quantized_split => {
            if (meta.has_ple) {
                const has_bf16_shards = (ple_shards == 0 or fusedPleShardsComplete(allocator, raw, ple_shards)) and
                    bf16NgramShardsValid(allocator, model_dir, meta);
                if (!has_bf16_shards) {
                    const stat = dir.statFile(io, "ngram_table.bin", .{}) catch return null;
                    if (stat.kind != .file) return null;
                }
            }
            var experts = expert_quant.QuantStore.open(allocator, model_dir, geometry) catch return null;
            experts.deinit();
        },
        .mxfp4_w12, .mxfp4_w12_ragged, .pair1_w12 => {},
        .bf16_individual, .bf16_split, .fp8_individual, .mxfp4_split, .mxfp4_individual, .mxfp4_w123 => {
            var experts = expert_quant.QuantStore.openForLayout(allocator, model_dir, geometry, layout) catch return null;
            experts.deinit();
        },
        .exl3_k4 => {
            if (meta.has_ple and factsOf(meta.modelType()).expert_source == .language_model_banks) {
                const has_bf16_shards = (ple_shards == 0 or fusedPleShardsComplete(allocator, raw, ple_shards)) and
                    bf16NgramShardsValid(allocator, model_dir, meta);
                if (!has_bf16_shards) {
                    const stat = dir.statFile(io, "ngram_table.bin", .{}) catch return null;
                    if (stat.kind != .file) return null;
                }
            }
            var experts = expert_quant.QuantStore.openForLayout(allocator, model_dir, geometry, layout) catch return null;
            experts.deinit();
        },
    }
    return layout;
}

fn bf16NgramShardsValid(allocator: std.mem.Allocator, model_dir: []const u8, meta: StubMeta) bool {
    var table = ngram_store.Bf16NgramStore.open(allocator, model_dir) catch return false;
    defer table.deinit();
    if (table.rows == 0 or table.dim == 0) return false;
    if (meta.ple_n_heads > 0 and meta.ple_embed_dim > 0) {
        return @as(u64, table.dim) * @as(u64, meta.ple_n_heads) == @as(u64, meta.ple_embed_dim);
    }
    return table.dim == 160 and table.rows == 320_001_536;
}

/// True if `path` names a `.gguf` file or a directory holding one. The engine
/// refuses these by name (`ModelFormatUnsupported`) instead of reading a
/// config.json that is not there.
///
/// Empty / non-absolute paths (e.g. headless boot with no --model) return
/// false — guarded BEFORE `openDirAbsolute`, which ASSERTS the path is
/// absolute (`unreachable` on "") and in ReleaseFast that's UB that
/// miscompiles the caller (see the openDirAbsolute rule in docs/engine-mlx-gotchas.md).
pub fn isGgufModelPath(io: std.Io, path: []const u8) bool {
    if (path.len == 0 or !std.fs.path.isAbsolute(path)) return false;
    if (std.mem.endsWith(u8, path, ".gguf")) return true;
    var dir = std.Io.Dir.openDirAbsolute(io, path, .{ .iterate = true }) catch return false;
    defer dir.close(io);
    var it = dir.iterate();
    while (it.next(io) catch null) |entry| {
        if (!std.mem.endsWith(u8, entry.name, ".gguf")) continue;
        const st = dir.statFile(io, entry.name, .{}) catch continue;
        if (st.kind == .file) return true;
    }
    return false;
}

/// Coarse classification of a model for UX surfaces — the `sushi list`
/// TYPE column and the `run` chat-REPL preflight. Mirrors how serving
/// actually routes the directory (drafter sidecars).
pub const ModelKind = enum {
    chat,
    drafter,
    unsupported,

    /// Short label for the `list` TYPE column.
    pub fn label(self: ModelKind) []const u8 {
        return switch (self) {
            .chat => "chat",
            .drafter => "drafter",
            .unsupported => "unsupported",
        };
    }

    /// Human phrase for refusal messages ("'X' is <describe>").
    pub fn describe(self: ModelKind) []const u8 {
        return switch (self) {
            .chat => "a chat model",
            .drafter => "a speculative-decoding drafter sidecar, not a standalone model (load it via --drafter beside its " ++ arch_packs.dflash_targets_or ++ " target)",
            .unsupported => "an architecture sushi does not support",
        };
    }
};

/// Map a config.json `model_type` to its ModelKind.
pub fn modelKindFromType(model_type: []const u8) ModelKind {
    if (std.mem.endsWith(u8, model_type, "_assistant")) return .drafter;
    if (isSupportedModelType(model_type)) return .chat;
    return .unsupported;
}

/// Classify an ABSOLUTE model dir by config.json's model_type; null when the
/// dir is not model-shaped at all.
pub fn classifyModelPath(io: std.Io, allocator: std.mem.Allocator, abs_path: []const u8) ?ModelKind {
    if (abs_path.len == 0 or !std.fs.path.isAbsolute(abs_path)) return null;
    const trimmed = trimTrailingSlash(abs_path);
    const base = std.fs.path.basename(trimmed);
    const parent = std.fs.path.dirname(trimmed) orelse return null;
    if (base.len == 0 or parent.len == 0) return null;
    var dir = std.Io.Dir.openDirAbsolute(io, parent, .{}) catch return null;
    defer dir.close(io);
    return switch (peekConfig(io, allocator, dir, base)) {
        .missing_or_unparseable => null,
        // Raw model_type still classifies the KIND even when serving would
        // skip it (drafters, vit, ...) — that's exactly what the label is for.
        .unsupported_arch => |mt| blk: {
            defer allocator.free(mt);
            break :blk modelKindFromType(mt);
        },
        .unsupported_quant => |mode| blk: {
            allocator.free(mode);
            break :blk .unsupported;
        },
        .drafter => .drafter,
        .supported => |mt| modelKindFromType(mt),
    };
}

pub const DiscoveredModel = struct {
    /// Model id (subdirectory basename, e.g. "Qwen3.8-Flash-Next-4bit").
    id: []const u8,
    /// Absolute path to the model directory.
    path: []const u8,
    /// The folder's identity: two entries with one are one model.
    folder: FolderId,
    /// Approximate weight size on disk in bytes (sum of *.safetensors). Used
    /// later by eviction; null if scan failed.
    bytes_on_disk: ?u64,
    /// Part of `bytes_on_disk` that comes through symlinked shards whose target is outside the pack folder.
    bytes_linked: u64 = 0,
    /// Every regular file in the folder (the n-gram table included), symlinks at their target's size; null if empty.
    bytes_total: ?u64 = null,
    /// `model_type` peeked from config.json (e.g. "qwen4_exp"), so registry stubs
    /// can advertise arch-derived capabilities before a cold load. Static, never freed.
    model_type: []const u8 = "",
    streaming_index_complete: bool = false,
    /// True when discovered from the opt-in Hugging Face Hub cache root (not from an explicit `--model-dir` / `models_dir`).
    from_hf_cache: bool = false,
    /// Disk presence snapshot recorded during discovery outside any registry mutex.
    has_dir: bool = false,
    has_config: bool = false,
    has_safetensors: bool = false,
};

pub const DiscoveryResult = struct {
    models: []DiscoveredModel,
    allocator: std.mem.Allocator,
    /// The roots this result was scanned from (owned dupes; set by
    /// `discoverModelsMany`). Kept so `ModelRegistry.rescan` can re-walk
    /// them at runtime — models downloaded after boot are invisible to a
    /// boot-only scan.
    roots: []const []const u8 = &.{},

    pub fn deinit(self: *DiscoveryResult) void {
        for (self.models) |*m| {
            self.allocator.free(m.id);
            self.allocator.free(m.path);
        }
        self.allocator.free(self.models);
        if (self.roots.len > 0) {
            for (self.roots) |r| self.allocator.free(r);
            self.allocator.free(self.roots);
        }
    }
};

/// Scan `model_dir` for subdirectories containing `config.json`.
/// Returns DiscoveryResult; caller owns memory via deinit().
/// Symlinks followed; permission errors on individual subdirs skipped silently.
pub fn discoverModels(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8) !DiscoveryResult {
    var dir = std.Io.Dir.openDirAbsolute(io, model_dir, .{ .iterate = true }) catch |err| {
        return err;
    };
    defer dir.close(io);
    return discoverModelsInDir(io, allocator, dir, model_dir);
}

/// Inputs to `resolveHfHubCacheRoot`; separated from `std.c.getenv` so tests never mutate process env.
pub const HfCacheEnv = struct {
    hf_hub_cache: ?[]const u8 = null,
    hf_home: ?[]const u8 = null,
    xdg_cache_home: ?[]const u8 = null,
    home: ?[]const u8 = null,
};

fn expandEnvDir(allocator: std.mem.Allocator, raw: []const u8, home: ?[]const u8) !?[]u8 {
    const trimmed = trimTrailingSlash(raw);
    if (trimmed.len == 0) return null;
    if (std.fs.path.isAbsolute(trimmed)) return try allocator.dupe(u8, trimmed);
    if (home) |h| {
        const h_trim = trimTrailingSlash(h);
        if (h_trim.len > 0 and std.fs.path.isAbsolute(h_trim)) {
            if (std.mem.eql(u8, trimmed, "~")) return try allocator.dupe(u8, h_trim);
            if (std.mem.startsWith(u8, trimmed, "~/")) {
                return try std.fmt.allocPrint(allocator, "{s}/{s}", .{ h_trim, trimmed[2..] });
            }
        }
    }
    return null;
}

/// Resolve the Hugging Face Hub cache directory following `huggingface_hub` precedence:
///   HF_HUB_CACHE -> $HF_HOME/hub -> $XDG_CACHE_HOME/huggingface/hub -> $HOME/.cache/huggingface/hub
/// Returns null if no absolute path can be resolved. Caller frees the returned slice.
pub fn resolveHfHubCacheRoot(allocator: std.mem.Allocator, env: HfCacheEnv) !?[]u8 {
    if (env.hf_hub_cache) |v| if (v.len > 0) {
        return try expandEnvDir(allocator, v, env.home);
    };
    if (env.hf_home) |v| if (v.len > 0) {
        const base = (try expandEnvDir(allocator, v, env.home)) orelse return null;
        defer allocator.free(base);
        return try std.fmt.allocPrint(allocator, "{s}/hub", .{base});
    };
    if (env.xdg_cache_home) |v| if (v.len > 0) {
        // Per the XDG Base Directory Specification, a relative XDG_CACHE_HOME is ignored in favor of $HOME/.cache.
        if (try expandEnvDir(allocator, v, env.home)) |base| {
            defer allocator.free(base);
            return try std.fmt.allocPrint(allocator, "{s}/huggingface/hub", .{base});
        }
    };
    if (env.home) |h| if (h.len > 0 and std.fs.path.isAbsolute(h)) {
        return try std.fmt.allocPrint(allocator, "{s}/.cache/huggingface/hub", .{trimTrailingSlash(h)});
    };
    return null;
}

fn readHfCacheEnv() HfCacheEnv {
    return .{
        .hf_hub_cache = if (std.c.getenv("HF_HUB_CACHE")) |p| std.mem.span(p) else null,
        .hf_home = if (std.c.getenv("HF_HOME")) |p| std.mem.span(p) else null,
        .xdg_cache_home = if (std.c.getenv("XDG_CACHE_HOME")) |p| std.mem.span(p) else null,
        .home = if (std.c.getenv("HOME")) |p| std.mem.span(p) else null,
    };
}

/// Resolve the Hugging Face Hub cache directory from the process environment. Caller frees.
pub fn hfHubCacheRoot(allocator: std.mem.Allocator) !?[]u8 {
    return resolveHfHubCacheRoot(allocator, readHfCacheEnv());
}

const hf_models_prefix = "models--";

/// Decode a Hugging Face cache folder name (`models--<org>--<repo>` or `models--<repo>`) into `<org>/<repo>`
/// (replacing only the first `--` after `models--`, so repo names containing `--` stay intact).
pub fn parseHfCacheRepoName(buf: []u8, dir_name: []const u8) ?[]const u8 {
    if (!std.mem.startsWith(u8, dir_name, hf_models_prefix)) return null;
    const rest = dir_name[hf_models_prefix.len..];
    if (rest.len == 0 or std.mem.indexOfScalar(u8, rest, '/') != null) return null;
    if (std.mem.indexOf(u8, rest, "--")) |sep| {
        const org = rest[0..sep];
        const repo = rest[sep + 2 ..];
        if (org.len == 0 or repo.len == 0) return null;
        if (std.mem.eql(u8, org, ".") or std.mem.eql(u8, org, "..")) return null;
        if (std.mem.eql(u8, repo, ".") or std.mem.eql(u8, repo, "..")) return null;
        return std.fmt.bufPrint(buf, "{s}/{s}", .{ org, repo }) catch null;
    }
    if (std.mem.eql(u8, rest, ".") or std.mem.eql(u8, rest, "..")) return null;
    return std.fmt.bufPrint(buf, "{s}", .{rest}) catch null;
}

/// Encode a Hugging Face repo id (`<org>/<repo>` or `<repo>`) into its HF cache directory name (`models--...`).
pub fn hfCacheDirName(buf: []u8, repo: []const u8) ?[]const u8 {
    if (repo.len == 0) return null;
    if (std.mem.indexOfScalar(u8, repo, '/')) |slash| {
        const org = repo[0..slash];
        const name = repo[slash + 1 ..];
        if (org.len == 0 or name.len == 0 or std.mem.indexOfScalar(u8, name, '/') != null) return null;
        if (std.mem.eql(u8, org, ".") or std.mem.eql(u8, org, "..")) return null;
        if (std.mem.eql(u8, name, ".") or std.mem.eql(u8, name, "..")) return null;
        return std.fmt.bufPrint(buf, "{s}{s}--{s}", .{ hf_models_prefix, org, name }) catch null;
    }
    if (std.mem.eql(u8, repo, ".") or std.mem.eql(u8, repo, "..")) return null;
    return std.fmt.bufPrint(buf, "{s}{s}", .{ hf_models_prefix, repo }) catch null;
}

fn isSafeRevName(rev: []const u8) bool {
    if (rev.len == 0) return false;
    if (std.mem.eql(u8, rev, ".") or std.mem.eql(u8, rev, "..")) return false;
    return std.mem.indexOfAny(u8, rev, "/\\\x00") == null;
}

fn readRefMain(io: std.Io, repo_dir: std.Io.Dir, buf: *[256]u8) ?[]const u8 {
    var file = repo_dir.openFile(io, "refs/main", .{}) catch return null;
    defer file.close(io);
    var rbuf: [256]u8 = undefined;
    var rs = file.reader(io, &rbuf);
    const n = rs.interface.readSliceShort(buf) catch return null;
    const trimmed = std.mem.trim(u8, buf[0..n], " \t\r\n");
    return if (isSafeRevName(trimmed)) trimmed else null;
}

fn snapshotHasConfig(io: std.Io, snaps: std.Io.Dir, rev: []const u8) bool {
    var sub = snaps.openDir(io, rev, .{}) catch return false;
    defer sub.close(io);
    return hasConfigOrParams(io, sub);
}

fn isLoadableSnapshot(io: std.Io, snaps: std.Io.Dir, rev: []const u8) bool {
    var sub = snaps.openDir(io, rev, .{ .iterate = true }) catch return false;
    defer sub.close(io);
    if (!hasConfigOrParams(io, sub)) return false;
    return pack_state.ofDir(io, sub, rev).loadable();
}

/// Choose the snapshot revision under `models--<org>--<repo>/snapshots/`:
///   1. `refs/main` when it names a loadable snapshot;
///   2. else the newest loadable snapshot by mtime (tie-broken by rev name descending);
///   3. else `refs/main` if it names an existing snapshot with `config.json` (so discovery logs why it was skipped).
fn resolveHfSnapshot(io: std.Io, allocator: std.mem.Allocator, repo_dir: std.Io.Dir) !?[]u8 {
    var snaps = repo_dir.openDir(io, "snapshots", .{ .iterate = true }) catch return null;
    defer snaps.close(io);

    var main_buf: [256]u8 = undefined;
    const main_rev = readRefMain(io, repo_dir, &main_buf);
    if (main_rev) |rev| {
        if (isLoadableSnapshot(io, snaps, rev)) return try allocator.dupe(u8, rev);
    }

    var best_name_buf: [256]u8 = undefined;
    var best_len: usize = 0;
    var best_mtime: i128 = std.math.minInt(i128);
    var it = snaps.iterate();
    while (it.next(io) catch null) |entry| {
        if (entry.kind != .directory and entry.kind != .sym_link) continue;
        if (entry.name.len == 0 or entry.name[0] == '.' or entry.name.len > best_name_buf.len) continue;
        if (!isSafeRevName(entry.name)) continue;
        if (!isLoadableSnapshot(io, snaps, entry.name)) continue;
        const st = snaps.statFile(io, entry.name, .{}) catch continue;
        const mt: i128 = st.mtime.nanoseconds;
        const better = best_len == 0 or mt > best_mtime or (mt == best_mtime and std.mem.order(u8, entry.name, best_name_buf[0..best_len]) == .gt);
        if (better) {
            @memcpy(best_name_buf[0..entry.name.len], entry.name);
            best_len = entry.name.len;
            best_mtime = mt;
        }
    }
    if (best_len > 0) return try allocator.dupe(u8, best_name_buf[0..best_len]);
    if (main_rev) |rev| {
        if (snapshotHasConfig(io, snaps, rev)) return try allocator.dupe(u8, rev);
    }
    return null;
}

/// Path to a loadable Hugging Face cache snapshot for `repo` (`<org>/<name>`) under `hub_root`, or null.
/// Caller frees the returned path.
pub fn hfCachePackPath(io: std.Io, allocator: std.mem.Allocator, hub_root: []const u8, repo: []const u8) ?[]u8 {
    if (hub_root.len == 0 or !std.fs.path.isAbsolute(hub_root)) return null;
    var dir_name_buf: [512]u8 = undefined;
    const dir_name = hfCacheDirName(&dir_name_buf, repo) orelse return null;
    var root = std.Io.Dir.openDirAbsolute(io, hub_root, .{}) catch return null;
    defer root.close(io);
    var repo_dir = root.openDir(io, dir_name, .{}) catch return null;
    defer repo_dir.close(io);
    const rev = (resolveHfSnapshot(io, allocator, repo_dir) catch return null) orelse return null;
    defer allocator.free(rev);
    var snaps = repo_dir.openDir(io, "snapshots", .{}) catch return null;
    defer snaps.close(io);
    if (!isLoadableSnapshot(io, snaps, rev)) return null;
    return std.fmt.allocPrint(allocator, "{s}/{s}/snapshots/{s}", .{ trimTrailingSlash(hub_root), dir_name, rev }) catch null;
}

/// Resolve `repo` in the environment's Hugging Face Hub cache, or null if absent or not loadable. Caller frees.
pub fn hfCachePackPathFromEnv(io: std.Io, allocator: std.mem.Allocator, repo: []const u8) ?[]u8 {
    const hub = (hfHubCacheRoot(allocator) catch return null) orelse return null;
    defer allocator.free(hub);
    return hfCachePackPath(io, allocator, hub, repo);
}

/// The default models folder (and default HF Hub cache) are scanned whether or not they exist; a user who never
/// pulled a pack or used `hf` has none, and a warning would blame a `--model-dir` they did not pass.
fn isUnusedDefaultRoot(root: []const u8, err: anyerror, home: []const u8) bool {
    return isUnusedDefaultRootWithEnv(root, err, .{ .home = if (home.len > 0) home else null });
}

fn isUnusedDefaultRootWithEnv(root: []const u8, err: anyerror, env: HfCacheEnv) bool {
    if (err != error.FileNotFound) return false;
    if (env.home) |home| {
        if (home.len > 0 and std.mem.startsWith(u8, root, home) and std.mem.eql(u8, root[home.len..], "/.sushi/models")) {
            return true;
        }
    }
    var buf: [std.fs.max_path_bytes + 64]u8 = undefined;
    var fba = std.heap.FixedBufferAllocator.init(&buf);
    if (resolveHfHubCacheRoot(fba.allocator(), env) catch null) |hf_root| {
        if (std.mem.eql(u8, trimTrailingSlash(root), trimTrailingSlash(hf_root))) return true;
    }
    return false;
}

/// Scan several roots and merge them into ONE result, first-root-wins on a
/// repeated id.
///
/// De-dup is load-bearing, not tidiness: `registerStubWithArch` answers
/// `error.DuplicateId` and `ModelRegistry.registerDiscovered` does `try`, so
/// two roots holding the same `org/name` would fail the whole registry init —
/// the server would not start. First wins because the caller orders the roots
/// and the first is where downloads land, so a stale copy on a second disk must
/// never shadow the live one.
///
/// A root that cannot be opened is SKIPPED with a warning rather than failing:
/// the second folder can live on an external drive, and unplugging it must not
/// stop the server serving everything else.
pub fn discoverModelsMany(io: std.Io, allocator: std.mem.Allocator, roots: []const []const u8) !DiscoveryResult {
    return discoverModelsWithHf(io, allocator, roots, null);
}

fn mergeRoot(io: std.Io, allocator: std.mem.Allocator, merged: *std.ArrayList(DiscoveredModel), root: []const u8, mark_hf_cache: bool) !void {
    const one = discoverModels(io, allocator, root) catch |err| {
        if (isUnusedDefaultRootWithEnv(root, err, readHfCacheEnv())) {
            log.debug("models folder {s} does not exist yet\n", .{root});
        } else {
            log.warn("--model-dir scan failed ({s}): {s}\n", .{ root, @errorName(err) });
        }
        return;
    };
    // Transfer ownership per model, freeing only the ones we drop — the
    // whole result's `deinit` would free the strings we just handed over.
    defer allocator.free(one.models);
    var idx: usize = 0;
    errdefer for (one.models[idx..]) |rem| {
        allocator.free(rem.id);
        allocator.free(rem.path);
    };
    for (one.models) |entry| {
        var m = entry;
        if (mark_hf_cache) m.from_hf_cache = true;
        var dup = false;
        for (merged.items) |seen| {
            if (std.mem.eql(u8, seen.id, m.id) or seen.folder.eql(&m.folder)) {
                dup = true;
                break;
            }
        }
        if (dup) {
            log.warn("[discovery] {s}: already found (same id or folder) in an earlier --model-dir, skipping {s}\n", .{ m.id, m.path });
            allocator.free(m.id);
            allocator.free(m.path);
            idx += 1;
            continue;
        }
        try merged.append(allocator, m);
        idx += 1;
    }
}

/// Scan `roots` (kept in `DiscoveryResult.roots` for subsequent rescans) and, when `hf_root` is non-null and not
/// already listed in `roots`, also scan the Hugging Face Hub cache at `hf_root` (marking its models `from_hf_cache = true`).
pub fn discoverModelsWithHf(io: std.Io, allocator: std.mem.Allocator, roots: []const []const u8, hf_root: ?[]const u8) !DiscoveryResult {
    // Dupe only `roots` so `DiscoveryResult.roots` holds the models_dir boot roots, never the toggled HF cache root.
    var roots_owned: []const []const u8 = &.{};
    if (roots.len > 0) {
        const dupes = try allocator.alloc([]const u8, roots.len);
        var done: usize = 0;
        errdefer {
            for (dupes[0..done]) |r| allocator.free(r);
            allocator.free(dupes);
        }
        for (roots) |r| {
            dupes[done] = try allocator.dupe(u8, r);
            done += 1;
        }
        roots_owned = dupes;
    }
    errdefer if (roots_owned.len > 0) {
        for (roots_owned) |r| allocator.free(r);
        allocator.free(roots_owned);
    };

    var merged = std.ArrayList(DiscoveredModel).empty;
    errdefer {
        for (merged.items) |*m| {
            allocator.free(m.id);
            allocator.free(m.path);
        }
        merged.deinit(allocator);
    }

    for (roots) |root| {
        try mergeRoot(io, allocator, &merged, root, false);
    }
    if (hf_root) |hf| {
        const hf_trim = trimTrailingSlash(hf);
        var already_root = false;
        for (roots) |r| {
            if (std.mem.eql(u8, trimTrailingSlash(r), hf_trim)) {
                already_root = true;
                break;
            }
        }
        if (!already_root) try mergeRoot(io, allocator, &merged, hf, true);
    }

    return .{ .models = try merged.toOwnedSlice(allocator), .allocator = allocator, .roots = roots_owned };
}

/// Folder names that hold the repo's tiny test models (`${SUSHI_MODELS_DIR}/tiny-models/<name>`,
/// and the legacy `${SUSHI_MODELS_DIR}/test-fixtures/<name>` folder).
const fixtures_dir_names = [_][]const u8{ "tiny-models", "test-fixtures" };

/// True when `name` is one of the repo's test-fixture folder names (`tiny-models`, `test-fixtures`).
pub fn isFixturesDirName(name: []const u8) bool {
    for (fixtures_dir_names) |fixture_name| {
        if (std.mem.eql(u8, name, fixture_name)) return true;
    }
    return false;
}

/// A folder met BELOW a root that discovery never lists: dot folders and the test fixtures.
/// A root the user names is not asked, so `--model-dir .../tiny-models` and `--model-dir .../test-fixtures` still list them.
fn skipsBelowRoot(name: []const u8, root: []const u8) bool {
    if (name.len == 0 or name[0] == '.') return true;
    if (isFixturesDirName(name)) {
        log.debug("[discovery] skip {s} under {s}: tiny test models are not models to serve\n", .{ name, root });
        return true;
    }
    return false;
}

/// Core scan over an already-open root. Three layouts are recognized:
///   <root>/<model>/config.json                            → id "<model>"
///   <root>/<org>/<model>/config.json                      → id "<org>/<model>"
///   <root>/models--<org>--<model>/snapshots/<rev>/config.json → id "<org>/<model>"
/// The second is the layout `~/.sushi/models` uses (`sushi pull` / Downloads);
/// the third is the Hugging Face Hub cache layout (`~/.cache/huggingface/hub`).
pub fn discoverModelsInDir(io: std.Io, allocator: std.mem.Allocator, dir: std.Io.Dir, model_dir: []const u8) !DiscoveryResult {
    var found = std.ArrayList(DiscoveredModel).empty;
    errdefer {
        for (found.items) |*m| {
            allocator.free(m.id);
            allocator.free(m.path);
        }
        found.deinit(allocator);
    }

    var iter = dir.iterate();
    while (try iter.next(io)) |entry| {
        if (entry.kind != .directory and entry.kind != .sym_link) continue;
        if (skipsBelowRoot(entry.name, model_dir)) continue;

        const is_model_dir = try tryAddModel(io, allocator, dir, entry.name, "", model_dir, &found);
        if (is_model_dir) continue;

        if (try tryAddHfCacheModel(io, allocator, dir, entry.name, model_dir, &found)) continue;

        // No config.json at this level — maybe an org dir (org/repo layout).
        var org = dir.openDir(io, entry.name, .{ .iterate = true }) catch continue;
        defer org.close(io);
        var org_iter = org.iterate();
        while (org_iter.next(io) catch null) |org_entry| {
            if (org_entry.kind != .directory and org_entry.kind != .sym_link) continue;
            if (skipsBelowRoot(org_entry.name, model_dir)) continue;
            _ = try tryAddModel(io, allocator, org, org_entry.name, entry.name, model_dir, &found);
        }
    }

    // Stable order: by id ascending, so listing is deterministic.
    std.sort.pdq(DiscoveredModel, found.items, {}, lessThanById);

    return .{
        .models = try found.toOwnedSlice(allocator),
        .allocator = allocator,
    };
}

const ModelCheck = union(enum) {
    not_model,
    skipped,
    accepted: []const u8,
};

fn checkModelDir(
    io: std.Io,
    allocator: std.mem.Allocator,
    parent: std.Io.Dir,
    leaf_name: []const u8,
    sub: std.Io.Dir,
    log_name: []const u8,
) ModelCheck {
    const has_config = hasConfigOrParams(io, sub);
    if (!has_config) return .not_model;
    const state = pack_state.ofDir(io, sub, log_name);
    if (!state.loadable()) {
        log.info("[discovery] skip {s}: {s}\n", .{ log_name, state.reason() });
        return .skipped;
    }

    // Filter by supported model_type AND quantization scheme. Catches:
    //   - partially-downloaded checkpoints (missing/garbage config)
    //   - unsupported arches
    //   - unsupported quants (modes outside supported_quant_modes)
    // before they reach the tokenizer/weight loaders.
    return switch (peekConfig(io, allocator, parent, leaf_name)) {
        .missing_or_unparseable => {
            log.info("[discovery] skip {s}: config.json missing or unparseable\n", .{log_name});
            return .skipped;
        },
        .unsupported_arch => |mt| {
            defer allocator.free(mt);
            log.info("[discovery] skip {s}: unsupported model_type '{s}'\n", .{ log_name, mt });
            return .skipped;
        },
        .unsupported_quant => |mode| {
            defer allocator.free(mode);
            log.info("[discovery] skip {s}: unsupported quantization mode '{s}' (supported: affine, mxfp4, mxfp8)\n", .{ log_name, mode });
            return .skipped;
        },
        .drafter => {
            log.info("[discovery] skip {s}: DFlash drafter sidecar, not a standalone model\n", .{log_name});
            return .skipped;
        },
        .supported => |mt| .{ .accepted = mt },
    };
}

fn appendDiscoveredModel(
    io: std.Io,
    allocator: std.mem.Allocator,
    sub: std.Io.Dir,
    model_type: []const u8,
    id: []u8,
    path: []u8,
    found: *std.ArrayList(DiscoveredModel),
) !void {
    errdefer allocator.free(id);
    errdefer allocator.free(path);
    const folder = try FolderId.of(io, path);
    for (found.items) |seen| {
        if (std.mem.eql(u8, seen.id, id) or seen.folder.eql(&folder)) {
            allocator.free(id);
            allocator.free(path);
            return;
        }
    }
    const weights = weightBytes(io, sub, model_type);
    const streaming_index_complete = expert_quant.isExpertStreamingArch(model_type) and
        streamingIndexComplete(io, allocator, path) != null;
    const total = folderBytes(io, sub, 3);
    const has_st = weights.bytes != null or hasAnySafetensorsFile(io, sub);
    try found.append(allocator, .{
        .id = id,
        .path = path,
        .folder = folder,
        .bytes_on_disk = weights.bytes,
        .bytes_linked = weights.linked,
        .bytes_total = if (total > 0) total else null,
        .model_type = model_type,
        .streaming_index_complete = streaming_index_complete,
        .has_dir = true,
        .has_config = true,
        .has_safetensors = has_st,
    });
}

fn hasAnySafetensorsFile(io: std.Io, dir: std.Io.Dir) bool {
    var it = dir.iterate();
    while (it.next(io) catch null) |ent| {
        if (!std.mem.endsWith(u8, ent.name, ".safetensors")) continue;
        const st = dir.statFile(io, ent.name, .{}) catch continue;
        if (st.kind == .file) return true;
    }
    return false;
}

/// Inspect `parent/<name>` as a model-dir candidate; append to `found` if
/// it holds a supported config.json. Returns true when the dir was
/// model-shaped (config.json present — even if unsupported), so callers know
/// not to descend into it looking for an org layout.
fn tryAddModel(
    io: std.Io,
    allocator: std.mem.Allocator,
    parent: std.Io.Dir,
    name: []const u8,
    id_prefix: []const u8,
    model_dir: []const u8,
    found: *std.ArrayList(DiscoveredModel),
) !bool {
    var sub = parent.openDir(io, name, .{ .iterate = true }) catch return false;
    defer sub.close(io);

    const model_type = switch (checkModelDir(io, allocator, parent, name, sub, name)) {
        .not_model => return false,
        .skipped => return true,
        .accepted => |mt| mt,
    };

    const id = if (id_prefix.len > 0)
        try std.fmt.allocPrint(allocator, "{s}/{s}", .{ id_prefix, name })
    else
        try allocator.dupe(u8, name);
    const path = (if (id_prefix.len > 0)
        std.fmt.allocPrint(allocator, "{s}/{s}/{s}", .{ trimTrailingSlash(model_dir), id_prefix, name })
    else
        std.fmt.allocPrint(allocator, "{s}/{s}", .{ trimTrailingSlash(model_dir), name })) catch |err| {
        allocator.free(id);
        return err;
    };
    try appendDiscoveredModel(io, allocator, sub, model_type, id, path, found);
    return true;
}

/// Inspect `<root>/models--<org>--<repo>/snapshots/<rev>` (the Hugging Face Hub cache layout).
/// Returns true whenever `entry_name` is a Hugging Face cache dir (`models--*`, `datasets--*`, `spaces--*`) so the
/// caller never wastes syscalls descending into `blobs/`, `refs/`, or non-model HF caches.
fn tryAddHfCacheModel(
    io: std.Io,
    allocator: std.mem.Allocator,
    root_dir: std.Io.Dir,
    entry_name: []const u8,
    model_dir: []const u8,
    found: *std.ArrayList(DiscoveredModel),
) !bool {
    if (std.mem.startsWith(u8, entry_name, "datasets--") or std.mem.startsWith(u8, entry_name, "spaces--")) return true;
    var id_buf: [512]u8 = undefined;
    const id_text = parseHfCacheRepoName(&id_buf, entry_name) orelse return std.mem.startsWith(u8, entry_name, hf_models_prefix);
    var repo_dir = root_dir.openDir(io, entry_name, .{}) catch return true;
    defer repo_dir.close(io);
    const rev = (try resolveHfSnapshot(io, allocator, repo_dir)) orelse return true;
    defer allocator.free(rev);
    var snaps = repo_dir.openDir(io, "snapshots", .{}) catch return true;
    defer snaps.close(io);
    var sub = snaps.openDir(io, rev, .{ .iterate = true }) catch return true;
    defer sub.close(io);

    const model_type = switch (checkModelDir(io, allocator, snaps, rev, sub, id_text)) {
        .not_model, .skipped => return true,
        .accepted => |mt| mt,
    };

    const id = try allocator.dupe(u8, id_text);
    const path = std.fmt.allocPrint(allocator, "{s}/{s}/snapshots/{s}", .{ trimTrailingSlash(model_dir), entry_name, rev }) catch |err| {
        allocator.free(id);
        return err;
    };
    try appendDiscoveredModel(io, allocator, sub, model_type, id, path, found);
    return true;
}

fn trimTrailingSlash(s: []const u8) []const u8 {
    var p = s;
    while (p.len > 0 and p[p.len - 1] == '/') p = p[0 .. p.len - 1];
    return p;
}

pub const ProbeResult = struct {
    /// The supported model_type, static.
    model_type: []const u8,
    /// Sum of *.safetensors bytes; null if the scan failed.
    bytes_on_disk: ?u64,
    bytes_linked: u64 = 0,
    bytes_total: ?u64 = null,
};

/// Sum of every regular file under `dir`, a symlinked file at its target's size; folders are walked a few levels deep.
fn folderBytes(io: std.Io, dir: std.Io.Dir, depth: u8) u64 {
    var total: u64 = 0;
    var it = dir.iterate();
    while (it.next(io) catch null) |entry| {
        switch (entry.kind) {
            .file, .sym_link => {
                const st = dir.statFile(io, entry.name, .{}) catch continue;
                if (st.kind == .file) total += @intCast(st.size);
            },
            .directory => if (depth > 0) {
                var sub = dir.openDir(io, entry.name, .{ .iterate = true }) catch continue;
                defer sub.close(io);
                total += folderBytes(io, sub, depth - 1);
            },
            else => {},
        }
    }
    return total;
}

/// A symlinked file's size when its target lies outside `dir`, else 0.
fn linkedOutside(io: std.Io, dir: std.Io.Dir, entry: std.Io.Dir.Entry, size: u64) u64 {
    if (entry.kind != .sym_link) return 0;
    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    var target_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root_len = dir.realPath(io, &root_buf) catch return 0;
    const target_len = dir.realPathFile(io, entry.name, &target_buf) catch return 0;
    const root = root_buf[0..root_len];
    const target = target_buf[0..target_len];
    const inside = target.len > root.len and std.mem.startsWith(u8, target, root) and target[root.len] == '/';
    return if (inside) 0 else size;
}

/// The weight bytes of the model folder `dir`: what the loader reads, the shards `model.safetensors.index.json` names
/// (every `*.safetensors` when there is no usable index), less a shard holding only tables the arch reads from the SSD
/// (`Facts.ssd_tables`). The one count discovery, register-by-path and a refresh share.
fn weightBytes(io: std.Io, dir: std.Io.Dir, model_type: []const u8) struct { bytes: ?u64, linked: u64 } {
    var bytes: u64 = 0;
    var linked: u64 = 0;
    var found = false;
    var referenced = indexShardSet(io, dir);
    defer if (referenced) |*r| freeShardSet(r);
    var ssd_only = ssdTableShards(io, dir, factsOf(model_type).ssd_tables, referenced != null);
    defer if (ssd_only) |*r| freeShardSet(r);
    var it = dir.iterate();
    while (it.next(io) catch null) |entry| {
        if (entry.kind != .file and entry.kind != .sym_link) continue;
        if (!std.mem.endsWith(u8, entry.name, ".safetensors")) continue;
        if (referenced) |r| if (!r.contains(entry.name)) continue;
        if (ssd_only) |r| if (r.contains(entry.name)) continue;
        const st = dir.statFile(io, entry.name, .{}) catch continue;
        if (st.kind != .file) continue;
        bytes += @intCast(st.size);
        linked += linkedOutside(io, dir, entry, @intCast(st.size));
        found = true;
    }
    return .{ .bytes = if (found) bytes else null, .linked = linked };
}

/// Validate an arbitrary absolute model directory the way discovery would
/// (config.json present, supported model_type and quant mode) and report its
/// weight bytes. Used by /v1/load-model's register-by-path branch for models
/// OUTSIDE the --model-dir scan — e.g. a pack in the app's download root,
/// whichever org dir the chat model came from.
pub fn probeModelDir(io: std.Io, allocator: std.mem.Allocator, abs_path: []const u8) !ProbeResult {
    const trimmed = trimTrailingSlash(abs_path);
    const base = std.fs.path.basename(trimmed);
    const parent = std.fs.path.dirname(trimmed) orelse return error.InvalidModelPath;
    if (base.len == 0 or parent.len == 0) return error.InvalidModelPath;

    var dir = std.Io.Dir.openDirAbsolute(io, parent, .{}) catch return error.ModelDirNotFound;
    defer dir.close(io);

    const model_type: []const u8 = switch (peekConfig(io, allocator, dir, base)) {
        .missing_or_unparseable => return error.ModelDirNotFound,
        .unsupported_arch => |mt| {
            allocator.free(mt);
            return error.UnsupportedArch;
        },
        .unsupported_quant => |mode| {
            allocator.free(mode);
            return error.UnsupportedQuantMode;
        },
        .drafter => return error.UnsupportedArch,
        .supported => |mt| mt,
    };
    var sub = dir.openDir(io, base, .{ .iterate = true }) catch return .{ .model_type = model_type, .bytes_on_disk = null };
    defer sub.close(io);
    const weights = weightBytes(io, sub, model_type);
    const total = folderBytes(io, sub, 3);
    return .{ .model_type = model_type, .bytes_on_disk = weights.bytes, .bytes_linked = weights.linked, .bytes_total = if (total > 0) total else null };
}

/// Metadata an `unloaded` stub can advertise via `/v1/models` without faulting
/// in weights — all sourced from `config.json` (+ chat-template presence). Lets
/// clients see context window, dims, MoE-ness, and capabilities (tools/vision)
/// before a cold load. `found=false` means config.json couldn't be read/parsed.
/// The RoPE a config.json declares by itself, before any setting or launch flag.
pub const RopeFacts = struct {
    /// The window a YaRN factor extends from: the declared original window of a YaRN config, else its own.
    native: u32 = 0,
    window: u32 = 0,
    yarn: bool = false,
    factor: f32 = 0,

    /// The window the config serves by itself, as `ModelConfig.contextCap` derives it.
    pub fn cap(self: RopeFacts) u32 {
        if (!self.yarn or self.factor <= 0) return self.window;
        const scaled: f64 = @floor(@as(f64, @floatFromInt(self.native)) * self.factor);
        const widened: u32 = if (scaled >= @as(f64, @floatFromInt(std.math.maxInt(u32)))) std.math.maxInt(u32) else @intFromFloat(scaled);
        return if (self.window == 0) widened else @min(widened, self.window);
    }
};

/// `cfg` is the text block (`text_config`, else the root).
pub fn ropeFacts(cfg: std.json.ObjectMap) RopeFacts {
    var out: RopeFacts = .{ .window = jsonU32(cfg, "max_position_embeddings") };
    out.native = out.window;
    const rp = cfg.get("rope_parameters") orelse return out;
    if (rp != .object) return out;
    const t = rp.object.get("rope_type") orelse return out;
    if (t != .string or !std.mem.eql(u8, t.string, "yarn")) return out;
    out.yarn = true;
    if (rp.object.get("factor")) |f| out.factor = switch (f) {
        .integer => |i| @floatFromInt(i),
        .float => |x| @floatCast(x),
        else => 0,
    };
    const orig = jsonU32(rp.object, "original_max_position_embeddings");
    if (orig > 0) out.native = orig;
    return out;
}

/// The RoPE of the config.json at `abs_path`; `native` 0 when it cannot be read.
pub fn readRopeFacts(io: std.Io, allocator: std.mem.Allocator, abs_path: []const u8) RopeFacts {
    const trimmed = trimTrailingSlash(abs_path);
    const path = std.fmt.allocPrint(allocator, "{s}/config.json", .{trimmed}) catch return .{};
    defer allocator.free(path);
    const bytes = std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(4 * 1024 * 1024)) catch blk: {
        const ppath = std.fmt.allocPrint(allocator, "{s}/params.json", .{trimmed}) catch return .{};
        defer allocator.free(ppath);
        break :blk std.Io.Dir.cwd().readFileAlloc(io, ppath, allocator, .limited(4 * 1024 * 1024)) catch return .{};
    };
    defer allocator.free(bytes);
    const parsed = std.json.parseFromSlice(std.json.Value, allocator, bytes, .{}) catch return .{};
    defer parsed.deinit();
    if (parsed.value != .object) return .{};
    const root = parsed.value.object;
    const text = if (root.get("text_config")) |tc| (if (tc == .object) tc.object else root) else root;
    return ropeFacts(text);
}

pub const StubMeta = struct {
    rope: RopeFacts = .{},
    found: bool = false,
    engram_geometry: @import("arch/flags.zig").CacheGeometry = .{},
    engram_kind: @import("arch/flags.zig").EngramKind = .none,
    vocab_size: u32 = 0,
    hidden_size: u32 = 0,
    num_hidden_layers: u32 = 0,
    max_position_embeddings: u32 = 0,
    /// The window `ModelConfig.contextCap` derives once loaded (YaRN-scaled where the checkpoint is); 0 = unread.
    context_cap: u32 = 0,
    quant_bits: u32 = 0,
    expert_quant_present: bool = false,
    expert_quant_rate: ?expert_quant.expert_exl3.Rate = null,
    expert_quant_codebook: ?expert_quant.expert_exl3.Codebook = null,
    expert_quant_rates: ?u128 = null,
    expert_tile_order: expert_quant.expert_exl3.TileOrder = .pack,
    trunk_quant_present: bool = false,
    trunk_quant_rate: ?expert_quant.expert_exl3.Rate = null,
    trunk_quant_codebook: ?expert_quant.expert_exl3.Codebook = null,
    mtp_quant_present: bool = false,
    mtp_quant_codebook: ?expert_quant.expert_exl3.Codebook = null,
    /// The pack carries an `expert_quant` block: its routed experts are already
    /// packed, at widths this config does not state one number for.
    quantized_experts: bool = false,
    is_moe: bool = false,
    /// The dir ships an MTP head (sidecar or in-checkpoint) the server can load.
    has_mtp: bool = false,
    num_experts: u32 = 0,
    num_experts_per_tok: u32 = 0,
    expert_hidden: u32 = 0,
    moe_intermediate_size: u32 = 0,
    first_moe_layer: u32 = 0,
    last_moe_layer_excl: ?u16 = null,
    has_vision: bool = false,
    /// Qwen3-VL-family video input: a `video_token_id` alongside `has_vision`
    /// (video piggybacks the vision tower — see src/qwen_vision.zig).
    has_video: bool = false,
    has_chat: bool = false,
    /// True when the checkpoint installs a PLE n-gram table (`ple_layer_idx >= 0`); false for PLE-off Qwen4 packs.
    has_ple: bool = true,
    ple_embed_dim: u32 = 0,
    ple_n_heads: u32 = 0,
    split_ngram_parts: u16 = 128,
    /// generation_config.json's thinking default (`ModelConfig.gen_enable_thinking`).
    enable_thinking: ?bool = null,
    model_type_buf: [64]u8 = @splat(0),
    model_type_len: u8 = 0,

    pub fn modelType(self: *const StubMeta) []const u8 {
        return self.model_type_buf[0..self.model_type_len];
    }
};

fn jsonU32(obj: std.json.ObjectMap, key: []const u8) u32 {
    if (obj.get(key)) |v| {
        if (v == .integer and v.integer > 0) return std.math.cast(u32, v.integer) orelse 0;
    }
    return 0;
}

/// Pure: extract `StubMeta` from raw config.json bytes. `has_chat_template` is
/// supplied by the caller (the template lives outside config.json), and
/// determines chat/tool capabilities. Mirrors the loaded-path capability rules in `models_api.renderModelEntry`
/// (chat-template presence ⇒ chat/tool_use/streaming/json_schema). Returns
/// `.found=false` on any parse failure.
pub fn parseStubMeta(allocator: std.mem.Allocator, config_json: []const u8, has_chat_template: bool) StubMeta {
    var meta: StubMeta = .{};
    const parsed = std.json.parseFromSlice(std.json.Value, allocator, config_json, .{}) catch return meta;
    defer parsed.deinit();
    if (parsed.value != .object) return meta;
    const root = parsed.value.object;
    meta.found = true;

    // A multimodal checkpoint puts EVERY text dim under `text_config` and
    // leaves only model_type / vision_config / quantization at the root. Read
    // the nested block first and fall back to the root per field (a minimal
    // `text_config` may omit fields the root still carries) — the same merge
    // `model.zig parseConfigFromJson` does. Reading the root alone made
    // /v1/models report hidden=0 / layers=0 / ctx=0 / is_moe=false for every
    // unloaded model with a nested `text_config`.
    const text_cfg: ?std.json.ObjectMap = if (root.get("text_config")) |tc|
        (if (tc == .object) tc.object else null)
    else
        null;
    const cfgU32 = struct {
        fn get(r: std.json.ObjectMap, tc: ?std.json.ObjectMap, key: []const u8) u32 {
            if (tc) |t| {
                const v = jsonU32(t, key);
                if (v > 0) return v;
            }
            return jsonU32(r, key);
        }
    }.get;

    meta.vocab_size = cfgU32(root, text_cfg, "vocab_size");
    meta.hidden_size = cfgU32(root, text_cfg, "hidden_size");
    if (meta.hidden_size == 0) meta.hidden_size = cfgU32(root, text_cfg, "dim");
    meta.num_hidden_layers = cfgU32(root, text_cfg, "num_hidden_layers");
    if (meta.num_hidden_layers == 0) {
        if (root.get("hybrid_layer_pattern")) |p| if (p == .string) {
            var blocks: u32 = 0;
            for (p.string) |ch| if (ch == 'M' or ch == '*') {
                blocks += 1;
            };
            meta.num_hidden_layers = blocks;
        };
        if (meta.num_hidden_layers == 0) meta.num_hidden_layers = cfgU32(root, text_cfg, "n_layers");
    }
    meta.max_position_embeddings = cfgU32(root, text_cfg, "max_position_embeddings");
    if (meta.max_position_embeddings == 0) meta.max_position_embeddings = cfgU32(root, text_cfg, "max_seq_len");
    const split_parts = cfgU32(root, text_cfg, "split_ngram_parts");
    if (split_parts > 0 and split_parts <= std.math.maxInt(u16)) meta.split_ngram_parts = @intCast(split_parts);
    meta.rope = ropeFacts(text_cfg orelse root);
    if (root.get("quantization")) |q| {
        if (q == .object) {
            meta.quant_bits = jsonU32(q.object, "bits");
            if (meta.quant_bits == 0) {
                if (q.object.get("mode")) |mode_val| if (mode_val == .string) {
                    if (std.mem.eql(u8, mode_val.string, "mxfp4")) {
                        meta.quant_bits = 4;
                    } else if (std.mem.eql(u8, mode_val.string, "mxfp8")) {
                        meta.quant_bits = 8;
                    }
                };
            }
        }
    }
    if (root.get("expert_quant")) |q| if (q != .null) {
        meta.expert_quant_present = true;
        meta.quantized_experts = q == .object;
    };
    if (meta.quantized_experts) if (sushi_exl3.parseExpertQuant(root)) |spec| {
        meta.expert_quant_rate = spec.rate;
        meta.expert_quant_codebook = spec.codebook;
        meta.expert_quant_rates = spec.rates;
        meta.expert_tile_order = spec.tile_order;
    } else |_| {};
    if (root.get("expert_tile_order")) |to| {
        if (to == .string) if (expert_quant.expert_exl3.TileOrder.fromName(to.string)) |ord| {
            meta.expert_tile_order = ord;
        };
    }
    if (root.get("trunk_quant")) |b| if (b != .null) {
        meta.trunk_quant_present = true;
        if (sushi_exl3.parseQuantBlock(b)) |spec| {
            meta.trunk_quant_rate = spec.rate;
            meta.trunk_quant_codebook = spec.codebook;
        } else |_| {}
    };
    if (root.get("mtp_quant")) |b| if (b != .null) {
        meta.mtp_quant_present = true;
        if (sushi_exl3.parseQuantBlock(b)) |spec| {
            const tile_ok = if (b.object.get("tile_order")) |v| blk: {
                if (v != .string) break :blk false;
                const ord = expert_quant.expert_exl3.TileOrder.fromName(v.string) orelse break :blk false;
                break :blk ord != .pair_major;
            } else true;
            if (tile_ok) meta.mtp_quant_codebook = spec.codebook;
        } else |_| {}
    };
    meta.is_moe = cfgU32(root, text_cfg, "num_experts") > 0 or
        cfgU32(root, text_cfg, "num_local_experts") > 0 or
        cfgU32(root, text_cfg, "n_routed_experts") > 0 or
        cfgU32(root, text_cfg, "moe_num_experts") > 0;
    meta.num_experts = cfgU32(root, text_cfg, "num_experts");
    if (meta.num_experts == 0) meta.num_experts = cfgU32(root, text_cfg, "n_routed_experts");
    if (meta.num_experts == 0) meta.num_experts = cfgU32(root, text_cfg, "num_local_experts");
    if (meta.num_experts == 0) meta.num_experts = cfgU32(root, text_cfg, "moe_num_experts");
    meta.num_experts_per_tok = cfgU32(root, text_cfg, "num_experts_per_tok");
    if (meta.num_experts_per_tok == 0) meta.num_experts_per_tok = cfgU32(root, text_cfg, "moe_top_k");
    meta.expert_hidden = cfgU32(root, text_cfg, "routed_expert_hidden_size");
    meta.moe_intermediate_size = cfgU32(root, text_cfg, "moe_intermediate_size");
    if (root.get("moe")) |mv| if (mv == .object) {
        const moe_obj = mv.object;
        if (meta.num_experts == 0) meta.num_experts = jsonU32(moe_obj, "num_experts");
        if (meta.num_experts_per_tok == 0) meta.num_experts_per_tok = jsonU32(moe_obj, "num_experts_per_tok");
        if (meta.expert_hidden == 0) meta.expert_hidden = jsonU32(moe_obj, "expert_latent_dim");
        if (meta.moe_intermediate_size == 0) meta.moe_intermediate_size = jsonU32(moe_obj, "expert_hidden_dim");
        if (meta.num_experts > 0) meta.is_moe = true;
    };
    const mt_raw: []const u8 = if (root.get("model_type")) |v|
        (if (v == .string) v.string else "")
    else
        "";
    const mt: []const u8 = if (mt_raw.len > 0)
        mt_raw
    else if (root.get("hybrid_layer_pattern") != null and root.get("gdp") != null)
        "mistral5"
    else
        "";
    if (mt.len <= meta.model_type_buf.len) {
        @memcpy(meta.model_type_buf[0..mt.len], mt);
        meta.model_type_len = @intCast(mt.len);
    }
    if (factsOf(mt).dense_prefix_in_layer_freq) {
        const cfg = text_cfg orelse root;
        const freq = cfg.get("moe_layer_freq") orelse return .{};
        meta.first_moe_layer = denseMoePrefix(freq, meta.num_hidden_layers) catch return .{};
    } else {
        const cfg = text_cfg orelse root;
        const enum_val: ?[]const u8 = if (cfg.get("moe_layers_enum")) |v| (if (v == .string) v.string else null) else null;
        if (enum_val) |s| {
            var it = std.mem.tokenizeScalar(u8, s, ',');
            var first: ?u32 = null;
            var last: u32 = 0;
            var valid = true;
            while (it.next()) |tok| {
                const idx = std.fmt.parseInt(u32, std.mem.trim(u8, tok, " \t"), 10) catch {
                    valid = false;
                    break;
                };
                first = if (first) |f| @min(f, idx) else idx;
                last = @max(last, idx);
            }
            if (valid) if (first) |f| {
                meta.first_moe_layer = f;
                if (last + 1 <= meta.num_hidden_layers and last + 1 <= std.math.maxInt(u16))
                    meta.last_moe_layer_excl = @intCast(last + 1);
            };
        } else if (cfg.get("moe_layer_list")) |v| {
            if (v == .array) {
                var first: ?u32 = null;
                var last: u32 = 0;
                var valid = true;
                for (v.array.items) |item| {
                    if (item != .integer) {
                        valid = false;
                        break;
                    }
                    const idx = std.math.cast(u32, item.integer) orelse {
                        valid = false;
                        break;
                    };
                    first = if (first) |f| @min(f, idx) else idx;
                    last = @max(last, idx);
                }
                if (valid) if (first) |f| {
                    meta.first_moe_layer = f;
                    if (last + 1 <= meta.num_hidden_layers and last + 1 <= std.math.maxInt(u16))
                        meta.last_moe_layer_excl = @intCast(last + 1);
                };
            }
        }
    }
    // Vision: a `vision_config` or Mistral `vision_encoder` block on a non-`_text` arch (the `_text` guard
    // skips text-only quantized checkpoints with a vestigial block).
    const has_vision_encoder = if (root.get("vision_encoder")) |ve| ve != .null else false;
    meta.has_vision = (root.get("vision_config") != null or has_vision_encoder) and !std.mem.endsWith(u8, mt, "_text");
    // An arch that wires no video serves images only.
    meta.has_video = meta.has_vision and cfgU32(root, text_cfg, "video_token_id") > 0 and factsOf(mt).serves_video;
    meta.has_chat = has_chat_template or factsOf(mt).renders_own_chat_template;
    return meta;
}

/// The dense-prefix representation cannot describe interspersed dense/MoE layers.
pub fn denseMoePrefix(freq: std.json.Value, layers: u32) !u32 {
    if (freq != .array or freq.array.items.len != layers) return error.UnsupportedMimoV2Config;
    var dense: u32 = 0;
    var seen_moe = false;
    for (freq.array.items) |v| {
        if (v != .integer or (v.integer != 0 and v.integer != 1)) return error.UnsupportedMimoV2Config;
        if (v.integer == 1) {
            seen_moe = true;
        } else {
            if (seen_moe) return error.UnsupportedMimoV2Config;
            dense += 1;
        }
    }
    return dense;
}

/// Read `StubMeta` for the model directory at `abs_path` (config.json + a
/// chat-template-presence check). Best-effort: any I/O / parse failure yields
/// `.found=false`. `/v1/models` calls `readStubMetaCached` instead: it re-reads
/// up to 13 MiB of JSON per unloaded row on a poll loop.
pub fn readStubMeta(io: std.Io, allocator: std.mem.Allocator, abs_path: []const u8) StubMeta {
    const trimmed = trimTrailingSlash(abs_path);
    const base = std.fs.path.basename(trimmed);
    const parent = std.fs.path.dirname(trimmed) orelse return .{};
    if (base.len == 0 or parent.len == 0) return .{};
    var parent_dir = std.Io.Dir.openDirAbsolute(io, parent, .{}) catch return .{};
    defer parent_dir.close(io);
    var dir = parent_dir.openDir(io, base, .{}) catch return .{};
    defer dir.close(io);
    return readStubMetaInDir(io, allocator, trimmed, dir);
}

/// Every file `readStubMeta` inspects, in the order the fingerprint lists them.
/// An edit to ANY of them must miss the cache, so this list and the readers in
/// `readStubMeta` / `hasChatTemplate` / `mtp.dirAdvertisesMtp` move together.
pub const stub_meta_files = [_][]const u8{
    "config.json",
    "params.json",
    "tokenizer_config.json",
    "generation_config.json",
    "chat_template.jinja",
    "tokenizer-compat/chat_template.jinja",
    "model.safetensors.index.json",
    "consolidated.safetensors.index.json",
    "ngram_table.bin",
};

/// `(present, size, mtime, inode)` of one file a stub's meta depends on.
/// `present` separates "no file" from "a file that is empty" — a created file
/// misses. `inode` catches an atomic rename-over (same size and mtime, new file).
const StubFileStat = struct { present: bool = false, size: u64 = 0, mtime_ns: i128 = 0, inode: u64 = 0 };

fn stubFileStat(st: std.Io.File.Stat) StubFileStat {
    return .{ .present = st.kind == .file, .size = st.size, .mtime_ns = st.mtime.nanoseconds, .inode = @intCast(st.inode) };
}

/// A stat fingerprint: one `stub_meta_files` stat each, plus the global
/// `~/.sushi/model-settings.json` (its `yarn_factor` shapes `context_cap` and
/// `max_position_embeddings` through `model_parse.parseConfigText`, so ANY
/// settings write must miss). Two equal fingerprints mean the same bytes would
/// be read, so the parsed meta is reused.
pub const StubMetaFingerprint = struct {
    files: [stub_meta_files.len]StubFileStat = @splat(.{}),
    settings: StubFileStat = .{},

    pub fn eql(a: *const StubMetaFingerprint, b: *const StubMetaFingerprint) bool {
        for (a.files, b.files) |x, y| if (!std.meta.eql(x, y)) return false;
        return std.meta.eql(a.settings, b.settings);
    }
};

/// The stat fingerprint of the files `readStubMeta` would read in `dir`.
/// `dir.statFile` follows symlinks, so an HF Hub snapshot's symlinked blobs
/// fingerprint the blob itself (a regular file) and stay memoizable.
fn stubMetaFileStats(io: std.Io, dir: std.Io.Dir) StubMetaFingerprint {
    var fp: StubMetaFingerprint = .{};
    for (stub_meta_files, &fp.files) |rel, *out| {
        if (dir.statFile(io, rel, .{})) |st| out.* = stubFileStat(st) else |_| {}
    }
    var settings_buf: [std.fs.max_path_bytes]u8 = undefined;
    const settings_path = model_settings.defaultPath(&settings_buf);
    if (settings_path.len > 0) {
        if (std.Io.Dir.cwd().statFile(io, settings_path, .{})) |st| fp.settings = stubFileStat(st) else |_| {}
    }
    return fp;
}

const StubMetaCacheEntry = struct {
    /// `path` the entry was read for (`trimTrailingSlash`d), owned.
    key: []const u8,
    fp: StubMetaFingerprint,
    meta: StubMeta,
};

/// Thread-safe, bounded (oldest-entry eviction) `readStubMeta` memo. `/v1/models` is polled
/// continuously (WebUI, Board, Settings tab), and every poll re-read and
/// re-parsed config.json / tokenizer_config.json / generation_config.json /
/// the chat templates / the safetensors index for EVERY unloaded row. The
/// fingerprint (`stub_meta_files` stats) turns that into a handful of stats.
///
/// `put` owns a copy of `key`; `get` hands back a copy of the flat `StubMeta`
/// (its model type lives in an inline buffer, so a value copy is complete).
/// Evicting an entry frees its key through the same allocator.
pub const StubMetaCache = struct {
    pub const capacity: usize = 256;

    mu: std.Io.Mutex = .init,
    entries: std.ArrayList(StubMetaCacheEntry) = .empty,

    pub fn deinit(self: *StubMetaCache, allocator: std.mem.Allocator, io: std.Io) void {
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        self.deinitLocked(allocator);
    }

    fn deinitLocked(self: *StubMetaCache, allocator: std.mem.Allocator) void {
        for (self.entries.items) |e| allocator.free(e.key);
        self.entries.deinit(allocator);
        self.entries = .empty;
    }

    /// The cached meta for `key` at this fingerprint, or null. Read-only: the
    /// returned copy is the caller's, the entry stays owned by the cache.
    pub fn get(self: *StubMetaCache, io: std.Io, key: []const u8, fp: *const StubMetaFingerprint) ?StubMeta {
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        for (self.entries.items) |e| {
            if (std.mem.eql(u8, e.key, key) and e.fp.eql(fp)) return e.meta;
        }
        return null;
    }

    /// Stores `meta` for `key`/`fp`. Every fallible step (key copy, capacity
    /// reserve) runs BEFORE any existing entry is touched, so on failure the
    /// cache keeps all its entries and the caller's meta is untouched. A full
    /// cache evicts only its oldest entry.
    pub fn put(self: *StubMetaCache, allocator: std.mem.Allocator, io: std.Io, key: []const u8, fp: StubMetaFingerprint, meta: StubMeta) !void {
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        // A same-path entry under another fingerprint is stale: drop it in place.
        for (self.entries.items, 0..) |e, i| {
            if (std.mem.eql(u8, e.key, key)) {
                self.entries.items[i].fp = fp;
                self.entries.items[i].meta = meta;
                return;
            }
        }
        const key_copy = try allocator.dupe(u8, key);
        errdefer allocator.free(key_copy);
        const full = self.entries.items.len >= capacity;
        // Full: evicting one entry frees a slot, so nothing more to reserve.
        if (!full) try self.entries.ensureUnusedCapacity(allocator, 1);
        if (full) {
            allocator.free(self.entries.items[0].key);
            _ = self.entries.orderedRemove(0);
        }
        self.entries.appendAssumeCapacity(.{ .key = key_copy, .fp = fp, .meta = meta });
    }
};

/// The process-wide memo. The empty default needs no allocator, so no `init` step.
var stub_meta_cache: StubMetaCache = .{};

/// The memo's own allocator: it outlives every request arena, and `smp_allocator`
/// keeps a cache hit off a per-thread allocator's lock.
const stub_meta_cache_gpa = std.heap.smp_allocator;

/// The memo, for tests.
pub fn stubMetaCache() *StubMetaCache {
    return &stub_meta_cache;
}

/// Forgets every memoized stub (the entries' dirs may be gone or rewritten):
/// `handleModelsRescan` and a settings change call this.
pub fn clearStubMetaCache(io: std.Io) void {
    stub_meta_cache.deinit(stub_meta_cache_gpa, io);
}

/// `readStubMeta`, memoized: when the `stub_meta_files` stats match the cached
/// fingerprint, NO file is opened and NO JSON is parsed. A path that cannot be
/// opened at all is not cached (it may be created at any moment).
pub fn readStubMetaCached(io: std.Io, allocator: std.mem.Allocator, abs_path: []const u8) StubMeta {
    const trimmed = trimTrailingSlash(abs_path);
    const base = std.fs.path.basename(trimmed);
    const parent = std.fs.path.dirname(trimmed) orelse return .{};
    if (base.len == 0 or parent.len == 0) return .{};
    var parent_dir = std.Io.Dir.openDirAbsolute(io, parent, .{}) catch return .{};
    defer parent_dir.close(io);
    var dir = parent_dir.openDir(io, base, .{}) catch return .{};
    defer dir.close(io);
    const fp = stubMetaFileStats(io, dir);
    // A config.json that is not a regular file once symlinks are followed (a FIFO
    // a test streams through, a dangling link) is re-read every time: its bytes
    // are not reusable. A symlink to a regular file (HF Hub blobs) is memoized.
    const memoizable = fp.files[0].present or fp.files[1].present;
    if (memoizable) {
        if (stub_meta_cache.get(io, trimmed, &fp)) |hit| return hit;
    }
    const meta = readStubMetaInDir(io, allocator, trimmed, dir);
    // Only a readable config.json is worth memoizing; `found` is false for a
    // missing, unreadable or unparseable one, and those may heal at any moment.
    if (memoizable and meta.found) {
        stub_meta_cache.put(stub_meta_cache_gpa, io, trimmed, fp, meta) catch {};
    }
    return meta;
}

/// `readStubMeta` over an already-open model dir (`abs_path` is only passed to
/// the settings-aware config parse, which reads `~/.sushi/model-settings.json`).
fn readStubMetaInDir(io: std.Io, allocator: std.mem.Allocator, abs_path: []const u8, dir: std.Io.Dir) StubMeta {
    const trimmed = trimTrailingSlash(abs_path);
    var file = openConfigOrParams(io, dir) catch return .{};
    defer file.close(io);
    var rbuf: [4096]u8 = undefined;
    var rs = file.reader(io, &rbuf);
    const bytes = rs.interface.allocRemaining(allocator, .limited(4 * 1024 * 1024)) catch return .{};
    defer allocator.free(bytes);

    var meta = parseStubMeta(allocator, bytes, hasChatTemplate(io, allocator, dir));
    meta.has_mtp = mtp.dirAdvertisesMtp(io, allocator, dir);
    if (@import("model_parse.zig").parseConfigText(io, allocator, trimmed, bytes)) |parsed| {
        var cfg = parsed;
        defer cfg.deinit(allocator);
        meta.context_cap = cfg.contextCap();
        if (cfg.max_position_embeddings > 0) meta.max_position_embeddings = cfg.max_position_embeddings;
        if (cfg.ple_layer_idx >= 0) @import("arch/config.zig").parseDir(&cfg, allocator, trimmed) catch {};
        meta.engram_geometry = @import("arch/flags.zig").cacheGeometry(&cfg);
        meta.engram_kind = @import("arch/flags.zig").engramKind(&cfg);
        meta.has_ple = cfg.ple_layer_idx >= 0;
        if (meta.has_ple and cfg.ngram_size >= 2 and cfg.heads_per_ngram > 0) {
            meta.ple_embed_dim = cfg.ple_embed_dim;
            meta.ple_n_heads = (cfg.ngram_size - 1) * cfg.heads_per_ngram;
        }
    } else |_| {}
    if (dir.openFile(io, "generation_config.json", .{})) |gen| {
        defer gen.close(io);
        var gbuf: [4096]u8 = undefined;
        var gr = gen.reader(io, &gbuf);
        if (gr.interface.allocRemaining(allocator, .limited(1024 * 1024))) |gen_bytes| {
            defer allocator.free(gen_bytes);
            // A generation_config.json the load would refuse gives the listing no thinking default.
            meta.enable_thinking = if (@import("model_parse.zig").parseGenerationDefaultsFromJson(gen_bytes)) |gd| gd.enable_thinking else |_| null;
        } else |_| {}
    } else |_| {}
    return meta;
}

/// True if the model dir ships a chat template — a `chat_template.jinja` file,
/// or a `tokenizer_config.json` that carries a `chat_template` key. Cheap proxy
/// for "this is an instruct/chat model" used to gate chat/tool capabilities on
/// unloaded stubs.
fn hasChatTemplate(io: std.Io, allocator: std.mem.Allocator, dir: std.Io.Dir) bool {
    for ([_][]const u8{ "chat_template.jinja", "tokenizer-compat/chat_template.jinja" }) |rel| {
        if (dir.statFile(io, rel, .{})) |st| {
            if (st.kind == .file) return true;
        } else |_| {}
    }
    var f = dir.openFile(io, "tokenizer_config.json", .{}) catch return false;
    defer f.close(io);
    var rbuf: [4096]u8 = undefined;
    var rs = f.reader(io, &rbuf);
    const bytes = rs.interface.allocRemaining(allocator, .limited(8 * 1024 * 1024)) catch return false;
    defer allocator.free(bytes);
    return std.mem.indexOf(u8, bytes, "\"chat_template\"") != null;
}

fn lessThanById(_: void, a: DiscoveredModel, b: DiscoveredModel) bool {
    return std.mem.lessThan(u8, a.id, b.id);
}

// ── Tests ──

const testing = std.testing;

test "discoverModels finds flat and org/repo model dirs" {
    try test_note.needArchs(&.{ "mimo2", "glm5" });
    const io = std.testing.io;
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();

    try tmp.dir.createDirPath(io, "flat-model");
    try tmp.dir.writeFile(io, .{ .sub_path = "flat-model/config.json", .data = "{\"model_type\":\"mimo_v2\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "flat-model/model.safetensors", .data = "x" });
    // HF-style org/repo layout — the DownloadManager / `sushi pull`
    // convention. Must be discovered with id "org/name".
    try tmp.dir.createDirPath(io, "mlx-community/nested-model");
    try tmp.dir.writeFile(io, .{ .sub_path = "mlx-community/nested-model/config.json", .data = "{\"model_type\":\"glm5_next\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "mlx-community/nested-model/model.safetensors", .data = "x" });
    // Junk that must not surface: an org dir with a non-model child, and a
    // dot-dir.
    try tmp.dir.createDirPath(io, "empty-org/not-a-model");
    try tmp.dir.createDirPath(io, ".hidden/whatever");

    var result = try discoverModelsInDir(io, allocator, tmp.dir, "/models-root");
    defer result.deinit();

    try std.testing.expectEqual(@as(usize, 2), result.models.len);
    try std.testing.expectEqualStrings("flat-model", result.models[0].id);
    try std.testing.expectEqualStrings("/models-root/flat-model", result.models[0].path);
    try std.testing.expectEqualStrings("mimo_v2", result.models[0].model_type);
    try std.testing.expectEqualStrings("mlx-community/nested-model", result.models[1].id);
    try std.testing.expectEqualStrings("/models-root/mlx-community/nested-model", result.models[1].path);
    try std.testing.expectEqualStrings("glm5_next", result.models[1].model_type);
}

fn writeStreamingQuantFixture(io: std.Io, dir: std.Io.Dir, model_type: []const u8) !void {
    const allocator = std.testing.allocator;
    const experts: u64 = 2;
    const hidden: u64 = 64;
    const intermediate: u64 = 32;
    const Spec = struct { key: []const u8, dtype: []const u8, d1: u64, d2: u64, elem: u64 };
    const specs = [_]Spec{
        .{ .key = "gate_proj.weight", .dtype = "U32", .d1 = intermediate, .d2 = 8, .elem = 4 },
        .{ .key = "gate_proj.scales", .dtype = "BF16", .d1 = intermediate, .d2 = 2, .elem = 2 },
        .{ .key = "gate_proj.biases", .dtype = "BF16", .d1 = intermediate, .d2 = 2, .elem = 2 },
        .{ .key = "up_proj.weight", .dtype = "U32", .d1 = intermediate, .d2 = 8, .elem = 4 },
        .{ .key = "up_proj.scales", .dtype = "BF16", .d1 = intermediate, .d2 = 2, .elem = 2 },
        .{ .key = "up_proj.biases", .dtype = "BF16", .d1 = intermediate, .d2 = 2, .elem = 2 },
        .{ .key = "down_proj.weight", .dtype = "U32", .d1 = hidden, .d2 = 4, .elem = 4 },
        .{ .key = "down_proj.scales", .dtype = "BF16", .d1 = hidden, .d2 = 1, .elem = 2 },
        .{ .key = "down_proj.biases", .dtype = "BF16", .d1 = hidden, .d2 = 1, .elem = 2 },
    };

    var header: std.ArrayList(u8) = .empty;
    defer header.deinit(allocator);
    var index: std.ArrayList(u8) = .empty;
    defer index.deinit(allocator);
    try header.append(allocator, '{');
    try index.appendSlice(allocator, "{\"weight_map\":{");
    var at: u64 = 0;
    for (specs, 0..) |spec, i| {
        const bytes = experts * spec.d1 * spec.d2 * spec.elem;
        const row = try std.fmt.allocPrint(
            allocator,
            "{s}\"language_model.model.layers.0.mlp.switch_mlp.{s}\":{{\"dtype\":\"{s}\",\"shape\":[{d},{d},{d}],\"data_offsets\":[{d},{d}]}}",
            .{ if (i == 0) "" else ",", spec.key, spec.dtype, experts, spec.d1, spec.d2, at, at + bytes },
        );
        defer allocator.free(row);
        try header.appendSlice(allocator, row);
        const mapping = try std.fmt.allocPrint(
            allocator,
            "{s}\"language_model.model.layers.0.mlp.switch_mlp.{s}\":\"model.safetensors\"",
            .{ if (i == 0) "" else ",", spec.key },
        );
        defer allocator.free(mapping);
        try index.appendSlice(allocator, mapping);
        at += bytes;
    }
    try header.append(allocator, '}');
    try index.appendSlice(allocator, "}}");

    const file_bytes = try allocator.alloc(u8, 8 + header.items.len + @as(usize, @intCast(at)));
    defer allocator.free(file_bytes);
    std.mem.writeInt(u64, file_bytes[0..8], header.items.len, .little);
    @memcpy(file_bytes[8 .. 8 + header.items.len], header.items);
    @memset(file_bytes[8 + header.items.len ..], 0);
    try dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = file_bytes });
    try dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = index.items });
    try dir.writeFile(io, .{ .sub_path = "ngram_table.bin", .data = "0" });
    const config = try std.fmt.allocPrint(
        allocator,
        "{{\"model_type\":\"{s}\",\"hidden_size\":{d},\"num_hidden_layers\":1,\"num_experts\":{d},\"num_experts_per_tok\":2,\"moe_intermediate_size\":{d}}}",
        .{ model_type, hidden, experts, intermediate },
    );
    defer allocator.free(config);
    try dir.writeFile(io, .{ .sub_path = "config.json", .data = config });
}

test "expert streaming is qwen4_exp only: the same switch_mlp pack is no candidate under another model_type" {
    try test_note.needArchs(&.{"qwen4"});
    const io = std.testing.io;
    const allocator = std.testing.allocator;
    var root = std.testing.tmpDir(.{ .iterate = true });
    defer root.cleanup();
    try root.dir.createDirPath(io, "q4");
    try root.dir.createDirPath(io, "moe");
    var q4_dir = try root.dir.openDir(io, "q4", .{ .iterate = true });
    defer q4_dir.close(io);
    var moe_dir = try root.dir.openDir(io, "moe", .{ .iterate = true });
    defer moe_dir.close(io);
    try writeStreamingQuantFixture(io, q4_dir, "qwen4_exp");
    try writeStreamingQuantFixture(io, moe_dir, "not_qwen4");

    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root_len = try root.dir.realPath(io, &root_buf);
    const root_path = root_buf[0..root_len];
    var q4_buf: [std.fs.max_path_bytes]u8 = undefined;
    const q4_len = try q4_dir.realPath(io, &q4_buf);
    const q4_path = q4_buf[0..q4_len];
    var moe_buf: [std.fs.max_path_bytes]u8 = undefined;
    const moe_len = try moe_dir.realPath(io, &moe_buf);
    const moe_path = moe_buf[0..moe_len];

    try std.testing.expectEqual(
        expert_quant.Layout.quantized_split,
        expert_quant.layoutOfDir(allocator, io, "qwen4_exp", q4_path, 1).?,
    );
    try std.testing.expect(expert_quant.layoutOfDir(allocator, io, "not_qwen4", moe_path, 1) == null);

    try std.testing.expectEqual(
        expert_quant.Layout.quantized_split,
        streamingIndexComplete(io, allocator, q4_path).?,
    );
    try std.testing.expect(streamingIndexComplete(io, allocator, moe_path) == null);

    var result = try discoverModels(io, allocator, root_path);
    defer result.deinit();
    // The foil's type is no served arch, so discovery lists only the qwen4 pack.
    try std.testing.expectEqual(@as(usize, 1), result.models.len);
    try std.testing.expectEqualStrings("qwen4_exp", result.models[0].model_type);
    try std.testing.expect(result.models[0].streaming_index_complete);
}

test "qwen4 streaming index completeness requires every target bank and PLE shard" {
    try test_note.needArchs(&.{"qwen4"});
    const complete = "{\"weight_map\":{\"model.language_model.layers.0.mlp.experts.gate_up_proj\":\"a\",\"model.language_model.layers.0.mlp.experts.down_proj\":\"b\",\"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight\":\"c\",\"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight\":\"d\"}}";
    const missing = "{\"weight_map\":{\"model.language_model.layers.0.mlp.experts.gate_up_proj\":\"a\",\"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight\":\"c\"}}";
    try std.testing.expectEqual(expert_quant.Layout.bf16_fused, streamingIndexLayout(std.testing.allocator, "qwen4_exp", complete, 1, 2).?);
    try std.testing.expect(streamingIndexLayout(std.testing.allocator, "qwen4_exp", missing, 1, 2) == null);
}

test "a quantized index is a streaming candidate without any PLE shard" {
    try test_note.needArchs(&.{"qwen4"});
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(std.testing.allocator);
    try buf.appendSlice(std.testing.allocator, "{\"weight_map\":{");
    var first = true;
    for ([_][]const u8{ "gate", "up", "down" }) |proj| {
        for ([_][]const u8{ "weight", "scales", "biases" }) |part| {
            if (!first) try buf.append(std.testing.allocator, ',');
            first = false;
            const row = try std.fmt.allocPrint(std.testing.allocator, "\"language_model.model.layers.0.mlp.switch_mlp.{s}_proj.{s}\":\"a\"", .{ proj, part });
            defer std.testing.allocator.free(row);
            try buf.appendSlice(std.testing.allocator, row);
        }
    }
    try buf.appendSlice(std.testing.allocator, "}}");
    try std.testing.expectEqual(expert_quant.Layout.quantized_split, streamingIndexLayout(std.testing.allocator, "qwen4_exp", buf.items, 1, 128).?);
    try std.testing.expect(streamingIndexLayout(std.testing.allocator, "qwen4_exp", buf.items, 2, 128) == null);
}

test "the real quantized pack is a complete streaming discovery candidate" {
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = try @import("test_models.zig").packPath(&path_buf, "Qwen3.8-Flash-Next-MLX-Serve-mixed-4-8bit");
    var dir = std.Io.Dir.openDirAbsolute(std.testing.io, path, .{}) catch return error.SkipZigTest;
    dir.close(std.testing.io);
    try std.testing.expectEqual(expert_quant.Layout.quantized_split, streamingIndexComplete(std.testing.io, std.testing.allocator, path).?);
    const meta = readStubMeta(std.testing.io, std.testing.allocator, path);
    try std.testing.expect(meta.found and meta.quant_bits == 4 and meta.num_experts == 512);
}

test "real qwen checkpoint is a complete streaming discovery candidate" {
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = try @import("test_models.zig").packPath(&path_buf, "Qwen/Qwen3.8-Flash-Next");
    var dir = std.Io.Dir.openDirAbsolute(std.testing.io, path, .{}) catch return error.SkipZigTest;
    dir.close(std.testing.io);
    try std.testing.expectEqual(expert_quant.Layout.bf16_fused, streamingIndexComplete(std.testing.io, std.testing.allocator, path).?);
    const meta = readStubMeta(std.testing.io, std.testing.allocator, path);
    try std.testing.expect(meta.found and meta.quant_bits == 0 and meta.hidden_size == 2560 and meta.num_hidden_layers == 48);
    try std.testing.expect(meta.num_experts == 512 and meta.num_experts_per_tok == 10 and meta.moe_intermediate_size == 640);
}

test "discoverModelsMany merges roots in order and de-dups by id" {
    try test_note.needArchs(&.{ "qwen4", "mimo2", "glm5" });
    const io = std.testing.io;
    const allocator = std.testing.allocator;
    var a_dir = std.testing.tmpDir(.{ .iterate = true });
    defer a_dir.cleanup();
    var b_dir = std.testing.tmpDir(.{ .iterate = true });
    defer b_dir.cleanup();

    // Same id in BOTH roots. The registry answers `error.DuplicateId` and
    // `registerDiscovered` does `try`, so an un-deduped merge does not produce
    // a duplicate entry — it fails the whole registry init, i.e. the server
    // does not start. De-dup is not tidiness here.
    try a_dir.dir.createDirPath(io, "org/shared");
    try a_dir.dir.writeFile(io, .{ .sub_path = "org/shared/config.json", .data = "{\"model_type\":\"glm5_next\"}" });
    try a_dir.dir.writeFile(io, .{ .sub_path = "org/shared/model.safetensors", .data = "x" });
    try a_dir.dir.createDirPath(io, "org/only-in-a");
    try a_dir.dir.writeFile(io, .{ .sub_path = "org/only-in-a/config.json", .data = "{\"model_type\":\"mimo_v2\"}" });
    try a_dir.dir.writeFile(io, .{ .sub_path = "org/only-in-a/model.safetensors", .data = "x" });
    try b_dir.dir.createDirPath(io, "org/shared");
    try b_dir.dir.writeFile(io, .{ .sub_path = "org/shared/config.json", .data = "{\"model_type\":\"deepseek_v41\"}" });
    try b_dir.dir.writeFile(io, .{ .sub_path = "org/shared/model.safetensors", .data = "x" });
    try b_dir.dir.createDirPath(io, "org/only-in-b");
    try b_dir.dir.writeFile(io, .{ .sub_path = "org/only-in-b/config.json", .data = "{\"model_type\":\"qwen4_exp\"}" });
    try b_dir.dir.writeFile(io, .{ .sub_path = "org/only-in-b/model.safetensors", .data = "x" });

    // `discoverModels` opens by ABSOLUTE path (the openDirAbsolute UB class),
    // and a testing tmpDir is `<cwd>/.zig-cache/tmp/<sub_path>`.
    var cwd_buf: [std.fs.max_path_bytes]u8 = undefined;
    const cwd_ptr = std.c.getcwd(&cwd_buf, cwd_buf.len) orelse return error.NoCwd;
    const cwd = std.mem.span(@as([*:0]const u8, @ptrCast(cwd_ptr)));
    const a_path = try std.fmt.allocPrint(allocator, "{s}/.zig-cache/tmp/{s}", .{ cwd, a_dir.sub_path });
    defer allocator.free(a_path);
    const b_path = try std.fmt.allocPrint(allocator, "{s}/.zig-cache/tmp/{s}", .{ cwd, b_dir.sub_path });
    defer allocator.free(b_path);

    var result = try discoverModelsMany(io, allocator, &.{ a_path, b_path });
    defer result.deinit();

    try std.testing.expectEqual(@as(usize, 3), result.models.len);
    // FIRST root wins the shared id: roots are ordered by the caller and the
    // first is the one downloads land in, so a stale copy elsewhere must not
    // shadow the live one.
    var shared_type: []const u8 = "";
    var saw_a = false;
    var saw_b = false;
    for (result.models) |m| {
        if (std.mem.eql(u8, m.id, "org/shared")) shared_type = m.model_type;
        if (std.mem.eql(u8, m.id, "org/only-in-a")) saw_a = true;
        if (std.mem.eql(u8, m.id, "org/only-in-b")) saw_b = true;
        // Every path must be absolute and under the root it came from, or the
        // registry stores a path nothing can open.
        try std.testing.expect(m.path.len > 0 and m.path[0] == '/');
    }
    try std.testing.expectEqualStrings("glm5_next", shared_type);
    try std.testing.expect(saw_a and saw_b);

    // One root behaves exactly like `discoverModels` — the multi path is the
    // only path, so the single-root case cannot be left behind.
    var one = try discoverModelsMany(io, allocator, &.{a_path});
    defer one.deinit();
    try std.testing.expectEqual(@as(usize, 2), one.models.len);

    // A root that does not exist is SKIPPED, not fatal: a user can unplug the
    // external drive their second folder lives on, and that must not stop the
    // server from serving everything else.
    var with_missing = try discoverModelsMany(io, allocator, &.{ a_path, "/nope/not/here", b_path });
    defer with_missing.deinit();
    try std.testing.expectEqual(@as(usize, 3), with_missing.models.len);

    // No roots at all is an empty result, never an error.
    var none = try discoverModelsMany(io, allocator, &.{});
    defer none.deinit();
    try std.testing.expectEqual(@as(usize, 0), none.models.len);
}

test "discovery measures a SYMLINKED (HF hub cache) model dir's real bytes" {
    try test_note.needArchs(&.{"mimo2"});
    const io = std.testing.io;
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();

    // HF hub-cache snapshot shape: every file is a symlink into ../../blobs.
    // bytes_on_disk feeds /v1/models, the app's RAM column AND
    // model_load.gateEstimateBytes — all of which saw ~0 for a 121 GB model.
    try tmp.dir.createDirPath(io, "blobs");
    try tmp.dir.writeFile(io, .{ .sub_path = "blobs/cfg", .data = "{\"model_type\":\"mimo_v2\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "blobs/w1", .data = "0123456789" });
    try tmp.dir.createDirPath(io, "org/snap-model");
    try tmp.dir.symLink(io, "../../blobs/cfg", "org/snap-model/config.json", .{});
    try tmp.dir.symLink(io, "../../blobs/w1", "org/snap-model/model.safetensors", .{});

    var result = try discoverModelsInDir(io, allocator, tmp.dir, "/root");
    defer result.deinit();

    try testing.expectEqual(@as(usize, 1), result.models.len);
    try testing.expectEqualStrings("org/snap-model", result.models[0].id);
    try testing.expectEqual(@as(?u64, 10), result.models[0].bytes_on_disk);
}

test "discovery counts shard bytes that come through symlinks leaving the pack" {
    try test_note.needArchs(&.{"mimo2"});
    const io = std.testing.io;
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();

    try tmp.dir.createDirPath(io, "elsewhere");
    try tmp.dir.writeFile(io, .{ .sub_path = "elsewhere/engram.safetensors", .data = "0123456789abcdef" });
    try tmp.dir.createDirPath(io, "pack");
    try tmp.dir.writeFile(io, .{ .sub_path = "pack/config.json", .data = "{\"model_type\":\"mimo_v2\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "pack/own.safetensors", .data = "0123" });
    try tmp.dir.symLink(io, "../elsewhere/engram.safetensors", "pack/engram.safetensors", .{});
    try tmp.dir.symLink(io, "own.safetensors", "pack/alias.safetensors", .{});

    var result = try discoverModelsInDir(io, allocator, tmp.dir, "/root");
    defer result.deinit();
    try testing.expectEqual(@as(usize, 1), result.models.len);
    try testing.expectEqual(@as(?u64, 24), result.models[0].bytes_on_disk);
    try testing.expectEqual(@as(u64, 16), result.models[0].bytes_linked);

    var pack_buf: [std.fs.max_path_bytes]u8 = undefined;
    var pack_dir = try tmp.dir.openDir(io, "pack", .{});
    defer pack_dir.close(io);
    const pack_len = try pack_dir.realPath(io, &pack_buf);
    const probe = try probeModelDir(io, allocator, pack_buf[0..pack_len]);
    try testing.expectEqual(@as(u64, 16), probe.bytes_linked);
}

test "bytes_on_disk leaves out a shard holding only tables its arch reads from the SSD (Engram / PLE), on discovery and by path" {
    try test_note.needArchs(&.{ "hy4flash", "dsv41", "qwen4" });
    const io = std.testing.io;
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const packs = [_]struct { dir: []const u8, model_type: []const u8, table: []const u8 }{
        .{ .dir = "hy4", .model_type = "hy_v4_flash", .table = "model.layers.1.engram_layer.multi_head_embedding.embedding.weight" },
        .{ .dir = "ds", .model_type = "deepseek_v41", .table = "layers.1.engram.embed.weight" },
        .{ .dir = "q4exp", .model_type = "qwen4_exp", .table = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight" },
        .{ .dir = "q4moe", .model_type = "qwen4_moe", .table = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight" },
    };
    for (packs) |pk| {
        var buf: [512]u8 = undefined;
        try tmp.dir.createDirPath(io, pk.dir);
        try tmp.dir.writeFile(io, .{ .sub_path = try std.fmt.bufPrint(&buf, "{s}/config.json", .{pk.dir}), .data = try std.fmt.bufPrint(buf[256..], "{{\"model_type\":\"{s}\"}}", .{pk.model_type}) });
        try tmp.dir.writeFile(io, .{ .sub_path = try std.fmt.bufPrint(&buf, "{s}/model-1.safetensors", .{pk.dir}), .data = "0123" });
        try tmp.dir.writeFile(io, .{ .sub_path = try std.fmt.bufPrint(&buf, "{s}/engram-1.safetensors", .{pk.dir}), .data = "0123456789abcdef" });
        try tmp.dir.writeFile(io, .{ .sub_path = try std.fmt.bufPrint(&buf, "{s}/model.safetensors.index.json", .{pk.dir}), .data = try std.fmt.bufPrint(buf[256..], "{{\"weight_map\":{{\"model.norm.weight\":\"model-1.safetensors\",\"{s}\":\"engram-1.safetensors\"}}}}", .{pk.table}) });
    }
    var result = try discoverModelsInDir(io, allocator, tmp.dir, "/root");
    defer result.deinit();
    try testing.expectEqual(@as(usize, packs.len), result.models.len);
    for (result.models) |m| {
        try testing.expectEqual(@as(?u64, 4), m.bytes_on_disk);
        try testing.expect(m.bytes_total.? >= 20);
    }
    for (packs) |pk| {
        var path_buf: [std.fs.max_path_bytes]u8 = undefined;
        var d = try tmp.dir.openDir(io, pk.dir, .{});
        defer d.close(io);
        const n = try d.realPath(io, &path_buf);
        const probe = try probeModelDir(io, allocator, path_buf[0..n]);
        try testing.expectEqual(@as(?u64, 4), probe.bytes_on_disk);
    }
}

test "bytes_total counts every regular file of the pack, a symlink at its target's size, and bytes_on_disk stays the weights" {
    try test_note.needArchs(&.{"mimo2"});
    const io = std.testing.io;
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();

    const cfg = "{\"model_type\":\"mimo_v2\"}";
    try tmp.dir.createDirPath(io, "elsewhere");
    try tmp.dir.writeFile(io, .{ .sub_path = "elsewhere/shared.bin", .data = "0123456789abcdef" });
    try tmp.dir.createDirPath(io, "pack/sub");
    try tmp.dir.writeFile(io, .{ .sub_path = "pack/config.json", .data = cfg });
    try tmp.dir.writeFile(io, .{ .sub_path = "pack/own.safetensors", .data = "0123" });
    var table: [100]u8 = undefined;
    @memset(&table, 'x');
    try tmp.dir.writeFile(io, .{ .sub_path = "pack/ngram_table.bin", .data = &table });
    try tmp.dir.writeFile(io, .{ .sub_path = "pack/sub/extra.bin", .data = "1234567" });
    try tmp.dir.symLink(io, "../elsewhere/shared.bin", "pack/shared.bin", .{});

    const want: u64 = cfg.len + 4 + 100 + 7 + 16;
    var result = try discoverModelsInDir(io, allocator, tmp.dir, "/root");
    defer result.deinit();
    try testing.expectEqual(@as(usize, 1), result.models.len);
    try testing.expectEqual(@as(?u64, 4), result.models[0].bytes_on_disk);
    try testing.expectEqual(@as(?u64, want), result.models[0].bytes_total);

    var pack_buf: [std.fs.max_path_bytes]u8 = undefined;
    var pack_dir = try tmp.dir.openDir(io, "pack", .{});
    defer pack_dir.close(io);
    const pack_len = try pack_dir.realPath(io, &pack_buf);
    const probe = try probeModelDir(io, allocator, pack_buf[0..pack_len]);
    try testing.expectEqual(@as(?u64, 4), probe.bytes_on_disk);
    try testing.expectEqual(@as(?u64, want), probe.bytes_total);
}

test "modelKindFromType labels every family (list TYPE column + run preflight)" {
    try test_note.needArchs(&.{ "qwen4", "mimo2" });
    try testing.expectEqual(ModelKind.chat, modelKindFromType("qwen4_exp"));
    try testing.expectEqual(ModelKind.chat, modelKindFromType("mimo_v2"));
    try testing.expectEqual(ModelKind.unsupported, modelKindFromType("gemma4"));
    try testing.expectEqual(ModelKind.unsupported, modelKindFromType("qwen3_5_moe"));
    // Drafter sidecars, and genuinely unsupported archs (media
    // generation included: it is no longer served).
    try testing.expectEqual(ModelKind.unsupported, modelKindFromType("flux2-klein-4b"));
    // DFlash sidecars ride the same `*_assistant` suffix rule — never listed
    // as primary models.
    try testing.expectEqual(ModelKind.drafter, modelKindFromType("glm5_next_assistant"));
    try testing.expectEqual(ModelKind.unsupported, modelKindFromType("vit"));
    // Labels stay column-friendly.
    try testing.expectEqualStrings("chat", ModelKind.chat.label());
}

test "every served arch classifies as chat, so `sushi run` accepts it" {
    for (@import("model.zig").served_model_types) |t| {
        if (arch_config.discovers(t)) try testing.expectEqual(ModelKind.chat, modelKindFromType(t));
    }
}

test "classifyModelPath: drafter dirs classify; junk is null" {
    const io = std.testing.io;
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();

    try tmp.dir.createDirPath(io, "drafter");
    try tmp.dir.writeFile(io, .{ .sub_path = "drafter/config.json", .data = "{\"model_type\":\"glm5_next_assistant\"}" });
    try tmp.dir.createDirPath(io, "junk");

    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root_len = try tmp.dir.realPath(io, &path_buf);
    const root = path_buf[0..root_len];

    const cases = .{
        .{ "drafter", ModelKind.drafter },
    };
    inline for (cases) |c| {
        const p = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ root, c[0] });
        defer allocator.free(p);
        try testing.expectEqual(c[1], classifyModelPath(io, allocator, p).?);
    }
    const junk = try std.fmt.allocPrint(allocator, "{s}/junk", .{root});
    defer allocator.free(junk);
    try testing.expect(classifyModelPath(io, allocator, junk) == null);
    try testing.expect(classifyModelPath(io, allocator, "") == null);
    try testing.expect(classifyModelPath(io, allocator, "rel/path") == null);
}

test "a DFlash2 sidecar (bare chat model_type + dflash_config) classifies as drafter, never listed" {
    // incoai/Qwen3.8-27B-DFlash2 ships `model_type: "qwen3"` — the
    // `*_assistant` suffix rule alone would register it as a standalone chat
    // model and die at cold load (no embed weights). Classification consults
    // the DFlash config contract too (dflash.isDflashConfigJson — the ONE
    // predicate the loader itself keys on).
    const io = std.testing.io;
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();

    const d2_config =
        \\{"model_type":"qwen3",
        \\ "dflash_config":{"block_size":8,"mask_token_id":248070,"target_layer_ids":[5,19],
        \\   "conv_kernel_size":2,"conv_group_size":16,"selector_rank":256,"selector_top_k":16},
        \\ "hidden_size":5120,"num_hidden_layers":5,"num_attention_heads":32,"head_dim":128,
        \\ "intermediate_size":17408,"rms_norm_eps":1e-6,"sliding_window":2048,
        \\ "layer_types":["sliding_attention","sliding_attention","sliding_attention","sliding_attention","sliding_attention"]}
    ;
    try tmp.dir.createDirPath(io, "d2");
    try tmp.dir.writeFile(io, .{ .sub_path = "d2/config.json", .data = d2_config });

    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root_len = try tmp.dir.realPath(io, &path_buf);
    const root = path_buf[0..root_len];
    const p = try std.fmt.allocPrint(allocator, "{s}/d2", .{root});
    defer allocator.free(p);
    try testing.expectEqual(ModelKind.drafter, classifyModelPath(io, allocator, p).?);

    // The discovery scan skips it entirely.
    var result = try discoverModels(io, allocator, root);
    defer result.deinit();
    try testing.expectEqual(@as(usize, 0), result.models.len);
}

test "a .gguf path or a directory holding one is a GGUF path, refused by name" {
    const io = std.testing.io;
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();

    try tmp.dir.createDirPath(io, "quants");
    try tmp.dir.writeFile(io, .{ .sub_path = "quants/model-Q4_K_M.gguf", .data = "GGUF" });
    try tmp.dir.createDirPath(io, "mlx");
    try tmp.dir.writeFile(io, .{ .sub_path = "mlx/config.json", .data = "{}" });

    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root_len = try tmp.dir.realPath(io, &path_buf);
    const root = path_buf[0..root_len];
    const quants = try std.fmt.allocPrint(allocator, "{s}/quants", .{root});
    defer allocator.free(quants);
    const mlx_dir = try std.fmt.allocPrint(allocator, "{s}/mlx", .{root});
    defer allocator.free(mlx_dir);

    try testing.expect(isGgufModelPath(io, quants));
    try testing.expect(isGgufModelPath(io, "/models/x.gguf"));
    try testing.expect(!isGgufModelPath(io, mlx_dir));
    try testing.expect(!isGgufModelPath(io, ""));
    try testing.expect(!isGgufModelPath(io, "relative/dir"));

    // Discovery does not list it: no config.json, so it is not model-shaped.
    var result = try discoverModelsInDir(io, allocator, tmp.dir, "/root");
    defer result.deinit();
    for (result.models) |m| try testing.expect(!std.mem.eql(u8, m.id, "quants"));
}

test "trimTrailingSlash" {
    try testing.expectEqualStrings("foo", trimTrailingSlash("foo/"));
    try testing.expectEqualStrings("foo", trimTrailingSlash("foo//"));
    try testing.expectEqualStrings("foo", trimTrailingSlash("foo"));
    try testing.expectEqualStrings("", trimTrailingSlash("//"));
}

test "lessThanById sorts ascending" {
    const a: DiscoveredModel = .{ .id = "a", .path = "x", .folder = .unset, .bytes_on_disk = null };
    const b: DiscoveredModel = .{ .id = "b", .path = "x", .folder = .unset, .bytes_on_disk = null };
    try testing.expect(lessThanById({}, a, b));
    try testing.expect(!lessThanById({}, b, a));
    try testing.expect(!lessThanById({}, a, a));
}

test "the supported model_type list is the served four" {
    for (@import("model.zig").served_model_types) |t| {
        try testing.expectEqual(@import("arch/registry.zig").ofModelType(t) != null, isSupportedModelType(t));
    }
    try testing.expectEqual(@import("arch/registry.zig").ofModelType("qwen4_exp") != null, isSupportedModelType("qwen4_exp_text"));
    // The config parse reads `glm5_next_text`; discovery has never listed it.
    try testing.expect(!isSupportedModelType("glm5_next_text"));
    for ([_][]const u8{ "qwen3", "qwen3_moe", "qwen3_5_moe", "gemma3_text", "gemma4", "llama", "lfm2", "lfm2_vl", "bert", "totally_made_up_arch" }) |t| {
        try testing.expect(!isSupportedModelType(t));
    }
}

test "isSupportedQuantMode accepts affine, mxfp4 and mxfp8, rejects nvfp4 and unknown" {
    try testing.expect(isSupportedQuantMode("affine"));
    try testing.expect(isSupportedQuantMode("mxfp4"));
    try testing.expect(isSupportedQuantMode("mxfp8"));
    try testing.expect(!isSupportedQuantMode("nvfp4"));
    try testing.expect(!isSupportedQuantMode("fp99"));
}

test "parseStubMeta mimo_v2 reports routed count and image input without video" {
    try test_note.needArchs(&.{"mimo2"});
    const m = parseStubMeta(testing.allocator,
        \\{"model_type":"mimo_v2", "num_hidden_layers":4, "hidden_size":384,
        \\ "n_routed_experts":16, "num_experts_per_tok":4, "moe_intermediate_size":192,
        \\ "moe_layer_freq":[0,1,1,1], "quantization":{"bits":4,"mode":"mxfp4"},
        \\ "vision_config":{}, "audio_config":{}, "video_token_id":151656}
    , true);
    try testing.expect(m.found and m.has_chat and m.is_moe);
    try testing.expectEqual(@as(u32, 16), m.num_experts);
    try testing.expectEqual(@as(u32, 1), m.first_moe_layer);
    try testing.expectEqual(@as(u32, 4), m.quant_bits);
    try testing.expect(m.has_vision and !m.has_video and !m.has_mtp);
}

test "mimo_v2 streaming discovery validates MXFP4 headers without a PLE table" {
    try test_note.needArchs(&.{"mimo2"});
    const a = testing.allocator;
    try testing.expect(isSupportedModelType("mimo_v2"));
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const bytes = try expert_stream_fixtures.writeTinyMxfp4Checkpoint(a, tmp.dir, 4, 64, 32);
    defer a.free(bytes);
    try tmp.dir.writeFile(testing.io, .{
        .sub_path = "config.json",
        .data =
        \\{"model_type":"mimo_v2", "num_hidden_layers":2, "hidden_size":64,
        \\ "n_routed_experts":4, "num_experts_per_tok":2, "moe_intermediate_size":32,
        \\ "moe_layer_freq":[0,1], "quantization":{"bits":4,"mode":"mxfp4"}}
        ,
    });
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const n = try tmp.dir.realPath(testing.io, &path_buf);
    const path = path_buf[0..n];
    try testing.expectEqual(expert_quant.Layout.mxfp4_split, streamingIndexComplete(testing.io, a, path).?);
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "mxfp4.safetensors", .data = bytes[0..16] });
    try testing.expect(streamingIndexComplete(testing.io, a, path) == null);
}

test "real mimo_v2 original checkpoint discovers complete streamed expert headers" {
    const source = std.c.getenv("MIMO_V2_SOURCE") orelse return error.SkipZigTest;
    const layout = streamingIndexComplete(testing.io, testing.allocator, std.mem.span(source)) orelse
        return error.IncompleteMimoSource;
    try testing.expectEqual(expert_quant.Layout.mxfp4_individual, layout);
}

test "mimo_v2 original source discovery validates individual MXFP4 tensors" {
    try test_note.needArchs(&.{"mimo2"});
    const a = testing.allocator;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const bytes = try expert_quant.writeTinyMxfp4IndividualCheckpoint(a, tmp.dir, 4, 64, 32);
    defer a.free(bytes);
    try tmp.dir.writeFile(testing.io, .{
        .sub_path = "config.json",
        .data =
        \\{"model_type":"mimo_v2", "num_hidden_layers":2, "hidden_size":64,
        \\ "n_routed_experts":4, "num_experts_per_tok":2, "moe_intermediate_size":32,
        \\ "moe_layer_freq":[0,1], "quantization_config":{"quant_method":"fp8","store_dtype":"mxfp4"}}
        ,
    });
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const n = try tmp.dir.realPath(testing.io, &path_buf);
    try testing.expectEqual(expert_quant.Layout.mxfp4_individual, streamingIndexComplete(testing.io, a, path_buf[0..n]).?);
}

test "parseStubMeta extracts dims/ctx/quant/MoE + chat/vision capabilities" {
    const a = testing.allocator;
    // MoE chat model (Qwen3-Coder-30B-A3B shape), chat template present.
    {
        const json =
            \\{"model_type":"qwen4_exp","vocab_size":151936,"hidden_size":2048,
            \\"num_hidden_layers":48,"max_position_embeddings":262144,
            \\"num_experts":128,"num_experts_per_tok":8,"quantization":{"bits":8,"group_size":64}}
        ;
        const m = parseStubMeta(a, json, true);
        try testing.expect(m.found);
        try testing.expectEqual(@as(u32, 151936), m.vocab_size);
        try testing.expectEqual(@as(u32, 2048), m.hidden_size);
        try testing.expectEqual(@as(u32, 48), m.num_hidden_layers);
        try testing.expectEqual(@as(u32, 262144), m.max_position_embeddings);
        try testing.expectEqual(@as(u32, 8), m.quant_bits);
        try testing.expect(m.is_moe);
        try testing.expect(m.has_chat); // template present, not encoder
        try testing.expect(!m.has_vision);
    }
    // Dense model, no template → no chat caps; no quant block → 0 bits.
    {
        const json =
            \\{"model_type":"qwen4_exp","hidden_size":5120,"num_attention_heads":40,
            \\"max_position_embeddings":32768}
        ;
        const m = parseStubMeta(a, json, false);
        try testing.expect(m.found);
        try testing.expect(!m.is_moe);
        try testing.expect(!m.has_chat);
        try testing.expectEqual(@as(u32, 0), m.quant_bits);
        try testing.expectEqual(@as(u32, 32768), m.max_position_embeddings);
    }
    // Vision: vision_config on a non-_text arch → has_vision.
    {
        const m = parseStubMeta(a, "{\"model_type\":\"qwen4_exp\",\"vision_config\":{\"hidden_size\":1152}}", true);
        try testing.expect(m.has_vision);
    }
    // …but a `_text` arch with a vestigial vision_config must NOT report vision.
    {
        const m = parseStubMeta(a, "{\"model_type\":\"qwen4_exp_text\",\"vision_config\":{}}", true);
        try testing.expect(!m.has_vision);
    }
    // A MULTIMODAL checkpoint keeps every text dim under `text_config` — the
    // root carries only model_type / vision_config / quantization. Reading the
    // root alone reported hidden=0, layers=0, ctx=0, is_moe=false on /v1/models
    // for EVERY unloaded multimodal model (which is most of them),
    // so a client couldn't tell a 128-expert MoE from a dense model without
    // cold-loading 16 GB of weights. Same class as the "Config fields omitted
    // by nested text_config" gotcha, different parser.
    {
        const json =
            \\{"model_type":"qwen4_exp","vision_config":{"hidden_size":1152},
            \\"quantization":{"bits":4,"group_size":32},
            \\"text_config":{"vocab_size":262144,"hidden_size":2560,"num_hidden_layers":62,
            \\"max_position_embeddings":131072,"num_experts":128,"top_k_experts":8}}
        ;
        const m = parseStubMeta(a, json, true);
        try testing.expect(m.found);
        try testing.expectEqual(@as(u32, 262144), m.vocab_size);
        try testing.expectEqual(@as(u32, 2560), m.hidden_size);
        try testing.expectEqual(@as(u32, 62), m.num_hidden_layers);
        try testing.expectEqual(@as(u32, 131072), m.max_position_embeddings);
        try testing.expectEqual(@as(u32, 4), m.quant_bits); // still root-level
        try testing.expect(m.is_moe);
        try testing.expect(m.has_vision);
    }
    // A flat checkpoint whose text_config is absent keeps reading the root, and
    // a nested block that OMITS a field falls back to the root rather than
    // reporting 0 (mirrors the model.zig text_config merge).
    {
        const json =
            \\{"model_type":"qwen4_exp","max_position_embeddings":8192,
            \\"text_config":{"hidden_size":3840}}
        ;
        const m = parseStubMeta(a, json, true);
        try testing.expectEqual(@as(u32, 3840), m.hidden_size);
        try testing.expectEqual(@as(u32, 8192), m.max_position_embeddings);
    }
    // A MoE nests its expert count too.
    {
        const m = parseStubMeta(a, "{\"model_type\":\"qwen4_exp\",\"text_config\":{\"num_experts\":256}}", true);
        try testing.expect(m.is_moe);
    }
    // Malformed → found=false.
    {
        const m = parseStubMeta(a, "not json", true);
        try testing.expect(!m.found);
    }
}

test "parseStubMeta records presence and fails closed on legacy/invalid expert_quant, trunk_quant, and mtp_quant" {
    const a = testing.allocator;
    // Legacy `format: "exs"` expert_quant must not default codebook to `.mul1`.
    {
        const m = parseStubMeta(a, "{\"model_type\":\"qwen4_exp\",\"expert_quant\":{\"format\":\"exs\",\"k\":2.5,\"codebook\":\"spec1\"}}", true);
        try testing.expect(m.found and m.expert_quant_present and m.quantized_experts);
        try testing.expectEqual(@as(?expert_quant.expert_exl3.Codebook, null), m.expert_quant_codebook);
    }
    // Non-object expert_quant sets expert_quant_present with null codebook.
    {
        const m = parseStubMeta(a, "{\"model_type\":\"qwen4_exp\",\"expert_quant\":4}", true);
        try testing.expect(m.found and m.expert_quant_present and !m.quantized_experts);
        try testing.expectEqual(@as(?expert_quant.expert_exl3.Codebook, null), m.expert_quant_codebook);
    }
    // Invalid trunk_quant sets trunk_quant_present with null codebook (must not masquerade as affine trunk).
    {
        const m = parseStubMeta(a, "{\"model_type\":\"qwen4_exp\",\"trunk_quant\":{\"format\":\"stq\"}}", true);
        try testing.expect(m.found and m.trunk_quant_present);
        try testing.expectEqual(@as(?expert_quant.expert_exl3.Codebook, null), m.trunk_quant_codebook);
    }
    // Valid EXL3 mtp_quant records codebook; pair_major and invalid mtp_quant leave codebook null with present=true.
    {
        const m = parseStubMeta(a, "{\"model_type\":\"qwen4_exp\",\"mtp_quant\":{\"format\":\"exl3\",\"k\":4,\"codebook\":\"mcg\",\"window\":15}}", true);
        try testing.expect(m.found and m.mtp_quant_present);
        try testing.expectEqual(@as(?expert_quant.expert_exl3.Codebook, .mcg), m.mtp_quant_codebook);
    }
    {
        const m = parseStubMeta(a, "{\"model_type\":\"qwen4_exp\",\"mtp_quant\":{\"format\":\"exl3\",\"k\":4,\"codebook\":\"alpha\",\"window\":15}}", true);
        try testing.expect(m.found and m.mtp_quant_present);
        try testing.expectEqual(@as(?expert_quant.expert_exl3.Codebook, .alpha), m.mtp_quant_codebook);
    }
    {
        const m = parseStubMeta(a, "{\"model_type\":\"qwen4_exp\",\"mtp_quant\":{\"format\":\"stq\",\"k\":4,\"codebook\":\"spec1\",\"window\":15,\"codebook_table\":\"spec1-w15\",\"codebook_digest\":\"37f72431\",\"tile_order\":\"pair_major\"}}", true);
        try testing.expect(m.found and m.mtp_quant_present);
        try testing.expectEqual(@as(?expert_quant.expert_exl3.Codebook, null), m.mtp_quant_codebook);
    }
}

test "readStubMeta: has_mtp follows the checkpoint's MTP head" {
    try test_note.needArchs(&.{"qwen4"});
    const io = std.testing.io;
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "m");
    try tmp.dir.writeFile(io, .{ .sub_path = "m/config.json", .data = "{\"model_type\":\"qwen4_exp\",\"hidden_size\":8}" });
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root_len = try tmp.dir.realPath(io, &path_buf);
    const model_dir = try std.fmt.allocPrint(allocator, "{s}/m", .{path_buf[0..root_len]});
    defer allocator.free(model_dir);

    try std.testing.expect(!readStubMeta(io, allocator, model_dir).has_mtp);
    // qwen4_exp / qwen4_moe packs advertise either the converted `language_model.mtp.` key or native HF `mtp.`.
    try tmp.dir.writeFile(io, .{ .sub_path = "m/model.safetensors.index.json", .data =
        \\{"weight_map":{"language_model.mtp.fc_hidden.weight":"model-00002.safetensors"}}
    });
    try std.testing.expect(readStubMeta(io, allocator, model_dir).has_mtp);
    try tmp.dir.writeFile(io, .{ .sub_path = "m/config.json", .data = "{\"model_type\":\"qwen4_moe\",\"hidden_size\":8}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "m/model.safetensors.index.json", .data =
        \\{"weight_map":{"mtp.fc_hidden.weight":"model-00033-of-00033.safetensors"}}
    });
    try std.testing.expect(readStubMeta(io, allocator, model_dir).has_mtp);
}

test "readStubMeta frees the config it parses for the context cap, pack revision included" {
    const io = std.testing.io;
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "m");
    const glm = @embedFile("fixtures/glm5_config.json");
    const stamped = try std.mem.concat(allocator, u8, &.{ "{\"pack_revision\":{\"id\":\"2.0\",\"unstamped\":[\"engram-a.safetensors\",\"engram-b.safetensors\"]},", glm[std.mem.indexOfScalar(u8, glm, '{').? + 1 ..] });
    defer allocator.free(stamped);
    try tmp.dir.writeFile(io, .{ .sub_path = "m/config.json", .data = stamped });
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root_len = try tmp.dir.realPath(io, &path_buf);
    const model_dir = try std.fmt.allocPrint(allocator, "{s}/m", .{path_buf[0..root_len]});
    defer allocator.free(model_dir);

    try std.testing.expect(readStubMeta(io, allocator, model_dir).context_cap > 0);
}

test "readStubMetaCached serves a memo hit and misses when ANY file it reads changes" {
    try test_note.needArchs(&.{"qwen4"});
    const io = std.testing.io;
    const allocator = std.testing.allocator;
    defer clearStubMetaCache(io);
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "m");
    // Two configs of the SAME size: swapping them under an unchanged mtime must
    // still serve the memoized meta — the only way that happens is no re-parse.
    const cfg_64 = "{\"model_type\":\"qwen4_exp\",\"hidden_size\":64}";
    const cfg_99 = "{\"model_type\":\"qwen4_exp\",\"hidden_size\":99}";
    try testing.expectEqual(cfg_64.len, cfg_99.len);
    try tmp.dir.writeFile(io, .{ .sub_path = "m/config.json", .data = cfg_64 });
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root_len = try tmp.dir.realPath(io, &path_buf);
    const model_dir = try std.fmt.allocPrint(allocator, "{s}/m", .{path_buf[0..root_len]});
    defer allocator.free(model_dir);

    try testing.expect(readStubMetaCached(io, allocator, model_dir).found);
    try testing.expectEqual(@as(u32, 64), readStubMetaCached(io, allocator, model_dir).hidden_size);

    const before = try tmp.dir.statFile(io, "m/config.json", .{});
    try tmp.dir.writeFile(io, .{ .sub_path = "m/config.json", .data = cfg_99 });
    try tmp.dir.setTimestamps(io, "m/config.json", .{ .modify_timestamp = .{ .new = before.mtime } });
    // Fingerprint unchanged ⇒ cached meta, and the uncached read proves the file now says 99.
    try testing.expectEqual(@as(u32, 64), readStubMetaCached(io, allocator, model_dir).hidden_size);
    try testing.expectEqual(@as(u32, 99), readStubMeta(io, allocator, model_dir).hidden_size);

    // A real edit moves the mtime and misses.
    try tmp.dir.setTimestamps(io, "m/config.json", .{ .modify_timestamp = .{ .new = .{ .nanoseconds = before.mtime.nanoseconds + std.time.ns_per_s } } });
    try testing.expectEqual(@as(u32, 99), readStubMetaCached(io, allocator, model_dir).hidden_size);

    // Every other file the fingerprint covers invalidates too.
    try testing.expect(!readStubMetaCached(io, allocator, model_dir).has_mtp);
    try tmp.dir.writeFile(io, .{ .sub_path = "m/model.safetensors.index.json", .data =
        \\{"weight_map":{"mtp.fc_hidden.weight":"model-00002.safetensors"}}
    });
    try testing.expect(readStubMetaCached(io, allocator, model_dir).has_mtp);

    try testing.expectEqual(@as(?bool, null), readStubMetaCached(io, allocator, model_dir).enable_thinking);
    try tmp.dir.writeFile(io, .{ .sub_path = "m/generation_config.json", .data =
        \\{"default_chat_template_kwargs":{"enable_thinking":true}}
    });
    try testing.expectEqual(@as(?bool, true), readStubMetaCached(io, allocator, model_dir).enable_thinking);
}

test "readStubMetaCached answers a missing or corrupt dir exactly as the uncached read" {
    const io = std.testing.io;
    const allocator = std.testing.allocator;
    defer clearStubMetaCache(io);
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "m");
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root_len = try tmp.dir.realPath(io, &path_buf);
    const model_dir = try std.fmt.allocPrint(allocator, "{s}/m", .{path_buf[0..root_len]});
    defer allocator.free(model_dir);
    const gone_dir = try std.fmt.allocPrint(allocator, "{s}/nope", .{path_buf[0..root_len]});
    defer allocator.free(gone_dir);

    // A dir that is not there yet: no entry is memoized, so creating it reads it.
    try testing.expect(!readStubMetaCached(io, allocator, gone_dir).found);
    try testing.expect(!readStubMeta(io, allocator, gone_dir).found);
    try tmp.dir.writeFile(io, .{ .sub_path = "m/config.json", .data = "{\"model_type\":\"qwen4_exp\",\"hidden_size\":64}" });
    try testing.expect(readStubMetaCached(io, allocator, model_dir).found);

    // A corrupt config.json: both reads say not-found, and the cache keeps nothing
    // for it (the dir may heal at any moment).
    try tmp.dir.writeFile(io, .{ .sub_path = "m/config.json", .data = "not json" });
    const cached = readStubMetaCached(io, allocator, model_dir);
    const uncached = readStubMeta(io, allocator, model_dir);
    try testing.expect(!cached.found and !uncached.found);
    try testing.expectEqual(uncached.hidden_size, cached.hidden_size);
    try testing.expectEqual(uncached.has_mtp, cached.has_mtp);

    // A config.json that disappears: both reads say not-found again.
    try tmp.dir.deleteFile(io, "m/config.json");
    try testing.expect(!readStubMetaCached(io, allocator, model_dir).found);
    try testing.expect(!readStubMeta(io, allocator, model_dir).found);
}

test "StubMetaCache bounds itself at capacity and replaces a stale entry in place" {
    const io = std.testing.io;
    const allocator = std.testing.allocator;
    const cap = StubMetaCache.capacity;
    var cache: StubMetaCache = .{};
    defer cache.deinit(allocator, io);
    const fp: StubMetaFingerprint = .{};
    var key_buf: [32]u8 = undefined;

    var i: u32 = 0;
    while (i < cap + 3) : (i += 1) {
        const key = try std.fmt.bufPrint(&key_buf, "/models/m{d}", .{i});
        try cache.put(allocator, io, key, fp, .{ .found = true, .hidden_size = i });
    }
    try testing.expectEqual(cap, cache.entries.items.len);
    // A full cache evicts its oldest entries one at a time: the newest `cap` stay, the 3 oldest are gone.
    var last_buf: [32]u8 = undefined;
    const last = try std.fmt.bufPrint(&last_buf, "/models/m{d}", .{cap + 2});
    try testing.expectEqual(@as(u32, cap + 2), cache.get(io, last, &fp).?.hidden_size);
    try testing.expect(cache.get(io, "/models/m0", &fp) == null);
    try testing.expect(cache.get(io, "/models/m2", &fp) == null);
    try testing.expectEqual(@as(u32, 3), cache.get(io, "/models/m3", &fp).?.hidden_size);

    // Another fingerprint of the same path misses, and re-putting replaces it in place.
    var other: StubMetaFingerprint = .{};
    other.files[0] = .{ .present = true, .size = 7, .mtime_ns = 9 };
    try testing.expect(cache.get(io, last, &other) == null);
    try cache.put(allocator, io, last, other, .{ .found = true, .hidden_size = 4096 });
    try testing.expectEqual(cap, cache.entries.items.len);
    try testing.expectEqual(@as(u32, 4096), cache.get(io, last, &other).?.hidden_size);
}

test "StubMetaCache keeps every entry when an insert runs out of memory" {
    const io = std.testing.io;
    var cache: StubMetaCache = .{};
    defer cache.deinit(std.testing.allocator, io);
    const fp: StubMetaFingerprint = .{};
    var key_buf: [32]u8 = undefined;
    var i: u32 = 0;
    while (i < StubMetaCache.capacity) : (i += 1) {
        const key = try std.fmt.bufPrint(&key_buf, "/models/m{d}", .{i});
        try cache.put(std.testing.allocator, io, key, fp, .{ .found = true, .hidden_size = i });
    }
    // A full cache whose next key copy fails: nothing may be evicted.
    var failing = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = 0 });
    try expectError(error.OutOfMemory, cache.put(failing.allocator(), io, "/models/new", fp, .{ .found = true }));
    try std.testing.expectEqual(StubMetaCache.capacity, cache.entries.items.len);
    try std.testing.expectEqual(@as(u32, 0), cache.get(io, "/models/m0", &fp).?.hidden_size);
}

test "StubMetaFingerprint misses when only model-settings.json changed" {
    const a: StubMetaFingerprint = .{};
    var b: StubMetaFingerprint = .{};
    try std.testing.expect(a.eql(&b));
    b.settings = .{ .present = true, .size = 40, .mtime_ns = 5, .inode = 9 };
    try std.testing.expect(!a.eql(&b));
}

test "discovery skips a config.json whose root is not an object and drops a size past u32" {
    const io = std.testing.io;
    const allocator = std.testing.allocator;
    try std.testing.expectEqual(@as(u32, 0), parseStubMeta(allocator, "{\"hidden_size\":4294967297}", false).hidden_size);
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    for ([_][]const u8{ "[]", "null", "false", "17", "\"qwen4_exp\"", "[{}]" }) |content| {
        try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = content });
        try std.testing.expect(peekConfig(io, allocator, tmp.dir, ".") == .missing_or_unparseable);
    }
}

/// Test helper: a `<sub>/config.json` of a served arch, with no weights: `pack_state` does not call it loadable.
pub fn writePackStub(io: std.Io, dir: std.Io.Dir, sub: []const u8) !void {
    try dir.createDirPath(io, sub);
    const path = try std.fmt.allocPrint(std.testing.allocator, "{s}/config.json", .{sub});
    defer std.testing.allocator.free(path);
    const body = try std.fmt.allocPrint(std.testing.allocator, "{{\"model_type\":\"{s}\"}}", .{@import("arch/registry.zig").served_model_types[0]});
    defer std.testing.allocator.free(body);
    try dir.writeFile(io, .{ .sub_path = path, .data = body });
}

/// `writePackStub` plus the one weights file discovery needs to list the folder.
pub fn writeLoadablePackStub(io: std.Io, dir: std.Io.Dir, sub: []const u8) !void {
    try writePackStub(io, dir, sub);
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    try dir.writeFile(io, .{ .sub_path = try std.fmt.bufPrint(&buf, "{s}/model.safetensors", .{sub}), .data = "x" });
}

test "discovery below a root skips tiny-models, test-fixtures and dot folders at every depth, but a named root is scanned" {
    try std.testing.expect(isFixturesDirName("tiny-models"));
    try std.testing.expect(isFixturesDirName("test-fixtures"));
    try std.testing.expect(!isFixturesDirName("beamster"));
    try std.testing.expect(!isFixturesDirName(""));
    const io = std.testing.io;
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    try writeLoadablePackStub(io, tmp.dir, "org/pack");
    try writeLoadablePackStub(io, tmp.dir, "tiny-models/x");
    try writeLoadablePackStub(io, tmp.dir, "org/tiny-models");
    try writeLoadablePackStub(io, tmp.dir, "test-fixtures/z");
    try writeLoadablePackStub(io, tmp.dir, "org/test-fixtures");
    try writeLoadablePackStub(io, tmp.dir, ".hidden/y");
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = path_buf[0..try tmp.dir.realPath(io, &path_buf)];

    var parent = try discoverModelsMany(io, allocator, &.{root});
    defer parent.deinit();
    try std.testing.expectEqual(@as(usize, 1), parent.models.len);
    try std.testing.expectEqualStrings("org/pack", parent.models[0].id);

    const tiny_root = try std.fmt.allocPrint(allocator, "{s}/tiny-models", .{root});
    defer allocator.free(tiny_root);
    var named_tiny = try discoverModelsMany(io, allocator, &.{tiny_root});
    defer named_tiny.deinit();
    try std.testing.expectEqual(@as(usize, 1), named_tiny.models.len);
    try std.testing.expectEqualStrings("x", named_tiny.models[0].id);

    const legacy_root = try std.fmt.allocPrint(allocator, "{s}/test-fixtures", .{root});
    defer allocator.free(legacy_root);
    var named_legacy = try discoverModelsMany(io, allocator, &.{legacy_root});
    defer named_legacy.deinit();
    try std.testing.expectEqual(@as(usize, 1), named_legacy.models.len);
    try std.testing.expectEqualStrings("z", named_legacy.models[0].id);
}

test "a stub states what its arch wires: the dense prefix from moe_layer_freq, the first routed layer, video" {
    const built = @import("arch/registry.zig").ofModelType;
    if (built("mimo_v2") != null) {
        const mimo = parseStubMeta(testing.allocator, "{\"model_type\":\"mimo_v2\",\"num_hidden_layers\":3,\"moe_layer_freq\":[0,0,1],\"vision_config\":{},\"video_token_id\":9}", true);
        try testing.expectEqual(@as(u32, 2), mimo.first_moe_layer);
        try testing.expect(mimo.has_vision and !mimo.has_video);
        try testing.expectEqual(@as(u16, 1), factsOf("mimo_v2").stub_first_moe);
    }
    if (built("qwen4_exp") != null) {
        const qwen = parseStubMeta(testing.allocator, "{\"model_type\":\"qwen4_exp\",\"num_hidden_layers\":3,\"moe_layer_freq\":[0,0,1],\"vision_config\":{},\"video_token_id\":9}", true);
        try testing.expectEqual(@as(u32, 0), qwen.first_moe_layer);
        try testing.expect(qwen.has_vision and qwen.has_video);
        try testing.expectEqual(@as(u16, 0), factsOf("qwen4_exp").stub_first_moe);
    }
    try testing.expectEqual(@as(u16, 0), factsOf("not_an_arch").stub_first_moe);
}

test "parseStubMeta: an arch that renders its own chat template is chat-capable without a template file" {
    try test_note.needArchs(&.{"dsv41"});
    const dsv = parseStubMeta(testing.allocator,
        \\{"model_type":"deepseek_v41", "num_hidden_layers":4, "hidden_size":384, "vision_config":{}}
    , false);
    try testing.expect(dsv.found and dsv.has_chat);
    const qwen = parseStubMeta(testing.allocator,
        \\{"model_type":"qwen4_exp", "num_hidden_layers":4, "hidden_size":384}
    , false);
    try testing.expect(qwen.found and !qwen.has_chat);
}

test "a missing default models folder is quiet, a missing --model-dir is not" {
    try std.testing.expect(isUnusedDefaultRoot("/h/.sushi/models", error.FileNotFound, "/h"));
    try std.testing.expect(!isUnusedDefaultRoot("/h/.sushi/models", error.AccessDenied, "/h"));
    try std.testing.expect(!isUnusedDefaultRoot("/elsewhere/models", error.FileNotFound, "/h"));
    try std.testing.expect(!isUnusedDefaultRoot("/h/.sushi/models", error.FileNotFound, ""));
}

test "parseStubMeta: the RoPE the config.json itself declares, native window first, whatever a setting would change" {
    const a = std.testing.allocator;
    const native = parseStubMeta(a, "{\"model_type\":\"qwen4_exp\",\"text_config\":{\"max_position_embeddings\":262144,\"rope_parameters\":{\"rope_type\":\"default\",\"original_max_position_embeddings\":1}}}", true);
    try std.testing.expect(!native.rope.yarn);
    try std.testing.expectEqual(@as(u32, 262144), native.rope.native);
    try std.testing.expectEqual(@as(u32, 262144), native.rope.window);

    const yarn = parseStubMeta(a, "{\"model_type\":\"qwen4_exp\",\"text_config\":{\"max_position_embeddings\":1048576,\"rope_parameters\":{\"rope_type\":\"yarn\",\"factor\":4.0,\"original_max_position_embeddings\":262144}}}", true);
    try std.testing.expect(yarn.rope.yarn);
    try std.testing.expectEqual(@as(f32, 4), yarn.rope.factor);
    try std.testing.expectEqual(@as(u32, 262144), yarn.rope.native);
    try std.testing.expectEqual(@as(u32, 1048576), yarn.rope.window);

    const flat = parseStubMeta(a, "{\"model_type\":\"qwen4_exp\",\"max_position_embeddings\":32768}", true);
    try std.testing.expectEqual(@as(u32, 32768), flat.rope.native);
}

fn writeTestShard(io: std.Io, dir: std.Io.Dir, sub_path: []const u8, names: []const []const u8) !void {
    const a = std.testing.allocator;
    var header: std.ArrayList(u8) = .empty;
    defer header.deinit(a);
    try header.append(a, '{');
    for (names, 0..) |n, i| {
        if (i > 0) try header.append(a, ',');
        const part = try std.fmt.allocPrint(a, "\"{s}\":{{\"dtype\":\"U8\",\"shape\":[4],\"data_offsets\":[{d},{d}]}}", .{ n, i * 4, i * 4 + 4 });
        defer a.free(part);
        try header.appendSlice(a, part);
    }
    try header.append(a, '}');
    var file: std.ArrayList(u8) = .empty;
    defer file.deinit(a);
    var len: [8]u8 = undefined;
    std.mem.writeInt(u64, &len, header.items.len, .little);
    try file.appendSlice(a, &len);
    try file.appendSlice(a, header.items);
    try file.appendNTimes(a, 'x', names.len * 4);
    try dir.writeFile(io, .{ .sub_path = sub_path, .data = file.items });
}

test "a pack with no index leaves out a shard whose every tensor is an arch SSD table" {
    try test_note.needArchs(&.{ "hy4flash", "dsv41", "qwen4" });
    const io = std.testing.io;
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const packs = [_]struct { dir: []const u8, config: []const u8, table: []const u8 }{
        .{ .dir = "hy4", .config = "{\"model_type\":\"hy_v4_flash\"}", .table = "model.layers.1.engram_layer.multi_head_embedding.embedding.weight" },
        .{ .dir = "ds", .config = "{\"model_type\":\"deepseek_v41\"}", .table = "layers.1.engram.embed.weight" },
        .{ .dir = "q4", .config = "{\"model_type\":\"qwen4_moe\"}", .table = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight" },
    };
    for (packs) |pk| {
        const table = pk.table;
        try tmp.dir.createDirPath(io, pk.dir);
        var buf: [64]u8 = undefined;
        try tmp.dir.writeFile(io, .{ .sub_path = try std.fmt.bufPrint(&buf, "{s}/config.json", .{pk.dir}), .data = pk.config });
        try tmp.dir.writeFile(io, .{ .sub_path = try std.fmt.bufPrint(&buf, "{s}/model.safetensors", .{pk.dir}), .data = "0123" });
        try writeTestShard(io, tmp.dir, try std.fmt.bufPrint(&buf, "{s}/engram-model.safetensors", .{pk.dir}), &.{table});
        // A shard holding a trunk tensor beside a table is weights.
        try writeTestShard(io, tmp.dir, try std.fmt.bufPrint(&buf, "{s}/mixed.safetensors", .{pk.dir}), &.{ table, "model.norm.weight" });
    }
    var result = try discoverModelsInDir(io, allocator, tmp.dir, "/root");
    defer result.deinit();
    try std.testing.expectEqual(@as(usize, packs.len), result.models.len);
    for (packs) |pk| {
        var buf: [64]u8 = undefined;
        const mixed_len = (try tmp.dir.statFile(io, try std.fmt.bufPrint(&buf, "{s}/mixed.safetensors", .{pk.dir}), .{})).size;
        for (result.models) |m| if (std.mem.eql(u8, m.id, pk.dir)) try std.testing.expectEqual(@as(?u64, 4 + mixed_len), m.bytes_on_disk);
        var path_buf: [std.fs.max_path_bytes]u8 = undefined;
        var d = try tmp.dir.openDir(io, pk.dir, .{});
        defer d.close(io);
        const n = try d.realPath(io, &path_buf);
        const probe = try probeModelDir(io, allocator, path_buf[0..n]);
        try std.testing.expectEqual(@as(?u64, 4 + mixed_len), probe.bytes_on_disk);
    }
}

test "a stale index leaves out an arch SSD table shard by its header, not by the stale index's names" {
    try test_note.needArchs(&.{"hy4flash"});
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const table = "model.layers.1.engram_layer.multi_head_embedding.embedding.weight";
    try tmp.dir.createDirPath(io, "hy4");
    try tmp.dir.writeFile(io, .{ .sub_path = "hy4/config.json", .data = "{\"model_type\":\"hy_v4_flash\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "hy4/model-1.safetensors", .data = "0123" });
    // The index names no shard present: stale, so the headers decide.
    try writeTestShard(io, tmp.dir, "hy4/old.safetensors", &.{table});
    try tmp.dir.writeFile(io, .{ .sub_path = "hy4/model.safetensors.index.json", .data = "{\"weight_map\":{\"model.norm.weight\":\"gone.safetensors\"}}" });
    var d = try tmp.dir.openDir(io, "hy4", .{ .iterate = true });
    defer d.close(io);
    const w = weightBytes(io, d, "hy_v4_flash");
    try std.testing.expectEqual(@as(?u64, 4), w.bytes);
}

test "hf cache root: HF_HUB_CACHE > HF_HOME/hub > XDG_CACHE_HOME/huggingface/hub > HOME/.cache/huggingface/hub" {
    const a = std.testing.allocator;
    const Case = struct { env: HfCacheEnv, want: ?[]const u8 };
    for ([_]Case{
        .{ .env = .{ .hf_hub_cache = "/custom/hub/", .hf_home = "/hf", .xdg_cache_home = "/xdg", .home = "/home" }, .want = "/custom/hub" },
        .{ .env = .{ .hf_hub_cache = "", .hf_home = "/hf/", .xdg_cache_home = "/xdg", .home = "/home" }, .want = "/hf/hub" },
        .{ .env = .{ .hf_home = "~/my-hf", .home = "/home" }, .want = "/home/my-hf/hub" },
        .{ .env = .{ .xdg_cache_home = "/xdg/", .home = "/home" }, .want = "/xdg/huggingface/hub" },
        .{ .env = .{ .xdg_cache_home = "relative/xdg", .home = "/home" }, .want = "/home/.cache/huggingface/hub" },
        .{ .env = .{ .home = "/home/" }, .want = "/home/.cache/huggingface/hub" },
        .{ .env = .{ .hf_hub_cache = "relative/path", .home = "/home" }, .want = null },
        .{ .env = .{}, .want = null },
    }) |c| {
        const got = try resolveHfHubCacheRoot(a, c.env);
        defer if (got) |g| a.free(g);
        if (c.want) |w| {
            try std.testing.expect(got != null);
            try std.testing.expectEqualStrings(w, got.?);
        } else {
            try std.testing.expectEqual(@as(?[]u8, null), got);
        }
    }
    try std.testing.expect(isUnusedDefaultRootWithEnv("/h/.cache/huggingface/hub", error.FileNotFound, .{ .home = "/h" }));
    try std.testing.expect(isUnusedDefaultRootWithEnv("/hf/hub", error.FileNotFound, .{ .hf_home = "/hf", .home = "/h" }));
    try std.testing.expect(!isUnusedDefaultRootWithEnv("/h/.cache/huggingface/hub", error.AccessDenied, .{ .home = "/h" }));
}

test "hf cache repo name: models--org--repo decodes and encodes cleanly, preserving -- in repo names" {
    var buf: [128]u8 = undefined;
    try std.testing.expectEqualStrings("beamster/Qwen3.8-35B-Sushi", parseHfCacheRepoName(&buf, "models--beamster--Qwen3.8-35B-Sushi").?);
    try std.testing.expectEqualStrings("org/name--with--dashes", parseHfCacheRepoName(&buf, "models--org--name--with--dashes").?);
    try std.testing.expectEqualStrings("standalone", parseHfCacheRepoName(&buf, "models--standalone").?);
    try std.testing.expectEqual(@as(?[]const u8, null), parseHfCacheRepoName(&buf, "datasets--org--ds"));
    try std.testing.expectEqual(@as(?[]const u8, null), parseHfCacheRepoName(&buf, "models--"));
    try std.testing.expectEqual(@as(?[]const u8, null), parseHfCacheRepoName(&buf, "models--org--"));
    try std.testing.expectEqual(@as(?[]const u8, null), parseHfCacheRepoName(&buf, "models----repo"));
    try std.testing.expectEqual(@as(?[]const u8, null), parseHfCacheRepoName(&buf, "models--..--repo"));

    try std.testing.expectEqualStrings("models--beamster--Qwen3.8-35B-Sushi", hfCacheDirName(&buf, "beamster/Qwen3.8-35B-Sushi").?);
    try std.testing.expectEqualStrings("models--org--name--with--dashes", hfCacheDirName(&buf, "org/name--with--dashes").?);
    try std.testing.expectEqualStrings("models--standalone", hfCacheDirName(&buf, "standalone").?);
    try std.testing.expectEqual(@as(?[]const u8, null), hfCacheDirName(&buf, "a/b/c"));
    try std.testing.expectEqual(@as(?[]const u8, null), hfCacheDirName(&buf, "../escape"));
}

test "discoverModels finds Hugging Face cache snapshots via refs/main, fallback snapshots, symlinks, and first-wins precedence" {
    try test_note.needArchs(&.{"qwen4"});
    const io = std.testing.io;
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();

    const sushi_rel = "sushi-models";
    const hf_rel = "hf-hub";
    try tmp.dir.createDirPath(io, sushi_rel ++ "/beamster/Shadowed");
    try tmp.dir.writeFile(io, .{ .sub_path = sushi_rel ++ "/beamster/Shadowed/config.json", .data = "{\"model_type\":\"qwen4_exp\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = sushi_rel ++ "/beamster/Shadowed/model.safetensors", .data = "01234567" });

    // 1. Standard HF cache layout: blobs/<sha> symlinked from snapshots/<rev>/, selected via refs/main.
    const repo1 = hf_rel ++ "/models--mlx-community--Qwen4-Cached";
    try tmp.dir.createDirPath(io, repo1 ++ "/blobs");
    try tmp.dir.createDirPath(io, repo1 ++ "/refs");
    try tmp.dir.createDirPath(io, repo1 ++ "/snapshots/aaaa1111");
    try tmp.dir.createDirPath(io, repo1 ++ "/snapshots/bbbb2222");
    try tmp.dir.writeFile(io, .{ .sub_path = repo1 ++ "/blobs/cfg_blob", .data = "{\"model_type\":\"qwen4_exp\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = repo1 ++ "/blobs/w_blob", .data = "0123456789ab" });
    try tmp.dir.writeFile(io, .{ .sub_path = repo1 ++ "/refs/main", .data = "bbbb2222\n" });
    try tmp.dir.symLink(io, "../../blobs/cfg_blob", repo1 ++ "/snapshots/bbbb2222/config.json", .{});
    try tmp.dir.symLink(io, "../../blobs/w_blob", repo1 ++ "/snapshots/bbbb2222/model.safetensors", .{});
    // Older snapshot aaaa1111 also valid, but refs/main must win.
    try tmp.dir.writeFile(io, .{ .sub_path = repo1 ++ "/snapshots/aaaa1111/config.json", .data = "{\"model_type\":\"qwen4_exp\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = repo1 ++ "/snapshots/aaaa1111/model.safetensors", .data = "old" });

    // 2. Fallback when refs/main is absent or hostile (../../escape): picks the loadable snapshot.
    const repo2 = hf_rel ++ "/models--org--NoRef";
    try tmp.dir.createDirPath(io, repo2 ++ "/refs");
    try tmp.dir.createDirPath(io, repo2 ++ "/snapshots/deadbeef");
    try tmp.dir.createDirPath(io, repo2 ++ "/snapshots/partial_snap");
    try tmp.dir.writeFile(io, .{ .sub_path = repo2 ++ "/refs/main", .data = "../../etc\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = repo2 ++ "/snapshots/partial_snap/config.json", .data = "{\"model_type\":\"qwen4_exp\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = repo2 ++ "/snapshots/deadbeef/config.json", .data = "{\"model_type\":\"qwen4_exp\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = repo2 ++ "/snapshots/deadbeef/model.safetensors", .data = "0123" });

    // 3. Same org/repo as in sushi-models: must be shadowed by sushi-models in discoverModelsMany.
    const repo3 = hf_rel ++ "/models--beamster--Shadowed";
    try tmp.dir.createDirPath(io, repo3 ++ "/refs");
    try tmp.dir.createDirPath(io, repo3 ++ "/snapshots/cccc3333");
    try tmp.dir.writeFile(io, .{ .sub_path = repo3 ++ "/refs/main", .data = "cccc3333\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = repo3 ++ "/snapshots/cccc3333/config.json", .data = "{\"model_type\":\"qwen4_exp\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = repo3 ++ "/snapshots/cccc3333/model.safetensors", .data = "9999" });

    // 4. Unsupported model_type in HF cache must be silently skipped.
    const repo4 = hf_rel ++ "/models--openai--whisper-tiny";
    try tmp.dir.createDirPath(io, repo4 ++ "/refs");
    try tmp.dir.createDirPath(io, repo4 ++ "/snapshots/dddd4444");
    try tmp.dir.writeFile(io, .{ .sub_path = repo4 ++ "/refs/main", .data = "dddd4444\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = repo4 ++ "/snapshots/dddd4444/config.json", .data = "{\"model_type\":\"whisper\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = repo4 ++ "/snapshots/dddd4444/model.safetensors", .data = "0123" });

    const root_abs = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_abs);
    const sushi_abs = try std.fmt.allocPrint(a, "{s}/{s}", .{ root_abs, sushi_rel });
    defer a.free(sushi_abs);
    const hf_abs = try std.fmt.allocPrint(a, "{s}/{s}", .{ root_abs, hf_rel });
    defer a.free(hf_abs);

    var merged = try discoverModelsMany(io, a, &.{ sushi_abs, hf_abs });
    defer merged.deinit();
    try std.testing.expectEqual(@as(usize, 3), merged.models.len);

    var saw_shadowed = false;
    var saw_cached = false;
    var saw_noref = false;
    for (merged.models) |m| {
        if (std.mem.eql(u8, m.id, "beamster/Shadowed")) {
            saw_shadowed = true;
            try std.testing.expect(std.mem.startsWith(u8, m.path, sushi_abs));
            try std.testing.expectEqual(@as(?u64, 8), m.bytes_on_disk);
        } else if (std.mem.eql(u8, m.id, "mlx-community/Qwen4-Cached")) {
            saw_cached = true;
            try std.testing.expect(std.mem.endsWith(u8, m.path, "/models--mlx-community--Qwen4-Cached/snapshots/bbbb2222"));
            try std.testing.expectEqual(@as(?u64, 12), m.bytes_on_disk);
            try std.testing.expectEqual(@as(u64, 12), m.bytes_linked);
            try std.testing.expectEqualStrings("qwen4_exp", m.model_type);
        } else if (std.mem.eql(u8, m.id, "org/NoRef")) {
            saw_noref = true;
            try std.testing.expect(std.mem.endsWith(u8, m.path, "/models--org--NoRef/snapshots/deadbeef"));
        }
    }
    try std.testing.expect(saw_shadowed and saw_cached and saw_noref);

    // Direct lookup via hfCachePackPath for `sushi run` / `sushi list`.
    const looked = hfCachePackPath(io, a, hf_abs, "mlx-community/Qwen4-Cached") orelse return error.TestUnexpectedResult;
    defer a.free(looked);
    try std.testing.expect(std.mem.endsWith(u8, looked, "/models--mlx-community--Qwen4-Cached/snapshots/bbbb2222"));
    try std.testing.expectEqual(@as(?[]u8, null), hfCachePackPath(io, a, hf_abs, "missing/repo"));
}

test "discoverModels skips malformed models--* HF cache directories instead of scanning them as org folders" {
    try test_note.needArchs(&.{"qwen4"});
    const io = std.testing.io;
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();

    const hf_rel = "hf-hub";
    // Malformed HF cache dirs whose parseHfCacheRepoName returns null must NOT be descended into as <org>/<repo>.
    try tmp.dir.createDirPath(io, hf_rel ++ "/models--..--evil/child");
    try tmp.dir.writeFile(io, .{ .sub_path = hf_rel ++ "/models--..--evil/child/config.json", .data = "{\"model_type\":\"qwen4_exp\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = hf_rel ++ "/models--..--evil/child/model.safetensors", .data = "0123" });

    try tmp.dir.createDirPath(io, hf_rel ++ "/models--org--/blobs");
    try tmp.dir.writeFile(io, .{ .sub_path = hf_rel ++ "/models--org--/blobs/config.json", .data = "{\"model_type\":\"qwen4_exp\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = hf_rel ++ "/models--org--/blobs/model.safetensors", .data = "0123" });

    const root_abs = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_abs);
    const hf_abs = try std.fmt.allocPrint(a, "{s}/{s}", .{ root_abs, hf_rel });
    defer a.free(hf_abs);

    var res = try discoverModels(io, a, hf_abs);
    defer res.deinit();
    try std.testing.expectEqual(@as(usize, 0), res.models.len);
}

test "parseStubMeta falls back to moe_layer_list when moe_layers_enum is absent" {
    const json =
        \\{"model_type":"step5_vl","vision_config":{},"text_config":{
        \\  "vocab_size":512,"hidden_size":64,"num_hidden_layers":8,
        \\  "moe_num_experts":4,"moe_top_k":2,"moe_intermediate_size":32,
        \\  "moe_layer_list":[5,3,6,4]
        \\}}
    ;
    const m = parseStubMeta(std.testing.allocator, json, false);
    try std.testing.expect(m.found);
    try std.testing.expectEqualStrings("step5_vl", m.modelType());
    try std.testing.expectEqual(@as(u32, 3), m.first_moe_layer);
    try std.testing.expectEqual(@as(?u16, 7), m.last_moe_layer_excl);
    try std.testing.expect(m.has_vision);
}

test "streamingIndexComplete accepts Step-5 pair_major STQ pack without ngram_table.bin" {
    if (comptime !@hasField(@import("arch/registry.zig").Tag, "step5")) {
        test_note.notePartSkipped("step5: not in this build (-Darchs)");
        return error.SkipZigTest;
    }
    const io = std.testing.io;
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "step5-stq");
    var dir = try tmp.dir.openDir(io, "step5-stq", .{ .iterate = true });
    defer dir.close(io);

    // Minimal valid Step-5 pair_major STQ shard for layers 1..3 (first_moe_layer=1, last_moe_layer_excl=3, 4 layers total).
    // hidden=128, intermediate=128, experts=2, k=2 (n=32), pair_major trellis_pm shape [2, 4, 8, 2, 32] U16 = 8192 bytes, suh/svh [2, 128] F16 = 512 bytes.
    const cfg =
        \\{"model_type":"step5_vl","vision_config":{},"text_config":{
        \\  "vocab_size":256,"hidden_size":128,"num_hidden_layers":4,
        \\  "moe_num_experts":2,"moe_top_k":1,"moe_intermediate_size":128,
        \\  "moe_layer_list":[1,2]
        \\},
        \\"expert_quant":{"format":"stq","k":2,"codebook":"pair1","window":16,"codebook_table":"pair1-w16-v1","codebook_digest":"c089b4eb","tile_order":"pair_major"}}
    ;
    try dir.writeFile(io, .{ .sub_path = "config.json", .data = cfg });

    var header: std.ArrayList(u8) = .empty;
    defer header.deinit(a);
    var index: std.ArrayList(u8) = .empty;
    defer index.deinit(a);
    try header.appendSlice(a, "{\"__metadata__\":{\"tile_order\":\"pair_major\"}");
    try index.appendSlice(a, "{\"weight_map\":{");
    var at: u64 = 0;
    var first = true;
    for ([_]u16{ 1, 2 }) |l| {
        for ([_][]const u8{ "gate_proj", "up_proj", "down_proj" }) |proj| {
            const specs = [_]struct { suffix: []const u8, dtype: []const u8, shape: []const u8, bytes: u64 }{
                .{ .suffix = "g0.trellis_pm", .dtype = "U16", .shape = "[2,4,8,2,32]", .bytes = 2 * 4 * 8 * 2 * 32 * 2 },
                .{ .suffix = "g0.suh", .dtype = "F16", .shape = "[2,128]", .bytes = 2 * 128 * 2 },
                .{ .suffix = "g0.svh", .dtype = "F16", .shape = "[2,128]", .bytes = 2 * 128 * 2 },
            };
            for (specs) |sp| {
                var key_buf: [160]u8 = undefined;
                const key = try std.fmt.bufPrint(&key_buf, "model.layers.{d}.mlp.switch_mlp.{s}.{s}", .{ l, proj, sp.suffix });
                const h_entry = try std.fmt.allocPrint(a, ",\"{s}\":{{\"dtype\":\"{s}\",\"shape\":{s},\"data_offsets\":[{d},{d}]}}", .{
                    key, sp.dtype, sp.shape, at, at + sp.bytes,
                });
                defer a.free(h_entry);
                try header.appendSlice(a, h_entry);
                const i_entry = try std.fmt.allocPrint(a, "{s}\"{s}\":\"model.safetensors\"", .{
                    if (first) "" else ",", key,
                });
                defer a.free(i_entry);
                try index.appendSlice(a, i_entry);
                at += sp.bytes;
                first = false;
            }
        }
    }
    try header.append(a, '}');
    try index.appendSlice(a, "}}");

    const file_bytes = try a.alloc(u8, 8 + header.items.len + @as(usize, @intCast(at)));
    defer a.free(file_bytes);
    std.mem.writeInt(u64, file_bytes[0..8], header.items.len, .little);
    @memcpy(file_bytes[8 .. 8 + header.items.len], header.items);
    @memset(file_bytes[8 + header.items.len ..], 0);
    try dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = file_bytes });
    try dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = index.items });

    const root_abs = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_abs);
    const pack_abs = try std.fmt.allocPrint(a, "{s}/step5-stq", .{root_abs});
    defer a.free(pack_abs);

    // No ngram_table.bin present — Step-5 STQ must still discover as complete .exl3_k4.
    try std.testing.expectEqual(@as(?expert_quant.Layout, .exl3_k4), streamingIndexComplete(io, a, pack_abs));
    var res = try discoverModels(io, a, root_abs);
    defer res.deinit();
    try std.testing.expectEqual(@as(usize, 1), res.models.len);
    try std.testing.expectEqualStrings("step5_vl", res.models[0].model_type);
    try std.testing.expect(res.models[0].streaming_index_complete);
}
