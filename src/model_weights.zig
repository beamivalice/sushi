// Weight loading, safetensors reading, tensor memory mapping, and shard index filtering extracted from model.zig.

const std = @import("std");
const mlx = @import("mlx.zig");
const log = @import("log.zig");
const load_clock = @import("load_clock.zig");
const model_discovery = @import("model_discovery.zig");
const expert_quant = @import("expert_quant.zig");
const expert_io = @import("expert_io.zig");
const pack_revision_mod = @import("pack_stamp.zig");
const arch_config = @import("arch/config.zig");
const registry = @import("arch/registry.zig");
const arch_load = @import("arch/load.zig");
const model = @import("model.zig");
const ModelConfig = model.ModelConfig;

/// Holds all loaded weights as mlx arrays, keyed by name.
pub const Weights = struct {
    map: std.StringHashMap(mlx.mlx_array),
    allocator: std.mem.Allocator,

    pub fn init(allocator: std.mem.Allocator) Weights {
        return .{
            .map = std.StringHashMap(mlx.mlx_array).init(allocator),
            .allocator = allocator,
        };
    }

    pub fn deinit(self: *Weights) void {
        var it = self.map.iterator();
        while (it.next()) |entry| {
            _ = mlx.mlx_array_free(entry.value_ptr.*);
            self.allocator.free(entry.key_ptr.*);
        }
        self.map.deinit();
    }

    pub fn get(self: *const Weights, name: []const u8) ?mlx.mlx_array {
        return self.map.get(name);
    }

    /// Remove lazy tensors before the transformer binds or evaluates them.
    pub fn dropPrefix(self: *Weights, prefix: []const u8) !void {
        var keys: std.ArrayList([]const u8) = .empty;
        defer keys.deinit(self.allocator);
        var it = self.map.keyIterator();
        while (it.next()) |key| if (std.mem.startsWith(u8, key.*, prefix)) {
            try keys.append(self.allocator, key.*);
        };
        for (keys.items) |key| {
            const removed = self.map.fetchRemove(key).?;
            _ = mlx.mlx_array_free(removed.value);
            self.allocator.free(removed.key);
        }
    }

    /// Takes `name` out of the map: the caller owns the array, or null when it is absent.
    pub fn take(self: *Weights, name: []const u8) ?mlx.mlx_array {
        const removed = self.map.fetchRemove(name) orelse return null;
        self.allocator.free(removed.key);
        return removed.value;
    }

    pub fn count(self: *const Weights) u32 {
        return @intCast(self.map.count());
    }
};

/// The generic nestings a text trunk ships under: flat, mlx-community's
/// re-nest, and the VL original. `model.parseConfigFromJson`
/// picks from config KEYS; this probe corrects it from the checkpoint.
const FLAT_PREFIX = "model";
const NESTED_PREFIX = "language_model.model";
const VL_NESTED_PREFIX = "model.language_model";

fn hasWeightsUnder(weights: *const Weights, prefix: []const u8) bool {
    var it = weights.map.keyIterator();
    while (it.next()) |k| {
        const key = k.*;
        if (key.len > prefix.len and key[prefix.len] == '.' and std.mem.startsWith(u8, key, prefix)) return true;
    }
    return false;
}

/// Re-point `config.weight_prefix` at the nesting the CHECKPOINT actually uses.
///
/// Which of the two a converter emits is not reliably declared in config.json,
/// so `model.parseConfigFromJson` guesses from `text_config` presence — wrong for any
/// checkpoint that nests without declaring one (an EMPTY `vision_config`,
/// every weight under `language_model.model.*`; the guess picked `model` and
/// the load died on `MISSING WEIGHT: model.embed_tokens.weight`). The class has now shipped in
/// both directions, so the weights get the last word.
///
/// Conservative by construction: only the generic spellings participate
/// (never an arch with its own — `backbone`, `model.llm`, `""`), and a swap
/// happens only when the configured one holds NOTHING, so every checkpoint
/// that already loaded binds byte-identically. Scan order puts the most
/// specific spelling first: a `model.language_model.*` checkpoint also
/// satisfies the bare "model" probe.
pub fn resolveWeightPrefix(config: *ModelConfig, weights: *const Weights) void {
    const candidates = [_][]const u8{ NESTED_PREFIX, VL_NESTED_PREFIX, FLAT_PREFIX };
    var known = false;
    for (candidates) |p| {
        if (std.mem.eql(u8, config.weight_prefix, p)) known = true;
    }
    if (!known) return;

    if (hasWeightsUnder(weights, config.weight_prefix)) return;
    for (candidates) |p| {
        if (std.mem.eql(u8, config.weight_prefix, p)) continue;
        if (!hasWeightsUnder(weights, p)) continue;
        log.info("weight prefix: config implies \"{s}\", checkpoint uses \"{s}\" — using the checkpoint's\n", .{ config.weight_prefix, p });
        config.weight_prefix = p;
        return;
    }
}

pub fn streamingWeightKey(layout: expert_quant.Layout, buf: []u8, key: []const u8) ?[]const u8 {
    if (expert_quant.isRoutedExpertKey(layout, key)) return null;
    if (layout == .mxfp4_split or layout == .mxfp4_individual) {
        if (std.mem.startsWith(u8, key, "mtp.") or std.mem.startsWith(u8, key, "model.mtp.")) return null;
        return key;
    }
    if (layout == .quantized_split or layout == .exl3_k4) return key;
    return arch_load.fusedStreamKey(buf, key);
}

fn foldDeltaNorm(value: mlx.mlx_array, s: mlx.mlx_stream) !mlx.mlx_array {
    const one_f32 = try mlx.newFloat(1.0);
    defer _ = mlx.mlx_array_free(one_f32);
    var one = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(one);
    try mlx.check(mlx.mlx_astype(&one, one_f32, mlx.mlx_array_dtype(value), s));
    var result = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(result);
    try mlx.check(mlx.mlx_add(&result, value, one, s));
    return result;
}

pub fn fusedConvShape(shape: []const c_int) !void {
    if (shape.len != 3 or shape[1] != 1) return error.InvalidFusedConvShape;
}

fn transposeFusedConv(value: mlx.mlx_array, s: mlx.mlx_stream) !mlx.mlx_array {
    try fusedConvShape(mlx.getShape(value));
    const axes = [_]c_int{ 0, 2, 1 };
    var view = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(view);
    try mlx.check(mlx.mlx_transpose_axes(&view, value, &axes, 3, s));
    var result = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(result);
    try mlx.check(mlx.mlx_contiguous(&result, view, false, s));
    return result;
}

fn splitFusedGateUp(value: mlx.mlx_array, s: mlx.mlx_stream) ![2]mlx.mlx_array {
    const shape = mlx.getShape(value);
    if (shape.len != 3 or shape[1] == 0 or @mod(shape[1], 2) != 0) return error.BadPackedGateUpShape;
    const half = @divExact(shape[1], 2);
    const strides = [_]c_int{ 1, 1, 1 };
    var result = [2]mlx.mlx_array{ mlx.mlx_array_new(), mlx.mlx_array_new() };
    errdefer {
        for (result) |arr| _ = mlx.mlx_array_free(arr);
    }
    for (0..2) |i| {
        const start = [_]c_int{ 0, @intCast(i * @as(usize, @intCast(half))), 0 };
        const stop = [_]c_int{ shape[0], @intCast((i + 1) * @as(usize, @intCast(half))), shape[2] };
        var view = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(view);
        try mlx.check(mlx.mlx_slice(&view, value, &start, 3, &stop, 3, &strides, 3, s));
        try mlx.check(mlx.mlx_contiguous(&result[i], view, false, s));
    }
    return result;
}

pub fn streamingDropsWeightKey(key: []const u8) bool {
    return std.mem.startsWith(u8, key, "language_model.mtp.");
}

pub const StreamingLoad = struct { layout: expert_quant.Layout, keep_mtp: bool = false };

/// The resident key a streamed load keeps, or null. A kept MTP head loads its own routed
/// experts: the stream engine serves only the trunk's MoE layers.
pub fn streamedResidentKey(load: StreamingLoad, buf: []u8, key: []const u8) ?[]const u8 {
    if (load.keep_mtp and std.mem.startsWith(u8, key, "language_model.mtp.") and expert_quant.isRoutedExpertKey(load.layout, key)) return key;
    return streamingWeightKey(load.layout, buf, key);
}

/// `vision`: the tower's bytes, kept apart from `trunk` where a streamed load decides on it.
/// `stq_head`: the pack stores the lm_head as a trellis bank, which keeps no coarse rerank copy.
pub const ResidentSplit = struct { trunk: u64, mtp: u64, vision: u64 = 0, stq_head: bool = false };

/// Resident Sushi EXL3 packs have a measured load envelope and exact component bills.
pub fn usesSushiQuantMemoryBill(config: *const ModelConfig) bool {
    return config.expert_layout == .exl3_k4 and !config.expert_streaming and
        config.fact("sushi_quant_memory_bill");
}

/// The quantization group a built arch's vision tower requantizes this matrix to at load; null keeps its stored bytes.
pub fn towerQuantGroupAtLoad(key: []const u8, bf16: bool, dims: []const u64) ?u32 {
    inline for (comptime std.enums.values(registry.Tag)) |t| {
        const M = registry.Mod(t).media;
        if (@hasDecl(M, "quantGroupAtLoad")) if (M.quantGroupAtLoad(key, bf16, dims)) |group| return group;
    }
    return null;
}

/// A pack's resident tensor payloads from its shard headers, with the loader's vision filter and optional native head.
pub fn residentWeightBytes(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8, vision: bool, mtp_on: bool, engine: bool) !ResidentSplit {
    const split = try indexedResidentSplit(io, allocator, model_dir, null, mtp_on, engine);
    return .{ .trunk = split.trunk +| (if (vision) split.vision else 0), .mtp = split.mtp, .stq_head = split.stq_head };
}

/// What a streamed load keeps resident under `config.expert_layout`: everything but the routed banks,
/// with the tower apart.
pub fn streamingResidentSplit(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8, config: *const ModelConfig) !ResidentSplit {
    if (try arch_config.streamedResidentSplit(io, allocator, model_dir, config)) |split| return split;
    return indexedResidentSplit(io, allocator, model_dir, config.expert_layout, true, @import("cooler_side.zig").onEngine(config));
}

/// `engine`: the load runs on the engine of our own, where a tower's requantized codes are pool tensors of their size
/// class and its other tensors page-rounded mappings.
fn indexedResidentSplit(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8, streaming: ?expert_quant.Layout, mtp_on: bool, engine: bool) !ResidentSplit {
    var dir = try std.Io.Dir.openDirAbsolute(io, model_dir, .{ .iterate = true });
    defer dir.close(io);
    var referenced = model_discovery.indexShardSet(io, dir) orelse return error.InvalidSafetensorsIndex;
    defer model_discovery.freeShardSet(&referenced);
    var owners = indexWeightMap(io, allocator, dir);
    defer if (owners) |*o| o.deinit();
    var total: u64 = 0;
    var mtp: u64 = 0;
    var tower: u64 = 0;
    var stq_head = false;
    var found: usize = 0;
    var iterator = dir.iterate();
    while (try iterator.next(io)) |entry| {
        if (entry.kind != .file and entry.kind != .sym_link) continue;
        if (!std.mem.endsWith(u8, entry.name, ".safetensors") or !referenced.contains(entry.name)) continue;
        const file = try dir.openFile(io, entry.name, .{});
        defer file.close(io);
        const stat = try file.stat(io);
        var read_buffer: [8192]u8 = undefined;
        var reader = file.reader(io, &read_buffer);
        const header_len = try reader.interface.takeInt(u64, .little);
        if (header_len == 0 or header_len > 128 * 1024 * 1024 or header_len > stat.size -| 8) return error.InvalidSafetensorsHeader;
        const header = try allocator.alloc(u8, @intCast(header_len));
        defer allocator.free(header);
        try reader.interface.readSliceAll(header);
        const parsed = std.json.parseFromSlice(std.json.Value, allocator, header, .{}) catch return error.InvalidSafetensorsHeader;
        defer parsed.deinit();
        if (parsed.value != .object) return error.InvalidSafetensorsHeader;
        var tensor_iterator = parsed.value.object.iterator();
        while (tensor_iterator.next()) |tensor| {
            if (std.mem.eql(u8, tensor.key_ptr.*, "__metadata__")) continue;
            var key_buf: [512]u8 = undefined;
            if (owners) |o| if (o.value.object.get("weight_map").?.object.get(tensor.key_ptr.*)) |owner| {
                if (owner == .string and !std.mem.eql(u8, owner.string, entry.name) and referenced.contains(owner.string)) continue;
            };
            const canonical = if (streaming) |layout|
                streamedResidentKey(.{ .layout = layout, .keep_mtp = true }, &key_buf, tensor.key_ptr.*) orelse continue
            else
                tensor.key_ptr.*;
            if (!shouldKeepWeightKey(canonical, true)) continue;
            const is_vision = !shouldKeepWeightKey(canonical, false);
            const is_mtp = std.mem.startsWith(u8, canonical, "language_model.mtp.");
            if (is_mtp and !mtp_on) continue;
            if (tensor.value_ptr.* != .object) return error.InvalidSafetensorsHeader;
            const offsets = tensor.value_ptr.object.get("data_offsets") orelse return error.InvalidSafetensorsHeader;
            if (offsets != .array or offsets.array.items.len != 2 or offsets.array.items[0] != .integer or offsets.array.items[1] != .integer) return error.InvalidSafetensorsHeader;
            const start = offsets.array.items[0].integer;
            const end = offsets.array.items[1].integer;
            if (start < 0 or end < start or @as(u64, @intCast(end)) > stat.size -| header_len -| 8) return error.InvalidSafetensorsHeader;
            var size: u64 = @intCast(end - start);
            // A Cooler load reads each tensor into its own page-rounded region (`readTensorArray`, floor 1).
            if (engine) size = expert_io.pageRoundUp(size);
            if (tensor.value_ptr.object.get("shape")) |shape| if (shape == .array and shape.array.items.len != 0 and shape.array.items[0] == .integer) {
                size += expert_quant.rateGroupMetaBytes(canonical, std.math.cast(u64, shape.array.items[0].integer) orelse 0);
            };
            // A tower its arch requantizes at load (`media.quantGroupAtLoad`) is billed as the codes.
            if (is_vision and !@import("vision_common.zig").vision_bf16) if (@import("vision_common.zig").headerMatrix(tensor.value_ptr.object)) |m| {
                if (towerQuantGroupAtLoad(canonical, m.bf16, &m.dims)) |group| size = @import("vision_common.zig").quantizedHeldBytes(m.dims[0], m.dims[1], group, engine);
            };
            if (std.mem.eql(u8, canonical, "language_model.lm_head.trellis")) stq_head = true;
            const bucket = if (is_mtp) &mtp else if (is_vision) &tower else &total;
            bucket.* = std.math.add(u64, bucket.*, size) catch return error.InvalidSafetensorsHeader;
            found += 1;
        }
    }
    if (found == 0) return error.NoWeightFiles;
    return .{ .trunk = total, .mtp = mtp, .vision = tower, .stq_head = stq_head };
}

/// Load all safetensors files from model_dir.
/// When `load_vision` is true, vision_tower and multi_modal_projector weights are included.
pub fn loadWeights(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8) !Weights {
    return loadWeightsOpt(io, allocator, model_dir, false);
}

/// The ONE weight-loader decision. A second construction site is how a
/// subcommand ends up forwarding through a model the server never serves —
/// a MiMo pack read without its source trunk binds the raw FP8 fused QKV.
pub fn loadWeightsForConfig(
    io: std.Io,
    allocator: std.mem.Allocator,
    model_dir: []const u8,
    config: *const ModelConfig,
    load_vision: bool,
) !Weights {
    try model.archGate(config);
    if (config.pack_revision) |rev| try pack_revision_mod.verify(io, allocator, model_dir, rev);
    if (config.expert_layout == .exl3_k4) try @import("pack_index.zig").validateTileOrder(io, allocator, model_dir, config.expert_tile_order, config.expertGeometry().hidden, config.moe_intermediate_size);
    if (config.expert_layout == .exl3_k4 and !(arch_config.facts(config) orelse arch_config.Facts{}).reads_own_source) try @import("pack_index.zig").validateExl3Pack(io, allocator, model_dir, config);
    const scope = try @import("arch/cooler.zig").LoadScope.weights(config);
    defer scope.end();
    if (try arch_load.weights(io, allocator, model_dir, config, load_vision)) |weights| return weights;
    return loadWeightsGeneric(io, allocator, model_dir, config, load_vision);
}

/// The loaders that read a pack's shards by their names, for an arch with no reader of its own.
pub fn loadWeightsGeneric(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8, config: *const ModelConfig, load_vision: bool) !Weights {
    if (config.expert_streaming) return loadWeightsStreaming(io, allocator, model_dir, config.expert_layout, load_vision, config.stream_mtp_head);
    var dir = try std.Io.Dir.openDirAbsolute(io, model_dir, .{ .iterate = true });
    defer dir.close(io);
    const mtp_off = config.fact("skips_mtp_weights_when_off") and config.overrides.mtp == false;
    return loadWeightsFromOpenDirMode(io, allocator, dir, model_dir, load_vision, null, mtp_off);
}

pub fn loadWeightsStreaming(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8, layout: expert_quant.Layout, vision: bool, keep_mtp: bool) !Weights {
    if (layout == .mxfp4_individual) return (try arch_load.individualExpertWeights(io, allocator, model_dir, vision)) orelse error.ExpertLayoutUnsupported;
    var dir = try std.Io.Dir.openDirAbsolute(io, model_dir, .{ .iterate = true });
    defer dir.close(io);
    return loadWeightsFromOpenDirMode(io, allocator, dir, model_dir, vision, .{ .layout = layout, .keep_mtp = keep_mtp }, false);
}

/// Load ONE safetensors file (absolute path) into a Weights map — for
/// sidecar files that live beside the trunk shards (e.g. a root-level
/// `mtp.safetensors`), where a directory scan would sweep in the trunk.
pub fn loadWeightsSingleFile(allocator: std.mem.Allocator, abs_path: []const u8) !Weights {
    var weights = Weights.init(allocator);
    errdefer weights.deinit();

    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);

    const pathz = try allocator.dupeSentinel(u8, abs_path, 0);
    defer allocator.free(pathz);
    try loadSafetensorsFile(allocator, &weights, pathz, s, false);

    if (weights.count() == 0) {
        log.err("no usable weights loaded from {s} — corrupt or empty safetensors file?\n", .{abs_path});
        return error.NoWeightFiles;
    }
    return weights;
}

pub fn loadWeightsWithVision(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8) !Weights {
    return loadWeightsOpt(io, allocator, model_dir, true);
}

fn loadWeightsOpt(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8, load_vision: bool) !Weights {
    var dir = try std.Io.Dir.openDirAbsolute(io, model_dir, .{ .iterate = true });
    defer dir.close(io);
    return loadWeightsFromOpenDir(io, allocator, dir, model_dir, load_vision);
}

/// Load every `*.safetensors` in an already-open `dir` into a Weights map.
/// `model_dir` is the on-disk path string, used both to build the per-file
/// absolute path for `loadSafetensorsFile` and to phrase the error message.
/// Split out of `loadWeightsOpt` so the incomplete-checkpoint guard below is
/// unit-testable against a `tmpDir` (mirrors `model_discovery.discoverModelsInDir`).
pub fn loadWeightsFromOpenDir(io: std.Io, allocator: std.mem.Allocator, dir: std.Io.Dir, model_dir: []const u8, load_vision: bool) !Weights {
    return loadWeightsFromOpenDirMode(io, allocator, dir, model_dir, load_vision, null, false);
}

/// `drop_mtp` skips the MTP head's tensors before they are read; a streamed load drops them unless `keep_mtp`.
fn loadWeightsFromOpenDirMode(io: std.Io, allocator: std.mem.Allocator, dir: std.Io.Dir, model_dir: []const u8, load_vision: bool, streaming: ?StreamingLoad, drop_mtp: bool) !Weights {
    var weights = Weights.init(allocator);
    errdefer weights.deinit();

    // A checkpoint's tensors are reshaped as they load (a norm's +1, a fused conv's axes): on a load whose weights are the
    // engine's own (`arch_cooler.LoadScope`), the engine does it, as it runs every op of that load.
    const own = mlx.engine.own_weights;
    const s = if (own) mlx.engine.stream() else mlx.mlx_default_cpu_stream_new();
    defer if (!own) {
        _ = mlx.mlx_stream_free(s);
    };

    // The index names the shards; anything else is dead weight (issue #274:
    // a pack shipped two shards no weight_map entry names — RAM for nothing)
    // or a foreign file whose parse failure would be an uncatchable MLX abort.
    var referenced = model_discovery.indexShardSet(io, dir);
    defer if (referenced) |*r| model_discovery.freeShardSet(r);
    // A live index also names each tensor's shard: a shard may still carry a tensor the index
    // assigns elsewhere (a MiMo pack's source shard keeps the bf16 o_proj beside the affine one).
    const owners: ?std.json.Parsed(std.json.Value) = if (referenced != null) indexWeightMap(io, allocator, dir) else null;
    defer if (owners) |o| o.deinit();
    // Only an owner that will load can claim its tensor: a partly stale index names shards that are gone.
    var present: std.StringHashMapUnmanaged(void) = .empty;
    defer present.deinit(allocator);
    if (owners != null) {
        var names = referenced.?.keyIterator();
        while (names.next()) |n| {
            _ = dir.statFile(io, n.*, .{}) catch continue;
            try present.put(allocator, n.*, {});
        }
    }

    var file_count: u32 = 0;
    const fused_streaming = streaming != null and streaming.?.layout == .bf16_fused;
    const drops_mtp = drop_mtp or (streaming != null and !streaming.?.keep_mtp);

    const Pending = struct {
        shard_idx: u32,
        key: []u8,
        meta: SafetensorMeta,
        region: ?*MappedRegion = null,
        host: ?[]u8 = null,
    };

    var open_fds: std.ArrayList(std.c.fd_t) = .empty;
    defer {
        for (open_fds.items) |fd| _ = std.c.close(fd);
        open_fds.deinit(allocator);
    }
    var pending: std.ArrayList(Pending) = .empty;
    defer {
        for (pending.items) |*p| {
            allocator.free(p.key);
            if (p.region) |r| destroyRegion(r);
            if (p.host) |h| allocator.free(h);
        }
        pending.deinit(allocator);
    }

    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        // Accept regular files AND symlinks: HuggingFace cache snapshots store
        // every weight file as a symlink into ../../blobs/<hash>. open(2)
        // resolves the link at the OS level, so a symlinked *.safetensors loads fine.
        if (entry.kind != .file and entry.kind != .sym_link) continue;
        if (!std.mem.endsWith(u8, entry.name, ".safetensors")) continue;
        if (referenced) |r| if (!r.contains(entry.name)) {
            log.warn("skipping {s}: not named by model.safetensors.index.json\n", .{entry.name});
            continue;
        };

        const path_slice = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ model_dir, entry.name });
        defer allocator.free(path_slice);
        const path = try allocator.dupeSentinel(u8, path_slice, 0);
        defer allocator.free(path);

        const shard: ?ShardOwners = if (owners) |o| .{ .map = o.value.object.get("weight_map").?.object, .present = &present, .file = entry.name } else null;
        const fd = try expert_io.openHinted(path, .{ .readahead_off = false });
        errdefer _ = std.c.close(fd);
        const header_t0 = load_clock.now();
        var header = try expert_io.SafetensorsHeader.read(allocator, fd);
        defer header.deinit();
        load_clock.headersDone(header_t0);

        const shard_idx: u32 = @intCast(open_fds.items.len);
        var kept_in_shard = false;
        var tensors = header.parsed.value.object.iterator();
        while (tensors.next()) |te| {
            var key_buf: [512]u8 = undefined;
            const key_str = loadedKey(te.key_ptr.*, &key_buf, load_vision, streaming, drops_mtp, shard) orelse continue;
            if (!kept_in_shard) {
                log.info("Loading {s}...\n", .{entry.name});
                kept_in_shard = true;
            }
            const meta = try parseSafetensorMeta(&header, te.value_ptr.*);
            const key_owned = try allocator.dupe(u8, key_str);
            errdefer allocator.free(key_owned);
            try pending.append(allocator, .{ .shard_idx = shard_idx, .key = key_owned, .meta = meta });
        }
        if (kept_in_shard) {
            try open_fds.append(allocator, fd);
        } else {
            _ = std.c.close(fd);
        }
        file_count += 1;
    }

    // Sort by `(shard_idx, file_offset)` for strictly sequential reads across all shards in parallel.
    std.mem.sort(Pending, pending.items, {}, struct {
        fn lt(_: void, a: Pending, b: Pending) bool {
            if (a.shard_idx != b.shard_idx) return a.shard_idx < b.shard_idx;
            return a.meta.offset < b.meta.offset;
        }
    }.lt);

    const floor = importFloor(mlx.engine.own_weights);
    var reads: std.ArrayList(expert_io.BatchRead) = .empty;
    defer reads.deinit(allocator);
    try reads.ensureTotalCapacity(allocator, pending.items.len);
    var total_bytes: u64 = 0;

    for (pending.items) |*p| {
        if (p.meta.bytes == 0 or p.meta.bytes < floor) {
            const host = try allocator.alloc(u8, @max(p.meta.bytes, 1));
            p.host = host;
            if (p.meta.bytes > 0) {
                reads.appendAssumeCapacity(.{ .fd = open_fds.items[p.shard_idx], .offset = p.meta.offset, .dst = host[0..p.meta.bytes] });
            }
        } else {
            const region = try ownedRegion(p.meta.bytes);
            p.region = region;
            reads.appendAssumeCapacity(.{ .fd = open_fds.items[p.shard_idx], .offset = p.meta.offset, .dst = region.ptr[0..p.meta.bytes] });
        }
        total_bytes += p.meta.bytes;
    }

    const read_t0 = load_clock.now();
    try expert_io.preadBatch(allocator, reads.items, 8);
    load_clock.readDone(read_t0, total_bytes);

    for (pending.items) |*p| {
        const wrapped = if (p.region) |region| blk: {
            p.region = null;
            break :blk try wrapFilledRegion(region, p.meta.bytes, p.meta.shape[0..p.meta.ndim], p.meta.dtype);
        } else blk: {
            const host = p.host.?;
            break :blk try wrapSmallHostBytes(host, p.meta.bytes, p.meta.shape[0..p.meta.ndim], p.meta.dtype);
        };
        try installLoadedTensor(allocator, &weights, p.key, wrapped.array, s, fused_streaming);
    }

    // Incomplete-checkpoint guard. A dir with config/tokenizer but no (or no
    // usable) *.safetensors is the classic interrupted-download shape: the
    // small files land first, the multi-GB weight shards never finalize. Before
    // this guard the loader returned an empty map and the caller crashed with a
    // misleading `MISSING WEIGHT: <prefix>.embed_tokens.weight` (the first
    // weight looked up) + `unreachable`, pointing at the model arch instead of
    // the download. Fail here with an actionable message, mirroring the
    // tokenizer path's "incomplete download?" hint (see main.zig).
    if (weights.count() == 0) {
        log.err("no usable weights loaded from {s} ({d} *.safetensors file(s) found) — the checkpoint looks like an incomplete download (config/tokenizer present, weight shards missing). Re-download the model (e.g. `sushi pull <model>`) or delete the dir and re-fetch.\n", .{ model_dir, file_count });
        return error.NoWeightFiles;
    }

    log.info("Loaded {d} weights from {d} file(s)\n", .{ weights.count(), file_count });
    reportF16Narrowing();
    return weights;
}

/// Whether a just-loaded f16 tensor must be narrowed to the engine's bf16
/// activation dtype.
///
/// Two shapes qualify, for the same underlying reason — an f16 value that
/// meets a bf16 activation promotes the RESULT to f32:
///
///   - Quant SIDE tensors (scales/biases), which can be 2-D so they are keyed
///     on the suffix. f16 side tensors force gather_qmm/qmatmul onto a ~4x
///     slower mixed-dtype path (2-bit MoE live, 2026-07-14: 0.70 vs 0.18 ms
///     per 8-expert gather).
///   - ANY 1-D f16 tensor: a per-channel table (norm weight, bias, A_log,
///     dt_bias) that is multiplied or added straight into the residual. Leave
///     one f16 and the residual turns f32 at the first layer and STAYS f32,
///     so every later weight read is upcast — the YaRN-mscale class,
///     one level up. Measured on prism-ml/Ternary-Bonsai-27B-mlx-2bit (the
///     only f16 checkpoint on hand, a GDN hybrid): 27.99 -> 23.88
///     ms/forward, 14.7%, three paired boots with cooldown.
///
/// Plain multi-dimensional WEIGHTS keep their dtype. They are matmul
/// OPERANDS, and MLX selects its kernel off that dtype, so narrowing one is a
/// kernel-selection change rather than a promotion fix — measured as a wash
/// here (23.15 vs 23.47 ms, inside boot-to-boot drift), so the minimal rule
/// is the one that ships.
///
/// The cast node stays lazy, so the load-time batch eval materializes bf16
/// directly. Delta from the 3 dropped mantissa bits: cos 0.99999994 — far
/// below any quant noise floor.
pub fn narrowsLoadedF16(key: []const u8, ndim: usize, dtype: mlx.mlx_dtype) bool {
    if (dtype != .float16) return false;
    if (std.mem.endsWith(u8, key, ".scales") or std.mem.endsWith(u8, key, ".biases")) return true;
    // Trellis bank scales are read as F16 by `trunk_stq.load`; the kernels take no bf16.
    if (std.mem.endsWith(u8, key, ".suh") or std.mem.endsWith(u8, key, ".svh")) return false;
    return ndim == 1;
}

/// Count of 1-D f16 tables narrowed this load — reported once per model so a
/// declined normalization is nameable from the log instead of silently
/// reading as "this checkpoint just isn't f16".
var narrowed_1d: usize = 0;

pub fn reportF16Narrowing() void {
    if (narrowed_1d == 0) return;
    log.info("[dtype] narrowed {d} 1-D f16 tables to bf16\n", .{narrowed_1d});
    narrowed_1d = 0;
}

pub fn loadSafetensorsFile(
    allocator: std.mem.Allocator,
    weights: *Weights,
    path: [*:0]const u8,
    s: mlx.mlx_stream,
    load_vision: bool,
) !void {
    var reader = expert_io.ParallelReader.init(allocator, expert_io.ParallelReader.default_chunk, expert_io.ParallelReader.default_workers);
    defer reader.deinit();
    return loadSafetensorsFileMode(allocator, &reader, weights, path, s, load_vision, null, false, null, null);
}

fn putLoadedWeight(allocator: std.mem.Allocator, weights: *Weights, key: []const u8, value: mlx.mlx_array) !void {
    const gop = try weights.map.getOrPut(key);
    if (gop.found_existing) {
        // A tensor two unindexed files carry: the later one stands, the earlier is released.
        _ = mlx.mlx_array_free(gop.value_ptr.*);
        gop.value_ptr.* = value;
        return;
    }
    gop.key_ptr.* = allocator.dupe(u8, key) catch |err| {
        weights.map.removeByPtr(gop.key_ptr);
        return err;
    };
    gop.value_ptr.* = value;
}

/// The shard being read, the index's tensor-to-shard map and the indexed shards on disk.
const ShardOwners = struct { map: std.json.ObjectMap, present: *const std.StringHashMapUnmanaged(void), file: []const u8 };

/// `model.safetensors.index.json` parsed with its own copies of every string, or null when it
/// has no `weight_map` object.
fn indexWeightMap(io: std.Io, allocator: std.mem.Allocator, dir: std.Io.Dir) ?std.json.Parsed(std.json.Value) {
    const raw = dir.readFileAlloc(io, "model.safetensors.index.json", allocator, .limited(16 * 1024 * 1024)) catch return null;
    defer allocator.free(raw);
    const parsed = std.json.parseFromSlice(std.json.Value, allocator, raw, .{ .allocate = .alloc_always }) catch return null;
    if (parsed.value == .object) if (parsed.value.object.get("weight_map")) |wm| if (wm == .object) return parsed;
    parsed.deinit();
    return null;
}

/// MLX's safetensors dtype table (`dtype_from_safetensor_str`): FP8 codes load as `uint8`.
fn safetensorsDtype(name: []const u8) ?struct { mlx.mlx_dtype, u64 } {
    const table = [_]struct { []const u8, mlx.mlx_dtype, u64 }{
        .{ "F32", .float32, 4 },   .{ "F16", .float16, 2 },   .{ "BF16", .bfloat16, 2 }, .{ "I64", .int64, 8 },
        .{ "I32", .int32, 4 },     .{ "I16", .int16, 2 },     .{ "I8", .int8, 1 },       .{ "U64", .uint64, 8 },
        .{ "U32", .uint32, 4 },    .{ "U16", .uint16, 2 },    .{ "U8", .uint8, 1 },      .{ "BOOL", .bool_, 1 },
        .{ "C64", .complex64, 8 }, .{ "F8_E4M3", .uint8, 1 }, .{ "F8_E8M0", .uint8, 1 },
    };
    for (table) |row| if (std.mem.eql(u8, row[0], name)) return .{ row[1], row[2] };
    return null;
}

pub const TensorArray = struct {
    array: mlx.mlx_array,
    /// The array's own bytes; valid as long as `array`.
    bytes: []const u8,
    /// The mapping MLX imported as the array's buffer; null when it copied instead.
    mapped: ?[*]const u8 = null,
};


/// The size from which the load maps a weight: every weight when the engine of our own holds the weights, since a
/// weight in its pool would sit under every forward's cap; `model.import_min_bytes` when MLX does.
pub fn importFloor(engine_weights: bool) usize {
    return if (engine_weights) 1 else model.import_min_bytes;
}

/// `len` bytes at `offset` as a `shape`/`dtype` array, read around the file cache with the read
/// and copy of its chunks spread over several threads (`expert_io.ParallelReader`). A large tensor
/// lands at offset 0 of an anonymous mapping MLX imports as its buffer: a view at an offset
/// inside a buffer is not safe in this engine. Caller frees `array`.
pub fn readTensorArray(reader: *expert_io.ParallelReader, fd: std.c.fd_t, offset: u64, len: usize, shape: []const c_int, dtype: mlx.mlx_dtype) !TensorArray {
    if (len == 0 or len < importFloor(mlx.engine.own_weights)) {
        const host = try reader.allocator.alloc(u8, @max(len, 1));
        defer reader.allocator.free(host);
        try reader.fill(fd, host[0..len], offset);
        // A load whose weights are the engine's makes its small tensors there too: MLX's would be imported at every use.
        const array = if (mlx.engine.own_weights)
            mlx.made(mlx.engine.mlx_array_new_data(host.ptr, shape.ptr, @intCast(shape.len), dtype)) catch return error.EngineWeightWrap
        else
            mlx.newData(host.ptr, shape, dtype) catch return error.OutOfMemory;
        errdefer _ = mlx.mlx_array_free(array);
        try mlx.check(mlx.mlx_array_eval(array));
        return .{ .array = array, .bytes = if (len == 0) &.{} else mlx.mlx_array_data_uint8(array).?[0..len] };
    }
    const region = try ownedRegion(len);
    reader.fill(fd, region.ptr[0..len], offset) catch |err| {
        destroyRegion(region);
        return err;
    };
    const ptr = region.ptr;
    const wrapped = try wrapRegion(region, shape, dtype);
    return .{ .array = wrapped.array, .bytes = mlx.mlx_array_data_uint8(wrapped.array).?[0..len], .mapped = if (wrapped.aliased) ptr else null };
}

pub const MappedRegion = struct { ptr: [*]align(std.heap.page_size_min) u8, len: usize };

/// Bytes of the live regions MLX holds as array buffers (`wrapOwned`), the weights sushi owns.

const Span = struct { ptr: usize, len: usize };
var span_lock: std.atomic.Value(bool) = .init(false);
var spans: std.ArrayList(Span) = .empty;

fn lockSpans() void {
    while (span_lock.swap(true, .acquire)) std.atomic.spinLoopHint();
}

fn trackRegion(region: *const MappedRegion) void {
    _ = model.owned_bytes.fetchAdd(region.len, .monotonic);
    lockSpans();
    defer span_lock.store(false, .release);
    spans.append(std.heap.c_allocator, .{ .ptr = @intFromPtr(region.ptr), .len = region.len }) catch {};
}

/// Does `ptr` lie inside a live owned region? A test helper and the load log's audit.
/// Every byte sushi maps and MLX sees without a copy: weight regions plus the expert slab pools.
pub fn ownedBytesTotal() u64 {
    return model.owned_bytes.load(.monotonic) + expert_io.slab_bytes.load(.monotonic);
}

pub fn ownsPointer(ptr: ?*const anyopaque) bool {
    const at = @intFromPtr(ptr orelse return false);
    lockSpans();
    defer span_lock.store(false, .release);
    for (spans.items) |sp| if (at >= sp.ptr and at < sp.ptr + sp.len) return true;
    return false;
}

pub fn ownedRegionCount() usize {
    lockSpans();
    defer span_lock.store(false, .release);
    return spans.items.len;
}

/// A zeroed, page-rounded anonymous mapping of at least `len` bytes (a mapping cannot be empty).
pub fn ownedRegion(len: usize) !*MappedRegion {
    const size: usize = @intCast(expert_io.pageRoundUp(@max(len, 1)));
    const mapped = std.c.mmap(null, size, .{ .READ = true, .WRITE = true }, .{ .TYPE = .PRIVATE, .ANONYMOUS = true }, -1, 0);
    if (mapped == std.c.MAP_FAILED) return error.OutOfMemory;
    const region = std.heap.c_allocator.create(MappedRegion) catch {
        _ = std.c.munmap(@alignCast(mapped), size);
        return error.OutOfMemory;
    };
    region.* = .{ .ptr = @ptrCast(@alignCast(mapped)), .len = size };
    return region;
}

/// A weight a Cooler load built with an op, moved from the engine's pool into an owned region in place: every handle
/// and view on it reads the region from here on. A weight already mapped, or one of MLX's, stays where it is.
pub fn ownInPlace(arr: mlx.mlx_array) !void {
    if (arr.ctx == null or !mlx.engine.isOurs(arr) or mlx.engine.isMapped(arr)) return;
    const region = try ownedRegion(mlx.engine.storeLen(arr));
    trackRegion(region);
    if (!mlx.engine.moveToMapped(arr, region.ptr, region.len, region, unmapRegion)) {
        unmapRegion(region);
        return error.EngineWeightWrap;
    }
}

/// Releases a region that was never wrapped.
pub fn destroyRegion(region: *MappedRegion) void {
    _ = std.c.munmap(region.ptr, region.len);
    std.heap.c_allocator.destroy(region);
}

/// `region` as an evaluated array; `aliased` is false when MLX copied the mapping instead of importing it, which
/// releases the region.
fn wrapRegion(region: *MappedRegion, shape: []const c_int, dtype: mlx.mlx_dtype) !struct { array: mlx.mlx_array, aliased: bool } {
    const ptr = region.ptr;
    trackRegion(region);
    const array = if (mlx.engine.own_weights)
        mlx.engine.wrapMapped(ptr, shape, dtype, region, unmapRegion)
    else
        mlx.mlx_array_new_data_managed_payload(ptr, shape.ptr, @intCast(shape.len), dtype, region, unmapRegion);
    if (array.ctx == null) {
        // Neither maker has adopted the mapping when it fails (MLX throws before it does, and its copy branch runs
        // the deleter last), so this is the region's only release.
        unmapRegion(region);
        if (!mlx.engine.own_weights) return error.OutOfMemory;
        var said: [256]u8 = undefined;
        log.err("[load] the engine could not wrap a weight: {s}\n", .{mlx.takeError(&said) orelse "no reason given"});
        return error.EngineWeightWrap;
    }
    errdefer _ = mlx.mlx_array_free(array);
    try mlx.check(mlx.mlx_array_eval(array));
    return .{ .array = array, .aliased = mlx.mlx_array_data_uint8(array) == ptr };
}

/// `held.*` as an evaluated `shape`/`dtype` array whose buffer is the region itself. The region is taken, and `held`
/// nulled, before anything can fail: on success it goes with the array, on failure it is already released, so a
/// caller's `errdefer` over `held` frees nothing twice. A mapping Metal refuses is copied by MLX into its own
/// allocator, which is `error.OwnedImportCopied`.
pub fn wrapOwned(held: *?*MappedRegion, shape: []const c_int, dtype: mlx.mlx_dtype) !mlx.mlx_array {
    const region = held.*.?;
    held.* = null;
    const wrapped = try wrapRegion(region, shape, dtype);
    if (wrapped.aliased) return wrapped.array;
    _ = model.refused_imports.fetchAdd(1, .monotonic);
    _ = mlx.mlx_array_free(wrapped.array);
    return error.OwnedImportCopied;
}

pub fn unmapRegion(payload: ?*anyopaque) callconv(.c) void {
    const region: *MappedRegion = @ptrCast(@alignCast(payload.?));
    _ = model.owned_bytes.fetchSub(region.len, .monotonic);
    {
        lockSpans();
        defer span_lock.store(false, .release);
        for (spans.items, 0..) |sp, i| if (sp.ptr == @intFromPtr(region.ptr)) {
            _ = spans.swapRemove(i);
            break;
        };
    }
    destroyRegion(region);
}

/// One header entry's payload as an MLX array. Caller frees.
pub fn readSafetensor(reader: *expert_io.ParallelReader, fd: std.c.fd_t, header: *const expert_io.SafetensorsHeader, meta: std.json.Value) !mlx.mlx_array {
    return (try readSafetensorArray(reader, fd, header, meta)).array;
}

pub const SafetensorMeta = struct {
    dtype: mlx.mlx_dtype,
    ndim: usize,
    shape: [16]c_int,
    offset: u64,
    bytes: usize,
};

pub fn parseSafetensorMeta(header: *const expert_io.SafetensorsHeader, meta: std.json.Value) !SafetensorMeta {
    if (meta != .object) return error.InvalidSafetensorsTensor;
    const dtype_value = meta.object.get("dtype") orelse return error.InvalidSafetensorsTensor;
    const dims = meta.object.get("shape") orelse return error.InvalidSafetensorsTensor;
    const offsets = meta.object.get("data_offsets") orelse return error.InvalidSafetensorsTensor;
    if (dtype_value != .string or dims != .array or dims.array.items.len > 16 or offsets != .array or offsets.array.items.len != 2) return error.InvalidSafetensorsTensor;
    const dtype, const itemsize = safetensorsDtype(dtype_value.string) orelse return error.UnsupportedSafetensorsDtype;
    var shape: [16]c_int = undefined;
    var bytes: u64 = itemsize;
    for (dims.array.items, 0..) |dim, i| {
        if (dim != .integer or dim.integer < 0 or dim.integer > std.math.maxInt(c_int)) return error.InvalidSafetensorsTensor;
        shape[i] = @intCast(dim.integer);
        bytes = try std.math.mul(u64, bytes, @intCast(dim.integer));
    }
    const lo = offsets.array.items[0];
    const hi = offsets.array.items[1];
    if (lo != .integer or hi != .integer or lo.integer < 0 or hi.integer < lo.integer or @as(u64, @intCast(hi.integer - lo.integer)) != bytes) return error.InvalidSafetensorsTensor;
    return .{
        .dtype = dtype,
        .ndim = dims.array.items.len,
        .shape = shape,
        .offset = header.data_start + @as(u64, @intCast(lo.integer)),
        .bytes = @intCast(bytes),
    };
}

/// Wraps an already-filled `MappedRegion` as a `TensorArray` (taking ownership of `region` on every path).
pub fn wrapFilledRegion(region: *MappedRegion, len: usize, shape: []const c_int, dtype: mlx.mlx_dtype) !TensorArray {
    const ptr = region.ptr;
    const wrapped = try wrapRegion(region, shape, dtype);
    return .{ .array = wrapped.array, .bytes = mlx.mlx_array_data_uint8(wrapped.array).?[0..len], .mapped = if (wrapped.aliased) ptr else null };
}

/// Wraps an already-filled host slice (`len < importFloor`) as a `TensorArray`.
pub fn wrapSmallHostBytes(host: []const u8, len: usize, shape: []const c_int, dtype: mlx.mlx_dtype) !TensorArray {
    const array = if (mlx.engine.own_weights)
        mlx.made(mlx.engine.mlx_array_new_data(host.ptr, shape.ptr, @intCast(shape.len), dtype)) catch return error.EngineWeightWrap
    else
        mlx.newData(host.ptr, shape, dtype) catch return error.OutOfMemory;
    errdefer _ = mlx.mlx_array_free(array);
    try mlx.check(mlx.mlx_array_eval(array));
    return .{ .array = array, .bytes = if (len == 0) &.{} else mlx.mlx_array_data_uint8(array).?[0..len] };
}

/// `readSafetensor` with the import's outcome: `mapped` is null for a tensor MLX copied.
pub fn readSafetensorArray(reader: *expert_io.ParallelReader, fd: std.c.fd_t, header: *const expert_io.SafetensorsHeader, meta: std.json.Value) !TensorArray {
    const m = try parseSafetensorMeta(header, meta);
    const t0 = load_clock.now();
    const array = try readTensorArray(reader, fd, m.offset, m.bytes, m.shape[0..m.ndim], m.dtype);
    load_clock.readDone(t0, m.bytes);
    return array;
}

/// The resident key a shard tensor loads under, or null when it is skipped.
pub fn loadedKey(
    key_raw: []const u8,
    key_buf: []u8,
    load_vision: bool,
    streaming: ?StreamingLoad,
    drops_mtp: bool,
    shard: ?ShardOwners,
) ?[]const u8 {
    if (std.mem.eql(u8, key_raw, "__metadata__")) return null;
    if (shard) |sh| if (sh.map.get(key_raw)) |owner| {
        if (owner == .string and !std.mem.eql(u8, owner.string, sh.file) and sh.present.contains(owner.string)) return null;
    };
    const key = if (streaming) |load| streamedResidentKey(load, key_buf, key_raw) orelse return null else key_raw;
    if (!shouldKeepWeightKey(key, load_vision) or (drops_mtp and streamingDropsWeightKey(key))) return null;
    return key;
}

fn installLoadedTensor(allocator: std.mem.Allocator, weights: *Weights, key_str: []const u8, value: mlx.mlx_array, s: mlx.mlx_stream, fused_streaming: bool) !void {
    // Read the shape BEFORE the cast frees `value` — a freed handle's
    // ndim is a use-after-free, not a zero.
    const ndim = mlx.mlx_array_ndim(value);
    var final_value = value;
    errdefer if (final_value.ctx != null) {
        _ = mlx.mlx_array_free(final_value);
    };
    if (narrowsLoadedF16(key_str, ndim, mlx.mlx_array_dtype(value))) {
        var cast = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(cast);
        try mlx.check(mlx.mlx_astype(&cast, value, .bfloat16, s));
        _ = mlx.mlx_array_free(value);
        final_value = cast;
        if (ndim == 1) narrowed_1d += 1;
    }

    if (fused_streaming and std.mem.endsWith(u8, key_str, ".mlp.experts.gate_up_proj")) {
        var pair = try splitFusedGateUp(final_value, s);
        errdefer {
            if (pair[0].ctx != null) _ = mlx.mlx_array_free(pair[0]);
            if (pair[1].ctx != null) _ = mlx.mlx_array_free(pair[1]);
        }
        _ = mlx.mlx_array_free(final_value);
        final_value = .{ .ctx = null };
        var gate_key_buf: [512]u8 = undefined;
        var up_key_buf: [512]u8 = undefined;
        const prefix_len = key_str.len - "experts.gate_up_proj".len;
        const gate_key = std.fmt.bufPrint(&gate_key_buf, "{s}switch_mlp.gate_proj.weight", .{key_str[0..prefix_len]}) catch return error.NameTooLong;
        const up_key = std.fmt.bufPrint(&up_key_buf, "{s}switch_mlp.up_proj.weight", .{key_str[0..prefix_len]}) catch return error.NameTooLong;
        try putLoadedWeight(allocator, weights, gate_key, pair[0]);
        pair[0] = .{ .ctx = null };
        try putLoadedWeight(allocator, weights, up_key, pair[1]);
        pair[1] = .{ .ctx = null };
        return;
    }
    if (fused_streaming and std.mem.endsWith(u8, key_str, ".mlp.experts.down_proj")) {
        var down_key_buf: [512]u8 = undefined;
        const prefix_len = key_str.len - "experts.down_proj".len;
        const down_key = std.fmt.bufPrint(&down_key_buf, "{s}switch_mlp.down_proj.weight", .{key_str[0..prefix_len]}) catch return error.NameTooLong;
        try putLoadedWeight(allocator, weights, down_key, final_value);
        return;
    }
    if (fused_streaming and arch_load.fusedStreamFoldsNorm(key_str)) {
        const folded = try foldDeltaNorm(final_value, s);
        _ = mlx.mlx_array_free(final_value);
        final_value = folded;
    }
    if (fused_streaming and std.mem.endsWith(u8, key_str, "conv1d.weight") and mlx.mlx_array_ndim(final_value) == 3) {
        const transposed = try transposeFusedConv(final_value, s);
        _ = mlx.mlx_array_free(final_value);
        final_value = transposed;
    }
    try putLoadedWeight(allocator, weights, key_str, final_value);
}

/// `announce` names the shard in the log once its first tensor loads; a shard that loads nothing stays silent.
fn loadSafetensorsFileMode(
    allocator: std.mem.Allocator,
    reader: *expert_io.ParallelReader,
    weights: *Weights,
    path: [*:0]const u8,
    s: mlx.mlx_stream,
    load_vision: bool,
    streaming: ?StreamingLoad,
    drop_mtp: bool,
    shard: ?ShardOwners,
    announce: ?[]const u8,
) !void {
    // Only the dense HF layout needs the converter's work at load time: the
    // fused bank split, the delta norms and the conv transpose. An MLX pack
    // ships every resident tensor in its serving layout already.
    const fused_streaming = streaming != null and streaming.?.layout == .bf16_fused;
    const drops_mtp = drop_mtp or (streaming != null and !streaming.?.keep_mtp);
    // Read here rather than through MLX's loader, whose descriptor cannot take F_NOCACHE:
    // filtered tensors are never read, kept ones bypass the file cache (`readTensorArray`).
    const fd = try expert_io.openHinted(std.mem.span(path), .{ .readahead_off = false });
    defer _ = std.c.close(fd);
    const header_t0 = load_clock.now();
    var header = try expert_io.SafetensorsHeader.read(allocator, fd);
    defer header.deinit();
    load_clock.headersDone(header_t0);
    var tensors = header.parsed.value.object.iterator();
    var pending_announce = announce;
    while (tensors.next()) |entry| {
        var key_buf: [512]u8 = undefined;
        const key_str = loadedKey(entry.key_ptr.*, &key_buf, load_vision, streaming, drops_mtp, shard) orelse continue;
        if (pending_announce) |name| {
            log.info("Loading {s}...\n", .{name});
            pending_announce = null;
        }
        const value = try readSafetensor(reader, fd, &header, entry.value_ptr.*);
        try installLoadedTensor(allocator, weights, key_str, value, s, fused_streaming);
    }
}

/// True if the safetensors weight `key` should be retained for the text
/// forward pass: a vision tower (the Qwen pack's `vision_tower.`, the
/// Qwen3-VL/GLM `model.visual.`) is dropped unless `load_vision` is set.
/// MTP-style head tensors (`*.mtp.*`) are kept (the binder ignores them, but
/// the loader doesn't need to know that).
pub fn shouldKeepWeightKey(key: []const u8, load_vision: bool) bool {
    if (load_vision) return true;
    return !(std.mem.startsWith(u8, key, "vision_tower.") or std.mem.startsWith(u8, key, "model.visual."));
}
