//! deepseek_v41 weights from the release's own shards: the resident trunk is read by name, filtered
//! at the safetensors header so a tensor the engine does not hold is never read. Routed experts,
//! and the Engram tables are not part of it; the DSpark stages (`mtp.*`, experts included) and the vision tower
//! (with the trunk's image routing biases) load only when asked for.
const std = @import("std");
const mlx = @import("../mlx.zig");
const model = @import("../model.zig");
const model_weights = @import("../model_weights.zig");
const expert_io = @import("../expert_io.zig");
const vision = @import("dsv41_vision.zig");
const exl3 = @import("sushi_exl3");
const weights_where = @import("../weights_where.zig");
const catalog_mod = @import("../checkpoint_catalog.zig");
const CheckpointCatalog = catalog_mod.CheckpointCatalog;
const slice_plan = @import("../tp/slice_plan.zig");

pub const Parts = struct {
    /// Routed experts as stacked-at-load banks (a checkpoint small enough to hold them); streamed ones are not read here.
    experts: bool = false,
    /// The DSpark drafter's stages with their own routed experts, always resident.
    dspark: bool = false,
    /// The vision tower, the aligner, the span delimiters and each backbone layer's image routing bias.
    vision: bool = false,
};

/// Key prefix of the zero pad tensors a repacked shard carries.
pub const pad_prefix = exl3.group_layout.pad_prefix;

/// Single declarative role classifier for every DeepSeek-V4.1 checkpoint tensor key,
/// driving both resident byte accounting and weight loading so bills and loads cannot drift.
pub const Role = enum {
    trunk,
    routed_expert,
    engram_table,
    dspark,
    vision_tower,
    vision_bias,
    pad,
    dspark_vision_bias,
};

pub fn roleOf(key: []const u8) Role {
    // A repacked shard's zero fill that puts the next trellis on a page; it is no weight.
    if (std.mem.startsWith(u8, key, pad_prefix)) return .pad;
    // A DSpark draft is text: its stages' image routing biases are never read.
    if (std.mem.startsWith(u8, key, "mtp.")) {
        return if (std.mem.endsWith(u8, key, ".bias_vl")) .dspark_vision_bias else .dspark;
    }
    if (std.mem.endsWith(u8, key, ".bias_vl")) return .vision_bias;
    for ([_][]const u8{ "vision.", "aligner.", "image_" }) |p| {
        if (std.mem.startsWith(u8, key, p)) return .vision_tower;
    }
    if (std.mem.indexOf(u8, key, ".engram.embed.") != null) return .engram_table;
    if (std.mem.indexOf(u8, key, ".ffn.experts.") != null) return .routed_expert;
    // An STQ pack's routed rate groups, which stream.
    if (std.mem.startsWith(u8, key, "model.layers.") and std.mem.indexOf(u8, key, ".mlp.switch_mlp.") != null)
        return .routed_expert;
    return .trunk;
}

/// A tensor only an image request reads.
pub fn isVisionKey(key: []const u8) bool {
    return switch (roleOf(key)) {
        .vision_tower, .vision_bias => true,
        else => false,
    };
}

/// Does the resident load keep `key`?
pub fn keeps(key: []const u8, parts: Parts) bool {
    return switch (roleOf(key)) {
        .trunk => true,
        .routed_expert => parts.experts,
        .dspark => parts.dspark,
        .vision_tower, .vision_bias => parts.vision,
        .engram_table, .pad, .dspark_vision_bias => false,
    };
}

/// A vision-tower tensor (not a routing bias): what a tower test loads without the trunk.
pub fn isTowerKey(key: []const u8) bool {
    return roleOf(key) == .vision_tower;
}

/// Collects NUL-terminated layer prefixes that ship `.attn.compressor.wgate.weight` (pooling compressor).
fn collectPooledPrefixes(allocator: std.mem.Allocator, catalog: *const CheckpointCatalog, pooled: *std.ArrayList(u8)) !usize {
    var matched_shards: usize = 0;
    for (catalog.shards, 0..) |shard, si| {
        if (!catalog.uses_index and (!std.mem.startsWith(u8, shard.name, "model") or !std.mem.endsWith(u8, shard.name, ".safetensors")))
            continue;
        matched_shards += 1;
        for (catalog.shardTensors(@intCast(si))) |entry| {
            if (std.mem.endsWith(u8, entry.name, ".attn.compressor.wgate.weight")) {
                const k = entry.name;
                try pooled.appendSlice(allocator, k[0 .. k.len - "wgate.weight".len]);
                try pooled.append(allocator, 0);
            }
        }
    }
    return matched_shards;
}

/// True for DS41 tensors that `Model.init` / `Dsv41Vision.init` transforms into new storage and drops
/// immediately after load (stacked expert banks, requantized vision bf16 matrices, Engram q/k inputs,
/// widened/repeated weights). Kept in dedicated regions instead of resident `WeightArena` slabs so 100%
/// of their pages unmap on drop.
fn isTransientEntry(entry: *const catalog_mod.TensorEntry, pooled: []const u8) bool {
    const key = entry.name;
    if (raggedSlot(key) != null or bankSlot(key) != null) return true;
    if (std.mem.indexOf(u8, key, ".ffn.experts.") != null) return true;
    if (requantizedShapeEntry(entry) != null) return true;
    if (std.mem.endsWith(u8, key, ".engram.k_weight") or std.mem.endsWith(u8, key, ".engram.q_weight")) return true;
    if (widening(key) != 1) return true;
    if (f32FromEntry(entry, pooled) != 1) return true;
    return false;
}

const LoadCtx = struct {
    parts: Parts,
    pooled: []const u8,
};

fn keepResident(key: []const u8, ctx: LoadCtx) bool {
    return keeps(key, ctx.parts);
}

fn transientResident(entry: *const catalog_mod.TensorEntry, ctx: LoadCtx) bool {
    return isTransientEntry(entry, ctx.pooled);
}

/// Every tensor of `catalog` that `keeps`, by its release name.
pub fn loadResidentFromCatalog(allocator: std.mem.Allocator, catalog: *const CheckpointCatalog, parts: Parts) !model_weights.Weights {
    var pooled: std.ArrayList(u8) = .empty;
    defer pooled.deinit(allocator);
    _ = try collectPooledPrefixes(allocator, catalog, &pooled);
    return weights_where.loadWhereFromCatalogWithTransient(
        "dsv41",
        allocator,
        catalog,
        LoadCtx{ .parts = parts, .pooled = pooled.items },
        keepResident,
        transientResident,
    );
}

/// Every tensor of the checkpoint at `dir_path` that `keeps`, by its release name.
pub fn loadResident(io: std.Io, allocator: std.mem.Allocator, dir_path: []const u8, parts: Parts) !model_weights.Weights {
    if (CheckpointCatalog.currentFor(dir_path)) |cat| {
        return loadResidentFromCatalog(allocator, cat, parts);
    }
    var cat = try CheckpointCatalog.open(allocator, io, dir_path);
    defer cat.deinit();
    return loadResidentFromCatalog(allocator, &cat, parts);
}

/// `loadResident` with optional on-the-fly load-time TP slicing for an unsplit pack.
pub fn loadResidentSliced(io: std.Io, allocator: std.mem.Allocator, dir_path: []const u8, parts: Parts, plan: ?slice_plan.SlicePlan) !model_weights.Weights {
    const pl = plan orelse return loadResident(io, allocator, dir_path, parts);
    var pooled: std.ArrayList(u8) = .empty;
    defer pooled.deinit(allocator);
    if (CheckpointCatalog.currentFor(dir_path)) |cat| {
        _ = try collectPooledPrefixes(allocator, cat, &pooled);
        return weights_where.loadWhereFromCatalogWithTransientSliced(
            "dsv41",
            allocator,
            cat,
            LoadCtx{ .parts = parts, .pooled = pooled.items },
            keepResident,
            transientResident,
            pl,
            sliceForPlan,
        );
    }
    var cat = try CheckpointCatalog.open(allocator, io, dir_path);
    defer cat.deinit();
    _ = try collectPooledPrefixes(allocator, &cat, &pooled);
    return weights_where.loadWhereFromCatalogWithTransientSliced(
        "dsv41",
        allocator,
        &cat,
        LoadCtx{ .parts = parts, .pooled = pooled.items },
        keepResident,
        transientResident,
        pl,
        sliceForPlan,
    );
}

fn sliceForPlan(key: []const u8, shape: []const u64, p: slice_plan.SlicePlan) !?weights_where.TensorSlice {
    const s = (try p.sliceFor(key)) orelse return null;
    try slice_plan.validateGrain(key, shape, s.axis, s.grains);
    return .{ .axis = s.axis, .lo = s.lo, .hi = s.hi, .grains = s.grains };
}

/// Only the vision tower, aligner and span delimiters of the checkpoint at `dir_path`.
pub fn loadTower(io: std.Io, allocator: std.mem.Allocator, dir_path: []const u8) !model_weights.Weights {
    return weights_where.loadWhereWithTransient("dsv41", io, allocator, dir_path, {}, struct {
        fn f(key: []const u8, _: void) bool {
            return isTowerKey(key);
        }
    }.f, struct {
        fn tr(entry: *const catalog_mod.TensorEntry, _: void) bool {
            return requantizedShapeEntry(entry) != null;
        }
    }.tr);
}

/// The pack's routed trellis tensors against the `order` its config names, before any weight loads: each is stored
/// under that order's name, has that order's grid for a `hidden` x `inter` expert, and lies in a shard that stamps it.
pub const validateTileOrder = @import("../pack_index.zig").validateTileOrder;

/// Bytes the resident load holds once built: the stored tensors, the head widened to f32, and each
/// fp8 weight's 32x32 scale grid spread over its rows. `engine` is whether the engine of our own holds the weights,
/// which maps every one (`model.importFloor`).
pub fn residentBytes(io: std.Io, allocator: std.mem.Allocator, dir_path: []const u8, engine: bool) !u64 {
    return sumBytes(io, allocator, dir_path, .trunk, false, engine);
}

/// Bytes the vision tower adds once loaded: its block and aligner matrices as the affine 8-bit codes they are
/// requantized to (`dsv41_vision.Dsv41Vision.init`), the rest as stored, bf16.
/// `keep_bf16` (`--vision-bf16`) bills every matrix as stored.
pub fn visionBytes(io: std.Io, allocator: std.mem.Allocator, dir_path: []const u8, keep_bf16: bool, engine: bool) !u64 {
    return sumBytes(io, allocator, dir_path, .vision, keep_bf16, engine);
}

/// Does the catalog ship the DSpark stages? Zero syscalls.
pub fn shipsDsparkFromCatalog(catalog: *const CheckpointCatalog) bool {
    return catalog.hasWeight("mtp.0.main_proj.weight") or catalog.hasWeight("mtp.0.main_proj.trellis");
}

/// Does the checkpoint ship the DSpark stages? Its weight index names `mtp.0.main_proj` (stored, or a trellis bank).
pub fn shipsDspark(io: std.Io, allocator: std.mem.Allocator, dir_path: []const u8) bool {
    if (CheckpointCatalog.currentFor(dir_path)) |cat| return shipsDsparkFromCatalog(cat);
    var dir = std.Io.Dir.openDirAbsolute(io, dir_path, .{}) catch return false;
    defer dir.close(io);
    const raw = dir.readFileAlloc(io, "model.safetensors.index.json", allocator, .limited(64 << 20)) catch return false;
    defer allocator.free(raw);
    return std.mem.indexOf(u8, raw, "\"mtp.0.main_proj.weight\"") != null or std.mem.indexOf(u8, raw, "\"mtp.0.main_proj.trellis\"") != null;
}

/// Bytes the DSpark stages add once built: their tensors and experts, with the Markov head widened to f32.
pub fn dsparkBytes(io: std.Io, allocator: std.mem.Allocator, dir_path: []const u8, engine: bool) !u64 {
    return sumBytes(io, allocator, dir_path, .stages, false, engine);
}

const Section = enum { trunk, stages, vision };

/// Computes `(trunk, mtp, vision)` resident bytes purely in memory from `catalog` (zero syscalls).
pub fn streamedSplitFromCatalog(allocator: std.mem.Allocator, catalog: *const CheckpointCatalog, want_stages: bool, want_vision: bool, keep_bf16: bool, engine: bool) !model_weights.ResidentSplit {
    return streamedSplitFromCatalogWithPlan(allocator, catalog, want_stages, want_vision, keep_bf16, engine, null);
}

pub fn streamedSplitFromCatalogWithPlan(allocator: std.mem.Allocator, catalog: *const CheckpointCatalog, want_stages: bool, want_vision: bool, keep_bf16: bool, engine: bool, tp_plan: ?slice_plan.SlicePlan) !model_weights.ResidentSplit {
    const floor = model_weights.importFloor(engine);

    var pooled: std.ArrayList(u8) = .empty;
    defer pooled.deinit(allocator);
    const matched_shards = try collectPooledPrefixes(allocator, catalog, &pooled);
    if (matched_shards == 0) return error.NoWeightFiles;

    const SlabEntry = struct { shard_idx: usize, file_offset: u64, nbytes: u64 };
    var trunk_slab_entries: std.ArrayList(SlabEntry) = .empty;
    defer trunk_slab_entries.deinit(allocator);

    var totals: [3]u64 = .{ 0, 0, 0 };
    var ragged: [3][ragged_slots]u64 = .{ @splat(0), @splat(0), @splat(0) };
    var banks: [3][bank_slots]u64 = .{ @splat(0), @splat(0), @splat(0) };
    for (catalog.shards, 0..) |shard, si| {
        if (!catalog.uses_index and (!std.mem.startsWith(u8, shard.name, "model") or !std.mem.endsWith(u8, shard.name, ".safetensors")))
            continue;
        for (catalog.shardTensors(@intCast(si))) |*entry| {
            const key = entry.name;
            const role = roleOf(key);
            const mine: Section = switch (role) {
                .trunk => .trunk,
                .dspark => .stages,
                .vision_tower, .vision_bias => .vision,
                .routed_expert, .engram_table, .pad, .dspark_vision_bias => continue,
            };
            if (mine == .stages and !want_stages) continue;
            if (mine == .vision and !want_vision) continue;
            const si_idx: usize = @intFromEnum(mine);
            var stored: u64 = entry.nbytes;
            if (tp_plan) |pl| if (try pl.sliceFor(key)) |sl| {
                try slice_plan.validateGrain(key, entry.shapeSlice(), sl.axis, sl.grains);
                stored = stored / sl.grains * (sl.hi - sl.lo);
            };
            const bytes = stored *| f32FromEntry(entry, pooled.items);
            if (mine == .vision and !keep_bf16) if (requantizedShapeEntry(entry)) |shape| {
                totals[si_idx] +|= vision.quantizedHeldBytes(shape[0], shape[1], engine);
                continue;
            };
            if (raggedSlot(key)) |slot| {
                ragged[si_idx][slot] +|= bytes;
                continue;
            }
            if (bankSlot(key)) |slot| {
                banks[si_idx][slot] +|= bytes;
                continue;
            }
            if (engine and mine == .trunk) {
                // On Cooler, `loadResidentFromCatalog` packs non-transient `< large_threshold` tensors into
                // 256B-aligned `WeightArena` slabs; transient tensors (`widenF32`/`repeatRows`/`engram` inputs)
                // land in dedicated regions that unmap on drop, leaving only their built storage.
                const transient = isTransientEntry(entry, pooled.items);
                if (!transient and stored > 0 and stored < model_weights.WeightArena.large_threshold) {
                    try trunk_slab_entries.append(allocator, .{
                        .shard_idx = si,
                        .file_offset = entry.file_offset,
                        .nbytes = stored,
                    });
                    continue;
                }
                if (std.mem.endsWith(u8, key, ".engram.k_weight")) continue;
                if (std.mem.endsWith(u8, key, ".engram.q_weight")) {
                    totals[si_idx] +|= bytes;
                    continue;
                }
                totals[si_idx] +|= builtBytes(key, bytes, floor);
                continue;
            }
            if (std.mem.endsWith(u8, key, ".engram.q_weight")) {
                totals[si_idx] +|= bytes;
                continue;
            }
            totals[si_idx] +|= builtBytes(key, bytes, floor);
        }
    }
    if (engine and trunk_slab_entries.items.len > 0) {
        std.mem.sort(SlabEntry, trunk_slab_entries.items, {}, struct {
            fn lt(_: void, a: SlabEntry, b: SlabEntry) bool {
                if (a.shard_idx != b.shard_idx) return a.shard_idx < b.shard_idx;
                return a.file_offset < b.file_offset;
            }
        }.lt);
        var sizes = try allocator.alloc(u64, trunk_slab_entries.items.len);
        defer allocator.free(sizes);
        for (trunk_slab_entries.items, 0..) |e, i| sizes[i] = e.nbytes;
        totals[@intFromEnum(Section.trunk)] +|= model_weights.WeightArena.plannedMappedBytes(sizes);
    }
    for (0..3) |si_idx| {
        for (ragged[si_idx]) |b| totals[si_idx] +|= if (b > 0) expert_io.pageRoundUp(b) else 0;
        for (banks[si_idx]) |b| totals[si_idx] +|= if (b < floor) b else expert_io.pageRoundUp(b);
    }
    return .{
        .trunk = totals[@intFromEnum(Section.trunk)],
        .mtp = totals[@intFromEnum(Section.stages)],
        .vision = totals[@intFromEnum(Section.vision)],
    };
}

/// Computes `(trunk, mtp, vision)` resident bytes in a single pass over all shard headers (reusing active catalog when present).
pub fn streamedSplit(io: std.Io, allocator: std.mem.Allocator, dir_path: []const u8, want_stages: bool, want_vision: bool, keep_bf16: bool, engine: bool) !model_weights.ResidentSplit {
    return streamedSplitWithPlan(io, allocator, dir_path, want_stages, want_vision, keep_bf16, engine, null);
}

pub fn streamedSplitWithPlan(io: std.Io, allocator: std.mem.Allocator, dir_path: []const u8, want_stages: bool, want_vision: bool, keep_bf16: bool, engine: bool, tp_plan: ?slice_plan.SlicePlan) !model_weights.ResidentSplit {
    if (CheckpointCatalog.currentFor(dir_path)) |cat| {
        return streamedSplitFromCatalogWithPlan(allocator, cat, want_stages, want_vision, keep_bf16, engine, tp_plan);
    }
    var cat = try CheckpointCatalog.open(allocator, io, dir_path);
    defer cat.deinit();
    return streamedSplitFromCatalogWithPlan(allocator, &cat, want_stages, want_vision, keep_bf16, engine, tp_plan);
}

/// `keeps`' bytes as built, over the trunk, only the DSpark stages, or only the vision tower.
fn sumBytes(io: std.Io, allocator: std.mem.Allocator, dir_path: []const u8, section: Section, keep_bf16: bool, engine: bool) !u64 {
    const split = try streamedSplit(io, allocator, dir_path, section == .stages, section == .vision, keep_bf16, engine);
    return switch (section) {
        .trunk => split.trunk,
        .stages => split.mtp,
        .vision => split.vision,
    };
}

/// The `[out, in]` of a catalog tensor entry the tower requantizes at load (`dsv41_vision.quantizesAtLoad`), else null.
fn requantizedShapeEntry(entry: *const catalog_mod.TensorEntry) ?[2]u64 {
    if (entry.ndim != 2) return null;
    const dims = [2]u64{ entry.shape[0], entry.shape[1] };
    return if (vision.quantizesAtLoad(entry.name, entry.wire_dtype == .bf16, &dims)) dims else null;
}

/// Bytes a stored tensor holds once built. From the load's `floor` it lives in its own page-rounded mapping, built
/// there or read into it; an expert is part of a bank (`bankSlot`).
fn builtBytes(key: []const u8, stored: u64, floor: u64) u64 {
    const built = stored *| widening(key);
    if (std.mem.indexOf(u8, key, ".ffn.experts.") != null or built < floor) return built;
    return expert_io.pageRoundUp(built);
}

/// How many times a stored tensor's bytes the load's f32 copy takes: a pooling compressor's weights (a prefix in
/// `pooled`, each 0-terminated) and Engram's q.k product (q stands for it; k is dropped once it is made) are held in
/// f32. 1 for every other tensor, or one stored in f32 or fp8.
fn f32FromEntry(entry: *const catalog_mod.TensorEntry, pooled: []const u8) u64 {
    const key = entry.name;
    const two = entry.wire_dtype == .bf16 or entry.wire_dtype == .f16;
    if (std.mem.endsWith(u8, key, ".engram.k_weight")) return 0;
    if (std.mem.endsWith(u8, key, ".engram.q_weight")) return if (two) 2 else 1;
    if (!two or !std.mem.endsWith(u8, key, ".weight") or std.mem.indexOf(u8, key, ".attn.compressor.w") == null) return 1;
    var it = std.mem.splitScalar(u8, pooled, 0);
    while (it.next()) |p| if (p.len > 0 and std.mem.startsWith(u8, key, p)) return 2;
    return 1;
}

const ragged_slots = 16 * 9;
const bank_slots = 16 * 6;

/// A DSpark stage's mxfp4 expert tensor `mtp.<s>.ffn.experts.<e>.<w1|w2|w3>.<weight|scale>` as the bank of its (stage,
/// projection, part), which `dsv41_model.loadBank` stacks over every expert into one owned region; null for any other.
fn bankSlot(key: []const u8) ?usize {
    const head = "mtp.";
    if (!std.mem.startsWith(u8, key, head)) return null;
    const dot = std.mem.indexOfScalarPos(u8, key, head.len, '.') orelse return null;
    const stage = std.fmt.parseInt(usize, key[head.len..dot], 10) catch return null;
    const mid = ".ffn.experts.";
    if (stage >= 16 or !std.mem.startsWith(u8, key[dot..], mid)) return null;
    const rest = key[dot + mid.len ..];
    const at = std.mem.indexOfScalar(u8, rest, '.') orelse return null;
    _ = std.fmt.parseInt(usize, rest[0..at], 10) catch return null;
    const tail = rest[at + 1 ..];
    const proj: usize = if (std.mem.startsWith(u8, tail, "w1.")) 0 else if (std.mem.startsWith(u8, tail, "w3.")) 1 else if (std.mem.startsWith(u8, tail, "w2.")) 2 else return null;
    const part: usize = if (std.mem.eql(u8, tail[3..], "weight")) 0 else if (std.mem.eql(u8, tail[3..], "scale")) 1 else return null;
    return stage * 6 + proj * 2 + part;
}

/// A DSpark stage's trellis expert tensor `mtp.<s>.mlp.switch_mlp.<proj>_proj[.gN].<part>` as the one owned region
/// its (stage, projection, part) is built into (`owned_weights.raggedOwned`), or null for any other key.
fn raggedSlot(key: []const u8) ?usize {
    const head = "mtp.";
    if (!std.mem.startsWith(u8, key, head)) return null;
    const dot = std.mem.indexOfScalarPos(u8, key, head.len, '.') orelse return null;
    const stage = std.fmt.parseInt(usize, key[head.len..dot], 10) catch return null;
    const rest = key[dot..];
    const mid = ".mlp.switch_mlp.";
    if (stage >= 16 or !std.mem.startsWith(u8, rest, mid)) return null;
    const tail = rest[mid.len..];
    const proj: usize = if (std.mem.startsWith(u8, tail, "gate_proj")) 0 else if (std.mem.startsWith(u8, tail, "up_proj")) 1 else if (std.mem.startsWith(u8, tail, "down_proj")) 2 else return null;
    const part: usize = if (std.mem.endsWith(u8, tail, ".trellis") or std.mem.endsWith(u8, tail, ".trellis_pm")) 0 else if (std.mem.endsWith(u8, tail, ".suh")) 1 else if (std.mem.endsWith(u8, tail, ".svh")) 2 else return null;
    return stage * 9 + part * 3 + proj;
}

/// How many times the built tensor is as large as the stored one: an fp8 weight's block scale is repeated down its
/// 32 rows, and the bf16 tensors the forward holds in f32 (the head, the confidence head) double; an
/// expert's per-row scales and the Markov head are held as stored.
fn widening(key: []const u8) u64 {
    if (std.mem.indexOf(u8, key, ".ffn.experts.") != null) return 1;
    if (std.mem.endsWith(u8, key, ".scale")) return 32;
    if (std.mem.eql(u8, key, "head.weight")) return 2;
    if (std.mem.endsWith(u8, key, ".confidence_head.proj.weight")) return 2;
    return 1;
}

/// Removes `name` from the map and frees its handle (an array views of it keep their buffer).
pub fn drop(w: *model_weights.Weights, name: []const u8) void {
    if (w.map.fetchRemove(name)) |kv| {
        _ = mlx.mlx_array_free(kv.value);
        w.allocator.free(kv.key);
    }
}

const testing = std.testing;

test "dsv41 source: the resident filter keeps the trunk and drops experts, Engram rows, stages and the tower" {
    const keep = [_][]const u8{
        "embed.weight",                     "head.weight",                  "norm.weight",
        "layers.3.attn.wq_a.weight",        "layers.3.attn.wq_a.scale",     "layers.3.ffn.gate.weight",
        "layers.3.ffn.gate.bias",           "layers.3.ffn.shared_experts.w1.weight", "layers.1.hc_attn_fn",
        "layers.1.engram.wkv.weight",       "layers.1.engram.q_weight",     "layers.2.attn.compressor.wkv.weight",
    };
    for (keep) |k| try testing.expect(keeps(k, .{}));
    for ([_][]const u8{ "layers.3.attn.wq_a.trellis", "head.svh", "embed.scales", "mtp.0.mlp.switch_mlp.up_proj.g1.suh" }) |k|
        try testing.expect(keeps(k, .{ .dspark = true }));
    try testing.expect(!keeps("model.layers.3.mlp.switch_mlp.gate_proj.g2.trellis", .{ .dspark = true }));
    const drop_keys = [_][]const u8{
        "layers.3.ffn.experts.0.w1.weight", "layers.3.ffn.experts.383.w2.scale", "layers.1.engram.embed.weight",
        "layers.1.engram.embed.scale",      "mtp.0.attn.wq_a.weight",       "vision.blocks.0.attn.wo.weight",
        "aligner.w1.weight",                "image_start",                  "layers.3.ffn.gate.bias_vl",
    };
    for (drop_keys) |k| try testing.expect(!keeps(k, .{}));
    for ([_][]const u8{ "vision.blocks.0.attn.wo.weight", "aligner.w1.weight", "image_start", "image_newline", "layers.3.ffn.gate.bias_vl" }) |k| {
        try testing.expect(isVisionKey(k) and keeps(k, .{ .vision = true }));
        try testing.expect(!keeps(k, .{ .dspark = true, .experts = true }));
    }
    try testing.expect(!isVisionKey("layers.3.ffn.gate.bias") and !isVisionKey("embed.weight") and !isVisionKey("mtp.0.ffn.gate.bias_vl"));
    try testing.expect(keeps("layers.3.ffn.experts.0.w1.weight", .{ .experts = true }));
    try testing.expect(!keeps("layers.1.engram.embed.weight", .{ .experts = true }));
}

test "dsv41 source: DSpark loads its stages and their experts when asked and never the vision bias" {
    const stage = [_][]const u8{
        "mtp.0.attn.wq_a.weight",         "mtp.0.ffn.experts.127.w2.scale", "mtp.0.main_proj.weight",
        "mtp.2.markov_head.head.weight",  "mtp.2.confidence_head.proj.weight", "mtp.1.hc_attn_fn",
    };
    for (stage) |k| {
        try testing.expect(!keeps(k, .{}));
        try testing.expect(!keeps(k, .{ .experts = true }));
        try testing.expect(keeps(k, .{ .dspark = true }));
    }
    try testing.expect(!keeps("mtp.0.ffn.gate.bias_vl", .{ .dspark = true }));
    try testing.expect(!keeps("layers.1.engram.embed.weight", .{ .dspark = true }));
}

test "dsv41 source: a pack whose main projection is a trellis bank ships DSpark too" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = "{\"weight_map\":{\"mtp.0.main_proj.trellis\":\"model-a.safetensors\"}}" });
    try testing.expect(shipsDspark(io, testing.allocator, root));
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = "{\"weight_map\":{\"mtp.0.attn.wq_a.trellis\":\"model-a.safetensors\"}}" });
    try testing.expect(!shipsDspark(io, testing.allocator, root));
}

/// A shard holding tensors of the given byte lengths (names -> bytes), as a safetensors file.
fn writeShard(dir: std.Io.Dir, name: []const u8, tensors: []const struct { []const u8, usize }) !void {
    var header: std.ArrayList(u8) = .empty;
    defer header.deinit(testing.allocator);
    var total: usize = 0;
    try header.append(testing.allocator, '{');
    for (tensors, 0..) |t, i| {
        if (i > 0) try header.append(testing.allocator, ',');
        const entry = try std.fmt.allocPrint(testing.allocator, "\"{s}\":{{\"dtype\":\"U8\",\"shape\":[{d}],\"data_offsets\":[{d},{d}]}}", .{ t[0], t[1], total, total + t[1] });
        defer testing.allocator.free(entry);
        try header.appendSlice(testing.allocator, entry);
        total += t[1];
    }
    try header.append(testing.allocator, '}');
    const file = try testing.allocator.alloc(u8, 8 + header.items.len + total);
    defer testing.allocator.free(file);
    std.mem.writeInt(u64, file[0..8], header.items.len, .little);
    @memcpy(file[8..][0..header.items.len], header.items);
    @memset(file[8 + header.items.len ..], 0);
    try dir.writeFile(testing.io, .{ .sub_path = name, .data = file });
}

test "dsv41 source: the tower bytes are the vision section, the trunk bytes exclude them (the ssd budget's vision term)" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try writeShard(tmp.dir, "model-globals.safetensors", &.{
        .{ "embed.weight", 1000 },        .{ "layers.3.ffn.gate.bias", 40 },    .{ "layers.3.ffn.gate.bias_vl", 40 },
        .{ "vision.blocks.0.attn.wo.weight", 300 }, .{ "aligner.w1.weight", 500 }, .{ "image_start", 20 },
        .{ "mtp.0.attn.wq_a.weight", 7000 }, .{ "mtp.0.ffn.gate.bias_vl", 40 },
    });
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = path_buf[0..try tmp.dir.realPath(testing.io, &path_buf)];
    try testing.expectEqual(@as(u64, 40 + 300 + 500 + 20), try visionBytes(testing.io, testing.allocator, root, false, false));
    try testing.expectEqual(@as(u64, 1040), try residentBytes(testing.io, testing.allocator, root, false));
    try testing.expectEqual(@as(u64, 7000), try dsparkBytes(testing.io, testing.allocator, root, false));
    var tower = try loadTower(testing.io, testing.allocator, root);
    defer tower.deinit();
    try testing.expectEqual(@as(usize, 3), tower.count());
    try testing.expect(tower.get("image_start") != null and tower.get("layers.3.ffn.gate.bias_vl") == null);
    var all = try loadResident(testing.io, testing.allocator, root, .{ .vision = true });
    defer all.deinit();
    try testing.expect(all.get("layers.3.ffn.gate.bias_vl") != null and all.get("mtp.0.ffn.gate.bias_vl") == null and all.get("mtp.0.attn.wq_a.weight") == null);
    var text = try loadResident(testing.io, testing.allocator, root, .{});
    defer text.deinit();
    try testing.expect(text.get("vision.blocks.0.attn.wo.weight") == null and text.get("layers.3.ffn.gate.bias") != null);
}

test "dsv41 source: the tower's bill counts the matrices the load requantizes as their affine 8-bit codes" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const header =
        \\{"vision.blocks.0.attn.wqkv.weight":{"dtype":"BF16","shape":[384,256],"data_offsets":[0,196608]},
        \\"vision.blocks.0.attn.wqkv.bias":{"dtype":"BF16","shape":[384],"data_offsets":[196608,197376]},
        \\"aligner.w2.weight":{"dtype":"F32","shape":[128,128],"data_offsets":[197376,262912]},
        \\"vision.patch_embed.proj.weight":{"dtype":"BF16","shape":[256,588],"data_offsets":[262912,563968]}}
    ;
    var file: [8 + header.len + 563968]u8 = @splat(0);
    std.mem.writeInt(u64, file[0..8], header.len, .little);
    @memcpy(file[8..][0..header.len], header);
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "model-a.safetensors", .data = &file });
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = path_buf[0..try tmp.dir.realPath(testing.io, &path_buf)];
    // Only the bf16 wqkv matrix of whole groups is requantized; its bias, an f32 matrix and the 588-wide patch embedding stay as stored.
    const expect = vision.quantizedBytes(384, 256) + 768 + 65536 + 301056;
    try testing.expectEqual(expect, try visionBytes(testing.io, testing.allocator, root, false, false));
}

test "dsv41 source: --vision-bf16 bills the tower's matrices as stored" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const header =
        \\{"vision.blocks.0.attn.wqkv.weight":{"dtype":"BF16","shape":[384,256],"data_offsets":[0,196608]}}
    ;
    var file: [8 + header.len + 196608]u8 = @splat(0);
    std.mem.writeInt(u64, file[0..8], header.len, .little);
    @memcpy(file[8..][0..header.len], header);
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "model-a.safetensors", .data = &file });
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = path_buf[0..try tmp.dir.realPath(testing.io, &path_buf)];
    try testing.expectEqual(vision.quantizedBytes(384, 256), try visionBytes(testing.io, testing.allocator, root, false, false));
    try testing.expectEqual(@as(u64, 196608), try visionBytes(testing.io, testing.allocator, root, true, false));
}

test "dsv41 source: a tensor from 1 MiB is billed page-rounded, a DSpark stage's trellis tensors as one region each" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const mib: usize = 1 << 20;
    try writeShard(tmp.dir, "model-a.safetensors", &.{
        .{ "embed.weight", mib + 100 },
        .{ "norm.weight", 4000 },
        .{ "layers.3.ffn.gate.weight", 600_000 },
        .{ "layers.3.attn.wq_a.scale", 2 * mib + 1 },
        .{ "mtp.0.mlp.switch_mlp.gate_proj.g0.trellis", 3 * mib },
        .{ "mtp.0.mlp.switch_mlp.gate_proj.g1.trellis", 100 },
        .{ "mtp.0.mlp.switch_mlp.gate_proj.g0.suh", 50 },
        .{ "mtp.0.mlp.switch_mlp.gate_proj.g1.suh", 50 },
    });
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = path_buf[0..try tmp.dir.realPath(testing.io, &path_buf)];
    // The scale grid is repeated 32x into a region of its own; the gate is held as stored.
    const trunk = expert_io.pageRoundUp(mib + 100) + 4000 + 600_000 + expert_io.pageRoundUp((2 * mib + 1) * 32);
    try testing.expectEqual(trunk, try residentBytes(testing.io, testing.allocator, root, false));
    // The two groups' trellis bytes are one region, their scales another.
    try testing.expectEqual(expert_io.pageRoundUp(3 * mib + 100) + expert_io.pageRoundUp(100), try dsparkBytes(testing.io, testing.allocator, root, false));
}

test "dsv41 source: a DSpark stage's mxfp4 bank (one projection's codes or scales over every expert) is billed as the one region it is built in" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try writeShard(tmp.dir, "model-a.safetensors", &.{
        .{ "mtp.0.ffn.experts.0.w1.weight", 600_000 },
        .{ "mtp.0.ffn.experts.1.w1.weight", 600_000 },
        .{ "mtp.0.ffn.experts.0.w1.scale", 1000 },
        .{ "mtp.0.ffn.experts.1.w1.scale", 1000 },
        .{ "mtp.0.ffn.experts.0.w2.weight", 600_000 },
        .{ "mtp.1.ffn.experts.0.w1.weight", 600_000 },
    });
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = path_buf[0..try tmp.dir.realPath(testing.io, &path_buf)];
    // From 1 MiB a bank is an owned region; under it, MLX's stack of the stored bytes.
    const want = expert_io.pageRoundUp(1_200_000) + 2000 + 600_000 + 600_000;
    try testing.expectEqual(want, try dsparkBytes(testing.io, testing.allocator, root, false));
}

test "dsv41 source: an affine embedding is loaded and billed with the trunk" {
    const mib: usize = 1 << 20;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try writeShard(tmp.dir, "model-a.safetensors", &.{
        .{ "embed.weight", 2 * mib },
        .{ "embed.scales", 1000 },
        .{ "embed.biases", 1000 },
        .{ "norm.weight", 4000 },
    });
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = path_buf[0..try tmp.dir.realPath(testing.io, &path_buf)];
    try testing.expectEqual(expert_io.pageRoundUp(2 * mib) + 1000 + 1000 + 4000, try residentBytes(testing.io, testing.allocator, root, false));
    var w = try loadResident(testing.io, testing.allocator, root, .{});
    defer w.deinit();
    for ([_][]const u8{ "embed.weight", "embed.scales", "embed.biases", "norm.weight" }) |k| try testing.expect(w.get(k) != null);
}

test "dsv41 source: a router weight is billed at its stored size, in the trunk and in a DSpark stage" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const gate = 3 * (1 << 20) + 100;
    try writeShard(tmp.dir, "model-a.safetensors", &.{
        .{ "layers.3.ffn.gate.weight", gate },
        .{ "mtp.0.ffn.gate.weight", gate },
    });
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = path_buf[0..try tmp.dir.realPath(testing.io, &path_buf)];
    try testing.expectEqual(expert_io.pageRoundUp(gate), try residentBytes(testing.io, testing.allocator, root, false));
    try testing.expectEqual(expert_io.pageRoundUp(gate), try dsparkBytes(testing.io, testing.allocator, root, false));
}

test "dsv41 source: a repack's zero pad tensors are never kept, loaded or billed" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try writeShard(tmp.dir, "model-00001-of-00002.safetensors", &.{
        .{ "embed.weight", 1000 }, .{ "__pad__.model-00001-of-00002.0", 9000 }, .{ "mtp.0.attn.wq_a.weight", 7000 },
    });
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = path_buf[0..try tmp.dir.realPath(testing.io, &path_buf)];
    for ([_]Parts{ .{}, .{ .dspark = true }, .{ .experts = true }, .{ .vision = true } }) |p| try testing.expect(!keeps("__pad__.model-00001-of-00002.0", p));
    try testing.expectEqual(@as(u64, 1000), try residentBytes(testing.io, testing.allocator, root, false));
    try testing.expectEqual(@as(u64, 7000), try dsparkBytes(testing.io, testing.allocator, root, false));
    var all = try loadResident(testing.io, testing.allocator, root, .{ .dspark = true, .vision = true });
    defer all.deinit();
    try testing.expectEqual(@as(usize, 2), all.count());
}

test "dsv41 source: Cooler load keeps transient vision/engram/rebuilt tensors out of resident WeightArena slabs so drop unmaps 100%" {
    try mlx.requireGpu();
    const was_enabled = mlx.engine.enabled;
    const was_own = mlx.engine.own_weights;
    mlx.engine.enabled = true;
    mlx.engine.own_weights = true;
    defer {
        mlx.engine.own_weights = was_own;
        @import("../test_support.zig").restoreEngine(was_enabled);
    }
    mlx.engine.close();

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    // Mix of permanent trunk tensors (packed in 1 WeightArena slab) + transient tensors
    // (requantized bf16 vision matrix, DSpark expert bank, engram q/k, widened head.weight).
    const header =
        \\{"embed.weight":{"dtype":"BF16","shape":[64,64],"data_offsets":[0,8192]},
        \\"norm.weight":{"dtype":"BF16","shape":[64],"data_offsets":[8192,8320]},
        \\"head.weight":{"dtype":"BF16","shape":[64,64],"data_offsets":[8320,16512]},
        \\"layers.1.engram.q_weight":{"dtype":"BF16","shape":[32,32],"data_offsets":[16512,18560]},
        \\"layers.1.engram.k_weight":{"dtype":"BF16","shape":[32,32],"data_offsets":[18560,20608]},
        \\"mtp.0.ffn.experts.0.w1.weight":{"dtype":"U8","shape":[128,128],"data_offsets":[20608,36992]},
        \\"vision.blocks.0.attn.wqkv.weight":{"dtype":"BF16","shape":[384,256],"data_offsets":[36992,233600]}}
    ;
    var file: [8 + header.len + 233600]u8 = @splat(0);
    std.mem.writeInt(u64, file[0..8], header.len, .little);
    @memcpy(file[8..][0..header.len], header);
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "model-a.safetensors", .data = &file });
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = path_buf[0..try tmp.dir.realPath(testing.io, &path_buf)];

    const owned0 = model.owned_bytes.load(.monotonic);
    const regions0 = model_weights.ownedRegionCount();
    var w = try loadResident(testing.io, testing.allocator, root, .{ .dspark = true, .vision = true });
    defer {
        w.deinit();
        mlx.engine.close();
    }

    // Drop every transient tensor; permanent trunk tensors stay alive in 1 slab with zero transient bytes pinned.
    drop(&w, "head.weight");
    drop(&w, "layers.1.engram.q_weight");
    drop(&w, "layers.1.engram.k_weight");
    drop(&w, "mtp.0.ffn.experts.0.w1.weight");
    drop(&w, "vision.blocks.0.attn.wqkv.weight");
    mlx.engine.close();

    const permanent_slab = model_weights.WeightArena.plannedMappedBytes(&.{ 8192, 128 });
    try testing.expectEqual(regions0 + 1, model_weights.ownedRegionCount());
    try testing.expectEqual(owned0 + permanent_slab, model.owned_bytes.load(.monotonic));

    // Cooler trunk bill = permanent slab + widened head.weight (page-rounded) + engram.qk (f32 in pool).
    const want_trunk = permanent_slab + expert_io.pageRoundUp(8192 * 2) + 2048 * 2;
    try testing.expectEqual(want_trunk, try residentBytes(testing.io, testing.allocator, root, true));
}
