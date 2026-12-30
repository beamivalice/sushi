//! deepseek_v41 weights from the release's own shards: the resident trunk is read by name, filtered
//! at the safetensors header so a tensor the engine does not hold is never read. Routed experts,
//! and the Engram tables are not part of it; the DSpark stages (`mtp.*`, experts included) and the vision tower
//! (with the trunk's image routing biases) load only when asked for.
const std = @import("std");
const mlx = @import("../tensor.zig");
const model = @import("../model.zig");
const model_weights = @import("../model_weights.zig");
const expert_io = @import("../expert_io_types.zig");
const cfg_mod = @import("dsv41_config.zig");
const exl3 = @import("sushi_trellis");
const weights_where = @import("../weights_where.zig");
const catalog_mod = @import("../checkpoint_catalog.zig");
const CheckpointCatalog = catalog_mod.CheckpointCatalog;
const safetensors = @import("../safetensors.zig");
const slice_plan = @import("../tp/slice_plan.zig");
const dsv41_tp_rules = @import("dsv41_tp_rules.zig");

pub const Parts = struct {
    /// Routed experts as stacked-at-load banks (a checkpoint small enough to hold them); streamed ones are not read here.
    experts: bool = false,
    /// The DSpark drafter's stages with their own routed experts, always resident.
    dspark: bool = false,
    /// The vision tower, the aligner, and the span delimiters (`vision.*`, `aligner.*`, `image_*`).
    vision_tower: bool = false,
    /// Each backbone layer's image routing bias (`layers.*.ffn.gate.bias_vl`, ~60 KB total; resident on all TP ranks whenever vision is enabled).
    vision_bias: bool = false,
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

/// A tensor only an image request reads (either detachable tower weights or resident trunk router `bias_vl`).
pub fn isVisionKey(key: []const u8) bool {
    return switch (roleOf(key)) {
        .vision_tower, .vision_bias => true,
        else => false,
    };
}

/// True for detachable vision tower tensors (`vision.*`, `aligner.*`, `image_*`).
pub fn isVisionTowerKey(key: []const u8) bool {
    return roleOf(key) == .vision_tower;
}

/// True for per-layer backbone image routing biases (`layers.*.ffn.gate.bias_vl`).
pub fn isVisionBiasKey(key: []const u8) bool {
    return roleOf(key) == .vision_bias;
}

/// Zero-I/O check against an open `CheckpointCatalog` for whether the pack ships vision tower weights.
pub fn hasVisionWeightsFromCatalog(catalog: *const CheckpointCatalog) bool {
    return catalog.hasWeight("vision.patch_embed.proj.weight");
}

/// Zero-I/O peak dynamic attach footprint `B_attach` computed purely from `catalog`:
/// - `keep_bf16 == true`: unpinned slab-packed + page-rounded BF16 `.vision_tower` weights (~970 MB on release).
/// - `keep_bf16 == false`: held affine-8 g128 + unquantized `.vision_tower` weights plus the peak
///   64 MiB-batched transient BF16 load (`aligner.w1.weight`, `aligner.w2.weight` first, mirroring `dsv41_vision.zig`; ~595 MB peak on release).
/// Returns `null` when the pack does not ship vision tower weights.
pub fn visionAttachBytesFromCatalog(catalog: *const CheckpointCatalog, keep_bf16: bool) ?u64 {
    if (!hasVisionWeightsFromCatalog(catalog)) return null;
    const suballoc_align: u64 = model_weights.WeightArena.suballoc_align;
    const max_slab: u64 = model_weights.WeightArena.max_slab_bytes;
    const large_thresh: u64 = model_weights.WeightArena.large_threshold;
    const max_batch_bf16: u64 = 64 << 20;

    var slab_cur: u64 = 0;
    var held_total: u64 = 0;
    var max_transient_bf16: u64 = 0;
    var batch_raw: u64 = 0;
    var batch_paged: u64 = 0;
    var batch_nonempty = false;
    var found_any = false;

    const addTransient = struct {
        fn f(nbytes: u64, raw: *u64, paged: *u64, nonempty: *bool, peak: *u64) void {
            if (nonempty.* and raw.* +| nbytes > max_batch_bf16) {
                peak.* = @max(peak.*, paged.*);
                raw.* = 0;
                paged.* = 0;
                nonempty.* = false;
            }
            raw.* +|= nbytes;
            paged.* +|= expert_io.pageRoundUp(nbytes);
            nonempty.* = true;
        }
    }.f;

    if (!keep_bf16) {
        inline for ([_][]const u8{ "aligner.w1.weight", "aligner.w2.weight" }) |first_name| {
            if (catalog.get(first_name)) |entry| {
                if (roleOf(entry.name) == .vision_tower and requantizedShapeEntry(entry) != null) {
                    addTransient(entry.nbytes, &batch_raw, &batch_paged, &batch_nonempty, &max_transient_bf16);
                }
            }
        }
    }

    for (catalog.shards, 0..) |_, si| {
        for (catalog.shardTensors(@intCast(si))) |*entry| {
            if (catalog.get(entry.name) != entry) continue;
            if (roleOf(entry.name) != .vision_tower) continue;
            found_any = true;
            if (!keep_bf16) {
                if (requantizedShapeEntry(entry)) |shape| {
                    held_total +|= cfg_mod.visionQuantizedHeldBytes(shape[0], shape[1]);
                    if (!std.mem.eql(u8, entry.name, "aligner.w1.weight") and
                        !std.mem.eql(u8, entry.name, "aligner.w2.weight"))
                    {
                        addTransient(entry.nbytes, &batch_raw, &batch_paged, &batch_nonempty, &max_transient_bf16);
                    }
                    continue;
                }
            }
            const stored = entry.nbytes;
            if (stored > 0 and stored < large_thresh) {
                const aligned = std.mem.alignForward(u64, stored, suballoc_align);
                if (slab_cur > 0 and (slab_cur > max_slab or aligned > max_slab - slab_cur)) {
                    held_total +|= expert_io.pageRoundUp(slab_cur);
                    slab_cur = 0;
                }
                slab_cur +|= aligned;
            } else if (stored > 0) {
                held_total +|= expert_io.pageRoundUp(stored);
            }
        }
    }
    if (!found_any) return null;
    if (batch_nonempty) max_transient_bf16 = @max(max_transient_bf16, batch_paged);
    if (slab_cur > 0) held_total +|= expert_io.pageRoundUp(slab_cur);
    return held_total +| max_transient_bf16;
}

/// Does the resident load keep `key`?
pub fn keeps(key: []const u8, parts: Parts) bool {
    return switch (roleOf(key)) {
        .trunk => true,
        .routed_expert => parts.experts,
        .dspark => parts.dspark,
        .vision_tower => parts.vision_tower,
        .vision_bias => parts.vision_bias,
        .engram_table, .pad, .dspark_vision_bias => false,
    };
}

/// Collects NUL-terminated layer prefixes that ship `.attn.compressor.wgate.weight` (pooling compressor).
fn collectPooledPrefixes(allocator: std.mem.Allocator, catalog: *const CheckpointCatalog, pooled: *std.ArrayList(u8)) !usize {
    var matched_shards: usize = 0;
    for (catalog.shards, 0..) |shard, si| {
        if (!catalog.uses_index and (!std.mem.startsWith(u8, shard.name, "model") or !std.mem.endsWith(u8, shard.name, ".safetensors")))
            continue;
        matched_shards += 1;
        for (catalog.shardTensors(@intCast(si))) |*entry| {
            if (catalog.get(entry.name) != entry) continue;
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
    const s = (try dsv41_tp_rules.sliceFor(p, key)) orelse return null;
    try dsv41_tp_rules.validateGrain(key, shape, s.axis, s.grains);
    return .{ .axis = s.axis, .lo = s.lo, .hi = s.hi, .grains = s.grains };
}

/// The pack's routed trellis tensors against the `order` its config names, before any weight loads: each is stored
/// under that order's name, has that order's grid for a `hidden` x `inter` expert, and lies in a shard that stamps it.
pub const validateTileOrder = @import("../pack_index.zig").validateTileOrder;

/// Bytes the resident load holds once built: the stored tensors, the head widened to f32, and each
/// fp8 weight's 32x32 scale grid spread over its rows, packed into Cooler `WeightArena` slabs where applicable.
pub fn residentBytes(io: std.Io, allocator: std.mem.Allocator, dir_path: []const u8) !u64 {
    return sumBytes(io, allocator, dir_path, .trunk, false);
}

/// Bytes the vision tower adds once loaded: its block and aligner matrices as the affine 8-bit codes they are
/// requantized to (`dsv41_vision.Dsv41Vision.init`), the rest as stored, bf16.
/// `keep_bf16` (`--vision-bf16`) bills every matrix as stored.
pub fn visionBytes(io: std.Io, allocator: std.mem.Allocator, dir_path: []const u8, keep_bf16: bool) !u64 {
    return sumBytes(io, allocator, dir_path, .vision, keep_bf16);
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
pub fn dsparkBytes(io: std.Io, allocator: std.mem.Allocator, dir_path: []const u8) !u64 {
    return sumBytes(io, allocator, dir_path, .stages, false);
}

const Section = enum { trunk, stages, vision };

/// Computes `(trunk, mtp, vision)` resident bytes purely in memory from `catalog` (zero syscalls).
/// `.vision_tower` bills into `vision`; `.vision_bias` bills into `trunk` when `want_vision` is true.
pub fn streamedSplitFromCatalog(allocator: std.mem.Allocator, catalog: *const CheckpointCatalog, want_stages: bool, want_vision: bool, keep_bf16: bool) !model_weights.ResidentSplit {
    return streamedSplitFromCatalogWithParts(allocator, catalog, want_stages, want_vision, want_vision, keep_bf16, null);
}

pub fn streamedSplitFromCatalogWithPlan(allocator: std.mem.Allocator, catalog: *const CheckpointCatalog, want_stages: bool, want_vision: bool, keep_bf16: bool, tp_plan: ?slice_plan.SlicePlan) !model_weights.ResidentSplit {
    return streamedSplitFromCatalogWithParts(allocator, catalog, want_stages, want_vision, want_vision, keep_bf16, tp_plan);
}

/// Computes `(trunk, mtp, vision)` resident bytes from `catalog` with independent control over
/// detachable `want_vision_tower` (`vision.*`, `aligner.*`, `image_*`, billed in `split.vision`)
/// and permanently resident `want_vision_bias` (`layers.*.ffn.gate.bias_vl`, billed in `split.trunk`).
pub fn streamedSplitFromCatalogWithParts(
    allocator: std.mem.Allocator,
    catalog: *const CheckpointCatalog,
    want_stages: bool,
    want_vision_tower: bool,
    want_vision_bias: bool,
    keep_bf16: bool,
    tp_plan: ?slice_plan.SlicePlan,
) !model_weights.ResidentSplit {
    const floor = model_weights.importFloor(true);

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
    for (catalog.shards, 0..) |_, si| {
        for (catalog.shardTensors(@intCast(si))) |*entry| {
            if (catalog.get(entry.name) != entry) continue;
            const key = entry.name;
            const role = roleOf(key);
            const mine: Section = switch (role) {
                .trunk => .trunk,
                .vision_bias => if (want_vision_bias) .trunk else continue,
                .dspark => .stages,
                .vision_tower => .vision,
                .routed_expert, .engram_table, .pad, .dspark_vision_bias => continue,
            };
            if (mine == .stages and !want_stages) continue;
            if (mine == .vision and !want_vision_tower) continue;
            const si_idx: usize = @backingInt(mine);
            var stored: u64 = entry.nbytes;
            if (tp_plan) |pl| if (try dsv41_tp_rules.sliceFor(pl, key)) |sl| {
                try dsv41_tp_rules.validateGrain(key, entry.shapeSlice(), sl.axis, sl.grains);
                stored = stored / sl.grains * (sl.hi - sl.lo);
            };
            const bytes = stored *| f32FromEntry(entry, pooled.items);
            if (mine == .vision and !keep_bf16) if (requantizedShapeEntry(entry)) |shape| {
                totals[si_idx] +|= cfg_mod.visionQuantizedHeldBytes(shape[0], shape[1]);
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
            if (mine == .trunk) {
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
            totals[si_idx] +|= builtBytes(key, bytes, floor);
        }
    }
    if (trunk_slab_entries.items.len > 0) {
        std.mem.sortUnstable(SlabEntry, trunk_slab_entries.items, {}, struct {
            fn lt(_: void, a: SlabEntry, b: SlabEntry) bool {
                if (a.shard_idx != b.shard_idx) return a.shard_idx < b.shard_idx;
                if (a.file_offset != b.file_offset) return a.file_offset < b.file_offset;
                return a.nbytes < b.nbytes;
            }
        }.lt);
        var sizes = try allocator.alloc(u64, trunk_slab_entries.items.len);
        defer allocator.free(sizes);
        for (trunk_slab_entries.items, 0..) |e, i| sizes[i] = e.nbytes;
        totals[@backingInt(Section.trunk)] +|= model_weights.WeightArena.plannedMappedBytes(sizes);
    }
    for (0..3) |si_idx| {
        for (ragged[si_idx]) |b| totals[si_idx] +|= if (b > 0) expert_io.pageRoundUp(b) else 0;
        for (banks[si_idx]) |b| totals[si_idx] +|= if (b < floor) b else expert_io.pageRoundUp(b);
    }
    return .{
        .trunk = totals[@backingInt(Section.trunk)],
        .mtp = totals[@backingInt(Section.stages)],
        .vision = totals[@backingInt(Section.vision)],
    };
}

/// Computes `(trunk, mtp, vision)` resident bytes in a single pass over all shard headers (reusing active catalog when present).
pub fn streamedSplit(io: std.Io, allocator: std.mem.Allocator, dir_path: []const u8, want_stages: bool, want_vision: bool, keep_bf16: bool) !model_weights.ResidentSplit {
    return streamedSplitWithPlan(io, allocator, dir_path, want_stages, want_vision, keep_bf16, null);
}

pub fn streamedSplitWithPlan(io: std.Io, allocator: std.mem.Allocator, dir_path: []const u8, want_stages: bool, want_vision: bool, keep_bf16: bool, tp_plan: ?slice_plan.SlicePlan) !model_weights.ResidentSplit {
    return streamedSplitWithParts(io, allocator, dir_path, want_stages, want_vision, want_vision, keep_bf16, tp_plan);
}

pub fn streamedSplitWithParts(
    io: std.Io,
    allocator: std.mem.Allocator,
    dir_path: []const u8,
    want_stages: bool,
    want_vision_tower: bool,
    want_vision_bias: bool,
    keep_bf16: bool,
    tp_plan: ?slice_plan.SlicePlan,
) !model_weights.ResidentSplit {
    if (CheckpointCatalog.currentFor(dir_path)) |cat| {
        return streamedSplitFromCatalogWithParts(allocator, cat, want_stages, want_vision_tower, want_vision_bias, keep_bf16, tp_plan);
    }
    var cat = try CheckpointCatalog.open(allocator, io, dir_path);
    defer cat.deinit();
    return streamedSplitFromCatalogWithParts(allocator, &cat, want_stages, want_vision_tower, want_vision_bias, keep_bf16, tp_plan);
}

/// `keeps`' bytes as built, over the trunk, only the DSpark stages, or only the vision tower.
fn sumBytes(io: std.Io, allocator: std.mem.Allocator, dir_path: []const u8, section: Section, keep_bf16: bool) !u64 {
    const split = try streamedSplitWithParts(io, allocator, dir_path, section == .stages, section == .vision, false, keep_bf16, null);
    return switch (section) {
        .trunk => split.trunk,
        .stages => split.mtp,
        .vision => split.vision,
    };
}

/// On-demand unpinned `.vision_tower` shard reader for dynamic vision attach:
/// opens ONLY the 1–2 shards containing `Role.vision_tower` keys with `F_NOCACHE=1`
/// (avoiding full-checkpoint index/header scans and UBC page-cache bloat) and loads
/// requested tensors into unpinned `WeightArena` slabs (`allocateRegionsUnpinned`) or
/// dedicated unpinned regions (`ownedRegionUnpinned`) with zero `mlock(2)` calls.
pub const VisionTowerShards = struct {
    pub const Entry = struct {
        name: []const u8,
        fd_idx: u32,
        file_offset: u64,
        nbytes: u64,
        wire_dtype: safetensors.WireDtype,
        dtype: mlx.mlx_dtype,
        shape: [catalog_mod.MAX_DIMS]u64 = @splat(0),
        ndim: u8 = 0,

        pub fn shapeCInt(self: *const Entry, out: *[catalog_mod.MAX_DIMS]c_int) []const c_int {
            for (0..self.ndim) |i| out[i] = @intCast(self.shape[i]);
            return out[0..self.ndim];
        }

        pub fn isRequantized(self: *const Entry) bool {
            if (self.ndim != 2) return false;
            const dims = [2]u64{ self.shape[0], self.shape[1] };
            return cfg_mod.visionQuantizesAtLoad(self.name, self.wire_dtype == .bf16, &dims);
        }
    };

    allocator: std.mem.Allocator,
    arena: std.heap.ArenaAllocator,
    fds: std.ArrayList(std.c.fd_t) = .empty,
    entries: std.ArrayList(Entry) = .empty,
    by_name: std.StringHashMapUnmanaged(u32) = .empty,

    pub fn open(io: std.Io, allocator: std.mem.Allocator, dir_path: []const u8) !VisionTowerShards {
        var self: VisionTowerShards = .{
            .allocator = allocator,
            .arena = std.heap.ArenaAllocator.init(allocator),
        };
        errdefer self.deinit();

        if (CheckpointCatalog.currentFor(dir_path)) |cat| {
            try self.populateFromCatalog(cat);
        } else {
            const opened_indexed = try self.tryPopulateFromIndex(io, dir_path);
            if (!opened_indexed) {
                var cat = try CheckpointCatalog.open(allocator, io, dir_path);
                defer cat.deinit();
                try self.populateFromCatalog(&cat);
            }
        }
        if (self.by_name.get("vision.patch_embed.proj.weight") == null) return error.MissingVisionWeights;
        return self;
    }

    pub fn deinit(self: *VisionTowerShards) void {
        for (self.fds.items) |fd| _ = std.c.close(fd);
        self.fds.deinit(self.allocator);
        self.entries.deinit(self.allocator);
        self.by_name.deinit(self.allocator);
        self.arena.deinit();
    }

    pub fn get(self: *const VisionTowerShards, name: []const u8) ?*const Entry {
        const idx = self.by_name.get(name) orelse return null;
        return &self.entries.items[idx];
    }

    fn populateFromCatalog(self: *VisionTowerShards, catalog: *const CheckpointCatalog) !void {
        const aa = self.arena.allocator();
        for (catalog.shards, 0..) |shard, si| {
            var fd_idx: ?u32 = null;
            for (catalog.shardTensors(@intCast(si))) |*entry| {
                if (catalog.get(entry.name) != entry) continue;
                if (roleOf(entry.name) != .vision_tower) continue;
                if (fd_idx == null) {
                    const path = try std.fmt.allocPrintSentinel(self.allocator, "{s}/{s}", .{ catalog.dir_path, shard.name }, 0);
                    defer self.allocator.free(path);
                    const fd = try expert_io.openHinted(path, .{ .nocache = true, .readahead_off = false });
                    errdefer _ = std.c.close(fd);
                    const idx: u32 = @intCast(self.fds.items.len);
                    try self.fds.append(self.allocator, fd);
                    fd_idx = idx;
                }
                const dup_name = try aa.dupe(u8, entry.name);
                const eidx: u32 = @intCast(self.entries.items.len);
                try self.entries.append(self.allocator, .{
                    .name = dup_name,
                    .fd_idx = fd_idx.?,
                    .file_offset = entry.file_offset,
                    .nbytes = entry.nbytes,
                    .wire_dtype = entry.wire_dtype,
                    .dtype = entry.dtype,
                    .shape = entry.shape,
                    .ndim = entry.ndim,
                });
                try self.by_name.put(self.allocator, dup_name, eidx);
            }
        }
    }

    fn tryPopulateFromIndex(self: *VisionTowerShards, io: std.Io, dir_path: []const u8) !bool {
        var dir = std.Io.Dir.openDirAbsolute(io, dir_path, .{}) catch return false;
        defer dir.close(io);
        const raw = dir.readFileAlloc(io, "model.safetensors.index.json", self.allocator, .limited(catalog_mod.MAX_INDEX_BYTES)) catch return false;
        defer self.allocator.free(raw);

        var parsed = std.json.parseFromSlice(std.json.Value, self.allocator, raw, .{}) catch return false;
        defer parsed.deinit();
        if (parsed.value != .object) return false;
        const wm_val = parsed.value.object.get("weight_map") orelse return false;
        if (wm_val != .object) return false;

        // Collect ONLY distinct shard filenames referenced by `Role.vision_tower` keys.
        const aa = self.arena.allocator();
        var shard_names: std.StringArrayHashMapUnmanaged(void) = .empty;
        defer shard_names.deinit(self.allocator);
        var vision_shard_of: std.StringHashMapUnmanaged([]const u8) = .empty;
        defer vision_shard_of.deinit(self.allocator);

        var it = wm_val.object.iterator();
        while (it.next()) |kv| {
            const key = kv.key_ptr.*;
            if (roleOf(key) != .vision_tower) continue;
            if (kv.value_ptr.* != .string) continue;
            const shard = kv.value_ptr.string;
            if (shard.len == 0 or std.mem.indexOf(u8, shard, "..") != null or shard[0] == '/') return error.InvalidShardName;
            try shard_names.put(self.allocator, shard, {});
            try vision_shard_of.put(self.allocator, key, shard);
        }
        if (shard_names.count() == 0) return true;

        var parse_arena = std.heap.ArenaAllocator.init(self.allocator);
        defer parse_arena.deinit();
        for (shard_names.keys()) |shard| {
            const fd_idx: u32 = blk: {
                const path = try std.fmt.allocPrintSentinel(self.allocator, "{s}/{s}", .{ dir_path, shard }, 0);
                defer self.allocator.free(path);
                const fd = try expert_io.openHinted(path, .{ .nocache = true, .readahead_off = false });
                errdefer _ = std.c.close(fd);
                const idx: u32 = @intCast(self.fds.items.len);
                try self.fds.append(self.allocator, fd);
                break :blk idx;
            };
            const fd = self.fds.items[fd_idx];

            _ = parse_arena.reset(.retain_capacity);
            const hdr = try safetensors.readHeaderFd(parse_arena.allocator(), fd);
            for (hdr.entries) |he| {
                const want_shard = vision_shard_of.get(he.key) orelse continue;
                if (!std.mem.eql(u8, want_shard, shard)) continue;
                if (he.shape.len > catalog_mod.MAX_DIMS) return error.InvalidSafetensorsTensor;
                const file_off = std.math.add(u64, hdr.data_start, he.offset) catch return error.InvalidSafetensorsTensor;
                var shape: [catalog_mod.MAX_DIMS]u64 = @splat(0);
                for (he.shape, 0..) |d, di| shape[di] = @intCast(d);
                const dup_name = try aa.dupe(u8, he.key);
                const eidx: u32 = @intCast(self.entries.items.len);
                try self.entries.append(self.allocator, .{
                    .name = dup_name,
                    .fd_idx = fd_idx,
                    .file_offset = file_off,
                    .nbytes = he.nbytes,
                    .wire_dtype = he.wire_dtype,
                    .dtype = he.dtype,
                    .shape = shape,
                    .ndim = @intCast(he.shape.len),
                });
                try self.by_name.put(self.allocator, dup_name, eidx);
            }
        }
        return true;
    }

    /// Loads `selected` entries into unpinned `WeightArena` slabs (`pack_in_arena == true`, zero `mlock(2)`)
    /// or dedicated unpinned regions (`pack_in_arena == false`, for transient BF16 matrices freed immediately
    /// after requantization).
    pub fn loadEntriesUnpinned(self: *const VisionTowerShards, selected: []const *const Entry, pack_in_arena: bool) !model_weights.Weights {
        var weights = model_weights.Weights.init(self.allocator);
        errdefer weights.deinit();
        if (selected.len == 0) return weights;

        const Pending = struct {
            entry: *const Entry,
            slot: ?model_weights.WeightArena.Slot = null,
            region: ?*model_weights.MappedRegion = null,
            host: ?[]u8 = null,
        };
        var pending = try self.allocator.alloc(Pending, selected.len);
        defer {
            for (pending) |*p| {
                if (p.region) |r| model_weights.destroyRegion(r);
                if (p.host) |h| self.allocator.free(h);
            }
            self.allocator.free(pending);
        }
        for (selected, 0..) |e, i| pending[i] = .{ .entry = e };

        // Sort strictly sequentially per shard FD.
        std.mem.sortUnstable(Pending, pending, {}, struct {
            fn lt(_: void, a: Pending, b: Pending) bool {
                if (a.entry.fd_idx != b.entry.fd_idx) return a.entry.fd_idx < b.entry.fd_idx;
                if (a.entry.file_offset != b.entry.file_offset) return a.entry.file_offset < b.entry.file_offset;
                return std.mem.lessThan(u8, a.entry.name, b.entry.name);
            }
        }.lt);

        // Dynamic attach runs after model load (when `mlx.engine.ownWeights()` is false and D97 has closed
        // Cooler's buffer pool with `.refuse`): always pack all non-empty tensors into unpinned `WeightArena`
        // slabs (or dedicated unpinned regions) so zero tensors fall through to pool-allocated `wrapSmallHostBytes`.
        const own = true;
        const floor = model_weights.importFloor(own);
        var arena = model_weights.WeightArena.init(self.allocator);
        defer arena.deinit();

        for (pending) |*p| {
            const nbytes: usize = @intCast(p.entry.nbytes);
            if (nbytes == 0 or nbytes < floor) {
                p.host = try self.allocator.alloc(u8, @max(nbytes, 1));
            } else if (own and pack_in_arena and model_weights.WeightArena.packsSize(nbytes)) {
                p.slot = try arena.reserve(nbytes);
            } else {
                p.region = try model_weights.ownedRegionUnpinned(nbytes);
            }
        }
        try arena.allocateRegionsUnpinned();

        var reads: std.ArrayList(expert_io.ReadOp) = .empty;
        defer reads.deinit(self.allocator);
        try reads.ensureTotalCapacity(self.allocator, pending.len);
        for (pending) |*p| {
            const nbytes: usize = @intCast(p.entry.nbytes);
            if (nbytes == 0) continue;
            const dst: []u8 = if (p.slot) |slot|
                arena.sliceBytes(slot, nbytes)
            else if (p.region) |region|
                region.ptr[0..nbytes]
            else
                p.host.?[0..nbytes];
            try reads.append(self.allocator, .{
                .fd = self.fds.items[p.entry.fd_idx],
                .offset = p.entry.file_offset,
                .dst = dst,
            });
        }

        var io_pool = expert_io.IoPool.init(self.allocator, expert_io.IoPool.default_workers);
        defer io_pool.deinit();
        try io_pool.readBatch(reads.items);

        try arena.commitToEngine();

        for (pending) |*p| {
            const nbytes: usize = @intCast(p.entry.nbytes);
            var shape_buf: [catalog_mod.MAX_DIMS]c_int = undefined;
            const shape = p.entry.shapeCInt(&shape_buf);
            const read = if (p.slot) |slot|
                try arena.wrapSlot(slot, nbytes, shape, p.entry.dtype)
            else if (p.region) |region| blk: {
                p.region = null;
                break :blk try model_weights.wrapFilledRegion(region, nbytes, shape, p.entry.dtype);
            } else blk: {
                const host = p.host.?;
                break :blk try model_weights.wrapSmallHostBytes(host, nbytes, shape, p.entry.dtype);
            };
            const value = read.array;
            var value_owned = true;
            defer if (value_owned) {
                _ = mlx.mlx_array_free(value);
            };
            const owned_key = try self.allocator.dupe(u8, p.entry.name);
            var key_owned = true;
            defer if (key_owned) self.allocator.free(owned_key);
            const gop = try weights.map.getOrPut(owned_key);
            if (gop.found_existing) return error.DuplicateTensor;
            gop.value_ptr.* = value;
            value_owned = false;
            key_owned = false;
        }
        return weights;
    }

    /// Loads all `.vision_tower` entries when `keep_bf16 == true`, or only non-requantized entries
    /// (patch_embed, norms, biases, delimiters) when `keep_bf16 == false`, into unpinned slabs.
    pub fn loadBaseUnpinned(self: *const VisionTowerShards, keep_bf16: bool) !model_weights.Weights {
        var selected: std.ArrayList(*const Entry) = .empty;
        defer selected.deinit(self.allocator);
        for (self.entries.items) |*e| {
            if (keep_bf16 or !e.isRequantized()) try selected.append(self.allocator, e);
        }
        return self.loadEntriesUnpinned(selected.items, true);
    }
};

/// The `[out, in]` of a catalog tensor entry the tower requantizes at load (`dsv41_vision.quantizesAtLoad`), else null.
fn requantizedShapeEntry(entry: *const catalog_mod.TensorEntry) ?[2]u64 {
    if (entry.ndim != 2) return null;
    const dims = [2]u64{ entry.shape[0], entry.shape[1] };
    return if (cfg_mod.visionQuantizesAtLoad(entry.name, entry.wire_dtype == .bf16, &dims)) dims else null;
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
pub const drop = @import("dsv41_scope.zig").dropWeight;

const testing = std.testing;

test "dsv41 source: the resident filter keeps the trunk and drops experts, Engram rows, stages and the tower" {
    const keep = [_][]const u8{
        "embed.weight",               "head.weight",                           "norm.weight",
        "layers.3.attn.wq_a.weight",  "layers.3.attn.wq_a.scale",              "layers.3.ffn.gate.weight",
        "layers.3.ffn.gate.bias",     "layers.3.ffn.shared_experts.w1.weight", "layers.1.hc_attn_fn",
        "layers.1.engram.wkv.weight", "layers.1.engram.q_weight",              "layers.2.attn.compressor.wkv.weight",
    };
    for (keep) |k| try testing.expect(keeps(k, .{}));
    for ([_][]const u8{ "layers.3.attn.wq_a.trellis", "head.svh", "embed.scales", "mtp.0.mlp.switch_mlp.up_proj.g1.suh" }) |k|
        try testing.expect(keeps(k, .{ .dspark = true }));
    try testing.expect(!keeps("model.layers.3.mlp.switch_mlp.gate_proj.g2.trellis", .{ .dspark = true }));
    const drop_keys = [_][]const u8{
        "layers.3.ffn.experts.0.w1.weight", "layers.3.ffn.experts.383.w2.scale", "layers.1.engram.embed.weight",
        "layers.1.engram.embed.scale",      "mtp.0.attn.wq_a.weight",            "vision.blocks.0.attn.wo.weight",
        "aligner.w1.weight",                "image_start",                       "layers.3.ffn.gate.bias_vl",
    };
    for (drop_keys) |k| try testing.expect(!keeps(k, .{}));
    for ([_][]const u8{ "vision.blocks.0.attn.wo.weight", "aligner.w1.weight", "image_start", "image_newline" }) |k| {
        try testing.expect(isVisionKey(k) and isVisionTowerKey(k) and !isVisionBiasKey(k));
        try testing.expect(keeps(k, .{ .vision_tower = true }));
        try testing.expect(!keeps(k, .{ .vision_bias = true, .dspark = true, .experts = true }));
    }
    try testing.expect(isVisionKey("layers.3.ffn.gate.bias_vl") and isVisionBiasKey("layers.3.ffn.gate.bias_vl") and !isVisionTowerKey("layers.3.ffn.gate.bias_vl"));
    try testing.expect(keeps("layers.3.ffn.gate.bias_vl", .{ .vision_bias = true }));
    try testing.expect(!keeps("layers.3.ffn.gate.bias_vl", .{ .vision_tower = true, .dspark = true, .experts = true }));
    try testing.expect(!isVisionKey("layers.3.ffn.gate.bias") and !isVisionKey("embed.weight") and !isVisionKey("mtp.0.ffn.gate.bias_vl"));
    try testing.expect(keeps("layers.3.ffn.experts.0.w1.weight", .{ .experts = true }));
    try testing.expect(!keeps("layers.1.engram.embed.weight", .{ .experts = true }));
}

test "dsv41 source: DSpark loads its stages and their experts when asked and never the vision bias" {
    const stage = [_][]const u8{
        "mtp.0.attn.wq_a.weight",        "mtp.0.ffn.experts.127.w2.scale",    "mtp.0.main_proj.weight",
        "mtp.2.markov_head.head.weight", "mtp.2.confidence_head.proj.weight", "mtp.1.hc_attn_fn",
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
        .{ "embed.weight", 1000 },                  .{ "layers.3.ffn.gate.bias", 40 }, .{ "layers.3.ffn.gate.bias_vl", 40 },
        .{ "vision.blocks.0.attn.wo.weight", 300 }, .{ "aligner.w1.weight", 500 },     .{ "image_start", 20 },
        .{ "mtp.0.attn.wq_a.weight", 7000 },        .{ "mtp.0.ffn.gate.bias_vl", 40 },
    });
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = path_buf[0..try tmp.dir.realPath(testing.io, &path_buf)];
    try testing.expectEqual(expert_io.pageRoundUp(300) + expert_io.pageRoundUp(500) + expert_io.pageRoundUp(20), try visionBytes(testing.io, testing.allocator, root, false));
    try testing.expectEqual(model_weights.WeightArena.plannedMappedBytes(&.{ 1000, 40 }), try residentBytes(testing.io, testing.allocator, root));
    try testing.expectEqual(expert_io.pageRoundUp(7000), try dsparkBytes(testing.io, testing.allocator, root));
    try testing.expectEqual(Role.vision_tower, roleOf("image_start"));
    try testing.expectEqual(Role.vision_bias, roleOf("layers.3.ffn.gate.bias_vl"));
    var all = try loadResident(testing.io, testing.allocator, root, .{ .vision_tower = true, .vision_bias = true });
    defer all.deinit();
    try testing.expect(all.get("layers.3.ffn.gate.bias_vl") != null and all.get("vision.blocks.0.attn.wo.weight") != null and all.get("mtp.0.ffn.gate.bias_vl") == null and all.get("mtp.0.attn.wq_a.weight") == null);
    var bias_only = try loadResident(testing.io, testing.allocator, root, .{ .vision_bias = true });
    defer bias_only.deinit();
    try testing.expect(bias_only.get("layers.3.ffn.gate.bias_vl") != null and bias_only.get("vision.blocks.0.attn.wo.weight") == null and bias_only.get("aligner.w1.weight") == null);
    var text = try loadResident(testing.io, testing.allocator, root, .{});
    defer text.deinit();
    try testing.expect(text.get("vision.blocks.0.attn.wo.weight") == null and text.get("layers.3.ffn.gate.bias_vl") == null and text.get("layers.3.ffn.gate.bias") != null);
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
    const expect = cfg_mod.visionQuantizedHeldBytes(384, 256) + expert_io.pageRoundUp(768) + expert_io.pageRoundUp(65536) + expert_io.pageRoundUp(301056);
    try testing.expectEqual(expect, try visionBytes(testing.io, testing.allocator, root, false));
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
    try testing.expectEqual(cfg_mod.visionQuantizedHeldBytes(384, 256), try visionBytes(testing.io, testing.allocator, root, false));
    try testing.expectEqual(expert_io.pageRoundUp(196608), try visionBytes(testing.io, testing.allocator, root, true));
}

test "dsv41 source: trunk packs small tensors in WeightArena slabs and page-rounds large ones, and a DSpark stage's trellis tensors bill as one region each" {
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
    // The scale grid is repeated 32x into a region of its own; small non-transient tensors pack in WeightArena slabs.
    const trunk = model_weights.WeightArena.plannedMappedBytes(&.{ mib + 100, 4000, 600_000 }) + expert_io.pageRoundUp((2 * mib + 1) * 32);
    try testing.expectEqual(trunk, try residentBytes(testing.io, testing.allocator, root));
    // The two groups' trellis bytes are one region, their scales another.
    try testing.expectEqual(expert_io.pageRoundUp(3 * mib + 100) + expert_io.pageRoundUp(100), try dsparkBytes(testing.io, testing.allocator, root));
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
    const want = expert_io.pageRoundUp(1_200_000) + expert_io.pageRoundUp(2000) + expert_io.pageRoundUp(600_000) + expert_io.pageRoundUp(600_000);
    try testing.expectEqual(want, try dsparkBytes(testing.io, testing.allocator, root));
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
    try testing.expectEqual(model_weights.WeightArena.plannedMappedBytes(&.{ 2 * mib, 1000, 1000, 4000 }), try residentBytes(testing.io, testing.allocator, root));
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
    try testing.expectEqual(model_weights.WeightArena.plannedMappedBytes(&.{gate}), try residentBytes(testing.io, testing.allocator, root));
    try testing.expectEqual(expert_io.pageRoundUp(gate), try dsparkBytes(testing.io, testing.allocator, root));
}

test "dsv41 source: a repack's zero pad tensors are never kept, loaded or billed" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try writeShard(tmp.dir, "model-00001-of-00002.safetensors", &.{
        .{ "embed.weight", 1000 }, .{ "__pad__.model-00001-of-00002.0", 9000 }, .{ "mtp.0.attn.wq_a.weight", 7000 },
    });
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = path_buf[0..try tmp.dir.realPath(testing.io, &path_buf)];
    for ([_]Parts{ .{}, .{ .dspark = true }, .{ .experts = true }, .{ .vision_tower = true }, .{ .vision_bias = true } }) |p| try testing.expect(!keeps("__pad__.model-00001-of-00002.0", p));
    try testing.expectEqual(model_weights.WeightArena.plannedMappedBytes(&.{1000}), try residentBytes(testing.io, testing.allocator, root));
    try testing.expectEqual(expert_io.pageRoundUp(7000), try dsparkBytes(testing.io, testing.allocator, root));
    var all = try loadResident(testing.io, testing.allocator, root, .{ .dspark = true, .vision_tower = true, .vision_bias = true });
    defer all.deinit();
    try testing.expectEqual(@as(usize, 2), all.count());
}

test "dsv41 source: Cooler load keeps transient vision/engram/rebuilt tensors out of resident WeightArena slabs so drop unmaps 100%" {
    try mlx.requireGpu();
    const was_own = mlx.engine.ownWeights();
    mlx.engine.setOwnWeights(true);
    defer mlx.engine.setOwnWeights(was_own);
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

    const owned0 = model.shared().owned_bytes.load(.monotonic);
    const regions0 = model_weights.ownedRegionCount();
    var w = try loadResident(testing.io, testing.allocator, root, .{ .dspark = true, .vision_tower = true, .vision_bias = true });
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
    try testing.expectEqual(owned0 + permanent_slab, model.shared().owned_bytes.load(.monotonic));

    // Cooler trunk bill = permanent slab + widened head.weight (page-rounded) + engram.qk (f32 in pool).
    const want_trunk = permanent_slab + expert_io.pageRoundUp(8192 * 2) + 2048 * 2;
    try testing.expectEqual(want_trunk, try residentBytes(testing.io, testing.allocator, root));
}

test "dsv41 source: streamedSplitFromCatalogWithParts deduplicates shadowed tensors across shards" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const spec = [_]struct { []const u8, usize }{
        .{ "embed.weight", 4096 },
        .{ "mtp.0.attn.wq_a.weight", 7000 },
        .{ "vision.patch_embed.proj.weight", 8192 },
    };
    try writeShard(tmp.dir, "model-00001.safetensors", &spec);
    try writeShard(tmp.dir, "model-00002.safetensors", &spec);
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = path_buf[0..try tmp.dir.realPath(testing.io, &path_buf)];
    var cat = try CheckpointCatalog.open(testing.allocator, testing.io, root);
    defer cat.deinit();

    const split = try streamedSplitFromCatalogWithParts(testing.allocator, &cat, true, true, true, true, null);
    try testing.expectEqual(model_weights.WeightArena.plannedMappedBytes(&.{4096}), split.trunk);
    try testing.expectEqual(expert_io.pageRoundUp(7000), split.mtp);
    try testing.expectEqual(expert_io.pageRoundUp(8192), split.vision);
}
