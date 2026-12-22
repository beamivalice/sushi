//! The recipe of every pipeline the engine made or took from a manifest in this process, and the pipelines a manifest
//! made ahead of their first use. The inference thread only.

const std = @import("std");
const metal = @import("../metal.zig");
const manifest = @import("../pipeline_manifest.zig");
const split = @import("../unit_split.zig");
const cooler_call = @import("../cooler_call.zig");

const Recipe = manifest.Recipe;
/// Every table here is the process's, so a test counts bytes through this one allocator, never a second heap.
var gpa: std.mem.Allocator = std.heap.c_allocator;

var recorded: std.ArrayList(Recipe) = .empty;
/// Fast-path hash index over `recorded` so `has()` is O(1) instead of O(N^2) when loading 1k-2k recipes.
/// Maps `recipeHash(r) -> index` into `recorded` (collisions fall back to a scan).
var recorded_index: std.AutoHashMapUnmanaged(u64, usize) = .empty;
/// Incremented whenever a new recipe or marker is appended to `recorded`, so warm loads can skip redundant rewrites.
pub var generation: u64 = 0;

/// Recipes that could not be kept: a manifest written without them would be short, so none is written.
pub var lost: u32 = 0;

pub fn generationCount() u64 {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("reg_generationCount", @TypeOf(generationCount), .{});
    return generation;
}

pub fn lostCount() u32 {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("reg_lostCount", @TypeOf(lostCount), .{});
    return lost;
}

pub fn recipes() []const Recipe {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("reg_recipes", @TypeOf(recipes), .{});
    return recorded.items;
}

fn recipeHash(r: Recipe) u64 {
    var h = std.hash.Wyhash.init(@backingInt(r.kind));
    h.update(r.function);
    h.update(&.{0});
    h.update(r.key);
    h.update(&.{0});
    h.update(r.text);
    for (r.flags) |f| {
        std.hash.autoHash(&h, f.index);
        std.hash.autoHash(&h, f.value);
    }
    for (r.ints) |c| {
        std.hash.autoHash(&h, c.index);
        std.hash.autoHash(&h, c.value);
    }
    return h.final();
}

fn rebuildIndex() void {
    recorded_index.clearRetainingCapacity();
    for (recorded.items, 0..) |r, i| {
        recorded_index.put(gpa, recipeHash(r), i) catch {};
    }
}

fn dupeRecipe(r: Recipe) !Recipe {
    const function = try gpa.dupe(u8, r.function);
    errdefer gpa.free(function);
    const key = try gpa.dupe(u8, r.key);
    errdefer gpa.free(key);
    const text = try gpa.dupe(u8, r.text);
    errdefer gpa.free(text);
    const flags = try gpa.dupe(metal.Flag, r.flags);
    errdefer gpa.free(flags);
    const ints = try gpa.dupe(metal.IntConstant, r.ints);
    return .{ .kind = r.kind, .function = function, .key = key, .text = text, .flags = flags, .ints = ints };
}

fn freeRecipe(r: Recipe) void {
    gpa.free(r.function);
    gpa.free(r.key);
    gpa.free(r.text);
    gpa.free(r.flags);
    gpa.free(r.ints);
}

fn has(r: Recipe, h: u64) bool {
    if (recorded_index.get(h)) |idx| {
        if (idx < recorded.items.len and recorded.items[idx].eql(r)) return true;
        for (recorded.items) |x| if (x.eql(r)) return true;
        return false;
    }
    if (recorded_index.count() == recorded.items.len) return false;
    for (recorded.items) |x| if (x.eql(r)) return true;
    return false;
}

pub fn record(r: Recipe) void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("reg_record", @TypeOf(record), .{r});
    const h = recipeHash(r);
    if (has(r, h)) return;
    const owned = dupeRecipe(r) catch {
        lost += 1;
        return;
    };
    const idx = recorded.items.len;
    recorded.append(gpa, owned) catch {
        freeRecipe(owned);
        lost += 1;
        return;
    };
    if (!recorded_index.contains(h)) recorded_index.put(gpa, h, idx) catch {};
    generation += 1;
}

/// Made ahead from a manifest, by its table key, with the recipe to record when it is first used.
var stock: std.StringHashMapUnmanaged(struct { pipeline: metal.Pipeline, recipe: Recipe }) = .empty;

pub fn putStock(r: Recipe, pipeline: metal.Pipeline) error{OutOfMemory}!bool {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("reg_putStock", @TypeOf(putStock), .{ r, pipeline });
    if (stock.contains(r.key)) return false;
    const owned = try dupeRecipe(r);
    errdefer freeRecipe(owned);
    try stock.putNoClobber(gpa, owned.key, .{ .pipeline = pipeline, .recipe = owned });
    return true;
}

pub fn inStock(key: []const u8) bool {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("reg_inStock", @TypeOf(inStock), .{key});
    return stock.contains(key);
}

/// Tests only: remove a preloaded stock entry so a test can re-exercise preload from a manifest.
pub fn forgetStock(key: []const u8) void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("reg_forgetStock", @TypeOf(forgetStock), .{key});
    if (stock.fetchRemove(key)) |kv| freeRecipe(kv.value.recipe);
}

pub fn takeStock(key: []const u8) ?metal.Pipeline {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("reg_takeStock", @TypeOf(takeStock), .{key});
    const e = stock.get(key) orelse return null;
    record(e.recipe);
    return e.pipeline;
}

/// Markers a manifest held, not yet trusted: `Plan.settle` accepts them once every recipe of that manifest has made.
var pending_markers: std.ArrayList(Recipe) = .empty;
/// The markers of the manifest the load in progress settled: no other load's.
var accepted_markers: std.ArrayList(Recipe) = .empty;

pub fn putMarker(r: Recipe) error{OutOfMemory}!void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("reg_putMarker", @TypeOf(putMarker), .{r});
    try pending_markers.ensureUnusedCapacity(gpa, 1);
    pending_markers.appendAssumeCapacity(try dupeRecipe(r));
}

/// Markers a warm recorded while no load's manifest stood settled (a vision tower warms as its weights load, before its
/// manifest opens): the next settle takes them as its own.
var early_markers: std.ArrayList(Recipe) = .empty;
/// Whether a load's manifest is settled and its model not yet unloaded.
var settled = false;

/// The model of the settled manifest unloaded: a marker recorded from now belongs to the next load's manifest.
pub fn manifestClosed() void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("reg_manifestClosed", @TypeOf(manifestClosed), .{});
    settled = false;
}

/// One load's settle: its manifest's markers replace the last load's, trusted (the manifest's recipes all made) or
/// dropped. A marker a warm recorded under the last load leaves `recorded` too, so the manifest written next holds
/// this load's markers only; the early markers are this load's.
pub fn settleMarkers(trusted: bool) void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("reg_settleMarkers", @TypeOf(settleMarkers), .{trusted});
    // Single-pass in-place compaction: the markers of the last load leave `recorded`, the recipes it made keep
    // their exact relative order. `orderedRemove` per marker made this O(R^2) over a load's ~2,300 recipes.
    var write_idx: usize = 0;
    var removed_any = false;
    for (recorded.items) |r| {
        if (r.kind == .marker) {
            freeRecipe(r);
            removed_any = true;
        } else {
            recorded.items[write_idx] = r;
            write_idx += 1;
        }
    }
    recorded.items.len = write_idx;
    if (removed_any) {
        rebuildIndex();
        generation += 1;
    }
    for (accepted_markers.items) |m| freeRecipe(m);
    accepted_markers.clearRetainingCapacity();
    if (trusted) {
        for (pending_markers.items) |m| record(m);
        accepted_markers.appendSlice(gpa, pending_markers.items) catch {
            for (pending_markers.items) |m| freeRecipe(m);
            lost +|= std.math.lossyCast(u32, pending_markers.items.len);
        };
    } else for (pending_markers.items) |m| freeRecipe(m);
    pending_markers.clearRetainingCapacity();
    settled = true;
    for (early_markers.items) |m| {
        record(m);
        // The warm that recorded it ran whole in this process, before this settle: it is this
        // load's marker, accepted, so a later warm of the same thing in this process skips.
        acceptMarker(m);
        freeRecipe(m);
    }
    early_markers.clearRetainingCapacity();
}

/// Adds `r` to the settled manifest's accepted markers, once by key. Recorded here, the warm it
/// names has run whole in this process, so a later warm in this process may take it and skip.
fn acceptMarker(r: Recipe) void {
    for (accepted_markers.items) |m| if (std.mem.eql(u8, m.key, r.key)) return;
    const owned = dupeRecipe(r) catch {
        lost += 1;
        return;
    };
    accepted_markers.append(gpa, owned) catch {
        freeRecipe(owned);
        lost += 1;
    };
}

/// Whether a trusted manifest holds the marker `key`: the warm it names was made whole by recipes already made.
pub fn takeMarker(key: []const u8) bool {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("reg_takeMarker", @TypeOf(takeMarker), .{key});
    for (accepted_markers.items) |m| if (std.mem.eql(u8, m.key, key)) return true;
    return false;
}

/// The warm named `key` has run in this process: its recipes are recorded, so this marks them whole.
pub fn recordMarker(function: []const u8, key: []const u8) void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("reg_recordMarker", @TypeOf(recordMarker), .{ function, key });
    const r: Recipe = .{ .kind = .marker, .function = function, .key = key };
    if (settled) {
        record(r);
        acceptMarker(r);
        return;
    }
    const owned = dupeRecipe(r) catch {
        lost += 1;
        return;
    };
    early_markers.append(gpa, owned) catch {
        freeRecipe(owned);
        lost += 1;
    };
}

/// TEST-ONLY: the process's recipes forgotten, as a new process has none; pipelines already made stay made.
pub fn resetForTest() void {
    comptime std.debug.assert(@import("build_options").test_seams);
    for (recorded.items) |r| freeRecipe(r);
    recorded.clearRetainingCapacity();
    recorded_index.clearRetainingCapacity();
    generation = 0;
    lost = 0;
    for (pending_markers.items) |m| freeRecipe(m);
    pending_markers.clearRetainingCapacity();
    for (accepted_markers.items) |m| freeRecipe(m);
    accepted_markers.clearRetainingCapacity();
    for (early_markers.items) |m| freeRecipe(m);
    early_markers.clearRetainingCapacity();
    settled = false;
}

// ── Tests ──

const testing = std.testing;

fn markerRecipe(key: []const u8) Recipe {
    return .{ .kind = .marker, .function = "served warm", .key = key };
}

fn markerRecorded(key: []const u8) bool {
    for (recipes()) |r| if (r.kind == .marker and std.mem.eql(u8, r.key, key)) return true;
    return false;
}

test "pipeline registry: a marker a trusted manifest held is not taken under a later load whose own manifest never held it" {
    resetForTest();
    defer resetForTest();
    try putMarker(markerRecipe("K"));
    settleMarkers(true);
    try testing.expect(takeMarker("K"));
    // The next load's manifest made every recipe and held no marker.
    settleMarkers(true);
    try testing.expect(!takeMarker("K"));
}

test "pipeline registry: a load whose manifest is not trusted, or whose workers did not start, takes no marker of the load before it" {
    resetForTest();
    defer resetForTest();
    try putMarker(markerRecipe("K"));
    settleMarkers(true);
    settleMarkers(false);
    try testing.expect(!takeMarker("K"));
    // Markers seen in a manifest that did not make whole are dropped, not kept for the next settle.
    try putMarker(markerRecipe("L"));
    settleMarkers(false);
    settleMarkers(true);
    try testing.expect(!takeMarker("L"));
}

test "pipeline registry: a marker one load's warm recorded is not among the recipes the next load's manifest is written with" {
    resetForTest();
    defer resetForTest();
    record(.{ .kind = .stock, .function = "kernel_a", .key = "kernel_a" });
    // Load 1 settled its manifest and its warm ran whole.
    settleMarkers(false);
    recordMarker("served warm", "K1");
    try testing.expect(markerRecorded("K1"));
    // Load 2, another scope: its manifest holds one marker of its own. Pipelines are the process's; markers are the manifest's.
    try putMarker(markerRecipe("K2"));
    settleMarkers(true);
    try testing.expect(markerRecorded("K2"));
    try testing.expect(!markerRecorded("K1"));
    try testing.expect(takeMarker("K2"));
    try testing.expect(!takeMarker("K1"));
    var has_stock = false;
    for (recipes()) |r| has_stock = has_stock or r.kind == .stock;
    try testing.expect(has_stock);
}

test "pipeline registry: O(1) indexed record deduplicates identical recipes and advances generation only on additions" {
    resetForTest();
    defer resetForTest();
    const gen0 = generationCount();
    const r1: Recipe = .{ .kind = .stock, .function = "kern_alpha", .key = "kern_alpha" };
    const r2: Recipe = .{ .kind = .stock, .function = "kern_beta", .key = "kern_beta" };
    record(r1);
    try testing.expectEqual(gen0 + 1, generationCount());
    record(r1);
    try testing.expectEqual(gen0 + 1, generationCount());
    record(r2);
    try testing.expectEqual(gen0 + 2, generationCount());
    try testing.expectEqual(@as(usize, 2), recipes().len);
}

test "pipeline registry: a marker recorded while no manifest stood settled is the next settle's, and an unload closes the manifest" {
    resetForTest();
    defer resetForTest();
    // A vision tower warms as the weights load, before the load's manifest opens.
    recordMarker("vision tower", "T");
    settleMarkers(false);
    try testing.expect(markerRecorded("T"));
    // The model unloads; the tower of the next load records before its settle, which drops the last load's markers.
    recordMarker("served warm", "K");
    manifestClosed();
    recordMarker("vision tower", "T2");
    try testing.expect(markerRecorded("K"));
    settleMarkers(true);
    try testing.expect(!markerRecorded("K"));
    try testing.expect(markerRecorded("T2"));
}

test "pipeline registry: a warm recorded before or after the settle is taken in this process, so its next warm skips" {
    resetForTest();
    defer resetForTest();
    // A vision tower warms as its weights load, before the settle, and attaches again per image
    // after it: the second warm takes the marker the first recorded, though no manifest held it.
    recordMarker("vision tower", "T");
    settleMarkers(false);
    try testing.expect(takeMarker("T"));
    // A warm that runs after the settle (a lazy post-load warm) is taken without another settle.
    recordMarker("vision tower", "L");
    try testing.expect(takeMarker("L"));
    // Recording the same warm again adds nothing: its marker and recipes are already recorded.
    const gen = generationCount();
    recordMarker("vision tower", "L");
    try testing.expectEqual(gen, generationCount());
    // The next settle drops both: markers are the next manifest's, not this process's forever.
    settleMarkers(false);
    try testing.expect(!takeMarker("T"));
    try testing.expect(!takeMarker("L"));
}

/// Bytes the registry's allocator holds live, counted over the process's own heap.
const Live = struct {
    var bytes: usize = 0;
    const vt: std.mem.Allocator.VTable = .{ .alloc = alloc, .resize = resize, .remap = remap, .free = free };
    fn alloc(_: *anyopaque, len: usize, al: std.mem.Alignment, ra: usize) ?[*]u8 {
        const p = std.heap.c_allocator.rawAlloc(len, al, ra) orelse return null;
        bytes += len;
        return p;
    }
    fn resize(_: *anyopaque, mem: []u8, al: std.mem.Alignment, new_len: usize, ra: usize) bool {
        if (!std.heap.c_allocator.rawResize(mem, al, new_len, ra)) return false;
        bytes = bytes - mem.len + new_len;
        return true;
    }
    fn remap(_: *anyopaque, mem: []u8, al: std.mem.Alignment, new_len: usize, ra: usize) ?[*]u8 {
        const p = std.heap.c_allocator.rawRemap(mem, al, new_len, ra) orelse return null;
        bytes = bytes - mem.len + new_len;
        return p;
    }
    fn free(_: *anyopaque, mem: []u8, al: std.mem.Alignment, ra: usize) void {
        std.heap.c_allocator.rawFree(mem, al, ra);
        bytes -= mem.len;
    }
};

test "pipeline registry: a pipeline put again, as a like-for-like reload's manifest does, holds no second copy of its recipe" {
    const was = gpa;
    defer gpa = was;
    gpa = .{ .ptr = undefined, .vtable = &Live.vt };
    const fake: metal.Pipeline = .{ .raw = undefined, .max_threads = 1 };
    const plain: Recipe = .{ .kind = .stock, .function = "reload_probe_plain", .key = "reload_probe_plain" };
    const stocked: Recipe = .{ .kind = .stock_flags, .function = "reload_probe_stock", .key = "reload_probe_stock#1", .flags = &.{.{ .index = 1, .value = true }}, .ints = &.{.{ .index = 2, .value = 7 }} };

    try testing.expect(try putStock(plain, fake));
    try testing.expect(try putStock(stocked, fake));
    const held = Live.bytes;
    var load: usize = 0;
    while (load < 3) : (load += 1) {
        try testing.expect(!try putStock(plain, fake));
        try testing.expect(!try putStock(stocked, fake));
    }
    try testing.expectEqual(held, Live.bytes);
}

test "pipeline registry: settleMarkers compacts markers in one pass and keeps the other recipes' relative order" {
    resetForTest();
    defer resetForTest();
    const names = [_][]const u8{ "k0", "k1", "k2", "k3" };
    for (names) |n| record(.{ .kind = .stock, .function = n, .key = n });
    settleMarkers(false);
    // Interleave markers between live recipes: a load's warm recorded them after its manifest settled.
    inline for (names) |n| {
        recordMarker("served warm", n);
        record(.{ .kind = .stock_flags, .function = n, .key = n ++ "#1" });
        try testing.expect(markerRecorded(n));
    }
    const gen_before = generationCount();
    settleMarkers(false);
    try testing.expect(generationCount() > gen_before);
    var kept: usize = 0;
    for (recipes()) |r| {
        try testing.expect(r.kind != .marker);
        // Surviving recipes keep their exact relative order: k0, k0#1, k1, k1#1, ...
        if (r.kind == .stock) {
            try testing.expect(std.mem.eql(u8, r.key, names[kept]));
            kept += 1;
        }
    }
    try testing.expectEqual(names.len, kept);
    try testing.expectEqual(@as(usize, 2 * names.len), recipes().len);
}

test "pipeline registry: settleMarkers advances generation when dropping old markers" {
    resetForTest();
    defer resetForTest();
    record(.{ .kind = .stock, .function = "kern_keep", .key = "kern_keep" });
    settleMarkers(false);
    recordMarker("served warm", "stale_marker");
    try testing.expect(markerRecorded("stale_marker"));
    const gen_before = generationCount();
    // Next load drops stale_marker and appends nothing: generation must still advance so manifests rewrite.
    settleMarkers(false);
    try testing.expect(!markerRecorded("stale_marker"));
    try testing.expect(generationCount() > gen_before);
}
