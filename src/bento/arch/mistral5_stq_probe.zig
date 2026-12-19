const std = @import("std");
const expectError = @import("../core/test_expect.zig").expectError;
const base = @import("mistral5_lossless_pack.zig");
const t = std.testing;

const fmt = std.fmt.allocPrint;
const Bytes = []const u8;
const Alloc = std.mem.Allocator;
const Io = std.Io;
const Dir = Io.Dir;
const json = std.json;
const index_name = "consolidated.safetensors.index.json";
const Map = json.ArrayHashMap(Bytes);

pub const Options = struct {
    partial: Bytes = "",
    base_dir: Bytes = "",
    ref: Bytes = "",
    capture: ?Bytes = null,
    sushi: ?Bytes = null,
    baseline: f64 = 0.0052,
    ctx: u32 = 2048,
    out_json: ?Bytes = null,
    keep: bool = false,
};

const Codecs = struct {
    format: Bytes = "mistral5_stq_v1",
    pack_version: u32 = 1,
    expert_format: Bytes = "pair1",
    hybrid_probe: bool = true,
    codebook: Bytes = "pair1",
    codebook_table: Bytes = "pair1-w16-v1",
    window: u32 = 16,
    tile_order: Bytes = "pair_major",
    trunk_codec: Bytes = "",
    embedding_codec: Bytes = "bf16",
    output_codec: Bytes = "bf16",
    vision_codec: Bytes = "bf16",

    fn observe(c: *Codecs, key: Bytes, dtype: Bytes) !void {
        if (!std.mem.endsWith(u8, key, ".scales") or std.mem.find(u8, key, ".experts.") != null) return;
        const codec: Bytes = if (eq(dtype, "F32")) "fast6_g1" else if (eq(dtype, "F16")) "fast8" else return error.InvalidCodec;
        if (eq(key, "tok_embeddings.scales")) c.embedding_codec = codec else if (eq(key, "output.scales")) c.output_codec = codec else if (std.mem.startsWith(u8, key, "layers.")) {
            if (c.trunk_codec.len != 0 and !eq(codec, c.trunk_codec)) return error.InvalidCodec;
            c.trunk_codec = codec;
        } else if (std.mem.startsWith(u8, key, "vision_encoder.") or std.mem.startsWith(u8, key, "patch_merger.") or std.mem.startsWith(u8, key, "vision_language_adapter.")) c.vision_codec = codec;
    }
};

fn eq(x: Bytes, y: Bytes) bool {
    return std.mem.eql(u8, x, y);
}

fn scan(a: Alloc, io: Io, dir: Dir, out: Dir, map: *Map) !Codecs {
    var codecs = Codecs{};
    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        if (!std.mem.startsWith(u8, entry.name, "consolidated-") or !std.mem.endsWith(u8, entry.name, ".safetensors")) continue;
        const name = try a.dupe(u8, entry.name);
        const f = try dir.openFile(io, name, .{});
        defer f.close(io);
        var prefix: [8]u8 = undefined;
        if (try f.readPositionalAll(io, &prefix, 0) != 8) return error.InvalidHeader;
        const n = std.mem.readInt(u64, &prefix, .little);
        const end = try f.length(io);
        if (n > 100_000_000 or n + 8 > end) return error.InvalidHeader;
        var scratch = std.heap.ArenaAllocator.init(std.heap.page_allocator);
        defer scratch.deinit();
        const tmp = scratch.allocator();
        const raw = try tmp.alloc(u8, n);
        if (try f.readPositionalAll(io, raw, 8) != n) return error.InvalidHeader;
        const h = try json.parseFromSliceLeaky(json.Value, tmp, raw, .{});
        if (h != .object) return error.InvalidHeader;
        for (h.object.keys(), h.object.values()) |key, v| {
            if (eq(key, "__metadata__")) continue;
            const d = try json.parseFromValueLeaky(struct { dtype: Bytes, data_offsets: [2]u64 }, tmp, v, .{ .ignore_unknown_fields = true });
            if (d.data_offsets[0] > d.data_offsets[1] or d.data_offsets[1] > end - 8 - n) return error.InvalidHeader;
            try codecs.observe(key, d.dtype);
            if (try map.map.fetchPut(a, try a.dupe(u8, key), name) != null) return error.DuplicateWeight;
        }
        try out.symLink(io, try dir.realPathFileAlloc(io, name, a), name, .{});
    }
    if (codecs.trunk_codec.len == 0) return error.TrunkNotReady;
    return codecs;
}

fn assemble(a: Alloc, io: Io, partial: Dir, lossless: Dir, out: Dir) ![]bool {
    var w = base.Writer{ .io = io, .dir = out, .a = a };
    const map = &w.index.weight_map;
    const codecs = try scan(a, io, partial, out, map);
    const idx = try base.jsonFile(struct { weight_map: Map }, a, io, lossless, index_name);
    var ids: std.ArrayList(u32) = .empty;
    var links: std.StringHashMapUnmanaged(Bytes) = .empty;
    for (idx.weight_map.map.keys(), idx.weight_map.map.values()) |key, name| {
        const at = std.mem.find(u8, key, ".experts.") orelse continue;
        if (std.mem.startsWith(u8, key, "layers.") and eq(key[at..], ".experts.expert_h")) {
            if (at <= 7) return error.InvalidLayer;
            try ids.append(a, try std.fmt.parseInt(u32, key[7..at], 10));
        }
        if (map.map.contains(try fmt(a, "{s}.experts.pair1_meta", .{key[0..at]}))) continue;
        if (!std.mem.endsWith(u8, name, ".safetensors") or std.mem.findAny(u8, name, "/\\\x00") != null) return error.InvalidShardName;
        const slot = try links.getOrPut(a, name);
        if (!slot.found_existing) {
            slot.value_ptr.* = try fmt(a, "lossless-{s}", .{name});
            try out.symLink(io, try lossless.realPathFileAlloc(io, name, a), slot.value_ptr.*, .{});
        }
        if (try map.map.fetchPut(a, key, slot.value_ptr.*) != null) return error.DuplicateWeight;
    }
    std.mem.sortUnstable(u32, ids.items, {}, std.sort.asc(u32));
    const done = try a.alloc(bool, ids.items.len);
    for (ids.items, done) |id, *d| d.* = map.map.contains(try fmt(a, "layers.{d}.experts.pair1_meta", .{id}));
    if (std.mem.indexOfScalar(bool, done, true) == null) return error.NoCommittedMoeLayers;

    // A lossless trunk shard also contains dense weights superseded by STQ.
    // Extract just the unpermuted routers for banks still using MXFP4.
    if (links.count() != 0) {
        var src = try base.Source.open(a, io, lossless);
        defer src.close();
        const name = "routers.safetensors";
        var routers = base.Shard{ .owner = &w, .name = name, .file = try out.createFile(io, name, .{ .exclusive = true }) };
        defer routers.close();
        for (idx.weight_map.map.keys()) |key| {
            if (!std.mem.endsWith(u8, key, ".experts.expert_h")) continue;
            const p = key[0 .. key.len - "experts.expert_h".len];
            if (map.map.contains(try fmt(a, "{s}experts.pair1_meta", .{p}))) continue;
            for ([_]Bytes{ "gate.weight", "router_biases" }) |suffix| {
                const k = try fmt(a, "{s}{s}", .{ p, suffix });
                const d = (src.entries.get(k) orelse return error.MissingWeight).desc;
                const data = try src.read(std.heap.page_allocator, k);
                defer std.heap.page_allocator.free(data);
                try routers.put(k, d.dtype, d.shape, data);
            }
        }
        try routers.finish();
    }
    try out.symLink(io, try lossless.realPathFileAlloc(io, "tekken.json", a), "tekken.json", .{});
    var params = try base.jsonFile(json.Value, a, io, lossless, "params.json");
    if (params != .object) return error.InvalidParams;
    try params.object.put(a, "sushi_mistral5_pack", try json.parseFromSliceLeaky(json.Value, a, try json.Stringify.valueAlloc(a, codecs, .{}), .{}));
    try out.writeFile(io, .{ .sub_path = "params.json", .data = try json.Stringify.valueAlloc(a, params, .{}) });
    try out.writeFile(io, .{ .sub_path = index_name, .data = try json.Stringify.valueAlloc(a, .{ .weight_map = map.* }, .{}) });
    return done;
}

const Projection = struct {
    moe_delta_kld: f64,
    linear_projected_kld: f64,
    fisher_projected_kld: ?f64,
};

fn project(b: f64, k: f64, n: usize, total: usize, share: ?f64) Projection {
    const delta = @max(0, k - b);
    return .{ .moe_delta_kld = delta, .linear_projected_kld = b + delta * @as(f64, @floatFromInt(total)) / @as(f64, @floatFromInt(n)), .fisher_projected_kld = if (share) |s| b + delta / s else null };
}

fn fisherShare(a: Alloc, io: Io, dir: Dir, done: []const bool) !?f64 {
    const info = base.jsonFile(struct { layers: json.ArrayHashMap([]f64) }, a, io, dir, "fisher-experts.json") catch |err| switch (err) {
        error.FileNotFound => return null,
        else => return err,
    };
    if (info.layers.map.count() != done.len) return error.InvalidCapture;
    var total: f64 = 0;
    var used: f64 = 0;
    for (done, 0..) |yes, i| {
        const scores = info.layers.map.get(try fmt(a, "{d}", .{i})) orelse return error.InvalidCapture;
        for (scores) |s| {
            if (!std.math.isFinite(s) or s < 0) return error.InvalidCapture;
            total += s;
            if (yes) used += s;
        }
    }
    return if (used > 0 and std.math.isFinite(total)) used / total else null;
}

const Prompt = struct {
    id: Bytes,
    kld: f64,
    top1: usize,
    positions: usize,
    per_position_kld: []const f64,
};
const Compare = struct {
    mean_kld: f64,
    mean_top1: f64,
    mean_cosine_similarity: f64,
    positions: usize,
    mean_kld_to_eos: ?f64 = null,
    prompts: []const Prompt,
};
const Category = struct { positions: usize = 0, mean_kld: f64 = 0, top1_agree: f64 = 0 };

fn summary(a: Alloc, score: Compare, b: f64, done: []const bool, share: ?f64) !Bytes {
    var categories: json.ArrayHashMap(Category) = .{};
    var values: std.ArrayList(f64) = .empty;
    for (score.prompts) |p| {
        if (p.top1 > p.positions or p.positions == 0 or p.positions != p.per_position_kld.len) return error.InvalidKld;
        try values.appendSlice(a, p.per_position_kld);
        const key = p.id[0 .. std.mem.findScalar(u8, p.id, '-') orelse p.id.len];
        const g = try categories.map.getOrPut(a, key);
        if (!g.found_existing) g.value_ptr.* = .{};
        const c = g.value_ptr;
        c.positions += p.positions;
        const weight: f64 = @floatFromInt(p.positions);
        c.mean_kld += weight * p.kld;
        c.top1_agree += @floatFromInt(p.top1);
    }
    for (categories.map.values()) |*c| {
        const count: f64 = @floatFromInt(c.positions);
        c.mean_kld /= count;
        c.top1_agree /= count;
    }
    if (values.items.len == 0 or values.items.len != score.positions or
        !std.math.isFinite(score.mean_kld) or !std.math.isFinite(score.mean_top1) or
        !std.math.isFinite(score.mean_cosine_similarity)) return error.InvalidKld;
    std.mem.sortUnstable(f64, values.items, {}, std.sort.asc(f64));
    const n = std.mem.count(bool, done, &.{true});
    const p = project(b, score.mean_kld, n, done.len, share);
    const estimate = p.fisher_projected_kld orelse p.linear_projected_kld;
    const status: Bytes = if (estimate > b * 1.03) "HIGH_DRIFT" else if (estimate > b * 1.01) "WATCH" else "ON_TRACK";
    return json.Stringify.valueAlloc(a, .{
        .status = status,
        .layers_done = n,
        .layers_total = done.len,
        .baseline_kld = b,
        .partial_kld = score.mean_kld,
        .mean_kld = score.mean_kld,
        .mean_top1 = score.mean_top1,
        .mean_cosine_similarity = score.mean_cosine_similarity,
        .positions = score.positions,
        .mean_kld_to_eos = score.mean_kld_to_eos,
        .p95 = values.items[values.items.len - 1 - values.items.len / 20],
        .top1_agree = score.mean_top1,
        .moe_delta_kld = p.moe_delta_kld,
        .linear_projected_kld = p.linear_projected_kld,
        .fisher_share = share,
        .fisher_projected_kld = p.fisher_projected_kld,
        .categories = categories,
    }, .{ .whitespace = .indent_2 });
}

fn sushiPath(a: Alloc, io: Io) !Bytes {
    const sibling = try fmt(a, "{s}/sushi", .{try std.process.executableDirPathAlloc(io, a)});
    Dir.cwd().access(io, sibling, .{}) catch |err| switch (err) {
        error.FileNotFound => return "sushi",
        else => return err,
    };
    return sibling;
}

pub fn run(gpa: Alloc, io: Io, opts: Options) !void {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const cwd = Dir.cwd();
    const partial = try cwd.openDir(io, opts.partial, .{ .iterate = true });
    defer partial.close(io);
    const lossless = try cwd.openDir(io, opts.base_dir, .{});
    defer lossless.close(io);
    var nonce: [16]u8 = undefined;
    try io.randomSecure(&nonce);
    const path = try fmt(a, "/tmp/bento-m5-{s}", .{std.fmt.bytesToHex(nonce, .lower)});
    try cwd.createDir(io, path, .fromMode(0o700));
    defer if (!opts.keep) cwd.deleteTree(io, path) catch |err| std.debug.print("Could not remove {s}: {s}\n", .{ path, @errorName(err) });
    if (opts.keep) std.debug.print("Hybrid pack: {s}\n", .{path});
    const out = try cwd.openDir(io, path, .{});
    defer out.close(io);
    const done = blk: {
        var scratch = std.heap.ArenaAllocator.init(gpa);
        defer scratch.deinit();
        break :blk try a.dupe(bool, try assemble(scratch.allocator(), io, partial, lossless, out));
    };
    const share = if (opts.capture) |cap| blk: {
        const dir = try cwd.openDir(io, cap, .{});
        defer dir.close(io);
        break :blk try fisherShare(a, io, dir, done);
    } else null;
    // This tree's text-only kld compare calls the teacher directory --fixture.
    const sushi = opts.sushi orelse try sushiPath(a, io);
    const ctx = try fmt(a, "{d}", .{opts.ctx});
    const result = try fmt(a, "{s}/kld.json", .{path});
    var child = try std.process.spawn(io, .{ .argv = &.{
        sushi,        "kld", "compare",  "--model", path,   "--fixture", opts.ref,
        "--ctx-size", ctx,   "--no-mtp", "--json",  result,
    } });
    if (!(try child.wait(io)).success()) return error.KldCompareFailed;
    const score = try base.jsonFile(Compare, a, io, out, "kld.json");
    const report = try summary(a, score, opts.baseline, done, share);
    std.debug.print("{s}\n", .{report});
    if (opts.out_json) |dest| try cwd.writeFile(io, .{ .sub_path = dest, .data = report });
}

test "M5 hybrid probe CPU entry rejects absent input before spawn" {
    try expectError(error.FileNotFound, run(t.allocator, t.io, .{ .partial = "" }));
}

test "M5 hybrid probe position weighted categories and p95" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const report = try summary(a, .{ .mean_kld = 0.5, .mean_top1 = 0.75, .mean_cosine_similarity = 0.9, .positions = 4, .prompts = &.{
        .{ .id = "code-a", .kld = 0, .top1 = 0, .positions = 1, .per_position_kld = &.{0} },
        .{ .id = "code-b", .kld = 2.0 / 3.0, .top1 = 3, .positions = 3, .per_position_kld = &.{ 0, 1, 1 } },
    } }, 0.5, &.{true}, null);
    const result = try json.parseFromSliceLeaky(struct { p95: f64, mean_kld: f64, mean_top1: f64, mean_cosine_similarity: f64, positions: usize, categories: struct { code: Category } }, a, report, .{ .ignore_unknown_fields = true });
    try t.expectEqual(1.0, result.p95);
    try t.expectEqual(4, result.positions);
    try t.expectEqual(0.9, result.mean_cosine_similarity);
    try t.expectEqual(0.5, result.mean_kld);
    try t.expectEqual(0.75, result.mean_top1);
    try t.expectEqual(0.75, result.categories.code.top1_agree);
    try t.expectEqual(0.5, result.categories.code.mean_kld);
}

test "M5 hybrid probe projection clamps noise and weights by Fisher share" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    try tmp.dir.writeFile(t.io, .{ .sub_path = "fisher-experts.json", .data =
        \\{"layers":{"1":[2,4],"0":[1,1]},"mtp_0":[100,100]}
    });
    const share = try fisherShare(arena.allocator(), t.io, tmp.dir, &.{ true, false });
    const p = project(0.01, 0.02, 1, 2, share);
    try t.expectApproxEqAbs(0.03, p.linear_projected_kld, 1e-12);
    try t.expectApproxEqAbs(0.05, p.fisher_projected_kld.?, 1e-12);
    try t.expectEqual(0.0, project(0.01, 0.009, 1, 2, null).moe_delta_kld);
}

test "M5 hybrid probe merges committed headers and ragged shards only" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = t.io;
    const out = try tmp.dir.createDirPathOpen(io, "out", .{});
    defer out.close(io);
    const partial = try tmp.dir.createDirPathOpen(io, "partial", .{ .open_options = .{ .iterate = true } });
    defer partial.close(io);
    try partial.writeFile(io, .{ .sub_path = "consolidated-00002.safetensors.partial", .data = "unfinished" });
    try tmp.dir.writeFile(io, .{ .sub_path = "params.json", .data = "{}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "tekken.json", .data = "{}" });
    var w = base.Writer{ .io = io, .dir = tmp.dir, .a = a };
    for ([_][]const u8{ "layers.2.", "layers.5." }) |prefix| {
        var bank = try w.start();
        defer bank.close();
        try bank.put(try fmt(a, "{s}experts.expert_h", .{prefix}), "U32", &.{1}, &.{ 0, 0, 0, 0 });
        try bank.finish();
    }
    var routers = try w.start();
    defer routers.close();
    try routers.put("tok_embeddings.scales", "F16", &.{1}, &.{ 0, 0 });
    try routers.put("layers.2.gate.weight", "BF16", &.{1}, &.{ 7, 7 });
    try routers.put("layers.5.gate.weight", "BF16", &.{1}, &.{ 1, 2 });
    try routers.put("layers.5.router_biases", "F32", &.{1}, &.{ 0, 0, 0, 0 });
    try routers.finish();
    try w.finish();
    var pw = base.Writer{ .io = io, .dir = partial, .a = a };
    var sh = try pw.start();
    defer sh.close();
    for ([_][]const u8{ "layers.2.experts.pair1_meta", "layers.2.gate.weight", "layers.2.router_biases", "tok_embeddings.scales", "output.scales", "layers.2.attention.wq.scales" }) |key| try sh.put(key, "F32", &.{ 1, 1 }, &.{ 0, 0, 0, 0 });
    try sh.finish();
    const layers = try assemble(a, io, partial, tmp.dir, out);
    try t.expectEqualSlices(bool, &.{ true, false }, layers);
    const params = try base.jsonFile(json.Value, a, io, out, "params.json");
    const meta = params.object.get("sushi_mistral5_pack").?.object;
    try t.expectEqualStrings("fast6_g1", meta.get("embedding_codec").?.string);
    try t.expectEqualStrings("pair1", meta.get("expert_format").?.string);
    try t.expect(meta.get("hybrid_probe").?.bool);
    var src = try base.Source.open(a, io, out);
    defer src.close();
    try t.expect(!src.entries.contains("layers.2.experts.expert_h"));
    try t.expect(src.entries.contains("layers.5.experts.expert_h"));
    try t.expectEqualSlices(u8, &.{ 1, 2 }, try src.read(a, "layers.5.gate.weight"));
}

test "M5 hybrid probe preserves compare fields and checks position totals" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const raw =
        \\{"mean_kld":0.01,"mean_top1":1,"mean_cosine_similarity":0.99,"positions":2,"prompts":[{"id":"a","kld":0.01,"top1":1,"positions":1,"per_position_kld":[0.01]}]}
    ;
    const score = try json.parseFromSliceLeaky(Compare, a, raw, .{ .ignore_unknown_fields = true });
    try expectError(error.InvalidKld, summary(a, score, 0.01, &.{true}, null));
}
