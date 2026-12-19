//! Qwen3.8-Flash-Next's dense trunk rounded onto the trellis (STQ, SPEC1 w15) in a pack whose routed experts stay as
//! they are. The pack's expert shards, routers, embedding, n-gram table, MTP head and vision tower are cloned; the
//! linears of each layer (attention, GDN, shared expert, the PLE pair) are K4 banks and `lm_head` a K6 bank, each
//! rounded by LDLQ on the Gram of its input as the model computes it: layers are rounded in order, every layer's
//! input is the previous layer's output through the new trunk and the pack's experts (`Capture.stqLayer`). What a
//! 128 trellis tile cannot hold (the GDN `a` and `b` gates, the hyper-connection mixes) stays as the pack stores it.
const std = @import("std");
const api = @import("sushi_exl3");
const capture_mod = @import("qwen4_capture.zig");
const driver = @import("qwen4.zig");
const encode = @import("../codecs/call.zig").encode;
const pack = @import("../core/pack.zig");
const source = @import("../core/source.zig");
const trunk_from = @import("../core/trunk_from.zig");
const trunk_mod = @import("qwen4_trunk.zig");
const stages_mod = @import("../core/stages.zig");

pub const Error = error{
    ArchitectureNotConvertible,
    TrunkBaseUnsupported,
    TrunkBaseAlreadyStq,
    TrunkBaseShardMissing,
    ResumeNothingToResume,
    ResumePolicyMismatch,
    ResumePackComplete,
    ResumeBoundaryMissing,
    OutputNotEmpty,
    PinPassUnsupported,
} || std.mem.Allocator.Error;

pub const Options = struct {
    /// The BF16 checkpoint the trunk is rounded from.
    model_dir: []const u8,
    /// The pack whose experts and every other tensor stay; its trunk is the GPTQ-rounded affine one (`trunk-LNN`).
    base_dir: []const u8,
    out_dir: []const u8,
    stq: trunk_mod.Stq = .{},
    calib_sha256: []const u8 = "none",
    calib_tokens: usize = 0,
    resuming: bool = false,
    version: []const u8,
    /// Round only the first `n` layers and stop: no head, no config (a timing or test run).
    only_layers: ?u32 = null,
};

pub const Summary = struct {
    layers_written: usize = 0,
    layers_resumed: usize = 0,
    banks: usize = 0,
    head_written: bool = false,
};

pub const Sink = driver.Sink;

fn say(sink: ?Sink, comptime fmt: []const u8, args: anytype) void {
    const s = sink orelse return;
    var buf: [512]u8 = undefined;
    const line = std.fmt.bufPrint(&buf, fmt, args) catch return;
    s.write(s.ctx, line);
}

const progress_name = "convert-progress.json";

fn policyKey(allocator: std.mem.Allocator, opts: Options, base_config: []const u8) ![]u8 {
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(base_config, &digest, .{});
    return std.fmt.allocPrint(allocator, "qwen-stq-trunk-1|base {x}|trunk n{d} head n{d}|pin {d}|calib {s} {d}", .{
        digest[0..8], opts.stq.rate.n, opts.stq.head_rate.n, opts.stq.pin_pass, opts.calib_sha256, opts.calib_tokens,
    });
}

fn exists(io: std.Io, dir: std.Io.Dir, name: []const u8) bool {
    _ = dir.statFile(io, name, .{}) catch return false;
    return true;
}

/// True when `name` holds a whole safetensors file: its header parses and the data it declares is all there.
fn shardWhole(allocator: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, name: []const u8) bool {
    var h = trunk_from.readHeader(allocator, io, dir, name) catch return false;
    defer h.parsed.deinit();
    var end: u64 = 0;
    var it = h.root.iterator();
    while (it.next()) |e| {
        if (std.mem.eql(u8, e.key_ptr.*, "__metadata__")) continue;
        const t = trunk_from.Tensor.of(allocator, e.value_ptr.*) catch return false;
        defer t.deinit(allocator);
        end = @max(end, t.hi);
    }
    var f = dir.openFile(io, name, .{}) catch return false;
    defer f.close(io);
    const stat = f.stat(io) catch return false;
    return stat.size == 8 + h.len + end;
}

/// The base of a tensor name: everything before the last dot.
fn baseOf(name: []const u8) []const u8 {
    const dot = std.mem.lastIndexOfScalar(u8, name, '.') orelse return name;
    return name[0..dot];
}

/// Rewrites shard `file` of `dir` without the tensors of the given bases (`<base>.weight|scales|biases`), keeping
/// the rest byte for byte and the shard's metadata. Returns how many tensors it dropped.
pub fn dropBases(allocator: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, file: []const u8, bases: []const []const u8) !usize {
    return trunk_from.rewriteWithout(allocator, io, dir, file, bases, struct {
        fn drop(names: []const []const u8, name: []const u8) bool {
            const own = baseOf(name);
            for (names) |base| if (std.mem.eql(u8, base, own)) return true;
            return false;
        }
    }.drop);
}

/// `config` with the converted bases removed from its affine `quantization` blocks and a `trunk_quant` block added.
pub fn buildConfig(allocator: std.mem.Allocator, base_config: []const u8, converted: []const []const u8, stq: trunk_mod.Stq, provenance: []const [2][]const u8) ![]u8 {
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var root = (try std.json.parseFromSliceLeaky(std.json.Value, a, base_config, .{})).object;
    for ([_][]const u8{ "quantization", "quantization_config" }) |key| {
        const q = root.getPtr(key) orelse continue;
        if (q.* != .object) continue;
        for (converted) |base| _ = q.object.orderedRemove(base);
    }
    const dec = stq.dec();
    const table = &api.codebook_tables.tables[dec.table.?];
    var k_buf: [16]u8 = undefined;
    var tq = std.json.ObjectMap.empty;
    try tq.put(a, "format", .{ .string = "stq" });
    const k_text = try a.dupe(u8, (api.format.Rate{ .n = @max(stq.rate.n, stq.head_rate.n) }).kText(&k_buf));
    try tq.put(a, "k", .{ .number_string = k_text });
    try tq.put(a, "codebook", .{ .string = @tagName(dec.codebook) });
    try tq.put(a, "window", dec.window.jsonValue());
    try tq.put(a, "codebook_table", .{ .string = table.name });
    try tq.put(a, "codebook_digest", .{ .string = table.digest });
    for (provenance) |pair| try tq.put(a, pair[0], .{ .string = pair[1] });
    try root.put(a, "trunk_quant", .{ .object = tq });
    return std.json.Stringify.valueAlloc(allocator, std.json.Value{ .object = root }, .{ .whitespace = .indent_2 });
}

const Progress = struct { policy: []const u8 };

fn writeProgress(allocator: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, p: Progress) !void {
    const text = try std.json.Stringify.valueAlloc(allocator, p, .{});
    defer allocator.free(text);
    try dir.writeFile(io, .{ .sub_path = ".convert-progress.tmp", .data = text });
    try dir.rename(".convert-progress.tmp", dir, progress_name, io);
}

/// The highest `hidden-N.bin` the capture scratch holds: the boundary a resumed run goes on from.
fn storedBoundary(io: std.Io, out: std.Io.Dir) ?u32 {
    var scratch = out.openDir(io, ".capture", .{ .iterate = true }) catch return null;
    defer scratch.close(io);
    var best: ?u32 = null;
    var it = scratch.iterate();
    while (it.next(io) catch return best) |e| {
        if (e.kind != .file or !std.mem.startsWith(u8, e.name, "hidden-") or !std.mem.endsWith(u8, e.name, ".bin")) continue;
        const at = std.fmt.parseInt(u32, e.name["hidden-".len .. e.name.len - ".bin".len], 10) catch continue;
        if (best == null or at > best.?) best = at;
    }
    return best;
}

fn seconds(from: u64, to: u64) f64 {
    return @as(f64, @floatFromInt(to - from)) / 1e9;
}

pub fn run(allocator: std.mem.Allocator, io: std.Io, opts: Options, cap: *capture_mod.Capture, sink: ?Sink) !Summary {
    const cwd = std.Io.Dir.cwd();
    if (!encode.validPinPass(opts.stq.pin_pass)) return error.PinPassUnsupported;
    var src_dir = try cwd.openDir(io, opts.model_dir, .{ .iterate = true });
    defer src_dir.close(io);
    if (try source.identifySourceDir(allocator, io, src_dir) != .qwen4_exp) return error.ArchitectureNotConvertible;
    const source_config = try src_dir.readFileAlloc(io, "config.json", allocator, .limited(16 << 20));
    defer allocator.free(source_config);
    const geom = try driver.readGeometry(allocator, source_config, cap.src);

    var base = try cwd.openDir(io, opts.base_dir, .{ .iterate = true });
    defer base.close(io);
    var served = try trunk_from.read(allocator, io, base);
    defer served.deinit();
    const base_parsed = try std.json.parseFromSlice(std.json.Value, allocator, served.config, .{});
    defer base_parsed.deinit();
    if (base_parsed.value.object.contains("trunk_quant")) return error.TrunkBaseAlreadyStq;
    const experts = try api.parseExpertQuant(base_parsed.value.object);
    const dec = api.format.Decode{ .codebook = experts.codebook, .window = experts.window, .table = experts.table };

    // The GPTQ trunk of a `--trunk gptq` pack lives in `trunk-LNN` and `trunk-head`; they are what this rewrites.
    var layer: u32 = 0;
    while (layer < geom.layers) : (layer += 1) {
        var nb: [64]u8 = undefined;
        if (!exists(io, base, try trunk_mod.shardName(&nb, layer))) return error.TrunkBaseUnsupported;
        var eb: [64]u8 = undefined;
        if (!exists(io, base, try std.fmt.bufPrint(&eb, "layer-{d}.safetensors", .{layer}))) return error.TrunkBaseShardMissing;
    }
    if (!exists(io, base, trunk_mod.head_shard)) return error.TrunkBaseUnsupported;

    var out = try pack.openOutputDir(io, opts.out_dir, opts.resuming);
    defer out.close(io);
    const key = try policyKey(allocator, opts, served.config);
    defer allocator.free(key);
    if (!opts.resuming) {
        try writeProgress(allocator, io, out, .{ .policy = key });
    } else {
        const raw = out.readFileAlloc(io, progress_name, allocator, .limited(1 << 20)) catch return error.ResumeNothingToResume;
        defer allocator.free(raw);
        const stored = std.json.parseFromSlice(Progress, allocator, raw, .{}) catch return error.ResumeNothingToResume;
        defer stored.deinit();
        if (!std.mem.eql(u8, stored.value.policy, key)) return error.ResumePolicyMismatch;
    }

    // Every shard of the base is cloned (copy on write): the experts and everything else stay as they are, and the
    // base's trunk shards are what a layer's staging reads until its own are rewritten.
    var cloned: usize = 0;
    {
        var it = base.iterate();
        while (try it.next(io)) |e| {
            if (e.kind != .file or e.name[0] == '.') continue;
            const wanted = std.mem.endsWith(u8, e.name, ".safetensors") or std.mem.eql(u8, e.name, "ngram_table.bin");
            if (!wanted or exists(io, out, e.name)) continue;
            try trunk_from.cloneOrCopy(io, base, out, e.name);
            cloned += 1;
        }
    }
    if (cloned != 0) say(sink, "trunk: {d} shards of the base cloned", .{cloned});

    var out_abs_buf: [std.fs.max_path_bytes]u8 = undefined;
    const out_abs = out_abs_buf[0..try out.realPath(io, &out_abs_buf)];
    const kinds = try driver.layerKinds(allocator, source_config, geom.layers);
    defer allocator.free(kinds);
    var k_buf: [16]u8 = undefined;
    const c = cap.calibrator();
    try c.prepare(c.ctx, .{
        .pack_dir = out,
        .pack_abs = out_abs,
        .source_dir_abs = opts.model_dir,
        .source_config = source_config,
        .geom = .{ .experts = geom.experts, .hidden = geom.hidden, .inter = geom.inter },
        .layers = geom.layers,
        .layer_full = kinds,
        .ple_layer = geom.ple_layer,
        .rate = experts.rate,
        .dec = dec,
        .trunk_bits = served.bits,
        .trunk_group = served.group,
        .overrides = served.overrides,
        .ngram = served.ngram,
        .eq = pack.expertQuant(dec, experts.rate.kText(&k_buf), &.{}),
        .trunk_stq = opts.stq,
    });
    defer c.finish(c.ctx);

    var summary = Summary{};
    var converted = std.ArrayList([]u8).empty;
    defer {
        for (converted.items) |n| allocator.free(n);
        converted.deinit(allocator);
    }
    var tok_buf: [24]u8 = undefined;
    var pin_buf: [16]u8 = undefined;
    const provenance = [_][2][]const u8{
        .{ "encoder", opts.version },
        .{ "quantizer", "ldlq-rotated" },
        .{ "calib_sha256", opts.calib_sha256 },
        .{ "calib_tokens", try std.fmt.bufPrint(&tok_buf, "{d}", .{opts.calib_tokens}) },
        .{ "pin_pass", try std.fmt.bufPrint(&pin_buf, "{d}", .{opts.stq.pin_pass}) },
    };

    // A resumed run goes on from the newest stored boundary; every layer before it has its shards.
    const first: u32 = storedBoundary(io, out) orelse 0;
    if (first > geom.layers) return error.ResumeBoundaryMissing;
    var at: u32 = 0;
    while (at < first) : (at += 1) {
        var nb: [64]u8 = undefined;
        if (!shardWhole(allocator, io, out, try trunk_mod.stqShardName(&nb, at))) return error.ResumeBoundaryMissing;
        summary.layers_resumed += 1;
    }
    if (first != 0) say(sink, "resume: layers 0 to {d} are done, the boundary of layer {d} is stored", .{ first - 1, first });

    const last: u32 = if (opts.only_layers) |n| @min(n, geom.layers) else geom.layers;
    layer = first;
    while (layer < last) : (layer += 1) {
        const t0 = stages_mod.nowNs();
        try cap.stqLayer(layer);
        const t1 = stages_mod.nowNs();
        var nb: [64]u8 = undefined;
        const trunk = &cap.trunk.?;
        const banks = try trunk.writeBanks(io, out, try trunk_mod.stqShardName(&nb, layer), &provenance);
        var kb: [64]u8 = undefined;
        var names = std.ArrayList([]const u8).empty;
        defer names.deinit(allocator);
        for (trunk.tensors.items) |t| try names.append(allocator, t.base);
        _ = try dropBases(allocator, io, out, try trunk_mod.shardName(&kb, layer), names.items);
        for (trunk.tensors.items) |t| {
            const owned = try allocator.dupe(u8, t.base);
            errdefer allocator.free(owned);
            try converted.append(allocator, owned);
        }
        summary.banks += banks;
        const t2 = stages_mod.nowNs();
        try cap.stqAdvance(layer);
        summary.layers_written += 1;
        say(sink, "layer {d}: {d} banks; trunk {d:.1}s, shards {d:.1}s, advance {d:.1}s", .{
            layer,
            banks,
            seconds(t0, t1),
            seconds(t1, t2),
            seconds(t2, stages_mod.nowNs()),
        });
    }
    if (opts.only_layers != null) return summary;

    // The names of the layers this run did not round come from their shards.
    for (0..first) |l| {
        var nb: [64]u8 = undefined;
        try namesOfBanks(allocator, io, out, try trunk_mod.stqShardName(&nb, @intCast(l)), &converted);
    }
    {
        const t0 = stages_mod.nowNs();
        var head = try cap.stqHead();
        defer head.deinit();
        const banks = try head.writeBanks(io, out, trunk_mod.stq_head_shard, &provenance);
        var names = std.ArrayList([]const u8).empty;
        defer names.deinit(allocator);
        for (head.tensors.items) |t| if (t.bank != null) try names.append(allocator, t.base);
        _ = try dropBases(allocator, io, out, trunk_mod.head_shard, names.items);
        for (names.items) |n| {
            const owned = try allocator.dupe(u8, n);
            errdefer allocator.free(owned);
            try converted.append(allocator, owned);
        }
        summary.banks += banks;
        summary.head_written = true;
        say(sink, "head: {d} bank, {d:.1}s", .{ banks, seconds(t0, stages_mod.nowNs()) });
    }

    const sidecars = try pack.copySidecars(allocator, io, base, out);
    out.deleteFile(io, "README.md") catch {};
    say(sink, "sidecars: {d} files copied", .{sidecars});
    const index = try driver.indexOfDir(allocator, io, out);
    defer allocator.free(index);
    try out.writeFile(io, .{ .sub_path = ".model.safetensors.index.json.tmp", .data = index });
    try out.rename(".model.safetensors.index.json.tmp", out, "model.safetensors.index.json", io);

    const config = try buildConfig(allocator, served.config, converted.items, opts.stq, &provenance);
    defer allocator.free(config);
    try out.writeFile(io, .{ .sub_path = ".config.json.tmp", .data = config });
    try out.rename(".config.json.tmp", out, "config.json", io);
    out.deleteFile(io, progress_name) catch {};
    out.deleteTree(io, ".capture") catch {};
    say(sink, "pack complete", .{});
    return summary;
}

/// Adds the bases of the `.trellis` tensors `file` holds to `names`.
fn namesOfBanks(allocator: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, file: []const u8, names: *std.ArrayList([]u8)) !void {
    var h = try trunk_from.readHeader(allocator, io, dir, file);
    defer h.parsed.deinit();
    var it = h.root.iterator();
    while (it.next()) |e| {
        if (!std.mem.endsWith(u8, e.key_ptr.*, ".trellis")) continue;
        const base = try allocator.dupe(u8, baseOf(e.key_ptr.*));
        errdefer allocator.free(base);
        try names.append(allocator, base);
    }
}

fn writeAffine(allocator: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, file: []const u8, bases: []const []const u8) !void {
    var b = pack.ShardBuilder.init(allocator);
    defer b.deinit();
    for (bases, 0..) |base, i| {
        var nb: [96]u8 = undefined;
        const w: [4]u8 = @splat(@intCast(i + 1));
        try b.add(try std.fmt.bufPrint(&nb, "{s}.weight", .{base}), "U32", &.{1}, &w);
        try b.add(try std.fmt.bufPrint(&nb, "{s}.scales", .{base}), "BF16", &.{1}, w[0..2]);
        try b.add(try std.fmt.bufPrint(&nb, "{s}.biases", .{base}), "BF16", &.{1}, w[0..2]);
    }
    try b.flush(io, dir, file, &.{.{ "format", "mlx" }});
}

test "trunk stq: a kept shard loses the converted bases and nothing else, and a second drop finds nothing" {
    const t = std.testing;
    const io = t.io;
    var work = t.tmpDir(.{});
    defer work.cleanup();
    try writeAffine(t.allocator, io, work.dir, "trunk-L00.safetensors", &.{ "m.a_proj", "m.b_proj", "m.gate" });
    const before = try work.dir.readFileAlloc(io, "trunk-L00.safetensors", t.allocator, .limited(1 << 20));
    defer t.allocator.free(before);
    var f0 = try @import("../core/safetensors.zig").parse(t.allocator, before);
    defer f0.deinit(t.allocator);

    try t.expectEqual(@as(usize, 6), try dropBases(t.allocator, io, work.dir, "trunk-L00.safetensors", &.{ "m.a_proj", "m.b_proj" }));
    const after = try work.dir.readFileAlloc(io, "trunk-L00.safetensors", t.allocator, .limited(1 << 20));
    defer t.allocator.free(after);
    var f1 = try @import("../core/safetensors.zig").parse(t.allocator, after);
    defer f1.deinit(t.allocator);
    try t.expectEqual(@as(usize, 3), f1.tensors.count());
    for ([_][]const u8{ "m.gate.weight", "m.gate.scales", "m.gate.biases" }) |n| {
        try t.expectEqualSlices(u8, f0.tensors.get(n).?.bytes, f1.tensors.get(n).?.bytes);
    }
    try t.expectEqualStrings("mlx", f1.metadata.get("format").?);
    try t.expectEqual(@as(usize, 0), try dropBases(t.allocator, io, work.dir, "trunk-L00.safetensors", &.{ "m.a_proj", "m.b_proj" }));

    // A shard with nothing left goes away.
    try t.expectEqual(@as(usize, 3), try dropBases(t.allocator, io, work.dir, "trunk-L00.safetensors", &.{"m.gate"}));
    try t.expect(!exists(io, work.dir, "trunk-L00.safetensors"));
}

test "trunk stq: the config drops the converted bases and gains a trunk_quant block the engine's parser takes" {
    const t = std.testing;
    const base =
        \\{"model_type":"qwen4_exp","quantization":{"group_size":64,"bits":8,"mode":"affine",
        \\"language_model.model.layers.0.linear_attn.in_proj_qkv":{"bits":8,"group_size":128,"mode":"affine"},
        \\"language_model.model.layers.0.linear_attn.in_proj_a":{"bits":8,"group_size":128,"mode":"affine"}},
        \\"quantization_config":{"group_size":64,"bits":8,"mode":"affine",
        \\"language_model.model.layers.0.linear_attn.in_proj_qkv":{"bits":8,"group_size":128,"mode":"affine"},
        \\"language_model.model.layers.0.linear_attn.in_proj_a":{"bits":8,"group_size":128,"mode":"affine"}},
        \\"expert_quant":{"format":"stq","k":4,"codebook":"spec1","window":15,"codebook_table":"spec1-w15","codebook_digest":"37f72431"}}
    ;
    const text = try buildConfig(t.allocator, base, &.{"language_model.model.layers.0.linear_attn.in_proj_qkv"}, .{}, &.{.{ "encoder", "test" }});
    defer t.allocator.free(text);
    const parsed = try std.json.parseFromSlice(std.json.Value, t.allocator, text, .{});
    defer parsed.deinit();
    const root = parsed.value.object;
    for ([_][]const u8{ "quantization", "quantization_config" }) |key| {
        const q = root.get(key).?.object;
        try t.expect(q.get("language_model.model.layers.0.linear_attn.in_proj_qkv") == null);
        try t.expect(q.get("language_model.model.layers.0.linear_attn.in_proj_a") != null);
        try t.expectEqual(@as(i64, 8), q.get("bits").?.integer);
    }
    const experts = try api.parseExpertQuant(root);
    try t.expectEqual(@as(u32, 64), experts.rate.n);
    const trunk = try api.parseQuantBlock(root.get("trunk_quant").?);
    try t.expectEqual(api.format.Codebook.spec1, trunk.codebook);
    try t.expectEqual(api.format.Window.w15, trunk.window);
    try t.expectEqual(@as(u32, 96), trunk.rate.n);
    try t.expectEqual(experts.table, trunk.table);
    try t.expectEqualStrings("test", root.get("trunk_quant").?.object.get("encoder").?.string);
}

// --- Moved from qwen4_capture.zig to break qwen4_capture <-> qwen4_trunk_stq cycle ---
const format = api.format;
const st = @import("../core/safetensors.zig");
const test_host = @import("mlx_host");
const test_io_util = test_host.io_util;
const test_kld = test_host.kld;
const test_calib = @import("../core/calib.zig");
const test_cooler_ops = @import("../pipeline/cooler_ops.zig");
fn writeDenseTwin(allocator: std.mem.Allocator, io: std.Io, pack_abs: []const u8, twin_abs: []const u8, dec: format.Decode) !usize {
    const cwd = std.Io.Dir.cwd();
    var from = try cwd.openDir(io, pack_abs, .{ .iterate = true });
    defer from.close(io);
    try test_io_util.makeDirPath(io, twin_abs);
    var to = try cwd.openDir(io, twin_abs, .{ .iterate = true });
    defer to.close(io);
    var dense_builder = pack.ShardBuilder.init(allocator);
    defer dense_builder.deinit();
    var gone = std.StringHashMap(void).init(allocator);
    defer {
        var it = gone.keyIterator();
        while (it.next()) |k| allocator.free(k.*);
        gone.deinit();
    }
    var banks: usize = 0;
    var it = from.iterate();
    while (try it.next(io)) |e| {
        if (e.kind != .file or e.name[0] == '.') continue;
        if (!std.mem.startsWith(u8, e.name, "trunk-stq-")) {
            if (std.mem.endsWith(u8, e.name, ".safetensors") or std.mem.eql(u8, e.name, "ngram_table.bin")) {
                var src_buf: [std.fs.max_path_bytes]u8 = undefined;
                try to.symLink(io, try std.fmt.bufPrint(&src_buf, "{s}/{s}", .{ pack_abs, e.name }), e.name, .{});
            } else if (!std.mem.eql(u8, e.name, "model.safetensors.index.json")) {
                try from.copyFile(e.name, to, e.name, io, .{});
            }
            continue;
        }
        const raw = try from.readFileAlloc(io, e.name, allocator, .unlimited);
        defer allocator.free(raw);
        var file = try st.parse(allocator, raw);
        defer file.deinit(allocator);
        var names = file.tensors.keyIterator();
        while (names.next()) |name| {
            try gone.put(try allocator.dupe(u8, name.*), {});
            if (!std.mem.endsWith(u8, name.*, ".trellis")) continue;
            const base = name.*[0 .. name.*.len - ".trellis".len];
            var nb: [240]u8 = undefined;
            const tr = file.tensors.get(name.*).?;
            const su = file.tensors.get(try std.fmt.bufPrint(&nb, "{s}.suh", .{base})).?;
            const sv = file.tensors.get(try std.fmt.bufPrint(&nb, "{s}.svh", .{base})).?;
            const in = tr.shape[0] * 16;
            const out = tr.shape[1] * 16;
            const bank = trunk_mod.Bank{ .trellis = @constCast(st.slice(u16, tr)), .suh = @constCast(st.slice(u16, su)), .svh = @constCast(st.slice(u16, sv)), .rate = .{ .n = @intCast(tr.shape[2]) } };
            const dense = try trunk_mod.denseOfBank(allocator, bank, dec, out, in);
            defer allocator.free(dense);
            try dense_builder.add(try std.fmt.bufPrint(&nb, "{s}.weight", .{base}), "BF16", &.{ out, in }, std.mem.sliceAsBytes(dense));
            banks += 1;
        }
    }
    try dense_builder.flush(io, to, "trunk-dense.safetensors", &.{.{ "format", "mlx" }});

    const index_raw = try from.readFileAlloc(io, "model.safetensors.index.json", allocator, .limited(64 << 20));
    defer allocator.free(index_raw);
    const index = try std.json.parseFromSlice(std.json.Value, allocator, index_raw, .{});
    defer index.deinit();
    var entries = std.ArrayList(pack.IndexEntry).empty;
    defer {
        for (entries.items) |en| {
            allocator.free(en.tensor);
            allocator.free(en.file);
        }
        entries.deinit(allocator);
    }
    var wit = index.value.object.get("weight_map").?.object.iterator();
    while (wit.next()) |w| {
        if (gone.contains(w.key_ptr.*)) continue;
        try entries.append(allocator, .{ .tensor = try allocator.dupe(u8, w.key_ptr.*), .file = try allocator.dupe(u8, w.value_ptr.string) });
    }
    var dense_file = try to.openFile(io, "trunk-dense.safetensors", .{});
    defer dense_file.close(io);
    var dh = try trunk_from.readHeader(allocator, io, to, "trunk-dense.safetensors");
    defer dh.parsed.deinit();
    var dit = dh.parsed.value.object.iterator();
    while (dit.next()) |d| {
        if (std.mem.eql(u8, d.key_ptr.*, "__metadata__")) continue;
        try entries.append(allocator, .{ .tensor = try allocator.dupe(u8, d.key_ptr.*), .file = try allocator.dupe(u8, "trunk-dense.safetensors") });
    }
    const text = try pack.buildIndex(allocator, entries.items, 0);
    defer allocator.free(text);
    try to.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = text });
    return banks;
}

test "capture (real Qwen checkpoint, SUSHI_ENCODER_REAL_MODEL=1 and SUSHI_MODELS_DIR): an STQ trunk keeps the pack's experts byte for byte, writes banks whose dense twin reproduces the streamed boundaries, and keeps what the trellis cannot hold" {
    const t = std.testing;
    const io = t.io;
    const slice = @import("qwen4_slice.zig");
    if (std.c.getenv("SUSHI_ENCODER_TEST_LOG") != null) test_host.log.enableStderr();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const src_path = try capture_mod.modelsPath(&path_buf, "Qwen/Qwen3.8-Flash-Next");
    var real = std.Io.Dir.cwd().openDir(io, src_path, .{ .iterate = true }) catch return error.SkipZigTest;
    defer real.close(io);
    var real_src = try source.SafetensorsSource.open(t.allocator, io, real);
    defer real_src.deinit();
    var work = t.tmpDir(.{});
    defer work.cleanup();
    try work.dir.createDirPath(io, "slice");
    var slice_dir = try work.dir.openDir(io, "slice", .{ .iterate = true });
    defer slice_dir.close(io);
    const layers = 4;
    try slice.sliceQwen(t.allocator, io, real, &real_src, slice_dir, .{ .layers = layers, .experts = 16 });
    var slice_src = try source.SafetensorsSource.open(t.allocator, io, slice_dir);
    defer slice_src.deinit();
    var abs_buf: [std.fs.max_path_bytes]u8 = undefined;
    const work_abs = abs_buf[0..try work.dir.realPath(io, &abs_buf)];
    const slice_abs = try std.fmt.allocPrint(t.allocator, "{s}/slice", .{work_abs});
    defer t.allocator.free(slice_abs);
    const base_abs = try std.fmt.allocPrint(t.allocator, "{s}/base", .{work_abs});
    defer t.allocator.free(base_abs);
    const pack_abs = try std.fmt.allocPrint(t.allocator, "{s}/pack", .{work_abs});
    defer t.allocator.free(pack_abs);
    const twin_abs = try std.fmt.allocPrint(t.allocator, "{s}/twin", .{work_abs});
    defer t.allocator.free(twin_abs);
    var tokenizer = try test_host.tokenizer.loadTokenizerAny(io, t.allocator, src_path);
    defer tokenizer.deinit();
    const code_ids = try test_calib.tokenizeText(t.allocator, &tokenizer, test_calib.code_text);
    defer t.allocator.free(code_ids);
    var windows = try test_calib.fromTokens(t.allocator, code_ids[0 .. test_calib.window_len * 2], test_calib.window_len * 2);
    defer windows.deinit();

    // The base: a pack with the GPTQ-rounded affine trunk, as the served ones have.
    {
        var cap = capture_mod.Capture.init(t.allocator, io, &windows, &slice_src, 4 << 30);
        defer cap.deinit();
        _ = try driver.run(t.allocator, io, .{
            .model_dir = slice_abs,
            .out_dir = base_abs,
            .rate = .{ .n = 24 },
            .dec = .{ .codebook = .spec1, .window = .w12, .table = @import("sushi_exl3").codebook_tables.indexOf("spec1-w15") },
            .calib_sha256 = &windows.sha256,
            .calib_tokens = windows.tokens(),
            .version = "sushi-encoder-test",
            .min_rows = 1,
        }, cap.calibrator(), null);
    }

    var trace = std.ArrayList([]u8).empty;
    defer {
        for (trace.items) |b| t.allocator.free(b);
        trace.deinit(t.allocator);
    }
    var errors = std.ArrayList(capture_mod.TrunkError).empty;
    defer {
        for (errors.items) |e| t.allocator.free(e.name);
        errors.deinit(t.allocator);
    }
    var cap = capture_mod.Capture.init(t.allocator, io, &windows, &slice_src, 4 << 30);
    defer cap.deinit();
    cap.trace = &trace;
    cap.trunk_errors = &errors;
    const summary = try run(t.allocator, io, .{
        .model_dir = slice_abs,
        .base_dir = base_abs,
        .out_dir = pack_abs,
        .calib_sha256 = &windows.sha256,
        .calib_tokens = windows.tokens(),
        .version = "sushi-encoder-test",
    }, &cap, null);
    try t.expectEqual(@as(usize, layers), summary.layers_written);
    try t.expect(summary.head_written);
    // Per layer: the GDN layers' qkv, z, out and the shared expert's three; layer 3 (full attention) has q, k, v,
    // the indexer, o and the shared three; then lm_head. The PLE pair stays affine.
    try t.expectEqual(@as(usize, 6 + 6 + 6 + 8 + 1), summary.banks);
    try t.expectEqual(@as(usize, 6 + 6 + 6 + 8 + 1), errors.items.len);
    for (errors.items) |e| try t.expect(e.rel_err > 0 and e.rel_err < 0.1);

    var base = try std.Io.Dir.cwd().openDir(io, base_abs, .{ .iterate = true });
    defer base.close(io);
    var made = try std.Io.Dir.cwd().openDir(io, pack_abs, .{ .iterate = true });
    defer made.close(io);
    // The experts, the routers, the embedding and the n-gram table are the base's bytes.
    var untouched: usize = 0;
    var it = base.iterate();
    while (try it.next(io)) |e| {
        if (e.kind != .file or e.name[0] == '.') continue;
        if (std.mem.startsWith(u8, e.name, "trunk-")) continue;
        if (!std.mem.endsWith(u8, e.name, ".safetensors") and !std.mem.eql(u8, e.name, "ngram_table.bin")) continue;
        const a = try base.readFileAlloc(io, e.name, t.allocator, .unlimited);
        defer t.allocator.free(a);
        const b = try made.readFileAlloc(io, e.name, t.allocator, .unlimited);
        defer t.allocator.free(b);
        try t.expectEqualSlices(u8, a, b);
        untouched += 1;
    }
    try t.expect(untouched >= layers + 1);

    // The index names banks for the converted linears and keeps the affine triple of the rest.
    const index_raw = try made.readFileAlloc(io, "model.safetensors.index.json", t.allocator, .limited(64 << 20));
    defer t.allocator.free(index_raw);
    const index = try std.json.parseFromSlice(std.json.Value, t.allocator, index_raw, .{});
    defer index.deinit();
    const wm = index.value.object.get("weight_map").?.object;
    const p = "language_model.model.layers.0.";
    try t.expectEqualStrings("trunk-stq-L00.safetensors", wm.get(p ++ "linear_attn.in_proj_qkv.trellis").?.string);
    try t.expect(wm.get(p ++ "linear_attn.in_proj_qkv.weight") == null and wm.get(p ++ "linear_attn.in_proj_qkv.scales") == null);
    try t.expectEqualStrings("trunk-stq-L03.safetensors", wm.get("language_model.model.layers.3.self_attn.q_proj.svh").?.string);
    try t.expectEqualStrings("trunk-stq-head.safetensors", wm.get("language_model.lm_head.trellis").?.string);
    try t.expect(wm.get("language_model.lm_head.weight") == null);
    try t.expectEqualStrings("trunk-L00.safetensors", wm.get(p ++ "linear_attn.in_proj_a.weight").?.string);
    try t.expectEqualStrings("trunk-L00.safetensors", wm.get(p ++ "attn_hyper_connection.input_mix_weight_down.scales").?.string);
    try t.expectEqualStrings("trunk-head.safetensors", wm.get("language_model.model.hyper_connection_mixer.input_mix_weight_down.weight").?.string);
    try t.expectEqualStrings("trunk-L01.safetensors", wm.get("language_model.model.layers.1.ple.key_proj.weight").?.string);
    try t.expect(wm.get("language_model.model.layers.1.ple.key_proj.trellis") == null);

    const cfg_raw = try made.readFileAlloc(io, "config.json", t.allocator, .limited(16 << 20));
    defer t.allocator.free(cfg_raw);
    const cfg = try std.json.parseFromSlice(std.json.Value, t.allocator, cfg_raw, .{});
    defer cfg.deinit();
    const trunk_spec = try api.parseQuantBlock(cfg.value.object.get("trunk_quant").?);
    try t.expectEqual(@as(u32, 96), trunk_spec.rate.n);
    try t.expect(cfg.value.object.get("quantization").?.object.get(p ++ "linear_attn.in_proj_qkv") == null);

    // The shards stamp what they hold: K4 banks, and the head's K6.
    const layer_shard = try made.readFileAlloc(io, "trunk-stq-L00.safetensors", t.allocator, .unlimited);
    defer t.allocator.free(layer_shard);
    var f0 = try st.parse(t.allocator, layer_shard);
    defer f0.deinit(t.allocator);
    try t.expectEqualStrings("4", f0.metadata.get("k").?);
    try t.expectEqualSlices(usize, &.{ 160, 640, 64 }, f0.tensors.get(p ++ "linear_attn.in_proj_qkv.trellis").?.shape);
    var head_header = try trunk_from.readHeader(t.allocator, io, made, "trunk-stq-head.safetensors");
    defer head_header.parsed.deinit();
    try t.expectEqualStrings("6", head_header.parsed.value.object.get("__metadata__").?.object.get("k").?.string);

    // Dev lever: keep the pack (a four-layer, sixteen-expert slice of the real model) as a whole-model fixture.
    if (std.c.getenv("SUSHI_ENCODER_STQ_KEEP_DIR")) |keep| {
        const keep_abs = std.mem.span(keep);
        try test_io_util.makeDirPath(io, keep_abs);
        var keep_dir = try std.Io.Dir.cwd().openDir(io, keep_abs, .{});
        defer keep_dir.close(io);
        var kit = made.iterate();
        while (try kit.next(io)) |e| {
            if (e.kind == .file and e.name[0] != '.') try trunk_from.cloneOrCopy(io, made, keep_dir, e.name);
        }
    }

    // The pack's banks, decoded the way the kernels apply them, run the whole slice to the boundaries the streamed
    // run stored.
    const dec = (trunk_mod.Stq{}).dec();
    try t.expectEqual(@as(usize, 6 + 6 + 6 + 8 + 1), try writeDenseTwin(t.allocator, io, pack_abs, twin_abs, dec));
    const cap_was = test_cooler_ops.eng.uncapped();
    defer {
        test_cooler_ops.eng.capped(cap_was);
        test_cooler_ops.eng.trim();
    }
    var full = try test_kld.loadModel(io, t.allocator, .{ .model_dir = twin_abs, .force_cooler = true, .test_skip_warm = true });
    defer full.deinit();
    const es = test_cooler_ops.eng.enter(test_cooler_ops.stream());
    defer es.end();
    const both = capture_mod.batchTokensOf(t.allocator, &windows, .{ .first = 0, .count = 2, .len = test_calib.window_len });
    defer test_cooler_ops.free(both);
    const layer_ids = [_]u32{ 0, 1, 2, 3 };
    var outs: [layers]test_cooler_ops.Arr = undefined;
    for (&outs) |*o| o.* = test_cooler_ops.empty();
    defer for (outs) |o| test_cooler_ops.free(o);
    {
        try full.xfm.resetCache();
        var ctx = full.xfm.defaultCtx();
        ctx.skip_lm_head = true;
        var cl = test_host.model_handle.CaptureLayers{ .ids = &layer_ids, .out = &outs };
        ctx.capture_layers = &cl;
        const result = try full.xfm.forwardWith(&ctx, both);
        defer test_cooler_ops.free(result);
        try test_cooler_ops.eval(result);
    }
    try t.expectEqual(@as(usize, layers), trace.items.len);
    for (trace.items, 0..) |want, i| {
        const flat = try test_cooler_ops.contiguous(outs[i]);
        defer test_cooler_ops.free(flat);
        try test_cooler_ops.eval(flat);
        try t.expectEqualSlices(u8, want, test_cooler_ops.eng.data(u8, flat).?[0..want.len]);
    }
}

