const std = @import("std");
const timeline = @import("tensor_host").timeline;
const api = @import("sushi_trellis");
const format = api.format;
const convert = @import("../pipeline/convert.zig");
const metal_ctx = @import("../core/metal_ctx.zig");
const codecs_call = @import("../codecs/call.zig");
const pack = @import("../core/pack.zig");
const affine = codecs_call.affine;
const shard = @import("../core/shard.zig");
const source = @import("../core/source.zig");
const st = @import("../core/safetensors.zig");
const stages_mod = @import("../core/stages.zig");
const gpu_factor = codecs_call.gpu_factor;
const encode = codecs_call.encode;
const rate_plan = @import("../pipeline/rate_plan.zig");
const trunk_from = @import("../core/trunk_from.zig");
const fisher = @import("../core/fisher.zig");
const qt = @import("qwen4_types.zig");
const trunk_mod = @import("qwen4_trunk.zig");
const layer_stage = @import("qwen4_layer_stage.zig");
const gptq = codecs_call.gptq;
const pair_search = codecs_call.pair_search;
const expectError = @import("../core/test_expect.zig").expectError;

pub const convertQwenLayer = convert.convertLayer;

pub const Error = error{
    OutputNotEmpty,
    ResumeNothingToResume,
    ResumePolicyMismatch,
    ResumePackComplete,
    ArchitectureNotConvertible,
    SourceConfigInvalid,
    SourceHasNoExperts,
    RateUnsupported,
    PinPassUnsupported,
    TrunkFromMissing,
    TrunkModeConflict,
    TrunkNeedsCalibration,
    TrunkHeadMissing,
    TrunkFromRateGrouped,
    TrunkWidthConflict,
    TrunkBitsUnsupported,
    FisherFileMissing,
    TargetBoundaryMissing,
} || std.mem.Allocator.Error;

pub const Info = struct {
    pack_dir: std.Io.Dir,
    pack_abs: []const u8,
    source_dir_abs: []const u8,
    source_config: []const u8,
    geom: convert.Geometry,
    layers: u32,
    layer_full: []const bool,
    ple_layer: u32,
    rate: format.Rate,
    dec: format.Decode,
    trunk_bits: u32,
    trunk_group: u32,
    overrides: []const pack.Override,
    /// The pack's n-gram table spec; null when it has none.
    ngram: ?pack.NgramSpec,
    eq: pack.ExpertQuantSpec,
    /// Per layer, the source expert id of each stored router row; null where the rows keep source order.
    perms: []const ?[]const u32 = &.{},
    /// A directory of the BF16 path's stored layer inputs (`boundary-LL.u16`) over the same calibration: the
    /// routed experts then round the compensated target.
    target_boundaries: ?[]const u8 = null,
    /// The compensated target with the BF16 path carried by the run itself, one boundary at a time beside the
    /// quantized one, instead of read from `target_boundaries`.
    target_in_run: bool = false,
    /// Re-round every trunk linear by GPTQ on the quantized path's Grams (`trunk.zig`).
    trunk_gptq: bool = false,
    /// Round the trunk's linears onto the trellis on the same Grams (`trunk_stq.zig`).
    trunk_stq: ?trunk_mod.Stq = null,
};

/// How the trunk is made: re-rounded by GPTQ along the quantized path over a base trunk (the `--trunk-from` pack's
/// layout, else round-to-nearest at the trunk bits), taken as stored from `--trunk-from`, or round-to-nearest.
/// `stq` rounds the trunk of the `--trunk-from` pack onto the trellis and keeps its experts (`trunk_stq.zig`).
pub const TrunkMode = qt.TrunkMode;

pub const Calibrator = struct {
    ctx: *anyopaque,
    prepare: *const fn (ctx: *anyopaque, info: Info) anyerror!void,
    ready: *const fn (ctx: *anyopaque, layer: u32, last: bool) bool,
    begin: *const fn (ctx: *anyopaque, layer: u32, mtp: bool) anyerror!?convert.HessianSource,
    done: *const fn (ctx: *anyopaque, layer: u32, mtp: bool, reused: bool) anyerror!void,
    finish: *const fn (ctx: *anyopaque) void,
};

pub const Sink = qt.Sink;
pub const Options = qt.Options;
pub const Summary = qt.Summary;

const progress_name = "convert-progress.json";

const OverrideJson = struct { base: []const u8, bits: u32, group: u32 };
const Progress = struct {
    policy: []const u8,
    trunk_done: bool = false,
    ngram_done: bool = false,
    ngram_present: bool = false,
    overrides: []const OverrideJson = &.{},
};

fn say(sink: ?Sink, comptime fmt: []const u8, args: anytype) void {
    const s = sink orelse return;
    var buf: [512]u8 = undefined;
    const line = std.fmt.bufPrint(&buf, fmt, args) catch return;
    s.write(s.ctx, line);
}

fn sleepSeconds(seconds: u32) void {
    var req: std.c.timespec = .{ .sec = seconds, .nsec = 0 };
    var left: std.c.timespec = undefined;
    while (std.c.nanosleep(&req, &left) != 0) req = left;
}

fn rest(sink: ?Sink, layer: u32, seconds: u32, sleep: *const fn (u32) void) void {
    if (seconds == 0) return;
    say(sink, "layer {d}: cooldown {d}s", .{ layer, seconds });
    sleep(seconds);
}

fn sayFactor(sink: ?Sink, layer: u32, precision: gpu_factor.Precision, stats: *const convert.LayerStats) void {
    if (precision != .f32) return;
    const peak: usize = if (metal_ctx.default()) |ctx| ctx.peakAllocatedBytes() else |_| 0;
    say(sink, "layer {d}: factor f32: gate/up {d:.1}s, down {d:.1}s, {d} retries, {d} float64 fallbacks, GPU peak {d:.2} GB", .{
        layer,
        @as(f64, @floatFromInt(stats.factor_gate_up_ns)) / 1e9,
        @as(f64, @floatFromInt(stats.factor_down_ns)) / 1e9,
        stats.factor_retries,
        stats.factor_fallbacks,
        @as(f64, @floatFromInt(peak)) / 1e9,
    });
}

fn sayStages(sink: ?Sink, label: []const u8, times: *const stages_mod.Stages) void {
    const s = sink orelse return;
    var buf: [1024]u8 = undefined;
    var w = std.Io.Writer.fixed(&buf);
    w.print("{s}: stage times ", .{label}) catch return;
    times.write(&w) catch return;
    s.write(s.ctx, w.buffered());
}

/// The float64 factor, full pin pass, and legacy `off` PAIR1 objective add nothing to the key,
/// so a conversion begun before those choices existed still resumes under matching settings.
fn policyKey(allocator: std.mem.Allocator, opts: Options, bits: u32, group: u32) ![]u8 {
    const factor = if (opts.factor_precision == .f32) "|factor=32" else "";
    const mode = if (opts.trunk == .gptq) "|trunk_mode=gptq" else "";
    var pin_buf: [16]u8 = undefined;
    const pin = if (opts.pin_pass == encode.full_pin_pass) "" else try std.fmt.bufPrint(&pin_buf, "|pin={d}", .{opts.pin_pass});
    const i8_mode = opts.pair1_i8_aware orelse pair_search.getI8Aware();
    var i8_buf: [24]u8 = undefined;
    const i8_tag = if (opts.dec.codebook == .pair1 and i8_mode != .off) try std.fmt.bufPrint(&i8_buf, "|pair1_i8={s}", .{@tagName(i8_mode)}) else "";
    const gram = if (opts.calib_tokens != 0 and !opts.target_in_run and opts.target_boundaries == null) @import("../pipeline/hessians.zig").gramTag() else "";
    const base = try std.fmt.allocPrint(allocator, "{s}|n={d}|{s}|w={s}|trunk={d}/{d}|calib={s}:{d}|min_rows={d}{s}{s}{s}{s}{s}", .{
        opts.version, opts.rate.n, @tagName(opts.dec.codebook), opts.dec.window.resumeText(), bits, group, opts.calib_sha256, opts.calib_tokens, opts.min_rows, factor, mode, pin, i8_tag, gram,
    });
    if (opts.dec.table == null and opts.plan == null and opts.trunk_from == null and opts.fisher_dir == null and opts.target_boundaries == null and !opts.target_in_run) return base;
    defer allocator.free(base);
    const table = if (opts.dec.table) |i| api.codebook_tables.tables[i].name else "";
    const plan: []const u8 = if (opts.plan) |p| &p.sha256 else "";
    var scale_buf: [128]u8 = undefined;
    return std.fmt.allocPrint(allocator, "{s}{s}|table={s}|plan={s}|trunk_from={s}|fisher={s}|target={s}", .{ base, try opts.fisher_config.resumeTag(&scale_buf), table, plan, opts.trunk_from orelse "", opts.fisher_dir orelse "", if (opts.target_in_run) "in-run" else opts.target_boundaries orelse "" });
}

pub const Geometry = struct { layers: u32, experts: usize, hidden: usize, inter: usize, mtp: bool, ple_layer: u32 = 0 };

fn textConfigInt(obj: std.json.ObjectMap, key: []const u8) !usize {
    const v = obj.get(key) orelse return error.SourceConfigInvalid;
    if (v != .integer or v.integer <= 0) return error.SourceConfigInvalid;
    return std.math.cast(usize, v.integer) orelse error.SourceConfigInvalid;
}

/// The routed experts per layer and the layer count a source config states, for reading a rate plan.
pub const planShape = rate_plan.planShape;

fn pleLayer(text: std.json.ObjectMap) error{SourceConfigInvalid}!u32 {
    const v = text.get("ple_layer_ids") orelse return 0;
    if (v != .array or v.array.items.len == 0 or v.array.items[0] != .integer or v.array.items[0].integer < 1) return 0;
    return std.math.cast(u32, v.array.items[0].integer - 1) orelse return error.SourceConfigInvalid;
}

pub fn layerKinds(allocator: std.mem.Allocator, config_json: []const u8, layers: u32) ![]bool {
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, config_json, .{});
    defer parsed.deinit();
    const out = try allocator.alloc(bool, layers);
    errdefer allocator.free(out);
    @memset(out, false);
    if (parsed.value != .object) return error.SourceConfigInvalid;
    const text = if (parsed.value.object.get("text_config")) |tc| blk: {
        if (tc != .object) return error.SourceConfigInvalid;
        break :blk tc.object;
    } else parsed.value.object;
    const types = text.get("layer_types") orelse return out;
    if (types != .array or types.array.items.len < layers) return error.SourceConfigInvalid;
    for (out, types.array.items[0..layers]) |*o, k| {
        o.* = k == .string and (std.mem.eql(u8, k.string, "full_attention") or std.mem.eql(u8, k.string, "indexed_attention"));
    }
    return out;
}

pub fn readGeometry(allocator: std.mem.Allocator, config_json: []const u8, src: *const source.SafetensorsSource) !Geometry {
    const parsed = std.json.parseFromSlice(std.json.Value, allocator, config_json, .{}) catch return error.SourceConfigInvalid;
    defer parsed.deinit();
    if (parsed.value != .object) return error.SourceConfigInvalid;
    const root = parsed.value.object;
    const text = if (root.get("text_config")) |tc| blk: {
        if (tc != .object) return error.SourceConfigInvalid;
        break :blk tc.object;
    } else root;
    const mtp_layers: usize = if (text.get("mtp_num_hidden_layers")) |v| (if (v == .integer and v.integer > 0) @intCast(v.integer) else 0) else 0;
    var key: [128]u8 = undefined;
    const has_mtp = mtp_layers > 0 and src.tensors.contains(try std.fmt.bufPrint(&key, "mtp.layers.0.mlp.experts.gate_up_proj", .{}));
    return .{
        .layers = std.math.cast(u32, try textConfigInt(text, "num_hidden_layers")) orelse return error.SourceConfigInvalid,
        .experts = try textConfigInt(text, "num_experts"),
        .hidden = try textConfigInt(text, "hidden_size"),
        .inter = try textConfigInt(text, "moe_intermediate_size"),
        .mtp = has_mtp,
        .ple_layer = try pleLayer(text),
    };
}

fn layerShardComplete(allocator: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, name: []const u8, prefix: []const u8, layer: u32) bool {
    var f = dir.openFile(io, name, .{}) catch return false;
    defer f.close(io);
    const size = (f.stat(io) catch return false).size;
    var len_buf: [8]u8 = undefined;
    if ((f.readPositionalAll(io, &len_buf, 0) catch return false) != 8) return false;
    const header_len = std.mem.readInt(u64, &len_buf, .little);
    if (header_len > size - 8) return false;
    const header = allocator.alloc(u8, header_len) catch return false;
    defer allocator.free(header);
    if ((f.readPositionalAll(io, header, 8) catch return false) != header_len) return false;
    const parsed = std.json.parseFromSlice(std.json.Value, allocator, header, .{}) catch return false;
    defer parsed.deinit();
    if (parsed.value != .object) return false;
    var key: [160]u8 = undefined;
    const want = std.fmt.bufPrint(&key, "{s}.layers.{d}.mlp.switch_mlp.", .{ prefix, layer }) catch return false;
    var end: u64 = 0;
    var banks: usize = 0;
    var it = parsed.value.object.iterator();
    while (it.next()) |e| {
        if (std.mem.eql(u8, e.key_ptr.*, "__metadata__")) continue;
        if (!std.mem.startsWith(u8, e.key_ptr.*, want) or e.value_ptr.* != .object) return false;
        const offsets = e.value_ptr.object.get("data_offsets") orelse return false;
        if (offsets != .array or offsets.array.items.len != 2 or offsets.array.items[1] != .integer or offsets.array.items[1].integer < 0) return false;
        end = @max(end, @as(u64, @intCast(offsets.array.items[1].integer)));
        banks += 1;
    }
    return banks != 0 and banks % 9 == 0 and end + 8 + header_len == size;
}

/// The file of the BF16 path's input to layer `layer` in a `--target-boundaries` directory.
pub fn storedBoundaryName(buf: []u8, layer: u32) ![]const u8 {
    return std.fmt.bufPrint(buf, "boundary-{d:0>2}.u16", .{layer});
}

fn gptqRounds(bits: u32, overrides: []const pack.Override) bool {
    if (!gptq.bitsRounded(bits)) return false;
    for (overrides) |o| if (!gptq.bitsRounded(o.bits)) return false;
    return true;
}

/// Names the first per-layer input file a run reads that is not there, before the run writes anything. A layer a
/// resumed run keeps (its hidden boundary is ready and its shard is complete in `out`) reads none.
fn checkLayerInputs(allocator: std.mem.Allocator, io: std.Io, opts: Options, src: *const source.SafetensorsSource, layers: u32, out: ?std.Io.Dir, calibrator: ?Calibrator, sink: ?Sink) !void {
    if (opts.fisher_dir == null and opts.target_boundaries == null) return;
    const cwd = std.Io.Dir.cwd();
    var layer: u32 = 0;
    while (layer < layers) : (layer += 1) {
        var kb: [128]u8 = undefined;
        const probe = try std.fmt.bufPrint(&kb, "model.language_model.layers.{d}.mlp.experts.gate_up_proj", .{layer});
        if (!src.tensors.contains(probe)) continue;
        if (out) |dir| {
            const hidden_ready = if (calibrator) |c| c.ready(c.ctx, layer, layer + 1 == layers) else true;
            if (hidden_ready and layerKept(allocator, io, dir, opts.trunk, layers, layer)) continue;
        }
        var path_buf: [std.fs.max_path_bytes]u8 = undefined;
        if (opts.fisher_dir) |dir| {
            const path = try fisher.layerPath(&path_buf, dir, layer);
            cwd.access(io, path, .{}) catch {
                say(sink, "--fisher-dir: {s} is missing", .{path});
                return error.FisherFileMissing;
            };
        }
        if (opts.target_boundaries) |dir| {
            var name_buf: [48]u8 = undefined;
            const path = try std.fmt.bufPrint(&path_buf, "{s}/{s}", .{ dir, try storedBoundaryName(&name_buf, layer) });
            cwd.access(io, path, .{}) catch {
                say(sink, "--target-boundaries: {s} is missing", .{path});
                return error.TargetBoundaryMissing;
            };
        }
    }
}

fn trunkWritten(io: std.Io, dir: std.Io.Dir, layer: u32) bool {
    var buf: [64]u8 = undefined;
    _ = dir.statFile(io, trunk_mod.shardName(&buf, layer) catch return false, .{}) catch return false;
    return true;
}

fn headWritten(io: std.Io, dir: std.Io.Dir) bool {
    _ = dir.statFile(io, trunk_mod.head_shard, .{}) catch return false;
    return true;
}

/// A layer a resume keeps. The re-rounded trunk adds its layer shard and, for the last layer, the head, which only
/// that layer's advance writes.
fn layerKept(allocator: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, trunk: TrunkMode, layers: u32, layer: u32) bool {
    var name_buf: [64]u8 = undefined;
    const name = shard.shardFileName(&name_buf, layer) catch return false;
    if (!layerShardComplete(allocator, io, dir, name, shard.trunk_prefix, layer)) return false;
    if (trunk != .gptq) return true;
    return trunkWritten(io, dir, layer) and (layer + 1 < layers or headWritten(io, dir));
}

/// Rewrites every shard that holds a tensor a re-rounded shard (`trunk-*`) also holds, without it.
fn dropRerounded(allocator: std.mem.Allocator, io: std.Io, dir: std.Io.Dir) !usize {
    const files = try safetensorsFiles(allocator, io, dir);
    defer {
        for (files) |f| allocator.free(f);
        allocator.free(files);
    }
    var replaced = std.StringHashMap(void).init(allocator);
    defer {
        var it = replaced.keyIterator();
        while (it.next()) |k| allocator.free(k.*);
        replaced.deinit();
    }
    for (files) |f| {
        if (!layer_stage.isRerounded(f)) continue;
        var h = try trunk_from.readHeader(allocator, io, dir, f);
        defer h.parsed.deinit();
        var it = h.root.iterator();
        while (it.next()) |e| {
            if (std.mem.eql(u8, e.key_ptr.*, "__metadata__")) continue;
            const g = try replaced.getOrPut(e.key_ptr.*);
            if (!g.found_existing) g.key_ptr.* = try allocator.dupe(u8, e.key_ptr.*);
        }
    }
    var rewritten: usize = 0;
    for (files) |f| {
        if (layer_stage.isRerounded(f)) continue;
        const dropped = try trunk_from.rewriteWithout(allocator, io, dir, f, &replaced, struct {
            fn drop(set: *const std.StringHashMap(void), name: []const u8) bool {
                return set.contains(name);
            }
        }.drop);
        if (dropped > 0) rewritten += 1;
    }
    return rewritten;
}

fn writeProgress(allocator: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, p: Progress) !void {
    const text = try std.json.Stringify.valueAlloc(allocator, p, .{});
    defer allocator.free(text);
    try dir.writeFile(io, .{ .sub_path = ".convert-progress.tmp", .data = text });
    try dir.rename(".convert-progress.tmp", dir, progress_name, io);
}

fn dirIsEmpty(io: std.Io, dir: std.Io.Dir) !bool {
    var it = dir.iterate();
    return (try it.next(io)) == null;
}

fn safetensorsFiles(allocator: std.mem.Allocator, io: std.Io, dir: std.Io.Dir) ![][]u8 {
    var names = std.ArrayList([]u8).empty;
    errdefer {
        for (names.items) |n| allocator.free(n);
        names.deinit(allocator);
    }
    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        if (entry.kind != .file or entry.name[0] == '.' or !std.mem.endsWith(u8, entry.name, ".safetensors")) continue;
        try names.ensureUnusedCapacity(allocator, 1);
        names.appendAssumeCapacity(try allocator.dupe(u8, entry.name));
    }
    std.mem.sortUnstable([]u8, names.items, {}, struct {
        fn lt(_: void, a: []u8, b: []u8) bool {
            return std.mem.lessThan(u8, a, b);
        }
    }.lt);
    return names.toOwnedSlice(allocator);
}

pub fn indexOfDir(allocator: std.mem.Allocator, io: std.Io, dir: std.Io.Dir) ![]u8 {
    const files = try safetensorsFiles(allocator, io, dir);
    defer {
        for (files) |f| allocator.free(f);
        allocator.free(files);
    }
    var entries = std.ArrayList(pack.IndexEntry).empty;
    defer {
        for (entries.items) |e| {
            allocator.free(e.tensor);
            allocator.free(e.file);
        }
        entries.deinit(allocator);
    }
    var total: u64 = 0;
    for (files) |name| {
        var f = try dir.openFile(io, name, .{});
        defer f.close(io);
        var len_buf: [8]u8 = undefined;
        if (try f.readPositionalAll(io, &len_buf, 0) != 8) return error.TruncatedSafetensors;
        const header_len = std.mem.readInt(u64, &len_buf, .little);
        const stat = try f.stat(io);
        if (stat.size < 8 or header_len > stat.size - 8) return error.TruncatedSafetensors;
        total += stat.size - 8 - header_len;
        const header = try allocator.alloc(u8, header_len);
        defer allocator.free(header);
        if (try f.readPositionalAll(io, header, 8) != header_len) return error.TruncatedSafetensors;
        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, header, .{});
        defer parsed.deinit();
        if (std.meta.activeTag(parsed.value) != .object) return error.BadSafetensorsHeader;
        var it = parsed.value.object.iterator();
        while (it.next()) |e| {
            if (std.mem.eql(u8, e.key_ptr.*, "__metadata__")) continue;
            const t = try allocator.dupe(u8, e.key_ptr.*);
            errdefer allocator.free(t);
            const fl = try allocator.dupe(u8, name);
            errdefer allocator.free(fl);
            try entries.append(allocator, .{ .tensor = t, .file = fl });
        }
    }
    return pack.buildIndex(allocator, entries.items, total);
}

pub fn run(
    allocator: std.mem.Allocator,
    io: std.Io,
    opts: Options,
    calibrator: ?Calibrator,
    sink: ?Sink,
) !Summary {
    const prev_i8 = pair_search.getI8Aware();
    if (opts.pair1_i8_aware) |m| pair_search.setI8Aware(m);
    defer pair_search.setI8Aware(prev_i8);
    const cwd = std.Io.Dir.cwd();
    var src_dir = try cwd.openDir(io, opts.model_dir, .{ .iterate = true });
    defer src_dir.close(io);
    const arch = try source.identifySourceDir(allocator, io, src_dir);
    if (arch != .qwen4_exp) return error.ArchitectureNotConvertible;
    switch (opts.trunk) {
        .stored => if (opts.trunk_from == null) return error.TrunkFromMissing,
        .rtn => if (opts.trunk_from != null) return error.TrunkModeConflict,
        .gptq => if (calibrator == null) return error.TrunkNeedsCalibration,
        .stq => return error.TrunkModeConflict,
    }
    if (opts.trunk_from != null and (opts.trunk_bits != null or opts.trunk_group != null)) return error.TrunkWidthConflict;
    if (opts.target_in_run and opts.target_boundaries != null) return error.TargetConflict;
    if (opts.target_in_run and calibrator == null) return error.TargetNeedsCalibration;
    var trunk_bits = opts.trunk_bits orelse arch.defaultTrunkBits();
    var trunk_group = opts.trunk_group orelse arch.defaultTrunkGroup();
    if (opts.trunk == .gptq and opts.trunk_from == null and !gptqRounds(trunk_bits, &.{})) return error.TrunkBitsUnsupported;

    var src = try source.SafetensorsSource.open(allocator, io, src_dir);
    defer src.deinit();
    const config_json = try src_dir.readFileAlloc(io, "config.json", allocator, .limited(16 << 20));
    defer allocator.free(config_json);
    const geom = try readGeometry(allocator, config_json, &src);

    var ceiling = opts.rate;
    if (!encode.runnableRate(opts.rate) or !encode.searchable(opts.dec, opts.rate)) return error.RateUnsupported;
    if (!encode.validPinPass(opts.pin_pass)) return error.PinPassUnsupported;
    const perms = try allocator.alloc(?[]const u32, geom.layers);
    defer allocator.free(perms);
    @memset(perms, null);
    defer for (perms) |p| if (p) |v| allocator.free(v);
    if (opts.plan) |plan| {
        if (plan.layers.len != geom.layers) return error.RateUnsupported;
        for (0..geom.layers) |l| {
            const classes = plan.classes(@intCast(l)) orelse continue;
            for (classes) |c| for ([2]format.Rate{ c.gate_up, c.down }) |r| {
                if (!encode.runnableRate(r) or !encode.searchable(opts.dec, r)) return error.RateUnsupported;
            };
            perms[l] = try rate_plan.permutation(allocator, classes);
        }
        ceiling.n = @max(ceiling.n, plan.widest.n);
    }

    var served: ?trunk_from.Served = null;
    defer if (served) |*v| v.deinit();
    if (opts.trunk_from) |path| {
        var from = try cwd.openDir(io, path, .{ .iterate = true });
        defer from.close(io);
        served = try trunk_from.read(allocator, io, from);
        try trunk_from.refuseRateGrouped(allocator, io, from, served.?.config);
        if (opts.trunk == .gptq and !gptqRounds(served.?.bits, served.?.overrides)) return error.TrunkBitsUnsupported;
    }
    {
        var existing = if (opts.resuming) cwd.openDir(io, opts.out_dir, .{ .iterate = true }) catch null else null;
        defer if (existing) |*d| d.close(io);
        // Pre-open check before writing anything; when resuming with a calibrator whose `ready` needs `prepare`,
        // a second pre-loop check right after `calibrator.prepare` verifies layers that lack a saved boundary.
        try checkLayerInputs(allocator, io, opts, &src, geom.layers, existing, null, sink);
    }

    var out = try pack.openOutputDir(io, opts.out_dir, opts.resuming);
    defer out.close(io);

    const key = try policyKey(allocator, opts, trunk_bits, trunk_group);
    defer allocator.free(key);
    var progress = Progress{ .policy = key };
    var stored_overrides: ?std.json.Parsed(Progress) = null;
    defer if (stored_overrides) |p| p.deinit();
    if (opts.resuming) {
        const raw = out.readFileAlloc(io, progress_name, allocator, .limited(16 << 20)) catch return error.ResumeNothingToResume;
        defer allocator.free(raw);
        const parsed = std.json.parseFromSlice(Progress, allocator, raw, .{ .allocate = .alloc_always }) catch return error.ResumeNothingToResume;
        errdefer parsed.deinit();
        if (!std.mem.eql(u8, parsed.value.policy, key)) return error.ResumePolicyMismatch;
        stored_overrides = parsed;
        progress = parsed.value;
        progress.policy = key;
    } else {
        try writeProgress(allocator, io, out, progress);
    }

    var summary = Summary{};
    var overrides = std.ArrayList(pack.Override).empty;
    defer {
        for (overrides.items) |o| allocator.free(o.base);
        overrides.deinit(allocator);
    }
    var ngram_spec: ?pack.NgramSpec = null;

    if (opts.trunk_from) |path| {
        var from = try cwd.openDir(io, path, .{ .iterate = true });
        defer from.close(io);
        const sv = &served.?;
        if (!progress.trunk_done) {
            say(sink, "trunk: copying the non-expert shards of {s}", .{path});
            const copied = try trunk_from.copy(allocator, io, from, out, perms, sv.ngram != null and !sv.ngram.?.in_safetensors, opts.trunk == .gptq);
            say(sink, "trunk: {d} shards copied", .{copied});
            progress.trunk_done = true;
            progress.ngram_done = true;
            progress.ngram_present = sv.ngram != null;
            try writeProgress(allocator, io, out, progress);
        }
        trunk_bits = sv.bits;
        trunk_group = sv.group;
        for (sv.overrides) |o| {
            const base = try allocator.dupe(u8, o.base);
            errdefer allocator.free(base);
            try overrides.append(allocator, .{ .base = base, .bits = o.bits, .group = o.group });
        }
    } else if (!progress.trunk_done) {
        say(sink, "trunk: writing affine {d}-bit shards", .{trunk_bits});
        var trunk = try writeQwenTrunk(allocator, io, out, &src, trunk_bits, trunk_group, perms);
        defer trunk.deinit();
        const stored = try allocator.alloc(OverrideJson, trunk.overrides.items.len);
        defer allocator.free(stored);
        for (trunk.overrides.items, stored) |o, *dst| dst.* = .{ .base = o.base, .bits = o.bits, .group = o.group };
        progress.overrides = stored;
        progress.trunk_done = true;
        try writeProgress(allocator, io, out, progress);
        for (trunk.overrides.items) |o| {
            try overrides.ensureUnusedCapacity(allocator, 1);
            overrides.appendAssumeCapacity(.{ .base = try allocator.dupe(u8, o.base), .bits = o.bits, .group = o.group });
        }
    } else {
        for (progress.overrides) |o| {
            try overrides.ensureUnusedCapacity(allocator, 1);
            overrides.appendAssumeCapacity(.{ .base = try allocator.dupe(u8, o.base), .bits = o.bits, .group = o.group });
        }
    }

    if (!progress.ngram_done) {
        say(sink, "n-gram table: preserving original BF16 safetensors shards", .{});
        const result = try writeNgramShards(allocator, io, src_dir, out, &src);
        progress.ngram_present = result != null;
        progress.ngram_done = true;
        const carried = try allocator.alloc(OverrideJson, overrides.items.len);
        defer allocator.free(carried);
        for (overrides.items, carried) |o, *dst| dst.* = .{ .base = o.base, .bits = o.bits, .group = o.group };
        progress.overrides = carried;
        try writeProgress(allocator, io, out, progress);
    }
    if (progress.ngram_present) ngram_spec = if (served) |sv| sv.ngram else .{ .bits = 16, .group = 0, .in_safetensors = true };

    var k_buf: [16]u8 = undefined;
    const k_text = ceiling.kText(&k_buf);
    var tok_buf: [24]u8 = undefined;
    var rows_buf: [24]u8 = undefined;
    var pin_buf: [16]u8 = undefined;
    var provenance_buf: [7][2][]const u8 = .{
        .{ "encoder", opts.version },
        .{ "quantizer", "ldlq-rotated" },
        .{ "global_scale_search", "on" },
        .{ "calib_sha256", opts.calib_sha256 },
        .{ "calib_tokens", try std.fmt.bufPrint(&tok_buf, "{d}", .{opts.calib_tokens}) },
        .{ "hessian_min_rows", try std.fmt.bufPrint(&rows_buf, "{d}", .{opts.min_rows}) },
        undefined,
    };
    var provenance_len: usize = 6;
    if (opts.pin_pass != encode.full_pin_pass) {
        provenance_buf[provenance_len] = .{ "pin_pass", try std.fmt.bufPrint(&pin_buf, "{d}", .{opts.pin_pass}) };
        provenance_len += 1;
    }
    const policy = convert.Policy{ .rate = opts.rate, .dec = opts.dec, .min_rows = opts.min_rows, .batch = opts.batch, .factor_precision = opts.factor_precision, .pin_pass = opts.pin_pass, .provenance = provenance_buf[0..provenance_len] };
    const geometry = convert.Geometry{ .experts = geom.experts, .hidden = geom.hidden, .inter = geom.inter };

    var out_abs_buf: [std.fs.max_path_bytes]u8 = undefined;
    const out_abs = out_abs_buf[0..try out.realPath(io, &out_abs_buf)];
    const kinds = try layerKinds(allocator, config_json, geom.layers);
    defer allocator.free(kinds);
    if (calibrator) |c| {
        try c.prepare(c.ctx, .{
            .pack_dir = out,
            .pack_abs = out_abs,
            .source_dir_abs = opts.model_dir,
            .source_config = config_json,
            .geom = .{ .experts = geom.experts, .hidden = geom.hidden, .inter = geom.inter },
            .layers = geom.layers,
            .layer_full = kinds,
            .ple_layer = geom.ple_layer,
            .rate = ceiling,
            .dec = opts.dec,
            .trunk_bits = trunk_bits,
            .trunk_group = trunk_group,
            .overrides = overrides.items,
            .ngram = ngram_spec,
            .eq = pack.expertQuant(opts.dec, k_text, &.{}),
            .perms = perms,
            .target_boundaries = opts.target_boundaries,
            .target_in_run = opts.target_in_run,
            .trunk_gptq = opts.trunk == .gptq,
        });
        if (opts.resuming) try checkLayerInputs(allocator, io, opts, &src, geom.layers, out, calibrator, sink);
    }

    var layer: u32 = 0;
    var any_experts = false;
    while (layer < geom.layers) : (layer += 1) {
        var kb: [128]u8 = undefined;
        const probe = try std.fmt.bufPrint(&kb, "model.language_model.layers.{d}.mlp.experts.gate_up_proj", .{layer});
        if (!src.tensors.contains(probe)) continue;
        any_experts = true;
        var name_buf: [64]u8 = undefined;
        const name = try shard.shardFileName(&name_buf, layer);
        const hidden_ready = if (calibrator) |c| c.ready(c.ctx, layer, layer + 1 == geom.layers) else true;
        if (hidden_ready and layerKept(allocator, io, out, opts.trunk, geom.layers, layer)) {
            summary.layers_reused += 1;
            if (calibrator) |c| try c.done(c.ctx, layer, false, true);
            say(sink, "layer {d}: reused", .{layer});
            continue;
        }
        out.deleteFile(io, name) catch {};
        const trace_on = timeline.enabled();
        const layer_i32: i32 = @intCast(layer);
        const layer_scope = stages_mod.LayerScope.enter(layer_i32);
        defer layer_scope.exit();
        const layer_ts_ns: u64 = if (trace_on) timeline.nowNs() else 0;
        const begin_at = stages_mod.nowNs();
        const hs = if (calibrator) |c| try c.begin(c.ctx, layer, false) else null;
        const convert_at = stages_mod.nowNs();
        var layer_policy = policy;
        layer_policy.classes = if (opts.plan) |p| p.classes(layer) else null;
        layer_policy.target = opts.target_boundaries != null or opts.target_in_run;
        // Overlap host prep 3 units ahead when not in compensated-target mode; shard write stays
        // synchronous (`async_writer == null`) because `calibrator.done` advances over the written shard.
        layer_policy.double_buffer = !layer_policy.target;
        var lf: ?fisher.LayerFisher = null;
        defer if (lf) |*f| f.deinit();
        if (opts.fisher_dir) |dir| {
            lf = try fisher.loadLayer(allocator, io, dir, layer, geom.experts, geom.hidden, geom.inter);
            layer_policy.fisher = &lf.?;
            layer_policy.fisher_config = opts.fisher_config;
        }
        const stats = try convert.convertQwenLayer(allocator, io, out, &src, layer, false, geometry, layer_policy, hs);
        const convert_done = stages_mod.nowNs();
        summary.layers_written += 1;
        summary.gate_up_identity += stats.gate_up_identity;
        summary.down_identity += stats.down_identity;
        say(sink, "layer {d}: written (identity Hessian: {d} gate/up, {d} down of {d} experts)", .{ layer, stats.gate_up_identity, stats.down_identity, stats.experts });
        var label_buf: [32]u8 = undefined;
        sayStages(sink, std.fmt.bufPrint(&label_buf, "layer {d}", .{layer}) catch "layer", &stats.stages);
        sayFactor(sink, layer, policy.factor_precision, &stats);
        const adv_ts_ns: u64 = if (trace_on and calibrator != null) timeline.nowNs() else 0;
        const advance_at = stages_mod.nowNs();
        if (calibrator) |c| try c.done(c.ctx, layer, false, false);
        const advance_done = stages_mod.nowNs();
        const advance_ns = advance_done - advance_at;
        say(sink, "layer {d}: capture {d:.1}s, convert {d:.1}s, advance {d:.1}s", .{
            layer,
            @as(f64, @floatFromInt(convert_at - begin_at)) / 1e9,
            @as(f64, @floatFromInt(convert_done - convert_at)) / 1e9,
            @as(f64, @floatFromInt(advance_ns)) / 1e9,
        });
        if (trace_on) {
            const end_ts_ns = timeline.nowNs();
            if (calibrator != null) {
                timeline.recordBentoCaptureAdvance(layer_i32, adv_ts_ns, end_ts_ns -| adv_ts_ns, 0);
            }
            var gpu_peak_bytes: u64 = 0;
            if (metal_ctx.default()) |ctx| {
                gpu_peak_bytes = ctx.peakAllocatedBytes();
                const snap = ctx.pool.snapshot();
                timeline.recordBentoPool(end_ts_ns, layer_i32, snap.live_bytes, snap.peak_bytes, snap.cached_bytes, snap.quarantined_count);
            } else |_| {}
            timeline.recordBentoLayer(
                layer_i32,
                layer_ts_ns,
                end_ts_ns -| layer_ts_ns,
                stats.factor_gate_up_ns,
                stats.factor_down_ns,
                stats.factor_retries,
                stats.factor_fallbacks,
                advance_ns,
                gpu_peak_bytes,
            );
        }
        if (metal_ctx.default()) |ctx| {
            if (opts.layer_cooldown != 0) ctx.sync() catch {};
            ctx.drainPool();
        } else |_| {}
        rest(sink, layer, opts.layer_cooldown, sleepSeconds);
    }
    if (!any_experts) return error.SourceHasNoExperts;

    if (geom.mtp) {
        var name_buf: [64]u8 = undefined;
        const name = try shard.mtpShardFileName(&name_buf, 0);
        if (!layerShardComplete(allocator, io, out, name, shard.mtp_prefix, 0)) {
            out.deleteFile(io, name) catch {};
            const trace_on = timeline.enabled();
            const mtp_layer: i32 = -1;
            const layer_scope = stages_mod.LayerScope.enter(mtp_layer);
            defer layer_scope.exit();
            const mtp_ts_ns: u64 = if (trace_on) timeline.nowNs() else 0;
            const hs = if (calibrator) |c| try c.begin(c.ctx, 0, true) else null;
            const stats = try convert.convertQwenLayer(allocator, io, out, &src, 0, true, geometry, policy, hs);
            summary.mtp_written = true;
            summary.gate_up_identity += stats.gate_up_identity;
            summary.down_identity += stats.down_identity;
            say(sink, "mtp: written (identity Hessian: {d} gate/up, {d} down of {d} experts)", .{ stats.gate_up_identity, stats.down_identity, stats.experts });
            sayStages(sink, "mtp", &stats.stages);
            if (trace_on) {
                const end_ts_ns = timeline.nowNs();
                var gpu_peak_bytes: u64 = 0;
                if (metal_ctx.default()) |ctx| {
                    gpu_peak_bytes = ctx.peakAllocatedBytes();
                    const snap = ctx.pool.snapshot();
                    timeline.recordBentoPool(end_ts_ns, mtp_layer, snap.live_bytes, snap.peak_bytes, snap.cached_bytes, snap.quarantined_count);
                } else |_| {}
                timeline.recordBentoLayer(
                    mtp_layer,
                    mtp_ts_ns,
                    end_ts_ns -| mtp_ts_ns,
                    stats.factor_gate_up_ns,
                    stats.factor_down_ns,
                    stats.factor_retries,
                    stats.factor_fallbacks,
                    0,
                    gpu_peak_bytes,
                );
            }
        }
    }

    if (opts.trunk == .gptq) {
        _ = out.statFile(io, trunk_mod.head_shard, .{}) catch return error.TrunkHeadMissing;
        const rewritten = try dropRerounded(allocator, io, out);
        say(sink, "trunk: re-rounded linears replace the base trunk's in {d} shards", .{rewritten});
    }
    const sidecars = try pack.copySidecars(allocator, io, src_dir, out);
    say(sink, "sidecars: {d} files copied", .{sidecars});
    const index = try indexOfDir(allocator, io, out);
    defer allocator.free(index);
    try out.writeFile(io, .{ .sub_path = ".model.safetensors.index.json.tmp", .data = index });
    try out.rename(".model.safetensors.index.json.tmp", out, "model.safetensors.index.json", io);

    // The shards' keys, then the ones that describe the whole pack.
    var extra = std.ArrayList([2][]const u8).empty;
    defer extra.deinit(allocator);
    try extra.appendSlice(allocator, provenance_buf[0..provenance_len]);
    if (opts.plan) |p| try extra.append(allocator, .{ "rate_plan_sha256", &p.sha256 });
    if (opts.fisher_dir != null) try extra.append(allocator, .{ "out_scales_mode", "fisher" });
    if (opts.target_boundaries != null or opts.target_in_run) try extra.append(allocator, .{ "target", "compensated" });
    if (opts.trunk == .gptq) try extra.append(allocator, .{ "trunk", "gptq" });
    const base_config = if (served) |sv| sv.config else config_json;
    const config = try pack.buildConfig(allocator, base_config, trunk_bits, trunk_group, overrides.items, ngram_spec, pack.expertQuant(opts.dec, k_text, extra.items));
    defer allocator.free(config);
    try out.writeFile(io, .{ .sub_path = ".config.json.tmp", .data = config });
    try out.rename(".config.json.tmp", out, "config.json", io);
    if (calibrator) |c| c.finish(c.ctx);
    out.deleteFile(io, progress_name) catch {};
    out.deleteTree(io, ".capture") catch {};
    say(sink, "pack complete", .{});
    return summary;
}

const Poison = struct {
    child: std.mem.Allocator,

    fn allocator(self: *Poison) std.mem.Allocator {
        return .{ .ptr = self, .vtable = &.{ .alloc = alloc, .resize = resize, .remap = remap, .free = free } };
    }

    fn alloc(ctx: *anyopaque, len: usize, alignment: std.mem.Alignment, ret_addr: usize) ?[*]u8 {
        const self: *Poison = @ptrCast(@alignCast(ctx));
        return self.child.vtable.alloc(self.child.ptr, len, alignment, ret_addr);
    }

    fn resize(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) bool {
        const self: *Poison = @ptrCast(@alignCast(ctx));
        return self.child.vtable.resize(self.child.ptr, memory, alignment, new_len, ret_addr);
    }

    fn remap(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) ?[*]u8 {
        const self: *Poison = @ptrCast(@alignCast(ctx));
        return self.child.vtable.remap(self.child.ptr, memory, alignment, new_len, ret_addr);
    }

    fn free(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, ret_addr: usize) void {
        const self: *Poison = @ptrCast(@alignCast(ctx));
        @memset(memory, 1);
        self.child.vtable.free(self.child.ptr, memory, alignment, ret_addr);
    }
};

const Fake = struct {
    begun: std.ArrayList(u32) = .empty,
    kinds: std.ArrayList(bool) = .empty,
    info: ?Info = null,
    fail_on: ?u32 = null,
    /// Info.perms as prepare saw it: the slices live only for the run.
    perms: std.ArrayList(?[]u32) = .empty,
    /// What a re-rounded trunk leaves in the pack: a shard per layer from `begin`, the head from the last layer's
    /// advance.
    write_trunk: bool = false,
    write_head: bool = false,
    not_ready_layer: ?u32 = null,

    fn begin(ctx: *anyopaque, layer: u32, mtp: bool) anyerror!?convert.HessianSource {
        const self: *Fake = @ptrCast(@alignCast(ctx));
        if (mtp) return null;
        if (self.fail_on) |f| if (f == layer) return error.InjectedFailure;
        try self.begun.append(std.testing.allocator, layer);
        try self.kinds.append(std.testing.allocator, self.info.?.layer_full[layer]);
        if (self.write_trunk) {
            var name_buf: [64]u8 = undefined;
            try self.rerounded(try trunk_mod.shardName(&name_buf, layer));
        }
        return null;
    }

    fn rerounded(self: *Fake, name: []const u8) !void {
        var b = pack.ShardBuilder.init(std.testing.allocator);
        defer b.deinit();
        var tensor_buf: [96]u8 = undefined;
        try b.add(try std.fmt.bufPrint(&tensor_buf, "language_model.model.{s}.weight", .{name}), "BF16", &.{1}, &.{ 0, 0 });
        try b.flush(std.testing.io, self.info.?.pack_dir, name, &.{.{ "format", "mlx" }});
    }

    fn done(ctx: *anyopaque, layer: u32, mtp: bool, reused: bool) anyerror!void {
        const self: *Fake = @ptrCast(@alignCast(ctx));
        if (self.write_head and !mtp and !reused and layer + 1 == self.info.?.layers) try self.rerounded(trunk_mod.head_shard);
    }

    fn prepare(ctx: *anyopaque, info: Info) anyerror!void {
        const self: *Fake = @ptrCast(@alignCast(ctx));
        self.info = info;
        for (info.perms) |p| {
            const owned = if (p) |v| try std.testing.allocator.dupe(u32, v) else null;
            errdefer if (owned) |o| std.testing.allocator.free(o);
            try self.perms.append(std.testing.allocator, owned);
        }
    }

    fn ready(ctx: *anyopaque, layer: u32, _: bool) bool {
        const self: *Fake = @ptrCast(@alignCast(ctx));
        return if (self.not_ready_layer) |l| l != layer else true;
    }

    fn finish(_: *anyopaque) void {}

    fn deinit(self: *Fake) void {
        self.begun.deinit(std.testing.allocator);
        self.kinds.deinit(std.testing.allocator);
        for (self.perms.items) |p| if (p) |v| std.testing.allocator.free(v);
        self.perms.deinit(std.testing.allocator);
    }

    fn calibrator(self: *Fake) Calibrator {
        return .{ .ctx = self, .prepare = prepare, .ready = ready, .begin = begin, .done = done, .finish = finish };
    }
};

pub fn writeTinySource(allocator: std.mem.Allocator, io: std.Io, dir: std.Io.Dir) !void {
    const cfg =
        \\{"model_type":"qwen4_exp","text_config":{"model_type":"qwen4_exp_text","num_hidden_layers":2,"num_experts":2,"hidden_size":128,"moe_intermediate_size":128,"mtp_num_hidden_layers":1,"layer_types":["full_attention","linear_attention"]}}
    ;
    try dir.writeFile(io, .{ .sub_path = "config.json", .data = cfg });
    try dir.writeFile(io, .{ .sub_path = "tokenizer.json", .data = "{}" });
    const specs = [_]pack.fixture.Spec{
        .{ .name = "model.language_model.embed_tokens.weight", .dtype = "BF16", .shape = &.{ 64, 128 } },
        .{ .name = "model.language_model.layers.0.self_attn.q_proj.weight", .dtype = "BF16", .shape = &.{ 128, 128 } },
        .{ .name = "model.language_model.layers.0.mlp.gate.weight", .dtype = "BF16", .shape = &.{ 2, 128 } },
        .{ .name = "model.language_model.layers.1.mlp.gate.weight", .dtype = "BF16", .shape = &.{ 2, 128 } },
        .{ .name = "model.language_model.layers.0.mlp.experts.gate_up_proj", .dtype = "BF16", .shape = &.{ 2, 256, 128 } },
        .{ .name = "model.language_model.layers.0.mlp.experts.down_proj", .dtype = "BF16", .shape = &.{ 2, 128, 128 } },
        .{ .name = "model.language_model.layers.1.mlp.experts.gate_up_proj", .dtype = "BF16", .shape = &.{ 2, 256, 128 } },
        .{ .name = "model.language_model.layers.1.mlp.experts.down_proj", .dtype = "BF16", .shape = &.{ 2, 128, 128 } },
        .{ .name = "mtp.layers.0.mlp.experts.gate_up_proj", .dtype = "BF16", .shape = &.{ 2, 256, 128 } },
        .{ .name = "mtp.layers.0.mlp.experts.down_proj", .dtype = "BF16", .shape = &.{ 2, 128, 128 } },
        .{ .name = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight", .dtype = "BF16", .shape = &.{ 8, 64 } },
        .{ .name = "lm_head.weight", .dtype = "BF16", .shape = &.{ 64, 128 } },
    };
    try pack.fixture.write(allocator, io, dir, &specs);
}

fn readShard(allocator: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, name: []const u8) !st.File {
    const raw = try dir.readFileAlloc(io, name, allocator, .limited(64 << 20));
    defer allocator.free(raw);
    return st.parse(allocator, raw);
}

pub fn tinyOptions(model_dir: []const u8, out_dir: []const u8, again: bool) Options {
    return .{
        .model_dir = model_dir,
        .out_dir = out_dir,
        .rate = .{ .n = 32 },
        .dec = .{ .codebook = .spec1, .window = .w12, .table = api.codebook_tables.indexOf("spec1-w15") },
        .calib_sha256 = "abc123",
        .calib_tokens = 4096,
        .resuming = again,
        .version = "sushi-encoder-test",
        .trunk = .rtn,
        .pin_pass = encode.full_pin_pass,
    };
}

pub fn tmpPath(allocator: std.mem.Allocator, tmp: *std.testing.TmpDir, sub: []const u8) ![]u8 {
    const io = std.testing.io;
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const n = try tmp.dir.realPath(io, &buf);
    return std.fmt.allocPrint(allocator, "{s}/{s}", .{ buf[0..n], sub });
}

test "driver: an index over a shard whose header is not an object is refused" {
    const t = std.testing;
    const io = t.io;
    var tmp = t.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const header = "[]";
    var bytes: [8 + header.len]u8 = undefined;
    std.mem.writeInt(u64, bytes[0..8], header.len, .little);
    @memcpy(bytes[8..], header);
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = &bytes });
    try expectError(error.BadSafetensorsHeader, indexOfDir(t.allocator, io, tmp.dir));
}

test "driver: an index over a shard whose header length runs past the file is refused" {
    const t = std.testing;
    const io = t.io;
    var tmp = t.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    // The header length says 4096 bytes, but the shard holds only the length word.
    var len_buf: [8]u8 = undefined;
    std.mem.writeInt(u64, &len_buf, 4096, .little);
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = &len_buf });
    try expectError(error.TruncatedSafetensors, indexOfDir(t.allocator, io, tmp.dir));
}

test "driver: a tiny Qwen source becomes a complete pack, and a second run into it is refused" {
    try metal_ctx.requireGpu();
    const t = std.testing;
    const io = t.io;
    var work = t.tmpDir(.{});
    defer work.cleanup();
    try work.dir.createDirPath(io, "src");
    var src_dir = try work.dir.openDir(io, "src", .{});
    defer src_dir.close(io);
    try writeTinySource(t.allocator, io, src_dir);
    const model = try tmpPath(t.allocator, &work, "src");
    defer t.allocator.free(model);
    const out_path = try tmpPath(t.allocator, &work, "pack");
    defer t.allocator.free(out_path);

    var fake = Fake{};
    defer fake.deinit();
    const summary = try run(t.allocator, io, tinyOptions(model, out_path, false), fake.calibrator(), null);
    try t.expectEqual(@as(usize, 2), summary.layers_written);
    try t.expect(summary.mtp_written);
    try t.expectEqualSlices(u32, &.{ 0, 1 }, fake.begun.items);

    var pack_dir = try work.dir.openDir(io, "pack", .{ .iterate = true });
    defer pack_dir.close(io);
    for ([_][]const u8{ "config.json", "model.safetensors.index.json", "layer-0.safetensors", "layer-1.safetensors", "mtp-0.safetensors", "ngram-00000.safetensors", "tokenizer.json", "model-trunk-00000.safetensors" }) |n| {
        try pack_dir.access(io, n, .{});
    }
    try expectError(error.FileNotFound, pack_dir.access(io, "ngram_table.bin", .{}));
    try expectError(error.FileNotFound, pack_dir.access(io, progress_name, .{}));

    const cfg_raw = try pack_dir.readFileAlloc(io, "config.json", t.allocator, .limited(1 << 20));
    defer t.allocator.free(cfg_raw);
    const cfg = try std.json.parseFromSlice(std.json.Value, t.allocator, cfg_raw, .{});
    defer cfg.deinit();
    try t.expect(cfg.value.object.get("ngram_table") == null);
    const parsed = try api.parseExpertQuant(cfg.value.object);
    try t.expectEqual(@as(u32, 32), parsed.rate.n);
    try t.expectEqual(format.Window.w12, parsed.window);
    try t.expectEqualStrings("sushi-encoder-test", cfg.value.object.get("expert_quant").?.object.get("encoder").?.string);

    const idx_raw = try pack_dir.readFileAlloc(io, "model.safetensors.index.json", t.allocator, .limited(1 << 20));
    defer t.allocator.free(idx_raw);
    const idx = try std.json.parseFromSlice(std.json.Value, t.allocator, idx_raw, .{});
    defer idx.deinit();
    const wm = idx.value.object.get("weight_map").?.object;
    try t.expectEqualStrings("ngram-00000.safetensors", wm.get("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight").?.string);
    try t.expectEqualStrings("layer-1.safetensors", wm.get("language_model.model.layers.1.mlp.switch_mlp.up_proj.trellis").?.string);
    try t.expectEqualStrings("mtp-0.safetensors", wm.get("language_model.mtp.layers.0.mlp.switch_mlp.gate_proj.suh").?.string);
    try t.expect(wm.get("language_model.lm_head.scales") != null);

    try expectError(error.OutputNotEmpty, run(t.allocator, io, tinyOptions(model, out_path, false), null, null));
    try t.expect(cfg.value.object.get("expert_quant").?.object.get("pin_pass") == null);
    var shard_file = try readShard(t.allocator, io, pack_dir, "layer-0.safetensors");
    defer shard_file.deinit(t.allocator);
    try t.expect(shard_file.metadata.get("pin_pass") == null);
}

test "driver: the default pin pass is 64, stamped on the shards, and 128 is the unstamped full search" {
    try std.testing.expectEqual(@as(u32, 64), (Options{ .model_dir = "", .out_dir = "", .rate = .{ .n = 32 }, .dec = .{ .codebook = .spec1, .window = .w15, .table = api.codebook_tables.indexOf("spec1-w15") }, .version = "" }).pin_pass);
    try std.testing.expectEqual(@as(u32, 64), (convert.Policy{ .rate = .{ .n = 32 }, .dec = .{ .codebook = .spec1, .window = .w15, .table = api.codebook_tables.indexOf("spec1-w15") } }).pin_pass);
}

test "driver: a shortened pin pass is stamped on its shards and config, and a resume at any other refuses" {
    const t = std.testing;
    const io = t.io;
    var work = t.tmpDir(.{});
    defer work.cleanup();
    try work.dir.createDirPath(io, "src");
    var src_dir = try work.dir.openDir(io, "src", .{});
    defer src_dir.close(io);
    try writeTinySource(t.allocator, io, src_dir);
    const model = try tmpPath(t.allocator, &work, "src");
    defer t.allocator.free(model);
    const out_path = try tmpPath(t.allocator, &work, "pack");
    defer t.allocator.free(out_path);

    var bad = tinyOptions(model, out_path, false);
    bad.pin_pass = 24;
    try expectError(error.PinPassUnsupported, run(t.allocator, io, bad, null, null));

    var pinned = tinyOptions(model, out_path, false);
    pinned.pin_pass = 64;
    var broken = Fake{ .fail_on = 1 };
    defer broken.deinit();
    try expectError(error.InjectedFailure, run(t.allocator, io, pinned, broken.calibrator(), null));
    try expectError(error.ResumePolicyMismatch, run(t.allocator, io, tinyOptions(model, out_path, true), null, null));
    var other = pinned;
    other.resuming = true;
    other.pin_pass = 32;
    try expectError(error.ResumePolicyMismatch, run(t.allocator, io, other, null, null));

    pinned.resuming = true;
    var fake = Fake{};
    defer fake.deinit();
    _ = try run(t.allocator, io, pinned, fake.calibrator(), null);
    var pack_dir = try work.dir.openDir(io, "pack", .{ .iterate = true });
    defer pack_dir.close(io);
    for ([_][]const u8{ "layer-0.safetensors", "layer-1.safetensors" }) |name| {
        var shard_file = try readShard(t.allocator, io, pack_dir, name);
        defer shard_file.deinit(t.allocator);
        try t.expectEqualStrings("64", shard_file.metadata.get("pin_pass").?);
    }
    const cfg_raw = try pack_dir.readFileAlloc(io, "config.json", t.allocator, .limited(1 << 20));
    defer t.allocator.free(cfg_raw);
    const cfg = try std.json.parseFromSlice(std.json.Value, t.allocator, cfg_raw, .{});
    defer cfg.deinit();
    try t.expectEqualStrings("64", cfg.value.object.get("expert_quant").?.object.get("pin_pass").?.string);
}

test "driver: a run that fails after layer 0 resumes at layer 1, and a changed policy refuses to resume" {
    try metal_ctx.requireGpu();
    const t = std.testing;
    const io = t.io;
    var work = t.tmpDir(.{});
    defer work.cleanup();
    try work.dir.createDirPath(io, "src");
    var src_dir = try work.dir.openDir(io, "src", .{});
    defer src_dir.close(io);
    try writeTinySource(t.allocator, io, src_dir);
    const model = try tmpPath(t.allocator, &work, "src");
    defer t.allocator.free(model);
    const out_path = try tmpPath(t.allocator, &work, "pack");
    defer t.allocator.free(out_path);

    var broken = Fake{ .fail_on = 1 };
    defer broken.deinit();
    try expectError(error.InjectedFailure, run(t.allocator, io, tinyOptions(model, out_path, false), broken.calibrator(), null));
    var pack_dir = try work.dir.openDir(io, "pack", .{ .iterate = true });
    defer pack_dir.close(io);
    try pack_dir.access(io, "layer-0.safetensors", .{});
    try expectError(error.FileNotFound, pack_dir.access(io, "config.json", .{}));
    try expectError(error.OutputNotEmpty, run(t.allocator, io, tinyOptions(model, out_path, false), null, null));

    var changed = tinyOptions(model, out_path, true);
    changed.rate = .{ .n = 48 };
    try expectError(error.ResumePolicyMismatch, run(t.allocator, io, changed, null, null));
    var gpu_factored = tinyOptions(model, out_path, true);
    gpu_factored.factor_precision = .f32;
    try expectError(error.ResumePolicyMismatch, run(t.allocator, io, gpu_factored, null, null));
    var shortened = tinyOptions(model, out_path, true);
    shortened.pin_pass = 64;
    try expectError(error.ResumePolicyMismatch, run(t.allocator, io, shortened, null, null));

    var fake = Fake{};
    defer fake.deinit();
    const summary = try run(t.allocator, io, tinyOptions(model, out_path, true), fake.calibrator(), null);
    try t.expectEqual(@as(usize, 1), summary.layers_written);
    try t.expectEqual(@as(usize, 1), summary.layers_reused);
    try t.expectEqualSlices(u32, &.{1}, fake.begun.items);
    try pack_dir.access(io, "config.json", .{});

    var empty = t.tmpDir(.{});
    defer empty.cleanup();
    const nothing = try tmpPath(t.allocator, &empty, "x");
    defer t.allocator.free(nothing);
    try empty.dir.createDirPath(io, "x");
    try empty.dir.writeFile(io, .{ .sub_path = "x/stray.txt", .data = "x" });
    try expectError(error.ResumeNothingToResume, run(t.allocator, io, tinyOptions(model, nothing, true), null, null));
}

test "driver: --resume into a missing or empty --out refuses with ResumeNothingToResume and creates nothing" {
    const t = std.testing;
    const io = t.io;
    var work = t.tmpDir(.{});
    defer work.cleanup();
    try work.dir.createDirPath(io, "src");
    var src_dir = try work.dir.openDir(io, "src", .{});
    defer src_dir.close(io);
    try writeTinySource(t.allocator, io, src_dir);
    const model = try tmpPath(t.allocator, &work, "src");
    defer t.allocator.free(model);

    // Missing --out directory must be refused without creating it.
    const missing = try tmpPath(t.allocator, &work, "missing-out");
    defer t.allocator.free(missing);
    try expectError(error.ResumeNothingToResume, run(t.allocator, io, tinyOptions(model, missing, true), null, null));
    try expectError(error.FileNotFound, work.dir.access(io, "missing-out", .{}));

    // Existing empty --out directory must be refused without writing progress state.
    try work.dir.createDirPath(io, "empty-out");
    const empty_out = try tmpPath(t.allocator, &work, "empty-out");
    defer t.allocator.free(empty_out);
    try expectError(error.ResumeNothingToResume, run(t.allocator, io, tinyOptions(model, empty_out, true), null, null));
    var od = try work.dir.openDir(io, "empty-out", .{ .iterate = true });
    defer od.close(io);
    try t.expect(try dirIsEmpty(io, od));
}

test "driver: the layer kinds a calibrator reads from Info outlive the call that prepared it" {
    try metal_ctx.requireGpu();
    const t = std.testing;
    const io = t.io;
    var work = t.tmpDir(.{});
    defer work.cleanup();
    try work.dir.createDirPath(io, "src");
    var src_dir = try work.dir.openDir(io, "src", .{});
    defer src_dir.close(io);
    try writeTinySource(t.allocator, io, src_dir);
    const model = try tmpPath(t.allocator, &work, "src");
    defer t.allocator.free(model);
    const out_path = try tmpPath(t.allocator, &work, "pack");
    defer t.allocator.free(out_path);

    var poison = Poison{ .child = t.allocator };
    var fake = Fake{};
    defer fake.deinit();
    _ = try run(poison.allocator(), io, tinyOptions(model, out_path, false), fake.calibrator(), null);
    try t.expectEqualSlices(bool, &.{ true, false }, fake.kinds.items);
}

fn tensorBytes(allocator: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, name: []const u8) ![]u8 {
    const idx_raw = try dir.readFileAlloc(io, "model.safetensors.index.json", allocator, .limited(1 << 20));
    defer allocator.free(idx_raw);
    const idx = try std.json.parseFromSlice(std.json.Value, allocator, idx_raw, .{});
    defer idx.deinit();
    const file = idx.value.object.get("weight_map").?.object.get(name).?.string;
    const raw = try dir.readFileAlloc(io, file, allocator, .limited(1 << 26));
    defer allocator.free(raw);
    const header_len = std.mem.readInt(u64, raw[0..8], .little);
    const header = try std.json.parseFromSlice(std.json.Value, allocator, raw[8..][0..header_len], .{});
    defer header.deinit();
    const offs = header.value.object.get(name).?.object.get("data_offsets").?.array.items;
    return allocator.dupe(u8, raw[8 + header_len ..][@intCast(offs[0].integer)..@intCast(offs[1].integer)]);
}

test "driver: a rate plan over another pack's trunk writes table-codebook rate groups, reorders the router and stamps the ceiling" {
    const t = std.testing;
    const io = t.io;
    var work = t.tmpDir(.{});
    defer work.cleanup();
    try work.dir.createDirPath(io, "src");
    var src_dir = try work.dir.openDir(io, "src", .{});
    defer src_dir.close(io);
    try writeTinySource(t.allocator, io, src_dir);
    const model = try tmpPath(t.allocator, &work, "src");
    defer t.allocator.free(model);
    const served_path = try tmpPath(t.allocator, &work, "served");
    defer t.allocator.free(served_path);
    _ = try run(t.allocator, io, tinyOptions(model, served_path, false), null, null);

    var plan = try rate_plan.parse(t.allocator,
        \\{"format":"exls-rate-plan-1","experts":2,"layers":{"0":{"gate_up":[2,3],"down":[2,2]}}}
    , 2, 2);
    defer plan.deinit();
    const out_path = try tmpPath(t.allocator, &work, "pack");
    defer t.allocator.free(out_path);
    var opts = tinyOptions(model, out_path, false);
    opts.dec = .{ .codebook = .spec1, .window = .w15, .table = api.codebook_tables.indexOf("spec1-w15") };
    opts.plan = &plan;
    opts.trunk_from = served_path;
    opts.trunk = .stored;
    var fake = Fake{};
    defer fake.deinit();
    _ = try run(t.allocator, io, opts, fake.calibrator(), null);
    try t.expectEqualSlices(u32, &.{ 1, 0 }, fake.perms.items[0].?);
    try t.expect(fake.perms.items[1] == null);
    try t.expectEqual(@as(u32, 48), fake.info.?.rate.n);

    var served = try work.dir.openDir(io, "served", .{});
    defer served.close(io);
    var out = try work.dir.openDir(io, "pack", .{});
    defer out.close(io);
    const cfg_raw = try out.readFileAlloc(io, "config.json", t.allocator, .limited(1 << 20));
    defer t.allocator.free(cfg_raw);
    const cfg = try std.json.parseFromSlice(std.json.Value, t.allocator, cfg_raw, .{});
    defer cfg.deinit();
    const spec = try api.parseExpertQuant(cfg.value.object);
    try t.expectEqual(@as(u32, 48), spec.rate.n);
    try t.expectEqual(opts.dec.table, spec.table);
    try t.expectEqualStrings(&plan.sha256, cfg.value.object.get("expert_quant").?.object.get("rate_plan_sha256").?.string);

    const router = "language_model.model.layers.0.mlp.gate.weight";
    const before = try tensorBytes(t.allocator, io, served, router);
    defer t.allocator.free(before);
    const after = try tensorBytes(t.allocator, io, out, router);
    defer t.allocator.free(after);
    try t.expectEqualSlices(u8, before[256..512], after[0..256]);
    try t.expectEqualSlices(u8, before[0..256], after[256..512]);
    for ([_][]const u8{ "language_model.model.layers.1.mlp.gate.weight", "language_model.lm_head.scales", "language_model.model.layers.0.self_attn.q_proj.weight" }) |name| {
        const a = try tensorBytes(t.allocator, io, served, name);
        defer t.allocator.free(a);
        const b = try tensorBytes(t.allocator, io, out, name);
        defer t.allocator.free(b);
        try t.expectEqualSlices(u8, a, b);
    }
    const g0 = try tensorBytes(t.allocator, io, out, "language_model.model.layers.0.mlp.switch_mlp.gate_proj.g0.trellis");
    defer t.allocator.free(g0);
    try t.expectEqual(@as(usize, 1 * 8 * 8 * 48 * 2), g0.len);
    const g1 = try tensorBytes(t.allocator, io, out, "language_model.model.layers.0.mlp.switch_mlp.down_proj.g1.trellis");
    defer t.allocator.free(g1);
    try t.expectEqual(@as(usize, 1 * 8 * 8 * 32 * 2), g1.len);
    const uniform = try tensorBytes(t.allocator, io, out, "language_model.model.layers.1.mlp.switch_mlp.up_proj.trellis");
    defer t.allocator.free(uniform);
    try t.expectEqual(@as(usize, 2 * 8 * 8 * 32 * 2), uniform.len);
}

test "driver: a rate plan over the trunk written from the source reorders the router into group order" {
    const t = std.testing;
    const io = t.io;
    var work = t.tmpDir(.{});
    defer work.cleanup();
    try work.dir.createDirPath(io, "src");
    var src_dir = try work.dir.openDir(io, "src", .{});
    defer src_dir.close(io);
    try writeTinySource(t.allocator, io, src_dir);
    const model = try tmpPath(t.allocator, &work, "src");
    defer t.allocator.free(model);
    const unplanned_path = try tmpPath(t.allocator, &work, "unplanned");
    defer t.allocator.free(unplanned_path);
    _ = try run(t.allocator, io, tinyOptions(model, unplanned_path, false), null, null);

    var plan = try rate_plan.parse(t.allocator,
        \\{"format":"exls-rate-plan-1","experts":2,"layers":{"0":{"gate_up":[2,3],"down":[2,2]}}}
    , 2, 2);
    defer plan.deinit();
    const out_path = try tmpPath(t.allocator, &work, "pack");
    defer t.allocator.free(out_path);
    var opts = tinyOptions(model, out_path, false);
    opts.dec = .{ .codebook = .spec1, .window = .w15, .table = api.codebook_tables.indexOf("spec1-w15") };
    opts.plan = &plan;
    var fake = Fake{};
    defer fake.deinit();
    _ = try run(t.allocator, io, opts, fake.calibrator(), null);
    try t.expectEqualSlices(u32, &.{ 1, 0 }, fake.perms.items[0].?);

    var unplanned = try work.dir.openDir(io, "unplanned", .{});
    defer unplanned.close(io);
    var out = try work.dir.openDir(io, "pack", .{});
    defer out.close(io);
    const router = "language_model.model.layers.0.mlp.gate.weight";
    const before = try tensorBytes(t.allocator, io, unplanned, router);
    defer t.allocator.free(before);
    const after = try tensorBytes(t.allocator, io, out, router);
    defer t.allocator.free(after);
    try t.expectEqualSlices(u8, before[256..512], after[0..256]);
    try t.expectEqualSlices(u8, before[0..256], after[256..512]);
    const unplanned_layer1 = try tensorBytes(t.allocator, io, unplanned, "language_model.model.layers.1.mlp.gate.weight");
    defer t.allocator.free(unplanned_layer1);
    const layer1 = try tensorBytes(t.allocator, io, out, "language_model.model.layers.1.mlp.gate.weight");
    defer t.allocator.free(layer1);
    try t.expectEqualSlices(u8, unplanned_layer1, layer1);
}

test "driver: a trunk mode without what it needs is refused before anything is written" {
    const t = std.testing;
    const io = t.io;
    var work = t.tmpDir(.{});
    defer work.cleanup();
    try work.dir.createDirPath(io, "src");
    var src_dir = try work.dir.openDir(io, "src", .{});
    defer src_dir.close(io);
    try writeTinySource(t.allocator, io, src_dir);
    const model = try tmpPath(t.allocator, &work, "src");
    defer t.allocator.free(model);
    const out_path = try tmpPath(t.allocator, &work, "pack");
    defer t.allocator.free(out_path);
    var opts = tinyOptions(model, out_path, false);
    opts.trunk = .stored;
    try expectError(error.TrunkFromMissing, run(t.allocator, io, opts, null, null));
    opts.trunk = .rtn;
    opts.trunk_from = model;
    try expectError(error.TrunkModeConflict, run(t.allocator, io, opts, null, null));
    opts.trunk = .gptq;
    opts.trunk_from = null;
    try expectError(error.TrunkNeedsCalibration, run(t.allocator, io, opts, null, null));
    opts.trunk = .rtn;
    opts.target_in_run = true;
    try expectError(error.TargetNeedsCalibration, run(t.allocator, io, opts, null, null));
    var fake = Fake{};
    defer fake.deinit();
    opts.target_boundaries = model;
    try expectError(error.TargetConflict, run(t.allocator, io, opts, fake.calibrator(), null));
    try expectError(error.FileNotFound, work.dir.access(io, "pack", .{}));
}

test "driver: re-rounded shards win over the base trunk's copies, which leave its shards at the end" {
    const t = std.testing;
    const io = t.io;
    var work = t.tmpDir(.{ .iterate = true });
    defer work.cleanup();
    const a = [_]u16{ 1, 2, 3, 4 };
    const b = [_]u16{ 5, 6 };
    const a2 = [_]u16{ 9, 9, 9, 9 };
    var base = pack.ShardBuilder.init(t.allocator);
    defer base.deinit();
    try base.add("language_model.model.layers.0.x.weight", "BF16", &.{ 2, 2 }, std.mem.sliceAsBytes(&a));
    try base.add("language_model.model.layers.0.norm.weight", "BF16", &.{2}, std.mem.sliceAsBytes(&b));
    try base.flush(io, work.dir, "model-trunk-00001.safetensors", &.{.{ "format", "mlx" }});
    var re = pack.ShardBuilder.init(t.allocator);
    defer re.deinit();
    try re.add("language_model.model.layers.0.x.weight", "BF16", &.{ 2, 2 }, std.mem.sliceAsBytes(&a2));
    var name_buf: [64]u8 = undefined;
    try re.flush(io, work.dir, try trunk_mod.shardName(&name_buf, 0), &.{.{ "format", "mlx" }});

    var map = try layer_stage.PackMap.scan(t.allocator, io, work.dir);
    const seen = try map.bytes(t.allocator, io, "language_model.model.layers.0.x.weight");
    map.deinit();
    defer t.allocator.free(seen);
    try t.expectEqualSlices(u8, std.mem.sliceAsBytes(&a2), seen);

    try t.expectEqual(@as(usize, 1), try dropRerounded(t.allocator, io, work.dir));
    var h = try trunk_from.readHeader(t.allocator, io, work.dir, "model-trunk-00001.safetensors");
    defer h.parsed.deinit();
    try t.expect(h.parsed.value.object.get("language_model.model.layers.0.x.weight") == null);
    try t.expect(h.parsed.value.object.get("language_model.model.layers.0.norm.weight") != null);
    try t.expectEqualStrings("mlx", h.parsed.value.object.get("__metadata__").?.object.get("format").?.string);
    var after = try layer_stage.PackMap.scan(t.allocator, io, work.dir);
    defer after.deinit();
    const norm = try after.bytes(t.allocator, io, "language_model.model.layers.0.norm.weight");
    defer t.allocator.free(norm);
    try t.expectEqualSlices(u8, std.mem.sliceAsBytes(&b), norm);
}

const RestLog = struct {
    slept: u32 = 0,
    calls: u32 = 0,
    lines: [4][64]u8 = undefined,
    lens: [4]usize = @splat(0),
    n: usize = 0,

    fn write(ctx: ?*anyopaque, line: []const u8) void {
        const self: *RestLog = @ptrCast(@alignCast(ctx.?));
        @memcpy(self.lines[self.n][0..line.len], line);
        self.lens[self.n] = line.len;
        self.n += 1;
    }
};

var rest_log: RestLog = .{};

fn recordSleep(seconds: u32) void {
    rest_log.slept += seconds;
    rest_log.calls += 1;
}

test "driver: a layer rests for the cooldown through the injected sleep, and a zero cooldown neither sleeps nor logs" {
    const t = std.testing;
    rest_log = .{};
    const sink = Sink{ .ctx = &rest_log, .write = RestLog.write };
    rest(sink, 3, 0, recordSleep);
    try t.expectEqual(@as(u32, 0), rest_log.calls);
    try t.expectEqual(@as(usize, 0), rest_log.n);
    rest(sink, 3, 15, recordSleep);
    rest(null, 4, 2, recordSleep);
    try t.expectEqual(@as(u32, 2), rest_log.calls);
    try t.expectEqual(@as(u32, 17), rest_log.slept);
    try t.expectEqual(@as(usize, 1), rest_log.n);
    try t.expectEqualStrings("layer 3: cooldown 15s", rest_log.lines[0][0..rest_log.lens[0]]);
}

test "driver: a base shard whose every tensor was re-rounded is removed, not left empty" {
    const t = std.testing;
    const io = t.io;
    var work = t.tmpDir(.{ .iterate = true });
    defer work.cleanup();
    const w = [_]u16{ 1, 2, 3, 4 };
    const w2 = [_]u16{ 7, 7, 7, 7 };
    var base = pack.ShardBuilder.init(t.allocator);
    defer base.deinit();
    try base.add("language_model.lm_head.weight", "BF16", &.{ 2, 2 }, std.mem.sliceAsBytes(&w));
    try base.flush(io, work.dir, "model-lm-head.safetensors", &.{.{ "format", "mlx" }});
    var re = pack.ShardBuilder.init(t.allocator);
    defer re.deinit();
    try re.add("language_model.lm_head.weight", "BF16", &.{ 2, 2 }, std.mem.sliceAsBytes(&w2));
    try re.flush(io, work.dir, trunk_mod.head_shard, &.{.{ "format", "mlx" }});

    try t.expectEqual(@as(usize, 1), try dropRerounded(t.allocator, io, work.dir));
    try expectError(error.FileNotFound, work.dir.access(io, "model-lm-head.safetensors", .{}));
    var map = try layer_stage.PackMap.scan(t.allocator, io, work.dir);
    defer map.deinit();
    const seen = try map.bytes(t.allocator, io, "language_model.lm_head.weight");
    defer t.allocator.free(seen);
    try t.expectEqualSlices(u8, std.mem.sliceAsBytes(&w2), seen);
}

test "driver: a finished layer shard over 1 GiB counts as complete on resume" {
    const t = std.testing;
    const io = t.io;
    var work = t.tmpDir(.{});
    defer work.cleanup();
    // A sparse file stands in for a 4-bit Qwen layer, which is larger than 1 GiB.
    const payload: u64 = (1 << 30) + (64 << 20);
    var header = std.ArrayList(u8).empty;
    defer header.deinit(t.allocator);
    try header.appendSlice(t.allocator, "{");
    const parts = [_][]const u8{ "trellis", "suh", "svh" };
    var at: u64 = 0;
    var i: usize = 0;
    for ([_][]const u8{ "gate_proj", "up_proj", "down_proj" }) |proj| for (parts) |part| {
        const len: u64 = if (i == 8) payload - at else 64;
        if (i != 0) try header.appendSlice(t.allocator, ",");
        try header.print(t.allocator, "\"language_model.model.layers.3.mlp.switch_mlp.{s}.{s}\":{{\"dtype\":\"U16\",\"shape\":[{d}],\"data_offsets\":[{d},{d}]}}", .{ proj, part, len / 2, at, at + len });
        at += len;
        i += 1;
    };
    try header.appendSlice(t.allocator, "}");
    while (header.items.len % 8 != 0) try header.append(t.allocator, ' ');
    var f = try work.dir.createFile(io, "layer-3.safetensors", .{});
    var len_buf: [8]u8 = undefined;
    std.mem.writeInt(u64, &len_buf, header.items.len, .little);
    try f.writePositionalAll(io, &len_buf, 0);
    try f.writePositionalAll(io, header.items, 8);
    try f.writePositionalAll(io, &[_]u8{0}, 8 + header.items.len + payload - 1);
    f.close(io);
    try t.expect(layerShardComplete(t.allocator, io, work.dir, "layer-3.safetensors", shard.trunk_prefix, 3));
    try t.expect(!layerShardComplete(t.allocator, io, work.dir, "layer-3.safetensors", shard.trunk_prefix, 4));

    try work.dir.rename("layer-3.safetensors", work.dir, "layer-5.safetensors", io);
    var g = try work.dir.openFile(io, "layer-5.safetensors", .{ .mode = .read_write });
    defer g.close(io);
    try g.setLength(io, 8 + header.items.len + payload - 1);
    try t.expect(!layerShardComplete(t.allocator, io, work.dir, "layer-5.safetensors", shard.trunk_prefix, 3));
}

test "driver: a resume into a finished pack stops, whether or not its progress file or capture is left" {
    try metal_ctx.requireGpu();
    const t = std.testing;
    const io = t.io;
    var work = t.tmpDir(.{});
    defer work.cleanup();
    try work.dir.createDirPath(io, "src");
    var src_dir = try work.dir.openDir(io, "src", .{});
    defer src_dir.close(io);
    try writeTinySource(t.allocator, io, src_dir);
    const model = try tmpPath(t.allocator, &work, "src");
    defer t.allocator.free(model);
    const out_path = try tmpPath(t.allocator, &work, "pack");
    defer t.allocator.free(out_path);
    _ = try run(t.allocator, io, tinyOptions(model, out_path, false), null, null);

    var pack_dir = try work.dir.openDir(io, "pack", .{ .iterate = true });
    defer pack_dir.close(io);
    const layer_before = try pack_dir.readFileAlloc(io, "layer-0.safetensors", t.allocator, .limited(1 << 24));
    defer t.allocator.free(layer_before);

    try expectError(error.ResumePackComplete, run(t.allocator, io, tinyOptions(model, out_path, true), null, null));
    try pack_dir.writeFile(io, .{ .sub_path = progress_name, .data = "{\"policy\":\"x\"}" });
    try expectError(error.ResumePackComplete, run(t.allocator, io, tinyOptions(model, out_path, true), null, null));

    const layer_after = try pack_dir.readFileAlloc(io, "layer-0.safetensors", t.allocator, .limited(1 << 24));
    defer t.allocator.free(layer_after);
    try t.expectEqualSlices(u8, layer_before, layer_after);
    try pack_dir.access(io, progress_name, .{});
}

fn tinyWork(work: *std.testing.TmpDir) ![]u8 {
    const io = std.testing.io;
    try work.dir.createDirPath(io, "src");
    var src_dir = try work.dir.openDir(io, "src", .{});
    defer src_dir.close(io);
    try writeTinySource(std.testing.allocator, io, src_dir);
    return tmpPath(std.testing.allocator, work, "src");
}

fn expectNothingWritten(work: *std.testing.TmpDir) !void {
    try expectError(error.FileNotFound, work.dir.access(std.testing.io, "pack", .{}));
}

test "driver: a gptq resume that finds the last layer finished but no head redoes that layer, which writes the head" {
    const t = std.testing;
    const io = t.io;
    var work = t.tmpDir(.{});
    defer work.cleanup();
    const model = try tinyWork(&work);
    defer t.allocator.free(model);
    const out_path = try tmpPath(t.allocator, &work, "pack");
    defer t.allocator.free(out_path);

    var stopped = Fake{ .write_trunk = true };
    defer stopped.deinit();
    var opts = tinyOptions(model, out_path, false);
    opts.trunk = .gptq;
    try expectError(error.TrunkHeadMissing, run(t.allocator, io, opts, stopped.calibrator(), null));
    try t.expectEqualSlices(u32, &.{ 0, 1 }, stopped.begun.items);

    var resumed = Fake{ .write_trunk = true, .write_head = true };
    defer resumed.deinit();
    opts.resuming = true;
    const summary = try run(t.allocator, io, opts, resumed.calibrator(), null);
    try t.expectEqualSlices(u32, &.{1}, resumed.begun.items);
    try t.expectEqual(@as(usize, 1), summary.layers_reused);
    try t.expectEqual(@as(usize, 1), summary.layers_written);
    var pack_dir = try work.dir.openDir(io, "pack", .{});
    defer pack_dir.close(io);
    try pack_dir.access(io, "config.json", .{});
    try pack_dir.access(io, trunk_mod.head_shard, .{});
}

test "driver: a gptq run does not take the trunk-from pack's re-rounded head as its own" {
    const t = std.testing;
    const io = t.io;
    var work = t.tmpDir(.{});
    defer work.cleanup();
    const model = try tinyWork(&work);
    defer t.allocator.free(model);
    const served_path = try tmpPath(t.allocator, &work, "served");
    defer t.allocator.free(served_path);
    _ = try run(t.allocator, io, tinyOptions(model, served_path, false), null, null);
    var served = try work.dir.openDir(io, "served", .{});
    defer served.close(io);
    var head = pack.ShardBuilder.init(t.allocator);
    defer head.deinit();
    try head.add("language_model.lm_head.weight", "BF16", &.{1}, &.{ 0, 0 });
    try head.flush(io, served, trunk_mod.head_shard, &.{.{ "format", "mlx" }});

    const out_path = try tmpPath(t.allocator, &work, "pack");
    defer t.allocator.free(out_path);
    var fake = Fake{ .write_trunk = true };
    defer fake.deinit();
    var opts = tinyOptions(model, out_path, false);
    opts.trunk = .gptq;
    opts.trunk_from = served_path;
    try expectError(error.TrunkHeadMissing, run(t.allocator, io, opts, fake.calibrator(), null));
}

test "driver: --trunk-from a rate-grouped pack is refused before anything is written" {
    const t = std.testing;
    const io = t.io;
    var work = t.tmpDir(.{});
    defer work.cleanup();
    const model = try tinyWork(&work);
    defer t.allocator.free(model);
    const served_path = try tmpPath(t.allocator, &work, "served");
    defer t.allocator.free(served_path);
    _ = try run(t.allocator, io, tinyOptions(model, served_path, false), null, null);

    var plan = try rate_plan.parse(t.allocator,
        \\{"format":"exls-rate-plan-1","experts":2,"layers":{"0":{"gate_up":[2,3],"down":[2,2]}}}
    , 2, 2);
    defer plan.deinit();
    const grouped_path = try tmpPath(t.allocator, &work, "grouped");
    defer t.allocator.free(grouped_path);
    var opts = tinyOptions(model, grouped_path, false);
    opts.plan = &plan;
    opts.trunk_from = served_path;
    opts.trunk = .stored;
    _ = try run(t.allocator, io, opts, null, null);

    const out_path = try tmpPath(t.allocator, &work, "pack");
    defer t.allocator.free(out_path);
    var again = tinyOptions(model, out_path, false);
    again.trunk_from = grouped_path;
    again.trunk = .stored;
    try expectError(error.TrunkFromRateGrouped, run(t.allocator, io, again, null, null));
    try expectNothingWritten(&work);
}

test "driver: a rate the GPU search cannot run is refused before anything is written" {
    const t = std.testing;
    const io = t.io;
    var work = t.tmpDir(.{});
    defer work.cleanup();
    const model = try tinyWork(&work);
    defer t.allocator.free(model);
    const out_path = try tmpPath(t.allocator, &work, "pack");
    defer t.allocator.free(out_path);
    for ([_]u32{ 16, 22, 33 }) |n| {
        var opts = tinyOptions(model, out_path, false);
        opts.rate = .{ .n = n };
        try expectError(error.RateUnsupported, run(t.allocator, io, opts, null, null));
        try expectNothingWritten(&work);
    }
}

test "driver: a GPTQ trunk at a width it cannot pack is refused before anything is written, and so is a trunk-from pack at one" {
    const t = std.testing;
    const io = t.io;
    var work = t.tmpDir(.{});
    defer work.cleanup();
    const model = try tinyWork(&work);
    defer t.allocator.free(model);
    const out_path = try tmpPath(t.allocator, &work, "pack");
    defer t.allocator.free(out_path);
    var fake = Fake{};
    defer fake.deinit();
    for ([_]u32{ 3, 5, 6 }) |bits| {
        var opts = tinyOptions(model, out_path, false);
        opts.trunk = .gptq;
        opts.trunk_bits = bits;
        try expectError(error.TrunkBitsUnsupported, run(t.allocator, io, opts, fake.calibrator(), null));
        try expectNothingWritten(&work);
    }

    const served_path = try tmpPath(t.allocator, &work, "served");
    defer t.allocator.free(served_path);
    var narrow = tinyOptions(model, served_path, false);
    narrow.trunk_bits = 3;
    _ = try run(t.allocator, io, narrow, null, null);
    var from = tinyOptions(model, out_path, false);
    from.trunk = .gptq;
    from.trunk_from = served_path;
    try expectError(error.TrunkBitsUnsupported, run(t.allocator, io, from, fake.calibrator(), null));
    try expectNothingWritten(&work);

    var base_name = "language_model.model.layers.0.self_attn.q_proj".*;
    const overrides = [_]pack.Override{.{ .base = &base_name, .bits = 5, .group = 64 }};
    try t.expect(gptqRounds(8, &.{}));
    try t.expect(!gptqRounds(8, &overrides));
}

test "driver: --trunk-bits and --trunk-group beside --trunk-from are refused, not replaced by the served pack's width" {
    const t = std.testing;
    const io = t.io;
    var work = t.tmpDir(.{});
    defer work.cleanup();
    const model = try tinyWork(&work);
    defer t.allocator.free(model);
    const served_path = try tmpPath(t.allocator, &work, "served");
    defer t.allocator.free(served_path);
    _ = try run(t.allocator, io, tinyOptions(model, served_path, false), null, null);
    const out_path = try tmpPath(t.allocator, &work, "pack");
    defer t.allocator.free(out_path);
    var opts = tinyOptions(model, out_path, false);
    opts.trunk_from = served_path;
    opts.trunk = .stored;
    opts.trunk_bits = 4;
    try expectError(error.TrunkWidthConflict, run(t.allocator, io, opts, null, null));
    opts.trunk_bits = null;
    opts.trunk_group = 128;
    try expectError(error.TrunkWidthConflict, run(t.allocator, io, opts, null, null));
    try expectNothingWritten(&work);
}

test "driver: a missing Fisher or stored-boundary file is named before anything is written, and a resume skips the layers it keeps" {
    const t = std.testing;
    const io = t.io;
    var work = t.tmpDir(.{});
    defer work.cleanup();
    const model = try tinyWork(&work);
    defer t.allocator.free(model);
    try work.dir.createDirPath(io, "inputs");
    const inputs = try tmpPath(t.allocator, &work, "inputs");
    defer t.allocator.free(inputs);
    const out_path = try tmpPath(t.allocator, &work, "pack");
    defer t.allocator.free(out_path);

    var opts = tinyOptions(model, out_path, false);
    opts.fisher_dir = inputs;
    try expectError(error.FisherFileMissing, run(t.allocator, io, opts, null, null));
    try expectNothingWritten(&work);
    opts.fisher_dir = null;
    opts.target_boundaries = inputs;
    try expectError(error.TargetBoundaryMissing, run(t.allocator, io, opts, null, null));
    try expectNothingWritten(&work);

    _ = try run(t.allocator, io, tinyOptions(model, out_path, false), null, null);
    var pack_dir = try work.dir.openDir(io, "pack", .{ .iterate = true });
    defer pack_dir.close(io);
    var src_dir = try work.dir.openDir(io, "src", .{ .iterate = true });
    defer src_dir.close(io);
    var src = try source.SafetensorsSource.open(t.allocator, io, src_dir);
    defer src.deinit();
    var resume_opts = tinyOptions(model, out_path, true);
    resume_opts.target_boundaries = inputs;
    try checkLayerInputs(t.allocator, io, resume_opts, &src, 2, pack_dir, null, null);
    // When layer-0's shard is complete (layerKept == true) but calibrator.ready is false, pre-flight
    // must require layer 0's boundary/fisher file BEFORE run deletes layer-0.safetensors.
    var not_ready = Fake{ .not_ready_layer = 0 };
    defer not_ready.deinit();
    try expectError(error.TargetBoundaryMissing, checkLayerInputs(t.allocator, io, resume_opts, &src, 2, pack_dir, not_ready.calibrator(), null));
    try pack_dir.deleteFile(io, "config.json");
    const arch = try source.identifySourceDir(t.allocator, io, src_dir);
    const target_key = try policyKey(t.allocator, resume_opts, arch.defaultTrunkBits(), arch.defaultTrunkGroup());
    defer t.allocator.free(target_key);
    try writeProgress(t.allocator, io, pack_dir, .{ .policy = target_key, .trunk_done = true, .ngram_done = true });
    try expectError(error.TargetBoundaryMissing, run(t.allocator, io, resume_opts, not_ready.calibrator(), null));
    _ = try pack_dir.statFile(io, "layer-0.safetensors", .{});
    var fisher_opts = resume_opts;
    fisher_opts.target_boundaries = null;
    fisher_opts.fisher_dir = inputs;
    const fisher_key = try policyKey(t.allocator, fisher_opts, arch.defaultTrunkBits(), arch.defaultTrunkGroup());
    defer t.allocator.free(fisher_key);
    try writeProgress(t.allocator, io, pack_dir, .{ .policy = fisher_key, .trunk_done = true, .ngram_done = true });
    try expectError(error.FisherFileMissing, run(t.allocator, io, fisher_opts, not_ready.calibrator(), null));
    _ = try pack_dir.statFile(io, "layer-0.safetensors", .{});

    try pack_dir.deleteFile(io, "layer-1.safetensors");
    try expectError(error.TargetBoundaryMissing, checkLayerInputs(t.allocator, io, resume_opts, &src, 2, pack_dir, null, null));
    try work.dir.writeFile(io, .{ .sub_path = "inputs/boundary-01.u16", .data = "x" });
    try checkLayerInputs(t.allocator, io, resume_opts, &src, 2, pack_dir, null, null);
}

test "driver: config.json's expert_quant carries every provenance key a shard does" {
    const t = std.testing;
    const io = t.io;
    var work = t.tmpDir(.{});
    defer work.cleanup();
    const model = try tinyWork(&work);
    defer t.allocator.free(model);
    const out_path = try tmpPath(t.allocator, &work, "pack");
    defer t.allocator.free(out_path);
    var opts = tinyOptions(model, out_path, false);
    opts.pin_pass = 96;
    _ = try run(t.allocator, io, opts, null, null);
    var pack_dir = try work.dir.openDir(io, "pack", .{});
    defer pack_dir.close(io);
    var layer = try readShard(t.allocator, io, pack_dir, "layer-0.safetensors");
    defer layer.deinit(t.allocator);
    const cfg_raw = try pack_dir.readFileAlloc(io, "config.json", t.allocator, .limited(1 << 20));
    defer t.allocator.free(cfg_raw);
    const cfg = try std.json.parseFromSlice(std.json.Value, t.allocator, cfg_raw, .{});
    defer cfg.deinit();
    const eq = cfg.value.object.get("expert_quant").?.object;
    var checked: usize = 0;
    var it = layer.metadata.iterator();
    while (it.next()) |kv| {
        var engine = false;
        for ([_][]const u8{ "format", "k", "codebook", "window" }) |name| engine = engine or std.mem.eql(u8, kv.key_ptr.*, name);
        if (engine) continue;
        try t.expectEqualStrings(kv.value_ptr.*, eq.get(kv.key_ptr.*).?.string);
        checked += 1;
    }
    try t.expect(eq.contains("global_scale_search") and eq.contains("hessian_min_rows") and eq.contains("pin_pass"));
    try t.expectEqual(@as(usize, 7), checked);
}

test "driver: a PAIR1 pack stamps pair1-w16-v1, and the engine's served MoE decodes its experts as the host decoder does" {
    try checkPair1Pack(.w16, "pair1-w16-v1", "c089b4eb");
}

test "driver: pair1-w18-v3 stamps every shard and serves the same K2 experts as the host decoder" {
    try checkPair1Pack(.w18, "pair1-w18-v3", "9ed5fd49");
}

fn checkPair1Pack(comptime win: format.Window, comptime name: []const u8, digest: []const u8) !void {
    const t = std.testing;
    const io = t.io;
    var work = t.tmpDir(.{});
    defer work.cleanup();
    try work.dir.createDirPath(io, "src");
    var src_dir = try work.dir.openDir(io, "src", .{});
    defer src_dir.close(io);
    try writeTinySource(t.allocator, io, src_dir);
    const model = try tmpPath(t.allocator, &work, "src");
    defer t.allocator.free(model);
    const out_path = try tmpPath(t.allocator, &work, "pack");
    defer t.allocator.free(out_path);
    var opts = tinyOptions(model, out_path, false);
    const dec = format.Decode{ .codebook = .pair1, .window = win, .table = api.codebook_tables.indexOf(name) };
    opts.dec = dec;
    opts.pin_pass = encode.default_pin_pass;
    _ = try run(t.allocator, io, opts, null, null);

    var pack_dir = try work.dir.openDir(io, "pack", .{});
    defer pack_dir.close(io);
    const cfg_raw = try pack_dir.readFileAlloc(io, "config.json", t.allocator, .limited(1 << 20));
    defer t.allocator.free(cfg_raw);
    const cfg = try std.json.parseFromSlice(std.json.Value, t.allocator, cfg_raw, .{});
    defer cfg.deinit();
    const eq = cfg.value.object.get("expert_quant").?.object;
    try t.expectEqualStrings("stq", eq.get("format").?.string);
    try t.expectEqualStrings("pair1", eq.get("codebook").?.string);
    try t.expectEqualStrings(name, eq.get("codebook_table").?.string);
    try t.expectEqualStrings(digest, eq.get("codebook_digest").?.string);
    const spec = try api.parseExpertQuant(cfg.value.object);
    try t.expectEqual(@as(u32, 32), spec.rate.n);
    try t.expectEqual(win, spec.window);
    try t.expectEqual(dec.table, spec.table);
    _ = try api.codebook_tables.resolve(eq, .pair1, win);

    const raw = try pack_dir.readFileAlloc(io, "layer-0.safetensors", t.allocator, .limited(64 << 20));
    defer t.allocator.free(raw);
    const aligned = try t.allocator.alignedAlloc(u8, .of(u16), raw.len);
    defer t.allocator.free(aligned);
    @memcpy(aligned, raw);
    var shard_file = try st.parse(t.allocator, aligned);
    defer shard_file.deinit(t.allocator);
    try t.expectEqualStrings("pair1", shard_file.metadata.get("codebook").?);
    try t.expectEqualStrings(win.text(), shard_file.metadata.get("window").?);
    try dec.checkShardTable(shard_file.metadata.get("codebook_table"), shard_file.metadata.get("codebook_digest"));
    if (dec.isPair1W18V3()) {
        try t.expectEqual(@as(i64, 18), eq.get("window").?.integer);
        for ([_][]const u8{ "layer-1.safetensors", "mtp-0.safetensors" }) |file| {
            const data = try pack_dir.readFileAlloc(io, file, t.allocator, .limited(4 << 20));
            defer t.allocator.free(data);
            var parsed = try st.parse(t.allocator, data);
            defer parsed.deinit(t.allocator);
            try dec.checkShardTable(parsed.metadata.get("codebook_table"), parsed.metadata.get("codebook_digest"));
            try t.expectEqualStrings("18", parsed.metadata.get("window").?);
        }
    }

    const cooler_ops = @import("../pipeline/cooler_ops.zig");
    cooler_ops.eng.hold();
    defer cooler_ops.eng.unhold();
    const cap_was = cooler_ops.eng.uncapped();
    defer {
        cooler_ops.eng.capped(cap_was);
        cooler_ops.eng.trim();
    }
    const es = cooler_ops.eng.enter(cooler_ops.stream());
    defer es.end();
    const s = cooler_ops.stream();
    const dim = 128;
    const rate = format.Rate{ .n = 32 };
    const expert = 1;
    var prng = std.Random.DefaultPrng.init(5);
    var x: [dim]f32 = undefined;
    for (&x) |*v| v.* = prng.random().floatNorm(f32);
    var projs: [3]api.Proj = undefined;
    var weights: [3][dim * dim]f32 = undefined;
    defer for (projs) |p| {
        cooler_ops.free(p.trellis);
        cooler_ops.free(p.suh);
        cooler_ops.free(p.svh);
    };
    for ([_][]const u8{ "gate_proj", "up_proj", "down_proj" }, 0..) |proj, pi| {
        var key: [160]u8 = undefined;
        const prefix = "language_model.model.layers.0.mlp.switch_mlp.";
        const tv = shard_file.tensors.get(try std.fmt.bufPrint(&key, "{s}{s}.trellis", .{ prefix, proj })).?;
        const trellis = st.slice(u16, tv);
        const suh = st.slice(u16, shard_file.tensors.get(try std.fmt.bufPrint(&key, "{s}{s}.suh", .{ prefix, proj })).?);
        const svh = st.slice(u16, shard_file.tensors.get(try std.fmt.bufPrint(&key, "{s}{s}.svh", .{ prefix, proj })).?);
        const tiles = (dim / 16) * (dim / 16);
        var public: [dim * dim]u16 = undefined;
        try format.reconstructPublic(t.allocator, trellis[expert * tiles * rate.n ..][0 .. tiles * rate.n], suh[expert * dim ..][0..dim], svh[expert * dim ..][0..dim], dim, dim, rate, dec, &public);
        for (&weights[pi], public) |*w, b| w.* = format.f16BitsToF32(b);
        var shape: [4]c_int = undefined;
        for (tv.shape, 0..) |d, i| shape[i] = @intCast(d);
        projs[pi] = .{
            .trellis = cooler_ops.newData(trellis.ptr, &shape, .uint16),
            .suh = cooler_ops.newData(suh.ptr, &.{ 2, dim }, .float16),
            .svh = cooler_ops.newData(svh.ptr, &.{ 2, dim }, .float16),
        };
    }
    var want: [dim]f32 = undefined;
    var mid: [dim]f32 = undefined;
    for (0..dim) |c| {
        var g: f32 = 0;
        var u: f32 = 0;
        for (0..dim) |r| {
            g += x[r] * weights[0][r * dim + c];
            u += x[r] * weights[1][r * dim + c];
        }
        mid[c] = g / (1 + @exp(-g)) * u;
    }
    for (0..dim) |c| {
        var acc: f32 = 0;
        for (0..dim) |r| acc += mid[r] * weights[2][r * dim + c];
        want[c] = acc;
    }
    const xa = cooler_ops.newData(&x, &.{ 1, 1, dim }, .float32);
    defer cooler_ops.free(xa);
    const ind = [_]u32{expert};
    const inds = cooler_ops.newData(&ind, &.{ 1, 1, 1 }, .uint32);
    defer cooler_ops.free(inds);
    const one = [_]f32{1};
    const scores = cooler_ops.newData(&one, &.{ 1, 1, 1 }, .float32);
    defer cooler_ops.free(scores);
    const y = try api.moe(s, xa, .{ .gate = projs[0], .up = projs[1], .down = projs[2] }, inds, scores, dec, false);
    defer cooler_ops.free(y);
    try cooler_ops.eval(y);
    const got = cooler_ops.eng.data(f32, y).?;
    var err: f64 = 0;
    var energy: f64 = 0;
    for (want, 0..) |w, i| {
        err += (got[i] - w) * (got[i] - w);
        energy += w * w;
    }
    try t.expect(energy > 0 and err / energy < 1e-4);
}

test "driver: policyKey binds pair1_i8_aware for PAIR1 and leaves off and SPEC1 unchanged" {
    const t = std.testing;
    const prev = pair_search.getI8Aware();
    defer pair_search.setI8Aware(prev);
    pair_search.setI8Aware(.off);

    const p1_dec = format.Decode{ .codebook = .pair1, .window = .w16, .table = api.codebook_tables.indexOf("pair1-w16-v1") };
    const s1_dec = format.Decode{ .codebook = .spec1, .window = .w15, .table = api.codebook_tables.indexOf("spec1-w15") };
    var base = Options{ .model_dir = "m", .out_dir = "o", .rate = .{ .n = 40 }, .dec = p1_dec, .version = "v1" };
    const k_legacy = try policyKey(t.allocator, base, 8, 64);
    defer t.allocator.free(k_legacy);
    base.pair1_i8_aware = .off;
    const k_off = try policyKey(t.allocator, base, 8, 64);
    defer t.allocator.free(k_off);
    try t.expectEqualStrings(k_legacy, k_off);

    base.pair1_i8_aware = .blend;
    const k_blend = try policyKey(t.allocator, base, 8, 64);
    defer t.allocator.free(k_blend);
    base.pair1_i8_aware = .pure;
    const k_pure = try policyKey(t.allocator, base, 8, 64);
    defer t.allocator.free(k_pure);
    try t.expect(!std.mem.eql(u8, k_off, k_blend));
    try t.expect(!std.mem.eql(u8, k_off, k_pure));
    try t.expect(!std.mem.eql(u8, k_blend, k_pure));

    // SPEC1 packs ignore pair1_i8_aware so resume keys stay invariant.
    var s1 = Options{ .model_dir = "m", .out_dir = "o", .rate = .{ .n = 40 }, .dec = s1_dec, .version = "v1", .pair1_i8_aware = .off };
    const ks_off = try policyKey(t.allocator, s1, 8, 64);
    defer t.allocator.free(ks_off);
    s1.pair1_i8_aware = .blend;
    const ks_blend = try policyKey(t.allocator, s1, 8, 64);
    defer t.allocator.free(ks_blend);
    try t.expectEqualStrings(ks_off, ks_blend);
}

test "driver: timeline trace emits bento.stage, bento.layer, bento.search, mem.bento_pool, and bento.capture_advance" {
    try metal_ctx.requireGpu();
    const t = std.testing;
    const io = t.io;
    var work = t.tmpDir(.{});
    defer work.cleanup();
    try work.dir.createDir(io, "src", .default_dir);
    var src_dir = try work.dir.openDir(io, "src", .{});
    defer src_dir.close(io);
    try writeTinySource(t.allocator, io, src_dir);
    const src_path = try tmpPath(t.allocator, &work, "src");
    defer t.allocator.free(src_path);
    const pack_path = try tmpPath(t.allocator, &work, "pack");
    defer t.allocator.free(pack_path);
    const trace_path = try tmpPath(t.allocator, &work, "bento-driver.jsonl");
    defer t.allocator.free(trace_path);
    var trace_buf: [std.fs.max_path_bytes]u8 = undefined;
    const trace_z = try std.fmt.bufPrintSentinel(&trace_buf, "{s}", .{trace_path}, 0);

    try timeline.openPathForTest(trace_z.ptr);
    defer timeline.closeForTest();

    var fake = Fake{};
    defer fake.deinit();
    const opts = tinyOptions(src_path, pack_path, false);
    const sum = try run(t.allocator, io, opts, fake.calibrator(), null);
    try t.expectEqual(@as(usize, 2), sum.layers_written);
    try t.expect(sum.mtp_written);
    timeline.flush();

    try t.expectEqual(@as(u64, 0), timeline.droppedCount());
    const data = try work.dir.readFileAlloc(io, "bento-driver.jsonl", t.allocator, .limited(2 * 1024 * 1024));
    defer t.allocator.free(data);

    var n_stage: usize = 0;
    var n_layer: usize = 0;
    var n_mtp_layer: usize = 0;
    var n_search: usize = 0;
    var n_pool: usize = 0;
    var n_adv: usize = 0;
    var it = std.mem.tokenizeScalar(u8, data, '\n');
    while (it.next()) |line| {
        const parsed = try std.json.parseFromSlice(std.json.Value, t.allocator, line, .{});
        defer parsed.deinit();
        const obj = parsed.value.object;
        try t.expectEqual(@as(i64, 1), obj.get("v").?.integer);
        const ev = obj.get("event").?.string;
        if (std.mem.eql(u8, ev, "bento.stage")) {
            try t.expectEqualStrings("cpu", obj.get("lane").?.string);
            n_stage += 1;
        } else if (std.mem.eql(u8, ev, "bento.layer")) {
            try t.expectEqualStrings("cpu", obj.get("lane").?.string);
            if (obj.get("layer").?.integer == -1) n_mtp_layer += 1 else n_layer += 1;
        } else if (std.mem.eql(u8, ev, "bento.search")) {
            try t.expectEqualStrings("gpu", obj.get("lane").?.string);
            n_search += 1;
        } else if (std.mem.eql(u8, ev, "mem.bento_pool")) {
            try t.expectEqualStrings("mem", obj.get("lane").?.string);
            n_pool += 1;
        } else if (std.mem.eql(u8, ev, "bento.capture_advance")) {
            try t.expectEqualStrings("cpu", obj.get("lane").?.string);
            n_adv += 1;
        }
    }
    try t.expect(n_stage > 0);
    try t.expectEqual(@as(usize, 2), n_layer);
    try t.expectEqual(@as(usize, 1), n_mtp_layer);
    try t.expect(n_search > 0);
    try t.expectEqual(@as(usize, 3), n_pool);
    try t.expectEqual(@as(usize, 2), n_adv);
}

test "pair1 window policies have distinct resume keys" {
    const t = std.testing;
    var opts = tinyOptions("", "", true);
    opts.rate.n = 48;
    opts.dec = .{ .codebook = .pair1, .window = .w16_18, .table = api.codebook_tables.indexOf("pair1-w16-v1") };
    const mixed = try policyKey(t.allocator, opts, 8, 64);
    defer t.allocator.free(mixed);
    try t.expect(std.mem.indexOf(u8, mixed, "|w=16+18@n48|") != null);
    for ([_]format.Window{ .w16, .w18 }) |win| {
        opts.dec.window = win;
        const fixed = try policyKey(t.allocator, opts, 8, 64);
        defer t.allocator.free(fixed);
        try t.expect(!std.mem.eql(u8, fixed, mixed));
    }
}

test "driver fisher resume key retains the directory spelling and binds scale options" {
    const t = std.testing;
    var opts = Options{
        .model_dir = "m",
        .out_dir = "o",
        .version = "v1",
        .rate = .{ .n = 40 },
        .dec = .{ .codebook = .spec1, .window = .w15, .table = api.codebook_tables.indexOf("spec1-w15") },
        .pin_pass = encode.full_pin_pass,
        .fisher_dir = "fish",
    };
    const legacy = try policyKey(t.allocator, opts, 8, 64);
    defer t.allocator.free(legacy);
    try t.expectEqualStrings("v1|n=40|spec1|w=15|trunk=8/64|calib=none:0|min_rows=64|trunk_mode=gptq|table=spec1-w15|plan=|trunk_from=|fisher=fish|target=", legacy);
    opts.fisher_config.max_ratio = 1.5;
    const clamped = try policyKey(t.allocator, opts, 8, 64);
    defer t.allocator.free(clamped);
    try t.expect(!std.mem.eql(u8, legacy, clamped));
}

// --- Moved from qwen4_layer_stage.zig to break qwen4 <-> qwen4_layer_stage cycle ---

const StageFixture = struct {
    work: std.testing.TmpDir,
    model: []u8,
    out: []u8,
    cfg: []u8,

    fn init(allocator: std.mem.Allocator) !StageFixture {
        const io = std.testing.io;
        var work = std.testing.tmpDir(.{});
        errdefer work.cleanup();
        try work.dir.createDirPath(io, "src");
        var src_dir = try work.dir.openDir(io, "src", .{});
        defer src_dir.close(io);
        try writeTinySource(allocator, io, src_dir);
        const model = try tmpPath(allocator, &work, "src");
        errdefer allocator.free(model);
        const out = try tmpPath(allocator, &work, "pack");
        errdefer allocator.free(out);
        _ = try run(allocator, io, tinyOptions(model, out, false), null, null);
        const cfg = try src_dir.readFileAlloc(io, "config.json", allocator, .limited(1 << 20));
        return .{ .work = work, .model = model, .out = out, .cfg = cfg };
    }

    fn deinit(self: *StageFixture, allocator: std.mem.Allocator) void {
        allocator.free(self.model);
        allocator.free(self.out);
        allocator.free(self.cfg);
        self.work.cleanup();
    }
};

fn fixtureStage(fx: *const StageFixture, layer: u32, kind: layer_stage.Kind, experts: layer_stage.Stage.Experts, root_abs: []const u8) layer_stage.Stage {
    return .{
        .layer = layer,
        .kind = kind,
        .ple_layer = 1,
        .experts = experts,
        .source_config = fx.cfg,
        .source_dir_abs = fx.model,
        .root_abs = root_abs,
        .pack_abs = fx.out,
        .trunk_bits = 8,
        .trunk_group = 64,
        .overrides = &.{},
        .ngram = .{ .bits = 16, .group = 0 },
        .eq = .{ .k_text = "2", .codebook = "spec1", .window = .w12, .table = "spec1-w15", .digest = "37f72431" },
    };
}

test "layer_stage: one layer of a pack becomes a one-layer model whose names, index and config say so" {
    try @import("../core/metal_ctx.zig").requireGpu();
    const t = std.testing;
    const io = t.io;
    var fx = try StageFixture.init(t.allocator);
    defer fx.deinit(t.allocator);
    var pack_dir = try std.Io.Dir.cwd().openDir(io, fx.out, .{ .iterate = true });
    defer pack_dir.close(io);
    var map = try layer_stage.PackMap.scan(t.allocator, io, pack_dir);
    defer map.deinit();

    try pack_dir.createDirPath(io, ".stage-root");
    var root = try pack_dir.openDir(io, ".stage-root", .{ .iterate = true });
    defer root.close(io);
    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root_abs = root_buf[0..try root.realPath(io, &root_buf)];
    try layer_stage.writeGlobals(t.allocator, io, &map, root);
    try layer_stage.writePlaceholderExperts(t.allocator, io, root, .{ .experts = @as(usize, 2), .hidden = @as(usize, 128), .inter = @as(usize, 128) }, .{ .n = 32 }, .{ .codebook = .spec1, .window = .w12, .table = @import("sushi_trellis").codebook_tables.indexOf("spec1-w15") });

    try layer_stage.stageLayer(t.allocator, io, &map, root, "real", fixtureStage(&fx, 1, .full, .{ .shard = "layer-1.safetensors" }, root_abs));
    var stage = try root.openDir(io, "real", .{ .iterate = true });
    defer stage.close(io);
    const cfg_raw = try stage.readFileAlloc(io, "config.json", t.allocator, .limited(1 << 20));
    defer t.allocator.free(cfg_raw);
    const cfg = try std.json.parseFromSlice(std.json.Value, t.allocator, cfg_raw, .{});
    defer cfg.deinit();
    const text = cfg.value.object.get("text_config").?.object;
    try t.expectEqual(@as(i64, 1), text.get("num_hidden_layers").?.integer);
    try t.expectEqual(@as(i64, 1), text.get("full_attention_interval").?.integer);
    try t.expectEqualStrings("full_attention", text.get("layer_types").?.array.items[0].string);
    try t.expectEqual(@as(i64, 1), text.get("ple_layer_ids").?.array.items[0].integer);
    try t.expectEqual(@as(i64, 0), text.get("mtp_num_hidden_layers").?.integer);
    try t.expect(cfg.value.object.get("expert_quant") != null);
    // The staged layer states the pack's own n-gram table, here an unquantized one.
    const ngram = cfg.value.object.get("ngram_table").?.object;
    try t.expectEqual(@as(i64, 16), ngram.get("bits").?.integer);
    try t.expectEqual(@as(i64, 0), ngram.get("group_size").?.integer);

    const idx_raw = try stage.readFileAlloc(io, "model.safetensors.index.json", t.allocator, .limited(1 << 20));
    defer t.allocator.free(idx_raw);
    const idx = try std.json.parseFromSlice(std.json.Value, t.allocator, idx_raw, .{});
    defer idx.deinit();
    const wm = idx.value.object.get("weight_map").?.object;
    try t.expectEqualStrings("experts.safetensors", wm.get("language_model.model.layers.0.mlp.switch_mlp.up_proj.trellis").?.string);
    try t.expectEqualStrings("globals.safetensors", wm.get("language_model.lm_head.weight").?.string);
    try t.expect(wm.get("language_model.model.layers.1.mlp.switch_mlp.up_proj.trellis") == null);

    const real_raw = try pack_dir.readFileAlloc(io, "layer-1.safetensors", t.allocator, .limited(1 << 24));
    defer t.allocator.free(real_raw);
    const real_al = try t.allocator.alignedAlloc(u8, .of(u16), real_raw.len);
    defer t.allocator.free(real_al);
    @memcpy(real_al, real_raw);
    var original = try st.parse(t.allocator, real_al);
    defer original.deinit(t.allocator);
    const moved_raw = try stage.readFileAlloc(io, "experts.safetensors", t.allocator, .limited(1 << 24));
    defer t.allocator.free(moved_raw);
    const moved_al = try t.allocator.alignedAlloc(u8, .of(u16), moved_raw.len);
    defer t.allocator.free(moved_al);
    @memcpy(moved_al, moved_raw);
    var moved = try st.parse(t.allocator, moved_al);
    defer moved.deinit(t.allocator);
    for ([_][]const u8{ "gate_proj", "up_proj", "down_proj" }) |proj| {
        for ([_][]const u8{ "trellis", "suh", "svh" }) |part| {
            var a: [160]u8 = undefined;
            var b: [160]u8 = undefined;
            const was = original.tensors.get(try std.fmt.bufPrint(&a, "language_model.model.layers.1.mlp.switch_mlp.{s}.{s}", .{ proj, part })).?;
            const now = moved.tensors.get(try std.fmt.bufPrint(&b, "language_model.model.layers.0.mlp.switch_mlp.{s}.{s}", .{ proj, part })).?;
            try t.expectEqualSlices(u8, was.bytes, now.bytes);
        }
    }
    try t.expectEqualStrings("stq", moved.metadata.get("format").?);

    var link_buf: [std.fs.max_path_bytes]u8 = undefined;
    for ([_][]const u8{ "globals.safetensors", "ngram_table.bin", "tokenizer.json" }) |name| {
        const n = try stage.readLink(io, name, &link_buf);
        try t.expect(std.fs.path.isAbsolute(link_buf[0..n]));
    }

    try layer_stage.stageLayer(t.allocator, io, &map, root, "capture", fixtureStage(&fx, 0, .linear, .placeholder, root_abs));
    var cap = try root.openDir(io, "capture", .{ .iterate = true });
    defer cap.close(io);
    const cap_cfg = try cap.readFileAlloc(io, "config.json", t.allocator, .limited(1 << 20));
    defer t.allocator.free(cap_cfg);
    const cc = try std.json.parseFromSlice(std.json.Value, t.allocator, cap_cfg, .{});
    defer cc.deinit();
    try t.expectEqual(@as(i64, 1000), cc.value.object.get("text_config").?.object.get("full_attention_interval").?.integer);
    try cap.access(io, "trunk.safetensors", .{});
}

test "layer_stage: the BF16 stage's routed experts are the source's, in the pack's router order" {
    const t = std.testing;
    const io = t.io;
    var work = t.tmpDir(.{});
    defer work.cleanup();
    try work.dir.createDirPath(io, "src");
    var src_dir = try work.dir.openDir(io, "src", .{ .iterate = true });
    defer src_dir.close(io);
    try writeTinySource(t.allocator, io, src_dir);
    var src = try source.SafetensorsSource.open(t.allocator, io, src_dir);
    defer src.deinit();
    var names = std.ArrayList([]u8).empty;
    defer {
        for (names.items) |n| t.allocator.free(n);
        names.deinit(t.allocator);
    }
    const perm = [_]u32{ 1, 0 };
    try layer_stage.writeSourceExperts(t.allocator, io, &src, &perm, 1, work.dir, &names);

    const raw = try work.dir.readFileAlloc(io, "experts.safetensors", t.allocator, .limited(1 << 24));
    defer t.allocator.free(raw);
    const al = try t.allocator.alignedAlloc(u8, .of(u16), raw.len);
    defer t.allocator.free(al);
    @memcpy(al, raw);
    var staged = try st.parse(t.allocator, al);
    defer staged.deinit(t.allocator);
    const gu = src.tensors.get("model.language_model.layers.1.mlp.experts.gate_up_proj").?;
    const dn = src.tensors.get("model.language_model.layers.1.mlp.experts.down_proj").?;
    const half = 128 * 128 * 2;
    const want = try t.allocator.alloc(u8, half);
    defer t.allocator.free(want);
    for (perm, 0..) |from, x| {
        for ([_][]const u8{ "gate_proj", "up_proj" }, 0..) |proj, which| {
            var key: [96]u8 = undefined;
            const got = staged.tensors.get(try std.fmt.bufPrint(&key, "language_model.model.layers.0.mlp.switch_mlp.{s}.weight", .{proj})).?;
            try src.readRange(gu, (2 * from + which) * half, want);
            try t.expectEqualSlices(u8, want, got.bytes[x * half ..][0..half]);
        }
        const got = staged.tensors.get("language_model.model.layers.0.mlp.switch_mlp.down_proj.weight").?;
        try src.readRange(dn, from * half, want);
        try t.expectEqualSlices(u8, want, got.bytes[x * half ..][0..half]);
    }
}

// --- Qwen4 trunk & n-gram pack writers (moved from core/pack.zig) ---
fn sortedKeys(allocator: std.mem.Allocator, src: *const source.SafetensorsSource) ![][]const u8 {
    var keys = std.ArrayList([]const u8).empty;
    errdefer keys.deinit(allocator);
    var it = src.tensors.keyIterator();
    while (it.next()) |k| try keys.append(allocator, k.*);
    std.mem.sortUnstable([]const u8, keys.items, {}, struct {
        fn lt(_: void, a: []const u8, b: []const u8) bool {
            return std.mem.lessThan(u8, a, b);
        }
    }.lt);
    return keys.toOwnedSlice(allocator);
}

fn trunkShardName(buf: []u8, n: usize) ![]const u8 {
    return std.fmt.bufPrint(buf, "model-trunk-{d:0>5}.safetensors", .{n});
}

fn record(trunk: *pack.Trunk, tensor: []const u8, file: []const u8) !void {
    const t = try trunk.allocator.dupe(u8, tensor);
    errdefer trunk.allocator.free(t);
    const f = try trunk.allocator.dupe(u8, file);
    errdefer trunk.allocator.free(f);
    try trunk.index.append(trunk.allocator, .{ .tensor = t, .file = f });
}

/// The layer a served router name belongs to (`language_model.model.layers.L.mlp.gate.weight`).
fn routerLayer(name: []const u8) ?usize {
    const head = "language_model.model.layers.";
    const tail = ".mlp.gate.weight";
    if (!std.mem.startsWith(u8, name, head) or !std.mem.endsWith(u8, name, tail) or name.len <= head.len + tail.len) return null;
    return std.fmt.parseInt(usize, name[head.len .. name.len - tail.len], 10) catch null;
}

/// Rewrites `raw` (`perm.len` rows) so its row i is the old row `perm[i]`: a planned layer's router in group order.
fn permuteRows(allocator: std.mem.Allocator, raw: []u8, perm: []const u32) !void {
    if (perm.len == 0 or raw.len % perm.len != 0) return error.RouterShape;
    const row = raw.len / perm.len;
    const old = try allocator.dupe(u8, raw);
    defer allocator.free(old);
    for (perm, 0..) |from, i| {
        if (from >= perm.len) return error.RouterShape;
        @memcpy(raw[i * row ..][0..row], old[from * row ..][0..row]);
    }
}

/// The trunk of a Qwen pack from the source; `perms[L]`, where set, is layer L's stored router order (row i is
/// source expert `perms[L][i]`), so a rate-grouped layer's router follows its groups.
pub fn writeQwenTrunk(
    allocator: std.mem.Allocator,
    io: std.Io,
    dir: std.Io.Dir,
    src: *const source.SafetensorsSource,
    trunk_bits: u32,
    trunk_group: u32,
    perms: []const ?[]const u32,
) !pack.Trunk {
    var trunk = pack.Trunk{ .allocator = allocator };
    errdefer trunk.deinit();
    const keys = try sortedKeys(allocator, src);
    defer allocator.free(keys);

    var builder = pack.ShardBuilder.init(allocator);
    defer builder.deinit();
    var pending = std.ArrayList([]u8).empty;
    defer {
        for (pending.items) |p| allocator.free(p);
        pending.deinit(allocator);
    }
    const meta = [_][2][]const u8{.{ "format", "mlx" }};
    var shard_no: usize = 0;
    var file_buf: [64]u8 = undefined;

    for (keys) |key| {
        if (pack.qwenIsExpertOrNgram(key)) continue;
        var name_buf: [256]u8 = undefined;
        const served = try pack.qwenServedName(&name_buf, key);
        const loc = src.tensors.get(key).?;
        const action = source.trunkSpecForTensor(.qwen4_exp, key, loc.dtype, loc.shape, trunk_bits, trunk_group);
        const nbytes = loc.end - loc.start;
        const raw = try allocator.alloc(u8, nbytes);
        defer allocator.free(raw);
        try src.readRange(loc, 0, raw);

        switch (action) {
            .retain_source => {
                if (routerLayer(served)) |layer| if (layer < perms.len) if (perms[layer]) |perm| try permuteRows(allocator, raw, perm);
                try builder.add(served, loc.dtype, loc.shape, raw);
                try pending.ensureUnusedCapacity(allocator, 1);
                pending.appendAssumeCapacity(try allocator.dupe(u8, served));
            },
            .retain_plus_one => {
                for (0..raw.len / 2) |i| {
                    const word = std.mem.readInt(u16, raw[i * 2 ..][0..2], .little);
                    const plus = pack.bf16FromF32(@as(f32, @bitCast(@as(u32, word) << 16)) + 1.0);
                    std.mem.writeInt(u16, raw[i * 2 ..][0..2], plus, .little);
                }
                try builder.add(served, loc.dtype, loc.shape, raw);
                try pending.ensureUnusedCapacity(allocator, 1);
                pending.appendAssumeCapacity(try allocator.dupe(u8, served));
            },
            .retain_conv_last => {
                try builder.add(served, loc.dtype, &.{ loc.shape[0], loc.shape[2], loc.shape[1] }, raw);
                try pending.ensureUnusedCapacity(allocator, 1);
                pending.appendAssumeCapacity(try allocator.dupe(u8, served));
            },
            .retain_channels_last => {
                const moved = try allocator.alloc(u8, raw.len);
                defer allocator.free(moved);
                const o = loc.shape[0];
                const i = loc.shape[1];
                const inner = loc.shape[2] * loc.shape[3] * loc.shape[4];
                for (0..o) |oi| for (0..i) |ii| for (0..inner) |k| {
                    @memcpy(moved[((oi * inner + k) * i + ii) * 2 ..][0..2], raw[((oi * i + ii) * inner + k) * 2 ..][0..2]);
                };
                try builder.add(served, loc.dtype, &.{ loc.shape[0], loc.shape[2], loc.shape[3], loc.shape[4], loc.shape[1] }, moved);
                try pending.ensureUnusedCapacity(allocator, 1);
                pending.appendAssumeCapacity(try allocator.dupe(u8, served));
            },
            .affine => |a| {
                const rows = loc.shape[0];
                const cols = loc.shape[1];
                const words: []align(1) const u16 = std.mem.bytesAsSlice(u16, raw);
                const bf = try allocator.alloc(u16, words.len);
                defer allocator.free(bf);
                @memcpy(bf, words);
                var triple = try affine.quantizeAffineBf16(allocator, bf, rows, cols, a.bits, a.group_size);
                defer triple.deinit(allocator);
                const base = served[0 .. served.len - ".weight".len];
                var nm: [272]u8 = undefined;
                const parts = [_]struct { suffix: []const u8, dtype: []const u8, bytes: []const u8, cols: usize }{
                    .{ .suffix = ".weight", .dtype = "U32", .bytes = std.mem.sliceAsBytes(triple.weight), .cols = triple.w_cols },
                    .{ .suffix = ".scales", .dtype = "BF16", .bytes = std.mem.sliceAsBytes(triple.scales), .cols = triple.s_cols },
                    .{ .suffix = ".biases", .dtype = "BF16", .bytes = std.mem.sliceAsBytes(triple.biases), .cols = triple.s_cols },
                };
                for (parts) |part| {
                    const full = try std.fmt.bufPrint(&nm, "{s}{s}", .{ base, part.suffix });
                    try builder.add(full, part.dtype, &.{ rows, part.cols }, part.bytes);
                    try pending.ensureUnusedCapacity(allocator, 1);
                    pending.appendAssumeCapacity(try allocator.dupe(u8, full));
                }
                if (a.override_in_config) {
                    const owned = try allocator.dupe(u8, base);
                    errdefer allocator.free(owned);
                    try trunk.overrides.append(allocator, .{ .base = owned, .bits = a.bits, .group = a.group_size });
                }
            },
        }
        if (builder.size() >= pack.flush_bytes) {
            const file = try trunkShardName(&file_buf, shard_no);
            try builder.flush(io, dir, file, &meta);
            for (pending.items) |p| try record(&trunk, p, file);
            for (pending.items) |p| allocator.free(p);
            pending.clearRetainingCapacity();
            shard_no += 1;
        }
    }
    if (builder.count != 0) {
        const file = try trunkShardName(&file_buf, shard_no);
        try builder.flush(io, dir, file, &meta);
        for (pending.items) |p| try record(&trunk, p, file);
        shard_no += 1;
    }
    trunk.shard_files = shard_no;
    return trunk;
}

/// Preserve the source's original BF16 `ngram_embedding.shard_*.weight` tensors in standard
/// `.safetensors` shards (`ngram-00000.safetensors`, ...) so quantized packs need no custom
/// `ngram_table.bin` format. Pure n-gram source shards are APFS CoW-cloned verbatim; mixed
/// shards have only their n-gram tensors stream-copied verbatim.
pub fn writeNgramShards(
    allocator: std.mem.Allocator,
    io: std.Io,
    src_dir: std.Io.Dir,
    out_dir: std.Io.Dir,
    src: *const source.SafetensorsSource,
) !?pack.NgramResult {
    var shards = std.ArrayList(NgramShard).empty;
    defer shards.deinit(allocator);
    const total_per_file = try allocator.alloc(usize, src.shards.len);
    defer allocator.free(total_per_file);
    @memset(total_per_file, 0);
    const ngram_per_file = try allocator.alloc(usize, src.shards.len);
    defer allocator.free(ngram_per_file);
    @memset(ngram_per_file, 0);

    var layer: ?usize = null;
    var it = src.tensors.iterator();
    while (it.next()) |e| {
        total_per_file[e.value_ptr.shard_idx] += 1;
        const parsed = (try ngramShardIndex(e.key_ptr.*)) orelse continue;
        if (layer) |l| {
            if (l != parsed.layer) return error.UnknownSourceTensor;
        } else layer = parsed.layer;
        ngram_per_file[e.value_ptr.shard_idx] += 1;
        try shards.append(allocator, .{ .key = e.key_ptr.*, .index = parsed.shard });
    }
    if (shards.items.len == 0) return null;
    std.mem.sortUnstable(NgramShard, shards.items, {}, struct {
        fn lt(_: void, a: NgramShard, b: NgramShard) bool {
            return a.index < b.index;
        }
    }.lt);
    for (shards.items, 0..) |sh, i| if (sh.index != i) return error.UnknownSourceTensor;

    const first = src.tensors.get(shards.items[0].key).?;
    if (!std.mem.eql(u8, first.dtype, "BF16") or first.shape.len != 2) return error.TrunkShapeUnsupported;
    const rps = first.shape[0];
    const dim = first.shape[1];
    for (shards.items) |sh| {
        const loc = src.tensors.get(sh.key).?;
        if (!std.mem.eql(u8, loc.dtype, "BF16") or loc.shape.len != 2 or loc.shape[0] != rps or loc.shape[1] != dim) return error.TrunkShapeUnsupported;
    }

    // Visit source shard files in deterministic first-ngram-index order.
    var file_order = std.ArrayList(usize).empty;
    defer file_order.deinit(allocator);
    const seen_file = try allocator.alloc(bool, src.shards.len);
    defer allocator.free(seen_file);
    @memset(seen_file, false);
    for (shards.items) |sh| {
        const fi = src.tensors.get(sh.key).?.shard_idx;
        if (!seen_file[fi]) {
            seen_file[fi] = true;
            try file_order.append(allocator, fi);
        }
    }

    const chunk = try allocator.alloc(u8, 16 << 20);
    defer allocator.free(chunk);
    for (file_order.items, 0..) |fi, out_idx| {
        var name_buf: [64]u8 = undefined;
        const dst_name = try std.fmt.bufPrint(&name_buf, "ngram-{d:0>5}.safetensors", .{out_idx});
        if (ngram_per_file[fi] == total_per_file[fi]) {
            try pack.cloneOrCopyShard(io, src_dir, src.shards[fi], out_dir, dst_name);
            continue;
        }
        // Mixed source shard: stream-copy only its n-gram tensors verbatim with original keys.
        var head = std.ArrayList(u8).empty;
        defer head.deinit(allocator);
        try head.append(allocator, '{');
        var data_off: u64 = 0;
        var first_entry = true;
        for (shards.items) |sh| {
            const loc = src.tensors.get(sh.key).?;
            if (loc.shard_idx != fi) continue;
            const len = loc.end - loc.start;
            if (!first_entry) try head.append(allocator, ',');
            first_entry = false;
            try head.print(allocator, "{f}:{{\"dtype\":\"BF16\",\"shape\":[{d},{d}],\"data_offsets\":[{d},{d}]}}", .{
                std.json.fmt(sh.key, .{}),
                loc.shape[0],
                loc.shape[1],
                data_off,
                data_off + len,
            });
            data_off += len;
        }
        try head.append(allocator, '}');
        while (head.items.len % 8 != 0) try head.append(allocator, ' ');

        var tmp_buf: [72]u8 = undefined;
        const tmp_name = try std.fmt.bufPrint(&tmp_buf, ".{s}.tmp", .{dst_name});
        errdefer out_dir.deleteFile(io, tmp_name) catch {};
        var out_f = try out_dir.createFile(io, tmp_name, .{});
        {
            defer out_f.close(io);
            var len_buf: [8]u8 = undefined;
            std.mem.writeInt(u64, &len_buf, head.items.len, .little);
            try out_f.writeStreamingAll(io, &len_buf);
            try out_f.writeStreamingAll(io, head.items);
            for (shards.items) |sh| {
                const loc = src.tensors.get(sh.key).?;
                if (loc.shard_idx != fi) continue;
                const total = loc.end - loc.start;
                var at: u64 = 0;
                while (at < total) {
                    const n: usize = @intCast(@min(chunk.len, total - at));
                    try src.readRange(loc, at, chunk[0..n]);
                    try out_f.writeStreamingAll(io, chunk[0..n]);
                    at += n;
                }
            }
            try shard.fullSync(out_f.handle);
        }
        try out_dir.rename(tmp_name, out_dir, dst_name, io);
        try shard.fullSyncDir(out_dir);
    }

    return .{ .rows = rps * shards.items.len, .dim = dim, .shards = shards.items.len };
}

const NgramShard = struct { key: []const u8, index: usize };

fn ngramShardIndex(key: []const u8) !?struct { layer: usize, shard: usize } {
    const at = std.mem.indexOf(u8, key, pack.ngram_marker) orelse return null;
    // A key shorter than the prefix that holds the marker has no layer text: slicing it would run backwards.
    if (at < "model.language_model.layers.".len) return error.UnknownSourceTensor;
    const layer_text = key["model.language_model.layers.".len..at];
    const tail = key[at + pack.ngram_marker.len ..];
    const dot = std.mem.indexOfScalar(u8, tail, '.') orelse return error.UnknownSourceTensor;
    const layer = std.fmt.parseInt(usize, layer_text, 10) catch return error.UnknownSourceTensor;
    const shard_idx = std.fmt.parseInt(usize, tail[0..dot], 10) catch return error.UnknownSourceTensor;
    return .{ .layer = layer, .shard = shard_idx };
}

pub fn writeNgramTable(
    allocator: std.mem.Allocator,
    io: std.Io,
    dir: std.Io.Dir,
    src: *const source.SafetensorsSource,
    spec: pack.NgramSpec,
) !?pack.NgramResult {
    var shards = std.ArrayList(NgramShard).empty;
    defer shards.deinit(allocator);
    var layer: ?usize = null;
    var it = src.tensors.keyIterator();
    while (it.next()) |k| {
        const parsed = (try ngramShardIndex(k.*)) orelse continue;
        if (layer) |l| {
            if (l != parsed.layer) return error.UnknownSourceTensor;
        } else layer = parsed.layer;
        try shards.append(allocator, .{ .key = k.*, .index = parsed.shard });
    }
    if (shards.items.len == 0) return null;
    std.mem.sortUnstable(NgramShard, shards.items, {}, struct {
        fn lt(_: void, a: NgramShard, b: NgramShard) bool {
            return a.index < b.index;
        }
    }.lt);
    for (shards.items, 0..) |sh, i| if (sh.index != i) return error.UnknownSourceTensor;

    const first = src.tensors.get(shards.items[0].key).?;
    if (!std.mem.eql(u8, first.dtype, "BF16") or first.shape.len != 2) return error.TrunkShapeUnsupported;
    const rps = first.shape[0];
    const dim = first.shape[1];
    if (spec.group == 0 or dim % spec.group != 0 or (dim * spec.bits) % 32 != 0) return error.TrunkShapeUnsupported;
    for (shards.items) |sh| {
        const loc = src.tensors.get(sh.key).?;
        if (!std.mem.eql(u8, loc.dtype, "BF16") or loc.shape.len != 2 or loc.shape[0] != rps or loc.shape[1] != dim) return error.TrunkShapeUnsupported;
    }
    const total_rows: usize = rps * shards.items.len;
    const wc = dim * spec.bits / 32;
    const sc = dim / spec.group;
    const w_bytes = total_rows * wc * 4;
    const s_bytes = total_rows * sc * 2;

    var head = std.ArrayList(u8).empty;
    defer head.deinit(allocator);
    try head.print(allocator, "{{\"__metadata__\":{{\"format\":\"mlx-serve-ngram\",\"bits\":\"{d}\",\"group_size\":\"{d}\"}}", .{ spec.bits, spec.group });
    try head.print(allocator, ",\"weight\":{{\"dtype\":\"U32\",\"shape\":[{d},{d}],\"data_offsets\":[0,{d}]}}", .{ total_rows, wc, w_bytes });
    try head.print(allocator, ",\"scales\":{{\"dtype\":\"BF16\",\"shape\":[{d},{d}],\"data_offsets\":[{d},{d}]}}", .{ total_rows, sc, w_bytes, w_bytes + s_bytes });
    try head.print(allocator, ",\"biases\":{{\"dtype\":\"BF16\",\"shape\":[{d},{d}],\"data_offsets\":[{d},{d}]}}}}", .{ total_rows, sc, w_bytes + s_bytes, w_bytes + 2 * s_bytes });
    while (head.items.len % 8 != 0) try head.append(allocator, ' ');
    var len_buf: [8]u8 = undefined;
    std.mem.writeInt(u64, &len_buf, head.items.len, .little);
    const data_at: u64 = 8 + head.items.len;

    const tmp_name = ".ngram_table.bin.tmp";
    var file = try dir.createFile(io, tmp_name, .{});
    errdefer dir.deleteFile(io, tmp_name) catch {};
    {
        defer file.close(io);
        try file.writeStreamingAll(io, &len_buf);
        try file.writeStreamingAll(io, head.items);
        const chunk_rows: usize = 8192;
        const raw = try allocator.alloc(u8, chunk_rows * dim * 2);
        defer allocator.free(raw);
        const bf = try allocator.alloc(u16, chunk_rows * dim);
        defer allocator.free(bf);
        for (shards.items, 0..) |sh, si| {
            const loc = src.tensors.get(sh.key).?;
            var r0: usize = 0;
            while (r0 < rps) {
                const n = @min(chunk_rows, rps - r0);
                const bytes = raw[0 .. n * dim * 2];
                try src.readRange(loc, @intCast(r0 * dim * 2), bytes);
                for (bf[0 .. n * dim], 0..) |*v, i| v.* = std.mem.readInt(u16, bytes[i * 2 ..][0..2], .little);
                var triple = try affine.quantizeAffineBf16(allocator, bf[0 .. n * dim], n, dim, spec.bits, spec.group);
                defer triple.deinit(allocator);
                const row0 = si * rps + r0;
                try file.writePositionalAll(io, std.mem.sliceAsBytes(triple.weight), data_at + row0 * wc * 4);
                try file.writePositionalAll(io, std.mem.sliceAsBytes(triple.scales), data_at + w_bytes + row0 * sc * 2);
                try file.writePositionalAll(io, std.mem.sliceAsBytes(triple.biases), data_at + w_bytes + s_bytes + row0 * sc * 2);
                r0 += n;
            }
        }
    }
    try dir.rename(tmp_name, dir, "ngram_table.bin", io);
    return .{ .rows = total_rows, .dim = dim, .shards = shards.items.len };
}

test "pack: the Qwen trunk is renamed, affine-quantized by rule, and the experts and n-gram shards are left out" {
    const t = std.testing;
    const io = t.io;
    const specs = [_]pack.fixture.Spec{
        .{ .name = "model.language_model.embed_tokens.weight", .dtype = "BF16", .shape = &.{ 256, 128 } },
        .{ .name = "model.language_model.layers.0.self_attn.q_proj.weight", .dtype = "BF16", .shape = &.{ 128, 128 } },
        .{ .name = "model.language_model.layers.0.linear_attn.in_proj_z.weight", .dtype = "BF16", .shape = &.{ 128, 256 } },
        .{ .name = "model.language_model.layers.0.linear_attn.A_log", .dtype = "F32", .shape = &.{16} },
        .{ .name = "model.language_model.layers.0.mlp.gate.weight", .dtype = "BF16", .shape = &.{ 8, 128 } },
        .{ .name = "model.language_model.layers.0.mlp.experts.gate_up_proj", .dtype = "BF16", .shape = &.{ 2, 256, 128 } },
        .{ .name = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight", .dtype = "BF16", .shape = &.{ 16, 32 } },
        .{ .name = "model.visual.blocks.0.attn.qkv.weight", .dtype = "BF16", .shape = &.{ 64, 128 } },
        .{ .name = "mtp.fc_hidden.weight", .dtype = "BF16", .shape = &.{ 128, 256 } },
        .{ .name = "lm_head.weight", .dtype = "BF16", .shape = &.{ 256, 256 } },
    };
    var src_dir = t.tmpDir(.{});
    defer src_dir.cleanup();
    try pack.fixture.write(t.allocator, io, src_dir.dir, &specs);
    var src = try source.SafetensorsSource.open(t.allocator, io, src_dir.dir);
    defer src.deinit();

    var out_dir = t.tmpDir(.{});
    defer out_dir.cleanup();
    var trunk = try writeQwenTrunk(t.allocator, io, out_dir.dir, &src, 8, 64, &.{});
    defer trunk.deinit();
    try t.expectEqual(@as(usize, 1), trunk.shard_files);

    const raw = try out_dir.dir.readFileAlloc(io, "model-trunk-00000.safetensors", t.allocator, .limited(1 << 24));
    defer t.allocator.free(raw);
    const aligned = try t.allocator.alignedAlloc(u8, .of(u16), raw.len);
    defer t.allocator.free(aligned);
    @memcpy(aligned, raw);
    var file = try st.parse(t.allocator, aligned);
    defer file.deinit(t.allocator);

    const must_exist = [_][]const u8{
        "language_model.model.embed_tokens.weight",              "language_model.model.embed_tokens.scales",
        "language_model.model.layers.0.self_attn.q_proj.biases", "language_model.model.layers.0.linear_attn.in_proj_z.scales",
        "language_model.model.layers.0.linear_attn.A_log",       "language_model.model.layers.0.mlp.gate.weight",
        "vision_tower.blocks.0.attn.qkv.weight",                 "language_model.mtp.fc_hidden.weight",
        "language_model.lm_head.biases",
    };
    for (must_exist) |name| try t.expect(file.tensors.get(name) != null);
    try t.expect(file.tensors.get("language_model.model.layers.0.mlp.gate.scales") == null);
    try t.expect(file.tensors.get("vision_tower.blocks.0.attn.qkv.scales") == null);
    var it = file.tensors.keyIterator();
    while (it.next()) |k| {
        try t.expect(std.mem.indexOf(u8, k.*, "experts") == null);
        try t.expect(std.mem.indexOf(u8, k.*, "ngram") == null);
    }
    try t.expectEqual(@as(usize, trunk.index.items.len), file.tensors.count());

    const z = file.tensors.get("language_model.model.layers.0.linear_attn.in_proj_z.scales").?;
    try t.expectEqual(@as(usize, 4), z.shape[1]);
    const lm = file.tensors.get("language_model.lm_head.scales").?;
    try t.expectEqual(@as(usize, 4), lm.shape[1]);
    const q = file.tensors.get("language_model.model.layers.0.self_attn.q_proj.scales").?;
    try t.expectEqual(@as(usize, 2), q.shape[1]);

    try t.expectEqual(@as(usize, 0), trunk.overrides.items.len);
    var nb: [32]u8 = undefined;
    try expectError(error.UnknownSourceTensor, pack.qwenServedName(&nb, "unknown.tensor"));
}

test "pack: the Qwen trunk stores norm weights as one plus the source, conv kernels as [C,K,1] and the patch embedding channels-last" {
    const t = std.testing;
    const io = t.io;
    const specs = [_]pack.fixture.Spec{
        .{ .name = "model.language_model.layers.0.self_attn.q_norm.weight", .dtype = "BF16", .shape = &.{64} },
        .{ .name = "model.language_model.layers.0.attn_hyper_connection.hc_norm.weight", .dtype = "BF16", .shape = &.{64} },
        .{ .name = "mtp.pre_fc_norm_hidden.weight", .dtype = "BF16", .shape = &.{64} },
        .{ .name = "model.language_model.layers.0.linear_attn.norm.weight", .dtype = "BF16", .shape = &.{64} },
        .{ .name = "model.visual.blocks.0.norm1.weight", .dtype = "BF16", .shape = &.{64} },
        .{ .name = "model.language_model.layers.0.linear_attn.conv1d.weight", .dtype = "BF16", .shape = &.{ 96, 1, 4 } },
        .{ .name = "model.visual.patch_embed.proj.weight", .dtype = "BF16", .shape = &.{ 6, 3, 2, 4, 4 } },
    };
    var src_dir = t.tmpDir(.{});
    defer src_dir.cleanup();
    try pack.fixture.write(t.allocator, io, src_dir.dir, &specs);
    var src = try source.SafetensorsSource.open(t.allocator, io, src_dir.dir);
    defer src.deinit();
    var out_dir = t.tmpDir(.{});
    defer out_dir.cleanup();
    var trunk = try writeQwenTrunk(t.allocator, io, out_dir.dir, &src, 8, 64, &.{});
    defer trunk.deinit();

    const raw = try out_dir.dir.readFileAlloc(io, "model-trunk-00000.safetensors", t.allocator, .limited(1 << 24));
    defer t.allocator.free(raw);
    const aligned = try t.allocator.alignedAlloc(u8, .of(u16), raw.len);
    defer t.allocator.free(aligned);
    @memcpy(aligned, raw);
    var file = try st.parse(t.allocator, aligned);
    defer file.deinit(t.allocator);

    const source_words = struct {
        fn read(allocator: std.mem.Allocator, s: *const source.SafetensorsSource, key: []const u8) ![]u16 {
            const loc = s.tensors.get(key).?;
            const bytes = try allocator.alloc(u8, loc.end - loc.start);
            defer allocator.free(bytes);
            try s.readRange(loc, 0, bytes);
            const words = try allocator.alloc(u16, bytes.len / 2);
            for (words, 0..) |*w, i| w.* = std.mem.readInt(u16, bytes[i * 2 ..][0..2], .little);
            return words;
        }
    }.read;

    const plus_one = [_][2][]const u8{
        .{ "model.language_model.layers.0.self_attn.q_norm.weight", "language_model.model.layers.0.self_attn.q_norm.weight" },
        .{ "model.language_model.layers.0.attn_hyper_connection.hc_norm.weight", "language_model.model.layers.0.attn_hyper_connection.hc_norm.weight" },
        .{ "mtp.pre_fc_norm_hidden.weight", "language_model.mtp.pre_fc_norm_hidden.weight" },
    };
    for (plus_one) |pair| {
        const words = try source_words(t.allocator, &src, pair[0]);
        defer t.allocator.free(words);
        const got = st.slice(u16, file.tensors.get(pair[1]).?);
        try t.expectEqual(words.len, got.len);
        for (words, got) |w, g| try t.expectEqual(pack.bf16FromF32(@as(f32, @bitCast(@as(u32, w) << 16)) + 1.0), g);
    }
    for ([_][2][]const u8{
        .{ "model.language_model.layers.0.linear_attn.norm.weight", "language_model.model.layers.0.linear_attn.norm.weight" },
        .{ "model.visual.blocks.0.norm1.weight", "vision_tower.blocks.0.norm1.weight" },
    }) |pair| {
        const words = try source_words(t.allocator, &src, pair[0]);
        defer t.allocator.free(words);
        try t.expectEqualSlices(u16, words, st.slice(u16, file.tensors.get(pair[1]).?));
    }

    const conv = file.tensors.get("language_model.model.layers.0.linear_attn.conv1d.weight").?;
    try t.expectEqualSlices(usize, &.{ 96, 4, 1 }, conv.shape);
    const conv_src = try source_words(t.allocator, &src, "model.language_model.layers.0.linear_attn.conv1d.weight");
    defer t.allocator.free(conv_src);
    try t.expectEqualSlices(u16, conv_src, st.slice(u16, conv));

    const patch = file.tensors.get("vision_tower.patch_embed.proj.weight").?;
    try t.expectEqualSlices(usize, &.{ 6, 2, 4, 4, 3 }, patch.shape);
    const patch_src = try source_words(t.allocator, &src, "model.visual.patch_embed.proj.weight");
    defer t.allocator.free(patch_src);
    const patch_got = st.slice(u16, patch);
    for (0..6) |o| for (0..3) |i| for (0..2) |a| for (0..4) |b| for (0..4) |c| {
        try t.expectEqual(patch_src[(((o * 3 + i) * 2 + a) * 4 + b) * 4 + c], patch_got[(((o * 2 + a) * 4 + b) * 4 + c) * 3 + i]);
    };
}

test "pack: the n-gram shards merge into one 4-bit group-32 table the engine's reader describes" {
    const t = std.testing;
    const io = t.io;
    const specs = [_]pack.fixture.Spec{
        .{ .name = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight", .dtype = "BF16", .shape = &.{ 24, 64 } },
        .{ .name = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight", .dtype = "BF16", .shape = &.{ 24, 64 } },
        .{ .name = "model.language_model.embed_tokens.weight", .dtype = "BF16", .shape = &.{ 8, 64 } },
    };
    var src_dir = t.tmpDir(.{});
    defer src_dir.cleanup();
    try pack.fixture.write(t.allocator, io, src_dir.dir, &specs);
    var src = try source.SafetensorsSource.open(t.allocator, io, src_dir.dir);
    defer src.deinit();

    var out_dir = t.tmpDir(.{});
    defer out_dir.cleanup();
    const result = (try writeNgramTable(t.allocator, io, out_dir.dir, &src, .{})).?;
    try t.expectEqual(@as(u64, 48), result.rows);
    try t.expectEqual(@as(usize, 64), result.dim);
    try t.expectEqual(@as(usize, 2), result.shards);

    const raw = try out_dir.dir.readFileAlloc(io, "ngram_table.bin", t.allocator, .limited(1 << 24));
    defer t.allocator.free(raw);
    const aligned = try t.allocator.alignedAlloc(u8, .of(u16), raw.len);
    defer t.allocator.free(aligned);
    @memcpy(aligned, raw);
    var file = try st.parse(t.allocator, aligned);
    defer file.deinit(t.allocator);
    try t.expectEqualStrings("mlx-serve-ngram", file.metadata.get("format").?);
    try t.expectEqualStrings("4", file.metadata.get("bits").?);
    try t.expectEqualStrings("32", file.metadata.get("group_size").?);
    const w = file.tensors.get("weight").?;
    try t.expectEqualSlices(usize, &.{ 48, 8 }, w.shape);
    try t.expectEqualSlices(usize, &.{ 48, 2 }, file.tensors.get("scales").?.shape);

    const want = try t.allocator.alloc(u16, 48 * 64);
    defer t.allocator.free(want);
    for ([_][]const u8{ "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight", "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight" }, 0..) |key, i| {
        const loc = src.tensors.get(key).?;
        const bytes = try t.allocator.alloc(u8, 24 * 64 * 2);
        defer t.allocator.free(bytes);
        try src.readRange(loc, 0, bytes);
        for (want[i * 24 * 64 ..][0 .. 24 * 64], 0..) |*v, j| v.* = std.mem.readInt(u16, bytes[j * 2 ..][0..2], .little);
    }
    var triple = try affine.quantizeAffineBf16(t.allocator, want, 48, 64, 4, 32);
    defer triple.deinit(t.allocator);
    try t.expectEqualSlices(u32, triple.weight, st.slice(u32, w));
    try t.expectEqualSlices(u16, triple.scales, st.slice(u16, file.tensors.get("scales").?));
    try t.expectEqualSlices(u16, triple.biases, st.slice(u16, file.tensors.get("biases").?));

    var none_dir = t.tmpDir(.{});
    defer none_dir.cleanup();
    try t.expect((try writeNgramTable(t.allocator, io, none_dir.dir, &src, .{ .bits = 4, .group = 32 })) != null);
}

test "pack: an n-gram key shorter than the prefix is refused, not sliced backwards" {
    const t = std.testing;
    try t.expect((try ngramShardIndex("model.language_model.embed_tokens.weight")) == null);
    try t.expect((try ngramShardIndex("ple.ple_embedding.ngram_embedding.shard_0.weight")) == null);
    try expectError(error.UnknownSourceTensor, ngramShardIndex(".ple.ple_embedding.ngram_embedding.shard_0.weight"));
    const parsed = (try ngramShardIndex("model.language_model.layers.7.ple.ple_embedding.ngram_embedding.shard_3.weight")).?;
    try t.expectEqual(@as(usize, 7), parsed.layer);
    try t.expectEqual(@as(usize, 3), parsed.shard);
}

test "pack: an n-gram table write that fails removes its temp file" {
    const t = std.testing;
    const io = t.io;
    const specs = [_]pack.fixture.Spec{
        .{ .name = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight", .dtype = "BF16", .shape = &.{ 24, 64 } },
    };
    var src_dir = t.tmpDir(.{});
    defer src_dir.cleanup();
    try pack.fixture.write(t.allocator, io, src_dir.dir, &specs);
    var src = try source.SafetensorsSource.open(t.allocator, io, src_dir.dir);
    defer src.deinit();

    var out_dir = t.tmpDir(.{});
    defer out_dir.cleanup();

    // A file-size limit makes the first write fail after the temp file exists.
    const saved = try std.posix.getrlimit(.FSIZE);
    defer std.posix.setrlimit(.FSIZE, saved) catch {};
    const ignore = std.posix.Sigaction{ .handler = .{ .handler = std.posix.SIG.IGN }, .mask = std.posix.sigemptyset(), .flags = 0 };
    var saved_act: std.posix.Sigaction = undefined;
    std.posix.sigaction(std.posix.SIG.XFSZ, &ignore, &saved_act);
    defer std.posix.sigaction(std.posix.SIG.XFSZ, &saved_act, null);
    try std.posix.setrlimit(.FSIZE, .{ .cur = 4, .max = saved.max });

    try expectError(error.FileTooBig, writeNgramTable(t.allocator, io, out_dir.dir, &src, .{}));
    try expectError(error.FileNotFound, out_dir.dir.access(io, ".ngram_table.bin.tmp", .{}));
}

test "source: qwen4 readGeometry rejects u32 overflow in num_hidden_layers and ple_layer_ids with SourceConfigInvalid" {
    const t = std.testing;
    const empty = source.SafetensorsSource{
        .allocator = t.allocator,
        .root_path = &.{},
        .shards = &.{},
        .tensors = .init(t.allocator),
    };
    try expectError(
        error.SourceConfigInvalid,
        readGeometry(
            t.allocator,
            "{\"num_hidden_layers\":5000000000,\"num_experts\":8,\"hidden_size\":64,\"moe_intermediate_size\":64}",
            &empty,
        ),
    );
    try expectError(
        error.SourceConfigInvalid,
        readGeometry(
            t.allocator,
            "{\"num_hidden_layers\":2,\"num_experts\":8,\"hidden_size\":64,\"moe_intermediate_size\":64,\"ple_layer_ids\":[5000000000]}",
            &empty,
        ),
    );
    const ok = try readGeometry(
        t.allocator,
        "{\"num_hidden_layers\":2,\"num_experts\":8,\"hidden_size\":64,\"moe_intermediate_size\":64,\"ple_layer_ids\":[2]}",
        &empty,
    );
    try t.expectEqual(@as(u32, 2), ok.layers);
    try t.expectEqual(@as(u32, 1), ok.ple_layer);
}
