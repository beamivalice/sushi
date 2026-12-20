//! Hy4-Flash (`hy_v4_flash`) STQ packs. The routed experts are PAIR1 rate groups, the fused `gate_up_proj`
//! `[E, 2I, L]` split into gate (rows 0..I) and up (rows I..2I), the router rows in group order. The trunk linears on
//! the 128 grid (attention, dense layer 0, shared expert, latent down/up, the DFly2 drafter's), the embedding and the
//! head are SPEC1 K6 banks. The Engram tables are the source shards cloned (BF16, as stored). Every other tensor is
//! copied as stored.
//! The codes (`Codes`): `synthetic` writes random trellis codes, scales matched to each source tensor's RMS, with no
//! Hessian and no search: the real format byte for byte, weights that mean nothing, for building kernels and loaders.
//! `identity_hessian` rounds every bank by LDLQ and the trellis search against an identity Hessian (no calibration
//! capture): real weights, a correctness fixture rather than a quality pack. `capture` takes the Hessians from a stored
//! calibration capture (`calib/`, DeepSeek-V4.1's contract): each MoE layer's routed experts from the routed rows of
//! `mlp-in-LL` (the latent `lat` the experts read, `route-LL`), down from the source expert's clamped SwiGLU over the
//! same rows; the trunk linears from the X^T X sums `trunk-LL` (`layers.L.<tap kind>`) and the head from `trunk-head`
//! (`head_in`). The embedding and the DFly2 drafter have no capture and round against the identity.
const std = @import("std");
const io_util = @import("mlx_host").io_util;
const host = @import("mlx_host");
const api = @import("sushi_exl3");
const format = api.format;
const codebook_tables = api.codebook_tables;
const source = @import("../core/source.zig");
const shard = @import("../core/shard.zig");
const pack = @import("../core/pack.zig");
const st = @import("../core/safetensors.zig");
const rate_plan = @import("../pipeline/rate_plan.zig");
const pool_mod = @import("../core/pool.zig");
const encode = @import("../codecs/encode.zig");
const drv = @import("../pipeline/stq_driver.zig");
const metal_ctx = @import("../core/metal_ctx.zig");
const pair_search = @import("../codecs/pair_search.zig");
const expectError = @import("../core/test_expect.zig").expectError;

const hy4_config = host.hy4_config;
const census = host.hy4_census;

pub const default_trunk_rate = format.Rate{ .n = 96 };
pub const default_min_rows = drv.default_min_rows;
pub const trunk_dec = drv.trunk_dec;
pub const default_expert_dec = drv.default_expert_dec;
pub const Codes = drv.Codes;
pub const Sink = drv.Sink;

pub const Options = struct {
    model_dir: []const u8,
    out_dir: []const u8,
    /// The routed experts' rate where the plan names none.
    rate: format.Rate,
    plan: ?*const rate_plan.Plan = null,
    /// The routed experts' codec: PAIR1 (K1.5 to K4) or SPEC1 `spec1-w15` (any K the table holds).
    expert_dec: format.Decode = default_expert_dec,
    /// Every trunk, embedding and head bank's rate.
    trunk_rate: format.Rate = default_trunk_rate,
    /// The DFly2 drafter's banks' rate; null: `trunk_rate`.
    drafter_rate: ?format.Rate = null,
    /// Only these layers' expert and trunk shards, nothing else (a timing run): no drafter, globals, index or config.
    only_layers: ?[]const u32 = null,
    codes: Codes,
    /// The capture's `calib/` directory (`codes` `.capture`).
    capture_dir: []const u8 = "",
    /// Fewer routed rows (or summed rows) than this round against the identity, counted in the summary.
    min_rows: u64 = default_min_rows,
    /// Experts per search batch: the converter's peak memory.
    batch: usize = 16,
    pin_pass: u32 = encode.default_pin_pass,
    pair1_i8_aware: ?pair_search.Pair1I8Aware = null,
    /// Continue an interrupted pack in `out_dir`: a shard already stamped with this run's `pack_revision` is kept.
    resuming: bool = false,
    /// Seeds every synthetic tensor's codes, with its name.
    seed: u64 = 0x4879_3453_594e_5448,
    version: []const u8,

    pub fn drafterRate(self: *const Options) format.Rate {
        return self.drafter_rate orelse self.trunk_rate;
    }
};

pub const Summary = struct {
    expert_layers: usize = 0,
    expert_groups: usize = 0,
    trunk_banks: usize = 0,
    stored: usize = 0,
    engram_tables: usize = 0,
    /// With a capture, banks rounded against the identity because the capture taps no input of theirs: the embedding's
    /// and the DFly2 drafter's.
    untapped_banks: usize = 0,
    /// With a capture, banks rounded against the identity because their routed or summed rows number under `min_rows`.
    short_banks: usize = 0,
    bytes_written: u64 = 0,
    /// With `resuming`: layers whose experts shard, and trunk, drafter or globals shards, this run's revision already held.
    experts_resumed: usize = 0,
    units_resumed: usize = 0,
    pack_revision: [64]u8 = undefined,
    pack_revision_len: usize = 0,

    pub fn revision(self: *const Summary) []const u8 {
        return self.pack_revision[0..self.pack_revision_len];
    }
};

pub const globals_file = drv.globals_file;
pub const dfly_file = "model-dfly.safetensors";
pub const layerExpertsFile = drv.layerExpertsFile;
pub const layerTrunkFile = drv.layerTrunkFile;

/// The source's `config.json`, parsed by the engine's own Hy4 parser.
fn readConfig(a: std.mem.Allocator, io: std.Io, dir: std.Io.Dir) !struct { raw: []u8, cfg: hy4_config.Config } {
    const raw = try dir.readFileAlloc(io, "config.json", a, .limited(16 << 20));
    errdefer a.free(raw);
    if (try source.identifyConfigJson(a, raw) != .hy_v4_flash) return error.ArchitectureNotConvertible;
    const parsed = try std.json.parseFromSlice(std.json.Value, a, raw, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.SourceConfigInvalid;
    const text = parsed.value.object.get("text_config") orelse return error.SourceConfigInvalid;
    if (text != .object) return error.SourceConfigInvalid;
    return .{ .raw = raw, .cfg = try hy4_config.parse(text.object, parsed.value.object) };
}

/// A linear of the trunk, the drafter, the embedding or the head becomes a bank when both sides sit on the 128 grid
/// (`kv_a_proj_with_mqa`'s 576 rows do not, and stay as stored). The indexer and Engram projections stay as stored.
fn formOf(role: census.Role, name: []const u8, loc: source.TensorLoc) drv.Form {
    return switch (role) {
        .routed_experts => .routed,
        .router => .router,
        .engram_table => .engram_table,
        .embedding, .lm_head, .attention, .dense_ffn, .shared_experts, .latent_proj, .dfly2 => if (std.mem.endsWith(u8, name, ".weight") and
            std.mem.eql(u8, loc.dtype, "BF16") and drv.onGrid(loc.shape)) .trunk_bank else .stored,
        .final_norm, .hc_head, .layer_norm, .hc_mix, .indexer, .ffn_norm, .engram, .vision => .stored,
    };
}

/// The shard a tensor's unit writes: its layer's trunk, the drafter's, or the globals.
fn unitOf(entry: census.Entry) Unit {
    if (entry.role == .dfly2) return .dfly;
    if (entry.layer) |l| return .{ .layer = l };
    return .globals;
}

const Unit = union(enum) {
    layer: u32,
    dfly,
    globals,

    pub fn eql(x: Unit, y: Unit) bool {
        return switch (x) {
            .layer => |l| y == .layer and y.layer == l,
            .dfly => y == .dfly,
            .globals => y == .globals,
        };
    }
};

/// The capture's tap kind whose X^T X a linear reads (`hy4_forward.TapKind`), and its layer; null for the embedding, the
/// drafter and the indexer's f32 pooling projections, which the capture does not tap. Linears kept as stored map too, so
/// the capture is checked whole against the source.
fn tapKindOf(base: []const u8) ?drv.TapKind {
    if (std.mem.eql(u8, base, "lm_head")) return .{ .name = "head_in", .layer = null };
    const pre = "model.layers.";
    if (!std.mem.startsWith(u8, base, pre)) return null;
    const dot = std.mem.indexOfScalarPos(u8, base, pre.len, '.') orelse return null;
    const layer = std.fmt.parseInt(u32, base[pre.len..dot], 10) catch return null;
    const leaf = base[dot + 1 ..];
    const table = [_]struct { []const u8, []const u8 }{
        .{ "self_attn.q_a_proj", "attn_in" },
        .{ "self_attn.kv_a_proj_with_mqa", "attn_in" },
        .{ "self_attn.compressed_indexer.token_key_projection", "attn_in" },
        .{ "self_attn.compressed_indexer.head_weight_projection", "attn_in" },
        .{ "self_attn.compressed_indexer.query_projection", "q_lora" },
        .{ "mlp.gate", "ffn_in" },
        .{ "engram_layer.value_proj", "engram_in" },
        .{ "self_attn.linear_gate", "attn_in" },
        .{ "self_attn.q_b_proj", "q_lora" },
        .{ "self_attn.kv_b_proj", "kv_latent" },
        .{ "self_attn.o_proj", "o_in" },
        .{ "mlp.routed_expert_down_proj", "ffn_in" },
        .{ "mlp.shared_experts.gate_proj", "ffn_in" },
        .{ "mlp.shared_experts.up_proj", "ffn_in" },
        .{ "mlp.gate_proj", "ffn_in" },
        .{ "mlp.up_proj", "ffn_in" },
        .{ "mlp.routed_expert_up_proj", "lat_up_in" },
        .{ "mlp.shared_experts.down_proj", "shared_act" },
        .{ "mlp.down_proj", "shared_act" },
    };
    for (table) |row| if (std.mem.eql(u8, leaf, row[0])) return .{ .name = row[1], .layer = layer };
    if (std.mem.startsWith(u8, leaf, "engram_layer.key_projs.")) return .{ .name = "engram_in", .layer = layer };
    return null;
}

pub const ExpertGeometry = struct { experts: usize, latent: usize, inter: usize };

/// The fused banks' widths: `gate_up_proj` `[E, 2I, L]`, `down_proj` `[E, L, I]`, both sides on the 128 grid.
fn expertGeometry(gu: source.TensorLoc, dn: source.TensorLoc) !ExpertGeometry {
    if (gu.shape.len != 3 or dn.shape.len != 3 or !std.mem.eql(u8, gu.dtype, "BF16") or !std.mem.eql(u8, dn.dtype, "BF16")) return error.Hy4ExpertLayout;
    const g = ExpertGeometry{ .experts = gu.shape[0], .latent = gu.shape[2], .inter = gu.shape[1] / 2 };
    if (gu.shape[1] % 2 != 0 or dn.shape[0] != g.experts or dn.shape[1] != g.latent or dn.shape[2] != g.inter) return error.Hy4ExpertLayout;
    if (g.latent % 128 != 0 or g.inter % 128 != 0) return error.Hy4ExpertsOffGrid;
    return g;
}

const Hy4 = @This();

const ArchSpec = struct {
    pub const Config = hy4_config.Config;
    pub const Options = Hy4.Options;
    pub const Summary = Hy4.Summary;
    pub const Entry = census.Entry;
    pub const Unit = Hy4.Unit;

    pub const convert_arch = source.Arch.hy_v4_flash;
    pub const post_silu_clamp = false;

    pub fn formOf(_: *const Config, _: *const Hy4.Options, role: census.Role, name: []const u8, loc: source.TensorLoc) drv.Form {
        return Hy4.formOf(role, name, loc);
    }
    pub fn unitOf(entry: Entry) Hy4.Unit {
        return Hy4.unitOf(entry);
    }
    pub fn bankRate(_: *const Config, _: census.Role, name: []const u8, opts: *const Hy4.Options) format.Rate {
        return if (std.mem.startsWith(u8, name, "model.dfly_layers.")) opts.drafterRate() else opts.trunk_rate;
    }
    pub fn unitRate(_: *const Config, opts: *const Hy4.Options, unit: Hy4.Unit) format.Rate {
        return if (unit == .dfly) opts.drafterRate() else opts.trunk_rate;
    }
    pub fn tapKindOf(base: []const u8) ?drv.TapKind {
        return Hy4.tapKindOf(base);
    }
    pub fn allowMissingCaptureLayer(_: *const Config, _: u32) bool {
        return false;
    }
    pub fn isMoeLayer(cfg: *const Config, layer: u32) bool {
        return layer >= cfg.dense_layers;
    }
    pub fn numLayers(cfg: *const Config) usize {
        return cfg.layers;
    }
    pub fn numExperts(cfg: *const Config) usize {
        return cfg.experts;
    }
    pub fn topK(cfg: *const Config) usize {
        return cfg.top_k;
    }
    pub fn swigluLimit(cfg: *const Config, _: u32) f32 {
        return cfg.swiglu_limit;
    }
    pub fn onUnitWritten(_: *const Config, _: *Hy4.Summary, _: Hy4.Unit) void {}

    pub fn expertInputDim(src: *const source.SafetensorsSource, layer: u32) !usize {
        var nb: [128]u8 = undefined;
        const gu = src.tensors.get(try std.fmt.bufPrint(&nb, "model.layers.{d}.mlp.experts.gate_up_proj", .{layer})) orelse return error.SourceTensorMissing;
        return gu.shape[2];
    }

    pub fn expertGeometry(src: *const source.SafetensorsSource, layer: u32) !drv.ExpertGeom {
        var nb: [2][128]u8 = undefined;
        const gu = src.tensors.get(try std.fmt.bufPrint(&nb[0], "model.layers.{d}.mlp.experts.gate_up_proj", .{layer})) orelse return error.SourceTensorMissing;
        const dn = src.tensors.get(try std.fmt.bufPrint(&nb[1], "model.layers.{d}.mlp.experts.down_proj", .{layer})) orelse return error.SourceTensorMissing;
        const g = try Hy4.expertGeometry(gu, dn);
        return .{ .experts = g.experts, .in = g.latent, .inter = g.inter };
    }

    pub fn readExpert0Rms(a: std.mem.Allocator, src: *const source.SafetensorsSource, layer: u32, g: drv.ExpertGeom) ![3]f32 {
        var nb: [2][128]u8 = undefined;
        const gu = src.tensors.get(try std.fmt.bufPrint(&nb[0], "model.layers.{d}.mlp.experts.gate_up_proj", .{layer})) orelse return error.SourceTensorMissing;
        const dn = src.tensors.get(try std.fmt.bufPrint(&nb[1], "model.layers.{d}.mlp.experts.down_proj", .{layer})) orelse return error.SourceTensorMissing;
        const first = try a.alloc(u8, 2 * g.inter * g.in * 2);
        defer a.free(first);
        try src.readRange(gu, 0, first);
        const down0 = try a.alloc(u8, g.in * g.inter * 2);
        defer a.free(down0);
        try src.readRange(dn, 0, down0);
        const half = g.inter * g.in * 2;
        return .{ drv.rmsBf16(first[0..half]), drv.rmsBf16(first[half..]), drv.rmsBf16(down0) };
    }

    pub fn synthExpertSeed(buf: []u8, layer: u32, role: []const u8, gi: usize) ![]const u8 {
        return std.fmt.bufPrint(buf, "model.layers.{d}.mlp.experts.{s}.g{d}", .{ layer, role, gi });
    }
};

const Writer = drv.StqWriter(ArchSpec);

fn checkCapture(a: std.mem.Allocator, io: std.Io, src: *const source.SafetensorsSource, cfg: *const hy4_config.Config, capture_dir: []const u8, layers: []const u32, head: bool) !void {
    try drv.checkCaptureCore(a, io, src, capture_dir, layers, head, cfg.top_k, cfg, ArchSpec);
}

extern "c" fn clonefile(src: [*:0]const u8, dst: [*:0]const u8, flags: u32) c_int;

/// Each source shard holding an Engram table, cloned copy-on-write as `engram-<shard>`; the clone's other tensors are
/// not indexed. A clone needs the pack on the source's volume: a copy of 127 GB is not done in its place.
fn cloneEngram(w: *Writer, entries: *std.ArrayList(pack.IndexEntry), clones: *std.ArrayList([]u8)) !u64 {
    var extra_bytes: u64 = 0;
    var it = w.entries.iterator();
    while (it.next()) |e| {
        if (e.value_ptr.role != .engram_table) continue;
        const loc = w.src.tensors.get(e.key_ptr.*).?;
        const shard_name = w.src.shards[loc.shard_idx];
        const dst_name = try std.fmt.allocPrint(w.a, "engram-{s}", .{shard_name});
        var known = false;
        for (clones.items) |c| known = known or std.mem.eql(u8, c, dst_name);
        if (known) w.a.free(dst_name) else {
            errdefer w.a.free(dst_name);
            const from = try std.fmt.allocPrintSentinel(w.a, "{s}/{s}", .{ w.opts.model_dir, shard_name }, 0);
            defer w.a.free(from);
            const to = try std.fmt.allocPrintSentinel(w.a, "{s}/{s}", .{ w.opts.out_dir, dst_name }, 0);
            defer w.a.free(to);
            // An interrupted run may have cloned it already; a clone is the source's bytes, so it is made again.
            if (w.opts.resuming) w.out.deleteFile(w.io, dst_name) catch |err| if (err != error.FileNotFound) return err;
            if (clonefile(from.ptr, to.ptr, 0) != 0) return error.EngramCloneFailed;
            try clones.ensureUnusedCapacity(w.a, 1);
            clones.appendAssumeCapacity(dst_name);
        }
        try entries.ensureUnusedCapacity(w.a, 1);
        const tensor = try w.a.dupe(u8, e.key_ptr.*);
        errdefer w.a.free(tensor);
        entries.appendAssumeCapacity(.{ .tensor = tensor, .file = try std.fmt.allocPrint(w.a, "engram-{s}", .{shard_name}) });
        extra_bytes += loc.end - loc.start;
        w.summary.engram_tables += 1;
    }
    return extra_bytes;
}

/// The index over every `model-*.safetensors` written and the Engram clones.
fn writeIndex(w: *Writer, clones: *std.ArrayList([]u8)) !void {
    const a = w.a;
    var extra = std.ArrayList(pack.IndexEntry).empty;
    defer {
        for (extra.items) |e| {
            a.free(e.tensor);
            a.free(e.file);
        }
        extra.deinit(a);
    }
    const extra_bytes = try cloneEngram(w, &extra, clones);
    try drv.writePackIndex(a, w.io, w.out, w.opts.out_dir, w.pair_major, extra.items, extra_bytes);
}

/// The source's `config.json` with the pack's stamps: `expert_quant` (the routed experts), `trunk_quant` (the trunk,
/// embedding and head banks), `drafter_quant` (the DFly2 drafter's, when it ships), `engram_tables`, `synthetic` and
/// `pack_revision` (the clones unstamped).
fn buildConfig(a: std.mem.Allocator, source_config: []const u8, widest: format.Rate, opts: *const Options, revision: []const u8, unstamped: []const []u8, version: []const u8, has_dfly: bool, pair_major: bool) ![]u8 {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const ar = arena.allocator();
    const parsed = std.json.parseFromSliceLeaky(std.json.Value, ar, source_config, .{}) catch return error.SourceConfigInvalid;
    if (parsed != .object) return error.SourceConfigInvalid;
    var root = parsed.object;
    var k_buf: [3][16]u8 = undefined;
    const base_extra = [_][2][]const u8{ .{ "encoder", version }, .{ "hessian", opts.codes.hessian() } };
    var expert_extra: [3][2][]const u8 = .{ base_extra[0], base_extra[1], .{ "", "" } };
    const expert_slice: []const [2][]const u8 = if (opts.plan) |p| blk: {
        expert_extra[2] = .{ "rate_plan_sha256", &p.sha256 };
        break :blk &expert_extra;
    } else &base_extra;
    try drv.putQuantObject(ar, &root, "expert_quant", opts.expert_dec, widest.kText(&k_buf[0]), pair_major, expert_slice);
    try drv.putQuantObject(ar, &root, "trunk_quant", trunk_dec, opts.trunk_rate.kText(&k_buf[1]), false, &base_extra);
    if (has_dfly) try drv.putQuantObject(ar, &root, "drafter_quant", trunk_dec, opts.drafterRate().kText(&k_buf[2]), false, &base_extra);
    try root.put(ar, "engram_tables", .{ .string = "bf16" });
    try root.put(ar, "synthetic", .{ .bool = opts.codes == .synthetic });
    var rev = std.json.ObjectMap.empty;
    try rev.put(ar, "id", .{ .string = revision });
    var list = std.json.Array.init(ar);
    for (unstamped) |u| try list.append(.{ .string = u });
    try rev.put(ar, "unstamped", .{ .array = list });
    try root.put(ar, "pack_revision", .{ .object = rev });
    return std.json.Stringify.valueAlloc(a, std.json.Value{ .object = root }, .{ .whitespace = .indent_2 });
}

fn captureDigest(a: std.mem.Allocator, io: std.Io, capture_dir: []const u8, dense_layers: u32, layers: []const u32) ![32]u8 {
    return drv.captureDigest(a, io, capture_dir, layers, dense_layers, struct {
        fn isMoe(dense: u32, l: u32) bool {
            return l >= dense;
        }
    }.isMoe);
}

/// `synthetic-<12 hex>` of the encoder, the recipe and the source's config and index: the same inputs give the same id.
fn revisionId(buf: []u8, opts: *const Options, source_config: []const u8, index: []const u8, capture_digest: []const u8) ![]const u8 {
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    var k_buf: [16]u8 = undefined;
    drv.hashCommonRevisionPrefix(&h, opts.version, opts.rate, opts.plan, opts.seed, opts.codes, opts.expert_dec, opts.pin_pass, opts.pair1_i8_aware orelse pair_search.i8_aware);
    h.update(opts.trunk_rate.kText(&k_buf));
    h.update(opts.drafterRate().kText(&k_buf));
    return drv.finishRevisionId(buf, &h, opts.codes, source_config, index, capture_digest, opts.min_rows);
}

/// Converts the checkpoint into a pack whose routed experts are pair-major (`trellis_pm`, docs/pack-format.md#tile-order): the one
/// layout a Hy4-Flash pack is made in.
pub fn run(a: std.mem.Allocator, io: std.Io, opts: Options, sink: ?Sink) !Summary {
    return runLayout(a, io, opts, sink, true);
}

/// `run` with the routed experts' layout named. `pair_major` false writes the pack order, which no pack is made in: only the tests
/// call it, as the reference the pair-major write is held against.
fn runLayout(a: std.mem.Allocator, io: std.Io, opts: Options, sink: ?Sink, pair_major: bool) !Summary {
    const prev_i8 = pair_search.i8_aware;
    if (opts.pair1_i8_aware) |m| pair_search.i8_aware = m;
    defer pair_search.i8_aware = prev_i8;
    if (!encode.searchable(opts.expert_dec, opts.rate) or !encode.searchable(trunk_dec, opts.trunk_rate) or
        !encode.searchable(trunk_dec, opts.drafterRate())) return error.RateUnsupported;
    const cwd = std.Io.Dir.cwd();
    var src_dir = try cwd.openDir(io, opts.model_dir, .{ .iterate = true });
    defer src_dir.close(io);
    const conf = try readConfig(a, io, src_dir);
    defer a.free(conf.raw);
    const cfg = conf.cfg;
    if (cfg.swiglu_limit != @round(cfg.swiglu_limit)) return error.SwigluLimitNotWhole;
    if (opts.plan) |plan| try drv.validatePlan(plan, cfg.layers, opts.expert_dec);

    var src = try source.SafetensorsSource.open(a, io, src_dir);
    defer src.deinit();

    var entries = std.StringHashMap(census.Entry).init(a);
    defer entries.deinit();
    var has_dfly = false;
    var tit = src.tensors.iterator();
    while (tit.next()) |t| {
        const entry = try census.roleOf(&cfg, t.key_ptr.*);
        has_dfly = has_dfly or entry.role == .dfly2;
        try entries.put(t.key_ptr.*, entry);
    }

    // Every layer's experts are checked before anything is written.
    for (cfg.dense_layers..cfg.layers) |l| {
        const g = try ArchSpec.expertGeometry(&src, @intCast(l));
        if (g.experts != cfg.experts) return error.Hy4ExpertLayout;
    }

    var out = try pack.openOutputDir(io, opts.out_dir, opts.resuming);
    defer out.close(io);
    if (opts.resuming and !try pack.hasPublishedShard(io, out)) return error.ResumeNothingToResume;

    const index_raw = src_dir.readFileAlloc(io, "model.safetensors.index.json", a, .limited(64 << 20)) catch try a.dupe(u8, "");
    defer a.free(index_raw);
    var summary = Summary{};
    const layers: []const u32 = opts.only_layers orelse blk: {
        const all = try a.alloc(u32, cfg.layers);
        for (all, 0..) |*v, i| v.* = @intCast(i);
        break :blk all;
    };
    defer if (opts.only_layers == null) a.free(layers);
    for (layers) |layer| if (layer >= cfg.layers) return error.LayerOutOfRange;
    var cap_digest: [32]u8 = undefined;
    if (opts.codes == .capture) {
        try checkCapture(a, io, &src, &cfg, opts.capture_dir, layers, opts.only_layers == null);
        cap_digest = try captureDigest(a, io, opts.capture_dir, cfg.dense_layers, layers);
    }
    const revision = try revisionId(&summary.pack_revision, &opts, conf.raw, index_raw, if (opts.codes == .capture) &cap_digest else "");
    summary.pack_revision_len = revision.len;

    const pool = try pool_mod.Pool.init(a, @max(1, @min(pool_mod.cpuCount(), 16) - 1));
    defer pool.deinit();
    var w = Writer{
        .pool = pool,
        .a = a,
        .io = io,
        .src = &src,
        .out = out,
        .opts = &opts,
        .entries = entries,
        .revision = revision,
        .summary = &summary,
        .cfg = &cfg,
        .pair_major = pair_major,
        .rounded = std.StringHashMap(drv.Dense).init(a),
    };
    defer w.deinit();

    const extra_resume: []const []const u8 = if (opts.only_layers == null and has_dfly) &.{dfly_file} else &.{};
    try w.validateResumableShards(layers, extra_resume);

    var widest = opts.rate;
    const perms = try a.alloc(?[]u32, layers.len);
    defer a.free(perms);
    @memset(perms, null);
    defer for (perms) |p| if (p) |x| a.free(x);
    try w.runExperts(layers, perms, &widest, sink);

    const name_bufs = try a.alloc([32]u8, layers.len);
    defer a.free(name_bufs);
    var pending = std.ArrayList(Writer.PendingUnit).empty;
    defer pending.deinit(a);
    for (layers, perms, name_bufs) |layer, perm, *nb| {
        try pending.append(a, .{ .unit = .{ .layer = layer }, .file = try layerTrunkFile(nb, layer), .perm = perm });
    }
    if (opts.only_layers == null) {
        if (has_dfly) try pending.append(a, .{ .unit = .dfly, .file = dfly_file, .perm = null });
        try pending.append(a, .{ .unit = .globals, .file = globals_file, .perm = null });
    }
    try w.runUnits(&pending, sink);
    if (opts.only_layers != null) return summary;

    var clones = std.ArrayList([]u8).empty;
    defer {
        for (clones.items) |c| a.free(c);
        clones.deinit(a);
    }
    try writeIndex(&w, &clones);
    _ = try pack.copySidecars(a, io, src_dir, out);
    const config = try buildConfig(a, conf.raw, widest, &opts, revision, clones.items, opts.version, has_dfly, pair_major);
    defer a.free(config);
    try shard.writeAtomicSynced(io, out, "config.json", config);
    return summary;
}

// ── tests ───────────────────────────────────────────────────────────────────────────────────────────

const testing = std.testing;

extern "c" fn atexit(cb: *const fn () callconv(.c) void) c_int;

const IdentityCache = struct {
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    var path_len: usize = 0;
    var src_buf: [std.fs.max_path_bytes]u8 = undefined;
    var src_len: usize = 0;
    var summary: Summary = undefined;
    var atexit_set: bool = false;

    fn cleanup() callconv(.c) void {
        if (path_len == 0) return;
        const io = std.Io.Threaded.global_single_threaded.io();
        std.Io.Dir.cwd().deleteTree(io, path_buf[0..path_len]) catch {};
        path_len = 0;
    }

    fn get(io: std.Io, src_root: []const u8) !struct { dir: []const u8, summary: Summary } {
        if (path_len != 0 and std.mem.eql(u8, src_buf[0..src_len], src_root)) {
            return .{ .dir = path_buf[0..path_len], .summary = summary };
        }
        cleanup();
        const tmp_root = if (std.c.getenv("TMPDIR")) |p| std.mem.span(p) else "/tmp";
        const dir = try std.fmt.bufPrint(&path_buf, "{s}/sushi-hy4-id-{d}", .{ std.mem.trimEnd(u8, tmp_root, "/"), std.c.getpid() });
        std.Io.Dir.cwd().deleteTree(io, dir) catch {};
        if (!atexit_set) {
            _ = atexit(cleanup);
            atexit_set = true;
        }
        errdefer std.Io.Dir.cwd().deleteTree(io, dir) catch {};
        const sum = try run(testing.allocator, io, .{ .model_dir = src_root, .out_dir = dir, .rate = .{ .n = 64 }, .codes = .identity_hessian, .version = "test" }, null);
        @memcpy(src_buf[0..src_root.len], src_root);
        src_len = src_root.len;
        summary = sum;
        path_len = dir.len;
        return .{ .dir = dir, .summary = summary };
    }
};

test "hy4 convert: the release-layout tiny's 32-wide experts are refused by name before anything is written (HY4_BF16_TINY)" {
    const src_env = std.c.getenv("HY4_BF16_TINY") orelse return error.SkipZigTest;
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
    const out_dir = try std.fmt.allocPrint(a, "{s}/pack", .{root});
    defer a.free(out_dir);
    try expectError(error.Hy4ExpertsOffGrid, run(a, io, .{ .model_dir = std.mem.span(src_env), .out_dir = out_dir, .rate = .{ .n = 64 }, .codes = .synthetic, .version = "test" }, null));
    try expectError(error.FileNotFound, tmp.dir.statFile(io, "pack", .{}));
}

/// A whole pack file, its header parsed.
const PackFile = struct {
    raw: []align(4) u8,
    file: st.File,

    fn open(a: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, name: []const u8) !PackFile {
        const bytes = try dir.readFileAlloc(io, name, a, .limited(1 << 30));
        defer a.free(bytes);
        const raw = try a.alignedAlloc(u8, .of(u32), bytes.len);
        errdefer a.free(raw);
        @memcpy(raw, bytes);
        return .{ .raw = raw, .file = try st.parse(a, raw) };
    }

    fn deinit(self: *PackFile, a: std.mem.Allocator) void {
        self.file.deinit(a);
        a.free(self.raw);
    }
};

/// The written pack as its index maps it: each name read from the shard the index names, never from a header scan
/// (a clone's other tensors are in its header but not in the index).
const Pack = struct {
    index: std.json.Parsed(std.json.Value),
    weight_map: std.json.ObjectMap,
    files: std.StringHashMap(PackFile),

    fn open(a: std.mem.Allocator, io: std.Io, dir: std.Io.Dir) !Pack {
        const raw = try dir.readFileAlloc(io, "model.safetensors.index.json", a, .limited(16 << 20));
        defer a.free(raw);
        const index = try std.json.parseFromSlice(std.json.Value, a, raw, .{});
        errdefer index.deinit();
        if (index.value != .object) return error.TestIndexShape;
        const wm = index.value.object.get("weight_map") orelse return error.TestIndexShape;
        if (wm != .object) return error.TestIndexShape;
        var self = Pack{ .index = index, .weight_map = wm.object, .files = std.StringHashMap(PackFile).init(a) };
        errdefer {
            var fit = self.files.valueIterator();
            while (fit.next()) |f| f.deinit(a);
            self.files.deinit();
        }
        var it = self.weight_map.iterator();
        while (it.next()) |e| {
            const file = e.value_ptr.*;
            if (file != .string) return error.TestIndexShape;
            const g = try self.files.getOrPut(file.string);
            if (!g.found_existing) g.value_ptr.* = try PackFile.open(a, io, dir, file.string);
        }
        return self;
    }

    fn deinit(self: *Pack, a: std.mem.Allocator) void {
        var it = self.files.valueIterator();
        while (it.next()) |f| f.deinit(a);
        self.files.deinit();
        self.index.deinit();
    }

    fn fileOf(self: *const Pack, name: []const u8) ?[]const u8 {
        const f = self.weight_map.get(name) orelse return null;
        return if (f == .string) f.string else null;
    }

    fn get(self: *const Pack, name: []const u8) ?st.TensorView {
        return self.files.get(self.fileOf(name) orelse return null).?.file.tensors.get(name);
    }
};

fn expectK(v: std.json.Value, want: f64) !void {
    const k: f64 = switch (v) {
        .integer => |i| @floatFromInt(i),
        .float => |f| f,
        else => return error.TestKNotANumber,
    };
    try testing.expectEqual(want, k);
}

fn expectLoc(loc: ?st.TensorView, dtype: []const u8, shape: []const usize) !void {
    const l = loc orelse return error.TestTensorMissing;
    try testing.expectEqualStrings(dtype, l.dtype);
    try testing.expectEqualSlices(usize, shape, l.shape);
}

// `HY4_BF16_TINY_STQ`: the tiny at the trellis geometry (`dump_hy4_fixtures.py --geometry stq`), every expert and trunk
// linear on the 128 grid, with DFly2 tensors.
test "hy4 convert: a synthetic pack holds every census tensor in its stated form and round-trips its stamps (HY4_BF16_TINY_STQ)" {
    const src_env = std.c.getenv("HY4_BF16_TINY_STQ") orelse return error.SkipZigTest;
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const src_root = std.mem.span(src_env);
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
    const out_dir = try std.fmt.allocPrint(a, "{s}/pack", .{root});
    defer a.free(out_dir);

    var src_dir = try std.Io.Dir.cwd().openDir(io, src_root, .{ .iterate = true });
    defer src_dir.close(io);
    const conf = try readConfig(a, io, src_dir);
    defer a.free(conf.raw);
    const cfg = conf.cfg;
    var src = try source.SafetensorsSource.open(a, io, src_dir);
    defer src.deinit();

    // Three rate groups a layer, so the router's group order is not the source's.
    var plan_text: std.Io.Writer.Allocating = .init(a);
    defer plan_text.deinit();
    const gate_up = [_][]const u8{ "4", "3", "2.5", "4", "3", "2.5", "4", "3" };
    const down = [_][]const u8{ "4", "4", "3", "4", "4", "3", "4", "4" };
    try plan_text.writer.writeAll("{\"format\":\"exls-rate-plan-1\",\"layers\":{");
    for (cfg.dense_layers..cfg.layers) |li| {
        try plan_text.writer.print("{s}\"{d}\":{{\"gate_up\":[", .{ if (li == cfg.dense_layers) "" else ",", li });
        for (0..cfg.experts) |e| try plan_text.writer.print("{s}{s}", .{ if (e == 0) "" else ",", gate_up[e % gate_up.len] });
        try plan_text.writer.writeAll("],\"down\":[");
        for (0..cfg.experts) |e| try plan_text.writer.print("{s}{s}", .{ if (e == 0) "" else ",", down[e % down.len] });
        try plan_text.writer.writeAll("]}");
    }
    try plan_text.writer.writeAll("}}");
    var plan = try rate_plan.parse(a, plan_text.written(), cfg.experts, cfg.layers);
    defer plan.deinit();

    const opts = Options{ .model_dir = src_root, .out_dir = out_dir, .rate = .{ .n = 64 }, .plan = &plan, .codes = .synthetic, .version = "test" };
    const summary = try run(a, io, opts, null);
    try testing.expectEqual(@as(usize, cfg.layers - cfg.dense_layers), summary.expert_layers);
    try testing.expect(std.mem.startsWith(u8, summary.revision(), "synthetic-"));
    // The same inputs hash to the same revision.
    const index_raw = src_dir.readFileAlloc(io, "model.safetensors.index.json", a, .limited(64 << 20)) catch try a.dupe(u8, "");
    defer a.free(index_raw);
    var rev1: [32]u8 = undefined;
    var rev2: [32]u8 = undefined;
    try testing.expectEqualStrings(summary.revision(), try revisionId(&rev1, &opts, conf.raw, index_raw, ""));
    try testing.expectEqualStrings(rev1[0..summary.pack_revision_len], try revisionId(&rev2, &opts, conf.raw, index_raw, ""));

    try verifyPack(a, io, &src, &cfg, out_dir, &plan, &summary, .synthetic);
}

// `HY4_BF16_TINY_STQ` rounded for real against an identity Hessian: the same layout, weights near the source's.
test "hy4 convert: an identity-Hessian pack holds every census tensor and decodes near the source (HY4_BF16_TINY_STQ)" {
    const src_env = std.c.getenv("HY4_BF16_TINY_STQ") orelse return error.SkipZigTest;
    if (metal_ctx.noGpuBackend()) return error.SkipZigTest;
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const src_root = std.mem.span(src_env);
    var src_dir = try std.Io.Dir.cwd().openDir(io, src_root, .{ .iterate = true });
    defer src_dir.close(io);
    const conf = try readConfig(a, io, src_dir);
    defer a.free(conf.raw);
    var src = try source.SafetensorsSource.open(a, io, src_dir);
    defer src.deinit();
    const cached = try IdentityCache.get(io, src_root);
    const out_dir = cached.dir;
    try verifyPack(a, io, &src, &conf.cfg, out_dir, null, &cached.summary, .identity_hessian);

    // A bank rounded in its family's batch is the bank rounded alone.
    var out = try std.Io.Dir.cwd().openDir(io, out_dir, .{});
    defer out.close(io);
    var pk = try Pack.open(a, io, out);
    defer pk.deinit(a);
    const pool = try pool_mod.Pool.init(a, 4);
    defer pool.deinit();
    var stages: @import("../core/stages.zig").Stages = .{};
    var nb: [96]u8 = undefined;
    for ([_][]const u8{ "self_attn.q_a_proj", "self_attn.o_proj" }) |leaf| {
        const base = try std.fmt.bufPrint(&nb, "model.layers.{d}.{s}", .{ conf.cfg.dense_layers, leaf });
        var wb: [128]u8 = undefined;
        const loc = src.tensors.get(try std.fmt.bufPrint(&wb, "{s}.weight", .{base})).?;
        const w = try a.alloc(f32, loc.shape[0] * loc.shape[1]);
        defer a.free(w);
        try src.readLinearPublic(a, base, loc.shape[0], loc.shape[1], w);
        var alone = try drv.quantizeDense(a, pool, w, null, loc.shape[1], loc.shape[0], default_trunk_rate, encode.default_pin_pass, base, &stages);
        defer alone.deinit(a);
        try testing.expectEqualSlices(u16, alone.trellis, st.slice(u16, pk.get(try std.fmt.bufPrint(&wb, "{s}.trellis", .{base})).?));
        try testing.expectEqualSlices(u16, alone.suh, st.slice(u16, pk.get(try std.fmt.bufPrint(&wb, "{s}.suh", .{base})).?));
        try testing.expectEqualSlices(u16, alone.svh, st.slice(u16, pk.get(try std.fmt.bufPrint(&wb, "{s}.svh", .{base})).?));
    }
}

/// Every source tensor in its form in the pack at `out_dir`, and its stamps: synthetic banks at about the source's
/// RMS, identity-Hessian banks near the source's weights.
fn verifyPack(a: std.mem.Allocator, io: std.Io, src: *const source.SafetensorsSource, cfg: *const hy4_config.Config, out_dir: []const u8, plan: ?*const rate_plan.Plan, summary: *const Summary, codes: Codes) !void {
    const uniform = try drv.uniformClasses(a, cfg.experts, .{ .n = 64 });
    defer drv.freeClasses(a, uniform);
    var out = try std.Io.Dir.cwd().openDir(io, out_dir, .{ .iterate = true });
    defer out.close(io);
    var pk = try Pack.open(a, io, out);
    defer pk.deinit(a);

    // config.json: the stamps.
    const config_raw = try out.readFileAlloc(io, "config.json", a, .limited(1 << 20));
    defer a.free(config_raw);
    const config = try std.json.parseFromSlice(std.json.Value, a, config_raw, .{});
    defer config.deinit();
    const c = config.value.object;
    try testing.expectEqual(codes == .synthetic, c.get("synthetic").?.bool);
    try testing.expectEqualStrings("bf16", c.get("engram_tables").?.string);
    const rev = c.get("pack_revision").?.object;
    try testing.expectEqualStrings(summary.revision(), rev.get("id").?.string);
    const eq = c.get("expert_quant").?.object;
    if (plan) |p| try testing.expectEqualStrings(&p.sha256, (eq.get("rate_plan_sha256") orelse return error.RatePlanUnstamped).string);
    if (plan == null) try testing.expect(eq.get("rate_plan_sha256") == null);
    try testing.expectEqualStrings("stq", eq.get("format").?.string);
    try testing.expectEqualStrings("pair1", eq.get("codebook").?.string);
    try testing.expectEqualStrings("pair1-w16-v1", eq.get("codebook_table").?.string);
    try expectK(eq.get("k").?, 4);
    const tq = c.get("trunk_quant").?.object;
    try testing.expectEqualStrings("spec1", tq.get("codebook").?.string);
    try testing.expectEqualStrings("spec1-w15", tq.get("codebook_table").?.string);
    try expectK(tq.get("k").?, 6);
    // The engine's Hy4 parser still reads the stamped config.
    _ = try hy4_config.parse(c.get("text_config").?.object, c);

    // Every shard but the unstamped clones carries the revision and the synthetic stamp.
    var fit = pk.files.iterator();
    while (fit.next()) |fe| {
        const name = fe.key_ptr.*;
        var unstamped = false;
        for (rev.get("unstamped").?.array.items) |u| unstamped = unstamped or std.mem.eql(u8, u.string, name);
        if (unstamped) {
            try testing.expect(std.mem.startsWith(u8, name, "engram-"));
            continue;
        }
        const pf = fe.value_ptr;
        try testing.expectEqualStrings(summary.revision(), pf.file.metadata.get("pack_revision").?);
        try testing.expectEqualStrings(if (codes == .synthetic) "true" else "false", pf.file.metadata.get("synthetic").?);
        try testing.expectEqualStrings(codes.hessian(), pf.file.metadata.get("hessian").?);
        try testing.expectEqualStrings("stq", pf.file.metadata.get("format").?);
        if (std.mem.startsWith(u8, name, "model-layer-")) {
            try testing.expectEqualStrings("pair1", pf.file.metadata.get("codebook").?);
            try testing.expectEqualStrings("16", pf.file.metadata.get("window").?);
        } else try testing.expectEqualStrings("spec1", pf.file.metadata.get("codebook").?);
    }

    // Every tensor the census names, in its form.
    var nb: [192]u8 = undefined;
    var forms: std.EnumArray(drv.Form, usize) = .initFill(0);
    var it = src.tensors.iterator();
    while (it.next()) |e| {
        const name = e.key_ptr.*;
        const loc = e.value_ptr.*;
        const entry = try census.roleOf(cfg, name);
        const form = formOf(entry.role, name, loc);
        forms.getPtr(form).* += 1;
        switch (form) {
            .stored, .router => {
                const got = pk.get(name) orelse return error.TestTensorMissing;
                try testing.expectEqualStrings(loc.dtype, got.dtype);
                try testing.expectEqualSlices(usize, loc.shape, got.shape);
                const want = try src.readAllAlloc(a, name);
                defer a.free(want);
                const have = got.bytes;
                if (form == .stored) {
                    try testing.expectEqualSlices(u8, want, have);
                } else {
                    const perm = try rate_plan.permutation(a, (if (plan) |p| p.classes(entry.layer.?).? else uniform));
                    defer a.free(perm);
                    const row = want.len / perm.len;
                    for (perm, 0..) |p, i| try testing.expectEqualSlices(u8, want[p * row ..][0..row], have[i * row ..][0..row]);
                }
            },
            .engram_table => {
                const got = pk.get(name) orelse return error.TestTensorMissing;
                try testing.expect(std.mem.startsWith(u8, pk.fileOf(name).?, "engram-"));
                const want = try src.readAllAlloc(a, name);
                defer a.free(want);
                try testing.expectEqualSlices(u8, want, got.bytes);
            },
            .trunk_bank => {
                const base = name[0 .. name.len - ".weight".len];
                try testing.expect(pk.get(name) == null);
                const out_dim = loc.shape[0];
                const in_dim = loc.shape[1];
                try expectLoc(pk.get(try std.fmt.bufPrint(&nb, "{s}.trellis", .{base})), "U16", &.{ in_dim / 16, out_dim / 16, default_trunk_rate.n });
                try expectLoc(pk.get(try std.fmt.bufPrint(&nb, "{s}.suh", .{base})), "F16", &.{in_dim});
                try expectLoc(pk.get(try std.fmt.bufPrint(&nb, "{s}.svh", .{base})), "F16", &.{out_dim});
                // The bank decodes to finite weights at about the source's RMS.
                const t_raw = pk.get(try std.fmt.bufPrint(&nb, "{s}.trellis", .{base})).?.bytes;
                const s_raw = pk.get(try std.fmt.bufPrint(&nb, "{s}.suh", .{base})).?.bytes;
                const v_raw = pk.get(try std.fmt.bufPrint(&nb, "{s}.svh", .{base})).?.bytes;
                const dec = try a.alloc(u16, in_dim * out_dim);
                defer a.free(dec);
                try format.reconstructPublic(a, @alignCast(std.mem.bytesAsSlice(u16, t_raw)), @alignCast(std.mem.bytesAsSlice(u16, s_raw)), @alignCast(std.mem.bytesAsSlice(u16, v_raw)), in_dim, out_dim, default_trunk_rate, trunk_dec, dec);
                var sum: f64 = 0;
                for (dec) |bits| {
                    const v = format.f16BitsToF32(bits);
                    try testing.expect(std.math.isFinite(v));
                    sum += @as(f64, v) * v;
                }
                const want = try src.readAllAlloc(a, name);
                defer a.free(want);
                switch (codes) {
                    .synthetic => {
                        const ratio = @sqrt(sum / @as(f64, @floatFromInt(dec.len))) / drv.rmsBf16(want);
                        try testing.expect(ratio > 0.8 and ratio < 1.25);
                    },
                    .identity_hessian, .capture => {
                        const w = try a.alloc(f32, in_dim * out_dim);
                        defer a.free(w);
                        try src.readLinearPublic(a, base, out_dim, in_dim, w);
                        try testing.expect(relError(w, dec) < 0.05);
                    },
                }
            },
            .routed => {
                try testing.expect(pk.get(name) == null);
                const classes = (if (plan) |p| p.classes(entry.layer.?).? else uniform);
                const fused = std.mem.endsWith(u8, name, "gate_up_proj");
                const latent = loc.shape[2];
                const inter = if (fused) loc.shape[1] / 2 else loc.shape[2];
                const lat = if (fused) latent else loc.shape[1];
                var experts: usize = 0;
                for (classes, 0..) |cl, gi| {
                    experts += cl.ids.len;
                    const projs: []const []const u8 = if (fused) &.{ "gate_proj", "up_proj" } else &.{"down_proj"};
                    for (projs) |proj| {
                        const in_dim = if (fused) lat else inter;
                        const out_dim = if (fused) inter else lat;
                        const n = if (fused) cl.gate_up.n else cl.down.n;
                        const pre = try std.fmt.bufPrint(&nb, "model.layers.{d}.mlp.switch_mlp.{s}.g{d}", .{ entry.layer.?, proj, gi });
                        var kb: [224]u8 = undefined;
                        try testing.expect(pk.get(try std.fmt.bufPrint(&kb, "{s}.trellis", .{pre})) == null);
                        try expectLoc(pk.get(try std.fmt.bufPrint(&kb, "{s}.trellis_pm", .{pre})), "U16", &.{ cl.ids.len, out_dim / 32, in_dim / 16, 2, n });
                        try expectLoc(pk.get(try std.fmt.bufPrint(&kb, "{s}.suh", .{pre})), "F16", &.{ cl.ids.len, in_dim });
                        try expectLoc(pk.get(try std.fmt.bufPrint(&kb, "{s}.svh", .{pre})), "F16", &.{ cl.ids.len, out_dim });
                    }
                }
                try testing.expectEqual(cfg.experts, @as(u32, @intCast(experts)));
                // Each group's first expert decodes near its source weight.
                if (codes == .identity_hessian) for (classes, 0..) |cl, gi| {
                    const projs: []const source.ProjRole = if (fused) &.{ .gate, .up } else &.{.down};
                    for (projs) |role| {
                        const in_dim = if (fused) lat else inter;
                        const out_dim = if (fused) inter else lat;
                        const n = if (fused) cl.gate_up.n else cl.down.n;
                        var kb: [224]u8 = undefined;
                        const pre = try std.fmt.bufPrint(&nb, "model.layers.{d}.mlp.switch_mlp.{s}.g{d}", .{ entry.layer.?, role.suffix(), gi });
                        const tr = try packOrderTiles(a, pk.get(try std.fmt.bufPrint(&kb, "{s}.trellis_pm", .{pre})).?, 0, in_dim / 16, out_dim / 16, n);
                        defer a.free(tr);
                        const su = st.slice(u16, pk.get(try std.fmt.bufPrint(&kb, "{s}.suh", .{pre})).?)[0..in_dim];
                        const sv = st.slice(u16, pk.get(try std.fmt.bufPrint(&kb, "{s}.svh", .{pre})).?)[0..out_dim];
                        const dec = try a.alloc(u16, in_dim * out_dim);
                        defer a.free(dec);
                        try format.reconstructPublic(a, tr, su, sv, in_dim, out_dim, .{ .n = n }, default_expert_dec, dec);
                        const w = try a.alloc(f32, in_dim * out_dim);
                        defer a.free(w);
                        try src.readExpertPublic(a, .hy_v4_flash, entry.layer.?, false, role, cl.ids[0], in_dim, out_dim, w);
                        try testing.expect(relError(w, dec) < 0.1);
                    }
                };
            },
            .skip => unreachable,
        }
    }
    // The fixture reaches every form, the drafter's banks among the trunk's.
    for ([_]drv.Form{ .trunk_bank, .routed, .router, .engram_table, .stored }) |f| try testing.expect(forms.get(f) > 0);
    try testing.expect(pk.get("model.embed_tokens.trellis") != null and pk.get("lm_head.trellis") != null);
    var dfly_banks: usize = 0;
    var pit = pk.weight_map.iterator();
    while (pit.next()) |kv| {
        const k = kv.key_ptr;
        dfly_banks += @intFromBool(std.mem.startsWith(u8, k.*, "model.dfly_layers.") and std.mem.endsWith(u8, k.*, ".trellis"));
    }
    try testing.expect(dfly_banks > 0);
}

/// ||decoded - w|| / ||w|| of a public weight and its decoded f16 bits.
fn relError(w: []const f32, decoded: []const u16) f64 {
    var num: f64 = 0;
    var den: f64 = 0;
    for (w, decoded) |x, bits| {
        const d = @as(f64, format.f16BitsToF32(bits)) - x;
        num += d * d;
        den += @as(f64, x) * x;
    }
    return @sqrt(num / den);
}

/// A `calib/` of `tokens` rows for the source at `src_root`, in the capture's layout: per MoE layer `route-LL.u16`
/// (`top_k` distinct picks a token) and `mlp-in-LL.bf16` (latent rows, column scales spread over two decades); per
/// layer `trunk-LL.safetensors` and `trunk-head.safetensors` with a sum for every tapped input. `identity` writes
/// every sum as the identity; otherwise each is X^T X of 256 rows with columns spread like the latent rows'. The sum
/// named `omit` is left out.
fn writeCalib(a: std.mem.Allocator, io: std.Io, calib: []const u8, src: *const source.SafetensorsSource, cfg: *const hy4_config.Config, tokens: usize, identity: bool, omit: []const u8) !void {
    var prng = std.Random.DefaultPrng.init(0xca11b);
    const r = prng.random();
    try io_util.makeDirPath(io, calib);
    var dir = try std.Io.Dir.cwd().openDir(io, calib, .{});
    defer dir.close(io);
    var nb: [96]u8 = undefined;
    const lat = cfg.moe_inter;
    for (cfg.dense_layers..cfg.layers) |l| {
        const picks = try a.alloc(u16, tokens * cfg.top_k);
        defer a.free(picks);
        for (0..tokens) |t| {
            var k: usize = 0;
            while (k < cfg.top_k) {
                const e: u16 = r.uintLessThan(u16, @intCast(cfg.experts));
                if (std.mem.indexOfScalar(u16, picks[t * cfg.top_k ..][0..k], e) != null) continue;
                picks[t * cfg.top_k + k] = e;
                k += 1;
            }
        }
        try dir.writeFile(io, .{ .sub_path = try std.fmt.bufPrint(&nb, "route-{d:0>2}.u16", .{l}), .data = std.mem.sliceAsBytes(picks) });
        const rows = try a.alloc(u16, tokens * lat);
        defer a.free(rows);
        for (rows, 0..) |*v, i| v.* = @truncate(@as(u32, @bitCast(r.floatNorm(f32) * columnScale(i % lat))) >> 16);
        try dir.writeFile(io, .{ .sub_path = try std.fmt.bufPrint(&nb, "mlp-in-{d:0>2}.bf16", .{l}), .data = std.mem.sliceAsBytes(rows) });
    }
    for (0..cfg.layers + 1) |l| {
        var b = pack.ShardBuilder.init(a);
        defer b.deinit();
        var seen = std.StringHashMap(void).init(a);
        defer {
            var kit = seen.keyIterator();
            while (kit.next()) |k| a.free(k.*);
            seen.deinit();
        }
        var it = src.tensors.iterator();
        while (it.next()) |e| {
            const name = e.key_ptr.*;
            if (!std.mem.endsWith(u8, name, ".weight")) continue;
            const kind = tapKindOf(name[0 .. name.len - ".weight".len]) orelse continue;
            if ((kind.layer orelse cfg.layers) != l) continue;
            const key = if (kind.layer) |kl| try std.fmt.bufPrint(&nb, "layers.{d}.{s}", .{ kl, kind.name }) else kind.name;
            if (seen.contains(key) or std.mem.eql(u8, key, omit)) continue;
            const owned = try a.dupe(u8, key);
            seen.put(owned, {}) catch |err| {
                a.free(owned);
                return err;
            };
            const w = e.value_ptr.shape[1];
            const gram = try a.alloc(f32, w * w);
            defer a.free(gram);
            @memset(gram, 0);
            if (identity) {
                for (0..w) |i| gram[i * w + i] = 1;
            } else {
                const x = try a.alloc(f32, w);
                defer a.free(x);
                for (0..256) |_| {
                    for (x, 0..) |*v, i| v.* = r.floatNorm(f32) * columnScale(i);
                    for (0..w) |i| for (0..w) |j| {
                        gram[i * w + j] += x[i] * x[j];
                    };
                }
            }
            try b.add(key, "F32", &.{ w, w }, std.mem.sliceAsBytes(gram));
            var rb: [128]u8 = undefined;
            const n: i64 = if (identity) 1000 else 256;
            try b.add(try std.fmt.bufPrint(&rb, "{s}.rows", .{key}), "I64", &.{1}, std.mem.asBytes(&n));
        }
        const file = if (l == cfg.layers) "trunk-head.safetensors" else try std.fmt.bufPrint(&nb, "trunk-{d:0>2}.safetensors", .{l});
        try b.flush(io, dir, file, &.{});
    }
}

fn columnScale(i: usize) f32 {
    return std.math.pow(f32, 10, @as(f32, @floatFromInt(i % 17)) / 8 - 1);
}

/// tr(Eᵀ H E) of the error E = decoded - w, both public `[in, out]`.
fn weightedError(w: []const f32, decoded: []const u16, h: []const f32, in: usize, out: usize) f64 {
    var sum: f64 = 0;
    for (0..out) |c| for (0..in) |i| {
        const ei = @as(f64, format.f16BitsToF32(decoded[i * out + c])) - w[i * out + c];
        for (0..in) |j| {
            const ej = @as(f64, format.f16BitsToF32(decoded[j * out + c])) - w[j * out + c];
            sum += ei * h[i * in + j] * ej;
        }
    };
    return sum;
}

fn capturePaths(a: std.mem.Allocator, root: []const u8) ![3][]u8 {
    var out: [3][]u8 = undefined;
    var made: usize = 0;
    errdefer for (out[0..made]) |p| a.free(p);
    for (&out, [_][]const u8{ "calib", "pack", "identity" }) |*p, leaf| {
        p.* = try std.fmt.allocPrint(a, "{s}/{s}", .{ root, leaf });
        made += 1;
    }
    return out;
}

// With every sum the identity and too few routed rows for any expert, the capture path rounds exactly as the identity
// path: the same banks, byte for byte, and every expert projection counted against the identity.
test "hy4 convert: a capture of identity sums and starved experts gives the identity pack's banks (HY4_BF16_TINY_STQ)" {
    const src_env = std.c.getenv("HY4_BF16_TINY_STQ") orelse return error.SkipZigTest;
    if (metal_ctx.noGpuBackend()) return error.SkipZigTest;
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const src_root = std.mem.span(src_env);
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const paths = try capturePaths(a, path_buf[0..try tmp.dir.realPath(io, &path_buf)]);
    defer for (paths) |p| a.free(p);
    var src_dir = try std.Io.Dir.cwd().openDir(io, src_root, .{ .iterate = true });
    defer src_dir.close(io);
    const conf = try readConfig(a, io, src_dir);
    defer a.free(conf.raw);
    var src = try source.SafetensorsSource.open(a, io, src_dir);
    defer src.deinit();
    try writeCalib(a, io, paths[0], &src, &conf.cfg, 8, true, "");

    const got = try run(a, io, .{ .model_dir = src_root, .out_dir = paths[1], .rate = .{ .n = 64 }, .codes = .capture, .capture_dir = paths[0], .version = "test" }, null);
    const cached = try IdentityCache.get(io, src_root);
    try testing.expect(std.mem.startsWith(u8, got.revision(), "capture-"));
    const moe_layers = conf.cfg.layers - conf.cfg.dense_layers;
    // Each expert's gate and up share one Hessian, its down has its own: two counts an expert.
    try testing.expectEqual(moe_layers * conf.cfg.experts * 2, got.short_banks);
    try testing.expectEqual(try embedAndDflyBanks(&src, &conf.cfg), got.untapped_banks);

    var pack_dir = try std.Io.Dir.cwd().openDir(io, paths[1], .{});
    defer pack_dir.close(io);
    var id_dir = try std.Io.Dir.cwd().openDir(io, cached.dir, .{});
    defer id_dir.close(io);
    var pk = try Pack.open(a, io, pack_dir);
    defer pk.deinit(a);
    var ik = try Pack.open(a, io, id_dir);
    defer ik.deinit(a);
    var banks: usize = 0;
    var it = ik.weight_map.iterator();
    while (it.next()) |kv| {
        const name = kv.key_ptr.*;
        const want = ik.get(name).?;
        const have = pk.get(name) orelse return error.TestTensorMissing;
        try testing.expectEqualSlices(u8, want.bytes, have.bytes);
        banks += @intFromBool(std.mem.endsWith(u8, name, ".trellis"));
    }
    try testing.expect(banks > 0);
    try testing.expectEqualStrings("capture", pk.files.get(pk.fileOf("lm_head.trellis").?).?.file.metadata.get("hessian").?);
}

// The capture writes `mlp-in-LL.f32` at the f32 products its teacher runs: the rows read as f32, so rows the BF16 twin
// holds give the same pack byte for byte; a capture holding both forms is refused before anything is written.
test "hy4 convert: a capture at f32 products (mlp-in-LL.f32) gives its BF16 twin's pack, and both forms are refused (HY4_BF16_TINY_STQ)" {
    const src_env = std.c.getenv("HY4_BF16_TINY_STQ") orelse return error.SkipZigTest;
    if (metal_ctx.noGpuBackend()) return error.SkipZigTest;
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const src_root = std.mem.span(src_env);
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const paths = try capturePaths(a, path_buf[0..try tmp.dir.realPath(io, &path_buf)]);
    defer for (paths) |p| a.free(p);
    var src_dir = try std.Io.Dir.cwd().openDir(io, src_root, .{ .iterate = true });
    defer src_dir.close(io);
    const conf = try readConfig(a, io, src_dir);
    defer a.free(conf.raw);
    var src = try source.SafetensorsSource.open(a, io, src_dir);
    defer src.deinit();
    const only_layers = [_]u32{conf.cfg.dense_layers};
    try writeCalib(a, io, paths[0], &src, &conf.cfg, 512, false, "");
    const opts = Options{ .model_dir = src_root, .out_dir = paths[1], .rate = .{ .n = 64 }, .codes = .capture, .capture_dir = paths[0], .min_rows = 8, .only_layers = &only_layers, .version = "test" };
    _ = try run(a, io, opts, null);

    var calib = try std.Io.Dir.cwd().openDir(io, paths[0], .{});
    defer calib.close(io);
    var nb: [2][32]u8 = undefined;
    for (only_layers) |l| {
        const bf = try std.fmt.bufPrint(&nb[0], "mlp-in-{d:0>2}.bf16", .{l});
        const raw = try calib.readFileAlloc(io, bf, a, .limited(1 << 30));
        defer a.free(raw);
        const wide = try a.alloc(u32, raw.len / 2);
        defer a.free(wide);
        for (wide, std.mem.bytesAsSlice(u16, raw)) |*w, h| w.* = @as(u32, h) << 16;
        try calib.writeFile(io, .{ .sub_path = try std.fmt.bufPrint(&nb[1], "mlp-in-{d:0>2}.f32", .{l}), .data = std.mem.sliceAsBytes(wide) });
    }
    var both = opts;
    both.out_dir = paths[2];
    try expectError(error.CaptureRowsAmbiguous, run(a, io, both, null));
    var out_dir = try std.Io.Dir.cwd().openDir(io, paths[2], .{ .iterate = true });
    var it_out = out_dir.iterate();
    try testing.expect(try it_out.next(io) == null);
    out_dir.close(io);
    for (only_layers) |l| try calib.deleteFile(io, try std.fmt.bufPrint(&nb[0], "mlp-in-{d:0>2}.bf16", .{l}));
    _ = try run(a, io, both, null);

    var bf_dir = try std.Io.Dir.cwd().openDir(io, paths[1], .{});
    defer bf_dir.close(io);
    var f32_dir = try std.Io.Dir.cwd().openDir(io, paths[2], .{});
    defer f32_dir.close(io);
    var eb: [64]u8 = undefined;
    var tb: [64]u8 = undefined;
    var experts: usize = 0;
    for ([_][]const u8{ try layerExpertsFile(&eb, only_layers[0]), try layerTrunkFile(&tb, only_layers[0]) }) |shard_name| {
        var bf_shard = try PackFile.open(a, io, bf_dir, shard_name);
        defer bf_shard.deinit(a);
        var f32_shard = try PackFile.open(a, io, f32_dir, shard_name);
        defer f32_shard.deinit(a);
        try testing.expectEqual(bf_shard.file.tensors.count(), f32_shard.file.tensors.count());
        var it = bf_shard.file.tensors.iterator();
        while (it.next()) |kv| {
            const name = kv.key_ptr.*;
            const have = f32_shard.file.tensors.get(name) orelse return error.TestTensorMissing;
            try testing.expectEqualSlices(u8, kv.value_ptr.bytes, have.bytes);
            experts += @intFromBool(std.mem.indexOf(u8, name, ".mlp.switch_mlp.") != null and std.mem.endsWith(u8, name, ".trellis_pm"));
        }
    }
    try testing.expect(experts > 0);
}

// An interrupted pack resumes: the shards stamped with this run's revision stay, the rest are written as a whole run
// writes them, so the resumed pack is the uninterrupted one byte for byte. A complete pack, a shard of another revision
// and a non-empty directory without --resume are refused by name.
test "hy4 convert: --resume keeps the shards of this revision and writes the rest to the uninterrupted pack's bytes (HY4_BF16_TINY_STQ)" {
    const src_env = std.c.getenv("HY4_BF16_TINY_STQ") orelse return error.SkipZigTest;
    if (metal_ctx.noGpuBackend()) return error.SkipZigTest;
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const src_root = std.mem.span(src_env);
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const paths = try capturePaths(a, path_buf[0..try tmp.dir.realPath(io, &path_buf)]);
    defer for (paths) |p| a.free(p);
    const cached = try IdentityCache.get(io, src_root);
    try io_util.makeDirPath(io, paths[2]);

    var a_dir = try std.Io.Dir.cwd().openDir(io, cached.dir, .{ .iterate = true });
    defer a_dir.close(io);
    var b_dir = try std.Io.Dir.cwd().openDir(io, paths[2], .{ .iterate = true });
    defer b_dir.close(io);
    {
        var copy_it = a_dir.iterate();
        while (try copy_it.next(io)) |e| {
            if (e.kind != .file) continue;
            const bytes = try a_dir.readFileAlloc(io, e.name, a, .limited(1 << 30));
            defer a.free(bytes);
            try b_dir.writeFile(io, .{ .sub_path = e.name, .data = bytes });
        }
    }
    var cut = Options{ .model_dir = src_root, .out_dir = paths[2], .rate = .{ .n = 64 }, .codes = .identity_hessian, .version = "test" };
    try expectError(error.OutputNotEmpty, run(a, io, cut, null));
    cut.resuming = true;
    try expectError(error.ResumePackComplete, run(a, io, cut, null));
    // Cut where a run can stop: before the config and index, an expert shard and a trunk shard not yet written.
    var eb: [64]u8 = undefined;
    var tb: [64]u8 = undefined;
    const dropped = [_][]const u8{ "config.json", "model.safetensors.index.json", try layerExpertsFile(&eb, 2), try layerTrunkFile(&tb, 4), globals_file };
    for (dropped) |f| try b_dir.deleteFile(io, f);
    var other = cut;
    other.rate = .{ .n = 48 };
    try expectError(error.ResumeRevisionMismatch, run(a, io, other, null));
    const resumed = try run(a, io, cut, null);
    var files: usize = 0;
    var it = a_dir.iterate();
    while (try it.next(io)) |e| {
        if (e.kind != .file) continue;
        const want = try a_dir.readFileAlloc(io, e.name, a, .limited(1 << 30));
        defer a.free(want);
        const got = b_dir.readFileAlloc(io, e.name, a, .limited(1 << 30)) catch return error.TestFileMissing;
        defer a.free(got);
        try testing.expectEqualSlices(u8, want, got);
        files += 1;
    }
    try testing.expect(files > dropped.len);
    var cfg_dir = try std.Io.Dir.cwd().openDir(io, src_root, .{ .iterate = true });
    defer cfg_dir.close(io);
    const conf = try readConfig(a, io, cfg_dir);
    defer a.free(conf.raw);
    // Every MoE layer's experts but layer 2's, and every trunk shard but layer 4's and the globals.
    try testing.expectEqual(conf.cfg.layers - conf.cfg.dense_layers - 1, resumed.experts_resumed);
    // Every layer's trunk shard but layer 4's, and the drafter's.
    try testing.expectEqual(conf.cfg.layers - 1 + 1, resumed.units_resumed);
}

// The DFly2 drafter's banks take their own rate: every `model.dfly_layers.*` bank at `drafter_rate` (K4 here), stamped
// so in its shard and the config's `drafter_quant`, decoding near the source; every other bank keeps the trunk's K6.
test "hy4 convert: the drafter's banks round at their own rate, the trunk's at its own (HY4_BF16_TINY_STQ)" {
    const src_env = std.c.getenv("HY4_BF16_TINY_STQ") orelse return error.SkipZigTest;
    if (metal_ctx.noGpuBackend()) return error.SkipZigTest;
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const src_root = std.mem.span(src_env);
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const out_dir = try std.fmt.allocPrint(a, "{s}/pack", .{path_buf[0..try tmp.dir.realPath(io, &path_buf)]});
    defer a.free(out_dir);
    var src_dir = try std.Io.Dir.cwd().openDir(io, src_root, .{ .iterate = true });
    defer src_dir.close(io);
    var src = try source.SafetensorsSource.open(a, io, src_dir);
    defer src.deinit();
    const k4 = format.Rate{ .n = 64 };
    _ = try run(a, io, .{ .model_dir = src_root, .out_dir = out_dir, .rate = k4, .drafter_rate = k4, .codes = .synthetic, .version = "test" }, null);
    var out = try std.Io.Dir.cwd().openDir(io, out_dir, .{});
    defer out.close(io);
    var pk = try Pack.open(a, io, out);
    defer pk.deinit(a);
    var drafter: usize = 0;
    var trunk: usize = 0;
    var checked_dfly = false;
    var it = pk.weight_map.iterator();
    while (it.next()) |e| {
        const name = e.key_ptr.*;
        if (!std.mem.endsWith(u8, name, ".trellis") or std.mem.indexOf(u8, name, ".mlp.switch_mlp.") != null) continue;
        const t = pk.get(name).?;
        const is_dfly = std.mem.startsWith(u8, name, "model.dfly_layers.");
        try testing.expectEqual(@as(usize, if (is_dfly) k4.n else default_trunk_rate.n), t.shape[2]);
        drafter += @intFromBool(is_dfly);
        trunk += @intFromBool(!is_dfly);
        if (!is_dfly or checked_dfly) continue;
        checked_dfly = true;
        const base = name[0 .. name.len - ".trellis".len];
        const in_dim = t.shape[0] * 16;
        const out_dim = t.shape[1] * 16;
        const w = try a.alloc(f32, in_dim * out_dim);
        defer a.free(w);
        try src.readLinearPublic(a, base, out_dim, in_dim, w);
        const pool = try pool_mod.Pool.init(a, 4);
        defer pool.deinit();
        var stages: @import("../core/stages.zig").Stages = .{};
        var dense = try drv.quantizeDense(a, pool, w, null, in_dim, out_dim, k4, encode.default_pin_pass, base, &stages);
        defer dense.deinit(a);
        const dec = try a.alloc(u16, in_dim * out_dim);
        defer a.free(dec);
        try format.reconstructPublic(a, dense.trellis, dense.suh, dense.svh, in_dim, out_dim, k4, trunk_dec, dec);
        try testing.expect(relError(w, dec) < 0.10);
    }
    try testing.expect(drafter > 0 and trunk > 0);
    try testing.expectEqualStrings("4", pk.files.get(dfly_file).?.file.metadata.get("k").?);
    try testing.expectEqualStrings("6", pk.files.get(globals_file).?.file.metadata.get("k").?);
    const raw = try out.readFileAlloc(io, "config.json", a, .limited(1 << 20));
    defer a.free(raw);
    const cfg = try std.json.parseFromSlice(std.json.Value, a, raw, .{});
    defer cfg.deinit();
    try expectK(cfg.value.object.get("drafter_quant").?.object.get("k").?, 4);
    try expectK(cfg.value.object.get("trunk_quant").?.object.get("k").?, 6);
}

/// The banks a capture has no sum for: the embedding's and the drafter's.
fn embedAndDflyBanks(src: *const source.SafetensorsSource, cfg: *const hy4_config.Config) !usize {
    var n: usize = 0;
    var it = src.tensors.iterator();
    while (it.next()) |e| {
        const entry = try census.roleOf(cfg, e.key_ptr.*);
        if (entry.role != .embedding and entry.role != .dfly2) continue;
        n += @intFromBool(formOf(entry.role, e.key_ptr.*, e.value_ptr.*) == .trunk_bank);
    }
    return n;
}

// With real sums and enough routed rows, each bank is rounded for its own input: under the captured Hessian, a trunk
// bank's and an expert's error are below the identity pack's.
test "hy4 convert: a capture pack's banks beat the identity pack's under the captured Hessians (HY4_BF16_TINY_STQ)" {
    const src_env = std.c.getenv("HY4_BF16_TINY_STQ") orelse return error.SkipZigTest;
    if (metal_ctx.noGpuBackend()) return error.SkipZigTest;
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const src_root = std.mem.span(src_env);
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const paths = try capturePaths(a, path_buf[0..try tmp.dir.realPath(io, &path_buf)]);
    defer for (paths) |p| a.free(p);
    var src_dir = try std.Io.Dir.cwd().openDir(io, src_root, .{ .iterate = true });
    defer src_dir.close(io);
    const conf = try readConfig(a, io, src_dir);
    defer a.free(conf.raw);
    const cfg = conf.cfg;
    var src = try source.SafetensorsSource.open(a, io, src_dir);
    defer src.deinit();
    const tokens = 512;
    try writeCalib(a, io, paths[0], &src, &cfg, tokens, false, "");

    const layer = cfg.dense_layers;
    const only_layers = [_]u32{layer};
    const got = try run(a, io, .{ .model_dir = src_root, .out_dir = paths[1], .rate = .{ .n = 64 }, .codes = .capture, .capture_dir = paths[0], .min_rows = 16, .only_layers = &only_layers, .version = "test" }, null);
    const cached = try IdentityCache.get(io, src_root);
    try testing.expectEqual(@as(usize, 0), got.untapped_banks);
    try testing.expectEqual(@as(usize, 0), got.short_banks);
    var pack_dir = try std.Io.Dir.cwd().openDir(io, paths[1], .{});
    defer pack_dir.close(io);
    var id_dir = try std.Io.Dir.cwd().openDir(io, cached.dir, .{});
    defer id_dir.close(io);
    var eb: [64]u8 = undefined;
    var tb: [64]u8 = undefined;
    const exp_file = try layerExpertsFile(&eb, layer);
    const trunk_file = try layerTrunkFile(&tb, layer);
    var pk_trunk = try PackFile.open(a, io, pack_dir, trunk_file);
    defer pk_trunk.deinit(a);
    var ik_trunk = try PackFile.open(a, io, id_dir, trunk_file);
    defer ik_trunk.deinit(a);
    var pk_exp = try PackFile.open(a, io, pack_dir, exp_file);
    defer pk_exp.deinit(a);
    var ik_exp = try PackFile.open(a, io, id_dir, exp_file);
    defer ik_exp.deinit(a);
    var nb: [160]u8 = undefined;

    // The first MoE layer's q_a against its attn_in sum.
    var sums_path: [std.fs.max_path_bytes]u8 = undefined;
    var sums = try drv.Sums.open(a, io, try std.fmt.bufPrint(&sums_path, "{s}/trunk-{d:0>2}.safetensors", .{ paths[0], layer }));
    defer sums.deinit(a);
    const base = try std.fmt.bufPrint(&nb, "model.layers.{d}.self_attn.q_a_proj", .{layer});
    var wb: [192]u8 = undefined;
    const q_loc = src.tensors.get(try std.fmt.bufPrint(&wb, "{s}.weight", .{base})).?;
    const q_gram = (try sums.get(try std.fmt.bufPrint(&sums_path, "layers.{d}.attn_in", .{layer}), q_loc.shape[1] * q_loc.shape[1])).?.gram;
    try testing.expect(try bankWins(a, &src, &pk_trunk.file, &ik_trunk.file, base, q_gram));

    // Expert 0's gate against the latent rows routed to it.
    const lat = cfg.moe_inter;
    var rp: [std.fs.max_path_bytes]u8 = undefined;
    const ids = try drv.readRoutes(a, io, try std.fmt.bufPrint(&rp, "{s}/route-{d:0>2}.u16", .{ paths[0], layer }), cfg.experts);
    defer a.free(ids);
    const rows_raw = try std.Io.Dir.cwd().readFileAlloc(io, try std.fmt.bufPrint(&rp, "{s}/mlp-in-{d:0>2}.bf16", .{ paths[0], layer }), a, .limited(1 << 30));
    defer a.free(rows_raw);
    const h = try a.alloc(f32, lat * lat);
    defer a.free(h);
    @memset(h, 0);
    for (ids, 0..) |e, p| if (e == 0) {
        const t = p / cfg.top_k;
        for (0..lat) |i| for (0..lat) |j| {
            h[i * lat + j] += bf16At(rows_raw, t * lat + i) * bf16At(rows_raw, t * lat + j);
        };
    };
    const w = try a.alloc(f32, lat * lat);
    defer a.free(w);
    try src.readExpertPublic(a, .hy_v4_flash, layer, false, .gate, 0, lat, lat, w);
    const pre = try std.fmt.bufPrint(&nb, "model.layers.{d}.mlp.switch_mlp.gate_proj.g0", .{layer});
    var errs: [2]f64 = undefined;
    for ([2]*const st.File{ &pk_exp.file, &ik_exp.file }, &errs) |p, *e| {
        const dec = try decodeBank(a, p, pre, 0, lat, lat, .{ .n = 64 }, default_expert_dec);
        defer a.free(dec);
        e.* = weightedError(w, dec, h, lat, lat);
    }
    try testing.expect(errs[0] < errs[1]);
}

fn bf16At(raw: []const u8, i: usize) f32 {
    return @bitCast(@as(u32, std.mem.readInt(u16, raw[i * 2 ..][0..2], .little)) << 16);
}

/// Matrix `index` of the leading axis of a `trellis_pm` tensor, back in the pack order `[IT][OT][n]` the decoder reads.
fn packOrderTiles(a: std.mem.Allocator, pm: st.TensorView, index: usize, it: usize, ot: usize, n: usize) ![]u16 {
    const per = it * ot * n;
    const out = try a.alloc(u16, per);
    api.group_layout.tileMajorInverse(u16, out, st.slice(u16, pm)[index * per ..][0..per], it, ot, n);
    return out;
}

/// Bank `pre` (`.trellis`/`.trellis_pm`, `.suh`/`.svh`, matrix `index` of its leading axis) decoded to public `[in, out]` f16 bits.
fn decodeBank(a: std.mem.Allocator, f: *const st.File, pre: []const u8, index: usize, in: usize, out: usize, rate: format.Rate, dec: format.Decode) ![]u16 {
    var kb: [192]u8 = undefined;
    const tiles = (in / 16) * (out / 16) * rate.n;
    var pm_buf: [200]u8 = undefined;
    const pm = f.tensors.get(try std.fmt.bufPrint(&pm_buf, "{s}.trellis_pm", .{pre}));
    const owned: ?[]u16 = if (pm) |v| try packOrderTiles(a, v, index, in / 16, out / 16, rate.n) else null;
    defer if (owned) |o| a.free(o);
    const tr = owned orelse st.slice(u16, f.tensors.get(try std.fmt.bufPrint(&kb, "{s}.trellis", .{pre})) orelse return error.TestTensorMissing)[index * tiles ..][0..tiles];
    const su = st.slice(u16, f.tensors.get(try std.fmt.bufPrint(&kb, "{s}.suh", .{pre})) orelse return error.TestTensorMissing)[index * in ..][0..in];
    const sv = st.slice(u16, f.tensors.get(try std.fmt.bufPrint(&kb, "{s}.svh", .{pre})) orelse return error.TestTensorMissing)[index * out ..][0..out];
    const got = try a.alloc(u16, in * out);
    errdefer a.free(got);
    try format.reconstructPublic(a, tr, su, sv, in, out, rate, dec, got);
    return got;
}

/// Whether trunk bank `base` of `pk` has a lower error under `h` than the same bank of `ik`.
fn bankWins(a: std.mem.Allocator, src: *const source.SafetensorsSource, pk: *const st.File, ik: *const st.File, base: []const u8, h: []const f32) !bool {
    var wb: [192]u8 = undefined;
    const loc = src.tensors.get(try std.fmt.bufPrint(&wb, "{s}.weight", .{base})) orelse return error.TestTensorMissing;
    const out = loc.shape[0];
    const in = loc.shape[1];
    const w = try a.alloc(f32, in * out);
    defer a.free(w);
    try src.readLinearPublic(a, base, out, in, w);
    var errs: [2]f64 = undefined;
    for ([2]*const st.File{ pk, ik }, &errs) |p, *e| {
        const dec = try decodeBank(a, p, base, 0, in, out, default_trunk_rate, trunk_dec);
        defer a.free(dec);
        e.* = weightedError(w, dec, h, in, out);
    }
    return errs[0] < errs[1];
}

// The capture writes a sum for every linear's input; the reader maps each to it, the banks and the linears kept as stored
// alike (kv_a off the grid, the router, the indexer's query, token key and head weights, Engram's projections).
test "hy4 convert: every BF16 linear of a layer maps to the capture sum of its input (HY4_BF16_TINY_STQ)" {
    const src_env = std.c.getenv("HY4_BF16_TINY_STQ") orelse return error.SkipZigTest;
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var src_dir = try std.Io.Dir.cwd().openDir(io, std.mem.span(src_env), .{ .iterate = true });
    defer src_dir.close(io);
    const conf = try readConfig(a, io, src_dir);
    defer a.free(conf.raw);
    var src = try source.SafetensorsSource.open(a, io, src_dir);
    defer src.deinit();
    var linears: usize = 0;
    var it = src.tensors.iterator();
    while (it.next()) |e| {
        const name = e.key_ptr.*;
        const loc = e.value_ptr.*;
        const entry = try census.roleOf(&conf.cfg, name);
        if (entry.layer == null or entry.role == .routed_experts or entry.role == .engram_table) continue;
        if (!std.mem.endsWith(u8, name, ".weight") or loc.shape.len != 2 or !std.mem.eql(u8, loc.dtype, "BF16")) continue;
        linears += 1;
        const kind = tapKindOf(name[0 .. name.len - ".weight".len]) orelse {
            std.log.err("no capture sum maps to {s}", .{name});
            return error.TestUnmappedLinear;
        };
        try testing.expectEqual(entry.layer.?, kind.layer.?);
    }
    try testing.expect(linears > 0);
}

// A capture is checked whole before anything is written: a sum the source's linears read and every MoE layer's rows.
test "hy4 convert: a capture missing a tapped sum or a layer's rows is refused before anything is written (HY4_BF16_TINY_STQ)" {
    const src_env = std.c.getenv("HY4_BF16_TINY_STQ") orelse return error.SkipZigTest;
    if (metal_ctx.noGpuBackend()) return error.SkipZigTest;
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const src_root = std.mem.span(src_env);
    var src_dir = try std.Io.Dir.cwd().openDir(io, src_root, .{ .iterate = true });
    defer src_dir.close(io);
    const conf = try readConfig(a, io, src_dir);
    defer a.free(conf.raw);
    const cfg = conf.cfg;
    var src = try source.SafetensorsSource.open(a, io, src_dir);
    defer src.deinit();
    const engram_layer = for (0..cfg.layers) |l| {
        var nb: [96]u8 = undefined;
        if (src.tensors.get(try std.fmt.bufPrint(&nb, "model.layers.{d}.engram_layer.value_proj.weight", .{l})) != null) break l;
    } else return error.TestNoEngram;
    var kb: [64]u8 = undefined;
    var last: [64]u8 = undefined;
    const cases = [_]struct { omit: []const u8, drop: []const u8, err: anyerror }{
        .{ .omit = try std.fmt.bufPrint(&kb, "layers.{d}.engram_in", .{engram_layer}), .drop = "", .err = error.CaptureSumMissing },
        .{ .omit = "", .drop = try std.fmt.bufPrint(&last, "route-{d:0>2}.u16", .{cfg.layers - 1}), .err = error.CaptureFileMissing },
    };
    for (cases) |cs| {
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        var path_buf: [std.fs.max_path_bytes]u8 = undefined;
        const paths = try capturePaths(a, path_buf[0..try tmp.dir.realPath(io, &path_buf)]);
        defer for (paths) |p| a.free(p);
        try writeCalib(a, io, paths[0], &src, &cfg, 8, true, cs.omit);
        if (cs.drop.len > 0) {
            var cd = try std.Io.Dir.cwd().openDir(io, paths[0], .{});
            defer cd.close(io);
            try cd.deleteFile(io, cs.drop);
        }
        try expectError(cs.err, run(a, io, .{ .model_dir = src_root, .out_dir = paths[1], .rate = .{ .n = 64 }, .codes = .capture, .capture_dir = paths[0], .version = "test" }, null));
        var out = try std.Io.Dir.cwd().openDir(io, paths[1], .{ .iterate = true });
        defer out.close(io);
        var oit = out.iterate();
        try testing.expect(try oit.next(io) == null);
    }
}

// ── pair-major ──────────────────────────────────────────────────────────────────────────────────────

/// The file at `dir/name`, whole.
fn readPackFile(a: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, name: []const u8) ![]u8 {
    return dir.readFileAlloc(io, name, a, .limited(1 << 30));
}

/// `pm` holds the pack order `po` holds, in the layout docs/pack-format.md#tile-order gives, and nothing else differs: every routed
/// trellis is `trellis_pm`, each expert's tiles `tileMajor` of the pack order's, on a page of the file after a header padded to one,
/// the gaps are zero `__pad__` tensors the index lists, the routed shards stamp `tile_order`, the config stamps it in `expert_quant`,
/// and every other file (the trunk, the drafter, the globals, the clones, the sidecars) is the same bytes.
fn expectPairMajorOf(a: std.mem.Allocator, io: std.Io, po: std.Io.Dir, pm: std.Io.Dir, routed_shards: usize, skip_index: bool) !void {
    var routed: usize = 0;
    var same: usize = 0;
    var it = po.iterate();
    while (try it.next(io)) |entry| {
        if (entry.kind != .file or std.mem.startsWith(u8, entry.name, "convert-progress")) continue;
        if (std.mem.eql(u8, entry.name, "config.json") or std.mem.eql(u8, entry.name, "model.safetensors.index.json")) continue;
        const want = try readPackFile(a, io, po, entry.name);
        defer a.free(want);
        const got = try readPackFile(a, io, pm, entry.name);
        defer a.free(got);
        const is_routed = std.mem.startsWith(u8, entry.name, "model-layer-") and std.mem.endsWith(u8, entry.name, ".safetensors");
        if (!is_routed) {
            try testing.expectEqualSlices(u8, want, got);
            same += 1;
            continue;
        }
        routed += 1;
        const stem = entry.name[0 .. entry.name.len - ".safetensors".len];
        const raw_po = try a.alignedAlloc(u8, .of(u32), want.len);
        defer a.free(raw_po);
        @memcpy(raw_po, want);
        const raw_pm = try a.alignedAlloc(u8, .of(u32), got.len);
        defer a.free(raw_pm);
        @memcpy(raw_pm, got);
        var fo = try st.parse(a, raw_po);
        defer fo.deinit(a);
        var fm = try st.parse(a, raw_pm);
        defer fm.deinit(a);
        try testing.expectEqualStrings("pair_major", fm.metadata.get("tile_order") orelse return error.TestNoTileOrder);
        try testing.expect(fo.metadata.get("tile_order") == null);
        try testing.expectEqual(fo.metadata.count() + 1, fm.metadata.count());
        var mit = fo.metadata.iterator();
        while (mit.next()) |m| try testing.expectEqualStrings(m.value_ptr.*, fm.metadata.get(m.key_ptr.*) orelse return error.TestMetadataLost);
        var first: usize = raw_pm.len;
        var pads: usize = 0;
        var tit = fm.tensors.iterator();
        while (tit.next()) |t| {
            first = @min(first, @intFromPtr(t.value_ptr.bytes.ptr) - @intFromPtr(raw_pm.ptr));
            if (!std.mem.startsWith(u8, t.key_ptr.*, shard.pad_prefix)) continue;
            pads += 1;
            try testing.expect(std.mem.startsWith(u8, t.key_ptr.*[shard.pad_prefix.len..], stem));
            try testing.expectEqualStrings("U8", t.value_ptr.dtype);
            try testing.expect(t.value_ptr.shape.len == 1 and t.value_ptr.bytes.len > 0 and t.value_ptr.bytes.len < shard.page);
            for (t.value_ptr.bytes) |b| try testing.expectEqual(@as(u8, 0), b);
        }
        try testing.expectEqual(@as(usize, 0), first % shard.page);
        try testing.expectEqual(fo.tensors.count() + pads, fm.tensors.count());
        var pm_banks: usize = 0;
        var oit = fo.tensors.iterator();
        while (oit.next()) |t| {
            const name = t.key_ptr.*;
            const ref = t.value_ptr.*;
            if (!std.mem.endsWith(u8, name, ".trellis")) {
                const have = fm.tensors.get(name) orelse return error.TestTensorMissing;
                try testing.expectEqualStrings(ref.dtype, have.dtype);
                try testing.expectEqualSlices(usize, ref.shape, have.shape);
                try testing.expectEqualSlices(u8, ref.bytes, have.bytes);
                continue;
            }
            try testing.expect(fm.tensors.get(name) == null);
            var nb: [192]u8 = undefined;
            const have = fm.tensors.get(try std.fmt.bufPrint(&nb, "{s}_pm", .{name})) orelse return error.TestTensorMissing;
            const experts, const tiles_in, const tiles_out, const n = .{ ref.shape[0], ref.shape[1], ref.shape[2], ref.shape[3] };
            try testing.expectEqualStrings("U16", have.dtype);
            try testing.expectEqualSlices(usize, &.{ experts, tiles_out / 2, tiles_in, 2, n }, have.shape);
            try testing.expectEqual(@as(usize, 0), (@intFromPtr(have.bytes.ptr) - @intFromPtr(raw_pm.ptr)) % shard.page);
            const per = tiles_in * tiles_out * n;
            const want_pm = try a.alloc(u16, experts * per);
            defer a.free(want_pm);
            for (0..experts) |e| api.group_layout.tileMajor(u16, want_pm[e * per ..][0..per], st.slice(u16, ref)[e * per ..][0..per], tiles_in, tiles_out, n);
            try testing.expectEqualSlices(u16, want_pm, st.slice(u16, have));
            pm_banks += 1;
        }
        try testing.expect(pm_banks > 0);
    }
    try testing.expectEqual(routed_shards, routed);
    try testing.expect(same > 0);
    if (!skip_index) try expectPairMajorConfigAndIndex(a, io, po, pm);
}

/// The config is the pack order's with `expert_quant.tile_order`, and the index names every tensor of the pack order's (a routed
/// trellis as `trellis_pm`) in the shard it was in, plus every shard's pads, with the same `total_size`.
fn expectPairMajorConfigAndIndex(a: std.mem.Allocator, io: std.Io, po: std.Io.Dir, pm: std.Io.Dir) !void {
    const cfg_po = try readPackFile(a, io, po, "config.json");
    defer a.free(cfg_po);
    const cfg_pm = try readPackFile(a, io, pm, "config.json");
    defer a.free(cfg_pm);
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const ar = arena.allocator();
    var parsed = try std.json.parseFromSliceLeaky(std.json.Value, ar, cfg_pm, .{});
    const eq = parsed.object.getPtr("expert_quant").?;
    try testing.expectEqualStrings("pair_major", eq.object.get("tile_order").?.string);
    try testing.expect(parsed.object.get("trunk_quant").?.object.get("tile_order") == null);
    _ = eq.object.orderedRemove("tile_order");
    const without = try std.json.Stringify.valueAlloc(a, parsed, .{ .whitespace = .indent_2 });
    defer a.free(without);
    try testing.expectEqualStrings(cfg_po, without);

    const idx_po = try readPackFile(a, io, po, "model.safetensors.index.json");
    defer a.free(idx_po);
    const idx_pm = try readPackFile(a, io, pm, "model.safetensors.index.json");
    defer a.free(idx_pm);
    const ip = try std.json.parseFromSliceLeaky(std.json.Value, ar, idx_po, .{});
    const im = try std.json.parseFromSliceLeaky(std.json.Value, ar, idx_pm, .{});
    try testing.expectEqual(ip.object.get("metadata").?.object.get("total_size").?.integer, im.object.get("metadata").?.object.get("total_size").?.integer);
    const wp = ip.object.get("weight_map").?.object;
    const wm = im.object.get("weight_map").?.object;
    var pads: usize = 0;
    var mit = wm.iterator();
    while (mit.next()) |e| pads += @intFromBool(std.mem.startsWith(u8, e.key_ptr.*, shard.pad_prefix));
    try testing.expect(pads > 0);
    try testing.expectEqual(wp.count() + pads, wm.count());
    var pit = wp.iterator();
    while (pit.next()) |e| {
        var nb: [256]u8 = undefined;
        const name = if (isRoutedTrellis(e.key_ptr.*))
            try std.fmt.bufPrint(&nb, "{s}_pm", .{e.key_ptr.*})
        else
            e.key_ptr.*;
        try testing.expectEqualStrings(e.value_ptr.string, (wm.get(name) orelse return error.TestIndexMissing).string);
    }
}

fn isRoutedTrellis(name: []const u8) bool {
    return std.mem.indexOf(u8, name, ".mlp.switch_mlp.") != null and std.mem.endsWith(u8, name, ".trellis");
}

fn convertBothLayouts(codes: Codes) !void {
    const src_env = std.c.getenv("HY4_BF16_TINY_STQ") orelse return error.SkipZigTest;
    if (codes != .synthetic and metal_ctx.noGpuBackend()) return error.SkipZigTest;
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const src_root = std.mem.span(src_env);
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const paths = try capturePaths(a, path_buf[0..try tmp.dir.realPath(io, &path_buf)]);
    defer for (paths) |p| a.free(p);
    var src_dir = try std.Io.Dir.cwd().openDir(io, src_root, .{});
    defer src_dir.close(io);
    const conf = try readConfig(a, io, src_dir);
    defer a.free(conf.raw);
    if (codes == .identity_hessian) {
        const cached = try IdentityCache.get(io, src_root);
        const only_layer = [_]u32{conf.cfg.dense_layers};
        const reference = Options{ .model_dir = src_root, .out_dir = paths[2], .rate = .{ .n = 64 }, .codes = .identity_hessian, .only_layers = &only_layer, .version = "test" };
        const po_summary = try runLayout(a, io, reference, null, false);
        try testing.expectEqualStrings(po_summary.revision(), cached.summary.revision());
        var pm_dir = try std.Io.Dir.cwd().openDir(io, cached.dir, .{ .iterate = true });
        defer pm_dir.close(io);
        var po_dir = try std.Io.Dir.cwd().openDir(io, paths[2], .{ .iterate = true });
        defer po_dir.close(io);
        try expectPairMajorOf(a, io, po_dir, pm_dir, 1, true);
        return;
    }
    const opts = Options{ .model_dir = src_root, .out_dir = paths[1], .rate = .{ .n = 64 }, .codes = codes, .version = "test" };
    const pm_summary = try run(a, io, opts, null);
    var reference = opts;
    reference.out_dir = paths[2];
    const po_summary = try runLayout(a, io, reference, null, false);
    try testing.expectEqualStrings(po_summary.revision(), pm_summary.revision());
    var pm_dir = try std.Io.Dir.cwd().openDir(io, paths[1], .{ .iterate = true });
    defer pm_dir.close(io);
    var po_dir = try std.Io.Dir.cwd().openDir(io, paths[2], .{ .iterate = true });
    defer po_dir.close(io);
    try expectPairMajorOf(a, io, po_dir, pm_dir, conf.cfg.layers - conf.cfg.dense_layers, false);
}

// Hy4-Flash is converted pair-major always: a pack-order write is made by no run, so the pack order is the reference. Both code
// sources write the routed shards (the synthetic banks here, the searched ones in the identity pack).
test "hy4 convert: a synthetic pack's routed experts are the pack order's tiles pair-major, every other file the same (HY4_BF16_TINY_STQ)" {
    try convertBothLayouts(.synthetic);
}

test "hy4 convert: an identity-Hessian pack's routed experts are the pack order's tiles pair-major, every other file the same (HY4_BF16_TINY_STQ)" {
    try convertBothLayouts(.identity_hessian);
}

// A pair-major run goes on from the routed shards of its own order only: a pack-order shard of the same revision is refused by
// name, as a pair-major one is by a run in the pack order, never kept beside shards of the other order.
test "hy4 convert: --resume across the two orders is refused by name, in both directions (HY4_BF16_TINY_STQ)" {
    const src_env = std.c.getenv("HY4_BF16_TINY_STQ") orelse return error.SkipZigTest;
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const paths = try capturePaths(a, path_buf[0..try tmp.dir.realPath(io, &path_buf)]);
    defer for (paths) |p| a.free(p);
    const first_layer = [_]u32{2};
    var cut = Options{ .model_dir = std.mem.span(src_env), .out_dir = paths[1], .rate = .{ .n = 64 }, .codes = .synthetic, .version = "test", .only_layers = &first_layer };
    _ = try runLayout(a, io, cut, null, false);
    cut.out_dir = paths[2];
    _ = try run(a, io, cut, null);
    cut.only_layers = null;
    cut.resuming = true;
    cut.out_dir = paths[1];
    try expectError(error.ResumeTileOrderMismatch, run(a, io, cut, null));
    cut.out_dir = paths[2];
    try expectError(error.ResumeTileOrderMismatch, runLayout(a, io, cut, null, false));
}

test "hy4 convert: --resume into a missing, empty, or shardless --out refuses with ResumeNothingToResume and creates nothing" {
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "src");
    var src_dir = try tmp.dir.openDir(io, "src", .{});
    defer src_dir.close(io);
    const cfg_json =
        \\{"architectures":["HYV4FlashForConditionalGeneration"],"model_type":"hy_v4_flash","dtype":"bfloat16",
        \\"image_token_id":120120,"image_start_token_id":120118,"image_end_token_id":120119,"image_newline_token_id":120121,
        \\"spatial_merge_size":2,
        \\"dfly_num_hidden_layers":1,"dfly_target_kv_layers":[0],"dfly_target_index_layer":[0],
        \\"dfly_mask_token_id":100,"speculative_config":{"method":"dfly","num_speculative_tokens":5},
        \\"text_config":{"model_type":"hy_v4_flash","vocab_size":1024,"hidden_size":128,"num_hidden_layers":1,
        \\"bos_token_id":1,"eos_token_id":2,"pad_token_id":0,"rms_norm_eps":1e-5,
        \\"max_position_embeddings":4096,"hidden_act":"silu","attention_bias":false,"tie_word_embeddings":false,
        \\"layer_types":["deepseek_sparse_attention"],"swa_pattern":[0],"indexer_types":["full"],"mlp_layer_types":["dense"],
        \\"first_k_dense_replace":1,"intermediate_size":256,
        \\"use_mla":true,"gated_mla":true,"gating_type":"elementwise","learnable_sink":true,"sandwich_norm":true,"qk_norm":true,
        \\"num_attention_heads":2,"num_key_value_heads":2,"swa_num_attention_heads":2,
        \\"q_lora_rank":64,"kv_lora_rank":64,"qk_nope_head_dim":32,"qk_rope_head_dim":32,"qk_head_dim":64,"v_head_dim":64,
        \\"swa_qk_nope_head_dim":32,"swa_qk_rope_head_dim":32,"swa_qk_head_dim":64,"swa_v_head_dim":64,
        \\"sliding_window":64,"window_size":[63,0],
        \\"rope_parameters":{"sliding_attention":{"rope_type":"default","rope_theta":10000,"mrope_interleaved":true,"mrope_section":[6,5,5]},
        \\"deepseek_sparse_attention":{"rope_type":"default","rope_theta":10000000,"mrope_interleaved":true,"mrope_section":[6,5,5]}},
        \\"use_dsa":true,"use_compressed_indexer":true,"compressed_indexer_num_attention_heads":2,"compressed_indexer_head_dim":32,
        \\"compressed_indexer_compress_ratio":4,"compressed_indexer_group_topk":8,"compressed_indexer_candidate_topk":32,
        \\"compressed_indexer_key_pooling":"gated","compressed_indexer_skip_fine_select":true,"index_n_heads":2,"index_head_dim":32,"index_topk":32,
        \\"n_routed_experts":2,"num_experts_per_tok":1,"n_shared_experts":1,"moe_intermediate_size":128,"routed_expert_hidden_size":128,
        \\"moe_router_use_sigmoid":true,"moe_router_enable_expert_bias":true,"norm_topk_prob":true,"n_group":1,"topk_group":1,
        \\"routed_scaling_factor":1.0,"swiglu_limit":10.0,
        \\"enable_ihc":true,"hc_mult":4,"hc_eps":1e-6,"hc_magnitude":2.0,"enable_lm_head_fp32":true,"num_nextn_predict_layers":0,
        \\"engram_layer_ids":[1],"engram_max_ngram_size":2,"engram_n_head_per_ngram":1,"engram_n_embed_per_ngram":32,
        \\"engram_pad_id":0,"engram_seed":0,"engram_vocab_size":[101],
        \\"engram_layer_head_vocab_sizes":{"1":[[101]]}}}
    ;
    try src_dir.writeFile(io, .{ .sub_path = "config.json", .data = cfg_json });
    var sb = pack.ShardBuilder.init(a);
    defer sb.deinit();
    const dummy: [16]u8 = @splat(0);
    try sb.add("model.embed_tokens.weight", "BF16", &.{ 2, 4 }, &dummy);
    try sb.flush(io, src_dir, "model.safetensors", &.{});

    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
    const model_dir = try std.fmt.allocPrint(a, "{s}/src", .{root});
    defer a.free(model_dir);

    const missing = try std.fmt.allocPrint(a, "{s}/missing", .{root});
    defer a.free(missing);
    const base_opts: Options = .{ .model_dir = model_dir, .out_dir = missing, .rate = .{ .n = 64 }, .codes = .synthetic, .version = "test", .resuming = true };
    try expectError(error.ResumeNothingToResume, run(a, io, base_opts, null));
    try expectError(error.FileNotFound, tmp.dir.access(io, "missing", .{}));

    try tmp.dir.createDirPath(io, "empty");
    const empty_out = try std.fmt.allocPrint(a, "{s}/empty", .{root});
    defer a.free(empty_out);
    var empty_opts = base_opts;
    empty_opts.out_dir = empty_out;
    try expectError(error.ResumeNothingToResume, run(a, io, empty_opts, null));

    try tmp.dir.createDirPath(io, "stray");
    try tmp.dir.writeFile(io, .{ .sub_path = "stray/notes.txt", .data = "x" });
    const stray_out = try std.fmt.allocPrint(a, "{s}/stray", .{root});
    defer a.free(stray_out);
    var stray_opts = base_opts;
    stray_opts.out_dir = stray_out;
    try expectError(error.ResumeNothingToResume, run(a, io, stray_opts, null));

    try tmp.dir.createDirPath(io, "done");
    try tmp.dir.writeFile(io, .{ .sub_path = "done/config.json", .data = "{}" });
    const done_out = try std.fmt.allocPrint(a, "{s}/done", .{root});
    defer a.free(done_out);
    var done_opts = base_opts;
    done_opts.out_dir = done_out;
    try expectError(error.ResumePackComplete, run(a, io, done_opts, null));

    // Regression: --resume refuses a truncated shard whose on-disk payload is shorter than data_offsets.
    const trunc_out = try std.fmt.allocPrint(a, "{s}/trunc-pack", .{root});
    defer a.free(trunc_out);
    const write_opts: Options = .{ .model_dir = model_dir, .out_dir = trunc_out, .rate = .{ .n = 64 }, .codes = .synthetic, .version = "test" };
    _ = try run(a, io, write_opts, null);
    var od = try std.Io.Dir.cwd().openDir(io, trunc_out, .{});
    defer od.close(io);
    try od.deleteFile(io, "config.json");
    const full = try od.readFileAlloc(io, globals_file, a, .limited(1 << 20));
    defer a.free(full);
    try testing.expect(full.len > 16);
    try od.writeFile(io, .{ .sub_path = globals_file, .data = full[0 .. full.len - 1] });
    var res_opts = write_opts;
    res_opts.resuming = true;
    try expectError(error.TruncatedSafetensors, run(a, io, res_opts, null));
}

test "hy4 convert: revisionId hashes pin_pass, expert_dec window/table, and per-layer capture inputs" {
    const a = testing.allocator;
    const io = testing.io;
    const base = Options{
        .model_dir = "/m",
        .out_dir = "/o",
        .rate = .{ .n = 64 },
        .codes = .identity_hessian,
        .version = "test",
    };
    var bufs: [6][64]u8 = undefined;
    const id_base = try revisionId(&bufs[0], &base, "cfg", "idx", "cap");
    const id_same = try revisionId(&bufs[1], &base, "cfg", "idx", "cap");
    try testing.expectEqualStrings(id_base, id_same);

    var diff_pin = base;
    diff_pin.pin_pass = base.pin_pass + 1;
    const id_pin = try revisionId(&bufs[2], &diff_pin, "cfg", "idx", "cap");
    try testing.expect(!std.mem.eql(u8, id_base, id_pin));

    var diff_win = base;
    diff_win.expert_dec = .{ .codebook = .spec1, .window = .w15, .table = codebook_tables.indexOf("spec1-w15") };
    const id_w15 = try revisionId(&bufs[3], &diff_win, "cfg", "idx", "cap");
    var diff_win16 = diff_win;
    diff_win16.expert_dec.window = .w16;
    const id_w16 = try revisionId(&bufs[4], &diff_win16, "cfg", "idx", "cap");
    try testing.expect(!std.mem.eql(u8, id_w15, id_w16));

    var diff_tab = diff_win;
    diff_tab.expert_dec.table = null;
    const id_notab = try revisionId(&bufs[5], &diff_tab, "cfg", "idx", "cap");
    try testing.expect(!std.mem.eql(u8, id_w15, id_notab));

    // PAIR1 i8_aware mode binds into revisionId for PAIR1, preserves off, and leaves SPEC1 unchanged.
    const prev_i8 = pair_search.i8_aware;
    defer pair_search.i8_aware = prev_i8;
    pair_search.i8_aware = .off;
    var i8_bufs: [4][64]u8 = undefined;
    var o_off = base;
    o_off.pair1_i8_aware = .off;
    const id_i8_off = try revisionId(&i8_bufs[0], &o_off, "cfg", "idx", "cap");
    try testing.expectEqualStrings(id_base, id_i8_off);
    var o_blend = base;
    o_blend.pair1_i8_aware = .blend;
    const id_i8_blend = try revisionId(&i8_bufs[1], &o_blend, "cfg", "idx", "cap");
    var o_pure = base;
    o_pure.pair1_i8_aware = .pure;
    const id_i8_pure = try revisionId(&i8_bufs[2], &o_pure, "cfg", "idx", "cap");
    try testing.expect(!std.mem.eql(u8, id_i8_off, id_i8_blend));
    try testing.expect(!std.mem.eql(u8, id_i8_off, id_i8_pure));
    try testing.expect(!std.mem.eql(u8, id_i8_blend, id_i8_pure));
    var s1_blend = diff_win;
    s1_blend.pair1_i8_aware = .blend;
    const id_s1_blend = try revisionId(&i8_bufs[3], &s1_blend, "cfg", "idx", "cap");
    try testing.expectEqualStrings(id_w15, id_s1_blend);

    // Per-layer capture inputs must bind into the capture-mode revision even when trunk-head.safetensors is unchanged.
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const cap_dir = root_buf[0..try tmp.dir.realPath(io, &root_buf)];
    try tmp.dir.writeFile(io, .{ .sub_path = "trunk-head.safetensors", .data = "HEAD_BYTES" });
    try tmp.dir.writeFile(io, .{ .sub_path = "trunk-00.safetensors", .data = "TRUNK0_A" });
    try tmp.dir.writeFile(io, .{ .sub_path = "trunk-01.safetensors", .data = "TRUNK1_A" });
    try tmp.dir.writeFile(io, .{ .sub_path = "route-01.u16", .data = "ROUTE1_A" });
    try tmp.dir.writeFile(io, .{ .sub_path = "mlp-in-01.bf16", .data = "MLPIN1_A" });

    var cap_opts = base;
    cap_opts.codes = .capture;
    const d0 = try captureDigest(a, io, cap_dir, 1, &.{ 0, 1 });
    const d0_rev = try captureDigest(a, io, cap_dir, 1, &.{ 1, 0 });
    try testing.expectEqualSlices(u8, &d0, &d0_rev);
    var rev_bufs: [4][64]u8 = undefined;
    const r0 = try revisionId(&rev_bufs[0], &cap_opts, "cfg", "idx", &d0);

    try tmp.dir.writeFile(io, .{ .sub_path = "trunk-00.safetensors", .data = "TRUNK0_B" });
    const d1 = try captureDigest(a, io, cap_dir, 1, &.{ 0, 1 });
    const r1 = try revisionId(&rev_bufs[1], &cap_opts, "cfg", "idx", &d1);
    try testing.expect(!std.mem.eql(u8, r0, r1));

    try tmp.dir.writeFile(io, .{ .sub_path = "route-01.u16", .data = "ROUTE1_B" });
    const d2 = try captureDigest(a, io, cap_dir, 1, &.{ 0, 1 });
    const r2 = try revisionId(&rev_bufs[2], &cap_opts, "cfg", "idx", &d2);
    try testing.expect(!std.mem.eql(u8, r1, r2));

    try tmp.dir.writeFile(io, .{ .sub_path = "mlp-in-01.bf16", .data = "MLPIN1_B" });
    const d3 = try captureDigest(a, io, cap_dir, 1, &.{ 0, 1 });
    const r3 = try revisionId(&rev_bufs[3], &cap_opts, "cfg", "idx", &d3);
    try testing.expect(!std.mem.eql(u8, r2, r3));
}

test "encoder hy4: cloneEngram leaks nothing on OOM across every allocation point" {
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "src");
    try tmp.dir.createDirPath(io, "out");

    var src_buf: [std.fs.max_path_bytes]u8 = undefined;
    var out_buf: [std.fs.max_path_bytes]u8 = undefined;
    var src_dir = try tmp.dir.openDir(io, "src", .{ .iterate = true });
    defer src_dir.close(io);
    var out_dir = try tmp.dir.openDir(io, "out", .{ .iterate = true });
    defer out_dir.close(io);
    const src_path = src_buf[0..try src_dir.realPath(io, &src_buf)];
    const out_path = out_buf[0..try out_dir.realPath(io, &out_buf)];

    const t_name = "model.layers.1.engram_layer.multi_head_embedding.weight";
    var sb = pack.ShardBuilder.init(a);
    defer sb.deinit();
    const engram_bytes: [256]u8 = @splat(0x11);
    try sb.add(t_name, "BF16", &.{ 8, 16 }, &engram_bytes);
    try sb.flush(io, src_dir, "model.safetensors", &.{});

    var src = try source.SafetensorsSource.open(a, io, src_dir);
    defer src.deinit();

    const cfg: hy4_config.Config = .{};
    const opts: Options = .{
        .model_dir = src_path,
        .out_dir = out_path,
        .rate = .{ .n = 32 },
        .codes = .synthetic,
        .resuming = true,
        .version = "test",
    };

    const Run = struct {
        fn call(alloc: std.mem.Allocator, io_arg: std.Io, src_arg: *const source.SafetensorsSource, cfg_arg: *const hy4_config.Config, opts_arg: *const Options, out_arg: std.Io.Dir, name: []const u8) !void {
            out_arg.deleteFile(io_arg, "engram-model.safetensors") catch {};
            var entries_map = std.StringHashMap(census.Entry).init(testing.allocator);
            defer entries_map.deinit();
            try entries_map.put(name, .{ .role = .engram_table, .layer = 1 });
            var summary: Summary = .{};
            var w: Writer = .{
                .a = alloc,
                .io = io_arg,
                .src = src_arg,
                .cfg = cfg_arg,
                .opts = opts_arg,
                .out = out_arg,
                .entries = entries_map,
                .pool = undefined,
                .rounded = std.StringHashMap(drv.Dense).init(testing.allocator),
                .summary = &summary,
                .revision = "test",
                .pair_major = true,
            };
            defer w.rounded.deinit();
            var idx_entries = std.ArrayList(pack.IndexEntry).empty;
            defer {
                for (idx_entries.items) |e| {
                    alloc.free(e.tensor);
                    alloc.free(e.file);
                }
                idx_entries.deinit(alloc);
            }
            var clones = std.ArrayList([]u8).empty;
            defer {
                for (clones.items) |c| alloc.free(c);
                clones.deinit(alloc);
            }
            const total = try cloneEngram(&w, &idx_entries, &clones);
            try testing.expectEqual(@as(u64, 256), total);
            try testing.expectEqual(@as(usize, 1), clones.items.len);
        }
    };
    try testing.checkAllAllocationFailures(a, Run.call, .{ io, &src, &cfg, &opts, out_dir, t_name });
}
