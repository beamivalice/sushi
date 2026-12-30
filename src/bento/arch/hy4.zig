//! Hy4.1-Flash (`hy_v4_flash`) zero-MLX STQ pack converter for Sushi 2.0's 5-layer Bento DAG (`bento_hy4.o`).
//!
//! Calls `../codecs/call.zig` (`metal_search`, `quantize`, `pair_search`, `encode`) and therefore
//! inherits `#1444` P1+P2 (`svh` refit + outlier-tile `g_scale` v2 + FP64 Cholesky guard) directly.
//!
//! Both recipes default to FAST8 vision and sym_i8_row Engram. Use --engram-codec bf16 for APFS clones.
//! Supports both target release recipes:
//! - **4bpw uniform:** `SPEC1 K6` trunk/lm_head/embed (`--trunk-k 6`), `PAIR1 K4` uniform experts
//!   (`--expert-codebook pair1 --experts-k 4`), `--drafter-k 4` (`out_proj` at K6), `FAST8` ViT
//!   (default `--vision-codec fast8`; `--vision-codec bf16` opt-out), default `sym_i8_row` Engram.
//! - **2.25bpw 3-group Robust Fisher:** `SPEC1 K5` trunk/lm_head/embed (`--trunk-k 5`),
//!   `PAIR1` 3-group experts (`k = 2.0 / 2.25 / 2.5`) via `--rate-plan` (or `use_default_3group`),
//!   `--drafter-k 4` (`out_proj` at K6), `FAST8` ViT, default `sym_i8_row` Engram.
const std = @import("std");
const host = @import("tensor_host");
const api = @import("sushi_trellis");
const format = api.format;
const codebook_tables = api.codebook_tables;
const source = @import("../core/source.zig");
const shard = @import("../core/shard.zig");
const pack = @import("../core/pack.zig");
const pool_mod = @import("../core/pool.zig");
const fisher = @import("../core/fisher.zig");
const stages_mod = @import("../core/stages.zig");
const codecs_call = @import("../codecs/call.zig");
const encode = codecs_call.encode;
const pair_search = codecs_call.pair_search;
const convert = @import("../pipeline/convert.zig");
const hessians = @import("../pipeline/hessians.zig");
const rate_plan = @import("../pipeline/rate_plan.zig");
const drv = @import("../pipeline/stq_driver.zig");
const ht = @import("hy4_types.zig");
const hy4_vision_fast8 = @import("hy4_vision_fast8.zig");
const hy4_engram_i8 = @import("hy4_engram_i8.zig");

const has_hy4: bool = !@hasDecl(host, "has_hy4") or host.has_hy4;
const hy4_config = if (has_hy4) host.hy4_config else struct {};
const census = if (has_hy4) host.hy4_census else struct {};

pub const default_trunk_rate = ht.default_trunk_rate;
pub const default_expert_rate = ht.default_expert_rate;
pub const default_drafter_rate = ht.default_drafter_rate;
pub const dfly_out_proj_rate = ht.dfly_out_proj_rate;
pub const default_min_rows = ht.default_min_rows;
pub const trunk_dec = ht.trunk_dec;
pub const default_expert_dec = ht.default_expert_dec;
pub const globals_file = ht.globals_file;
pub const dfly_file = ht.dfly_file;
pub const fisher_3group_rates = ht.fisher_3group_rates;
pub const VisionCodec = ht.VisionCodec;
pub const EngramCodec = ht.EngramCodec;
pub const Codes = ht.Codes;
pub const Options = ht.Options;
pub const Summary = ht.Summary;
pub const Sink = ht.Sink;
pub const layerExpertsFile = drv.layerExpertsFile;
pub const layerTrunkFile = drv.layerTrunkFile;

const Form = enum { routed, router, trunk_bank, vision_fast8, engram_table, stored };

const Unit = union(enum) {
    layer: u32,
    dfly,
    globals,
};

const TapKind = struct { name: []const u8, layer: ?u32 };

fn onGrid(shape: []const usize) bool {
    return shape.len == 2 and shape[0] > 0 and shape[1] > 0 and shape[0] % 128 == 0 and shape[1] % 128 == 0;
}

/// Maps every Hy4.1 census role to its pack storage form:
/// - `routed_experts`: PAIR1 (or SPEC1) rate-group banks (`trellis_pm`)
/// - `router`: rows permuted to match rate-group order
/// - `engram_table`: `sym_i8_row` quantized shard (`--engram-codec sym_i8`, default) or APFS `clonefile` BF16 shard (`--engram-codec bf16`)
/// - `embedding`, `lm_head`, `attention`, `dense_ffn`, `shared_experts`, `latent_proj`, `dfly2`:
///   SPEC1 bank when BF16 2D on the 128 grid (`logit_correction.{gate,up,down,out}_proj` are all on-grid;
///   `kv_a_proj_with_mqa` [576, 3072], norms, `slot_scale`, `mtp_fusion.gate*`, `confidence_head.*` stay BF16).
/// - `vision`: the 6 per-layer ViT linears encode to `FAST8` (`I8 [N, K_pad]` + `F16 [K_pad/128, N]`) when
///   `vision_codec == .fast8`; embeddings, norms, biases, and `vit.perceive.*` stay BF16 as stored.
/// - all small tensors: copied BF16 as stored.
fn formOf(role: anytype, name: []const u8, loc: source.TensorLoc, vision_codec: VisionCodec) Form {
    return switch (role) {
        .routed_experts => .routed,
        .router => .router,
        .engram_table => .engram_table,
        .embedding, .lm_head, .attention, .dense_ffn, .shared_experts, .latent_proj, .dfly2 => if (std.mem.endsWith(u8, name, ".weight") and
            std.mem.eql(u8, loc.dtype, "BF16") and onGrid(loc.shape)) .trunk_bank else .stored,
        .vision => if (vision_codec == .fast8 and hy4_vision_fast8.isVisionLinearWeight(name)) .vision_fast8 else .stored,
        .final_norm, .hc_head, .layer_norm, .hc_mix, .indexer, .ffn_norm, .engram => .stored,
    };
}

fn unitOf(entry: anytype) Unit {
    if (entry.role == .dfly2) return .dfly;
    if (entry.layer) |l| return .{ .layer = l };
    return .globals;
}

fn unitEql(a: Unit, b: Unit) bool {
    return switch (a) {
        .layer => |l| b == .layer and b.layer == l,
        .dfly => b == .dfly,
        .globals => b == .globals,
    };
}

fn bankRate(name: []const u8, opts: *const Options) format.Rate {
    if (std.mem.eql(u8, name, "model.dfly_layers.logit_correction.out_proj.weight")) return opts.drafter_out_proj_rate;
    if (std.mem.startsWith(u8, name, "model.dfly_layers.")) return opts.drafterRate();
    return opts.trunk_rate;
}

fn unitRate(unit: Unit, opts: *const Options) format.Rate {
    return if (unit == .dfly) opts.drafterRate() else opts.trunk_rate;
}

/// Capture tap kind whose `X^T X` Gram a linear reads; null for embedding, DFly2.1, and untapped tensors.
pub fn tapKindOf(base: []const u8) ?TapKind {
    if (std.mem.eql(u8, base, "lm_head")) return .{ .name = "head_in", .layer = null };
    const pre = "model.layers.";
    if (!std.mem.startsWith(u8, base, pre)) return null;
    const dot = std.mem.indexOfScalarPos(u8, base, pre.len, '.') orelse return null;
    const idx_str = base[pre.len..dot];
    if (idx_str.len == 0) return null;
    for (idx_str) |ch| if (ch < '0' or ch > '9') return null;
    const layer = std.fmt.parseUnsigned(u32, idx_str, 10) catch return null;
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

fn expertGeometry(src: *const source.SafetensorsSource, layer: u32) !ExpertGeometry {
    var nb: [2][128]u8 = undefined;
    const gu = src.tensors.get(try std.fmt.bufPrint(&nb[0], "model.layers.{d}.mlp.experts.gate_up_proj", .{layer})) orelse return error.SourceTensorMissing;
    const dn = src.tensors.get(try std.fmt.bufPrint(&nb[1], "model.layers.{d}.mlp.experts.down_proj", .{layer})) orelse return error.SourceTensorMissing;
    if (gu.shape.len != 3 or dn.shape.len != 3 or !std.mem.eql(u8, gu.dtype, "BF16") or !std.mem.eql(u8, dn.dtype, "BF16")) return error.Hy4ExpertLayout;
    const g = ExpertGeometry{ .experts = gu.shape[0], .latent = gu.shape[2], .inter = gu.shape[1] / 2 };
    if (gu.shape[1] % 2 != 0 or dn.shape[0] != g.experts or dn.shape[1] != g.latent or dn.shape[2] != g.inter) return error.Hy4ExpertLayout;
    if (g.latent % 128 != 0 or g.inter % 128 != 0) return error.Hy4ExpertsOffGrid;
    return g;
}

/// Default balanced 3-group PAIR1 classes (`k = 2.5 / 2.25 / 2.0`, widest first) for `2.25bpw` packs
/// when `--rate-plan` is omitted and `opts.use_default_3group == true`.
pub fn default3GroupClasses(a: std.mem.Allocator, experts: usize) ![]convert.Class {
    const k = fisher_3group_rates.len;
    const classes = try a.alloc(convert.Class, k);
    errdefer a.free(classes);
    var built: usize = 0;
    errdefer for (classes[0..built]) |c| a.free(c.ids);
    const base = experts / k;
    const rem = experts % k;
    var cursor: usize = 0;
    for (fisher_3group_rates, 0..) |rate, gi| {
        const count = base + @as(usize, if (gi < rem) 1 else 0);
        if (count == 0) continue;
        const ids = try a.alloc(u32, count);
        for (ids, 0..) |*id, j| id.* = @intCast(cursor + j);
        cursor += count;
        classes[built] = .{ .gate_up = rate, .down = rate, .ids = ids };
        built += 1;
    }
    if (built == classes.len) return classes;
    const shrunk = try a.alloc(convert.Class, built);
    @memcpy(shrunk, classes[0..built]);
    a.free(classes);
    return shrunk;
}

fn readConfig(a: std.mem.Allocator, io: std.Io, dir: std.Io.Dir) !struct { raw: []u8, cfg: hy4_config.Config } {
    const raw = try dir.readFileAlloc(io, "config.json", a, .limited(16 << 20));
    errdefer a.free(raw);
    if (try source.identifyConfigJson(a, raw) != .hy_v4_flash) return error.ArchitectureNotConvertible;
    const cfg = try hy4_config.parseTextWith(a, raw);
    return .{ .raw = raw, .cfg = cfg };
}

fn captureRows(io: std.Io, dir: std.Io.Dir, layer: usize, buf: []u8) !struct { name: []const u8, bf16: bool } {
    var alt: [std.fs.max_path_bytes]u8 = undefined;
    const bf = try std.fmt.bufPrint(buf, "mlp-in-{d:0>2}.bf16", .{layer});
    const fp = try std.fmt.bufPrint(&alt, "mlp-in-{d:0>2}.f32", .{layer});
    const has_bf = drv.exists(io, dir, bf);
    const has_fp = drv.exists(io, dir, fp);
    if (has_bf and has_fp) return error.CaptureRowsAmbiguous;
    if (has_bf) return .{ .name = bf, .bf16 = true };
    if (!has_fp) return error.CaptureFileMissing;
    @memcpy(buf[0..fp.len], fp);
    return .{ .name = buf[0..fp.len], .bf16 = false };
}

fn captureDigest(a: std.mem.Allocator, io: std.Io, opts: *const Options, dense_layers: u32, layer_count: u32) ![32]u8 {
    const cwd = std.Io.Dir.cwd();
    var capture = if (opts.codes == .capture) try cwd.openDir(io, opts.capture_dir, .{}) else null;
    defer if (capture) |*dir| dir.close(io);
    var fisher_dir = if (opts.fisher_dir) |path| try cwd.openDir(io, path, .{}) else null;
    defer if (fisher_dir) |*fd| fd.close(io);
    const chunk = try a.alloc(u8, 4 << 20);
    defer a.free(chunk);
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    var nb: [std.fs.max_path_bytes]u8 = undefined;
    if (capture) |dir| try drv.hashCaptureFile(io, dir, "trunk-head.safetensors", &h, chunk);
    for (0..layer_count) |l| {
        if (l >= dense_layers) {
            if (fisher_dir) |fd| try drv.hashCaptureFile(io, fd, try std.fmt.bufPrint(&nb, "fisher-{d:0>2}.npz", .{l}), &h, chunk);
        }
        const dir = capture orelse continue;
        try drv.hashCaptureFile(io, dir, try std.fmt.bufPrint(&nb, "trunk-{d:0>2}.safetensors", .{l}), &h, chunk);
        if (l >= dense_layers) {
            try drv.hashCaptureFile(io, dir, try std.fmt.bufPrint(&nb, "route-{d:0>2}.u16", .{l}), &h, chunk);
            const rows = try captureRows(io, dir, l, &nb);
            try drv.hashCaptureFile(io, dir, rows.name, &h, chunk);
        }
    }
    var out: [32]u8 = undefined;
    h.final(&out);
    return out;
}

// Mirror quantize.envDefaultOn across the codec unit boundary.
fn refitSetting(name: [*:0]const u8) bool {
    const value = std.mem.span(std.c.getenv(name) orelse return true);
    for ([_][]const u8{ "0", "false", "off", "no" }) |off|
        if (std.ascii.eqlIgnoreCase(value, off)) return false;
    return true;
}

fn revisionId(buf: []u8, opts: *const Options, source_config: []const u8, index: []const u8, cap_digest: []const u8) ![]const u8 {
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    var k_buf: [16]u8 = undefined;
    var num_buf: [64]u8 = undefined;
    h.update(opts.version);
    h.update("|hy41-v2|");
    h.update(@tagName(opts.factor_precision));
    h.update(hessians.gramTag());
    const max_rows = if (std.c.getenv("SUSHI_ENCODER_HESSIAN_MAX_ROWS")) |raw| std.fmt.parseInt(usize, std.mem.span(raw), 10) catch 0 else 0;
    var settings: [256]u8 = undefined;
    h.update(try std.fmt.bufPrint(&settings, "|rows={d}|svh={}|gscale={}|tf32={}|batch={d}|", .{
        max_rows, refitSetting("SUSHI_BENTO_SVH_REFIT"), refitSetting("SUSHI_BENTO_GSCALE_V2"), hessians.allowTf32(), opts.batch,
    }));
    // Search overrides can change the selected codes even with identical rates and inputs.
    for ([_][:0]const u8{
        "SUSHI_ENCODER_SHARE_GATE_UP_SUH", "SUSHI_ENCODER_PAIR1_BEAM",       "SUSHI_ENCODER_PAIR1_BEAM_COLD",
        "SUSHI_ENCODER_PAIR1_FP16",        "SUSHI_ENCODER_PAIR1_LANES",      "SUSHI_ENCODER_PAIR1_INDIRECT_FB",
        "SUSHI_ENCODER_PAIR1_SCALE_FAST",  "SUSHI_ENCODER_PAIR1_SPHERE",     "SUSHI_ENCODER_PAIR1_WAVA",
        "SUSHI_ENCODER_SPEC1_PULL",        "SUSHI_ENCODER_SPEC1_SCALE_FAST", "SUSHI_ENCODER_SPEC1_WAVA",
    }) |name| {
        const value = std.c.getenv(name.ptr) orelse continue;
        h.update(name);
        h.update("=");
        h.update(std.mem.span(value));
        h.update("\x00");
    }
    if (opts.fisher_dir != null) {
        h.update("|fisher|");
        h.update(try opts.fisher_config.resumeTag(&settings));
    }
    h.update(codebook_tables.tables[trunk_dec.table.?].name);
    h.update(opts.codes.hessian());
    h.update(opts.rate.kText(&k_buf));
    h.update("|");
    h.update(opts.trunk_rate.kText(&k_buf));
    h.update("|");
    h.update(opts.drafterRate().kText(&k_buf));
    h.update("|");
    h.update(opts.drafter_out_proj_rate.kText(&k_buf));
    h.update(@tagName(opts.expert_dec.codebook));
    h.update(@tagName(opts.expert_dec.window));
    if (opts.expert_dec.table) |tid| h.update(codebook_tables.tables[tid].name);
    if (opts.plan) |p| h.update(&p.sha256);
    if (opts.use_default_3group) h.update("|3g");
    h.update("|vision:");
    h.update(@tagName(opts.vision_codec));
    h.update("|engram:");
    h.update(@tagName(opts.engram_codec));
    h.update(try std.fmt.bufPrint(&num_buf, "|{d}|{d}|", .{ opts.pin_pass, opts.min_rows }));
    if (opts.expert_dec.codebook == .pair1) h.update(@tagName(opts.pair1_i8_aware orelse pair_search.getI8Aware()));
    h.update(source_config);
    h.update(index);
    h.update(cap_digest);
    var dig: [32]u8 = undefined;
    h.final(&dig);
    const hex = std.fmt.bytesToHex(dig[0..6].*, .lower);
    return std.fmt.bufPrint(buf, "{s}-{s}", .{ @tagName(opts.codes), &hex });
}

fn checkShardReusable(a: std.mem.Allocator, io: std.Io, out: std.Io.Dir, file: []const u8, revision: []const u8, expect_pair_major: bool) !bool {
    if (!try drv.validateShardFile(a, io, out, file)) return false;
    var f = try out.openFile(io, file, .{});
    defer f.close(io);
    var len_buf: [8]u8 = undefined;
    _ = try f.readPositionalAll(io, &len_buf, 0);
    const hdr_len = std.mem.readInt(u64, &len_buf, .little);
    const raw = try a.alloc(u8, @intCast(hdr_len));
    defer a.free(raw);
    _ = try f.readPositionalAll(io, raw, 8);
    const parsed = try std.json.parseFromSlice(std.json.Value, a, raw, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.ResumeRevisionMismatch;
    const meta_v = parsed.value.object.get("__metadata__") orelse return error.ResumeRevisionMismatch;
    if (meta_v != .object) return error.ResumeRevisionMismatch;
    const rev_v = meta_v.object.get("pack_revision") orelse return error.ResumeRevisionMismatch;
    if (rev_v != .string or !std.mem.eql(u8, rev_v.string, revision)) return error.ResumeRevisionMismatch;
    if (expect_pair_major) {
        const to_v = meta_v.object.get("tile_order") orelse return error.ResumeTileOrderMismatch;
        if (to_v != .string or !std.mem.eql(u8, to_v.string, "pair_major")) return error.ResumeTileOrderMismatch;
    }
    return true;
}

fn buildConfig(
    a: std.mem.Allocator,
    source_config: []const u8,
    widest: format.Rate,
    opts: *const Options,
    revision: []const u8,
    unstamped: []const []u8,
    has_dfly: bool,
) ![]u8 {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const ar = arena.allocator();
    const parsed = std.json.parseFromSliceLeaky(std.json.Value, ar, source_config, .{}) catch return error.SourceConfigInvalid;
    if (parsed != .object) return error.SourceConfigInvalid;
    var root = parsed.object;
    var k_buf: [4][16]u8 = undefined;
    const base_extra = [_][2][]const u8{ .{ "encoder", opts.version }, .{ "hessian", opts.codes.hessian() } };
    var expert_extra: [3][2][]const u8 = .{ base_extra[0], base_extra[1], .{ "", "" } };
    const expert_slice: []const [2][]const u8 = if (opts.plan) |p| blk: {
        expert_extra[2] = .{ "rate_plan_sha256", &p.sha256 };
        break :blk &expert_extra;
    } else if (opts.use_default_3group) blk: {
        expert_extra[2] = .{ "rate_plan", "default_3group_2.0_2.25_2.5" };
        break :blk &expert_extra;
    } else &base_extra;
    try drv.putQuantObject(ar, &root, "expert_quant", opts.expert_dec, widest.kText(&k_buf[0]), true, expert_slice);
    try drv.putQuantObject(ar, &root, "trunk_quant", trunk_dec, opts.trunk_rate.kText(&k_buf[1]), false, &base_extra);
    if (has_dfly) {
        var dfly_extra = [_][2][]const u8{
            base_extra[0],
            base_extra[1],
            .{ "out_proj_k", opts.drafter_out_proj_rate.kText(&k_buf[3]) },
        };
        try drv.putQuantObject(ar, &root, "drafter_quant", trunk_dec, opts.drafterRate().kText(&k_buf[2]), false, &dfly_extra);
    }
    try root.put(ar, "engram_tables", .{ .string = if (opts.engram_codec == .sym_i8) hy4_engram_i8.FORMAT_TAG else "bf16" });
    try root.put(ar, "vision_codec", .{ .string = @tagName(opts.vision_codec) });
    try root.put(ar, "synthetic", .{ .bool = false });
    var rev = std.json.ObjectMap.empty;
    try rev.put(ar, "id", .{ .string = revision });
    var list = std.json.Array.init(ar);
    for (unstamped) |u| try list.append(.{ .string = u });
    try rev.put(ar, "unstamped", .{ .array = list });
    try root.put(ar, "pack_revision", .{ .object = rev });
    return std.json.Stringify.valueAlloc(a, std.json.Value{ .object = root }, .{ .whitespace = .indent_2 });
}

fn checkEngramI8Reusable(a: std.mem.Allocator, io: std.Io, out: std.Io.Dir, file: []const u8, tensor_name: []const u8, rows: u64, w_row: u64, revision: []const u8) !bool {
    if (!try drv.validateShardFile(a, io, out, file)) return false;
    var f = try out.openFile(io, file, .{});
    defer f.close(io);
    var len_buf: [8]u8 = undefined;
    if (try f.readPositionalAll(io, &len_buf, 0) != 8) return false;
    const hdr_len = std.mem.readInt(u64, &len_buf, .little);
    if (hdr_len == 0 or hdr_len > hy4_engram_i8.MAX_HEADER_BYTES) return false;
    const raw = try a.alloc(u8, @intCast(hdr_len));
    defer a.free(raw);
    if (try f.readPositionalAll(io, raw, 8) != raw.len) return false;
    var parsed = std.json.parseFromSlice(std.json.Value, a, raw, .{}) catch return false;
    defer parsed.deinit();
    if (parsed.value != .object) return false;
    const meta_v = parsed.value.object.get("__metadata__") orelse return false;
    if (meta_v != .object) return false;
    const rev = meta_v.object.get("pack_revision") orelse return error.ResumeRevisionMismatch;
    if (rev != .string or !std.mem.eql(u8, rev.string, revision)) return error.ResumeRevisionMismatch;
    const fmt_v = meta_v.object.get("engram_format") orelse return false;
    if (fmt_v != .string or !std.mem.eql(u8, fmt_v.string, hy4_engram_i8.FORMAT_TAG)) return false;
    const tv = parsed.value.object.get(tensor_name) orelse return false;
    if (tv != .object) return false;
    const dt = tv.object.get("dtype") orelse return false;
    if (dt != .string or !std.mem.eql(u8, dt.string, "U8")) return false;
    const sh = tv.object.get("shape") orelse return false;
    if (sh != .array or sh.array.items.len != 2) return false;
    if (sh.array.items[0] != .integer or sh.array.items[1] != .integer) return false;
    if (sh.array.items[0].integer != rows or sh.array.items[1].integer != w_row) return false;
    const offsets = tv.object.get("data_offsets") orelse return false;
    if (offsets != .array or offsets.array.items.len != 2) return false;
    const bounds = offsets.array.items;
    const expected = std.math.mul(u64, rows, w_row) catch return false;
    return bounds[0] == .integer and bounds[0].integer == 0 and bounds[1] == .integer and
        bounds[1].integer == expected and (try f.stat(io)).size - 8 - hdr_len == expected;
}

fn engramDstName(a: std.mem.Allocator, shard_name: []const u8) ![]u8 {
    const dst = try std.fmt.allocPrint(a, "engram-{s}", .{shard_name});
    for (dst["engram-".len..]) |*c| {
        if (c.* == '/') c.* = '-';
    }
    return dst;
}

fn transcodeEngramSymI8(
    a: std.mem.Allocator,
    io: std.Io,
    out_dir: std.Io.Dir,
    src: *const source.SafetensorsSource,
    entries: *const std.StringHashMap(census.Entry),
    opts: *const Options,
    sink: ?Sink,
    extra: *std.ArrayList(pack.IndexEntry),
    summary: *Summary,
) !u64 {
    var extra_bytes: u64 = 0;
    const workers = @max(@as(usize, 1), @min(pool_mod.cpuCount(), 16));
    var it = entries.iterator();
    while (it.next()) |e| {
        if (e.value_ptr.role != .engram_table) continue;
        const tensor_name = e.key_ptr.*;
        const loc = src.tensors.get(tensor_name).?;
        if (loc.shape.len != 2) return error.InvalidGeometry;
        const shard_name = src.shards[loc.shard_idx];
        const dst_name = if (e.value_ptr.layer) |l|
            try std.fmt.allocPrint(a, "engram-layer-{d:0>2}.safetensors", .{l})
        else
            try engramDstName(a, shard_name);
        errdefer a.free(dst_name);

        const rows: u64 = loc.shape[0];
        const w_row: u64 = std.math.add(u64, loc.shape[1], 2) catch return error.InvalidGeometry;
        const expected_bytes = std.math.mul(u64, rows, w_row) catch return error.InvalidGeometry;
        const reusable = opts.resuming and try checkEngramI8Reusable(a, io, out_dir, dst_name, tensor_name, rows, w_row, summary.revision());
        if (reusable) {
            summary.units_resumed += 1;
            extra_bytes = std.math.add(u64, extra_bytes, expected_bytes) catch return error.InvalidGeometry;
        } else {
            const src_path = try std.fmt.allocPrint(a, "{s}/{s}", .{ opts.model_dir, shard_name });
            defer a.free(src_path);
            const dst_path = try std.fmt.allocPrint(a, "{s}/{s}", .{ opts.out_dir, dst_name });
            defer a.free(dst_path);
            drv.say(sink, "hy4.1 Engram sym_i8_row ({s})", .{dst_name});
            const stats = try hy4_engram_i8.transcodeShard(a, io, src_path, dst_path, tensor_name, summary.revision(), workers);
            extra_bytes += stats.dst_bytes;
            summary.bytes_written += stats.dst_bytes;
        }
        const tensor_dup = try a.dupe(u8, tensor_name);
        errdefer a.free(tensor_dup);
        try extra.append(a, .{ .tensor = tensor_dup, .file = dst_name });
        summary.engram_tables += 1;
    }
    return extra_bytes;
}

fn cloneEngram(
    a: std.mem.Allocator,
    io: std.Io,
    src_dir: std.Io.Dir,
    out_dir: std.Io.Dir,
    src: *const source.SafetensorsSource,
    entries: *const std.StringHashMap(census.Entry),
    resuming: bool,
    extra: *std.ArrayList(pack.IndexEntry),
    clones: *std.ArrayList([]u8),
    summary: *Summary,
) !u64 {
    var extra_bytes: u64 = 0;
    var it = entries.iterator();
    while (it.next()) |e| {
        if (e.value_ptr.role != .engram_table) continue;
        const loc = src.tensors.get(e.key_ptr.*).?;
        const shard_name = src.shards[loc.shard_idx];
        const dst_name = try engramDstName(a, shard_name);
        var known = false;
        for (clones.items) |c| known = known or std.mem.eql(u8, c, dst_name);
        if (known) {
            a.free(dst_name);
        } else {
            errdefer a.free(dst_name);
            if (resuming) out_dir.deleteFile(io, dst_name) catch |err| if (err != error.FileNotFound) return err;
            try pack.cloneOrCopyShard(io, src_dir, shard_name, out_dir, dst_name);
            try clones.append(a, dst_name);
        }
        const tensor = try a.dupe(u8, e.key_ptr.*);
        errdefer a.free(tensor);
        const file = try engramDstName(a, shard_name);
        errdefer a.free(file);
        try extra.append(a, .{ .tensor = tensor, .file = file });
        if (loc.end < loc.start) return error.InvalidGeometry;
        extra_bytes = std.math.add(u64, extra_bytes, loc.end - loc.start) catch return error.InvalidGeometry;
        summary.engram_tables += 1;
    }
    return extra_bytes;
}

fn checkCapture(a: std.mem.Allocator, io: std.Io, src: *const source.SafetensorsSource, capture_dir: []const u8, layers: []const u32, check_head: bool) !void {
    var nb: [std.fs.max_path_bytes]u8 = undefined;
    if (check_head) {
        const hp = try std.fmt.bufPrint(&nb, "{s}/trunk-head.safetensors", .{capture_dir});
        var h_sums = try drv.Sums.open(a, io, hp);
        defer h_sums.deinit(a);
        const loc = src.tensors.get("lm_head.weight") orelse return error.SourceTensorMissing;
        if (loc.shape.len != 2 or loc.shape[0] == 0 or loc.shape[1] == 0) return error.InvalidGeometry;
        const head_elems = std.math.mul(usize, loc.shape[1], loc.shape[1]) catch return error.InvalidGeometry;
        if ((try h_sums.get("head_in", head_elems)) == null) return error.CaptureSumMissing;
    }
    for (layers) |l| {
        const tp = try std.fmt.bufPrint(&nb, "{s}/trunk-{d:0>2}.safetensors", .{ capture_dir, l });
        var sums = try drv.Sums.open(a, io, tp);
        defer sums.deinit(a);
        var it = src.tensors.iterator();
        while (it.next()) |e| {
            const name = e.key_ptr.*;
            if (!std.mem.endsWith(u8, name, ".weight") or e.value_ptr.shape.len != 2 or !std.mem.eql(u8, e.value_ptr.dtype, "BF16")) continue;
            const kind = tapKindOf(name[0 .. name.len - ".weight".len]) orelse continue;
            if (kind.layer != l) continue;
            var kb: [128]u8 = undefined;
            const key = try std.fmt.bufPrint(&kb, "layers.{d}.{s}", .{ l, kind.name });
            const in_dim = e.value_ptr.shape[1];
            if (e.value_ptr.shape[0] == 0 or in_dim == 0) return error.InvalidGeometry;
            const gram_elems = std.math.mul(usize, in_dim, in_dim) catch return error.InvalidGeometry;
            if ((try sums.get(key, gram_elems)) == null) return error.CaptureSumMissing;
        }
    }
}

fn convertExpertsLayer(
    a: std.mem.Allocator,
    io: std.Io,
    out: std.Io.Dir,
    src: *const source.SafetensorsSource,
    cfg: *const hy4_config.Config,
    layer: u32,
    classes: []const convert.Class,
    opts: *const Options,
    revision: []const u8,
    summary: *Summary,
) !void {
    const g = try expertGeometry(src, layer);
    var file_buf: [64]u8 = undefined;
    const file = try layerExpertsFile(&file_buf, layer);
    var nest_buf: [64]u8 = undefined;
    const nest = try std.fmt.bufPrint(&nest_buf, "model.layers.{d}", .{layer});

    if (opts.resuming and try checkShardReusable(a, io, out, file, revision, true)) {
        summary.experts_resumed += 1;
        return;
    }

    const geom = convert.Geometry{ .experts = g.experts, .hidden = g.latent, .inter = g.inter };
    var widest = format.Rate{ .n = 0 };
    for (classes) |c| widest.n = @max(widest.n, @max(c.gate_up.n, c.down.n));

    var lf: ?fisher.LayerFisher = if (opts.fisher_dir) |fd|
        try fisher.loadLayer(a, io, fd, layer, g.experts, g.latent, g.inter)
    else
        null;
    defer if (lf) |*f| f.deinit();

    var pin_buf: [24]u8 = undefined;
    var rows_buf: [24]u8 = undefined;
    const prov = [_][2][]const u8{
        .{ "encoder", opts.version },
        .{ "pack_revision", revision },
        .{ "synthetic", "false" },
        .{ "hessian", opts.codes.hessian() },
        .{ "quantizer", "ldlq" },
        .{ "global_scale_search", "golden" },
        .{ "hessian_min_rows", try std.fmt.bufPrint(&rows_buf, "{d}", .{opts.min_rows}) },
        .{ "pin_pass", try std.fmt.bufPrint(&pin_buf, "{d}", .{opts.pin_pass}) },
    };

    const policy = convert.Policy{
        .rate = widest,
        .dec = opts.expert_dec,
        .min_rows = opts.min_rows,
        .batch = opts.batch,
        .factor_precision = opts.factor_precision,
        .pin_pass = opts.pin_pass,
        .provenance = &prov,
        .classes = classes,
        .fisher = if (lf) |*f| f else null,
        .fisher_config = opts.fisher_config,
        .arch = .hy_v4_flash,
        .naming = .{ .nest = nest, .file = file, .pair_major = true },
    };

    if (opts.codes == .capture) {
        var rp: [std.fs.max_path_bytes]u8 = undefined;
        const route_path = try std.fmt.bufPrint(&rp, "{s}/route-{d:0>2}.u16", .{ opts.capture_dir, layer });
        const ids = try drv.readRoutes(a, io, route_path, g.experts);
        defer a.free(ids);
        if (ids.len == 0 or cfg.top_k == 0 or ids.len % cfg.top_k != 0) return error.CaptureRowsMismatch;
        const tokens = ids.len / cfg.top_k;
        var xp: [std.fs.max_path_bytes]u8 = undefined;
        var dir = try std.Io.Dir.cwd().openDir(io, opts.capture_dir, .{});
        defer dir.close(io);
        const rows = try captureRows(io, dir, layer, &rp);
        const rows_path = try std.fmt.bufPrint(&xp, "{s}/{s}", .{ opts.capture_dir, rows.name });
        var x = try drv.fileMatrix(a, rows_path, tokens, g.latent, if (rows.bf16) .bf16 else .f32);
        defer x.deinit();
        var rh = try hessians.RowsHessians.init(a, src, layer, false, geom, x.view(), ids, cfg.top_k);
        defer rh.deinit();
        rh.arch = .hy_v4_flash;
        rh.limit = cfg.swiglu_limit;
        const stats = try convert.convertLayer(a, io, out, src, layer, false, geom, policy, rh.hessianSource());
        summary.short_banks += stats.gate_up_identity + stats.down_identity;
    } else {
        _ = try convert.convertLayer(a, io, out, src, layer, false, geom, policy, null);
    }
    summary.expert_layers += 1;
    summary.expert_groups += classes.len;
}

fn writeUnitShard(
    a: std.mem.Allocator,
    io: std.Io,
    out: std.Io.Dir,
    pool: *pool_mod.Pool,
    src: *const source.SafetensorsSource,
    entries: *const std.StringHashMap(census.Entry),
    unit: Unit,
    file: []const u8,
    perm: ?[]const u32,
    opts: *const Options,
    revision: []const u8,
    summary: *Summary,
) !void {
    if (opts.resuming and try checkShardReusable(a, io, out, file, revision, false)) {
        summary.units_resumed += 1;
        return;
    }

    var sums_opt: ?drv.Sums = null;
    defer if (sums_opt) |*s| s.deinit(a);
    if (opts.codes == .capture) switch (unit) {
        .layer => |l| {
            var sp: [std.fs.max_path_bytes]u8 = undefined;
            sums_opt = try drv.Sums.open(a, io, try std.fmt.bufPrint(&sp, "{s}/trunk-{d:0>2}.safetensors", .{ opts.capture_dir, l }));
        },
        .globals => {
            var sp: [std.fs.max_path_bytes]u8 = undefined;
            sums_opt = try drv.Sums.open(a, io, try std.fmt.bufPrint(&sp, "{s}/trunk-head.safetensors", .{opts.capture_dir}));
        },
        .dfly => {},
    };
    const sums: ?*const drv.Sums = if (sums_opt) |*s| s else null;

    var builder = pack.ShardBuilder.init(a);
    defer builder.deinit();
    var stages: stages_mod.Stages = .{};

    var it = entries.iterator();
    while (it.next()) |e| {
        const name = e.key_ptr.*;
        const entry = e.value_ptr.*;
        if (!unitEql(unitOf(entry), unit)) continue;
        const loc = src.tensors.get(name) orelse continue;
        const form = formOf(entry.role, name, loc, opts.vision_codec);
        switch (form) {
            .routed, .engram_table => {},
            .stored => {
                const raw = try src.readAllAlloc(a, name);
                defer a.free(raw);
                try builder.add(name, loc.dtype, loc.shape, raw);
                summary.stored += 1;
            },
            .vision_fast8 => {
                if (loc.shape.len != 2 or !std.mem.eql(u8, loc.dtype, "BF16")) return error.Hy4VisionLayout;
                const raw = try src.readAllAlloc(a, name);
                defer a.free(raw);
                var enc = try hy4_vision_fast8.encodeBf16RowMajor(a, raw, loc.shape[0], loc.shape[1]);
                defer enc.deinit(a);
                try builder.add(name, "I8", &.{ enc.rows, enc.padded_cols }, std.mem.sliceAsBytes(enc.codes));
                const sk = try hy4_vision_fast8.scaleKey(a, name);
                defer a.free(sk);
                try builder.add(sk, "F16", &.{ enc.groups(), enc.rows }, std.mem.sliceAsBytes(enc.scales));
                summary.vision_fast8_banks += 1;
            },
            .router => {
                const raw = try src.readAllAlloc(a, name);
                defer a.free(raw);
                if (perm) |p| {
                    if (loc.shape.len < 1) return error.InvalidGeometry;
                    const reordered = try drv.permuteRows(a, raw, loc.shape[0], p);
                    defer a.free(reordered);
                    try builder.add(name, loc.dtype, loc.shape, reordered);
                } else {
                    try builder.add(name, loc.dtype, loc.shape, raw);
                }
                summary.stored += 1;
            },
            .trunk_bank => {
                if (loc.shape.len != 2) return error.InvalidGeometry;
                const base = name[0 .. name.len - ".weight".len];
                const out_dim = loc.shape[0];
                const in_dim = loc.shape[1];
                if (out_dim == 0 or in_dim == 0 or out_dim % 16 != 0 or in_dim % 16 != 0) return error.InvalidGeometry;
                const rate = bankRate(name, opts);
                const weight_elems = std.math.mul(usize, in_dim, out_dim) catch return error.InvalidGeometry;
                const w = try a.alloc(f32, weight_elems);
                defer a.free(w);
                try src.readLinearPublic(a, base, out_dim, in_dim, w);
                var h_gram: ?[]const f32 = null;
                if (opts.codes == .capture) {
                    if (tapKindOf(base)) |tk| {
                        if (sums) |sm| {
                            var kb: [128]u8 = undefined;
                            const key = if (tk.layer) |kl| try std.fmt.bufPrint(&kb, "layers.{d}.{s}", .{ kl, tk.name }) else tk.name;
                            const gram_elems = std.math.mul(usize, in_dim, in_dim) catch return error.InvalidGeometry;
                            if (try sm.get(key, gram_elems)) |g| {
                                if (g.rows >= opts.min_rows) h_gram = g.gram else summary.short_banks += 1;
                            } else summary.untapped_banks += 1;
                        } else summary.untapped_banks += 1;
                    } else summary.untapped_banks += 1;
                }
                var d = try drv.quantizeDensePrec(a, pool, w, h_gram, in_dim, out_dim, rate, opts.pin_pass, base, &stages, opts.factor_precision);
                defer d.deinit(a);
                var nb: [224]u8 = undefined;
                try builder.add(try std.fmt.bufPrint(&nb, "{s}.trellis", .{base}), "U16", &.{ in_dim / 16, out_dim / 16, rate.n }, std.mem.sliceAsBytes(d.trellis));
                try builder.add(try std.fmt.bufPrint(&nb, "{s}.suh", .{base}), "F16", &.{in_dim}, std.mem.sliceAsBytes(d.suh));
                try builder.add(try std.fmt.bufPrint(&nb, "{s}.svh", .{base}), "F16", &.{out_dim}, std.mem.sliceAsBytes(d.svh));
                summary.trunk_banks += 1;
            },
        }
    }

    var k_buf: [16]u8 = undefined;
    const shard_bytes = builder.size();
    try builder.flush(io, out, file, &.{
        .{ "format", "stq" },
        .{ "codebook", "spec1" },
        .{ "codebook_table", "spec1-w15" },
        .{ "k", unitRate(unit, opts).kText(&k_buf) },
        .{ "pack_revision", revision },
        .{ "synthetic", "false" },
        .{ "hessian", opts.codes.hessian() },
        .{ "encoder", opts.version },
    });
    summary.bytes_written += shard_bytes;
}

/// Converts a `tencent/Hy4.1-flash` checkpoint into a pair-major STQ pack with FAST8 ViT
/// (default; `--vision-codec bf16` opts out), `sym_i8_row` Engram shards (default; `--engram-codec bf16` clones),
/// and DFly2.1 `model-dfly.safetensors`.
pub fn run(a: std.mem.Allocator, io: std.Io, opts: Options, sink: ?Sink) !Summary {
    if (comptime !has_hy4) return error.ArchitectureNotConvertible;
    return runImpl(a, io, opts, sink);
}

fn layerClasses(a: std.mem.Allocator, layer: u32, experts: u32, opts: *const Options) !struct {
    owned: ?[]convert.Class,
    classes: []const convert.Class,

    fn deinit(self: @This(), alloc: std.mem.Allocator) void {
        if (self.owned) |oc| drv.freeClasses(alloc, oc);
    }
} {
    const owned: ?[]convert.Class = if (opts.plan) |p|
        if (p.classes(layer) != null) null else try drv.uniformClasses(a, experts, opts.rate)
    else if (opts.use_default_3group)
        try default3GroupClasses(a, experts)
    else
        try drv.uniformClasses(a, experts, opts.rate);
    return .{
        .owned = owned,
        .classes = owned orelse opts.plan.?.classes(layer).?,
    };
}

fn widestOfClasses(cur: format.Rate, classes: []const convert.Class) format.Rate {
    var widest = cur;
    for (classes) |c| widest.n = @max(widest.n, @max(c.gate_up.n, c.down.n));
    return widest;
}

fn widestMoeRate(widest: format.Rate, fallback: format.Rate) format.Rate {
    return if (widest.n == 0) fallback else widest;
}

fn runImpl(a: std.mem.Allocator, io: std.Io, opts: Options, sink: ?Sink) !Summary {
    const prev_i8 = pair_search.getI8Aware();
    if (opts.pair1_i8_aware) |m| pair_search.setI8Aware(m);
    defer pair_search.setI8Aware(prev_i8);

    if (opts.plan == null and opts.use_default_3group) {
        for (fisher_3group_rates) |r| {
            if (!encode.pairSearchable(opts.expert_dec, r)) return error.RateUnsupported;
        }
    } else if (!encode.searchable(opts.expert_dec, opts.rate)) {
        return error.RateUnsupported;
    }
    if (!encode.searchable(trunk_dec, opts.trunk_rate) or
        !encode.searchable(trunk_dec, opts.drafterRate()) or
        !encode.searchable(trunk_dec, opts.drafter_out_proj_rate))
    {
        return error.RateUnsupported;
    }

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

    for (cfg.dense_layers..cfg.layers) |l| {
        const g = try expertGeometry(&src, @intCast(l));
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

    if (opts.codes == .capture) try checkCapture(a, io, &src, opts.capture_dir, layers, opts.only_layers == null);
    const cap_digest = if (opts.codes == .capture or opts.fisher_dir != null)
        try captureDigest(a, io, &opts, cfg.dense_layers, cfg.layers)
    else
        null;
    const revision = try revisionId(&summary.pack_revision, &opts, conf.raw, index_raw, if (cap_digest) |*digest| digest else "");
    summary.pack_revision_len = revision.len;

    const pool = try pool_mod.Pool.init(a, @max(1, @min(pool_mod.cpuCount(), 16) -| 1));
    defer pool.deinit();

    var widest = format.Rate{ .n = 0 };
    const perms = try a.alloc(?[]u32, layers.len);
    defer a.free(perms);
    @memset(perms, null);
    defer for (perms) |p| if (p) |x| a.free(x);

    for (layers, perms) |layer, *perm_slot| {
        if (layer < cfg.dense_layers) continue;
        const resolved = try layerClasses(a, layer, cfg.experts, &opts);
        defer resolved.deinit(a);
        const classes = resolved.classes;
        widest = widestOfClasses(widest, classes);
        perm_slot.* = try rate_plan.permutation(a, classes);
        drv.say(sink, "hy4.1 experts layer {d}/{d} ({d} groups)", .{ layer + 1, cfg.layers, classes.len });
        try convertExpertsLayer(a, io, out, &src, &cfg, layer, classes, &opts, revision, &summary);
    }
    widest = widestMoeRate(widest, opts.rate);

    var nb: [std.fs.max_path_bytes]u8 = undefined;
    for (layers, perms) |layer, perm| {
        const file = try layerTrunkFile(&nb, layer);
        drv.say(sink, "hy4.1 trunk layer {d}/{d}", .{ layer + 1, cfg.layers });
        try writeUnitShard(a, io, out, pool, &src, &entries, .{ .layer = layer }, file, perm, &opts, revision, &summary);
    }
    if (opts.only_layers != null) return summary;

    if (has_dfly) {
        drv.say(sink, "hy4.1 DFly2.1 drafter ({s})", .{dfly_file});
        try writeUnitShard(a, io, out, pool, &src, &entries, .dfly, dfly_file, null, &opts, revision, &summary);
    }
    drv.say(sink, "hy4.1 globals ({s})", .{globals_file});
    try writeUnitShard(a, io, out, pool, &src, &entries, .globals, globals_file, null, &opts, revision, &summary);

    var extra = std.ArrayList(pack.IndexEntry).empty;
    defer {
        for (extra.items) |e| {
            a.free(e.tensor);
            a.free(e.file);
        }
        extra.deinit(a);
    }
    var clones = std.ArrayList([]u8).empty;
    defer {
        for (clones.items) |c| a.free(c);
        clones.deinit(a);
    }
    const extra_bytes = switch (opts.engram_codec) {
        .sym_i8 => try transcodeEngramSymI8(a, io, out, &src, &entries, &opts, sink, &extra, &summary),
        .bf16 => try cloneEngram(a, io, src_dir, out, &src, &entries, opts.resuming, &extra, &clones, &summary),
    };
    try drv.writePackIndex(a, io, out, opts.out_dir, true, extra.items, extra_bytes);
    _ = try pack.copySidecars(a, io, src_dir, out);
    const config_json = try buildConfig(a, conf.raw, widest, &opts, revision, clones.items, has_dfly);
    defer a.free(config_json);
    try shard.writeAtomicSynced(io, out, "config.json", config_json);
    return summary;
}

test "hy4_bento: vision_codec fast8 vs bf16, engram_codec sym_i8 vs bf16, revision, config stamp, and 3-group classes" {
    const t = std.testing;
    const a = t.allocator;

    const src_cfg = "{\"model_type\":\"hy_v4_flash\"}";
    const opts_default: Options = .{ .model_dir = "m", .out_dir = "o", .codes = .identity_hessian, .vision_codec = .fast8, .engram_codec = .sym_i8 };
    const opts_bf16: Options = .{ .model_dir = "m", .out_dir = "o", .codes = .identity_hessian, .vision_codec = .bf16, .engram_codec = .bf16 };
    const opts_vis_bf16_eng_i8: Options = .{ .model_dir = "m", .out_dir = "o", .codes = .identity_hessian, .vision_codec = .bf16, .engram_codec = .sym_i8 };

    var rb1: [64]u8 = undefined;
    var rb2: [64]u8 = undefined;
    var rb3: [64]u8 = undefined;
    const rev_default = try revisionId(&rb1, &opts_default, src_cfg, "", "");
    const rev_bf16 = try revisionId(&rb2, &opts_bf16, src_cfg, "", "");
    const rev_mixed = try revisionId(&rb3, &opts_vis_bf16_eng_i8, src_cfg, "", "");
    try t.expect(!std.mem.eql(u8, rev_default, rev_bf16));
    try t.expect(!std.mem.eql(u8, rev_default, rev_mixed));
    try t.expect(!std.mem.eql(u8, rev_bf16, rev_mixed));

    const cfg_default = try buildConfig(a, src_cfg, default_expert_rate, &opts_default, rev_default, &.{}, true);
    defer a.free(cfg_default);
    try t.expect(std.mem.indexOf(u8, cfg_default, "\"vision_codec\": \"fast8\"") != null);
    try t.expect(std.mem.indexOf(u8, cfg_default, "\"engram_tables\": \"sym_i8_row\"") != null);
    try t.expect(std.mem.indexOf(u8, cfg_default, "\"drafter_quant\"") != null);

    const cfg_bf16 = try buildConfig(a, src_cfg, default_expert_rate, &opts_bf16, rev_bf16, &.{}, false);
    defer a.free(cfg_bf16);
    try t.expect(std.mem.indexOf(u8, cfg_bf16, "\"vision_codec\": \"bf16\"") != null);
    try t.expect(std.mem.indexOf(u8, cfg_bf16, "\"engram_tables\": \"bf16\"") != null);
    try t.expect(std.mem.indexOf(u8, cfg_bf16, "\"drafter_quant\"") == null);

    const classes = try default3GroupClasses(a, 512);
    defer drv.freeClasses(a, classes);
    try t.expectEqual(@as(usize, 3), classes.len);
    try t.expectEqual(@as(u32, 40), classes[0].gate_up.n);
    try t.expectEqual(@as(u32, 36), classes[1].gate_up.n);
    try t.expectEqual(@as(u32, 32), classes[2].gate_up.n);
    var seen: [512]bool = @splat(false);
    var total: usize = 0;
    for (classes) |cl| {
        for (cl.ids) |id| {
            try t.expect(!seen[id]);
            seen[id] = true;
            total += 1;
        }
    }
    try t.expectEqual(@as(usize, 512), total);

    if (comptime has_hy4) {
        var bf16_dt = "BF16".*;
        var vis_sh = [_]usize{ 1152, 4304 };
        const bf16_2d: source.TensorLoc = .{ .shard_idx = 0, .dtype = &bf16_dt, .shape = &vis_sh, .start = 0, .end = 0, .data_start = 0 };
        try t.expectEqual(Form.vision_fast8, formOf(census.Role.vision, "vit.layers.0.mlp.dense_4h_to_h.weight", bf16_2d, .fast8));
        try t.expectEqual(Form.stored, formOf(census.Role.vision, "vit.layers.0.mlp.dense_4h_to_h.weight", bf16_2d, .bf16));
        try t.expectEqual(Form.stored, formOf(census.Role.vision, "vit.embeddings.patch_embedding.weight", bf16_2d, .fast8));
        try t.expectEqual(Form.stored, formOf(census.Role.vision, "vit.perceive.proj.0.weight", bf16_2d, .fast8));
        var out_sh = [_]usize{ 120832, 128 };
        const out_proj_loc: source.TensorLoc = .{ .shard_idx = 0, .dtype = &bf16_dt, .shape = &out_sh, .start = 0, .end = 0, .data_start = 0 };
        try t.expectEqual(Form.trunk_bank, formOf(census.Role.dfly2, "model.dfly_layers.logit_correction.out_proj.weight", out_proj_loc, .fast8));
        try t.expectEqual(dfly_out_proj_rate.n, bankRate("model.dfly_layers.logit_correction.out_proj.weight", &opts_default).n);
    }
}

test "hy4_bento: Hy4 distributed capture" {
    const t = std.testing;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var path: [std.fs.max_path_bytes]u8 = undefined;
    var opts: Options = .{ .model_dir = "m", .out_dir = "o", .capture_dir = path[0..try tmp.dir.realPath(io, &path)] };
    var layers: [42]u32 = undefined;
    var name: [std.fs.max_path_bytes]u8 = undefined;
    try tmp.dir.writeFile(io, .{ .sub_path = "trunk-head.safetensors", .data = "h" });
    for (&layers, 0..) |*l, i| {
        l.* = @intCast(i);
        try tmp.dir.writeFile(io, .{ .sub_path = try std.fmt.bufPrint(&name, "trunk-{d:0>2}.safetensors", .{i}), .data = "t" });
    }
    try tmp.dir.writeFile(io, .{ .sub_path = "route-41.u16", .data = "r" });
    const expectError = @import("../core/test_expect.zig").expectError;
    try expectError(error.CaptureFileMissing, captureDigest(t.allocator, io, &opts, 41, layers.len));
    var rows_buf: [std.fs.max_path_bytes]u8 = undefined;
    try expectError(error.CaptureFileMissing, captureRows(io, tmp.dir, 41, &rows_buf));
    try tmp.dir.writeFile(io, .{ .sub_path = "mlp-in-41.bf16", .data = "b" });
    try t.expect((try captureRows(io, tmp.dir, 41, &rows_buf)).bf16);
    const digest = try captureDigest(t.allocator, io, &opts, 41, layers.len);
    try tmp.dir.writeFile(io, .{ .sub_path = "mlp-in-41.f32", .data = "f" });
    try expectError(error.CaptureRowsAmbiguous, captureRows(io, tmp.dir, 41, &rows_buf));
    try expectError(error.CaptureRowsAmbiguous, captureDigest(t.allocator, io, &opts, 41, layers.len));
    try tmp.dir.deleteFile(io, "mlp-in-41.bf16");
    var buf: [64]u8 = undefined;
    try t.expect(!(try captureRows(io, tmp.dir, 41, &rows_buf)).bf16);
    const fp_digest = try captureDigest(t.allocator, io, &opts, 41, layers.len);
    try t.expect(!std.mem.eql(u8, &digest, &fp_digest));
    opts.resuming = true;
    const full = try revisionId(&buf, &opts, "", "", &fp_digest);
    opts.resuming = false;
    for (0..3) |i| {
        opts.only_layers = layers[i * 14 ..][0..14];
        var other: [64]u8 = undefined;
        try t.expectEqualStrings(full, try revisionId(&other, &opts, "", "", &try captureDigest(t.allocator, io, &opts, 41, layers.len)));
    }
    var changed: [64]u8 = undefined;
    opts.factor_precision = .f32;
    try t.expect(!std.mem.eql(u8, full, try revisionId(&changed, &opts, "", "", &fp_digest)));
    try tmp.dir.writeFile(io, .{ .sub_path = "trunk-00.safetensors", .data = "x" });
    const updated = try captureDigest(t.allocator, io, &opts, 41, layers.len);
    try t.expect(!std.mem.eql(u8, &fp_digest, &updated));
}

test "hy4_bento: Hy4 distributed capture requires an exact Engram revision" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const header =
        \\{"__metadata__":{"engram_format":"sym_i8_row","pack_revision":"abc"},"table":{"dtype":"U8","shape":[1,3],"data_offsets":[0,3]}}
    ;
    var bytes: [8 + header.len + 3]u8 = @splat(0);
    std.mem.writeInt(u64, bytes[0..8], header.len, .little);
    @memcpy(bytes[8..][0..header.len], header);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "table", .data = &bytes });
    try t.expect(try checkEngramI8Reusable(t.allocator, t.io, tmp.dir, "table", "table", 1, 3, "abc"));
    try @import("../core/test_expect.zig").expectError(error.ResumeRevisionMismatch, checkEngramI8Reusable(t.allocator, t.io, tmp.dir, "table", "table", 1, 3, "ab"));
    bytes[8 + header.len - 4] = '2';
    try tmp.dir.writeFile(t.io, .{ .sub_path = "table", .data = &bytes });
    try t.expect(!try checkEngramI8Reusable(t.allocator, t.io, tmp.dir, "table", "table", 1, 3, "abc"));
}

test "hy4_bento: revision binds Hessian and codec overrides" {
    const t = std.testing;
    const env = struct {
        extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
        extern "c" fn unsetenv(name: [*:0]const u8) c_int;
    };
    const opts: Options = .{ .model_dir = "m", .out_dir = "o" };
    for ([_][*:0]const u8{ "SUSHI_ENCODER_CPU_HESSIAN", "SUSHI_ENCODER_HESSIAN_MAX_ROWS", "SUSHI_BENTO_SVH_REFIT", "SUSHI_BENTO_GSCALE_V2", "SUSHI_ENCODER_PAIR1_FP16", "SUSHI_ENCODER_SPEC1_SCALE_FAST" }) |name| {
        const saved = if (std.c.getenv(name)) |v| try t.allocator.dupeSentinel(u8, std.mem.span(v), 0) else null;
        defer if (saved) |v| {
            _ = env.setenv(name, v, 1);
            t.allocator.free(v);
        } else {
            _ = env.unsetenv(name);
        };
        var a: [64]u8 = undefined;
        var b: [64]u8 = undefined;
        try t.expect(env.setenv(name, "0", 1) == 0);
        const off = try revisionId(&a, &opts, "", "", "");
        try t.expect(env.setenv(name, "1", 1) == 0);
        try t.expect(!std.mem.eql(u8, off, try revisionId(&b, &opts, "", "", "")));
    }
}

test "hy4_bento: widest rate tracks packed MoE classes rather than unused higher opts.rate" {
    const t = std.testing;
    const a = t.allocator;

    // 3-group MoE packing with default opts.rate = K4 (n=64) must report widest = 40 (2.5 bpw), not 64.
    const opts_3group: Options = .{
        .model_dir = "m",
        .out_dir = "o",
        .rate = default_expert_rate,
        .use_default_3group = true,
    };
    try t.expectEqual(@as(u32, 64), opts_3group.rate.n);
    var widest_3g = format.Rate{ .n = 0 };
    for ([_]u32{ 0, 1, 2 }) |layer| {
        if (layer < 1) continue;
        const resolved = try layerClasses(a, layer, 512, &opts_3group);
        defer resolved.deinit(a);
        widest_3g = widestOfClasses(widest_3g, resolved.classes);
    }
    widest_3g = widestMoeRate(widest_3g, opts_3group.rate);
    try t.expectEqual(@as(u32, 40), widest_3g.n);

    var rev_buf: [64]u8 = undefined;
    const rev = try revisionId(&rev_buf, &opts_3group, "{\"model_type\":\"hy_v4_flash\"}", "", "");
    const cfg_json = try buildConfig(a, "{\"model_type\":\"hy_v4_flash\"}", widest_3g, &opts_3group, rev, &.{}, false);
    defer a.free(cfg_json);
    try t.expect(std.mem.indexOf(u8, cfg_json, "\"k\": 2.5") != null);

    // Dense-only config (no MoE layers visited) falls back to opts.rate.
    var widest_dense = format.Rate{ .n = 0 };
    widest_dense = widestMoeRate(widest_dense, opts_3group.rate);
    try t.expectEqual(opts_3group.rate.n, widest_dense.n);

    // Mixed gate_up / down rates track the true max across both projections.
    const custom_classes = [_]convert.Class{
        .{ .ids = &.{}, .gate_up = .{ .n = 28 }, .down = .{ .n = 36 } },
        .{ .ids = &.{}, .gate_up = .{ .n = 32 }, .down = .{ .n = 24 } },
    };
    const widest_custom = widestMoeRate(widestOfClasses(.{ .n = 0 }, &custom_classes), default_expert_rate);
    try t.expectEqual(@as(u32, 36), widest_custom.n);

    // Explicit --rate-plan covering all MoE layers with rates below opts.rate (64) reports the plan's
    // MoE max (40), ignoring any higher rate on dense layer 0; an unplanned MoE layer falls back to opts.rate.
    const plan_text =
        \\{"format":"exls-rate-plan-1","experts":2,"layers":{
        \\  "0":{"gate_up":[4,4],"down":[4,4]},
        \\  "1":{"gate_up":[2.5,2.0],"down":[2.25,2.0]},
        \\  "2":{"gate_up":[2.25,2.0],"down":[2.0,2.0]}
        \\}}
    ;
    var full_plan = try rate_plan.parse(a, plan_text, 2, 3);
    defer full_plan.deinit();
    const opts_plan: Options = .{
        .model_dir = "m",
        .out_dir = "o",
        .rate = default_expert_rate,
        .plan = &full_plan,
    };
    var widest_plan = format.Rate{ .n = 0 };
    for ([_]u32{ 0, 1, 2 }) |layer| {
        if (layer < 1) continue; // dense layer 0 skipped
        const resolved = try layerClasses(a, layer, 2, &opts_plan);
        defer resolved.deinit(a);
        widest_plan = widestOfClasses(widest_plan, resolved.classes);
    }
    widest_plan = widestMoeRate(widest_plan, opts_plan.rate);
    try t.expectEqual(@as(u32, 40), widest_plan.n);

    const partial_plan_text =
        \\{"format":"exls-rate-plan-1","experts":2,"layers":{
        \\  "1":{"gate_up":[2.5,2.0],"down":[2.25,2.0]}
        \\}}
    ;
    var partial_plan = try rate_plan.parse(a, partial_plan_text, 2, 3);
    defer partial_plan.deinit();
    const opts_partial: Options = .{
        .model_dir = "m",
        .out_dir = "o",
        .rate = .{ .n = 48 },
        .plan = &partial_plan,
    };
    var widest_partial = format.Rate{ .n = 0 };
    for ([_]u32{ 0, 1, 2 }) |layer| {
        if (layer < 1) continue;
        const resolved = try layerClasses(a, layer, 2, &opts_partial);
        defer resolved.deinit(a);
        widest_partial = widestOfClasses(widest_partial, resolved.classes);
    }
    widest_partial = widestMoeRate(widest_partial, opts_partial.rate);
    try t.expectEqual(@as(u32, 48), widest_partial.n);
}

test "hy4_bento: writeUnitShard records written payload bytes before flush clears builder and resumes cleanly" {
    if (comptime !has_hy4) return;
    const t = std.testing;
    const a = t.allocator;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();

    // Build a minimal source directory containing one stored globals tensor (`model.norm.weight`).
    try tmp.dir.createDir(io, "src", .default_dir);
    try tmp.dir.createDir(io, "out", .default_dir);
    var src_dir = try tmp.dir.openDir(io, "src", .{ .iterate = true });
    defer src_dir.close(io);
    var out_dir = try tmp.dir.openDir(io, "out", .{ .iterate = true });
    defer out_dir.close(io);

    var sb = pack.ShardBuilder.init(a);
    defer sb.deinit();
    const norm_payload: [64]u8 = @splat(0x80); // 32 BF16 values
    try sb.add("model.norm.weight", "BF16", &.{32}, &norm_payload);
    try sb.flush(io, src_dir, "model.safetensors", &.{});

    var src = try source.SafetensorsSource.open(a, io, src_dir);
    defer src.deinit();
    var entries = std.StringHashMap(census.Entry).init(a);
    defer entries.deinit();
    try entries.put("model.norm.weight", .{ .role = .final_norm, .layer = null });

    const pool = try pool_mod.Pool.init(a, 1);
    defer pool.deinit();

    var opts: Options = .{ .model_dir = "src", .out_dir = "out", .codes = .identity_hessian };
    var summary: Summary = .{};
    try writeUnitShard(a, io, out_dir, pool, &src, &entries, .globals, globals_file, null, &opts, "rev-test", &summary);
    try t.expectEqual(@as(usize, 1), summary.stored);
    try t.expectEqual(@as(u64, norm_payload.len), summary.bytes_written);
    try t.expectEqual(@as(usize, 0), summary.units_resumed);

    // Resuming with matching revision reuses the shard without rewriting bytes.
    opts.resuming = true;
    var resumed: Summary = .{};
    try writeUnitShard(a, io, out_dir, pool, &src, &entries, .globals, globals_file, null, &opts, "rev-test", &resumed);
    try t.expectEqual(@as(usize, 1), resumed.units_resumed);
    try t.expectEqual(@as(u64, 0), resumed.bytes_written);
}

test "hy4_bento: run rejects spec1 and pair1-w18 with use_default_3group before opening model_dir" {
    if (comptime !has_hy4) return;
    const t = std.testing;
    const expectError = @import("../core/test_expect.zig").expectError;
    const opts_spec1: Options = .{
        .model_dir = "/nonexistent-hy4-model-dir-for-rate-check",
        .out_dir = "/nonexistent-hy4-out-dir-for-rate-check",
        .rate = default_expert_rate,
        .expert_dec = trunk_dec, // SPEC1 is not valid for PAIR1-only 3-group rates 40/36/32
        .use_default_3group = true,
        .codes = .identity_hessian,
    };
    try expectError(error.RateUnsupported, run(t.allocator, t.io, opts_spec1, null));

    const opts_pair1_w18: Options = .{
        .model_dir = "/nonexistent-hy4-model-dir-for-rate-check",
        .out_dir = "/nonexistent-hy4-out-dir-for-rate-check",
        .rate = default_expert_rate, // K4 (n=64) is valid for w18, but 3-group rates 40/36/32 are < 44
        .expert_dec = .{ .codebook = .pair1, .window = .w18, .table = codebook_tables.indexOf("pair1-w16-v1") },
        .use_default_3group = true,
        .codes = .identity_hessian,
    };
    try expectError(error.RateUnsupported, run(t.allocator, t.io, opts_pair1_w18, null));
}

test "hy4_bento: checkCapture and writeUnitShard reject invalid tensor shapes and overflows without panicking" {
    if (comptime !has_hy4) return;
    const t = std.testing;
    const a = t.allocator;
    const io = t.io;
    const expectError = @import("../core/test_expect.zig").expectError;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();

    try tmp.dir.createDir(io, "cap", .default_dir);
    try tmp.dir.createDir(io, "src", .default_dir);
    try tmp.dir.createDir(io, "out", .default_dir);
    var cap_dir = try tmp.dir.openDir(io, "cap", .{ .iterate = true });
    defer cap_dir.close(io);
    var src_dir = try tmp.dir.openDir(io, "src", .{ .iterate = true });
    defer src_dir.close(io);
    var out_dir = try tmp.dir.openDir(io, "out", .{ .iterate = true });
    defer out_dir.close(io);

    var cap_path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const cap_path = cap_path_buf[0..try cap_dir.realPath(io, &cap_path_buf)];

    // Minimal valid trunk-head.safetensors and trunk-00.safetensors capture files.
    {
        var sb = pack.ShardBuilder.init(a);
        defer sb.deinit();
        const f32_zero: [4]u8 = @splat(0);
        try sb.add("head_in", "F32", &.{ 1, 1 }, &f32_zero);
        try sb.flush(io, cap_dir, "trunk-head.safetensors", &.{});
    }
    {
        var sb = pack.ShardBuilder.init(a);
        defer sb.deinit();
        const f32_zero: [4]u8 = @splat(0);
        try sb.add("layers.0.attn_in", "F32", &.{ 1, 1 }, &f32_zero);
        try sb.flush(io, cap_dir, "trunk-00.safetensors", &.{});
    }

    // Build a synthetic source with a 1D lm_head.weight.
    {
        var sb = pack.ShardBuilder.init(a);
        defer sb.deinit();
        const payload: [8]u8 = @splat(0);
        try sb.add("lm_head.weight", "BF16", &.{4}, &payload);
        try sb.add("model.layers.1.mlp.gate.weight", "BF16", &.{}, &.{});
        try sb.flush(io, src_dir, "model.safetensors", &.{});
    }

    var src = try source.SafetensorsSource.open(a, io, src_dir);
    defer src.deinit();

    // 1. 1D lm_head.weight returns InvalidGeometry instead of OOB shape[1] panic.
    try expectError(error.InvalidGeometry, checkCapture(a, io, &src, cap_path, &.{}, true));

    // 2. Overflowing lm_head.weight shape[1] * shape[1] returns InvalidGeometry.
    var ov_shape = [_]usize{ 128, (@as(usize, 1) << 33) };
    const lm_loc = src.tensors.getPtr("lm_head.weight").?;
    const orig_shape = lm_loc.shape;
    lm_loc.shape = &ov_shape;
    defer lm_loc.shape = orig_shape;
    try expectError(error.InvalidGeometry, checkCapture(a, io, &src, cap_path, &.{}, true));

    // 3. Overflowing layer linear in_dim * in_dim returns InvalidGeometry.
    var q_loc = lm_loc.*;
    q_loc.shape = &ov_shape;
    const q_name = "model.layers.0.self_attn.q_a_proj.weight";
    try src.tensors.put(q_name, q_loc);
    defer _ = src.tensors.remove(q_name);
    try expectError(error.InvalidGeometry, checkCapture(a, io, &src, cap_path, &.{0}, false));

    // 4. 0D router tensor with permutation returns InvalidGeometry instead of OOB shape[0] panic.
    var entries = std.StringHashMap(census.Entry).init(a);
    defer entries.deinit();
    try entries.put("model.layers.1.mlp.gate.weight", .{ .role = .router, .layer = 1 });
    const pool = try pool_mod.Pool.init(a, 1);
    defer pool.deinit();
    const opts: Options = .{ .model_dir = "src", .out_dir = "out", .codes = .identity_hessian };
    var summary: Summary = .{};
    const perm = [_]u32{0};
    try expectError(error.InvalidGeometry, writeUnitShard(a, io, out_dir, pool, &src, &entries, .{ .layer = 1 }, "layer-01.safetensors", &perm, &opts, "rev", &summary));

    // 5. tapKindOf rejects signed "+0" layer index.
    try t.expect(tapKindOf("model.layers.+0.self_attn.q_a_proj") == null);
    try t.expect(tapKindOf("model.layers.0.self_attn.q_a_proj") != null);
}
