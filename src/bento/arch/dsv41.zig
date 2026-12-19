//! DeepSeek-V4.1 (`deepseek_v41`) conversion from a stored calibration capture (`sushi kld capture --layer-major`'s
//! `calib/`): no forward runs for the backbone. Each layer's routed experts take their gate/up Hessians from the
//! routed rows of `mlp-in-LL` (`route-LL`), their down Hessians from the source expert's clamped SwiGLU over the same
//! rows, then the LDLQ and the PAIR1 search at the planned rates, written as rate groups with the router in group
//! order. The trunk linears take their Hessians from the stored X^T X sums (`trunk-LL`) and round to SPEC1 K4, the
//! head to K6, the embedding to affine 4 or 8 bits. The DSpark stages are calibrated in process: their forward runs over
//! the stored main rows (`dspark-in-LL`), and their experts round to PAIR1 K2, their trunk to the trunk's rate.
const std = @import("std");
const io_util = @import("mlx_host").io_util;
const host = @import("mlx_host");
const api = @import("sushi_exl3");
const format = api.format;
const codebook_tables = api.codebook_tables;
const cooler_ops = @import("../pipeline/cooler_ops.zig");
const metal_ctx = @import("../core/metal_ctx.zig");
const metal_ops = @import("../codecs/metal_ops.zig");
const source = @import("../core/source.zig");
const affine = @import("../codecs/affine.zig");
const convert = @import("../pipeline/convert.zig");
const fisher = @import("../core/fisher.zig");
const metal_search = @import("../codecs/metal_search.zig");
const quantize = @import("../codecs/quantize.zig");
const hessians = @import("../pipeline/hessians.zig");
const pack = @import("../core/pack.zig");
const shard_mod = @import("../core/shard.zig");
const st = @import("../core/safetensors.zig");
const rate_plan = @import("../pipeline/rate_plan.zig");
const stages_mod = @import("../core/stages.zig");
const encode = @import("../codecs/encode.zig");
const gpu_factor = @import("../codecs/gpu_factor.zig");
const pool_mod = @import("../core/pool.zig");
const drv = @import("../pipeline/stq_driver.zig");
const pair_search = @import("../codecs/pair_search.zig");
const expectError = @import("../core/test_expect.zig").expectError;

const dsv = host.dsv41_model;
const dsv_cfg = host.dsv41_config;
const A = cooler_ops.Arr;

/// The recipe every DeepSeek-V4.1 STQ pack of this converter follows, unless `Options` says another rate.
pub const default_trunk_rate = format.Rate{ .n = 64 };
pub const head_rate = format.Rate{ .n = 96 };
pub const default_stage_rate = format.Rate{ .n = 32 };
pub const default_embed_bits: u32 = 4;
pub const embed_group: u32 = 64;
pub const trunk_dec = drv.trunk_dec;
pub const expert_dec = drv.default_expert_dec;

pub const Options = struct {
    expert_window: format.Window = .w16,

    model_dir: []const u8,
    out_dir: []const u8,
    /// The capture's `calib/` directory.
    capture_dir: []const u8,
    /// The routed experts' rate where the plan names none.
    rate: format.Rate,
    plan: ?*const rate_plan.Plan = null,
    fisher_dir: ?[]const u8 = null,
    fisher_config: fisher.ScaleConfig = .{},
    fisher_swiglu: bool = false,
    embed_bits: u32 = default_embed_bits,
    pin_pass: u32 = encode.default_pin_pass,
    factor_precision: gpu_factor.Precision = .f64,
    pair1_i8_aware: ?pair_search.Pair1I8Aware = null,
    batch: usize = 16,
    min_rows: u64 = 64,
    resuming: bool = false,
    /// Double-buffer trunk CPU prep alongside expert quantization and write shards asynchronously.
    double_buffer: bool = true,
    version: []const u8,
    /// Only these backbone layers and nothing else (a timing run); the pack is left without `config.json`.
    only_layers: ?[]const u32 = null,
    /// Every `anchor_stride`-th position of a window drafts a DSpark block in the stages' calibration.
    anchor_stride: usize = 8,
    /// Anchors per DSpark calibration forward.
    anchor_batch: usize = 128,
    /// The rate of every block's trunk banks; the head stays `head_rate`.
    trunk_rate: format.Rate = default_trunk_rate,
    /// The DSpark stages' trunk banks' rate; null: `trunk_rate`.
    drafter_rate: ?format.Rate = null,
    /// The DSpark stages' routed experts' rate (PAIR1).
    drafter_experts_rate: format.Rate = default_stage_rate,

    fn drafterTrunkRate(self: *const Options) format.Rate {
        return self.drafter_rate orelse self.trunk_rate;
    }

    fn expertDecode(self: *const Options) format.Decode {
        var dec = expert_dec;
        dec.window = self.expert_window;
        return dec;
    }
};

pub const Summary = struct {
    layers_written: usize = 0,
    layers_reused: usize = 0,
    stages_written: usize = 0,
    gate_up_identity: usize = 0,
    down_identity: usize = 0,
    trunk_identity: usize = 0,
};

pub const Sink = drv.Sink;
const say = drv.say;

const progress_name = "convert-progress.json";

/// The trunk linears of a block, each with the stored input it reads (the capture's sum names).
const Linear = struct { tail: []const u8, gram: []const u8 };
const block_linears = [_]Linear{
    .{ .tail = "attn.wq_a", .gram = "attn_in" },
    .{ .tail = "attn.wkv", .gram = "attn_in" },
    .{ .tail = "attn.compressor.wkv", .gram = "attn_in" },
    .{ .tail = "attn.compressor.wgate", .gram = "attn_in" },
    .{ .tail = "attn.indexer.weights_proj", .gram = "attn_in" },
    .{ .tail = "attn.wq_b", .gram = "q_lora" },
    .{ .tail = "attn.indexer.wq_b", .gram = "q_lora" },
    .{ .tail = "attn.indexer.wk", .gram = "index_latent" },
    .{ .tail = "attn.wo_b", .gram = "wo_b_in" },
    .{ .tail = "ffn.shared_experts.w1", .gram = "ffn_in" },
    .{ .tail = "ffn.shared_experts.w3", .gram = "ffn_in" },
    .{ .tail = "ffn.shared_experts.w2", .gram = "shared_act" },
    .{ .tail = "engram.wkv", .gram = "engram_in" },
    .{ .tail = "main_proj", .gram = "main_in" },
};

// ── files ────────────────────────────────────────────────────────────────────────────────────────────

const layerExpertsFile = drv.layerExpertsFile;
const layerTrunkFile = drv.layerTrunkFile;

fn stageExpertsFile(buf: []u8, stage: u32) ![]const u8 {
    return std.fmt.bufPrint(buf, "model-mtp-{d}.safetensors", .{stage});
}

fn stageTrunkFile(buf: []u8, stage: u32) ![]const u8 {
    return std.fmt.bufPrint(buf, "model-mtp-trunk-{d}.safetensors", .{stage});
}

const globals_file = drv.globals_file;
const exists = drv.exists;
pub const fileMatrix = drv.fileMatrix;
pub const fileSize = drv.fileSize;
const readWhole = drv.readWhole;
pub const hashCaptureFile = drv.hashCaptureFile;
pub const readRoutes = drv.readRoutes;
pub const Sums = drv.Sums;
pub const Dense = drv.Dense;
pub const quantizeDense = drv.quantizeDense;
const quantizeDensePrec = drv.quantizeDensePrec;

/// A trunk shard under construction: the converted linears and every tensor kept as stored.
const TrunkWriter = struct {
    a: std.mem.Allocator,
    src: *const source.SafetensorsSource,
    pool: *pool_mod.Pool,
    opts: *const Options,
    builder: pack.ShardBuilder,
    /// Source tensors already written (converted or rewritten); the rest of the unit's prefix is copied.
    done: std.StringHashMap(void),
    stages: stages_mod.Stages = .{},
    identity: usize = 0,
    min_rows: u64,
    /// The rate of this shard's trunk banks.
    rate: format.Rate,

    fn init(a: std.mem.Allocator, src: *const source.SafetensorsSource, pool: *pool_mod.Pool, opts: *const Options, rate: format.Rate) TrunkWriter {
        return .{ .a = a, .src = src, .pool = pool, .opts = opts, .builder = pack.ShardBuilder.init(a), .done = std.StringHashMap(void).init(a), .min_rows = opts.min_rows, .rate = rate };
    }

    fn deinit(self: *TrunkWriter) void {
        var it = self.done.keyIterator();
        while (it.next()) |k| self.a.free(k.*);
        self.done.deinit();
        self.builder.deinit();
    }

    fn mark(self: *TrunkWriter, name: []const u8) !void {
        if (self.done.contains(name)) return;
        const key = try self.a.dupe(u8, name);
        errdefer self.a.free(key);
        try self.done.put(key, {});
    }

    fn markBase(self: *TrunkWriter, base: []const u8) !void {
        var buf: [192]u8 = undefined;
        try self.mark(try std.fmt.bufPrint(&buf, "{s}.weight", .{base}));
        try self.mark(try std.fmt.bufPrint(&buf, "{s}.scale", .{base}));
    }

    fn gramFor(self: *TrunkWriter, sums: ?*const Sums, key: []const u8, expected_floats: usize) error{CaptureSumShape}!?[]const f32 {
        const sm = sums orelse return null;
        const g = (try sm.get(key, expected_floats)) orelse return null;
        if (g.rows < self.min_rows) return null;
        return g.gram;
    }

    fn addBank(self: *TrunkWriter, base: []const u8, d: Dense, shape_lead: []const usize, in: usize, out: usize, rate: format.Rate) !void {
        var buf: [192]u8 = undefined;
        var shape: [5]usize = undefined;
        @memcpy(shape[0..shape_lead.len], shape_lead);
        const k = shape_lead.len;
        shape[k] = in / 16;
        shape[k + 1] = out / 16;
        shape[k + 2] = rate.n;
        try self.builder.add(try std.fmt.bufPrint(&buf, "{s}.trellis", .{base}), "U16", shape[0 .. k + 3], std.mem.sliceAsBytes(d.trellis));
        shape[k] = in;
        try self.builder.add(try std.fmt.bufPrint(&buf, "{s}.suh", .{base}), "F16", shape[0 .. k + 1], std.mem.sliceAsBytes(d.suh));
        shape[k] = out;
        try self.builder.add(try std.fmt.bufPrint(&buf, "{s}.svh", .{base}), "F16", shape[0 .. k + 1], std.mem.sliceAsBytes(d.svh));
    }

    /// `base` as a trellis bank when both sides are on the 128 grid; off the grid it stays as stored.
    fn linear(self: *TrunkWriter, base: []const u8, sums: ?*const Sums, gram_key: []const u8) !bool {
        var buf: [192]u8 = undefined;
        const loc = self.src.tensors.get(try std.fmt.bufPrint(&buf, "{s}.weight", .{base})) orelse return false;
        if (loc.shape.len != 2) return false;
        const out = loc.shape[0];
        const in = loc.shape[1];
        if (out % 128 != 0 or in % 128 != 0) return false;
        const w = try self.a.alloc(f32, in * out);
        defer self.a.free(w);
        try self.src.readLinearPublic(self.a, base, out, in, w);
        const h = try self.gramFor(sums, gram_key, in * in);
        if (h == null) self.identity += 1;
        var d = try quantizeDensePrec(self.a, self.pool, w, h, in, out, self.rate, self.opts.pin_pass, base, &self.stages, self.opts.factor_precision);
        defer d.deinit(self.a);
        try self.addBank(base, d, &.{}, in, out, self.rate);
        try self.markBase(base);
        return true;
    }

    /// The grouped output projection `wo_a` (`[groups * o_lora, in]`) as one bank of `groups` matrices, each with
    /// its own input sum (`wo_a_in` is `[groups, in, in]`).
    fn groupedWoA(self: *TrunkWriter, base: []const u8, sums: ?*const Sums, gram_key: []const u8, groups: usize) !void {
        var buf: [192]u8 = undefined;
        const loc = self.src.tensors.get(try std.fmt.bufPrint(&buf, "{s}.weight", .{base})) orelse return error.SourceTensorMissing;
        const rows = loc.shape[0];
        const in = loc.shape[1];
        const ol = rows / groups;
        const w = try self.a.alloc(f32, in * rows);
        defer self.a.free(w);
        try self.src.readLinearPublic(self.a, base, rows, in, w);
        const all = try self.gramFor(sums, gram_key, groups * in * in);
        if (all == null) self.identity += 1;
        const tiles = (in / 16) * (ol / 16) * self.rate.n;
        const tr = try self.a.alloc(u16, groups * tiles);
        defer self.a.free(tr);
        const suh = try self.a.alloc(u16, groups * in);
        defer self.a.free(suh);
        const svh = try self.a.alloc(u16, groups * ol);
        defer self.a.free(svh);
        const part = try self.a.alloc(f32, in * ol);
        defer self.a.free(part);
        for (0..groups) |g| {
            for (0..in) |r| @memcpy(part[r * ol ..][0..ol], w[r * rows + g * ol ..][0..ol]);
            var nb: [192]u8 = undefined;
            const name = try std.fmt.bufPrint(&nb, "{s}@{d}", .{ base, g });
            var d = try quantizeDensePrec(self.a, self.pool, part, if (all) |x| x[g * in * in ..][0 .. in * in] else null, in, ol, self.rate, self.opts.pin_pass, name, &self.stages, self.opts.factor_precision);
            defer d.deinit(self.a);
            @memcpy(tr[g * tiles ..][0..tiles], d.trellis);
            @memcpy(suh[g * in ..][0..in], d.suh);
            @memcpy(svh[g * ol ..][0..ol], d.svh);
        }
        try self.addBank(base, .{ .trellis = tr, .suh = suh, .svh = svh }, &.{groups}, in, ol, self.rate);
        try self.markBase(base);
    }

    /// The router's rows (weight, bias, bias_vl) in stored group order: row i is source row `perm[i]`.
    fn router(self: *TrunkWriter, prefix: []const u8, perm: []const u32) !void {
        for ([_][]const u8{ "weight", "bias", "bias_vl" }) |leaf| {
            var buf: [192]u8 = undefined;
            const name = try std.fmt.bufPrint(&buf, "{s}.ffn.gate.{s}", .{ prefix, leaf });
            const loc = self.src.tensors.get(name) orelse continue;
            const raw = try self.src.readAllAlloc(self.a, name);
            defer self.a.free(raw);
            const out = try drv.permuteRows(self.a, raw, loc.shape[0], perm);
            defer self.a.free(out);
            try self.builder.add(name, loc.dtype, loc.shape, out);
            try self.mark(name);
        }
    }

    /// Every source tensor under `prefix.` not yet written and not `skip`ped, as stored.
    fn rest(self: *TrunkWriter, prefix: ?[]const u8, skip: *const fn ([]const u8) bool) !void {
        var names = std.ArrayList([]const u8).empty;
        defer names.deinit(self.a);
        var it = self.src.tensors.keyIterator();
        while (it.next()) |k| {
            const name = k.*;
            if (prefix) |p| {
                if (!std.mem.startsWith(u8, name, p) or name.len <= p.len or name[p.len] != '.') continue;
            }
            if (self.done.contains(name) or skip(name)) continue;
            try names.append(self.a, name);
        }
        std.mem.sortUnstable([]const u8, names.items, {}, struct {
            fn lt(_: void, x: []const u8, y: []const u8) bool {
                return std.mem.lessThan(u8, x, y);
            }
        }.lt);
        for (names.items) |name| {
            const loc = self.src.tensors.get(name).?;
            const raw = try self.src.readAllAlloc(self.a, name);
            defer self.a.free(raw);
            try self.builder.add(name, loc.dtype, loc.shape, raw);
        }
    }

    fn flush(self: *TrunkWriter, io: std.Io, dir: std.Io.Dir, file: []const u8) !void {
        var k_buf: [16]u8 = undefined;
        try self.builder.flush(io, dir, file, &.{
            .{ "format", "stq" },
            .{ "codebook", "spec1" },
            .{ "codebook_table", "spec1-w15" },
            .{ "k", self.rate.kText(&k_buf) },
            .{ "encoder", self.opts.version },
        });
    }

    fn flushAsync(self: *TrunkWriter, aw: *convert.AsyncWriter, file: []const u8) !void {
        var k_buf: [16]u8 = undefined;
        try aw.submitTrunk(&self.builder, file, self.rate.kText(&k_buf), self.opts.version);
    }
};

const PreparedLinear = struct {
    base: []u8,
    in: usize,
    out: usize,
    /// 0 for a normal 2D linear; `o_groups` (>0) for batched `groupedWoA`.
    groups: usize,
    prepared: metal_search.Prepared,

    fn deinit(self: *PreparedLinear, a: std.mem.Allocator) void {
        a.free(self.base);
        self.prepared.deinit();
    }
};

const RawTensor = struct {
    name: []u8,
    dtype: []u8,
    shape: []usize,
    bytes: []u8,

    fn deinit(self: *RawTensor, a: std.mem.Allocator) void {
        a.free(self.name);
        a.free(self.dtype);
        a.free(self.shape);
        a.free(self.bytes);
    }
};

/// Pure-CPU prepared state of one block's trunk (all on-grid `block_linears` + batched `groupedWoA`
/// + pre-read `router`/`rest` raw tensors), computed on a background thread while `convertExperts`
/// saturates the GPU. Produces byte-for-byte identical output to serial `writeBlockTrunk`.
const PreparedTrunk = struct {
    a: std.mem.Allocator,
    linears: std.ArrayList(PreparedLinear) = .empty,
    raws: std.ArrayList(RawTensor) = .empty,
    identity: usize = 0,

    fn deinit(self: *PreparedTrunk) void {
        for (self.linears.items) |*item| item.deinit(self.a);
        self.linears.deinit(self.a);
        for (self.raws.items) |*rt| rt.deinit(self.a);
        self.raws.deinit(self.a);
    }
};

fn gramForMinRows(sums: ?*const Sums, key: []const u8, expected_floats: usize, min_rows: u64) error{CaptureSumShape}!?[]const f32 {
    const sm = sums orelse return null;
    const g = (try sm.get(key, expected_floats)) orelse return null;
    if (g.rows < min_rows) return null;
    return g.gram;
}

fn fillHessian(dst: []f32, h_in: ?[]const f32, dim: usize) !void {
    if (h_in) |given| {
        if (given.len != dst.len) return error.CaptureSumShape;
        @memcpy(dst, given);
    } else {
        @memset(dst, 0);
        for (0..dim) |i| dst[i * dim + i] = 1;
    }
}

fn prepareBlockTrunk(
    a: std.mem.Allocator,
    io: std.Io,
    src: *const source.SafetensorsSource,
    prep_pool: *pool_mod.Pool,
    min_rows: u64,
    prec: gpu_factor.Precision,
    prefix: []const u8,
    sums_path: ?[]const u8,
    sum_prefix: []const u8,
    groups: usize,
    perm: []const u32,
) !PreparedTrunk {
    var pt = PreparedTrunk{ .a = a };
    errdefer pt.deinit();

    var sums_opt: ?Sums = if (sums_path) |sp| try Sums.open(a, io, sp) else null;
    defer if (sums_opt) |*sm| sm.deinit(a);
    const sums: ?*const Sums = if (sums_opt) |*sm| sm else null;

    var done = std.StringHashMap(void).init(a);
    defer {
        var it = done.keyIterator();
        while (it.next()) |k| a.free(k.*);
        done.deinit();
    }
    const mark = struct {
        fn one(alloc: std.mem.Allocator, map: *std.StringHashMap(void), name: []const u8) !void {
            if (map.contains(name)) return;
            const k = try alloc.dupe(u8, name);
            errdefer alloc.free(k);
            try map.put(k, {});
        }
        fn basePair(alloc: std.mem.Allocator, map: *std.StringHashMap(void), base: []const u8) !void {
            var b: [192]u8 = undefined;
            try one(alloc, map, try std.fmt.bufPrint(&b, "{s}.weight", .{base}));
            try one(alloc, map, try std.fmt.bufPrint(&b, "{s}.scale", .{base}));
        }
    };

    for (block_linears) |l| {
        var bb: [192]u8 = undefined;
        var gb: [192]u8 = undefined;
        var wb: [192]u8 = undefined;
        const base = try std.fmt.bufPrint(&bb, "{s}.{s}", .{ prefix, l.tail });
        const loc = src.tensors.get(try std.fmt.bufPrint(&wb, "{s}.weight", .{base})) orelse continue;
        if (loc.shape.len != 2) continue;
        const out = loc.shape[0];
        const in = loc.shape[1];
        if (out % 128 != 0 or in % 128 != 0) continue;

        const w = try a.alloc(f32, in * out);
        defer a.free(w);
        try src.readLinearPublic(a, base, out, in, w);
        const key = try std.fmt.bufPrint(&gb, "{s}.{s}", .{ sum_prefix, l.gram });
        const h_in = try gramForMinRows(sums, key, in * in, min_rows);
        if (h_in == null) pt.identity += 1;
        const h = try a.alloc(f32, in * in);
        defer a.free(h);
        try fillHessian(h, h_in, in);
        const signs = try quantize.signs(a, drv.sign_seed, base, in + out);
        defer a.free(signs);
        const job = [_]metal_search.TensorJob{.{ .w = w, .h = h, .sign_in = signs[0..in], .sign_out = signs[in..] }};
        var prepared = try metal_search.prepareBatch(a, prep_pool, &job, in, out, .auto, prec);
        errdefer prepared.deinit();
        const base_owned = try a.dupe(u8, base);
        errdefer a.free(base_owned);
        try mark.basePair(a, &done, base);
        try pt.linears.append(a, .{ .base = base_owned, .in = in, .out = out, .groups = 0, .prepared = prepared });
    }

    // Batched `groupedWoA`: prepare all `groups` identical-shape slices in one `prepareBatch`.
    {
        var bb: [192]u8 = undefined;
        var gb: [192]u8 = undefined;
        var wb: [192]u8 = undefined;
        const base = try std.fmt.bufPrint(&bb, "{s}.attn.wo_a", .{prefix});
        const loc = src.tensors.get(try std.fmt.bufPrint(&wb, "{s}.weight", .{base})) orelse return error.SourceTensorMissing;
        if (groups == 0 or loc.shape.len != 2 or loc.shape[0] % groups != 0) return error.GeometryUnsupported;
        const rows = loc.shape[0];
        const in = loc.shape[1];
        const ol = rows / groups;
        const w = try a.alloc(f32, in * rows);
        defer a.free(w);
        try src.readLinearPublic(a, base, rows, in, w);
        const key = try std.fmt.bufPrint(&gb, "{s}.wo_a_in", .{sum_prefix});
        const all = try gramForMinRows(sums, key, groups * in * in, min_rows);
        if (all == null) pt.identity += 1;

        const parts = try a.alloc([]f32, groups);
        defer a.free(parts);
        var parts_n: usize = 0;
        defer for (parts[0..parts_n]) |p_| a.free(p_);
        const hs = try a.alloc([]f32, groups);
        defer a.free(hs);
        var hs_n: usize = 0;
        defer for (hs[0..hs_n]) |h_| a.free(h_);
        const signs_all = try a.alloc([]f32, groups);
        defer a.free(signs_all);
        var signs_n: usize = 0;
        defer for (signs_all[0..signs_n]) |sg_| a.free(sg_);
        const jobs = try a.alloc(metal_search.TensorJob, groups);
        defer a.free(jobs);

        for (0..groups) |g| {
            parts[g] = try a.alloc(f32, in * ol);
            parts_n += 1;
            for (0..in) |r| @memcpy(parts[g][r * ol ..][0..ol], w[r * rows + g * ol ..][0..ol]);
            hs[g] = try a.alloc(f32, in * in);
            hs_n += 1;
            try fillHessian(hs[g], if (all) |x| x[g * in * in ..][0 .. in * in] else null, in);
            var nb: [192]u8 = undefined;
            const name = try std.fmt.bufPrint(&nb, "{s}@{d}", .{ base, g });
            signs_all[g] = try quantize.signs(a, drv.sign_seed, name, in + ol);
            signs_n += 1;
            jobs[g] = .{ .w = parts[g], .h = hs[g], .sign_in = signs_all[g][0..in], .sign_out = signs_all[g][in..] };
        }
        var prepared = try metal_search.prepareBatch(a, prep_pool, jobs, in, ol, .auto, prec);
        errdefer prepared.deinit();
        const base_owned = try a.dupe(u8, base);
        errdefer a.free(base_owned);
        try mark.basePair(a, &done, base);
        try pt.linears.append(a, .{ .base = base_owned, .in = in, .out = ol, .groups = groups, .prepared = prepared });
    }

    // Router rows in stored group order.
    for ([_][]const u8{ "weight", "bias", "bias_vl" }) |leaf| {
        var buf: [192]u8 = undefined;
        const name = try std.fmt.bufPrint(&buf, "{s}.ffn.gate.{s}", .{ prefix, leaf });
        const loc = src.tensors.get(name) orelse continue;
        const raw = try src.readAllAlloc(a, name);
        defer a.free(raw);
        const out_bytes = try drv.permuteRows(a, raw, loc.shape[0], perm);
        errdefer a.free(out_bytes);
        const nm = try a.dupe(u8, name);
        errdefer a.free(nm);
        const dt = try a.dupe(u8, loc.dtype);
        errdefer a.free(dt);
        const sh = try a.dupe(usize, loc.shape);
        errdefer a.free(sh);
        try mark.one(a, &done, name);
        try pt.raws.append(a, .{ .name = nm, .dtype = dt, .shape = sh, .bytes = out_bytes });
    }

    // Remaining tensors under `prefix.` in sorted name order.
    var names = std.ArrayList([]const u8).empty;
    defer names.deinit(a);
    var it = src.tensors.keyIterator();
    while (it.next()) |k| {
        const name = k.*;
        if (!std.mem.startsWith(u8, name, prefix) or name.len <= prefix.len or name[prefix.len] != '.') continue;
        if (done.contains(name) or isRoutedOrEngramTable(name)) continue;
        try names.append(a, name);
    }
    std.mem.sortUnstable([]const u8, names.items, {}, struct {
        fn lt(_: void, x: []const u8, y: []const u8) bool {
            return std.mem.lessThan(u8, x, y);
        }
    }.lt);
    for (names.items) |name| {
        const loc = src.tensors.get(name).?;
        const raw = try src.readAllAlloc(a, name);
        errdefer a.free(raw);
        const nm = try a.dupe(u8, name);
        errdefer a.free(nm);
        const dt = try a.dupe(u8, loc.dtype);
        errdefer a.free(dt);
        const sh = try a.dupe(usize, loc.shape);
        errdefer a.free(sh);
        try pt.raws.append(a, .{ .name = nm, .dtype = dt, .shape = sh, .bytes = raw });
    }
    return pt;
}

const TrunkPrepThread = struct {
    a: std.mem.Allocator,
    io: std.Io,
    src: *const source.SafetensorsSource,
    prep_pool: *pool_mod.Pool,
    min_rows: u64,
    prec: gpu_factor.Precision,
    prefix: []u8,
    sums_path: []u8,
    groups: usize,
    perm: []const u32,
    thread: ?std.Thread = null,
    result: ?PreparedTrunk = null,
    err: ?anyerror = null,

    fn start(
        a: std.mem.Allocator,
        io: std.Io,
        src: *const source.SafetensorsSource,
        prep_pool: *pool_mod.Pool,
        opts: *const Options,
        prefix: []const u8,
        sums_path: []const u8,
        groups: usize,
        perm: []const u32,
    ) !*TrunkPrepThread {
        const self = try a.create(TrunkPrepThread);
        errdefer a.destroy(self);
        const px = try a.dupe(u8, prefix);
        errdefer a.free(px);
        const sp = try a.dupe(u8, sums_path);
        errdefer a.free(sp);
        self.* = .{
            .a = a,
            .io = io,
            .src = src,
            .prep_pool = prep_pool,
            .min_rows = opts.min_rows,
            .prec = opts.factor_precision,
            .prefix = px,
            .sums_path = sp,
            .groups = groups,
            .perm = perm,
        };
        self.thread = try std.Thread.spawn(.{}, TrunkPrepThread.run, .{self});
        return self;
    }

    fn run(self: *TrunkPrepThread) void {
        self.result = prepareBlockTrunk(
            self.a,
            self.io,
            self.src,
            self.prep_pool,
            self.min_rows,
            self.prec,
            self.prefix,
            self.sums_path,
            self.prefix,
            self.groups,
            self.perm,
        ) catch |e| {
            self.err = e;
            return;
        };
    }

    fn take(self: *TrunkPrepThread) !PreparedTrunk {
        if (self.thread) |th| {
            th.join();
            self.thread = null;
        }
        if (self.err) |e| return e;
        const res = self.result.?;
        self.result = null;
        return res;
    }

    fn deinit(self: *TrunkPrepThread) void {
        if (self.thread) |th| {
            th.join();
            self.thread = null;
        }
        if (self.result) |*r| {
            r.deinit();
            self.result = null;
        }
        self.a.free(self.prefix);
        self.a.free(self.sums_path);
        self.a.destroy(self);
    }
};

fn finishPreparedTrunk(tw: *TrunkWriter, pt: *PreparedTrunk, trailing_side: ?metal_search.Side) !void {
    tw.identity += pt.identity;
    for (pt.linears.items) |*item| {
        if (item.groups == 0) {
            var res: [1]quantize.Quantized = undefined;
            try metal_search.finishBatch(tw.a, tw.pool, &item.prepared, tw.rate, trunk_dec, tw.opts.pin_pass, &tw.stages, &res, trailing_side);
            defer res[0].deinit(tw.a);
            try tw.addBank(item.base, .{ .trellis = res[0].packed_out, .suh = res[0].suh, .svh = res[0].svh }, &.{}, item.in, item.out, tw.rate);
        } else {
            const g = item.groups;
            const results = try tw.a.alloc(quantize.Quantized, g);
            defer tw.a.free(results);
            try metal_search.finishBatch(tw.a, tw.pool, &item.prepared, tw.rate, trunk_dec, tw.opts.pin_pass, &tw.stages, results, trailing_side);
            defer for (results) |*q| q.deinit(tw.a);
            const tiles = (item.in / 16) * (item.out / 16) * tw.rate.n;
            const tr = try tw.a.alloc(u16, g * tiles);
            defer tw.a.free(tr);
            const suh = try tw.a.alloc(u16, g * item.in);
            defer tw.a.free(suh);
            const svh = try tw.a.alloc(u16, g * item.out);
            defer tw.a.free(svh);
            for (results, 0..) |q, gi| {
                @memcpy(tr[gi * tiles ..][0..tiles], q.packed_out);
                @memcpy(suh[gi * item.in ..][0..item.in], q.suh);
                @memcpy(svh[gi * item.out ..][0..item.out], q.svh);
            }
            try tw.addBank(item.base, .{ .trellis = tr, .suh = suh, .svh = svh }, &.{g}, item.in, item.out, tw.rate);
        }
    }
    for (pt.raws.items) |rt| {
        try tw.builder.add(rt.name, rt.dtype, rt.shape, rt.bytes);
    }
}

fn isRoutedOrEngramTable(name: []const u8) bool {
    return std.mem.indexOf(u8, name, ".ffn.experts.") != null or std.mem.indexOf(u8, name, ".engram.embed.") != null;
}

fn isLayerOrStage(name: []const u8) bool {
    return std.mem.startsWith(u8, name, "layers.") or std.mem.startsWith(u8, name, "mtp.");
}

/// A block's trunk: every on-grid linear as a SPEC1 bank at the writer's rate, the grouped `wo_a`, the router in group order, the
/// rest as stored.
fn writeBlockTrunk(tw: *TrunkWriter, io: std.Io, out: std.Io.Dir, prefix: []const u8, sums: ?*const Sums, sum_prefix: []const u8, groups: usize, perm: []const u32, file: []const u8, async_writer: ?*convert.AsyncWriter) !void {
    for (block_linears) |l| {
        var bb: [192]u8 = undefined;
        var gb: [192]u8 = undefined;
        const base = try std.fmt.bufPrint(&bb, "{s}.{s}", .{ prefix, l.tail });
        const key = try std.fmt.bufPrint(&gb, "{s}.{s}", .{ sum_prefix, l.gram });
        _ = try tw.linear(base, sums, key);
    }
    var bb: [192]u8 = undefined;
    var gb: [192]u8 = undefined;
    try tw.groupedWoA(try std.fmt.bufPrint(&bb, "{s}.attn.wo_a", .{prefix}), sums, try std.fmt.bufPrint(&gb, "{s}.wo_a_in", .{sum_prefix}), groups);
    try tw.router(prefix, perm);
    try tw.rest(prefix, isRoutedOrEngramTable);
    if (async_writer) |aw| {
        try tw.flushAsync(aw, file);
    } else {
        try tw.flush(io, out, file);
    }
}

// ── the routed experts of one block ─────────────────────────────────────────────────────────────────

const ExpertUnit = struct {
    /// `layers.L` rows (`mlp-in-LL.bf16`, `route-LL.u16`) or a DSpark stage's own.
    rows_path: []const u8,
    routes_path: []const u8,
    layer: u32,
    stage: bool,
    experts: usize,
    top_k: usize,
    classes: []const convert.Class,
    nest: []const u8,
    file: []const u8,
};

fn convertExperts(a: std.mem.Allocator, io: std.Io, out: std.Io.Dir, src: *const source.SafetensorsSource, cfg: *const dsv_cfg.Config, opts: *const Options, unit: ExpertUnit, async_writer: ?*convert.AsyncWriter, trailing_side: ?metal_search.Side) !convert.LayerStats {
    const hidden: usize = cfg.dim;
    const ids = try readRoutes(a, io, unit.routes_path, unit.experts);
    defer a.free(ids);
    if (unit.top_k == 0 or ids.len % unit.top_k != 0) return error.CaptureRowsMismatch;
    const tokens = ids.len / unit.top_k;
    if (try fileSize(a, unit.rows_path) != tokens * hidden * 2) return error.CaptureRowsMismatch;
    var x = try fileMatrix(a, unit.rows_path, tokens, hidden, .bf16);
    defer x.deinit();
    const geom = convert.Geometry{ .experts = unit.experts, .hidden = hidden, .inter = cfg.moe_inter };
    var rh = try hessians.RowsHessians.init(a, src, unit.layer, unit.stage, geom, x.view(), ids, unit.top_k);
    defer rh.deinit();
    rh.arch = .deepseek_v41;
    rh.limit = cfg.swiglu_limit;
    var widest = format.Rate{ .n = 0 };
    for (unit.classes) |c| widest.n = @max(widest.n, @max(c.gate_up.n, c.down.n));
    var tok_buf: [24]u8 = undefined;
    var rows_buf: [24]u8 = undefined;
    var pin_buf: [24]u8 = undefined;
    const provenance = [_][2][]const u8{
        .{ "encoder", opts.version },
        .{ "quantizer", "ldlq" },
        .{ "global_scale_search", "golden" },
        .{ "calib_tokens", try std.fmt.bufPrint(&tok_buf, "{d}", .{tokens}) },
        .{ "hessian_min_rows", try std.fmt.bufPrint(&rows_buf, "{d}", .{opts.min_rows}) },
        .{ "pin_pass", try std.fmt.bufPrint(&pin_buf, "{d}", .{opts.pin_pass}) },
    };
    const sess = try convert.LayerSession.init(a, io, out, src, unit.layer, unit.stage, geom, .{
        .rate = widest,
        .dec = opts.expertDecode(),
        .min_rows = opts.min_rows,
        .batch = opts.batch,
        .factor_precision = opts.factor_precision,
        .pin_pass = opts.pin_pass,
        .provenance = &provenance,
        .classes = unit.classes,
        .arch = .deepseek_v41,
        .naming = .{ .nest = unit.nest, .file = unit.file, .pair_major = true },
        .double_buffer = opts.double_buffer,
        .async_writer = async_writer,
    }, rh.hessianSource());
    defer sess.deinit();
    return sess.finish(trailing_side);
}

extern "c" fn cblas_sgemm(order: c_int, trans_a: c_int, trans_b: c_int, m: c_int, n: c_int, k: c_int, alpha: f32, a: [*]const f32, lda: c_int, b: [*]const f32, ldb: c_int, beta: f32, c: [*]f32, ldc: c_int) void;

/// Group flattened route positions once, retaining both token and top-k slot for route-w.
const LocalFisher = struct {
    src: *const source.SafetensorsSource,
    layer: u32,
    top_k: usize,
    limit: f32,
    x: []align(1) const u16,
    weights: ?[]align(1) const f32,
    starts: []const usize,
    order: []const usize,
    result: fisher.LayerFisher,
    errors: []?anyerror,

    next_expert: std.atomic.Value(usize) = .init(0),
    tile: usize,

    const tile_rows = 2048;
    const Scratch = struct {
        sums: []fisher.SwigluAccum,
        gate: []f32,
        up: []f32,
        rows: []f32,
    };

    fn run(self: *LocalFisher, worker: usize) void {
        self.work() catch |err| {
            self.errors[worker] = err;
        };
    }

    fn scratchSize(h: usize, inter: usize, tile: usize) !struct { bytes: usize, rows: usize } {
        if (h == 0 or inter == 0 or @max(h, inter) > std.math.maxInt(c_int) or tile == 0 or tile > tile_rows)
            return error.GeometryUnsupported;
        // DeepSeek routed weights are MXFP4. Codes and scales die before the first gather.
        const elems = h * inter;
        const decode_bytes = elems / 2 + elems / 32;
        const rows = @max(tile * (h + 2 * inter + 1), (decode_bytes + 3) / 4);
        const sums = fisher.SwigluAccum.blocksFor(inter) * @sizeOf(fisher.SwigluAccum);
        const bytes = sums + (2 * @as(u128, elems) + rows) * @sizeOf(f32);
        return .{ .bytes = std.math.cast(usize, bytes) orelse return error.GeometryUnsupported, .rows = rows };
    }

    fn work(self: *LocalFisher) !void {
        const a = self.result.allocator;
        const h = self.result.hidden;
        const inter = self.result.inter;
        const size = try scratchSize(h, inter, self.tile);
        const blocks = fisher.SwigluAccum.blocksFor(inter);
        const slab = try a.alignedAlloc(u8, .of(fisher.SwigluAccum), size.bytes);
        defer a.free(slab);
        var fixed = std.heap.FixedBufferAllocator.init(slab);
        const alloc = fixed.allocator();
        const scratch = Scratch{
            .sums = try alloc.alloc(fisher.SwigluAccum, blocks),
            .gate = try alloc.alloc(f32, h * inter),
            .up = try alloc.alloc(f32, h * inter),
            .rows = try alloc.alloc(f32, size.rows),
        };
        const scope = @import("../codecs/gptq.zig").BlasSingleThreadScope.enter(true);
        defer scope.exit();
        while (true) {
            const e = self.next_expert.fetchAdd(1, .monotonic);
            if (e >= self.result.experts) return;
            if (self.starts[e] != self.starts[e + 1]) try self.expert(e, scratch);
        }
    }

    fn expert(self: *LocalFisher, e: usize, scratch: Scratch) !void {
        const routes = self.order[self.starts[e]..self.starts[e + 1]];
        const h = self.result.hidden;
        const inter = self.result.inter;
        var decode = std.heap.FixedBufferAllocator.init(std.mem.sliceAsBytes(scratch.rows));
        try self.src.readExpertPublic(decode.allocator(), .deepseek_v41, self.layer, false, .down, e, inter, h, scratch.gate);
        fisher.swigluLocalFisherInit(scratch.sums, scratch.gate, inter);
        for ([_]source.ProjRole{ .gate, .up }, [_][]f32{ scratch.gate, scratch.up }) |role, w| {
            decode.reset();
            try self.src.readExpertPublic(decode.allocator(), .deepseek_v41, self.layer, false, role, e, h, inter, w);
        }

        const n: c_int = @intCast(inter);
        const k: c_int = @intCast(h);
        var first: usize = 0;
        while (first < routes.len) : (first += self.tile) {
            const m = @min(self.tile, routes.len - first);
            const x = scratch.rows[0 .. m * h];
            const z = scratch.rows[x.len..][0 .. m * inter];
            const u = scratch.rows[x.len + z.len ..][0 .. m * inter];
            const weights = scratch.rows[x.len + z.len + u.len ..][0..m];
            for (routes[first..][0..m], 0..) |p, r| {
                if (r + 4 < m) @prefetch(self.x.ptr + (routes[first + r + 4] / self.top_k) * h, .{ .locality = 1 });
                const token = p / self.top_k;
                try source.decodeBf16ToF32(@alignCast(self.x[token * h ..][0..h]), x[r * h ..][0..h]);
                weights[r] = if (self.weights) |ws| ws[p] else 1;
                if (!std.math.isFinite(weights[r])) return error.NonFiniteRouteWeight;
            }
            for ([_][]f32{ scratch.gate, scratch.up }, [_][]f32{ z, u }) |w, dst| {
                cblas_sgemm(101, 111, 111, @intCast(m), n, k, 1, x.ptr, k, w.ptr, n, 0, dst.ptr, n);
            }
            fisher.swigluLocalFisherAccum(scratch.sums, inter, z, u, weights, self.limit);
        }
        fisher.swigluLocalFisherFinish(scratch.sums, self.result.gate[e * inter ..][0..inter], self.result.up[e * inter ..][0..inter]);
    }

    fn initLayer(a: std.mem.Allocator, count: usize, h: usize, inter: usize) !fisher.LayerFisher {
        const gate = try a.alloc(f32, count * inter);
        errdefer a.free(gate);
        const up = try a.alloc(f32, count * inter);
        errdefer a.free(up);
        const down = try a.alloc(f32, count * h);
        @memset(down, 0);
        return .{ .allocator = a, .experts = count, .hidden = h, .inter = inter, .gate = gate, .up = up, .down = down };
    }

    fn prepare(pw: *NextLayerPrewarm, ids: []const i32, bytes: []const u8) !void {
        const a = pw.a;
        const count: usize = pw.cfg.experts;
        const h: usize = pw.cfg.dim;
        const inter: usize = pw.cfg.moe_inter;
        var buf: [std.fs.max_path_bytes]u8 = undefined;
        const path = try std.fmt.bufPrint(&buf, "{s}/route-w-{d:0>2}.f32", .{ pw.opts.capture_dir, pw.layer });
        const raw = std.Io.Dir.cwd().readFileAlloc(pw.io, path, a, .limited(ids.len * 4 + 1)) catch |err| switch (err) {
            error.FileNotFound => null,
            error.StreamTooLong => return error.CaptureRowsMismatch,
            else => return err,
        };
        defer if (raw) |v| a.free(v);
        if (raw) |v| if (v.len != ids.len * 4) return error.CaptureRowsMismatch;
        const starts = try a.alloc(usize, count + 1);
        defer a.free(starts);
        @memset(starts, 0);
        for (ids) |id| starts[@intCast(id)] += 1;
        for (1..starts.len) |i| starts[i] += starts[i - 1];
        const order = try a.alloc(usize, ids.len);
        defer a.free(order);
        var pos = ids.len;
        while (pos > 0) {
            pos -= 1;
            const e: usize = @intCast(ids[pos]);
            starts[e] -= 1;
            order[starts[e]] = pos;
        }
        // Reuse the directory buffers, clearing even unrouted experts before the local pass.
        if (pw.lf == null) pw.lf = try initLayer(a, count, h, inter);
        const result = &pw.lf.?;
        result.local_gate_up = true;
        @memset(result.gate, 0);
        @memset(result.up, 0);
        var active: usize = 0;
        var longest: usize = 0;
        for (0..count) |e| {
            const rows = starts[e + 1] - starts[e];
            if (rows != 0) active += 1;
            longest = @max(longest, rows);
        }
        if (active == 0) return;
        const workers = @min(active, pool_mod.cpuCount(), 8);
        const errors = try a.alloc(?anyerror, workers);
        defer a.free(errors);
        @memset(errors, null);
        var job = LocalFisher{
            .tile = @min(tile_rows, longest),
            .src = pw.src,
            .layer = pw.layer,
            .top_k = pw.cfg.top_k,
            .limit = pw.cfg.swiglu_limit,
            .x = std.mem.bytesAsSlice(u16, bytes),
            .weights = if (raw) |v| std.mem.bytesAsSlice(f32, v) else null,
            .starts = starts,
            .order = order,
            .errors = errors,
            .result = result.*,
        };
        // The caller also works. Bound simultaneous decoded matrices and never share a busy session pool.
        const prep_pool = try pool_mod.Pool.init(a, workers - 1);
        defer prep_pool.deinit();
        prep_pool.run(workers, &job, LocalFisher.run);
        for (errors) |err| if (err) |e| return e;
    }
};

/// Pre-warms the next layer's capture rows (`route-LL.u16` + `mlp-in-LL.bf16`) on a pure-CPU I/O thread
/// (`metal_ops.PrefetchedMatrix`) and primes its leading `LayerSession` slots (`0..active_slots-1`) on
/// the main thread via `metal_search.Side` during the current layer's trailing expert units and trunk,
/// eliminating the inter-layer `0%` GPU cold-start gap.
const NextLayerPrewarm = struct {
    const State = enum { idle, prefetching, priming, ready, failed };

    a: std.mem.Allocator,
    io: std.Io,
    out: std.Io.Dir,
    src: *const source.SafetensorsSource,
    cfg: *const dsv_cfg.Config,
    opts: *const Options,
    async_writer: ?*convert.AsyncWriter,
    layer: u32,
    rows_path: []u8,
    routes_path: []u8,
    nest: []u8,
    file: []u8,
    classes_owned: ?[]convert.Class = null,
    classes: []const convert.Class = &.{},
    tok_buf: [24]u8 = undefined,
    rows_buf: [24]u8 = undefined,
    pin_buf: [24]u8 = undefined,
    provenance: [6][2][]const u8 = undefined,

    prefetch_thread: ?std.Thread = null,
    prefetch_done: std.atomic.Value(bool) = .init(false),
    prefetch_err: ?anyerror = null,
    lf: ?fisher.LayerFisher = null,
    prefetched_ids: ?[]i32 = null,
    prefetched_rows: ?metal_ops.PrefetchedMatrix = null,
    tokens: usize = 0,

    ids: []i32 = &.{},
    x: ?metal_ops.MappedMatrix = null,
    rh: ?hessians.RowsHessians = null,
    session: ?*convert.LayerSession = null,
    err: ?anyerror = null,
    state: State = .idle,

    fn init(
        a: std.mem.Allocator,
        io: std.Io,
        out: std.Io.Dir,
        src: *const source.SafetensorsSource,
        cfg: *const dsv_cfg.Config,
        opts: *const Options,
        async_writer: ?*convert.AsyncWriter,
        layer: u32,
    ) !*NextLayerPrewarm {
        const self = try a.create(NextLayerPrewarm);
        errdefer a.destroy(self);
        const rows_path = try std.fmt.allocPrint(a, "{s}/mlp-in-{d:0>2}.bf16", .{ opts.capture_dir, layer });
        errdefer a.free(rows_path);
        const routes_path = try std.fmt.allocPrint(a, "{s}/route-{d:0>2}.u16", .{ opts.capture_dir, layer });
        errdefer a.free(routes_path);
        const nest = try std.fmt.allocPrint(a, "model.layers.{d}", .{layer});
        errdefer a.free(nest);
        const file = try std.fmt.allocPrint(a, "model-layer-{d:0>2}.safetensors", .{layer});
        errdefer a.free(file);
        var classes_owned: ?[]convert.Class = null;
        errdefer if (classes_owned) |c| freeClasses(a, c);
        const classes: []const convert.Class = if (opts.plan) |p| (p.classes(layer) orelse blk: {
            classes_owned = try uniformClasses(a, cfg.experts, opts.rate);
            break :blk classes_owned.?;
        }) else blk: {
            classes_owned = try uniformClasses(a, cfg.experts, opts.rate);
            break :blk classes_owned.?;
        };
        self.* = .{
            .a = a,
            .io = io,
            .out = out,
            .src = src,
            .cfg = cfg,
            .opts = opts,
            .async_writer = async_writer,
            .layer = layer,
            .rows_path = rows_path,
            .routes_path = routes_path,
            .nest = nest,
            .file = file,
            .classes_owned = classes_owned,
            .classes = classes,
        };
        return self;
    }

    fn deinit(self: *NextLayerPrewarm) void {
        if (self.prefetch_thread) |th| {
            th.join();
            self.prefetch_thread = null;
        }
        // Destroy `session` FIRST so all slot prep/decode threads stop before `rh`, `x`, `ids`, `classes`, `nest`, `file` are freed.
        if (self.session) |sess| {
            sess.deinit();
            self.session = null;
        }
        if (self.lf) |*lf| {
            lf.deinit();
            self.lf = null;
        }
        if (self.rh) |*rh| {
            rh.deinit();
            self.rh = null;
        }
        if (self.x) |*x| {
            x.deinit();
            self.x = null;
        }
        if (self.ids.len > 0) {
            self.a.free(self.ids);
            self.ids = &.{};
        }
        if (self.prefetched_ids) |pids| {
            self.a.free(pids);
            self.prefetched_ids = null;
        }
        if (self.prefetched_rows) |*pf| {
            pf.deinit();
            self.prefetched_rows = null;
        }
        if (self.classes_owned) |c| {
            freeClasses(self.a, c);
            self.classes_owned = null;
        }
        self.a.free(self.rows_path);
        self.a.free(self.routes_path);
        self.a.free(self.nest);
        self.a.free(self.file);
        self.a.destroy(self);
    }

    fn prefetchBody(self: *NextLayerPrewarm) !void {
        const hidden: usize = self.cfg.dim;
        const ids = try readRoutes(self.a, self.io, self.routes_path, self.cfg.experts);
        errdefer self.a.free(ids);
        if (self.cfg.top_k == 0 or ids.len % self.cfg.top_k != 0) return error.CaptureRowsMismatch;
        const tokens = ids.len / self.cfg.top_k;
        if (try fileSize(self.a, self.rows_path) != tokens * hidden * 2) return error.CaptureRowsMismatch;
        var pf = metal_ops.PrefetchedMatrix.read(self.a, self.rows_path, tokens, hidden, .bf16) catch |err| return switch (err) {
            error.OpsFileMissing => error.CaptureFileMissing,
            error.OpsFileShort => error.CaptureRowsMismatch,
            else => err,
        };
        errdefer pf.deinit();
        if (self.opts.fisher_dir) |dir| {
            self.lf = try fisher.loadLayer(self.a, self.io, dir, self.layer, self.cfg.experts, hidden, self.cfg.moe_inter);
        }
        if (self.opts.fisher_swiglu) try LocalFisher.prepare(self, ids, pf.rawBytes());
        self.prefetched_ids = ids;
        self.prefetched_rows = pf;
        self.tokens = tokens;
    }

    fn prefetchWorker(self: *NextLayerPrewarm) void {
        self.prefetchBody() catch |e| {
            self.prefetch_err = e;
        };
        self.prefetch_done.store(true, .release);
    }

    fn activateSession(self: *NextLayerPrewarm) !void {
        const ids = self.prefetched_ids orelse return error.CaptureFileMissing;
        self.prefetched_ids = null;
        self.ids = ids;
        var pf = self.prefetched_rows orelse return error.CaptureFileMissing;
        self.prefetched_rows = null;
        errdefer pf.deinit();
        const ctx = try metal_ctx.default();
        const x = try pf.intoMappedMatrix(ctx);
        self.x = x;

        const geom = convert.Geometry{ .experts = self.cfg.experts, .hidden = self.cfg.dim, .inter = self.cfg.moe_inter };
        self.rh = try hessians.RowsHessians.init(self.a, self.src, self.layer, false, geom, self.x.?.view(), self.ids, self.cfg.top_k);
        self.rh.?.arch = .deepseek_v41;
        self.rh.?.limit = self.cfg.swiglu_limit;

        var widest = format.Rate{ .n = 0 };
        for (self.classes) |c| widest.n = @max(widest.n, @max(c.gate_up.n, c.down.n));
        self.provenance = .{
            .{ "encoder", self.opts.version },
            .{ "quantizer", "ldlq" },
            .{ "global_scale_search", "golden" },
            .{ "calib_tokens", try std.fmt.bufPrint(&self.tok_buf, "{d}", .{self.tokens}) },
            .{ "hessian_min_rows", try std.fmt.bufPrint(&self.rows_buf, "{d}", .{self.opts.min_rows}) },
            .{ "pin_pass", try std.fmt.bufPrint(&self.pin_buf, "{d}", .{self.opts.pin_pass}) },
        };
        self.session = try convert.LayerSession.init(self.a, self.io, self.out, self.src, self.layer, false, geom, .{
            .rate = widest,
            .dec = self.opts.expertDecode(),
            .min_rows = self.opts.min_rows,
            .batch = self.opts.batch,
            .factor_precision = self.opts.factor_precision,
            .pin_pass = self.opts.pin_pass,
            .provenance = &self.provenance,
            .classes = self.classes,
            .fisher_config = self.opts.fisher_config,
            .fisher = if (self.lf) |*lf| lf else null,
            .arch = .deepseek_v41,
            .naming = .{ .nest = self.nest, .file = self.file, .pair_major = true },
            .double_buffer = self.opts.double_buffer,
            .async_writer = self.async_writer,
        }, self.rh.?.hessianSource());
    }

    fn fail(self: *NextLayerPrewarm, e: anyerror) bool {
        self.err = e;
        self.state = .failed;
        return false;
    }

    /// Invoked strictly on the main thread from `metal_search.Side`. Never fails the current layer.
    fn step(raw: *anyopaque) anyerror!bool {
        const self: *NextLayerPrewarm = @ptrCast(@alignCast(raw));
        switch (self.state) {
            .idle => {
                self.prefetch_thread = std.Thread.spawn(.{}, prefetchWorker, .{self}) catch |e| return self.fail(e);
                self.state = .prefetching;
                return true;
            },
            .prefetching => {
                if (!self.prefetch_done.load(.acquire)) return true;
                if (self.prefetch_thread) |th| {
                    th.join();
                    self.prefetch_thread = null;
                }
                if (self.prefetch_err) |e| return self.fail(e);
                self.activateSession() catch |e| return self.fail(e);
                self.state = .priming;
                const more = self.session.?.primeOne() catch |e| return self.fail(e);
                if (!more) {
                    self.state = .ready;
                    return false;
                }
                return true;
            },
            .priming => {
                const more = self.session.?.primeOne() catch |e| return self.fail(e);
                if (!more) {
                    self.state = .ready;
                    return false;
                }
                return true;
            },
            .ready, .failed => return false,
        }
    }

    fn side(self: *NextLayerPrewarm) metal_search.Side {
        return .{ .ctx = self, .step = step };
    }

    fn ensureSession(self: *NextLayerPrewarm) !void {
        if (self.state == .failed) return self.err.?;
        if (self.session != null) return;
        if (self.state == .idle) {
            self.prefetchWorker();
            if (self.prefetch_err) |e| {
                _ = self.fail(e);
                return e;
            }
        } else if (self.state == .prefetching) {
            if (self.prefetch_thread) |th| {
                th.join();
                self.prefetch_thread = null;
            }
            if (self.prefetch_err) |e| {
                _ = self.fail(e);
                return e;
            }
        }
        self.activateSession() catch |e| {
            _ = self.fail(e);
            return e;
        };
        self.state = .priming;
    }

    fn finish(self: *NextLayerPrewarm, trailing_side: ?metal_search.Side) !convert.LayerStats {
        try self.ensureSession();
        return self.session.?.finish(trailing_side);
    }
};

fn nextLayerNeedingExperts(io: std.Io, out: std.Io.Dir, layers: []const u32, start_idx: usize) ?u32 {
    var eb: [64]u8 = undefined;
    var tb: [64]u8 = undefined;
    for (layers[start_idx..]) |cand| {
        const ef = layerExpertsFile(&eb, cand) catch return null;
        const tf = layerTrunkFile(&tb, cand) catch return null;
        if (exists(io, out, ef) and exists(io, out, tf)) continue;
        return if (!exists(io, out, ef)) cand else null;
    }
    return null;
}

// ── the DSpark stages' calibration ──────────────────────────────────────────────────────────────────

/// What the stages' calibration forward hands the converter: each stage's FFN rows and routes on disk, every linear
/// input's X^T X on the GPU, and the main projection's.
const StageTap = struct {
    a: std.mem.Allocator,
    ctx: *metal_ctx.Ctx,
    layers: usize,
    stages: usize,
    acc: [max_stages][kinds]?metal_ctx.PoolEntry = @splat(@splat(null)),
    acc_dims: [max_stages][kinds][3]usize = @splat(@splat(.{ 0, 0, 0 })),
    acc_ndim: [max_stages][kinds]usize = @splat(@splat(0)),
    rows: [max_stages][kinds]u64 = @splat(@splat(0)),
    main_acc: ?metal_ctx.PoolEntry = null,
    main_dims: [3]usize = .{ 0, 0, 0 },
    main_ndim: usize = 0,
    main_rows: u64 = 0,
    ffn_fd: [max_stages]std.c.fd_t = @splat(-1),
    route_fd: [max_stages]std.c.fd_t = @splat(-1),

    const max_stages = 8;
    const kinds = std.enums.values(dsv.TapKind).len;

    fn tap(self: *StageTap) dsv.Tap {
        return .{ .ctx = self, .input = input, .routes = routes, .expert_act = expertAct };
    }

    fn deinit(self: *StageTap) void {
        for (&self.acc) |*row| for (row) |*x| if (x.*) |e| {
            self.ctx.releasePooled(e);
            x.* = null;
        };
        if (self.main_acc) |e| {
            self.ctx.releasePooled(e);
            self.main_acc = null;
        }
        for (self.ffn_fd, self.route_fd) |f, r| for ([2]std.c.fd_t{ f, r }) |fd| if (fd >= 0) {
            _ = std.c.close(fd);
        };
    }

    fn gramInto(self: *StageTap, acc: *?metal_ctx.PoolEntry, dims: *[3]usize, ndim: *usize, rows: *u64, x: A, grouped: bool) !void {
        const res = try cooler_ops.syrkIntoPool(self.ctx, x, grouped, acc);
        dims.* = res.dims;
        ndim.* = res.ndim;
        rows.* += res.rows;
    }

    fn input(ctx: *anyopaque, layer: usize, kind: dsv.TapKind, x: A) anyerror!void {
        const self: *StageTap = @ptrCast(@alignCast(ctx));
        if (kind == .dspark_in) {
            if (layer != self.layers) return error.StageTapOutOfOrder;
            return self.gramInto(&self.main_acc, &self.main_dims, &self.main_ndim, &self.main_rows, x, false);
        }
        if (layer < self.layers or layer >= self.layers + self.stages) return error.StageTapOutOfOrder;
        const si = layer - self.layers;
        if (kind == .ffn_in) {
            const bytes = try cooler_ops.hostBytesAlloc(self.a, x);
            defer self.a.free(bytes);
            try writeFd(self.ffn_fd[si], bytes);
        }
        const ki = @backingInt(kind);
        try self.gramInto(&self.acc[si][ki], &self.acc_dims[si][ki], &self.acc_ndim[si][ki], &self.rows[si][ki], x, kind == .wo_a_in);
    }

    fn routes(ctx: *anyopaque, layer: usize, idx: A, wts: A) anyerror!void {
        _ = wts;
        const self: *StageTap = @ptrCast(@alignCast(ctx));
        if (layer < self.layers or layer >= self.layers + self.stages) return error.StageTapOutOfOrder;
        const raw = try cooler_ops.hostBytesAlloc(self.a, idx);
        defer self.a.free(raw);
        const n = raw.len / 4;
        const ids = try self.a.alloc(u16, n);
        defer self.a.free(ids);
        for (ids, 0..) |*o, i| o.* = @intCast(std.mem.readInt(i32, raw[i * 4 ..][0..4], .little));
        try writeFd(self.route_fd[layer - self.layers], std.mem.sliceAsBytes(ids));
    }

    fn expertAct(_: *anyopaque, _: usize, _: A, _: A) anyerror!void {}

    /// The sums in the capture's own layout: `layers.{cfg.layers + si}.<kind>` and `.rows`.
    fn write(self: *StageTap, io: std.Io, dir: std.Io.Dir, file: []const u8) !void {
        var b = pack.ShardBuilder.init(self.a);
        defer b.deinit();
        for (0..self.stages) |si| for (0..kinds) |k| {
            const acc = self.acc[si][k] orelse continue;
            var nb: [96]u8 = undefined;
            const name = try std.fmt.bufPrint(&nb, "layers.{d}.{s}", .{ self.layers + si, @tagName(@as(dsv.TapKind, @fromBackingInt(@intCast(k)))) });
            try addSum(&b, name, acc, self.acc_dims[si][k][0..self.acc_ndim[si][k]], self.rows[si][k]);
        };
        // Stage 0 holds the main projection.
        if (self.main_acc) |acc| {
            var nb: [96]u8 = undefined;
            try addSum(&b, try std.fmt.bufPrint(&nb, "layers.{d}.main_in", .{self.layers}), acc, self.main_dims[0..self.main_ndim], self.main_rows);
        }
        try b.flush(io, dir, file, &.{.{ "producer", "dsv41 stage calibration" }});
    }
};

fn addSum(b: *pack.ShardBuilder, name: []const u8, acc: metal_ctx.PoolEntry, dims: []const usize, rows: u64) !void {
    var elems: usize = 1;
    for (dims) |d| elems *= d;
    const bytes = acc.buf.bytes()[0 .. elems * @sizeOf(f32)];
    try b.add(name, "F32", dims, bytes);
    var nb: [128]u8 = undefined;
    const r: i64 = @intCast(rows);
    try b.add(try std.fmt.bufPrint(&nb, "{s}.rows", .{name}), "I64", &.{1}, std.mem.asBytes(&r));
}

fn writeFd(fd: std.c.fd_t, bytes: []const u8) !void {
    var done: usize = 0;
    while (done < bytes.len) {
        const got = std.c.write(fd, bytes[done..].ptr, bytes.len - done);
        if (got < 0) {
            if (std.c._errno().* == @backingInt(std.c.E.INTR)) continue;
            return error.StageWriteFailed;
        }
        done += @intCast(got);
    }
}

fn openTrunc(a: std.mem.Allocator, dir: []const u8, name: []const u8) !std.c.fd_t {
    const path = try std.fmt.allocPrintSentinel(a, "{s}/{s}", .{ dir, name }, 0);
    defer a.free(path);
    const fd = std.c.open(path.ptr, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o644));
    if (fd < 0) return error.StageWriteFailed;
    return fd;
}

const Window = struct { offset: usize, len: usize };

/// The capture's windows in order (`windows.jsonl` beside `calib/`).
fn readWindows(a: std.mem.Allocator, io: std.Io, capture_dir: []const u8) ![]Window {
    const path = try std.fmt.allocPrint(a, "{s}/../windows.jsonl", .{capture_dir});
    defer a.free(path);
    const raw = try readWhole(a, io, path);
    defer a.free(raw);
    var out = std.ArrayList(Window).empty;
    errdefer out.deinit(a);
    var at: usize = 0;
    var lines = std.mem.splitScalar(u8, raw, '\n');
    while (lines.next()) |line| {
        if (std.mem.trim(u8, line, " \r\t").len == 0) continue;
        const parsed = try std.json.parseFromSlice(std.json.Value, a, line, .{});
        defer parsed.deinit();
        if (parsed.value != .object) return error.CaptureWindowsInvalid;
        const n = parsed.value.object.get("tokens") orelse return error.CaptureWindowsInvalid;
        if (n != .integer or n.integer <= 0) return error.CaptureWindowsInvalid;
        try out.append(a, .{ .offset = at, .len = @intCast(n.integer) });
        at += @intCast(n.integer);
    }
    return out.toOwnedSlice(a);
}

fn decodeTokensBin(a: std.mem.Allocator, tok_raw: []const u8) ![]u32 {
    if (tok_raw.len % @sizeOf(u32) != 0) return error.CaptureRowsMismatch;
    const all_ids = try a.alloc(u32, tok_raw.len / @sizeOf(u32));
    for (all_ids, 0..) |*o, i| o.* = std.mem.readInt(u32, tok_raw[i * 4 ..][0..4], .little);
    return all_ids;
}

/// Runs the stages over every window's stored main rows on Sushi Cooler; writes `<dspark_dir>/ffn-in-S.bf16`,
/// `route-S.u16` and `sums.safetensors`, and `done` last.
fn calibrateStages(a: std.mem.Allocator, io: std.Io, opts: *const Options, cfg: *const dsv_cfg.Config, dspark_dir: []const u8, sink: ?Sink) !void {
    const c = cfg;
    const cap_was = cooler_ops.eng.uncapped();
    defer cooler_ops.eng.capped(cap_was);
    cooler_ops.eng.hold();
    defer {
        cooler_ops.eng.trim();
        cooler_ops.eng.unhold();
    }
    const was_own = cooler_ops.eng.ownWeights();
    cooler_ops.eng.setOwnWeights(true);
    defer cooler_ops.eng.setOwnWeights(was_own);

    var w = try host.dsv41_source.loadResident(io, a, opts.model_dir, .{ .experts = false, .dspark = true });
    defer w.deinit();
    const m = try dsv.init(a, c.*, &w, opts.model_dir, cooler_ops.stream(), .{ .act = .bfloat16, .qat = true, .experts = false, .dspark = true, .on_engine = true });
    defer m.deinit();
    const own = dsv.ownBegin(m);
    defer dsv.ownEnd(m, own);
    const lent = dsv.lendOwn(m);
    defer lent.end();

    const mctx = try metal_ctx.default();
    defer mctx.drainPool();
    var stap = StageTap{ .a = a, .ctx = mctx, .layers = c.layers, .stages = c.n_mtp };
    defer stap.deinit();
    if (c.n_mtp > StageTap.max_stages) return error.TooManyStages;
    for (0..c.n_mtp) |si| {
        var nb: [64]u8 = undefined;
        stap.ffn_fd[si] = try openTrunc(a, dspark_dir, try std.fmt.bufPrint(&nb, "ffn-in-{d}.bf16", .{si}));
        stap.route_fd[si] = try openTrunc(a, dspark_dir, try std.fmt.bufPrint(&nb, "route-{d}.u16", .{si}));
    }
    m.tap = stap.tap();
    defer m.tap = null;

    const windows = try readWindows(a, io, opts.capture_dir);
    defer a.free(windows);
    const tokens_path = try std.fmt.allocPrint(a, "{s}/tokens.bin", .{opts.capture_dir});
    defer a.free(tokens_path);
    const tok_raw = try readWhole(a, io, tokens_path);
    defer a.free(tok_raw);
    const all_ids = try decodeTokensBin(a, tok_raw);
    defer a.free(all_ids);
    const targets = c.dspark.targets[0..c.dspark.n_targets];
    var maps: [dsv_cfg.max_targets]metal_ops.MappedMatrix = undefined;
    var mapped: usize = 0;
    defer for (maps[0..mapped]) |*x| x.deinit();
    for (targets) |t| {
        const p = try std.fmt.allocPrint(a, "{s}/dspark-in-{d:0>2}.bf16", .{ opts.capture_dir, t });
        defer a.free(p);
        if (try fileSize(a, p) != all_ids.len * c.dim * 2) return error.CaptureRowsMismatch;
        maps[mapped] = try fileMatrix(a, p, all_ids.len, c.dim, .bf16);
        mapped += 1;
    }
    const anchors = try a.alloc(usize, opts.anchor_batch);
    defer a.free(anchors);
    var done_windows: usize = 0;
    for (windows) |win| {
        if (win.offset + win.len > all_ids.len) return error.CaptureWindowsInvalid;
        const row_bytes = c.dim * 2;
        const joined_row_bytes = mapped * row_bytes;
        const win_bytes = try a.alloc(u8, win.len * joined_row_bytes);
        defer a.free(win_bytes);
        for (maps[0..mapped], 0..) |mp, ti| {
            const src_all = mp.buf.bytes();
            for (0..win.len) |r| {
                const src_off = (win.offset + r) * row_bytes;
                const dst_off = r * joined_row_bytes + ti * row_bytes;
                @memcpy(win_bytes[dst_off .. dst_off + row_bytes], src_all[src_off .. src_off + row_bytes]);
            }
        }
        const main_rows = cooler_ops.newData(win_bytes.ptr, &[_]c_int{ @intCast(win.len), @intCast(mapped * c.dim) }, .bfloat16);
        defer cooler_ops.free(main_rows);
        const ids = all_ids[win.offset..][0..win.len];
        var p: usize = 1;
        while (p < win.len) {
            var n: usize = 0;
            while (n < anchors.len and p < win.len) : (p += opts.anchor_stride) {
                anchors[n] = p;
                n += 1;
            }
            try dsv.dsparkCalibrate(m, ids, main_rows, anchors[0..n]);
        }
        done_windows += 1;
        if (done_windows % 32 == 0) say(sink, "dspark calibration: {d}/{d} windows", .{ done_windows, windows.len });
    }
    var dir = try std.Io.Dir.cwd().openDir(io, dspark_dir, .{});
    defer dir.close(io);
    try stap.write(io, dir, "sums.safetensors");
    for (stap.ffn_fd, stap.route_fd) |f, r| for ([2]std.c.fd_t{ f, r }) |fd| if (fd >= 0) shard_mod.fullSync(fd) catch return error.StageWriteFailed;
    try shard_mod.writeAtomicSynced(io, dir, "done", "");
}

// ── the pack ────────────────────────────────────────────────────────────────────────────────────────

fn policyKey(a: std.mem.Allocator, opts: *const Options, tokens: u64) ![]u8 {
    var k_buf: [16]u8 = undefined;
    const base = try std.fmt.allocPrint(a, "{s}|dsv41|experts {s} {s}{s}|plan {s}|pin {d}|rows {d}|trunk spec1-w15 n{d} head n{d} stage n{d} embed {d}/{d}|calib {d} stride {d}", .{
        opts.version,
        opts.rate.kText(&k_buf),
        codebook_tables.tables[expert_dec.table.?].name,
        if (opts.expert_window == .w18) " w18" else if (opts.expert_window == .w16_18) " w" ++ comptime format.Window.w16_18.resumeText() else "",
        if (opts.plan) |p| p.sha256[0..] else "none",
        opts.pin_pass,
        opts.min_rows,
        opts.trunk_rate.n,
        head_rate.n,
        opts.drafter_experts_rate.n,
        opts.embed_bits,
        embed_group,
        tokens,
        opts.anchor_stride,
    });
    defer a.free(base);
    // A drafter trunk at the trunk's rate leaves the key as it was before the flag existed; the order the shards are in is part of it.
    const f_tag: []const u8 = if (opts.factor_precision == .f32) "|factor f32" else "";
    const i8_mode = opts.pair1_i8_aware orelse pair_search.i8_aware;
    var i8_buf: [24]u8 = undefined;
    const i8_tag: []const u8 = if (i8_mode != .off) try std.fmt.bufPrint(&i8_buf, "|pair1_i8={s}", .{@tagName(i8_mode)}) else "";
    const fisher_tag = if (opts.fisher_dir != null)
        (if (opts.fisher_swiglu) "|fisher=swiglu+dir:" else "|fisher=dir:")
    else if (opts.fisher_swiglu) "|fisher=swiglu" else "";
    var drafter_buf: [32]u8 = undefined;
    const drafter_tag = if (opts.drafterTrunkRate().n == opts.trunk_rate.n) "" else try std.fmt.bufPrint(&drafter_buf, "|drafter trunk n{d}", .{opts.drafterTrunkRate().n});
    var scale_buf: [128]u8 = undefined;
    return std.fmt.allocPrint(a, "{s}{s}{s}{s}{s}{s}{s}{s}|pair_major", .{ base, drafter_tag, f_tag, i8_tag, hessians.gramTag(), try opts.fisher_config.resumeTag(&scale_buf), fisher_tag, opts.fisher_dir orelse "" });
}

/// The source's `config.json` plus `expert_quant` (the routed experts) and `trunk_quant` (the trunk banks), each stamped
/// with its widest rate.
fn buildConfig(a: std.mem.Allocator, dec: format.Decode, source_config: []const u8, widest: format.Rate, trunk_widest: format.Rate, provenance: []const [2][]const u8) ![]u8 {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const ar = arena.allocator();
    const parsed = std.json.parseFromSliceLeaky(std.json.Value, ar, source_config, .{}) catch return error.UnknownSourceFormat;
    if (parsed != .object) return error.UnknownSourceFormat;
    var root = parsed.object;
    var k_buf: [2][16]u8 = undefined;
    try drv.putQuantObject(ar, &root, "expert_quant", dec, widest.kText(&k_buf[0]), true, provenance);
    try drv.putQuantObject(ar, &root, "trunk_quant", trunk_dec, trunk_widest.kText(&k_buf[1]), false, provenance);
    return std.json.Stringify.valueAlloc(a, std.json.Value{ .object = root }, .{ .whitespace = .indent_2 });
}

/// The Engram tables, untouched: each source shard holding one is cloned (copy-on-write) under a name the
/// resident loader skips; the index points the table at it. Returns the summed tensor byte length.
fn cloneEngram(a: std.mem.Allocator, io: std.Io, src: *const source.SafetensorsSource, opts: *const Options, out: std.Io.Dir, entries: *std.ArrayList(pack.IndexEntry)) !u64 {
    var total: u64 = 0;
    var it = src.tensors.iterator();
    var cloned = std.StringHashMap([]const u8).init(a);
    defer {
        var vit = cloned.valueIterator();
        while (vit.next()) |v| a.free(v.*);
        cloned.deinit();
    }
    while (it.next()) |e| {
        if (std.mem.indexOf(u8, e.key_ptr.*, ".engram.embed.") == null) continue;
        const shard_name = src.shards[e.value_ptr.shard_idx];
        const dst_name: []const u8 = cloned.get(shard_name) orelse blk: {
            const name = try std.fmt.allocPrint(a, "engram-{s}", .{shard_name});
            errdefer a.free(name);
            if (!exists(io, out, name)) {
                var sd = try std.Io.Dir.cwd().openDir(io, opts.model_dir, .{});
                defer sd.close(io);
                try pack.cloneOrCopyShard(io, sd, shard_name, out, name);
            }
            try cloned.put(shard_name, name);
            break :blk name;
        };
        const tensor = try a.dupe(u8, e.key_ptr.*);
        errdefer a.free(tensor);
        const file = try a.dupe(u8, dst_name);
        errdefer a.free(file);
        try entries.append(a, .{ .tensor = tensor, .file = file });
        total += e.value_ptr.end - e.value_ptr.start;
    }
    return total;
}

pub const pairMajorIndex = drv.pairMajorIndex;

fn writeIndex(a: std.mem.Allocator, io: std.Io, src: *const source.SafetensorsSource, opts: *const Options, out: std.Io.Dir) !void {
    var extra = std.ArrayList(pack.IndexEntry).empty;
    defer {
        for (extra.items) |e| {
            a.free(e.tensor);
            a.free(e.file);
        }
        extra.deinit(a);
    }
    const extra_total = try cloneEngram(a, io, src, opts, out, &extra);
    try drv.writePackIndex(a, io, out, opts.out_dir, true, extra.items, extra_total);
}

const uniformClasses = drv.uniformClasses;
const freeClasses = drv.freeClasses;

fn addStats(sum: *Summary, stats: convert.LayerStats) void {
    sum.gate_up_identity += stats.gate_up_identity;
    sum.down_identity += stats.down_identity;
}

fn sayStages(sink: ?Sink, label: []const u8, unit: usize, times: *const stages_mod.Stages, elapsed: f64) void {
    var buf: [384]u8 = undefined;
    var w = std.Io.Writer.fixed(&buf);
    w.print("{s} {d}: {d:.1} s", .{ label, unit, elapsed }) catch return;
    for (std.enums.values(stages_mod.Stage)) |stg| {
        const ns = times.get(stg);
        if (ns > 0) w.print(", {s} {d:.1} s", .{ @tagName(stg), @as(f64, @floatFromInt(ns)) / 1e9 }) catch return;
    }
    say(sink, "{s}", .{w.buffered()});
}

fn seconds(since: std.Io.Timestamp, io: std.Io) f64 {
    return @as(f64, @floatFromInt(since.untilNow(io, .awake).nanoseconds)) / 1e9;
}

pub fn run(a: std.mem.Allocator, io: std.Io, opts: Options, sink: ?Sink) !Summary {
    if (opts.embed_bits != 4 and opts.embed_bits != 8) return error.BadFlagValue;
    if (opts.fisher_swiglu and opts.fisher_dir != null and !opts.fisher_config.down_only) return error.FisherSourceConflict;
    if (opts.fisher_config.down_only and opts.fisher_dir == null) return error.FisherDirectoryRequired;
    const prev_i8 = pair_search.i8_aware;
    if (opts.pair1_i8_aware) |m| pair_search.i8_aware = m;
    defer pair_search.i8_aware = prev_i8;
    const cwd = std.Io.Dir.cwd();
    var src_dir = try cwd.openDir(io, opts.model_dir, .{ .iterate = true });
    defer src_dir.close(io);
    if (try source.identifySourceDir(a, io, src_dir) != .deepseek_v41) return error.ArchitectureNotConvertible;
    var cfg = try dsv_cfg.readFile(io, a, opts.model_dir);
    _ = &cfg;
    if (cfg.swiglu_limit != @round(cfg.swiglu_limit)) return error.SwigluLimitNotWhole;
    if (!encode.runnableRate(opts.rate) or !encode.searchable(opts.expertDecode(), opts.rate)) return error.RateUnsupported;
    if (!encode.validPinPass(opts.pin_pass)) return error.PinPassUnsupported;
    for ([_]format.Rate{ opts.trunk_rate, opts.drafterTrunkRate() }) |r| if (!encode.searchable(trunk_dec, r)) return error.RateUnsupported;
    if (!encode.searchable(opts.expertDecode(), opts.drafter_experts_rate)) return error.RateUnsupported;
    if (opts.plan) |plan| try drv.validatePlan(plan, cfg.layers, opts.expertDecode());
    var src = try source.SafetensorsSource.open(a, io, src_dir);
    defer src.deinit();

    var route_buf: [std.fs.max_path_bytes]u8 = undefined;
    const tokens = (try fileSize(a, try std.fmt.bufPrint(&route_buf, "{s}/route-00.u16", .{opts.capture_dir}))) / (2 * cfg.top_k);

    const layers: []const u32 = opts.only_layers orelse blk: {
        const all = try a.alloc(u32, cfg.layers);
        for (all, 0..) |*v, i| v.* = @intCast(i);
        break :blk all;
    };
    defer if (opts.only_layers == null) a.free(layers);

    var out = try pack.openOutputDir(io, opts.out_dir, opts.resuming);
    defer out.close(io);
    const key = try policyKey(a, &opts, tokens);
    defer a.free(key);
    if (opts.resuming) {
        const stored = out.readFileAlloc(io, progress_name, a, .limited(1 << 20)) catch return error.ResumeNothingToResume;
        defer a.free(stored);
        if (!std.mem.eql(u8, stored, key)) return error.ResumePolicyMismatch;
    }
    if (opts.fisher_dir) |dir| {
        var path_buf: [std.fs.max_path_bytes]u8 = undefined;
        var eb: [64]u8 = undefined;
        for (layers) |layer| {
            if (opts.resuming and exists(io, out, try layerExpertsFile(&eb, layer))) continue;
            const path = try fisher.layerPath(&path_buf, dir, layer);
            cwd.access(io, path, .{}) catch {
                say(sink, "--fisher-dir: {s} is missing", .{path});
                return error.FisherFileMissing;
            };
        }
    }
    if (!opts.resuming) try shard_mod.writeAtomicSynced(io, out, progress_name, key);

    const pool = try pool_mod.Pool.init(a, @max(1, @min(pool_mod.cpuCount(), 64) - 1));
    defer pool.deinit();
    const trunk_prep_pool = if (opts.double_buffer) try pool_mod.Pool.init(a, @max(1, @min(pool_mod.cpuCount(), 8) / 2)) else null;
    defer if (trunk_prep_pool) |tp| tp.deinit();
    var async_writer = convert.AsyncWriter.init(a, io, out);
    defer async_writer.deinit();
    var next_prewarm: ?*NextLayerPrewarm = null;
    defer if (next_prewarm) |pw| pw.deinit();
    var summary = Summary{};

    if (opts.resuming) {
        var check_buf: [64]u8 = undefined;
        for (layers) |layer| {
            _ = try drv.validateShardFile(a, io, out, try layerExpertsFile(&check_buf, layer));
            _ = try drv.validateShardFile(a, io, out, try layerTrunkFile(&check_buf, layer));
        }
        if (opts.only_layers == null) {
            if (cfg.n_mtp > 0 and cfg.dspark.block > 0) {
                for (0..cfg.n_mtp) |si| {
                    _ = try drv.validateShardFile(a, io, out, try stageExpertsFile(&check_buf, @intCast(si)));
                    _ = try drv.validateShardFile(a, io, out, try stageTrunkFile(&check_buf, @intCast(si)));
                }
            }
            _ = try drv.validateShardFile(a, io, out, globals_file);
        }
    }

    for (layers, 0..) |layer, li| {
        var eb: [64]u8 = undefined;
        var tb: [64]u8 = undefined;
        const ef = try layerExpertsFile(&eb, layer);
        const tf = try layerTrunkFile(&tb, layer);
        if (exists(io, out, ef) and exists(io, out, tf)) {
            summary.layers_reused += 1;
            continue;
        }
        var active_prewarm: ?*NextLayerPrewarm = null;
        if (next_prewarm) |pw| {
            next_prewarm = null;
            if (pw.layer == layer) {
                active_prewarm = pw;
            } else {
                pw.deinit();
            }
        }
        defer if (active_prewarm) |pw| pw.deinit();

        if (opts.double_buffer) {
            if (nextLayerNeedingExperts(io, out, layers, li + 1)) |next_l| {
                next_prewarm = try NextLayerPrewarm.init(a, io, out, &src, &cfg, &opts, &async_writer, next_l);
            }
        }
        const trailing_side: ?metal_search.Side = if (next_prewarm) |pw| pw.side() else null;

        const started = std.Io.Timestamp.now(io, .awake);
        var owned: ?[]convert.Class = null;
        defer if (owned) |c| freeClasses(a, c);
        const classes: []const convert.Class = if (opts.plan) |p| (p.classes(layer) orelse blk: {
            owned = try uniformClasses(a, cfg.experts, opts.rate);
            break :blk owned.?;
        }) else blk: {
            owned = try uniformClasses(a, cfg.experts, opts.rate);
            break :blk owned.?;
        };
        const perm = try rate_plan.permutation(a, classes);
        defer a.free(perm);
        const need_experts = !exists(io, out, ef);
        const need_trunk = !exists(io, out, tf);
        var trunk_prep: ?*TrunkPrepThread = null;
        defer if (trunk_prep) |tp| tp.deinit();
        if (opts.double_buffer and need_trunk) {
            const sums_path = try std.fmt.allocPrint(a, "{s}/trunk-{d:0>2}.safetensors", .{ opts.capture_dir, layer });
            defer a.free(sums_path);
            var pb: [32]u8 = undefined;
            const prefix = try std.fmt.bufPrint(&pb, "layers.{d}", .{layer});
            trunk_prep = try TrunkPrepThread.start(a, io, &src, trunk_prep_pool.?, &opts, prefix, sums_path, cfg.o_groups, perm);
        }
        if (opts.fisher_dir != null or opts.fisher_swiglu) {
            // Cold and single-buffer layers use the same Fisher loader. Start L+1 as soon
            // as L owns its inputs, without waiting for the trailing GPU side callback.
            if (need_experts) {
                if (active_prewarm == null) active_prewarm = try NextLayerPrewarm.init(a, io, out, &src, &cfg, &opts, if (opts.double_buffer) &async_writer else null, layer);
                try active_prewarm.?.ensureSession();
            }
            if (next_prewarm) |pw| _ = try NextLayerPrewarm.step(pw);
        }
        if (need_experts) {
            const stats = if (active_prewarm) |pw| blk: {
                const st_pw = try pw.finish(trailing_side);
                pw.deinit();
                active_prewarm = null;
                break :blk st_pw;
            } else blk: {
                var nest_buf: [64]u8 = undefined;
                const rows_path = try std.fmt.allocPrint(a, "{s}/mlp-in-{d:0>2}.bf16", .{ opts.capture_dir, layer });
                defer a.free(rows_path);
                const routes_path = try std.fmt.allocPrint(a, "{s}/route-{d:0>2}.u16", .{ opts.capture_dir, layer });
                defer a.free(routes_path);
                break :blk try convertExperts(a, io, out, &src, &cfg, &opts, .{
                    .rows_path = rows_path,
                    .routes_path = routes_path,
                    .layer = layer,
                    .stage = false,
                    .experts = cfg.experts,
                    .top_k = cfg.top_k,
                    .classes = classes,
                    .nest = try std.fmt.bufPrint(&nest_buf, "model.layers.{d}", .{layer}),
                    .file = ef,
                }, if (opts.double_buffer) &async_writer else null, trailing_side);
            };
            addStats(&summary, stats);
            sayStages(sink, "layer experts", layer, &stats.stages, seconds(started, io));
            say(sink, "layer {d}: {d} experts, identity Hessians gate/up {d}, down {d}", .{ layer, stats.experts, stats.gate_up_identity, stats.down_identity });
        }
        if (need_trunk) {
            const t0 = std.Io.Timestamp.now(io, .awake);
            var tw = TrunkWriter.init(a, &src, pool, &opts, opts.trunk_rate);
            defer tw.deinit();
            if (trunk_prep) |tp| {
                var pt = try tp.take();
                defer pt.deinit();
                try finishPreparedTrunk(&tw, &pt, trailing_side);
                try tw.flushAsync(&async_writer, tf);
            } else {
                const sums_path = try std.fmt.allocPrint(a, "{s}/trunk-{d:0>2}.safetensors", .{ opts.capture_dir, layer });
                defer a.free(sums_path);
                var sums = try Sums.open(a, io, sums_path);
                defer sums.deinit(a);
                var pb: [32]u8 = undefined;
                const prefix = try std.fmt.bufPrint(&pb, "layers.{d}", .{layer});
                try writeBlockTrunk(&tw, io, out, prefix, &sums, prefix, cfg.o_groups, perm, tf, null);
            }
            summary.trunk_identity += tw.identity;
            sayStages(sink, "layer trunk", layer, &tw.stages, seconds(t0, io));
        }
        summary.layers_written += 1;
        if (metal_ctx.default()) |mctx| mctx.drainPool() else |_| {}
    }
    try async_writer.wait();
    if (opts.only_layers != null) return summary;

    if (cfg.n_mtp > 0 and cfg.dspark.block > 0) try convertStages(a, io, &opts, &cfg, &src, out, pool, &summary, sink, if (opts.double_buffer) &async_writer else null);

    if (!exists(io, out, globals_file)) {
        const t0 = std.Io.Timestamp.now(io, .awake);
        var tw = TrunkWriter.init(a, &src, pool, &opts, head_rate);
        defer tw.deinit();
        const head_path = try std.fmt.allocPrint(a, "{s}/trunk-head.safetensors", .{opts.capture_dir});
        defer a.free(head_path);
        var sums = try Sums.open(a, io, head_path);
        defer sums.deinit(a);
        if (!try tw.linear("head", &sums, "head_in")) return error.HeadOffGrid;
        try writeEmbed(&tw);
        try tw.rest(null, isLayerOrStage);
        try tw.flush(io, out, globals_file);
        sayStages(sink, "globals", 0, &tw.stages, seconds(t0, io));
    }

    try writeIndex(a, io, &src, &opts, out);
    _ = try pack.copySidecars(a, io, src_dir, out);
    const source_config = try src_dir.readFileAlloc(io, "config.json", a, .limited(16 << 20));
    defer a.free(source_config);
    var widest = opts.rate;
    if (opts.plan) |p| widest.n = @max(widest.n, p.widest.n);
    widest.n = @max(widest.n, opts.drafter_experts_rate.n);
    var tok_buf: [24]u8 = undefined;
    const provenance = [_][2][]const u8{
        .{ "encoder", opts.version },
        .{ "calib_tokens", try std.fmt.bufPrint(&tok_buf, "{d}", .{tokens}) },
    };
    const trunk_widest = format.Rate{ .n = @max(head_rate.n, @max(opts.trunk_rate.n, opts.drafterTrunkRate().n)) };
    const config = try buildConfig(a, opts.expertDecode(), source_config, widest, trunk_widest, &provenance);
    defer a.free(config);
    try finalizePackConfig(io, out, config);
    return summary;
}

fn finalizePackConfig(io: std.Io, out: std.Io.Dir, config: []const u8) !void {
    try shard_mod.writeAtomicSynced(io, out, "config.json", config);
    out.deleteFile(io, progress_name) catch {};
    out.deleteTree(io, ".dspark") catch {};
}

/// The embedding as MLX's affine triple (row gather).
fn writeEmbed(tw: *TrunkWriter) !void {
    const loc = tw.src.tensors.get("embed.weight") orelse return error.SourceTensorMissing;
    if (!std.mem.eql(u8, loc.dtype, "BF16") or loc.shape.len != 2) return error.EmbedDtype;
    const rows = loc.shape[0];
    const cols = loc.shape[1];
    const elems = rows * cols;
    if (loc.end - loc.start != elems * @sizeOf(u16)) return error.TruncatedSafetensors;
    const raw = try tw.a.alloc(u16, elems);
    defer tw.a.free(raw);
    try tw.src.readRange(loc, 0, std.mem.sliceAsBytes(raw));
    var q = try affine.quantizeAffineBf16(tw.a, raw, rows, cols, tw.opts.embed_bits, embed_group);
    defer q.deinit(tw.a);
    try tw.builder.add("embed.weight", "U32", &.{ rows, q.w_cols }, std.mem.sliceAsBytes(q.weight));
    try tw.builder.add("embed.scales", "BF16", &.{ rows, q.s_cols }, std.mem.sliceAsBytes(q.scales));
    try tw.builder.add("embed.biases", "BF16", &.{ rows, q.s_cols }, std.mem.sliceAsBytes(q.biases));
    try tw.mark("embed.weight");
}

fn convertStages(a: std.mem.Allocator, io: std.Io, opts: *const Options, cfg: *const dsv_cfg.Config, src: *const source.SafetensorsSource, out: std.Io.Dir, pool: *pool_mod.Pool, summary: *Summary, sink: ?Sink, async_writer: ?*convert.AsyncWriter) !void {
    const dspark_dir = try std.fmt.allocPrint(a, "{s}/.dspark", .{opts.out_dir});
    defer a.free(dspark_dir);
    try io_util.makeDirPath(io, dspark_dir);
    var all_done = true;
    for (0..cfg.n_mtp) |si| {
        var eb: [64]u8 = undefined;
        var tb: [64]u8 = undefined;
        if (!exists(io, out, try stageExpertsFile(&eb, @intCast(si))) or !exists(io, out, try stageTrunkFile(&tb, @intCast(si)))) all_done = false;
    }
    if (all_done) return;
    {
        var dd = try std.Io.Dir.cwd().openDir(io, dspark_dir, .{});
        defer dd.close(io);
        if (!exists(io, dd, "done")) {
            const t0 = std.Io.Timestamp.now(io, .awake);
            try calibrateStages(a, io, opts, cfg, dspark_dir, sink);
            say(sink, "dspark calibration: {d:.1} s", .{seconds(t0, io)});
        }
    }
    const sums_path = try std.fmt.allocPrint(a, "{s}/sums.safetensors", .{dspark_dir});
    defer a.free(sums_path);
    var sums = try Sums.open(a, io, sums_path);
    defer sums.deinit(a);
    const classes = try uniformClasses(a, cfg.dspark.experts, opts.drafter_experts_rate);
    defer freeClasses(a, classes);
    for (0..cfg.n_mtp) |si| {
        const stage: u32 = @intCast(si);
        var eb: [64]u8 = undefined;
        var tb: [64]u8 = undefined;
        const ef = try stageExpertsFile(&eb, stage);
        const tf = try stageTrunkFile(&tb, stage);
        if (!exists(io, out, ef)) {
            const t0 = std.Io.Timestamp.now(io, .awake);
            var nest_buf: [32]u8 = undefined;
            const rows_path = try std.fmt.allocPrint(a, "{s}/ffn-in-{d}.bf16", .{ dspark_dir, si });
            defer a.free(rows_path);
            const routes_path = try std.fmt.allocPrint(a, "{s}/route-{d}.u16", .{ dspark_dir, si });
            defer a.free(routes_path);
            const stats = try convertExperts(a, io, out, src, cfg, opts, .{
                .rows_path = rows_path,
                .routes_path = routes_path,
                .layer = stage,
                .stage = true,
                .experts = cfg.dspark.experts,
                .top_k = cfg.dspark.top_k,
                .classes = classes,
                .nest = try std.fmt.bufPrint(&nest_buf, "mtp.{d}", .{si}),
                .file = ef,
            }, async_writer, null);
            addStats(summary, stats);
            sayStages(sink, "stage experts", si, &stats.stages, seconds(t0, io));
        }
        if (!exists(io, out, tf)) {
            const t0 = std.Io.Timestamp.now(io, .awake);
            var tw = TrunkWriter.init(a, src, pool, opts, opts.drafterTrunkRate());
            defer tw.deinit();
            var pb: [32]u8 = undefined;
            var sb: [32]u8 = undefined;
            const prefix = try std.fmt.bufPrint(&pb, "mtp.{d}", .{si});
            const sum_prefix = try std.fmt.bufPrint(&sb, "layers.{d}", .{cfg.layers + si});
            try writeBlockTrunk(&tw, io, out, prefix, &sums, sum_prefix, cfg.o_groups, classes[0].ids, tf, async_writer);
            summary.trunk_identity += tw.identity;
            sayStages(sink, "stage trunk", si, &tw.stages, seconds(t0, io));
        }
        summary.stages_written += 1;
        if (metal_ctx.default()) |mctx| mctx.drainPool() else |_| {}
    }
    if (async_writer) |aw| try aw.wait();
}

// ── tests ───────────────────────────────────────────────────────────────────────────────────────────

const testing = std.testing;

const tiny_tokenizer =
    \\{"pre_tokenizer":{"type":"ByteLevel"},"model":{"type":"BPE",
    \\ "vocab":{"a":0,"b":1,"c":2,"d":3},"merges":[]}}
;

/// The checkpoint's own files and a tokenizer, in a directory of their own.
fn stageTinySource(a: std.mem.Allocator, io: std.Io, dst: std.Io.Dir, src_dir: []const u8) !void {
    var src = try std.Io.Dir.openDirAbsolute(io, src_dir, .{ .iterate = true });
    defer src.close(io);
    var it = src.iterate();
    while (try it.next(io)) |entry| {
        if (entry.kind != .file) continue;
        const n = entry.name;
        const wanted = std.mem.eql(u8, n, "config.json") or std.mem.eql(u8, n, "engram_token_map.json") or std.mem.eql(u8, n, "model.safetensors.index.json") or
            (std.mem.startsWith(u8, n, "model-") and std.mem.endsWith(u8, n, ".safetensors"));
        if (!wanted) continue;
        const bytes = try src.readFileAlloc(io, n, a, .limited(64 << 20));
        defer a.free(bytes);
        try dst.writeFile(io, .{ .sub_path = n, .data = bytes });
    }
    try dst.writeFile(io, .{ .sub_path = "tokenizer_config.json", .data = "{}" });
    try dst.writeFile(io, .{ .sub_path = "tokenizer.json", .data = tiny_tokenizer });
}

/// The checkpoint (or pack) at `root` through the engine's one loader, its experts streamed.
fn loadTiny(a: std.mem.Allocator, io: std.Io, root: []const u8) !*host.kld.Loaded {
    const l = try a.create(host.kld.Loaded);
    errdefer a.destroy(l);
    var config = try host.model_parse.parseConfig(io, a, root);
    errdefer config.deinit(a);
    config.expert_streaming = true;
    config.expert_cache_bytes = 64 << 20;
    config.expert_source_dir = try a.dupe(u8, root);
    config.test_skip_warm = true;
    host.cooler_side.forTest(&config, true);
    l.* = .{ .allocator = a, .io = io, .config = config, .tok = try host.tokenizer.loadTokenizer(io, a, root), .chat_config = undefined, .weights = undefined, .xfm = undefined };
    errdefer l.tok.deinit();
    l.weights = try host.model_weights.loadWeightsForConfig(io, a, root, &l.config, false);
    errdefer l.weights.deinit();
    l.xfm = try host.trunk.Trunk.init(io, a, l.config, &l.weights);
    return l;
}

fn freeTiny(a: std.mem.Allocator, l: *host.kld.Loaded) void {
    l.xfm.deinit();
    l.weights.deinit();
    l.tok.deinit();
    l.config.deinit(a);
    a.destroy(l);
}

fn lastLogits(a: std.mem.Allocator, l: *host.kld.Loaded, ids: []const u32) ![]f32 {
    const m = host.dsv41_state.of(&l.xfm).model.?;
    const own = dsv.ownBegin(m);
    defer dsv.ownEnd(m, own);
    const lent = dsv.lendOwn(m);
    defer lent.end();
    const logits = try dsv.extend(m, ids, .last);
    defer cooler_ops.free(logits);
    try cooler_ops.eval(logits);
    const n = cooler_ops.size(logits);
    const data = cooler_ops.eng.data(f32, logits) orelse return error.CoolerDataNull;
    return a.dupe(f32, data[0..n]);
}

/// Every trellis bank of the shard `file` is `n` wide in its last axis and the shard stamps that rate as its `k`.
fn expectShardRate(a: std.mem.Allocator, io: std.Io, out_dir: []const u8, file: []const u8, rate: format.Rate) !void {
    const path = try std.fmt.allocPrint(a, "{s}/{s}", .{ out_dir, file });
    defer a.free(path);
    const raw = try a.alignedAlloc(u8, .of(u16), try fileSize(a, path));
    defer a.free(raw);
    {
        var f = try std.Io.Dir.cwd().openFile(io, path, .{});
        defer f.close(io);
        try pack.readAllChunked(f, io, raw, 0, pack.read_chunk);
    }
    var shard = try st.parse(a, raw);
    defer shard.deinit(a);
    var k_buf: [16]u8 = undefined;
    try testing.expectEqualStrings(rate.kText(&k_buf), shard.metadata.get("k").?);
    var banks: usize = 0;
    var it = shard.tensors.iterator();
    while (it.next()) |e| {
        if (!std.mem.endsWith(u8, e.key_ptr.*, ".trellis") and !std.mem.endsWith(u8, e.key_ptr.*, ".trellis_pm")) continue;
        banks += 1;
        try testing.expectEqual(@as(usize, rate.n), e.value_ptr.shape[e.value_ptr.shape.len - 1]);
    }
    try testing.expect(banks > 0);
}

const tile_page: usize = 16384;

/// A routed shard laid out as docs/pack-format.md#tile-order says: every trellis is `trellis_pm` `[E, OT/2, IT, 2, n]` on a
/// 16 KiB page of the file, the gaps are zero `__pad__.<stem>.<i>` tensors the index lists, the data starts on a page and the
/// shard stamps `tile_order`.
fn expectPairMajorShard(a: std.mem.Allocator, io: std.Io, out_dir: []const u8, file: []const u8, index: std.json.ObjectMap) !void {
    const path = try std.fmt.allocPrint(a, "{s}/{s}", .{ out_dir, file });
    defer a.free(path);
    const raw = try a.alignedAlloc(u8, .of(u16), try fileSize(a, path));
    defer a.free(raw);
    {
        var f = try std.Io.Dir.cwd().openFile(io, path, .{});
        defer f.close(io);
        try pack.readAllChunked(f, io, raw, 0, pack.read_chunk);
    }
    var shard = try st.parse(a, raw);
    defer shard.deinit(a);
    try testing.expectEqualStrings("pair_major", shard.metadata.get("tile_order").?);
    const stem = file[0 .. file.len - ".safetensors".len];
    var first: usize = raw.len;
    var pm: usize = 0;
    var pads: usize = 0;
    var it = shard.tensors.iterator();
    while (it.next()) |e| {
        const key = e.key_ptr.*;
        const view = e.value_ptr.*;
        const at = @intFromPtr(view.bytes.ptr) - @intFromPtr(raw.ptr);
        first = @min(first, at);
        if (std.mem.endsWith(u8, key, ".trellis")) return error.PackOrderTrellis;
        if (std.mem.startsWith(u8, key, "__pad__.")) {
            pads += 1;
            try testing.expect(std.mem.startsWith(u8, key["__pad__.".len..], stem));
            try testing.expectEqualStrings("U8", view.dtype);
            try testing.expect(view.shape.len == 1 and view.bytes.len > 0 and view.bytes.len < tile_page);
            for (view.bytes) |b| try testing.expectEqual(@as(u8, 0), b);
            try testing.expectEqualStrings(file, index.get("weight_map").?.object.get(key).?.string);
            continue;
        }
        if (!std.mem.endsWith(u8, key, ".trellis_pm")) continue;
        pm += 1;
        try testing.expect(view.shape.len == 5 and view.shape[3] == 2);
        try testing.expectEqual(@as(usize, 0), at % tile_page);
        try testing.expectEqualStrings(file, index.get("weight_map").?.object.get(key).?.string);
    }
    try testing.expect(pm > 0);
    try testing.expectEqual(@as(usize, 0), first % tile_page);
}

/// The shards of the tiny pack carry the recipe's rates, and `config.json` stamps the widest trunk rate.
fn expectTinyRates(a: std.mem.Allocator, io: std.Io, out_dir: []const u8, recipe: TinyRecipe) !void {
    const drafter = recipe.drafter orelse recipe.trunk;
    try expectShardRate(a, io, out_dir, "model-trunk-00.safetensors", recipe.trunk);
    try expectShardRate(a, io, out_dir, "model-mtp-trunk-0.safetensors", drafter);
    try expectShardRate(a, io, out_dir, "model-mtp-0.safetensors", recipe.drafter_experts);
    try expectShardRate(a, io, out_dir, globals_file, head_rate);
    const config_path = try std.fmt.allocPrint(a, "{s}/config.json", .{out_dir});
    defer a.free(config_path);
    const config = try readWhole(a, io, config_path);
    defer a.free(config);
    const parsed = try std.json.parseFromSlice(std.json.Value, a, config, .{});
    defer parsed.deinit();
    const widest = @max(head_rate.n, @max(recipe.trunk.n, drafter.n));
    try testing.expectEqual(@as(i64, widest / 16), parsed.value.object.get("trunk_quant").?.object.get("k").?.integer);
    try testing.expectEqualStrings("pair_major", parsed.value.object.get("expert_quant").?.object.get("tile_order").?.string);
    const index_path = try std.fmt.allocPrint(a, "{s}/model.safetensors.index.json", .{out_dir});
    defer a.free(index_path);
    const index_raw = try readWhole(a, io, index_path);
    defer a.free(index_raw);
    const index = try std.json.parseFromSlice(std.json.Value, a, index_raw, .{});
    defer index.deinit();
    for ([_][]const u8{ "model-layer-00.safetensors", "model-layer-07.safetensors", "model-mtp-0.safetensors", "model-mtp-2.safetensors" }) |file| {
        try expectPairMajorShard(a, io, out_dir, file, index.value.object);
    }
}

/// The three rates `bento pack` takes for a DeepSeek pack: the trunk, the DSpark trunk (null: the trunk's) and the
/// DSpark experts.
const TinyRecipe = struct {
    trunk: format.Rate = .{ .n = 64 },
    drafter: ?format.Rate = null,
    drafter_experts: format.Rate = .{ .n = 32 },
    /// Also convert into a second pack in two runs, the first cut after two layers and the second `--resume`, and require its files
    /// to equal the uninterrupted pack's.
    resumed: bool = false,
};

fn expectSamePack(a: std.mem.Allocator, io: std.Io, want_dir: []const u8, got_dir: []const u8) !void {
    var dir = try std.Io.Dir.openDirAbsolute(io, want_dir, .{ .iterate = true });
    defer dir.close(io);
    var files: usize = 0;
    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        if (entry.kind != .file or std.mem.startsWith(u8, entry.name, "convert-progress")) continue;
        const want_path = try std.fmt.allocPrint(a, "{s}/{s}", .{ want_dir, entry.name });
        defer a.free(want_path);
        const got_path = try std.fmt.allocPrint(a, "{s}/{s}", .{ got_dir, entry.name });
        defer a.free(got_path);
        const want = try readWhole(a, io, want_path);
        defer a.free(want);
        const got = try readWhole(a, io, got_path);
        defer a.free(got);
        try testing.expectEqualSlices(u8, want, got);
        files += 1;
    }
    try testing.expect(files > 20);
}

fn convertTiny(recipe: TinyRecipe) !void {
    const src_env = std.c.getenv("DSV41_STQ_SRC") orelse return error.SkipZigTest;
    if (metal_ctx.noGpuBackend()) return error.SkipZigTest;
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
    try tmp.dir.createDirPath(io, "src");
    {
        var d = try tmp.dir.openDir(io, "src", .{});
        defer d.close(io);
        try stageTinySource(a, io, d, std.mem.span(src_env));
    }
    const src_root = try std.fmt.allocPrint(a, "{s}/src", .{root});
    defer a.free(src_root);
    var cfg = try dsv_cfg.readFile(io, a, src_root);
    _ = &cfg;

    var prng = std.Random.DefaultPrng.init(11);
    var body: std.Io.Writer.Allocating = .init(a);
    defer body.deinit();
    for (0..6) |w| {
        try body.writer.print("{{\"id\":\"w{d}\",\"prompt_ids\":[", .{w});
        for (0..48) |k| try body.writer.print("{s}{d}", .{ if (k == 0) "" else ",", prng.random().uintLessThan(u32, cfg.vocab - 8) });
        try body.writer.writeAll("]}\n");
    }
    try tmp.dir.writeFile(io, .{ .sub_path = "prompts.jsonl", .data = body.written() });
    const prompts = try std.fmt.allocPrint(a, "{s}/prompts.jsonl", .{root});
    defer a.free(prompts);
    const cap_dir = try std.fmt.allocPrint(a, "{s}/cap", .{root});
    defer a.free(cap_dir);
    {
        const l = try loadTiny(a, io, src_root);
        defer freeTiny(a, l);
        var quiet: host.kld.Out = .{ .silent = true };
        try host.dsv41_kld_capture.runLoaded(a, io, l, .{ .command = .capture, .layer_major = true, .model_dir = src_root, .prompts = prompts, .out_dir = cap_dir, .tokens = 1, .no_template = true }, 3, 64, &quiet);
    }

    // Three rate groups per layer, so the router's group order differs from the source's.
    var plan_text: std.Io.Writer.Allocating = .init(a);
    defer plan_text.deinit();
    try plan_text.writer.print("{{\"format\":\"exls-rate-plan-1\",\"layers\":{{", .{});
    const gate_up = [_][]const u8{ "2", "1.5", "3", "2", "1.5", "3", "2", "1.5" };
    const down = [_][]const u8{ "2", "2", "4", "2", "2", "4", "2", "2" };
    for (0..cfg.layers) |li| {
        try plan_text.writer.print("{s}\"{d}\":{{\"gate_up\":[", .{ if (li == 0) "" else ",", li });
        for (0..cfg.experts) |e| try plan_text.writer.print("{s}{s}", .{ if (e == 0) "" else ",", gate_up[e % gate_up.len] });
        try plan_text.writer.writeAll("],\"down\":[");
        for (0..cfg.experts) |e| try plan_text.writer.print("{s}{s}", .{ if (e == 0) "" else ",", down[e % down.len] });
        try plan_text.writer.writeAll("]}");
    }
    try plan_text.writer.writeAll("}}");
    var plan = try rate_plan.parse(a, plan_text.written(), cfg.experts, cfg.layers);
    defer plan.deinit();

    const kept = std.c.getenv("SUSHI_DSV41_CONVERT_OUT");
    const out_dir = if (kept) |k| try a.dupe(u8, std.mem.span(k)) else try std.fmt.allocPrint(a, "{s}/pack", .{root});
    defer a.free(out_dir);
    const calib = try std.fmt.allocPrint(a, "{s}/calib", .{cap_dir});
    defer a.free(calib);
    const summary = try run(a, io, .{
        .model_dir = src_root,
        .out_dir = out_dir,
        .capture_dir = calib,
        .rate = .{ .n = 32 },
        .plan = &plan,
        .min_rows = 1,
        .version = "test",
        .anchor_stride = 3,
        .anchor_batch = 8,
        .trunk_rate = recipe.trunk,
        .drafter_rate = recipe.drafter,
        .drafter_experts_rate = recipe.drafter_experts,
    }, null);
    try testing.expectEqual(@as(usize, cfg.layers), summary.layers_written);
    try expectTinyRates(a, io, out_dir, recipe);
    {
        var finished_dir = try std.Io.Dir.cwd().openDir(io, out_dir, .{});
        defer finished_dir.close(io);
        try expectError(error.FileNotFound, finished_dir.access(io, ".dspark", .{}));
    }
    if (recipe.resumed) {
        const out2 = try std.fmt.allocPrint(a, "{s}/pack-resumed", .{root});
        defer a.free(out2);
        const cut = [_]u32{ 0, 4 };
        const again: Options = .{ .model_dir = src_root, .out_dir = out2, .capture_dir = calib, .rate = .{ .n = 32 }, .plan = &plan, .min_rows = 1, .version = "test", .anchor_stride = 3, .anchor_batch = 8, .trunk_rate = recipe.trunk, .drafter_rate = recipe.drafter, .drafter_experts_rate = recipe.drafter_experts };
        var first = again;
        first.only_layers = &cut;
        _ = try run(a, io, first, null);
        var second = again;
        second.resuming = true;
        const rest = try run(a, io, second, null);
        try testing.expectEqual(@as(usize, cut.len), rest.layers_reused);
        try expectSamePack(a, io, out_dir, out2);
    }
    try testing.expectEqual(@as(usize, cfg.n_mtp), summary.stages_written);
    try testing.expectEqual(@as(usize, 0), summary.trunk_identity);

    // A rerun into the finished pack is refused and leaves it as it is.
    try expectError(error.ResumePackComplete, run(a, io, .{ .model_dir = src_root, .out_dir = out_dir, .capture_dir = calib, .rate = .{ .n = 32 }, .plan = &plan, .min_rows = 1, .version = "test", .resuming = true, .anchor_stride = 3, .anchor_batch = 8, .trunk_rate = recipe.trunk, .drafter_rate = recipe.drafter, .drafter_experts_rate = recipe.drafter_experts }, null));

    const ids = [_]u32{ 3, 17, 42, 9, 100, 5, 77, 31, 64, 12, 8, 150 };
    const want = blk: {
        const l = try loadTiny(a, io, src_root);
        defer freeTiny(a, l);
        break :blk try lastLogits(a, l, &ids);
    };
    defer a.free(want);
    const l = try loadTiny(a, io, out_dir);
    defer freeTiny(a, l);
    const dcfg = l.config.ownConfig(host.dsv41_config.Config).?;
    try testing.expect(dcfg.expert_dec != null and dcfg.trunk_dec != null);
    const got = try lastLogits(a, l, &ids);
    defer a.free(got);
    try testing.expectEqual(want.len, got.len);
    for (got) |v| try testing.expect(std.math.isFinite(v));
    if (kept != null) {
        const link = try std.fmt.allocPrintSentinel(a, "{s}/source", .{out_dir}, 0);
        defer a.free(link);
        const target = try std.fmt.allocPrintSentinel(a, "{s}", .{std.mem.span(src_env)}, 0);
        defer a.free(target);
        _ = std.c.unlink(link.ptr);
        _ = std.c.symlink(target.ptr, link.ptr);
        // The serving parity tests read the fixture beside the pack.
        for ([_][]const u8{ "fixture.safetensors", "fixture_noqat.safetensors", "qat.safetensors" }) |name| {
            const fx_link = try std.fmt.allocPrintSentinel(a, "{s}/{s}", .{ out_dir, name }, 0);
            defer a.free(fx_link);
            const fx_target = try std.fmt.allocPrintSentinel(a, "{s}/{s}", .{ std.mem.span(src_env), name }, 0);
            defer a.free(fx_target);
            _ = std.c.unlink(fx_link.ptr);
            _ = std.c.symlink(fx_target.ptr, fx_link.ptr);
        }
    }
}

test "dsv41 convert: a tiny checkpoint's layer-major capture converts end to end into a pack the engine serves (DSV41_STQ_SRC)" {
    try convertTiny(.{});
}

test "dsv41 convert: the trunk, DSpark trunk and DSpark expert rates a run names are the rates its shards stamp and the engine serves (DSV41_STQ_SRC)" {
    try convertTiny(.{ .trunk = .{ .n = 80 }, .drafter = .{ .n = 96 }, .drafter_experts = .{ .n = 40 } });
}

test "dsv41 convert: a stopped run resumed writes the pack an uninterrupted run writes (DSV41_STQ_SRC)" {
    try convertTiny(.{ .resumed = true });
}

test "dsv41 convert: a DSpark trunk with no rate of its own is written at the trunk's (DSV41_STQ_SRC)" {
    try convertTiny(.{ .trunk = .{ .n = 80 } });
}

// `DSV41_RT_PACK` (a pack with `model-layer-LL.safetensors`), `DSV41_RT_SRC` (its source checkpoint), `DSV41_RT_PLAN`
// (the rate plan it was converted with), `DSV41_RT_CAPTURE` (the capture's calib dir) and `DSV41_RT_LAYER`: a real
// layer's banks decode through the engine's reconstruction to the source weights, per rate group.
test "dsv41 convert: a real layer shard decodes to its source weights and keeps the routed rows' outputs (DSV41_RT_PACK)" {
    const pack_env = std.c.getenv("DSV41_RT_PACK") orelse return error.SkipZigTest;
    const src_env = std.c.getenv("DSV41_RT_SRC") orelse return error.SkipZigTest;
    const plan_env = std.c.getenv("DSV41_RT_PLAN") orelse return error.SkipZigTest;
    const calib_env = std.c.getenv("DSV41_RT_CAPTURE") orelse return error.SkipZigTest;
    const layer: u32 = if (std.c.getenv("DSV41_RT_LAYER")) |l| try std.fmt.parseInt(u32, std.mem.span(l), 10) else 0;
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const cwd = std.Io.Dir.cwd();
    const report = std.c.getenv("SUSHI_DSV41_RT_REPORT") != null;

    var src_dir = try cwd.openDir(io, std.mem.span(src_env), .{ .iterate = true });
    defer src_dir.close(io);
    var src = try source.SafetensorsSource.open(a, io, src_dir);
    defer src.deinit();
    const plan_text = try readWhole(a, io, std.mem.span(plan_env));
    defer a.free(plan_text);
    var plan = try rate_plan.parse(a, plan_text, 384, 40);
    defer plan.deinit();
    const classes = plan.classes(layer) orelse return error.SkipZigTest;

    var name_buf: [64]u8 = undefined;
    const shard_path = try std.fmt.allocPrint(a, "{s}/{s}", .{ std.mem.span(pack_env), try layerExpertsFile(&name_buf, layer) });
    defer a.free(shard_path);
    const shard_len = try fileSize(a, shard_path);
    const raw = try a.alignedAlloc(u8, .of(u16), shard_len);
    defer a.free(raw);
    {
        var f = try cwd.openFile(io, shard_path, .{});
        defer f.close(io);
        try pack.readAllChunked(f, io, raw, 0, pack.read_chunk);
    }
    var file = try st.parse(a, raw);
    defer file.deinit(a);

    const hidden: usize = 5120;
    const inter: usize = 2304;
    // The first routed rows of the capture, for the output-space error of gate and up.
    const sample_tokens: usize = 8192;
    const calib = std.mem.span(calib_env);
    const routes_path = try std.fmt.allocPrint(a, "{s}/route-{d:0>2}.u16", .{ calib, layer });
    defer a.free(routes_path);
    const rows_path = try std.fmt.allocPrint(a, "{s}/mlp-in-{d:0>2}.bf16", .{ calib, layer });
    defer a.free(rows_path);
    const ids = try readRoutes(a, io, routes_path, 384);
    defer a.free(ids);
    const x_bf16 = try a.alloc(u16, sample_tokens * hidden);
    defer a.free(x_bf16);
    {
        var f = try cwd.openFile(io, rows_path, .{});
        defer f.close(io);
        try pack.readAllChunked(f, io, std.mem.sliceAsBytes(x_bf16), 0, pack.read_chunk);
    }

    const weight = try a.alloc(f32, hidden * inter);
    defer a.free(weight);
    const decoded = try a.alloc(u16, hidden * inter);
    defer a.free(decoded);
    const xf = try a.alloc(f32, hidden);
    defer a.free(xf);
    const y_src = try a.alloc(f32, inter);
    defer a.free(y_src);
    const y_err = try a.alloc(f32, inter);
    defer a.free(y_err);
    for (classes, 0..) |cls, g| {
        const picks = [_]usize{ 0, cls.ids.len / 2, cls.ids.len - 1 };
        for (picks) |local| {
            const e = cls.ids[local];
            for ([_]source.ProjRole{ .gate, .up, .down }) |role| {
                const in: usize = if (role == .down) inter else hidden;
                const out: usize = if (role == .down) hidden else inter;
                const rate = if (role == .down) cls.down else cls.gate_up;
                const tiles = (in / 16) * (out / 16) * rate.n;
                var key: [160]u8 = undefined;
                const trellis = st.slice(u16, file.tensors.get(try std.fmt.bufPrint(&key, "model.layers.{d}.mlp.switch_mlp.{s}.g{d}.trellis", .{ layer, role.suffix(), g })) orelse return error.MissingTensor);
                const suh = st.slice(u16, file.tensors.get(try std.fmt.bufPrint(&key, "model.layers.{d}.mlp.switch_mlp.{s}.g{d}.suh", .{ layer, role.suffix(), g })) orelse return error.MissingTensor);
                const svh = st.slice(u16, file.tensors.get(try std.fmt.bufPrint(&key, "model.layers.{d}.mlp.switch_mlp.{s}.g{d}.svh", .{ layer, role.suffix(), g })) orelse return error.MissingTensor);
                try src.readExpertPublic(a, .deepseek_v41, layer, false, role, e, in, out, weight);
                try format.reconstructPublic(a, trellis[local * tiles ..][0..tiles], suh[local * in ..][0..in], svh[local * out ..][0..out], in, out, rate, expert_dec, decoded);
                var num: f64 = 0;
                var den: f64 = 0;
                for (weight, decoded) |w, bits| {
                    const d = @as(f64, format.f16BitsToF32(bits)) - w;
                    num += d * d;
                    den += @as(f64, w) * w;
                }
                const rel = @sqrt(num / den);
                // Output space (gate, up): the error of the routed rows' projections over their size.
                var out_num: f64 = 0;
                var out_den: f64 = 0;
                var used: usize = 0;
                if (role != .down) {
                    for (0..sample_tokens) |t| {
                        var routed = false;
                        for (ids[t * 6 ..][0..6]) |id| routed = routed or @as(u32, @intCast(id)) == e;
                        if (!routed or used >= 64) continue;
                        used += 1;
                        for (xf, x_bf16[t * hidden ..][0..hidden]) |*o, b| o.* = @bitCast(@as(u32, b) << 16);
                        @memset(y_src, 0);
                        @memset(y_err, 0);
                        for (xf, 0..) |xi, i| {
                            if (xi == 0) continue;
                            const wrow = weight[i * out ..][0..out];
                            const drow = decoded[i * out ..][0..out];
                            for (wrow, drow, y_src, y_err) |w, dbits, *ys, *ye| {
                                ys.* += xi * w;
                                ye.* += xi * (format.f16BitsToF32(dbits) - w);
                            }
                        }
                        for (y_src, y_err) |ys, ye| {
                            out_den += @as(f64, ys) * ys;
                            out_num += @as(f64, ye) * ye;
                        }
                    }
                }
                const out_rel = if (out_den > 0) @sqrt(out_num / out_den) else 0;
                if (report) std.debug.print("rt layer {d} group {d} (gate_up n{d}, down n{d}) expert {d} {s}: weight rel {d:.4}, output rel {d:.4} over {d} rows\n", .{ layer, g, cls.gate_up.n, cls.down.n, e, role.suffix(), rel, out_rel, used });
                // White-noise K1.5 on N(0,1) is 0.37 relative; LDLQ trades weight error for output error.
                try testing.expect(rel < 0.9);
                try testing.expect(out_rel < 0.6);
            }
        }
    }
}

test "encoder v41: --resume into a missing, empty, or stateless --out refuses with ResumeNothingToResume and leaves completed packs untouched" {
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "src");
    try tmp.dir.createDirPath(io, "calib");
    var src_dir = try tmp.dir.openDir(io, "src", .{});
    defer src_dir.close(io);
    try src_dir.writeFile(io, .{ .sub_path = "config.json", .data = dsv_cfg.release_config });
    var sb = pack.ShardBuilder.init(a);
    defer sb.deinit();
    const dummy: [16]u8 = @splat(0);
    try sb.add("embed.weight", "BF16", &.{ 2, 4 }, &dummy);
    try sb.flush(io, src_dir, "model.safetensors", &.{});
    try tmp.dir.writeFile(io, .{ .sub_path = "calib/route-00.u16", .data = &dummy });

    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
    const model_dir = try std.fmt.allocPrint(a, "{s}/src", .{root});
    defer a.free(model_dir);
    const calib_dir = try std.fmt.allocPrint(a, "{s}/calib", .{root});
    defer a.free(calib_dir);

    const missing = try std.fmt.allocPrint(a, "{s}/missing", .{root});
    defer a.free(missing);
    const base_opts: Options = .{ .model_dir = model_dir, .out_dir = missing, .capture_dir = calib_dir, .rate = .{ .n = 32 }, .version = "test", .resuming = true };
    try expectError(error.ResumeNothingToResume, run(a, io, base_opts, null));
    try expectError(error.FileNotFound, tmp.dir.access(io, "missing", .{}));

    try tmp.dir.createDirPath(io, "empty");
    const empty_out = try std.fmt.allocPrint(a, "{s}/empty", .{root});
    defer a.free(empty_out);
    var empty_opts = base_opts;
    empty_opts.out_dir = empty_out;
    try expectError(error.ResumeNothingToResume, run(a, io, empty_opts, null));
    try expectError(error.FileNotFound, tmp.dir.access(io, "empty/" ++ progress_name, .{}));

    try tmp.dir.createDirPath(io, "stray");
    try tmp.dir.writeFile(io, .{ .sub_path = "stray/notes.txt", .data = "x" });
    const stray_out = try std.fmt.allocPrint(a, "{s}/stray", .{root});
    defer a.free(stray_out);
    var stray_opts = base_opts;
    stray_opts.out_dir = stray_out;
    try expectError(error.ResumeNothingToResume, run(a, io, stray_opts, null));
    try expectError(error.FileNotFound, tmp.dir.access(io, "stray/" ++ progress_name, .{}));

    try tmp.dir.createDirPath(io, "done");
    try tmp.dir.writeFile(io, .{ .sub_path = "done/config.json", .data = "{}" });
    const done_out = try std.fmt.allocPrint(a, "{s}/done", .{root});
    defer a.free(done_out);
    var done_opts = base_opts;
    done_opts.out_dir = done_out;
    try expectError(error.ResumePackComplete, run(a, io, done_opts, null));
    try expectError(error.FileNotFound, tmp.dir.access(io, "done/" ++ progress_name, .{}));

    // Regression: --resume refuses a truncated shard whose on-disk payload is shorter than data_offsets.
    try tmp.dir.createDirPath(io, "trunc");
    var trunc_dir = try tmp.dir.openDir(io, "trunc", .{});
    defer trunc_dir.close(io);
    const trunc_out = try std.fmt.allocPrint(a, "{s}/trunc", .{root});
    defer a.free(trunc_out);
    var trunc_opts = base_opts;
    trunc_opts.out_dir = trunc_out;
    const cfg = try dsv_cfg.readFile(io, a, model_dir);
    const route0_path = try std.fmt.allocPrint(a, "{s}/route-00.u16", .{calib_dir});
    defer a.free(route0_path);
    const tok_count = (try fileSize(a, route0_path)) / (2 * cfg.top_k);
    const pk = try policyKey(a, &trunc_opts, tok_count);
    defer a.free(pk);
    try trunc_dir.writeFile(io, .{ .sub_path = progress_name, .data = pk });
    var tb = pack.ShardBuilder.init(a);
    defer tb.deinit();
    try tb.add("layers.0.norm.weight", "BF16", &.{ 4, 2 }, &dummy);
    try tb.flush(io, trunc_dir, "model-trunk-00.safetensors", &.{});
    const full = try trunc_dir.readFileAlloc(io, "model-trunk-00.safetensors", a, .limited(1 << 20));
    defer a.free(full);
    try trunc_dir.writeFile(io, .{ .sub_path = "model-trunk-00.safetensors", .data = full[0 .. full.len - 1] });
    try expectError(error.TruncatedSafetensors, run(a, io, trunc_opts, null));
}

test "encoder v41: post-config.json finalization removes .dspark and progress file and preserves them on write failure" {
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    // If writing .config.json.tmp fails (here blocked by a directory at that path), both .dspark/ and
    // convert-progress.json must remain intact so --resume still works.
    try tmp.dir.createDirPath(io, "fail/.dspark");
    try tmp.dir.createDirPath(io, "fail/.config.json.tmp");
    try tmp.dir.writeFile(io, .{ .sub_path = "fail/" ++ progress_name, .data = "policy" });
    try tmp.dir.writeFile(io, .{ .sub_path = "fail/.dspark/done", .data = "ok" });
    try tmp.dir.writeFile(io, .{ .sub_path = "fail/.dspark/sums.safetensors", .data = "data" });
    var fail_dir = try tmp.dir.openDir(io, "fail", .{ .iterate = true });
    defer fail_dir.close(io);
    try expectError(error.IsDir, finalizePackConfig(io, fail_dir, "{\"ok\":true}"));
    try testing.expect(exists(io, fail_dir, progress_name));
    try testing.expect(exists(io, fail_dir, ".dspark/done"));
    try testing.expect(!exists(io, fail_dir, "config.json"));

    // Once config.json writes and renames cleanly, .dspark/ and convert-progress.json are deleted.
    try tmp.dir.createDirPath(io, "ok/.dspark");
    try tmp.dir.writeFile(io, .{ .sub_path = "ok/" ++ progress_name, .data = "policy" });
    try tmp.dir.writeFile(io, .{ .sub_path = "ok/.dspark/done", .data = "ok" });
    try tmp.dir.writeFile(io, .{ .sub_path = "ok/.dspark/ffn-in-0.bf16", .data = "rows" });
    var ok_dir = try tmp.dir.openDir(io, "ok", .{ .iterate = true });
    defer ok_dir.close(io);
    try finalizePackConfig(io, ok_dir, "{\"model_type\":\"deepseek_v41\"}");
    const written = try ok_dir.readFileAlloc(io, "config.json", a, .limited(1 << 20));
    defer a.free(written);
    try testing.expectEqualStrings("{\"model_type\":\"deepseek_v41\"}", written);
    try testing.expect(!exists(io, ok_dir, progress_name));
    try expectError(error.FileNotFound, ok_dir.access(io, ".dspark", .{}));
    // config.json is published atomically: its staging temp never survives.
    try expectError(error.FileNotFound, ok_dir.access(io, ".config.json.tmp", .{}));

    // Clean finalization when .dspark was never created (e.g. n_mtp == 0) also succeeds.
    try tmp.dir.createDirPath(io, "no-dspark");
    var no_dspark_dir = try tmp.dir.openDir(io, "no-dspark", .{ .iterate = true });
    defer no_dspark_dir.close(io);
    try finalizePackConfig(io, no_dspark_dir, "{\"ok\":true}");
    try testing.expect(exists(io, no_dspark_dir, "config.json"));
}

test "encoder v41: writeIndex includes cloned Engram table bytes in metadata.total_size" {
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "src");
    try tmp.dir.createDirPath(io, "out");
    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = root_buf[0..try tmp.dir.realPath(io, &root_buf)];
    const src_path = try std.fmt.allocPrint(a, "{s}/src", .{root});
    defer a.free(src_path);
    const out_path = try std.fmt.allocPrint(a, "{s}/out", .{root});
    defer a.free(out_path);

    var src_dir = try tmp.dir.openDir(io, "src", .{ .iterate = true });
    defer src_dir.close(io);
    var out_dir = try tmp.dir.openDir(io, "out", .{ .iterate = true });
    defer out_dir.close(io);

    // Source shard holds an Engram embedding table (8*16*2 = 256 bytes) plus a non-Engram tensor.
    var sb = pack.ShardBuilder.init(a);
    defer sb.deinit();
    const engram_bytes: [256]u8 = @splat(0x11);
    const other_bytes: [128]u8 = @splat(0x22);
    try sb.add("layers.0.engram.embed.weight", "BF16", &.{ 8, 16 }, &engram_bytes);
    try sb.add("layers.0.norm.weight", "BF16", &.{64}, &other_bytes);
    try sb.flush(io, src_dir, "model.safetensors", &.{});

    // Output dir holds one packed trunk shard (64 bytes).
    var ob = pack.ShardBuilder.init(a);
    defer ob.deinit();
    const trunk_bytes: [64]u8 = @splat(0x33);
    try ob.add("layers.0.norm.weight", "BF16", &.{32}, &trunk_bytes);
    try ob.flush(io, out_dir, "model-trunk-00.safetensors", &.{});

    var src = try source.SafetensorsSource.open(a, io, src_dir);
    defer src.deinit();
    const opts = Options{
        .model_dir = src_path,
        .capture_dir = "",
        .out_dir = out_path,
        .rate = .{ .n = 64 },
        .version = "test",
    };
    try writeIndex(a, io, &src, &opts, out_dir);

    const raw = try out_dir.readFileAlloc(io, "model.safetensors.index.json", a, .limited(1 << 20));
    defer a.free(raw);
    const parsed = try std.json.parseFromSlice(std.json.Value, a, raw, .{});
    defer parsed.deinit();
    const total = parsed.value.object.get("metadata").?.object.get("total_size").?.integer;
    try testing.expectEqual(@as(i64, 64 + 256), total);
    const wm = parsed.value.object.get("weight_map").?.object;
    try testing.expectEqualStrings("engram-model.safetensors", wm.get("layers.0.engram.embed.weight").?.string);
    // Both the index and the Engram clone are published atomically: no staging temp survives.
    try expectError(error.FileNotFound, out_dir.access(io, ".model.safetensors.index.json.tmp", .{}));
    try expectError(error.FileNotFound, out_dir.access(io, ".engram-model.safetensors.tmp", .{}));
}

test "encoder v41: cloneEngram publishes engram shards through a synced temp file and leaves no .tmp behind" {
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "src");
    try tmp.dir.createDirPath(io, "out");
    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = root_buf[0..try tmp.dir.realPath(io, &root_buf)];
    const src_path = try std.fmt.allocPrint(a, "{s}/src", .{root});
    defer a.free(src_path);
    const out_path = try std.fmt.allocPrint(a, "{s}/out", .{root});
    defer a.free(out_path);

    var src_dir = try tmp.dir.openDir(io, "src", .{ .iterate = true });
    defer src_dir.close(io);
    var out_dir = try tmp.dir.openDir(io, "out", .{ .iterate = true });
    defer out_dir.close(io);

    var sb = pack.ShardBuilder.init(a);
    defer sb.deinit();
    const engram_bytes: [256]u8 = @splat(0x11);
    try sb.add("layers.0.engram.embed.weight", "BF16", &.{ 8, 16 }, &engram_bytes);
    try sb.flush(io, src_dir, "model.safetensors", &.{});

    var src = try source.SafetensorsSource.open(a, io, src_dir);
    defer src.deinit();
    const opts = Options{ .model_dir = src_path, .capture_dir = "", .out_dir = out_path, .rate = .{ .n = 64 }, .version = "test" };

    // A leftover staging temp from an interrupted run is overwritten cleanly.
    try out_dir.writeFile(io, .{ .sub_path = ".engram-model.safetensors.tmp", .data = "STALE_TMP" });

    var entries = std.ArrayList(pack.IndexEntry).empty;
    defer {
        for (entries.items) |e| {
            a.free(e.tensor);
            a.free(e.file);
        }
        entries.deinit(a);
    }
    try testing.expectEqual(@as(u64, 256), try cloneEngram(a, io, &src, &opts, out_dir, &entries));
    try testing.expectEqual(@as(usize, 1), entries.items.len);
    try testing.expectEqualStrings("layers.0.engram.embed.weight", entries.items[0].tensor);
    try testing.expectEqualStrings("engram-model.safetensors", entries.items[0].file);

    // The published shard is the source shard byte for byte, and no staging temp survives.
    const published = try out_dir.readFileAlloc(io, "engram-model.safetensors", a, .limited(1 << 20));
    defer a.free(published);
    const original = try src_dir.readFileAlloc(io, "model.safetensors", a, .limited(1 << 20));
    defer a.free(original);
    try testing.expectEqualSlices(u8, original, published);
    try expectError(error.FileNotFound, out_dir.access(io, ".engram-model.safetensors.tmp", .{}));

    // A resumed run reuses the published shard instead of cloning over it.
    try out_dir.writeFile(io, .{ .sub_path = "engram-model.safetensors", .data = "KEPT" });
    try testing.expectEqual(@as(u64, 256), try cloneEngram(a, io, &src, &opts, out_dir, &entries));
    const kept = try out_dir.readFileAlloc(io, "engram-model.safetensors", a, .limited(1024));
    defer a.free(kept);
    try testing.expectEqualStrings("KEPT", kept);
}

test "encoder v41: cloneEngram unwinds cleanly with zero leaks on OOM" {
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "src");
    try tmp.dir.createDirPath(io, "out");
    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = root_buf[0..try tmp.dir.realPath(io, &root_buf)];
    const src_path = try std.fmt.allocPrint(a, "{s}/src", .{root});
    defer a.free(src_path);
    const out_path = try std.fmt.allocPrint(a, "{s}/out", .{root});
    defer a.free(out_path);

    var src_dir = try tmp.dir.openDir(io, "src", .{ .iterate = true });
    defer src_dir.close(io);
    var out_dir = try tmp.dir.openDir(io, "out", .{ .iterate = true });
    defer out_dir.close(io);

    var sb = pack.ShardBuilder.init(a);
    defer sb.deinit();
    const engram_bytes: [256]u8 = @splat(0x11);
    try sb.add("layers.0.engram.embed.weight", "BF16", &.{ 8, 16 }, &engram_bytes);
    try sb.add("layers.1.engram.embed.weight", "BF16", &.{ 8, 16 }, &engram_bytes);
    try sb.flush(io, src_dir, "model.safetensors", &.{});

    var src = try source.SafetensorsSource.open(a, io, src_dir);
    defer src.deinit();
    const opts = Options{ .model_dir = src_path, .capture_dir = "", .out_dir = out_path, .rate = .{ .n = 64 }, .version = "test" };

    const Run = struct {
        fn call(alloc: std.mem.Allocator, io_arg: std.Io, src_arg: *const source.SafetensorsSource, opts_arg: *const Options, out_arg: std.Io.Dir) !void {
            out_arg.deleteFile(io_arg, "engram-model.safetensors") catch {};
            var entries = std.ArrayList(pack.IndexEntry).empty;
            defer {
                for (entries.items) |e| {
                    alloc.free(e.tensor);
                    alloc.free(e.file);
                }
                entries.deinit(alloc);
            }
            const total = try cloneEngram(alloc, io_arg, src_arg, opts_arg, out_arg, &entries);
            try testing.expectEqual(@as(u64, 512), total);
            try testing.expectEqual(@as(usize, 2), entries.items.len);
        }
    };
    try testing.checkAllAllocationFailures(a, Run.call, .{ io, @as(*const source.SafetensorsSource, &src), &opts, out_dir });
}

test "encoder v41: Sums.get rejects mismatched Gram dtype, length, rows dtype/length, and negative rows" {
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = root_buf[0..try tmp.dir.realPath(io, &root_buf)];

    var sb = pack.ShardBuilder.init(a);
    defer sb.deinit();
    const ok_gram = [_]f32{ 1, 0, 0, 1 };
    const ok_rows: i64 = 128;
    const neg_rows: i64 = -1;
    const bad_rows_i32: i32 = 128;
    const bf16_gram = [_]u16{ 0x3f80, 0, 0, 0x3f80 };

    try sb.add("good", "F32", &.{ 2, 2 }, std.mem.sliceAsBytes(&ok_gram));
    try sb.add("good.rows", "I64", &.{1}, std.mem.asBytes(&ok_rows));

    try sb.add("bad_dtype", "BF16", &.{ 2, 2 }, std.mem.sliceAsBytes(&bf16_gram));
    try sb.add("bad_dtype.rows", "I64", &.{1}, std.mem.asBytes(&ok_rows));

    try sb.add("short_gram", "F32", &.{2}, std.mem.sliceAsBytes(ok_gram[0..2]));
    try sb.add("short_gram.rows", "I64", &.{1}, std.mem.asBytes(&ok_rows));

    try sb.add("bad_rows_dtype", "F32", &.{ 2, 2 }, std.mem.sliceAsBytes(&ok_gram));
    try sb.add("bad_rows_dtype.rows", "I32", &.{1}, std.mem.asBytes(&bad_rows_i32));

    try sb.add("neg_rows", "F32", &.{ 2, 2 }, std.mem.sliceAsBytes(&ok_gram));
    try sb.add("neg_rows.rows", "I64", &.{1}, std.mem.asBytes(&neg_rows));

    try sb.add("missing_rows", "F32", &.{ 2, 2 }, std.mem.sliceAsBytes(&ok_gram));

    try sb.flush(io, tmp.dir, "sums.safetensors", &.{});
    const path = try std.fmt.allocPrint(a, "{s}/sums.safetensors", .{root});
    defer a.free(path);
    var sums = try Sums.open(a, io, path);
    defer sums.deinit(a);

    const g = (try sums.get("good", 4)).?;
    try testing.expectEqual(@as(u64, 128), g.rows);
    try testing.expectEqualSlices(f32, &ok_gram, g.gram);
    try testing.expectEqual(@as(?@TypeOf(g), null), try sums.get("absent", 4));

    try expectError(error.CaptureSumShape, sums.get("good", 9));
    try expectError(error.CaptureSumShape, sums.get("bad_dtype", 4));
    try expectError(error.CaptureSumShape, sums.get("short_gram", 4));
    try expectError(error.CaptureSumShape, sums.get("bad_rows_dtype", 4));
    try expectError(error.CaptureSumShape, sums.get("neg_rows", 4));
    try expectError(error.CaptureSumShape, sums.get("missing_rows", 4));
}

test "encoder v41: convertExperts rejects route count not divisible by top_k" {
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    // 3 u16 route IDs (6 bytes) with top_k = 2 -> ids.len % top_k != 0.
    try tmp.dir.writeFile(io, .{ .sub_path = "route-00.u16", .data = &.{ 0, 0, 1, 0, 2, 0 } });
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_path = pbuf[0..try tmp.dir.realPath(io, &pbuf)];
    const routes_path = try std.fmt.allocPrint(a, "{s}/route-00.u16", .{dir_path});
    defer a.free(routes_path);
    const cfg: dsv_cfg.Config = .{ .dim = 128, .moe_inter = 128 };
    const opts: Options = .{
        .model_dir = dir_path,
        .out_dir = dir_path,
        .capture_dir = dir_path,
        .rate = .{ .n = 32 },
        .version = "test",
    };
    const unit: ExpertUnit = .{
        .rows_path = "",
        .routes_path = routes_path,
        .layer = 0,
        .stage = false,
        .experts = 4,
        .top_k = 2,
        .classes = &.{},
        .nest = "layers.0",
        .file = "unused.safetensors",
    };
    try expectError(error.CaptureRowsMismatch, convertExperts(a, io, tmp.dir, undefined, &cfg, &opts, unit, null, null));
}

test "encoder v41: decodeTokensBin handles unaligned little-endian bytes and rejects non-u32-multiple lengths" {
    const a = testing.allocator;
    // Offset by 1 byte so the input slice is deliberately misaligned for u32.
    var raw = [_]u8{ 0xaa, 0x01, 0x02, 0x03, 0x04, 0x78, 0x56, 0x34, 0x12 };
    const decoded = try decodeTokensBin(a, raw[1..]);
    defer a.free(decoded);
    try testing.expectEqualSlices(u32, &.{ 0x04030201, 0x12345678 }, decoded);
    try expectError(error.CaptureRowsMismatch, decodeTokensBin(a, raw[1..7]));
}

test "encoder v41: double-buffer PreparedTrunk CPU prep matches single-buffer bit-for-bit and preserves policyKey" {
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    // 1. policyKey must be identical for double_buffer=true vs false so --resume hot-swaps seamlessly.
    const o_db = Options{ .model_dir = "m", .out_dir = "o", .capture_dir = "c", .rate = .{ .n = 40 }, .version = "v1", .double_buffer = true };
    const o_sb = Options{ .model_dir = "m", .out_dir = "o", .capture_dir = "c", .rate = .{ .n = 40 }, .version = "v1", .double_buffer = false };
    const k_db = try policyKey(a, &o_db, 1024);
    defer a.free(k_db);
    const k_sb = try policyKey(a, &o_sb, 1024);
    defer a.free(k_sb);
    try testing.expectEqualStrings(k_sb, k_db);

    // 1b. policyKey must separate off, blend, and pure PAIR1 objectives while preserving off.
    const prev_i8 = pair_search.i8_aware;
    defer pair_search.i8_aware = prev_i8;
    pair_search.i8_aware = .off;
    var o_i8 = o_db;
    o_i8.pair1_i8_aware = .off;
    const k_off = try policyKey(a, &o_i8, 1024);
    defer a.free(k_off);
    try testing.expectEqualStrings(k_db, k_off);
    o_i8.pair1_i8_aware = .blend;
    const k_blend = try policyKey(a, &o_i8, 1024);
    defer a.free(k_blend);
    o_i8.pair1_i8_aware = .pure;
    const k_pure = try policyKey(a, &o_i8, 1024);
    defer a.free(k_pure);
    try testing.expect(!std.mem.eql(u8, k_off, k_blend));
    try testing.expect(!std.mem.eql(u8, k_off, k_pure));
    try testing.expect(!std.mem.eql(u8, k_blend, k_pure));

    // 2. Build a synthetic source checkpoint + trunk-00.safetensors capture sums (100% pure CPU, zero GPU).
    var src_dir = try tmp.dir.createDirPathOpen(io, "src", .{ .open_options = .{ .iterate = true } });
    defer src_dir.close(io);
    var prng = std.Random.DefaultPrng.init(0x2026_db77);
    const rand = prng.random();
    const dim: usize = 128;
    const groups: usize = 2;

    var sb = pack.ShardBuilder.init(a);
    defer sb.deinit();
    const addBf16 = struct {
        fn run(alloc: std.mem.Allocator, b: *pack.ShardBuilder, r: std.Random, name: []const u8, shape: []const usize) !void {
            var n: usize = 1;
            for (shape) |d| n *= d;
            const buf = try alloc.alloc(u16, n);
            defer alloc.free(buf);
            for (buf) |*v| {
                const f: f32 = @floatCast(r.floatNorm(f64) * 0.25);
                v.* = @truncate(@as(u32, @bitCast(f)) >> 16);
            }
            try b.add(name, "BF16", shape, std.mem.sliceAsBytes(buf));
        }
    }.run;
    // Two block_linears (one with real Gram, one falling back to identity) + grouped wo_a + router + extra norm + skipped expert.
    try addBf16(a, &sb, rand, "layers.0.attn.wq_a.weight", &.{ dim, dim });
    try addBf16(a, &sb, rand, "layers.0.ffn.shared_experts.w2.weight", &.{ dim, dim });
    try addBf16(a, &sb, rand, "layers.0.attn.wo_a.weight", &.{ groups * dim, dim });
    try addBf16(a, &sb, rand, "layers.0.ffn.gate.weight", &.{ 4, dim });
    try addBf16(a, &sb, rand, "layers.0.attn.norm.weight", &.{dim});
    try addBf16(a, &sb, rand, "layers.0.ffn.experts.0.w1.weight", &.{ dim, dim });
    try sb.flush(io, src_dir, "model.safetensors", &.{});

    // Write trunk-00.safetensors with PSD Grams for `layers.0.attn_in` and `layers.0.wo_a_in` (leaving `shared_act` missing -> identity=1).
    var cap_sb = pack.ShardBuilder.init(a);
    defer cap_sb.deinit();
    const makePsd = struct {
        fn run(alloc: std.mem.Allocator, r: std.Random, d: usize, g_cnt: usize) ![]f32 {
            const out = try alloc.alloc(f32, g_cnt * d * d);
            @memset(out, 0);
            for (0..g_cnt) |gi| {
                const base = out[gi * d * d ..][0 .. d * d];
                // A^T A + 0.5 I with 16 random rows -> guaranteed SPD.
                for (0..16) |_| {
                    var row: [128]f32 = undefined;
                    for (0..d) |j| row[j] = @floatCast(r.floatNorm(f64) * 0.1);
                    for (0..d) |i| for (0..d) |j| {
                        base[i * d + j] += row[i] * row[j];
                    };
                }
                for (0..d) |i| base[i * d + i] += 0.5;
            }
            return out;
        }
    }.run;
    const g_attn = try makePsd(a, rand, dim, 1);
    defer a.free(g_attn);
    const g_woa = try makePsd(a, rand, dim, groups);
    defer a.free(g_woa);
    try cap_sb.add("layers.0.attn_in", "F32", &.{ dim, dim }, std.mem.sliceAsBytes(g_attn));
    try cap_sb.add("layers.0.wo_a_in", "F32", &.{ groups, dim, dim }, std.mem.sliceAsBytes(g_woa));
    const rows_i64: i64 = 128;
    try cap_sb.add("layers.0.attn_in.rows", "I64", &.{1}, std.mem.asBytes(&rows_i64));
    try cap_sb.add("layers.0.wo_a_in.rows", "I64", &.{1}, std.mem.asBytes(&rows_i64));
    try cap_sb.flush(io, tmp.dir, "trunk-00.safetensors", &.{});

    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_path = pbuf[0..try tmp.dir.realPath(io, &pbuf)];
    const sums_path = try std.fmt.allocPrint(a, "{s}/trunk-00.safetensors", .{dir_path});
    defer a.free(sums_path);

    var src = try source.SafetensorsSource.open(a, io, src_dir);
    defer src.deinit();
    const prep_pool = try pool_mod.Pool.init(a, 2);
    defer prep_pool.deinit();
    const perm = [_]u32{ 3, 1, 2, 0 };
    const opts = Options{
        .model_dir = dir_path,
        .out_dir = dir_path,
        .capture_dir = dir_path,
        .rate = .{ .n = 40 },
        .min_rows = 64,
        .factor_precision = .f64,
        .version = "test",
    };

    // Run double-buffer background TrunkPrepThread.
    const tp = try TrunkPrepThread.start(a, io, &src, prep_pool, &opts, "layers.0", sums_path, groups, &perm);
    defer tp.deinit();
    var pt = try tp.take();
    defer pt.deinit();

    // Expected: 2 block_linears (wq_a, shared_experts.w2) + 1 batched groupedWoA (groups=2), identity=1 (shared_act missing).
    try testing.expectEqual(@as(usize, 1), pt.identity);
    try testing.expectEqual(@as(usize, 3), pt.linears.items.len);
    try testing.expectEqualStrings("layers.0.attn.wq_a", pt.linears.items[0].base);
    try testing.expectEqualStrings("layers.0.ffn.shared_experts.w2", pt.linears.items[1].base);
    try testing.expectEqualStrings("layers.0.attn.wo_a", pt.linears.items[2].base);
    try testing.expectEqual(groups, pt.linears.items[2].groups);

    // Compare every prepared linear bit-for-bit against single-buffer serial `prepareBatch`.
    var sums = try Sums.open(a, io, sums_path);
    defer sums.deinit(a);
    const serial_specs = [_]struct { base: []const u8, gram: ?[]const u8 }{
        .{ .base = "layers.0.attn.wq_a", .gram = "layers.0.attn_in" },
        .{ .base = "layers.0.ffn.shared_experts.w2", .gram = null },
    };
    for (serial_specs, 0..) |sp, idx| {
        const w = try a.alloc(f32, dim * dim);
        defer a.free(w);
        try src.readLinearPublic(a, sp.base, dim, dim, w);
        const h = try a.alloc(f32, dim * dim);
        defer a.free(h);
        const h_in = if (sp.gram) |gk| try gramForMinRows(&sums, gk, dim * dim, opts.min_rows) else null;
        try fillHessian(h, h_in, dim);
        const sg = try quantize.signs(a, drv.sign_seed, sp.base, 2 * dim);
        defer a.free(sg);
        const job = [_]metal_search.TensorJob{.{ .w = w, .h = h, .sign_in = sg[0..dim], .sign_out = sg[dim..] }};
        var ref = try metal_search.prepareBatch(a, prep_pool, &job, dim, dim, .auto, .f64);
        defer ref.deinit();
        const got = &pt.linears.items[idx].prepared;
        try testing.expectEqualSlices(f32, ref.reg[0].inner, got.reg[0].inner);
        try testing.expectEqualSlices(f32, ref.reg[0].suh, got.reg[0].suh);
        try testing.expectEqualSlices(f32, ref.reg[0].svh, got.reg[0].svh);
        try testing.expectEqualSlices(f32, ref.l[0], got.l[0]);
    }
    // Compare batched groupedWoA bit-for-bit against serial per-group `prepareBatch`.
    {
        const w_all = try a.alloc(f32, dim * groups * dim);
        defer a.free(w_all);
        try src.readLinearPublic(a, "layers.0.attn.wo_a", groups * dim, dim, w_all);
        const all_g = (try gramForMinRows(&sums, "layers.0.wo_a_in", groups * dim * dim, opts.min_rows)).?;
        const part = try a.alloc(f32, dim * dim);
        defer a.free(part);
        const got = &pt.linears.items[2].prepared;
        for (0..groups) |gi| {
            for (0..dim) |r| @memcpy(part[r * dim ..][0..dim], w_all[r * groups * dim + gi * dim ..][0..dim]);
            const h = try a.alloc(f32, dim * dim);
            defer a.free(h);
            try fillHessian(h, all_g[gi * dim * dim ..][0 .. dim * dim], dim);
            var nb: [64]u8 = undefined;
            const nm = try std.fmt.bufPrint(&nb, "layers.0.attn.wo_a@{d}", .{gi});
            const sg = try quantize.signs(a, drv.sign_seed, nm, 2 * dim);
            defer a.free(sg);
            const job = [_]metal_search.TensorJob{.{ .w = part, .h = h, .sign_in = sg[0..dim], .sign_out = sg[dim..] }};
            var ref = try metal_search.prepareBatch(a, prep_pool, &job, dim, dim, .auto, .f64);
            defer ref.deinit();
            try testing.expectEqualSlices(f32, ref.reg[0].inner, got.reg[gi].inner);
            try testing.expectEqualSlices(f32, ref.reg[0].suh, got.reg[gi].suh);
            try testing.expectEqualSlices(f32, ref.reg[0].svh, got.reg[gi].svh);
            try testing.expectEqualSlices(f32, ref.l[0], got.l[gi]);
        }
    }
    // Verify router (permuted) and rest (norm included, routed expert excluded).
    try testing.expectEqual(@as(usize, 2), pt.raws.items.len);
    try testing.expectEqualStrings("layers.0.ffn.gate.weight", pt.raws.items[0].name);
    try testing.expectEqualStrings("layers.0.attn.norm.weight", pt.raws.items[1].name);
    const gate_raw = try src.readAllAlloc(a, "layers.0.ffn.gate.weight");
    defer a.free(gate_raw);
    const gate_perm = try drv.permuteRows(a, gate_raw, 4, &perm);
    defer a.free(gate_perm);
    try testing.expectEqualSlices(u8, gate_perm, pt.raws.items[0].bytes);
    const norm_raw = try src.readAllAlloc(a, "layers.0.attn.norm.weight");
    defer a.free(norm_raw);
    try testing.expectEqualSlices(u8, norm_raw, pt.raws.items[1].bytes);
}

test "encoder v41: NextLayerPrewarm isolates prefetch errors and cleans up across lifecycle states" {
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    const cap_dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer a.free(cap_dir);
    var cfg = std.mem.zeroes(dsv_cfg.Config);
    cfg.experts = 2;
    cfg.top_k = 1;
    cfg.dim = 128;
    cfg.moe_inter = 128;
    const opts = Options{
        .model_dir = "",
        .capture_dir = cap_dir,
        .out_dir = "",
        .rate = .{ .n = 32 },
        .version = "test-v1",
        .double_buffer = true,
    };

    {
        const pw = try NextLayerPrewarm.init(a, io, tmp.dir, undefined, &cfg, &opts, null, 1);
        pw.deinit();
    }

    {
        const pw = try NextLayerPrewarm.init(a, io, tmp.dir, undefined, &cfg, &opts, null, 1);
        defer pw.deinit();
        const sd = pw.side();
        try testing.expect(try sd.step(sd.ctx));
        while (!pw.prefetch_done.load(.acquire)) std.atomic.spinLoopHint();
        try testing.expect(!try sd.step(sd.ctx));
        try testing.expectEqual(NextLayerPrewarm.State.failed, pw.state);
        try expectError(error.CaptureFileMissing, pw.finish(null));
    }

    {
        const route_bytes = [_]u8{ 0, 0, 1, 0 };
        try tmp.dir.writeFile(io, .{ .sub_path = "route-02.u16", .data = &route_bytes });
        const rows_bytes = try a.alloc(u8, 2 * 128 * 2);
        defer a.free(rows_bytes);
        @memset(rows_bytes, 0x3c);
        try tmp.dir.writeFile(io, .{ .sub_path = "mlp-in-02.bf16", .data = rows_bytes });

        const pw = try NextLayerPrewarm.init(a, io, tmp.dir, undefined, &cfg, &opts, null, 2);
        defer pw.deinit();
        const sd = pw.side();
        try testing.expect(try sd.step(sd.ctx));
        while (!pw.prefetch_done.load(.acquire)) std.atomic.spinLoopHint();
        try testing.expect(pw.prefetch_err == null);
        try testing.expectEqual(@as(usize, 2), pw.tokens);
        try testing.expect(pw.prefetched_rows != null);
        try testing.expectEqualSlices(u8, rows_bytes, pw.prefetched_rows.?.rawBytes());
    }
}

test "dsv41 fisher resume key preserves legacy and separates local and directory modes" {
    const a = testing.allocator;
    var opts = Options{ .model_dir = "m", .out_dir = "o", .capture_dir = "c", .rate = .{ .n = 40 }, .version = "v1", .pair1_i8_aware = .off };
    const Env = struct {
        extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
        extern "c" fn unsetenv(name: [*:0]const u8) c_int;
    };
    const name = "SUSHI_ENCODER_CPU_HESSIAN";
    const saved = if (std.c.getenv(name)) |v| try a.dupeSentinel(u8, std.mem.span(v), 0) else null;
    defer {
        if (saved) |v| {
            _ = Env.setenv(name, v, 1);
            a.free(v);
        } else _ = Env.unsetenv(name);
    }
    try testing.expectEqual(0, Env.setenv(name, "1", 1));
    const cpu = try policyKey(a, &opts, 1024);
    defer a.free(cpu);
    try testing.expectEqual(0, Env.setenv(name, "0", 1));
    const legacy = try policyKey(a, &opts, 1024);
    defer a.free(legacy);
    try testing.expect(!std.mem.eql(u8, legacy, cpu));
    try testing.expectEqualStrings("v1|dsv41|experts 2.5 pair1-w16-v1|plan none|pin 64|rows 64|trunk spec1-w15 n64 head n96 stage n32 embed 4/64|calib 1024 stride 8|pair_major", legacy);
    opts.fisher_dir = "swiglu";
    const offline = try policyKey(a, &opts, 1024);
    defer a.free(offline);
    try testing.expectEqualStrings("v1|dsv41|experts 2.5 pair1-w16-v1|plan none|pin 64|rows 64|trunk spec1-w15 n64 head n96 stage n32 embed 4/64|calib 1024 stride 8|fisher=dir:swiglu|pair_major", offline);
    for ([_]fisher.ScaleConfig{ .{ .power = 0.15 }, .{ .max_ratio = 1.5 }, .{ .down_only = true } }) |cfg| {
        opts.fisher_config = cfg;
        const changed = try policyKey(a, &opts, 1024);
        defer a.free(changed);
        try testing.expect(!std.mem.eql(u8, offline, changed));
    }
    opts.fisher_config = .{};
    opts.fisher_dir = null;
    opts.fisher_swiglu = true;
    const local = try policyKey(a, &opts, 1024);
    defer a.free(local);
    try testing.expect(!std.mem.eql(u8, legacy, offline));
    try testing.expect(!std.mem.eql(u8, offline, local));
    try testing.expect(std.mem.indexOf(u8, local, "|fisher=swiglu") != null);
}

test "dsv41 fisher prewarm loads routes by source id, handles missing weights and propagates errors" {
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = buf[0..try tmp.dir.realPath(io, &buf)];
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = st.dsv41_expert });
    var src = try source.SafetensorsSource.open(a, io, tmp.dir);
    defer src.deinit();
    var cfg = std.mem.zeroes(dsv_cfg.Config);
    cfg.experts = 6;
    cfg.top_k = 1;
    cfg.dim = 64;
    cfg.moe_inter = 32;
    var opts = Options{ .model_dir = dir, .out_dir = dir, .capture_dir = dir, .rate = .{ .n = 32 }, .version = "test", .fisher_swiglu = true };
    try tmp.dir.writeFile(io, .{ .sub_path = "route-03.u16", .data = &.{ 5, 0 } });
    var row: [64]u16 = @splat(0);
    row[0] = 0x3f80;
    try tmp.dir.writeFile(io, .{ .sub_path = "mlp-in-03.bf16", .data = std.mem.asBytes(&row) });
    var uniform: [32]f32 = undefined;
    for (0..2) |i| {
        if (i == 1) try tmp.dir.writeFile(io, .{ .sub_path = "route-w-03.f32", .data = std.mem.asBytes(&@as(f32, 0.5)) });
        const pw = try NextLayerPrewarm.init(a, io, tmp.dir, &src, &cfg, &opts, null, 3);
        defer pw.deinit();
        try testing.expect(try NextLayerPrewarm.step(pw));
        pw.prefetch_thread.?.join();
        pw.prefetch_thread = null;
        try testing.expectEqual(@as(?anyerror, null), pw.prefetch_err);
        const lf = &pw.lf.?;
        try testing.expect(std.mem.allEqual(f32, lf.row(.gate, 0), 0));
        try testing.expect(std.mem.allEqual(f32, lf.row(.down, 5), 0));
        const up = lf.row(.up, 5);
        try testing.expect(!std.mem.allEqual(f32, up, 0));
        if (i == 0) @memcpy(&uniform, up) else for (uniform, up) |v, got| try testing.expectApproxEqRel(v * 0.25, got, 1e-6);
    }
    try tmp.dir.writeFile(io, .{ .sub_path = "route-w-03.f32", .data = "x" });
    const bad = try NextLayerPrewarm.init(a, io, tmp.dir, &src, &cfg, &opts, null, 3);
    defer bad.deinit();
    try expectError(error.CaptureRowsMismatch, bad.finish(null));
    try tmp.dir.writeFile(io, .{ .sub_path = "route-w-03.f32", .data = std.mem.asBytes(&std.math.nan(f32)) });
    const nan_w = try NextLayerPrewarm.init(a, io, tmp.dir, &src, &cfg, &opts, null, 3);
    defer nan_w.deinit();
    try expectError(error.NonFiniteRouteWeight, nan_w.finish(null));
    opts.fisher_swiglu = false;
    opts.fisher_dir = dir;
    const missing = try NextLayerPrewarm.init(a, io, tmp.dir, &src, &cfg, &opts, null, 3);
    defer missing.deinit();
    try expectError(error.FisherFileMissing, missing.finish(null));
    // Re-calling finish on a failed prewarm surfaces the same error without double-freeing.
    try expectError(error.FisherFileMissing, missing.finish(null));
    try tmp.dir.writeFile(io, .{ .sub_path = "fisher-03.npz", .data = "not a zip" });
    const corrupt = try NextLayerPrewarm.init(a, io, tmp.dir, &src, &cfg, &opts, null, 3);
    defer corrupt.deinit();
    try expectError(error.FisherFileInvalid, corrupt.finish(null));
}

test "dsv41 fisher combo preserves directory down and replaces gate and up by source id" {
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = buf[0..try tmp.dir.realPath(io, &buf)];
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = st.dsv41_expert });
    var src = try source.SafetensorsSource.open(a, io, tmp.dir);
    defer src.deinit();
    var cfg = std.mem.zeroes(dsv_cfg.Config);
    cfg.experts = 6;
    cfg.top_k = 1;
    cfg.dim = 64;
    cfg.moe_inter = 32;
    var opts = Options{ .model_dir = dir, .out_dir = dir, .capture_dir = dir, .rate = .{ .n = 32 }, .version = "test", .fisher_swiglu = true };
    try tmp.dir.writeFile(io, .{ .sub_path = "route-03.u16", .data = &.{ 5, 0 } });
    var row: [64]u16 = @splat(0);
    row[0] = 0x3f80;
    try tmp.dir.writeFile(io, .{ .sub_path = "mlp-in-03.bf16", .data = std.mem.asBytes(&row) });
    const local = try NextLayerPrewarm.init(a, io, tmp.dir, &src, &cfg, &opts, null, 3);
    defer local.deinit();
    try local.prefetchBody();
    try fisher.writeTestLayer(tmp.dir, "fisher-03.npz", 6, 64, 32);
    opts.fisher_dir = dir;
    opts.fisher_config = .{ .down_only = true, .max_ratio = 1.5 };
    const combo = try NextLayerPrewarm.init(a, io, tmp.dir, &src, &cfg, &opts, null, 3);
    defer combo.deinit();
    try combo.prefetchBody();
    try testing.expect(combo.lf.?.local_gate_up);
    try testing.expectEqualSlices(f32, local.lf.?.gate, combo.lf.?.gate);
    try testing.expectEqualSlices(f32, local.lf.?.up, combo.lf.?.up);
    try testing.expectEqual(3, combo.lf.?.row(.down, 5)[63]);
    const key = try policyKey(a, &opts, 1024);
    defer a.free(key);
    opts.fisher_swiglu = false;
    const offline = try policyKey(a, &opts, 1024);
    defer a.free(offline);
    try testing.expect(!std.mem.eql(u8, key, offline));
    try testing.expect(std.mem.indexOf(u8, key, "|fisher=swiglu+dir:") != null);

    opts.fisher_swiglu = true;
    try tmp.dir.writeFile(io, .{ .sub_path = "route-w-03.f32", .data = std.mem.asBytes(&std.math.inf(f32)) });
    const Blas = struct {
        extern "c" fn BLASGetThreading() c_uint;
    };
    const original = Blas.BLASGetThreading();
    const failed = try NextLayerPrewarm.init(a, io, tmp.dir, &src, &cfg, &opts, null, 3);
    defer failed.deinit();
    try expectError(error.NonFiniteRouteWeight, failed.prefetchBody());
    try testing.expectEqual(original, Blas.BLASGetThreading());
    const cancelled = try NextLayerPrewarm.init(a, io, tmp.dir, &src, &cfg, &opts, null, 3);
    defer cancelled.deinit();
    try testing.expect(try NextLayerPrewarm.step(cancelled));
}

test "dsv41 embed-bits 8 round trips affine groups and distinguishes the default resume key" {
    const a = testing.allocator;
    var opts = Options{ .model_dir = "m", .out_dir = "o", .capture_dir = "c", .rate = .{ .n = 40 }, .version = "v1" };
    const legacy = try policyKey(a, &opts, 1024);
    defer a.free(legacy);
    try testing.expect(std.mem.indexOf(u8, legacy, " embed 4/64|") != null);
    opts.embed_bits = 8;
    const wide = try policyKey(a, &opts, 1024);
    defer a.free(wide);
    try testing.expect(std.mem.indexOf(u8, wide, " embed 8/64|") != null);
    var raw: [128]u16 = undefined;
    for (&raw, 0..) |*v, i| v.* = affine.bf16FromF32(@as(f32, @floatFromInt(i)) - 64);
    var q = try affine.quantizeAffineBf16(a, &raw, 1, 128, opts.embed_bits, embed_group);
    defer q.deinit(a);
    try testing.expectEqual(32, q.w_cols);
    try testing.expectEqual(2, q.s_cols);
    var decoded: [128]f32 = undefined;
    try affine.dequantizeToF32(q.weight, q.scales, q.biases, 1, 128, 8, 64, &decoded);
    for (decoded, raw) |got, v| try testing.expectApproxEqAbs(affine.bf16ToF32(v), got, 0.25);
}

test "dsv41 fisher combo: streamed projections match untiled weighted SGEMMs across a short final tile" {
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = buf[0..try tmp.dir.realPath(io, &buf)];
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = st.dsv41_expert });
    var src = try source.SafetensorsSource.open(a, io, tmp.dir);
    defer src.deinit();
    const h = 64;
    const inter = 32;
    const rows = LocalFisher.tile_rows + 3;
    var cfg = std.mem.zeroes(dsv_cfg.Config);
    cfg.experts = 6;
    cfg.top_k = 1;
    cfg.dim = h;
    cfg.moe_inter = inter;
    cfg.swiglu_limit = 2;
    const opts = Options{ .model_dir = dir, .out_dir = dir, .capture_dir = dir, .rate = .{ .n = 32 }, .version = "test", .fisher_swiglu = true };
    const pw = try NextLayerPrewarm.init(a, io, tmp.dir, &src, &cfg, &opts, null, 3);
    defer pw.deinit();
    const raw = try a.alloc(u16, rows * h);
    defer a.free(raw);
    var weights: [rows]f32 = undefined;
    var rng = std.Random.DefaultPrng.init(137);
    for (raw) |*v| v.* = @truncate(@as(u32, @bitCast(rng.random().floatNorm(f32))) >> 16);
    for (&weights) |*v| v.* = rng.random().float(f32);
    try tmp.dir.writeFile(io, .{ .sub_path = "route-w-03.f32", .data = std.mem.asBytes(&weights) });
    const ids: [rows]i32 = @splat(5);
    try LocalFisher.prepare(pw, &ids, std.mem.sliceAsBytes(raw));

    const x = try a.alloc(f32, rows * h);
    defer a.free(x);
    try source.decodeBf16ToF32(raw, x);
    const z = try a.alloc(f32, rows * inter);
    defer a.free(z);
    const u = try a.alloc(f32, rows * inter);
    defer a.free(u);
    var w: [h * inter]f32 = undefined;
    const scope = @import("../codecs/gptq.zig").BlasSingleThreadScope.enter(true);
    defer scope.exit();
    for ([_]source.ProjRole{ .gate, .up }, [_][]f32{ z, u }) |role, dst| {
        try src.readExpertPublic(a, .deepseek_v41, 3, false, role, 5, h, inter, &w);
        cblas_sgemm(101, 111, 111, rows, inter, h, 1, x.ptr, h, &w, inter, 0, dst.ptr, inter);
    }
    try src.readExpertPublic(a, .deepseek_v41, 3, false, .down, 5, inter, h, &w);
    var gate: [inter]f32 = undefined;
    var up: [inter]f32 = undefined;
    fisher.swigluLocalFisher(z, u, &w, &weights, cfg.swiglu_limit, &gate, &up);
    try testing.expectEqualSlices(f32, &gate, pw.lf.?.row(.gate, 5));
    try testing.expectEqualSlices(f32, &up, pw.lf.?.row(.up, 5));
}

test "dsv41 fisher combo rejects overflowing worker slab before allocation" {
    const max = std.math.maxInt(c_int);
    try expectError(error.GeometryUnsupported, LocalFisher.scratchSize(max, max, LocalFisher.tile_rows));
    try expectError(error.GeometryUnsupported, LocalFisher.scratchSize(max + 1, 32, 1));
    try testing.expectEqual(272, (try LocalFisher.scratchSize(64, 32, 1)).rows);
}
