//! Step-5-Preview (`step5_vl` / `step5`) STQ packs.
//! Routed experts on MoE layers (`cfg.isMoeLayer(L)`, skipping dense prefix `0..2` and trailing dense `91`) are
//! written pair-major (`trellis_pm`, 16 KiB page-aligned) as PAIR1 (or SPEC1) rate groups under
//! `model.layers.{L}.mlp.switch_mlp.{gate,up,down}_proj.g{G}.{trellis_pm,suh,svh}`, with `moe.gate.weight` and
//! `moe.router_bias` reordered to match group order.
//! STQ trunk linears (`step5_census.isStqTrunk`: `self_attn.{q,o}_proj`, dense `mlp.{gate,up,down}_proj`,
//! `share_expert.{gate,up,down}_proj`) are SPEC1 `spec1-w15` banks at `trunk_rate` (default K6, or K5/K4 via `--trunk-k`),
//! while `lm_head` and `model.embed_tokens` stay at `head_rate` (default K6).
//! Kept BF16/F32 tensors (`self_attn.{k,v}_proj`, `g_proj`, `moe.gate`, `moe.router_bias`, DSA `sparse_indexer_*`,
//! `ssmax_s`, norms, vision, projector) stay as stored; trailing MTP layers (`92..94`) are encoded when present and
//! `Options.include_mtp` is true (`eh_proj`, `q/o_proj`, `mlp.{gate,up,down}_proj` at `trunk_rate`;
//! `transformer.shared_head.output` at `head_rate`; `k/v/g_proj` and norms kept BF16/F32).
//! Code sources (`Codes`): `synthetic` (random codes, RMS-matched scales), `identity_hessian` (LDLQ + Metal search
//! against identity Hessians), or `capture` (Hessians from a layer-major calibration capture's `calib/` directory,
//! using Step-5's post-SiLU clamped SwiGLU for routed `down_proj` Hessians).
const std = @import("std");
const builtin = @import("builtin");
const io_util = @import("mlx_host").io_util;
const host = @import("mlx_host");
const api = @import("sushi_exl3");
const format = api.format;
const codebook_tables = api.codebook_tables;
const source = @import("source.zig");
const convert = @import("convert.zig");
const shard = @import("shard.zig");
const pack = @import("pack.zig");
const st = @import("safetensors.zig");
const rate_plan = @import("rate_plan.zig");
const pool_mod = @import("pool.zig");
const encode = @import("encode.zig");
const hessians = @import("hessians.zig");
const stages_mod = @import("stages.zig");
const dsv41 = @import("dsv41.zig");
const trunk_from = @import("trunk_from.zig");
const quantize = @import("quantize.zig");
const metal_search = @import("metal_search.zig");
const mlx = host.mlx;

const step5_config = host.step5_config;
const census = host.step5_census;

pub const default_trunk_rate = format.Rate{ .n = 96 };
pub const default_head_rate = format.Rate{ .n = 96 };
pub const default_min_rows = 64;
const sign_seed: u64 = 0x5eed_e3c0_de00_0001;
/// Working memory cap per trunk search batch (`trunkJobBytes` per bank).
const trunk_batch_bytes: usize = 24 << 30;

fn trunkJobBytes(in: usize, out: usize) usize {
    return 4 * (3 * in * in + 2 * in * out + in + out);
}

pub const trunk_dec = format.Decode{ .codebook = .spec1, .window = .w15, .table = codebook_tables.indexOf("spec1-w15") };
pub const default_expert_dec = format.Decode{ .codebook = .pair1, .window = .w16, .table = codebook_tables.indexOf("pair1-w16-v1") };

pub const Codes = enum {
    synthetic,
    identity_hessian,
    capture,

    fn hessian(self: Codes) []const u8 {
        return switch (self) {
            .synthetic => "none",
            .identity_hessian => "identity",
            .capture => "capture",
        };
    }
};

pub const Options = struct {
    model_dir: []const u8,
    out_dir: []const u8,
    /// Routed-expert rate where `plan` names none.
    rate: format.Rate,
    plan: ?*const rate_plan.Plan = null,
    /// Routed-expert codec: PAIR1 (K1.5..K4) or SPEC1 `spec1-w15` (any K in the table).
    expert_dec: format.Decode = default_expert_dec,
    /// Trunk bank rate (`q_proj`, `o_proj`, dense `mlp`, `share_expert`; default K6, e.g. K5 via `--trunk-k 5`).
    trunk_rate: format.Rate = default_trunk_rate,
    /// `lm_head` and `model.embed_tokens` bank rate (always K6 by default even when `trunk_rate` is K5).
    head_rate: format.Rate = default_head_rate,
    /// Optional subset of layers to convert (timing runs): writes no globals, index or config.
    only_layers: ?[]const u32 = null,
    codes: Codes,
    /// Layer-major capture's `calib/` directory when `codes == .capture`.
    capture_dir: []const u8 = "",
    /// Fewer routed or summed rows than this fall back to the identity Hessian.
    min_rows: u64 = default_min_rows,
    /// Experts quantized together per search batch.
    batch: usize = 16,
    pin_pass: u32 = encode.default_pin_pass,
    /// Continue an interrupted conversion in `out_dir`; keeps shards carrying this run's `pack_revision`.
    resuming: bool = false,
    /// Quantize and include trailing MTP layers (`num_hidden_layers .. num_hidden_layers + num_nextn_predict_layers`)
    /// when present in the source checkpoint.
    include_mtp: bool = true,
    /// Deterministic seed for `.synthetic` trellis codes.
    seed: u64 = 0x5374_6570_3553_594e,
    version: []const u8,
};

pub const Summary = struct {
    expert_layers: usize = 0,
    expert_groups: usize = 0,
    trunk_banks: usize = 0,
    stored: usize = 0,
    mtp_layers: usize = 0,
    skipped_mtp: usize = 0,
    /// With a capture, banks rounded against identity because the capture taps no input (`model.embed_tokens`).
    untapped_banks: usize = 0,
    /// With a capture, banks rounded against identity because their routed/summed rows fell under `min_rows`.
    short_banks: usize = 0,
    bytes_written: u64 = 0,
    experts_resumed: usize = 0,
    units_resumed: usize = 0,
    pack_revision: [64]u8 = undefined,
    pack_revision_len: usize = 0,

    pub fn revision(self: *const Summary) []const u8 {
        return self.pack_revision[0..self.pack_revision_len];
    }
};

pub const Sink = struct {
    ctx: ?*anyopaque = null,
    write: *const fn (?*anyopaque, []const u8) void,
};

fn say(sink: ?Sink, comptime fmt: []const u8, args: anytype) void {
    const s = sink orelse return;
    var buf: [512]u8 = undefined;
    s.write(s.ctx, std.fmt.bufPrint(&buf, fmt, args) catch return);
}

pub const globals_file = "model-globals.safetensors";

pub fn layerExpertsFile(buf: []u8, layer: u32) ![]const u8 {
    return std.fmt.bufPrint(buf, "model-layer-{d:0>2}.safetensors", .{layer});
}

pub fn layerTrunkFile(buf: []u8, layer: u32) ![]const u8 {
    return std.fmt.bufPrint(buf, "model-trunk-{d:0>2}.safetensors", .{layer});
}

pub fn layerMtpFile(buf: []u8, layer: u32) ![]const u8 {
    return std.fmt.bufPrint(buf, "model-mtp-{d:0>2}.safetensors", .{layer});
}

fn readConfig(a: std.mem.Allocator, io: std.Io, dir: std.Io.Dir) !struct { raw: []u8, cfg: step5_config.Config } {
    const raw = try dir.readFileAlloc(io, "config.json", a, .limited(16 << 20));
    errdefer a.free(raw);
    if (try source.identifyConfigJson(a, raw) != .step5_vl) return error.ArchitectureNotConvertible;
    return .{ .raw = raw, .cfg = try step5_config.parseSlice(a, raw) };
}

const Form = enum {
    /// SPEC1 bank `<base>.{trellis,suh,svh}` replacing `<base>.weight`.
    trunk_bank,
    /// Layer's 3D `bf16_split` routed banks, written as rate groups in `model-layer-LL.safetensors`.
    routed,
    /// `moe.gate.weight` and `moe.router_bias`, reordered into group order.
    router,
    /// Copied untouched as stored.
    stored,
    /// Excluded from Phase 1 packs (MTP layers `92..94`).
    skip,
};

fn onGrid(shape: []const usize) bool {
    return shape.len == 2 and shape[0] % 128 == 0 and shape[1] % 128 == 0;
}

fn formOf(cfg: *const step5_config.Config, opts: *const Options, role: census.Role, name: []const u8, loc: source.TensorLoc) Form {
    return switch (role) {
        .routed_expert => .routed,
        .router, .router_bias => .router,
        .mtp => if (!opts.include_mtp)
            .skip
        else if (census.isStqMtp(cfg, name) and
            std.mem.endsWith(u8, name, ".weight") and
            std.mem.eql(u8, loc.dtype, "BF16") and
            onGrid(loc.shape))
            .trunk_bank
        else
            .stored,
        else => if (census.isStqTrunk(role) and
            std.mem.endsWith(u8, name, ".weight") and
            std.mem.eql(u8, loc.dtype, "BF16") and
            onGrid(loc.shape))
            .trunk_bank
        else
            .stored,
    };
}

const Unit = union(enum) {
    layer: u32,
    globals,

    fn eql(x: Unit, y: Unit) bool {
        return switch (x) {
            .layer => |l| y == .layer and y.layer == l,
            .globals => y == .globals,
        };
    }
};

fn bankRate(cfg: *const step5_config.Config, role: census.Role, name: []const u8, opts: *const Options) format.Rate {
    return switch (role) {
        .lm_head, .embed => opts.head_rate,
        .mtp => switch (census.mtpQuantOf(cfg, name)) {
            .head => opts.head_rate,
            .trunk, .none => opts.trunk_rate,
        },
        else => opts.trunk_rate,
    };
}

fn widestTrunkRate(opts: *const Options) format.Rate {
    return .{ .n = @max(opts.trunk_rate.n, opts.head_rate.n) };
}

fn unitOf(entry: census.Entry) Unit {
    return switch (entry.role) {
        .vision, .projector, .embed, .lm_head, .final_norm => .globals,
        else => if (entry.layer) |l| .{ .layer = l } else .globals,
    };
}

// ── synthetic codes ─────────────────────────────────────────────────────────────────────────────────

fn tensorSeed(seed: u64, name: []const u8) u64 {
    return std.hash.Wyhash.hash(seed, name);
}

fn fillCodes(dst: []u16, seed: u64) void {
    var prng = std.Random.DefaultPrng.init(seed);
    prng.random().bytes(std.mem.sliceAsBytes(dst));
}

fn codeRms(a: std.mem.Allocator, rate: format.Rate, dec: format.Decode) !f32 {
    const side = 256;
    const trellis = try a.alloc(u16, (side / 16) * (side / 16) * rate.n);
    defer a.free(trellis);
    fillCodes(trellis, 0x5ca1e ^ rate.n);
    var ones: [side]u16 = undefined;
    @memset(&ones, format.f32ToF16Bits(1));
    const w = try a.alloc(u16, side * side);
    defer a.free(w);
    try format.reconstructPublic(a, trellis, &ones, &ones, side, side, rate, dec, w);
    var sum: f64 = 0;
    for (w) |b| {
        const v: f64 = format.f16BitsToF32(b);
        sum += v * v;
    }
    const rms: f32 = @floatCast(@sqrt(sum / @as(f64, @floatFromInt(w.len))));
    if (!(rms > 0) or !std.math.isFinite(rms)) return error.SyntheticCodeRms;
    return rms;
}

fn rmsBf16(raw: []const u8) f32 {
    var sum: f64 = 0;
    const n = raw.len / 2;
    for (0..n) |i| {
        const bits = std.mem.readInt(u16, raw[i * 2 ..][0..2], .little);
        const v: f64 = @as(f32, @bitCast(@as(u32, bits) << 16));
        sum += v * v;
    }
    return @floatCast(@sqrt(sum / @as(f64, @floatFromInt(@max(n, 1)))));
}

const SynthBank = struct {
    trellis: []u16,
    suh: []u16,
    svh: []u16,

    fn init(a: std.mem.Allocator, experts: usize, in: usize, out: usize, rate: format.Rate, scale: f32, seed: u64) !SynthBank {
        const bank = try alloc(a, experts, in, out, rate);
        fillCodes(bank.trellis, seed);
        @memset(bank.suh, format.f32ToF16Bits(scale));
        @memset(bank.svh, format.f32ToF16Bits(1));
        return bank;
    }

    fn alloc(a: std.mem.Allocator, experts: usize, in: usize, out: usize, rate: format.Rate) !SynthBank {
        const trellis = try a.alloc(u16, experts * (in / 16) * (out / 16) * rate.n);
        errdefer a.free(trellis);
        const suh = try a.alloc(u16, experts * in);
        errdefer a.free(suh);
        return .{ .trellis = trellis, .suh = suh, .svh = try a.alloc(u16, experts * out) };
    }

    fn deinit(self: *SynthBank, a: std.mem.Allocator) void {
        a.free(self.trellis);
        a.free(self.suh);
        a.free(self.svh);
    }
};

// ── the writer ──────────────────────────────────────────────────────────────────────────────────────

const Writer = struct {
    a: std.mem.Allocator,
    io: std.Io,
    src: *const source.SafetensorsSource,
    out: std.Io.Dir,
    opts: *const Options,
    entries: std.StringHashMap(census.Entry),
    s: mlx.mlx_stream,
    pool: *pool_mod.Pool,
    trunk_code_rms: [format.Rate.max_n + 1]f32 = @splat(0),
    expert_code_rms: [format.Rate.max_n + 1]f32 = @splat(0),
    revision: []const u8,
    summary: *Summary,
    stages: stages_mod.Stages = .{},
    cfg: *const step5_config.Config,
    pair_major: bool,
    rounded: std.StringHashMap(dsv41.Dense),

    fn deinit(self: *Writer) void {
        var it = self.rounded.iterator();
        while (it.next()) |e| {
            self.a.free(e.key_ptr.*);
            e.value_ptr.deinit(self.a);
        }
        self.rounded.deinit();
    }

    fn metadata(self: *const Writer, k_buf: []u8, rate: format.Rate) [9][2][]const u8 {
        return .{
            .{ "format", "stq" },
            .{ "codebook", "spec1" },
            .{ "codebook_table", "spec1-w15" },
            .{ "window", "15" },
            .{ "k", rate.kText(k_buf) },
            .{ "encoder", self.opts.version },
            .{ "synthetic", if (self.opts.codes == .synthetic) "true" else "false" },
            .{ "hessian", self.opts.codes.hessian() },
            .{ "pack_revision", self.revision },
        };
    }

    fn unitNames(self: *const Writer, unit: Unit) ![][]const u8 {
        var names = std.ArrayList([]const u8).empty;
        errdefer names.deinit(self.a);
        var it = self.entries.iterator();
        while (it.next()) |e| {
            const f = formOf(self.cfg, self.opts, e.value_ptr.role, e.key_ptr.*, self.src.tensors.get(e.key_ptr.*).?);
            if (f == .routed or f == .skip) continue;
            if (!unitOf(e.value_ptr.*).eql(unit)) continue;
            try names.append(self.a, e.key_ptr.*);
        }
        std.mem.sortUnstable([]const u8, names.items, {}, struct {
            fn lt(_: void, x: []const u8, y: []const u8) bool {
                return std.mem.lessThan(u8, x, y);
            }
        }.lt);
        return names.toOwnedSlice(self.a);
    }

    fn resumable(self: *const Writer, file: []const u8, routed: bool) !bool {
        if (!self.opts.resuming) return false;
        var header = trunk_from.readHeader(self.a, self.io, self.out, file) catch |err| return if (err == error.FileNotFound) false else err;
        defer header.parsed.deinit();
        const md = header.root.get("__metadata__") orelse return error.ResumeRevisionMismatch;
        if (md != .object) return error.ResumeRevisionMismatch;
        const rev = md.object.get("pack_revision") orelse return error.ResumeRevisionMismatch;
        if (rev != .string or !std.mem.eql(u8, rev.string, self.revision)) return error.ResumeRevisionMismatch;
        const want: ?[]const u8 = if (routed and self.pair_major) "pair_major" else null;
        const have: ?[]const u8 = if (md.object.get("tile_order")) |t| (if (t == .string) t.string else "") else null;
        if ((want == null) != (have == null) or (want != null and !std.mem.eql(u8, want.?, have.?))) return error.ResumeTileOrderMismatch;

        // Verify the shard on disk contains the complete payload declared by every tensor's `data_offsets`.
        const stat = try self.out.statFile(self.io, file, .{});
        var max_end: u64 = 0;
        var it = header.root.iterator();
        while (it.next()) |e| {
            if (std.mem.eql(u8, e.key_ptr.*, "__metadata__")) continue;
            if (e.value_ptr.* != .object) return error.TruncatedSafetensors;
            const offs = e.value_ptr.object.get("data_offsets") orelse return error.TruncatedSafetensors;
            if (offs != .array or offs.array.items.len != 2) return error.TruncatedSafetensors;
            if (offs.array.items[0] != .integer or offs.array.items[1] != .integer) return error.TruncatedSafetensors;
            const lo = offs.array.items[0].integer;
            const hi = offs.array.items[1].integer;
            if (lo < 0 or hi < lo) return error.TruncatedSafetensors;
            max_end = @max(max_end, @as(u64, @intCast(hi)));
        }
        const need_size = std.math.add(u64, 8 + header.len, max_end) catch return error.TruncatedSafetensors;
        if (stat.size < need_size) return error.TruncatedSafetensors;
        return true;
    }

    fn writeUnit(self: *Writer, unit: Unit, file: []const u8, perm: ?[]const u32) !void {
        const names = try self.unitNames(unit);
        defer self.a.free(names);
        var b = pack.ShardBuilder.init(self.a);
        defer b.deinit();
        for (names) |name| {
            const loc = self.src.tensors.get(name).?;
            switch (formOf(self.cfg, self.opts, self.entries.get(name).?.role, name, loc)) {
                .trunk_bank => try self.addTrunkBank(&b, name, loc),
                .router => try self.addRouter(&b, name, loc, perm orelse return error.RouterWithoutExperts),
                .stored => {
                    const raw = try self.src.readAllAlloc(self.a, name);
                    defer self.a.free(raw);
                    try b.add(name, loc.dtype, loc.shape, raw);
                    self.summary.stored += 1;
                },
                .routed, .skip => unreachable,
            }
        }
        self.summary.bytes_written += b.size();
        var k_buf: [16]u8 = undefined;
        const unit_rate = switch (unit) {
            .globals => self.opts.head_rate,
            .layer => |l| if (l >= self.cfg.num_hidden_layers) widestTrunkRate(self.opts) else self.opts.trunk_rate,
        };
        const md = self.metadata(&k_buf, unit_rate);
        try b.flush(self.io, self.out, file, &md);
        if (unit == .layer and unit.layer >= self.cfg.num_hidden_layers) self.summary.mtp_layers += 1;
    }

    fn addTrunkBank(self: *Writer, b: *pack.ShardBuilder, name: []const u8, loc: source.TensorLoc) !void {
        const out = loc.shape[0];
        const in = loc.shape[1];
        const base = name[0 .. name.len - ".weight".len];
        const role = self.entries.get(name).?.role;
        const rate = bankRate(self.cfg, role, name, self.opts);
        var bank: SynthBank = undefined;
        switch (self.opts.codes) {
            .synthetic => {
                const raw = try self.src.readAllAlloc(self.a, name);
                defer self.a.free(raw);
                if (self.trunk_code_rms[rate.n] == 0) self.trunk_code_rms[rate.n] = try codeRms(self.a, rate, trunk_dec);
                bank = try SynthBank.init(self.a, 1, in, out, rate, rmsBf16(raw) / self.trunk_code_rms[rate.n], tensorSeed(self.opts.seed, name));
            },
            .identity_hessian, .capture => {
                const kv = self.rounded.fetchRemove(base) orelse return error.TrunkBankNotRounded;
                self.a.free(kv.key);
                bank = .{ .trellis = kv.value.trellis, .suh = kv.value.suh, .svh = kv.value.svh };
            },
        }
        defer bank.deinit(self.a);
        var nb: [192]u8 = undefined;
        try b.add(try std.fmt.bufPrint(&nb, "{s}.trellis", .{base}), "U16", &.{ in / 16, out / 16, rate.n }, std.mem.sliceAsBytes(bank.trellis));
        try b.add(try std.fmt.bufPrint(&nb, "{s}.suh", .{base}), "F16", &.{in}, std.mem.sliceAsBytes(bank.suh));
        try b.add(try std.fmt.bufPrint(&nb, "{s}.svh", .{base}), "F16", &.{out}, std.mem.sliceAsBytes(bank.svh));
        self.summary.trunk_banks += 1;
    }

    fn trunkHessian(self: *const Writer, base: []const u8, h: []f32) !enum { captured, no_capture, untapped, short } {
        if (self.opts.codes != .capture) return .no_capture;
        const kind = tapKindOf(base) orelse return .untapped;
        const is_mtp = if (kind.layer) |l| l >= self.cfg.num_hidden_layers else false;
        var pb: [std.fs.max_path_bytes]u8 = undefined;
        const file = if (kind.layer) |l| try std.fmt.bufPrint(&pb, "trunk-{d:0>2}.safetensors", .{l}) else "trunk-head.safetensors";
        var nb: [96]u8 = undefined;
        const key = if (kind.layer) |l| try std.fmt.bufPrint(&nb, "layers.{d}.{s}", .{ l, kind.name }) else kind.name;
        var dir = try std.Io.Dir.cwd().openDir(self.io, self.opts.capture_dir, .{});
        defer dir.close(self.io);
        var header = trunk_from.readHeader(self.a, self.io, dir, file) catch |err| {
            if (is_mtp and err == error.FileNotFound) return .untapped;
            return err;
        };
        defer header.parsed.deinit();
        var rb: [128]u8 = undefined;
        const rows_v = header.root.get(try std.fmt.bufPrint(&rb, "{s}.rows", .{key})) orelse return if (is_mtp) .untapped else error.CaptureSumMissing;
        const gram_v = header.root.get(key) orelse return if (is_mtp) .untapped else error.CaptureSumMissing;
        const rows_t = try trunk_from.Tensor.of(self.a, rows_v);
        defer rows_t.deinit(self.a);
        const gram_t = try trunk_from.Tensor.of(self.a, gram_v);
        defer gram_t.deinit(self.a);
        if (!std.mem.eql(u8, gram_t.dtype, "F32") or gram_t.hi - gram_t.lo != h.len * 4 or rows_t.hi - rows_t.lo != 8) return error.CaptureSumShape;
        var f = try dir.openFile(self.io, file, .{});
        defer f.close(self.io);
        var rows: i64 = 0;
        if (try f.readPositionalAll(self.io, std.mem.asBytes(&rows), 8 + header.len + rows_t.lo) != 8) return error.TruncatedSafetensors;
        if (rows < self.opts.min_rows) return .short;
        if (try f.readPositionalAll(self.io, std.mem.sliceAsBytes(h), 8 + header.len + gram_t.lo) != h.len * 4) return error.TruncatedSafetensors;
        return .captured;
    }

    fn roundTrunk(self: *Writer, units: []const Unit) !void {
        const Job = struct { base: []const u8, in: usize, out: usize, n: u32 };
        var jobs = std.ArrayList(Job).empty;
        defer jobs.deinit(self.a);
        var it = self.entries.iterator();
        while (it.next()) |e| {
            const loc = self.src.tensors.get(e.key_ptr.*).?;
            if (formOf(self.cfg, self.opts, e.value_ptr.role, e.key_ptr.*, loc) != .trunk_bank) continue;
            const u = unitOf(e.value_ptr.*);
            var wanted = false;
            for (units) |x| wanted = wanted or x.eql(u);
            if (!wanted) continue;
            const base = e.key_ptr.*[0 .. e.key_ptr.len - ".weight".len];
            try jobs.append(self.a, .{ .base = base, .in = loc.shape[1], .out = loc.shape[0], .n = bankRate(self.cfg, e.value_ptr.role, e.key_ptr.*, self.opts).n });
        }
        std.mem.sortUnstable(Job, jobs.items, {}, struct {
            fn lt(_: void, x: Job, y: Job) bool {
                if (x.n != y.n) return x.n < y.n;
                if (x.in != y.in) return x.in < y.in;
                if (x.out != y.out) return x.out < y.out;
                return std.mem.lessThan(u8, x.base, y.base);
            }
        }.lt);
        var i: usize = 0;
        while (i < jobs.items.len) {
            const first = jobs.items[i];
            const cost = trunkJobBytes(first.in, first.out);
            var j = i + 1;
            while (j < jobs.items.len and jobs.items[j].n == first.n and jobs.items[j].in == first.in and jobs.items[j].out == first.out and (j - i + 1) * cost <= trunk_batch_bytes) j += 1;
            const bases = try self.a.alloc([]const u8, j - i);
            defer self.a.free(bases);
            for (bases, jobs.items[i..j]) |*b, job| b.* = job.base;
            try self.roundBatch(bases, first.in, first.out, .{ .n = first.n });
            i = j;
        }
    }

    fn roundBatch(self: *Writer, bases: []const []const u8, in: usize, out: usize, rate: format.Rate) !void {
        const n = bases.len;
        const bufs = try self.a.alloc([]f32, 3 * n);
        defer self.a.free(bufs);
        var made: usize = 0;
        defer for (bufs[0..made]) |b| self.a.free(b);
        const jobs = try self.a.alloc(metal_search.TensorJob, n);
        defer self.a.free(jobs);
        for (bases, jobs) |base, *job| {
            const w = try self.a.alloc(f32, in * out);
            bufs[made] = w;
            made += 1;
            const h = try self.a.alloc(f32, in * in);
            bufs[made] = h;
            made += 1;
            const sg = try quantize.signs(self.a, sign_seed, base, in + out);
            bufs[made] = sg;
            made += 1;
            try self.src.readLinearPublic(self.a, base, out, in, w);
            const why = try self.trunkHessian(base, h);
            if (why != .captured) {
                @memset(h, 0);
                for (0..in) |r| h[r * in + r] = 1;
            }
            self.summary.untapped_banks += @intFromBool(why == .untapped);
            self.summary.short_banks += @intFromBool(why == .short);
            job.* = .{ .w = w, .h = h, .sign_in = sg[0..in], .sign_out = sg[in..] };
        }
        var prepared = try metal_search.prepareBatch(self.a, self.pool, jobs, in, out, .auto, .f64);
        defer prepared.deinit();
        const results = try self.a.alloc(quantize.Quantized, n);
        defer self.a.free(results);
        try metal_search.finishBatch(self.a, self.s, self.pool, &prepared, rate, trunk_dec, self.opts.pin_pass, &self.stages, results, null);
        var kept: usize = 0;
        errdefer for (results[kept..]) |*r| r.deinit(self.a);
        try self.rounded.ensureUnusedCapacity(@intCast(n));
        for (bases, results) |base, r| {
            const key = try self.a.dupe(u8, base);
            self.rounded.putAssumeCapacity(key, .{ .trellis = r.packed_out, .suh = r.suh, .svh = r.svh });
            kept += 1;
        }
    }

    /// Reorders `moe.gate.weight` (`[E, H]` BF16) and `moe.router_bias` (`[E]` F32) rows into group order `perm`.
    fn addRouter(self: *Writer, b: *pack.ShardBuilder, name: []const u8, loc: source.TensorLoc, perm: []const u32) !void {
        const raw = try self.src.readAllAlloc(self.a, name);
        defer self.a.free(raw);
        if (loc.shape[0] != perm.len or raw.len % perm.len != 0) return error.RouterShape;
        const row = raw.len / perm.len;
        const out = try self.a.alloc(u8, raw.len);
        defer self.a.free(out);
        for (perm, 0..) |p, i| @memcpy(out[i * row ..][0..row], raw[p * row ..][0..row]);
        try b.add(name, loc.dtype, loc.shape, out);
        self.summary.stored += 1;
    }

    fn writeExperts(self: *Writer, layer: u32, classes: []const convert.Class, file: []const u8) !void {
        const locs = try expertLocs(self.src, layer);
        const g = try expertGeometry(locs.gate, locs.up, locs.down);
        if (self.opts.codes != .synthetic) return self.searchExperts(layer, classes, file, g);

        // Scale synthetic banks from expert 0's rows per projection to keep I/O bounded.
        const gate0 = try self.a.alloc(u8, g.inter * g.hidden * 2);
        defer self.a.free(gate0);
        try self.src.readRange(locs.gate, 0, gate0);
        const up0 = try self.a.alloc(u8, g.inter * g.hidden * 2);
        defer self.a.free(up0);
        try self.src.readRange(locs.up, 0, up0);
        const down0 = try self.a.alloc(u8, g.hidden * g.inter * 2);
        defer self.a.free(down0);
        try self.src.readRange(locs.down, 0, down0);
        const rms = [3]f32{ rmsBf16(gate0), rmsBf16(up0), rmsBf16(down0) };
        const dims = [3][2]usize{ .{ g.hidden, g.inter }, .{ g.hidden, g.inter }, .{ g.inter, g.hidden } };
        const roles = [3][]const u8{ "gate", "up", "down" };

        const banks = try self.a.alloc([3]SynthBank, classes.len);
        defer self.a.free(banks);
        var made: usize = 0;
        defer for (banks[0..made]) |*set| for (set) |*bk| bk.deinit(self.a);
        const groups = try self.a.alloc(shard.Group, classes.len);
        defer self.a.free(groups);
        for (classes, 0..) |c, gi| {
            const rates = [3]format.Rate{ c.gate_up, c.gate_up, c.down };
            for (0..3) |p| {
                var sb: [96]u8 = undefined;
                const seed_name = try std.fmt.bufPrint(&sb, "model.layers.{d}.moe.{s}.g{d}", .{ layer, roles[p], gi });
                if (self.expert_code_rms[rates[p].n] == 0) self.expert_code_rms[rates[p].n] = try codeRms(self.a, rates[p], self.opts.expert_dec);
                const scale = rms[p] / self.expert_code_rms[rates[p].n];
                banks[gi][p] = SynthBank.init(self.a, c.ids.len, dims[p][0], dims[p][1], rates[p], scale, tensorSeed(self.opts.seed, seed_name)) catch |err| {
                    for (banks[gi][0..p]) |*bk| bk.deinit(self.a);
                    return err;
                };
            }
            made += 1;
            var gb: [3]shard.Bank = undefined;
            for (&gb, banks[gi], dims) |*o, bk, d| o.* = .{ .experts = c.ids.len, .in_features = d[0], .out_features = d[1], .trellis = bk.trellis, .suh = bk.suh, .svh = bk.svh };
            groups[gi] = .{ .banks = gb, .rates = rates };
        }
        var nest_buf: [48]u8 = undefined;
        const provenance = [_][2][]const u8{
            .{ "encoder", self.opts.version },
            .{ "synthetic", "true" },
            .{ "hessian", self.opts.codes.hessian() },
            .{ "pack_revision", self.revision },
        };
        try shard.writeGroupsNamed(self.a, self.io, self.out, .{ .nest = try std.fmt.bufPrint(&nest_buf, "model.layers.{d}", .{layer}), .file = file, .pair_major = self.pair_major }, groups, self.opts.expert_dec, &provenance);
        for (groups) |gr| for (gr.banks) |bk| {
            self.summary.bytes_written += (bk.trellis.len + bk.suh.len + bk.svh.len) * 2;
        };
        self.summary.expert_layers += 1;
        self.summary.expert_groups += groups.len;
    }

    fn searchExperts(self: *Writer, layer: u32, classes: []const convert.Class, file: []const u8, g: ExpertGeometry) !void {
        var widest = format.Rate{ .n = 0 };
        for (classes) |c| widest.n = @max(widest.n, @max(c.gate_up.n, c.down.n));
        var tok_buf: [24]u8 = undefined;
        var rows_buf: [24]u8 = undefined;
        var pin_buf: [24]u8 = undefined;
        var nest_buf: [48]u8 = undefined;
        const geom = convert.Geometry{ .experts = g.experts, .hidden = g.hidden, .inter = g.inter };
        var rh: ?hessians.RowsHessians = null;
        var ids: []i32 = &.{};
        defer if (ids.len > 0) self.a.free(ids);
        var x: ?mlx.mlx_array = null;
        defer if (rh) |*r| r.deinit();
        defer if (x) |arr| {
            _ = mlx.mlx_array_free(arr);
        };
        if (self.opts.codes == .capture) {
            var pb: [2][std.fs.max_path_bytes]u8 = undefined;
            const routes_path = try std.fmt.bufPrint(&pb[0], "{s}/route-{d:0>2}.u16", .{ self.opts.capture_dir, layer });
            const rf = try rowsFile(self.a, &pb[1], self.opts.capture_dir, layer);
            ids = try dsv41.readRoutes(self.a, self.io, routes_path, g.experts);
            const tokens = ids.len / self.cfg.moe_top_k;
            if (ids.len % self.cfg.moe_top_k != 0 or try dsv41.fileSize(self.a, rf.path) != tokens * g.hidden * rf.itemsize) return error.CaptureRowsMismatch;
            x = try dsv41.fileArray(self.a, rf.path, tokens, g.hidden, rf.dtype, rf.itemsize);
            rh = try hessians.RowsHessians.init(self.a, self.s, self.src, layer, false, geom, x.?, ids, self.cfg.moe_top_k);
            rh.?.arch = .step5_vl;
            rh.?.limit = self.cfg.swigluLimit(layer);
            rh.?.post_silu_clamp = true;
        }
        const provenance = [_][2][]const u8{
            .{ "encoder", self.opts.version },
            .{ "quantizer", "ldlq" },
            .{ "synthetic", "false" },
            .{ "hessian", self.opts.codes.hessian() },
            .{ "calib_tokens", try std.fmt.bufPrint(&tok_buf, "{d}", .{ids.len / self.cfg.moe_top_k}) },
            .{ "hessian_min_rows", try std.fmt.bufPrint(&rows_buf, "{d}", .{self.opts.min_rows}) },
            .{ "pin_pass", try std.fmt.bufPrint(&pin_buf, "{d}", .{self.opts.pin_pass}) },
            .{ "pack_revision", self.revision },
        };
        const stats = try convert.convertQwenLayer(self.a, self.s, self.io, self.out, self.src, layer, false, geom, .{
            .rate = widest,
            .dec = self.opts.expert_dec,
            .min_rows = self.opts.min_rows,
            .batch = self.opts.batch,
            .pin_pass = self.opts.pin_pass,
            .provenance = &provenance,
            .classes = classes,
            .arch = .step5_vl,
            .naming = .{ .nest = try std.fmt.bufPrint(&nest_buf, "model.layers.{d}", .{layer}), .file = file, .pair_major = self.pair_major },
        }, if (rh) |*r| r.hessianSource() else null);
        self.stages.merge(&stats.stages);
        self.summary.short_banks += if (self.opts.codes == .capture) stats.gate_up_identity + stats.down_identity else 0;
        self.summary.bytes_written += try fileBytes(self.io, self.out, file);
        self.summary.expert_layers += 1;
        self.summary.expert_groups += classes.len;
    }
};

fn fileBytes(io: std.Io, dir: std.Io.Dir, name: []const u8) !u64 {
    const stat = try dir.statFile(io, name, .{});
    return stat.size;
}

/// Maps every Step-5 linear base name (both STQ banks and kept BF16/F32 linears) to its `step5_forward.TapKind` sum.
/// `model.embed_tokens` and vision/projector tensors are untapped (null).
pub fn tapKindOf(base: []const u8) ?struct { name: []const u8, layer: ?u32 } {
    if (std.mem.eql(u8, base, "lm_head")) return .{ .name = "head_in", .layer = null };
    const pre = "model.layers.";
    if (!std.mem.startsWith(u8, base, pre)) return null;
    const dot = std.mem.indexOfScalarPos(u8, base, pre.len, '.') orelse return null;
    const layer = std.fmt.parseInt(u32, base[pre.len..dot], 10) catch return null;
    const leaf = base[dot + 1 ..];
    const table = [_]struct { []const u8, []const u8 }{
        .{ "self_attn.q_proj", "attn_in" },
        .{ "self_attn.k_proj", "attn_in" },
        .{ "self_attn.v_proj", "attn_in" },
        .{ "self_attn.g_proj", "attn_in" },
        .{ "self_attn.sparse_indexer_q", "attn_in" },
        .{ "self_attn.sparse_indexer_k", "attn_in" },
        .{ "self_attn.sparse_indexer_z", "attn_in" },
        .{ "self_attn.sparse_indexer_w", "attn_in" },
        .{ "self_attn.o_proj", "o_in" },
        .{ "mlp.gate_proj", "ffn_in" },
        .{ "mlp.up_proj", "ffn_in" },
        .{ "mlp.down_proj", "shared_act" },
        .{ "share_expert.gate_proj", "ffn_in" },
        .{ "share_expert.up_proj", "ffn_in" },
        .{ "share_expert.down_proj", "shared_act" },
        .{ "moe.gate", "ffn_in" },
        .{ "eh_proj", "eh_in" },
        .{ "transformer.shared_head.output", "shared_head_in" },
    };
    for (table) |row| if (std.mem.eql(u8, leaf, row[0])) return .{ .name = row[1], .layer = layer };
    return null;
}

const RowsFile = struct { path: []const u8, dtype: mlx.mlx_dtype, itemsize: usize };

fn rowsFile(a: std.mem.Allocator, buf: []u8, capture_dir: []const u8, layer: usize) !RowsFile {
    const forms = [_]struct { ext: []const u8, dtype: mlx.mlx_dtype, itemsize: usize }{
        .{ .ext = "bf16", .dtype = .bfloat16, .itemsize = 2 },
        .{ .ext = "f32", .dtype = .float32, .itemsize = 4 },
    };
    var found: ?usize = null;
    for (forms, 0..) |f, i| {
        const path = try std.fmt.bufPrint(buf, "{s}/mlp-in-{d:0>2}.{s}", .{ capture_dir, layer, f.ext });
        _ = dsv41.fileSize(a, path) catch |err| if (err == error.CaptureFileMissing) continue else return err;
        if (found != null) return error.CaptureRowsAmbiguous;
        found = i;
    }
    const f = forms[found orelse return error.CaptureFileMissing];
    return .{ .path = try std.fmt.bufPrint(buf, "{s}/mlp-in-{d:0>2}.{s}", .{ capture_dir, layer, f.ext }), .dtype = f.dtype, .itemsize = f.itemsize };
}

fn sha256Hex(bytes: []const u8) [64]u8 {
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(bytes, &digest, .{});
    return std.fmt.bytesToHex(digest, .lower);
}

fn checkCaptureManifest(a: std.mem.Allocator, io: std.Io, capture_dir: []const u8, source_config_raw: []const u8, source_index_raw: []const u8) !void {
    const trimmed = std.mem.trimEnd(u8, capture_dir, "/");
    const parent_path = std.fs.path.dirname(trimmed) orelse return error.CaptureManifestMissing;
    var parent = std.Io.Dir.cwd().openDir(io, parent_path, .{}) catch |err| {
        return if (err == error.FileNotFound) error.CaptureManifestMissing else err;
    };
    defer parent.close(io);

    const manifest_raw = parent.readFileAlloc(io, "layer-major.json", a, .limited(1 << 20)) catch |err| {
        return if (err == error.FileNotFound) error.CaptureManifestMissing else err;
    };
    defer a.free(manifest_raw);
    const parsed = std.json.parseFromSlice(std.json.Value, a, manifest_raw, .{}) catch return error.CaptureManifestInvalid;
    defer parsed.deinit();
    if (parsed.value != .object) return error.CaptureManifestInvalid;
    const obj = parsed.value.object;
    const cfg_sha = obj.get("config_sha256") orelse return error.CaptureManifestInvalid;
    const idx_sha = obj.get("index_sha256") orelse return error.CaptureManifestInvalid;
    if (cfg_sha != .string or cfg_sha.string.len != 64 or idx_sha != .string or idx_sha.string.len != 64)
        return error.CaptureManifestInvalid;

    const want_cfg = sha256Hex(source_config_raw);
    const want_idx = sha256Hex(source_index_raw);
    if (!std.mem.eql(u8, cfg_sha.string, &want_cfg) or !std.mem.eql(u8, idx_sha.string, &want_idx))
        return error.CaptureSourceMismatch;

    if (parent.readFileAlloc(io, "progress.json", a, .limited(1 << 20))) |prog_raw| {
        defer a.free(prog_raw);
        const prog = std.json.parseFromSlice(std.json.Value, a, prog_raw, .{}) catch return error.CaptureIncomplete;
        defer prog.deinit();
        if (prog.value != .object) return error.CaptureIncomplete;
        const done = prog.value.object.get("complete") orelse return error.CaptureIncomplete;
        if (done != .bool or !done.bool) return error.CaptureIncomplete;
    } else |err| if (err != error.FileNotFound) return err;
}

fn checkCapture(a: std.mem.Allocator, io: std.Io, src: *const source.SafetensorsSource, cfg: *const step5_config.Config, source_config_raw: []const u8, source_index_raw: []const u8, capture_dir: []const u8, layers: []const u32, head: bool) !void {
    try checkCaptureManifest(a, io, capture_dir, source_config_raw, source_index_raw);
    var dir = try std.Io.Dir.cwd().openDir(io, capture_dir, .{});
    defer dir.close(io);
    var pb: [std.fs.max_path_bytes]u8 = undefined;
    var nb: [128]u8 = undefined;
    for (layers) |l| if (cfg.isMoeLayer(l)) {
        const locs = try expertLocs(src, l);
        const hidden = locs.gate.shape[2];
        const routes = try dsv41.fileSize(a, try std.fmt.bufPrint(&pb, "{s}/route-{d:0>2}.u16", .{ capture_dir, l }));
        if (routes % (2 * cfg.moe_top_k) != 0) return error.CaptureRowsMismatch;
        const rf = try rowsFile(a, &pb, capture_dir, l);
        if (try dsv41.fileSize(a, rf.path) != routes / (2 * cfg.moe_top_k) * hidden * rf.itemsize) return error.CaptureRowsMismatch;
    };
    for (0..layers.len + @intFromBool(head)) |i| {
        const layer: ?u32 = if (i < layers.len) layers[i] else null;
        const file = if (layer) |l| try std.fmt.bufPrint(&pb, "trunk-{d:0>2}.safetensors", .{l}) else "trunk-head.safetensors";
        var header = trunk_from.readHeader(a, io, dir, file) catch |err| return if (err == error.FileNotFound) error.CaptureSumMissing else err;
        defer header.parsed.deinit();
        var it = src.tensors.iterator();
        while (it.next()) |e| {
            const name = e.key_ptr.*;
            if (!std.mem.endsWith(u8, name, ".weight") or e.value_ptr.shape.len != 2) continue;
            const kind = tapKindOf(name[0 .. name.len - ".weight".len]) orelse continue;
            if (!std.meta.eql(kind.layer, layer)) continue;
            const key = if (kind.layer) |l| try std.fmt.bufPrint(&nb, "layers.{d}.{s}", .{ l, kind.name }) else kind.name;
            var rb: [136]u8 = undefined;
            if (header.root.get(try std.fmt.bufPrint(&rb, "{s}.rows", .{key})) == null) return error.CaptureSumMissing;
            const gram = try trunk_from.Tensor.of(a, header.root.get(key) orelse return error.CaptureSumMissing);
            defer gram.deinit(a);
            const in = e.value_ptr.shape[1];
            if (!std.mem.eql(u8, gram.dtype, "F32") or !std.mem.eql(usize, gram.shape, &.{ in, in })) return error.CaptureSumShape;
        }
    }
}

pub const ExpertGeometry = struct { experts: usize, hidden: usize, inter: usize };

const ExpertLocs = struct { gate: source.TensorLoc, up: source.TensorLoc, down: source.TensorLoc };

fn expertLocs(src: *const source.SafetensorsSource, layer: u32) !ExpertLocs {
    var nb: [3][128]u8 = undefined;
    return .{
        .gate = src.tensors.get(try std.fmt.bufPrint(&nb[0], "model.layers.{d}.moe.gate_proj.weight", .{layer})) orelse return error.SourceTensorMissing,
        .up = src.tensors.get(try std.fmt.bufPrint(&nb[1], "model.layers.{d}.moe.up_proj.weight", .{layer})) orelse return error.SourceTensorMissing,
        .down = src.tensors.get(try std.fmt.bufPrint(&nb[2], "model.layers.{d}.moe.down_proj.weight", .{layer})) orelse return error.SourceTensorMissing,
    };
}

/// Validates 3D `bf16_split` banks (`gate/up`: `[E, I, H]`, `down`: `[E, H, I]`) on the 128 grid.
fn expertGeometry(gate: source.TensorLoc, up: source.TensorLoc, down: source.TensorLoc) !ExpertGeometry {
    if (gate.shape.len != 3 or up.shape.len != 3 or down.shape.len != 3) return error.Step5ExpertLayout;
    if (!std.mem.eql(u8, gate.dtype, "BF16") or !std.mem.eql(u8, up.dtype, "BF16") or !std.mem.eql(u8, down.dtype, "BF16")) return error.Step5ExpertLayout;
    const g = ExpertGeometry{ .experts = gate.shape[0], .inter = gate.shape[1], .hidden = gate.shape[2] };
    if (up.shape[0] != g.experts or up.shape[1] != g.inter or up.shape[2] != g.hidden) return error.Step5ExpertLayout;
    if (down.shape[0] != g.experts or down.shape[1] != g.hidden or down.shape[2] != g.inter) return error.Step5ExpertLayout;
    if (g.hidden % 128 != 0 or g.inter % 128 != 0) return error.Step5ExpertsOffGrid;
    return g;
}

fn uniformClasses(a: std.mem.Allocator, experts: usize, rate: format.Rate) ![]convert.Class {
    const ids = try a.alloc(u32, experts);
    errdefer a.free(ids);
    for (ids, 0..) |*v, e| v.* = @intCast(e);
    const out = try a.alloc(convert.Class, 1);
    out[0] = .{ .gate_up = rate, .down = rate, .ids = ids };
    return out;
}

fn freeClasses(a: std.mem.Allocator, classes: []convert.Class) void {
    for (classes) |c| a.free(c.ids);
    a.free(classes);
}

fn writeIndex(w: *Writer) !void {
    const a = w.a;
    var entries = std.ArrayList(pack.IndexEntry).empty;
    defer {
        for (entries.items) |e| {
            a.free(e.tensor);
            a.free(e.file);
        }
        entries.deinit(a);
    }
    var pads = std.ArrayList(pack.IndexEntry).empty;
    defer {
        for (pads.items) |e| {
            a.free(e.tensor);
            a.free(e.file);
        }
        pads.deinit(a);
    }
    var total: u64 = 0;
    var it = w.out.iterate();
    while (try it.next(w.io)) |entry| {
        if (entry.kind != .file or !std.mem.startsWith(u8, entry.name, "model-") or !std.mem.endsWith(u8, entry.name, ".safetensors")) continue;
        const z = try std.fmt.allocPrintSentinel(a, "{s}/{s}", .{ w.opts.out_dir, entry.name }, 0);
        defer a.free(z);
        total += try pack.appendShardEntries(a, z, entry.name, &entries);
        try pack.appendPadEntries(a, z, entry.name, &pads);
    }
    const body = if (w.pair_major) try dsv41.pairMajorIndex(a, entries.items, pads.items, total) else try pack.buildIndex(a, entries.items, total);
    defer a.free(body);
    try shard.writeAtomicSynced(w.io, w.out, "model.safetensors.index.json", body);
}

fn buildConfig(a: std.mem.Allocator, source_config: []const u8, widest: format.Rate, opts: *const Options, revision: []const u8, version: []const u8, pair_major: bool) ![]u8 {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const ar = arena.allocator();
    const parsed = std.json.parseFromSliceLeaky(std.json.Value, ar, source_config, .{}) catch return error.SourceConfigInvalid;
    if (parsed != .object) return error.SourceConfigInvalid;
    var root = parsed.object;
    var k_buf: [2][16]u8 = undefined;
    for ([_]struct { key: []const u8, dec: format.Decode, k: []const u8, pair_major: bool }{
        .{ .key = "expert_quant", .dec = opts.expert_dec, .k = widest.kText(&k_buf[0]), .pair_major = pair_major },
        .{ .key = "trunk_quant", .dec = trunk_dec, .k = widestTrunkRate(opts).kText(&k_buf[1]), .pair_major = false },
    }) |q| {
        const spec = pack.expertQuant(q.dec, q.k, &.{});
        var o = std.json.ObjectMap.empty;
        if (q.pair_major) try o.put(ar, "tile_order", .{ .string = "pair_major" });
        try o.put(ar, "format", .{ .string = spec.format });
        try o.put(ar, "k", .{ .number_string = spec.k_text });
        try o.put(ar, "codebook", .{ .string = spec.codebook });
        try o.put(ar, "window", .{ .integer = spec.window });
        try o.put(ar, "codebook_table", .{ .string = spec.table.? });
        try o.put(ar, "codebook_digest", .{ .string = spec.digest.? });
        try o.put(ar, "encoder", .{ .string = version });
        try o.put(ar, "hessian", .{ .string = opts.codes.hessian() });
        if (std.mem.eql(u8, q.key, "expert_quant")) if (opts.plan) |p| try o.put(ar, "rate_plan_sha256", .{ .string = &p.sha256 });
        try root.put(ar, q.key, .{ .object = o });
    }
    try root.put(ar, "synthetic", .{ .bool = opts.codes == .synthetic });
    var rev = std.json.ObjectMap.empty;
    try rev.put(ar, "id", .{ .string = revision });
    try rev.put(ar, "unstamped", .{ .array = std.json.Array.init(ar) });
    try root.put(ar, "pack_revision", .{ .object = rev });
    return std.json.Stringify.valueAlloc(a, std.json.Value{ .object = root }, .{ .whitespace = .indent_2 });
}

/// Streaming SHA-256 over `trunk-head.safetensors` and every requested layer's capture inputs in ascending
/// layer order (`trunk-LL.safetensors`, plus `route-LL.u16` and `mlp-in-LL.*` on MoE layers).
fn captureDigest(a: std.mem.Allocator, io: std.Io, capture_dir: []const u8, cfg: *const step5_config.Config, layers: []const u32) ![32]u8 {
    var dir = try std.Io.Dir.cwd().openDir(io, capture_dir, .{});
    defer dir.close(io);
    const chunk = try a.alloc(u8, 1 << 20);
    defer a.free(chunk);
    const sorted = try a.dupe(u32, layers);
    defer a.free(sorted);
    std.mem.sortUnstable(u32, sorted, {}, std.sort.asc(u32));

    var h = std.crypto.hash.sha2.Sha256.init(.{});
    try dsv41.hashCaptureFile(io, dir, "trunk-head.safetensors", &h, chunk);
    var nb: [64]u8 = undefined;
    var pb: [std.fs.max_path_bytes]u8 = undefined;
    var prev: ?u32 = null;
    for (sorted) |l| {
        if (prev != null and prev.? == l) continue;
        prev = l;
        try dsv41.hashCaptureFile(io, dir, try std.fmt.bufPrint(&nb, "trunk-{d:0>2}.safetensors", .{l}), &h, chunk);
        if (cfg.isMoeLayer(l)) {
            try dsv41.hashCaptureFile(io, dir, try std.fmt.bufPrint(&nb, "route-{d:0>2}.u16", .{l}), &h, chunk);
            const rf = try rowsFile(a, &pb, capture_dir, l);
            try dsv41.hashCaptureFile(io, dir, std.fs.path.basename(rf.path), &h, chunk);
        }
    }
    return h.finalResult();
}

fn revisionId(buf: []u8, opts: *const Options, source_config: []const u8, index: []const u8, capture_digest: []const u8) ![]const u8 {
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    var k_buf: [16]u8 = undefined;
    h.update("step5");
    h.update(opts.version);
    h.update(opts.rate.kText(&k_buf));
    if (opts.plan) |p| h.update(&p.sha256);
    h.update(std.mem.asBytes(&opts.seed));
    h.update(@tagName(opts.codes));
    h.update(@tagName(opts.expert_dec.codebook));
    const win_bits = opts.expert_dec.window.bits();
    h.update(std.mem.asBytes(&win_bits));
    if (opts.expert_dec.table) |tab| {
        h.update(&.{ 1, tab });
    } else {
        h.update(&.{0});
    }
    h.update(std.mem.asBytes(&opts.pin_pass));
    h.update(&.{@intFromBool(opts.include_mtp)});
    h.update(opts.trunk_rate.kText(&k_buf));
    h.update(opts.head_rate.kText(&k_buf));
    h.update(source_config);
    h.update(index);
    h.update(capture_digest);
    h.update(std.mem.asBytes(&opts.min_rows));
    const hex = std.fmt.bytesToHex(h.finalResult(), .lower);
    return std.fmt.bufPrint(buf, "{s}-{s}", .{ switch (opts.codes) {
        .synthetic => "synthetic",
        .identity_hessian => "identity",
        .capture => "capture",
    }, hex[0..12] });
}

fn sayStages(sink: ?Sink, label: []const u8, stages: *const stages_mod.Stages) void {
    var buf: [448]u8 = undefined;
    var sw = std.Io.Writer.fixed(&buf);
    stages.write(&sw) catch {};
    say(sink, "{s}: {s}", .{ label, sw.buffered() });
}

fn secondsBetween(from: std.Io.Timestamp, to: std.Io.Timestamp) f64 {
    return @as(f64, @floatFromInt(from.durationTo(to).nanoseconds)) / 1e9;
}

/// Converts a Step-5-Preview BF16 checkpoint into a `pair_major` STQ pack (`trellis_pm`).
pub fn run(a: std.mem.Allocator, io: std.Io, opts: Options, sink: ?Sink) !Summary {
    return runLayout(a, io, opts, sink, true);
}

/// `run` with explicit tile order; `pair_major = false` is test-only reference against which pair-major output is checked.
fn runLayout(a: std.mem.Allocator, io: std.Io, opts: Options, sink: ?Sink, pair_major: bool) !Summary {
    if (!encode.searchable(opts.expert_dec, opts.rate) or !encode.searchable(trunk_dec, opts.trunk_rate) or !encode.searchable(trunk_dec, opts.head_rate))
        return error.RateUnsupported;
    const cwd = std.Io.Dir.cwd();
    var src_dir = try cwd.openDir(io, opts.model_dir, .{ .iterate = true });
    defer src_dir.close(io);
    const conf = try readConfig(a, io, src_dir);
    defer a.free(conf.raw);
    const cfg = conf.cfg;
    for (0..cfg.num_hidden_layers) |l| if (cfg.isMoeLayer(l)) {
        const lim = cfg.swigluLimit(l);
        if (lim != @round(lim)) return error.SwigluLimitNotWhole;
    };
    if (opts.plan) |plan| {
        if (plan.layers.len != cfg.num_hidden_layers) return error.RateUnsupported;
        for (plan.layers) |cl| if (cl) |classes| for (classes) |c| for ([2]format.Rate{ c.gate_up, c.down }) |r| {
            if (!encode.searchable(opts.expert_dec, r)) return error.RateUnsupported;
        };
    }

    var src = try source.SafetensorsSource.open(a, io, src_dir);
    defer src.deinit();

    var entries = std.StringHashMap(census.Entry).init(a);
    defer entries.deinit();
    var skipped_mtp: usize = 0;
    var mtp_layers = std.ArrayList(u32).empty;
    defer mtp_layers.deinit(a);
    var tit = src.tensors.iterator();
    while (tit.next()) |t| {
        const entry = try census.roleOf(&cfg, t.key_ptr.*);
        if (entry.role == .mtp) {
            if (!opts.include_mtp) {
                skipped_mtp += 1;
            } else if (opts.only_layers == null) {
                const ml = entry.layer.?;
                if (std.mem.indexOfScalar(u32, mtp_layers.items, ml) == null) try mtp_layers.append(a, ml);
            }
        }
        try entries.put(t.key_ptr.*, entry);
    }
    std.mem.sortUnstable(u32, mtp_layers.items, {}, std.sort.asc(u32));

    // Validate every MoE layer's 3D bf16_split banks on the 128 grid before writing anything.
    for (0..cfg.num_hidden_layers) |l| if (cfg.isMoeLayer(l)) {
        const locs = try expertLocs(&src, @intCast(l));
        const g = try expertGeometry(locs.gate, locs.up, locs.down);
        if (g.experts != cfg.moe_num_experts or g.hidden != cfg.hidden_size or g.inter != cfg.moe_intermediate_size)
            return error.Step5ExpertLayout;
    };

    if (opts.codes != .synthetic) {
        if (builtin.is_test) {
            try hessians.ensureTf32Env();
        } else {
            try hessians.ensureTf32Off();
        }
    }
    var out = try pack.openOutputDir(io, opts.out_dir, opts.resuming);
    defer out.close(io);
    if (opts.resuming and !try pack.hasPublishedShard(io, out)) return error.ResumeNothingToResume;

    const index_raw = src_dir.readFileAlloc(io, "model.safetensors.index.json", a, .limited(64 << 20)) catch try a.dupe(u8, "");
    defer a.free(index_raw);
    var summary = Summary{ .skipped_mtp = skipped_mtp };
    const layers: []const u32 = opts.only_layers orelse blk: {
        const all = try a.alloc(u32, cfg.num_hidden_layers);
        for (all, 0..) |*v, i| v.* = @intCast(i);
        break :blk all;
    };
    defer if (opts.only_layers == null) a.free(layers);
    for (layers) |layer| if (layer >= cfg.num_hidden_layers) return error.LayerOutOfRange;
    var cap_digest: [32]u8 = undefined;
    if (opts.codes == .capture) {
        try checkCapture(a, io, &src, &cfg, conf.raw, index_raw, opts.capture_dir, layers, opts.only_layers == null);
        cap_digest = try captureDigest(a, io, opts.capture_dir, &cfg, layers);
    }
    const revision = try revisionId(&summary.pack_revision, &opts, conf.raw, index_raw, if (opts.codes == .capture) &cap_digest else "");
    summary.pack_revision_len = revision.len;

    const pool = try pool_mod.Pool.init(a, @max(1, @min(pool_mod.cpuCount(), 16) - 1));
    defer pool.deinit();
    var w = Writer{
        .s = mlx.gpuStream(),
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
        .rounded = std.StringHashMap(dsv41.Dense).init(a),
    };
    defer w.deinit();

    var widest = opts.rate;
    // Validate every existing shard's revision, tile order, and payload length up front so a mismatched or
    // truncated `--resume` never writes a partial shard, and refuse `--resume` with zero resumable shards.
    if (opts.resuming) {
        var check_buf: [64]u8 = undefined;
        var found_shards: usize = 0;
        for (layers) |layer| {
            if (cfg.isMoeLayer(layer) and try w.resumable(try layerExpertsFile(&check_buf, layer), true)) found_shards += 1;
            if (try w.resumable(try layerTrunkFile(&check_buf, layer), false)) found_shards += 1;
        }
        for (mtp_layers.items) |ml| {
            if (try w.resumable(try layerMtpFile(&check_buf, ml), false)) found_shards += 1;
        }
        if (opts.only_layers == null and try w.resumable(globals_file, false)) found_shards += 1;
        if (found_shards == 0) return error.ResumeNothingToResume;
    }
    const perms = try a.alloc(?[]u32, layers.len);
    defer a.free(perms);
    @memset(perms, null);
    defer for (perms) |p| if (p) |x| a.free(x);
    for (layers, perms) |layer, *perm| {
        if (!cfg.isMoeLayer(layer)) continue;
        const t0 = std.Io.Timestamp.now(io, .awake);
        var owned: ?[]convert.Class = null;
        defer if (owned) |c| freeClasses(a, c);
        const classes: []const convert.Class = (if (opts.plan) |p| p.classes(layer) else null) orelse blk: {
            owned = try uniformClasses(a, cfg.moe_num_experts, opts.rate);
            break :blk owned.?;
        };
        for (classes) |c| widest.n = @max(widest.n, @max(c.gate_up.n, c.down.n));
        perm.* = try rate_plan.permutation(a, classes);
        var eb: [64]u8 = undefined;
        const file = try layerExpertsFile(&eb, layer);
        if (try w.resumable(file, true)) {
            summary.experts_resumed += 1;
            continue;
        }
        try w.writeExperts(layer, classes, file);
        say(sink, "layer {d}/{d} experts: {d:.1} s", .{ layer + 1, cfg.num_hidden_layers, secondsBetween(t0, std.Io.Timestamp.now(io, .awake)) });
        sayStages(sink, "experts stages", &w.stages);
        w.stages = .{};
    }

    const Pending = struct { unit: Unit, file: []const u8, perm: ?[]const u32 };
    const name_bufs = try a.alloc([32]u8, layers.len);
    defer a.free(name_bufs);
    const mtp_bufs = try a.alloc([32]u8, mtp_layers.items.len);
    defer a.free(mtp_bufs);
    var pending = std.ArrayList(Pending).empty;
    defer pending.deinit(a);
    for (layers, perms, name_bufs) |layer, perm, *nb| {
        try pending.append(a, .{ .unit = .{ .layer = layer }, .file = try layerTrunkFile(nb, layer), .perm = perm });
    }
    for (mtp_layers.items, mtp_bufs) |ml, *nb| {
        try pending.append(a, .{ .unit = .{ .layer = ml }, .file = try layerMtpFile(nb, ml), .perm = null });
    }
    if (opts.only_layers == null) {
        try pending.append(a, .{ .unit = .globals, .file = globals_file, .perm = null });
    }
    var units = std.ArrayList(Unit).empty;
    defer units.deinit(a);
    var kept: usize = 0;
    for (pending.items) |p| {
        if (try w.resumable(p.file, false)) {
            summary.units_resumed += 1;
            continue;
        }
        try units.append(a, p.unit);
        pending.items[kept] = p;
        kept += 1;
    }
    pending.shrinkRetainingCapacity(kept);
    if (opts.codes != .synthetic) {
        const t0 = std.Io.Timestamp.now(io, .awake);
        try w.roundTrunk(units.items);
        say(sink, "trunk banks: {d:.1} s", .{secondsBetween(t0, std.Io.Timestamp.now(io, .awake))});
        sayStages(sink, "trunk stages", &w.stages);
    }
    for (pending.items) |p| try w.writeUnit(p.unit, p.file, p.perm);
    if (opts.only_layers != null) return summary;

    try writeIndex(&w);
    _ = try pack.copySidecars(a, io, src_dir, out);
    const config = try buildConfig(a, conf.raw, widest, &opts, revision, opts.version, pair_major);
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
        const dir = try std.fmt.bufPrint(&path_buf, "{s}/sushi-step5-id-{d}", .{ std.mem.trimEnd(u8, tmp_root, "/"), std.c.getpid() });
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

/// Shared identity-sum `.capture` pack for `STEP5_BF16_TINY_STQ` across capture tests so `test-encoder` runs the
/// full 8-backbone + globals + MTP identity-capture pass once instead of repeating it in multiple tests.
const CaptureIdCache = struct {
    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    var root_len: usize = 0;
    var calib_buf: [std.fs.max_path_bytes]u8 = undefined;
    var calib_len: usize = 0;
    var pack_buf: [std.fs.max_path_bytes]u8 = undefined;
    var pack_len: usize = 0;
    var src_buf: [std.fs.max_path_bytes]u8 = undefined;
    var src_len: usize = 0;
    var summary: Summary = undefined;
    var atexit_set: bool = false;

    fn cleanup() callconv(.c) void {
        if (root_len == 0) return;
        const io = std.Io.Threaded.global_single_threaded.io();
        std.Io.Dir.cwd().deleteTree(io, root_buf[0..root_len]) catch {};
        root_len = 0;
        calib_len = 0;
        pack_len = 0;
    }

    fn get(io: std.Io, src_root: []const u8) !struct { calib_dir: []const u8, pack_dir: []const u8, summary: Summary } {
        if (root_len != 0 and std.mem.eql(u8, src_buf[0..src_len], src_root)) {
            return .{ .calib_dir = calib_buf[0..calib_len], .pack_dir = pack_buf[0..pack_len], .summary = summary };
        }
        cleanup();
        const a = testing.allocator;
        const tmp_root = if (std.c.getenv("TMPDIR")) |p| std.mem.span(p) else "/tmp";
        const root = try std.fmt.bufPrint(&root_buf, "{s}/sushi-step5-capid-{d}", .{ std.mem.trimEnd(u8, tmp_root, "/"), std.c.getpid() });
        std.Io.Dir.cwd().deleteTree(io, root) catch {};
        if (!atexit_set) {
            _ = atexit(cleanup);
            atexit_set = true;
        }
        errdefer std.Io.Dir.cwd().deleteTree(io, root) catch {};
        const calib_dir = try std.fmt.bufPrint(&calib_buf, "{s}/calib", .{root});
        const pack_dir = try std.fmt.bufPrint(&pack_buf, "{s}/pack", .{root});

        var src_dir = try std.Io.Dir.cwd().openDir(io, src_root, .{ .iterate = true });
        defer src_dir.close(io);
        const conf = try readConfig(a, io, src_dir);
        defer a.free(conf.raw);
        var src = try source.SafetensorsSource.open(a, io, src_dir);
        defer src.deinit();
        try writeCalib(a, io, calib_dir, src_dir, &src, &conf.cfg, 8, true, "");
        const sum = try run(a, io, .{ .model_dir = src_root, .out_dir = pack_dir, .rate = .{ .n = 64 }, .codes = .capture, .capture_dir = calib_dir, .version = "test" }, null);

        @memcpy(src_buf[0..src_root.len], src_root);
        src_len = src_root.len;
        summary = sum;
        root_len = root.len;
        calib_len = calib_dir.len;
        pack_len = pack_dir.len;
        return .{ .calib_dir = calib_dir, .pack_dir = pack_dir, .summary = summary };
    }
};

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

fn packOrderTiles(a: std.mem.Allocator, pm: st.TensorView, index: usize, it: usize, ot: usize, n: usize) ![]u16 {
    const per = it * ot * n;
    const out = try a.alloc(u16, per);
    api.group_layout.tileMajorInverse(u16, out, st.slice(u16, pm)[index * per ..][0..per], it, ot, n);
    return out;
}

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

fn columnScale(i: usize) f32 {
    return std.math.pow(f32, 10, @as(f32, @floatFromInt(i % 17)) / 8 - 1);
}

fn bf16At(raw: []const u8, i: usize) f32 {
    return @bitCast(@as(u32, std.mem.readInt(u16, raw[i * 2 ..][0..2], .little)) << 16);
}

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

fn writeCalib(a: std.mem.Allocator, io: std.Io, calib_dir: []const u8, src_dir: std.Io.Dir, src: *const source.SafetensorsSource, cfg: *const step5_config.Config, tokens: usize, identity: bool, omit: []const u8) !void {
    return writeCalibLayers(a, io, calib_dir, src_dir, src, cfg, tokens, identity, omit, null);
}

fn writeCalibLayers(
    a: std.mem.Allocator,
    io: std.Io,
    calib_dir: []const u8,
    src_dir: std.Io.Dir,
    src: *const source.SafetensorsSource,
    cfg: *const step5_config.Config,
    tokens: usize,
    identity: bool,
    omit: []const u8,
    only_layers: ?[]const u32,
) !void {
    var prng = std.Random.DefaultPrng.init(0x57e5_ca11);
    const r = prng.random();
    try io_util.makeDirPath(io, calib_dir);
    // Write `layer-major.json` + `progress.json` in the parent capture dir, matching `step5_layer_major`.
    {
        const trimmed = std.mem.trimEnd(u8, calib_dir, "/");
        const parent_path = std.fs.path.dirname(trimmed) orelse return error.CaptureManifestMissing;
        var parent = try std.Io.Dir.cwd().openDir(io, parent_path, .{});
        defer parent.close(io);
        const cfg_raw = try src_dir.readFileAlloc(io, "config.json", a, .limited(1 << 20));
        defer a.free(cfg_raw);
        const idx_raw = src_dir.readFileAlloc(io, "model.safetensors.index.json", a, .limited(64 << 20)) catch try a.dupe(u8, "");
        defer a.free(idx_raw);
        const cfg_sha = sha256Hex(cfg_raw);
        const idx_sha = sha256Hex(idx_raw);
        const manifest = try std.fmt.allocPrint(a, "{{\"config_sha256\":\"{s}\",\"index_sha256\":\"{s}\"}}\n", .{ cfg_sha, idx_sha });
        defer a.free(manifest);
        try parent.writeFile(io, .{ .sub_path = "layer-major.json", .data = manifest });
        try parent.writeFile(io, .{ .sub_path = "progress.json", .data = "{\"complete\":true}\n" });
    }
    const wantLayer = struct {
        fn has(filter: ?[]const u32, layer: usize, head_l: usize) bool {
            const list = filter orelse return true;
            if (layer == head_l) return true;
            for (list) |x| if (x == layer) return true;
            return false;
        }
    }.has;
    var dir = try std.Io.Dir.cwd().openDir(io, calib_dir, .{});
    defer dir.close(io);
    var nb: [96]u8 = undefined;
    const hid = cfg.hidden_size;
    for (0..cfg.num_hidden_layers) |l| if (cfg.isMoeLayer(l) and wantLayer(only_layers, l, cfg.num_hidden_layers)) {
        const picks = try a.alloc(u16, tokens * cfg.moe_top_k);
        defer a.free(picks);
        for (0..tokens) |t| {
            var k: usize = 0;
            while (k < cfg.moe_top_k) {
                const e: u16 = r.uintLessThan(u16, @intCast(cfg.moe_num_experts));
                if (std.mem.indexOfScalar(u16, picks[t * cfg.moe_top_k ..][0..k], e) != null) continue;
                picks[t * cfg.moe_top_k + k] = e;
                k += 1;
            }
        }
        try dir.writeFile(io, .{ .sub_path = try std.fmt.bufPrint(&nb, "route-{d:0>2}.u16", .{l}), .data = std.mem.sliceAsBytes(picks) });
        const rows = try a.alloc(u16, tokens * hid);
        defer a.free(rows);
        for (rows, 0..) |*v, i| v.* = @truncate(@as(u32, @bitCast(r.floatNorm(f32) * columnScale(i % hid))) >> 16);
        try dir.writeFile(io, .{ .sub_path = try std.fmt.bufPrint(&nb, "mlp-in-{d:0>2}.bf16", .{l}), .data = std.mem.sliceAsBytes(rows) });
    };
    for (0..cfg.num_hidden_layers + 1) |l| {
        if (!wantLayer(only_layers, l, cfg.num_hidden_layers)) continue;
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
            if (!std.mem.endsWith(u8, name, ".weight") or e.value_ptr.shape.len != 2) continue;
            const kind = tapKindOf(name[0 .. name.len - ".weight".len]) orelse continue;
            if ((kind.layer orelse cfg.num_hidden_layers) != l) continue;
            const key = if (kind.layer) |kl| try std.fmt.bufPrint(&nb, "layers.{d}.{s}", .{ kl, kind.name }) else kind.name;
            if (seen.contains(key) or std.mem.eql(u8, key, omit)) continue;
            const owned_key = try a.dupe(u8, key);
            errdefer a.free(owned_key);
            try seen.put(owned_key, {});
            const w = e.value_ptr.shape[1];
            const gram = try a.alloc(f32, w * w);
            defer a.free(gram);
            @memset(gram, 0);
            if (identity) {
                for (0..w) |i| gram[i * w + i] = 1;
            } else if (w > 512) {
                // Wide projections (`o_proj` w=3072) use an exact diagonal anisotropic Gram so test fixture
                // synthesis avoids multi-billion scalar outer-product loops on a single CPU core.
                for (0..w) |i| {
                    const sc = columnScale(i);
                    gram[i * w + i] = sc * sc * 64.0;
                }
            } else {
                const x = try a.alloc(f32, w);
                defer a.free(x);
                for (0..64) |_| {
                    for (x, 0..) |*v, i| v.* = r.floatNorm(f32) * columnScale(i);
                    for (0..w) |i| {
                        const xi = x[i];
                        for (i..w) |j| gram[i * w + j] += xi * x[j];
                    }
                }
                for (0..w) |i| for (i + 1..w) |j| {
                    gram[j * w + i] = gram[i * w + j];
                };
            }
            try b.add(key, "F32", &.{ w, w }, std.mem.sliceAsBytes(gram));
            var rb: [128]u8 = undefined;
            const n: i64 = if (identity) 1000 else 64;
            try b.add(try std.fmt.bufPrint(&rb, "{s}.rows", .{key}), "I64", &.{1}, std.mem.asBytes(&n));
        }
        const file = if (l == cfg.num_hidden_layers) "trunk-head.safetensors" else try std.fmt.bufPrint(&nb, "trunk-{d:0>2}.safetensors", .{l});
        try b.flush(io, dir, file, &.{});
    }
}

fn verifyPack(a: std.mem.Allocator, io: std.Io, src: *const source.SafetensorsSource, cfg: *const step5_config.Config, out_dir: []const u8, plan: ?*const rate_plan.Plan, summary: *const Summary, codes: Codes) !void {
    const uniform = try uniformClasses(a, cfg.moe_num_experts, .{ .n = 64 });
    defer freeClasses(a, uniform);
    var out = try std.Io.Dir.cwd().openDir(io, out_dir, .{ .iterate = true });
    defer out.close(io);
    var pk = try Pack.open(a, io, out);
    defer pk.deinit(a);

    const config_raw = try out.readFileAlloc(io, "config.json", a, .limited(1 << 20));
    defer a.free(config_raw);
    const config = try std.json.parseFromSlice(std.json.Value, a, config_raw, .{});
    defer config.deinit();
    const c = config.value.object;
    try testing.expectEqual(codes == .synthetic, c.get("synthetic").?.bool);
    const rev = c.get("pack_revision").?.object;
    try testing.expectEqualStrings(summary.revision(), rev.get("id").?.string);
    try testing.expectEqual(@as(usize, 0), rev.get("unstamped").?.array.items.len);
    const eq = c.get("expert_quant").?.object;
    if (plan) |p| try testing.expectEqualStrings(&p.sha256, (eq.get("rate_plan_sha256") orelse return error.RatePlanUnstamped).string);
    if (plan == null) try testing.expect(eq.get("rate_plan_sha256") == null);
    try testing.expectEqualStrings("pair_major", eq.get("tile_order").?.string);
    try testing.expectEqualStrings("stq", eq.get("format").?.string);
    try testing.expectEqualStrings("pair1", eq.get("codebook").?.string);
    try testing.expectEqualStrings("pair1-w16-v1", eq.get("codebook_table").?.string);
    try expectK(eq.get("k").?, 4);
    const tq = c.get("trunk_quant").?.object;
    try testing.expectEqualStrings("spec1", tq.get("codebook").?.string);
    try testing.expectEqualStrings("spec1-w15", tq.get("codebook_table").?.string);
    try expectK(tq.get("k").?, 6);
    _ = try step5_config.parseSlice(a, config_raw);

    // Every written shard carries pack_revision, synthetic, hessian, format, codebook, and layer shards stamp pair_major.
    var fit = pk.files.iterator();
    while (fit.next()) |fe| {
        const name = fe.key_ptr.*;
        const pf = fe.value_ptr;
        try testing.expectEqualStrings(summary.revision(), pf.file.metadata.get("pack_revision").?);
        try testing.expectEqualStrings(if (codes == .synthetic) "true" else "false", pf.file.metadata.get("synthetic").?);
        try testing.expectEqualStrings(codes.hessian(), pf.file.metadata.get("hessian").?);
        try testing.expectEqualStrings("stq", pf.file.metadata.get("format").?);
        if (std.mem.startsWith(u8, name, "model-layer-")) {
            try testing.expectEqualStrings("pair1", pf.file.metadata.get("codebook").?);
            try testing.expectEqualStrings("16", pf.file.metadata.get("window").?);
            try testing.expectEqualStrings("pair_major", pf.file.metadata.get("tile_order").?);
        } else {
            try testing.expectEqualStrings("spec1", pf.file.metadata.get("codebook").?);
        }
    }

    // Every written non-pad tensor in the pack index passes Step-5's census.
    var wit = pk.weight_map.iterator();
    while (wit.next()) |kv| {
        if (std.mem.startsWith(u8, kv.key_ptr.*, shard.pad_prefix)) continue;
        _ = try census.roleOf(cfg, kv.key_ptr.*);
    }

    // Trailing dense layer has no expert shard and keeps dense MLP as K6 STQ banks.
    const last_layer = cfg.num_hidden_layers - 1;
    try testing.expect(cfg.isDenseLayer(last_layer));
    var lbuf: [64]u8 = undefined;
    try testing.expectError(error.FileNotFound, out.statFile(io, try layerExpertsFile(&lbuf, last_layer), .{}));
    var nb: [192]u8 = undefined;
    try testing.expect(pk.get(try std.fmt.bufPrint(&nb, "model.layers.{d}.mlp.gate_proj.trellis", .{last_layer})) != null);
    try testing.expect(pk.get(try std.fmt.bufPrint(&nb, "model.layers.{d}.mlp.down_proj.trellis", .{last_layer})) != null);

    const verify_opts = Options{ .model_dir = "", .out_dir = "", .rate = .{ .n = 64 }, .codes = codes, .version = "test" };
    var forms: std.EnumArray(Form, usize) = .initFill(0);
    var it = src.tensors.iterator();
    while (it.next()) |e| {
        const name = e.key_ptr.*;
        const loc = e.value_ptr.*;
        const entry = try census.roleOf(cfg, name);
        const form = formOf(cfg, &verify_opts, entry.role, name, loc);
        forms.getPtr(form).* += 1;
        switch (form) {
            .skip => try testing.expect(pk.get(name) == null),
            .stored, .router => {
                const got = pk.get(name) orelse return error.TestTensorMissing;
                try testing.expectEqualStrings(loc.dtype, got.dtype);
                try testing.expectEqualSlices(usize, loc.shape, got.shape);
                const want = try src.readAllAlloc(a, name);
                defer a.free(want);
                if (form == .stored) {
                    try testing.expectEqualSlices(u8, want, got.bytes);
                } else {
                    const perm = try rate_plan.permutation(a, (if (plan) |p| p.classes(entry.layer.?).? else uniform));
                    defer a.free(perm);
                    const row = want.len / perm.len;
                    for (perm, 0..) |p, i| try testing.expectEqualSlices(u8, want[p * row ..][0..row], got.bytes[i * row ..][0..row]);
                }
            },
            .trunk_bank => {
                const base = name[0 .. name.len - ".weight".len];
                try testing.expect(pk.get(name) == null);
                const out_dim = loc.shape[0];
                const in_dim = loc.shape[1];
                try expectLoc(pk.get(try std.fmt.bufPrint(&nb, "{s}.trellis", .{base})), "U16", &.{ in_dim / 16, out_dim / 16, default_trunk_rate.n });
                try expectLoc(pk.get(try std.fmt.bufPrint(&nb, "{s}.suh", .{base})), "F16", &.{in_dim});
                try expectLoc(pk.get(try std.fmt.bufPrint(&nb, "{s}.svh", .{base})), "F16", &.{out_dim});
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
                        const ratio = @sqrt(sum / @as(f64, @floatFromInt(dec.len))) / rmsBf16(want);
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
                const role: source.ProjRole = if (std.mem.endsWith(u8, name, "gate_proj.weight"))
                    .gate
                else if (std.mem.endsWith(u8, name, "up_proj.weight"))
                    .up
                else
                    .down;
                const out_dim = loc.shape[1];
                const in_dim = loc.shape[2];
                var experts: usize = 0;
                for (classes, 0..) |cl, gi| {
                    experts += cl.ids.len;
                    const n = if (role == .down) cl.down.n else cl.gate_up.n;
                    const pre = try std.fmt.bufPrint(&nb, "model.layers.{d}.mlp.switch_mlp.{s}.g{d}", .{ entry.layer.?, role.suffix(), gi });
                    var kb: [224]u8 = undefined;
                    try testing.expect(pk.get(try std.fmt.bufPrint(&kb, "{s}.trellis", .{pre})) == null);
                    try expectLoc(pk.get(try std.fmt.bufPrint(&kb, "{s}.trellis_pm", .{pre})), "U16", &.{ cl.ids.len, out_dim / 32, in_dim / 16, 2, n });
                    try expectLoc(pk.get(try std.fmt.bufPrint(&kb, "{s}.suh", .{pre})), "F16", &.{ cl.ids.len, in_dim });
                    try expectLoc(pk.get(try std.fmt.bufPrint(&kb, "{s}.svh", .{pre})), "F16", &.{ cl.ids.len, out_dim });
                }
                try testing.expectEqual(cfg.moe_num_experts, @as(u32, @intCast(experts)));
                if (codes == .identity_hessian) for (classes, 0..) |cl, gi| {
                    const n = if (role == .down) cl.down.n else cl.gate_up.n;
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
                    try src.readExpertPublic(a, .step5_vl, entry.layer.?, false, role, cl.ids[0], in_dim, out_dim, w);
                    try testing.expect(relError(w, dec) < 0.1);
                };
            },
        }
    }
    for ([_]Form{ .trunk_bank, .routed, .router, .stored }) |f| try testing.expect(forms.get(f) > 0);
    try testing.expect(pk.get("model.embed_tokens.trellis") != null and pk.get("lm_head.trellis") != null);
    // Vision tensors live in `model-globals.safetensors` untouched.
    if (cfg.vision_config != null) {
        try testing.expectEqualStrings(globals_file, pk.fileOf("vision_model.conv1.weight").?);
        try testing.expectEqualStrings(globals_file, pk.fileOf("vision_model.transformer.resblocks.0.attn.in_proj_weight").?);
        try testing.expectEqualStrings(globals_file, pk.fileOf("vit_large_projector.weight").?);
    }
}

test "step5 convert: non-128-aligned oracle tiny experts are refused before anything is written (STEP5_BF16_TINY)" {
    const src_env = std.c.getenv("STEP5_BF16_TINY") orelse return error.SkipZigTest;
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
    const out_dir = try std.fmt.allocPrint(a, "{s}/pack", .{root});
    defer a.free(out_dir);
    try testing.expectError(error.Step5ExpertsOffGrid, run(a, io, .{ .model_dir = std.mem.span(src_env), .out_dir = out_dir, .rate = .{ .n = 64 }, .codes = .synthetic, .version = "test" }, null));
    try testing.expectError(error.FileNotFound, tmp.dir.statFile(io, "pack", .{}));
}

test "step5 convert: synthetic pack with rate plan holds every census tensor, reorders router+bias, and preserves trailing dense layer (STEP5_BF16_TINY_STQ)" {
    const src_env = std.c.getenv("STEP5_BF16_TINY_STQ") orelse return error.SkipZigTest;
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

    // Multi-group rate plan covering only MoE layers (3..6), verifying dense prefix & trailing dense layer 7 are skipped.
    var plan_text: std.Io.Writer.Allocating = .init(a);
    defer plan_text.deinit();
    const gate_up = [_][]const u8{ "4", "3", "2.5", "4", "3", "2.5", "4", "3" };
    const down = [_][]const u8{ "4", "4", "3", "4", "4", "3", "4", "4" };
    try plan_text.writer.writeAll("{\"format\":\"exls-rate-plan-1\",\"layers\":{");
    var first_l = true;
    for (0..cfg.num_hidden_layers) |li| if (cfg.isMoeLayer(li)) {
        try plan_text.writer.print("{s}\"{d}\":{{\"gate_up\":[", .{ if (first_l) "" else ",", li });
        first_l = false;
        for (0..cfg.moe_num_experts) |e| try plan_text.writer.print("{s}{s}", .{ if (e == 0) "" else ",", gate_up[e % gate_up.len] });
        try plan_text.writer.writeAll("],\"down\":[");
        for (0..cfg.moe_num_experts) |e| try plan_text.writer.print("{s}{s}", .{ if (e == 0) "" else ",", down[e % down.len] });
        try plan_text.writer.writeAll("]}");
    };
    try plan_text.writer.writeAll("}}");
    var plan = try rate_plan.parse(a, plan_text.written(), cfg.moe_num_experts, cfg.num_hidden_layers);
    defer plan.deinit();

    const opts = Options{ .model_dir = src_root, .out_dir = out_dir, .rate = .{ .n = 64 }, .plan = &plan, .codes = .synthetic, .version = "test" };
    const summary = try run(a, io, opts, null);
    try testing.expectEqual(@as(usize, cfg.moeLayerCount()), summary.expert_layers);
    try testing.expect(std.mem.startsWith(u8, summary.revision(), "synthetic-"));
    try verifyPack(a, io, &src, &cfg, out_dir, &plan, &summary, .synthetic);
}

test "step5 convert: identity-Hessian pack decodes near source and matches single-bank quantizeDense (STEP5_BF16_TINY_STQ)" {
    const src_env = std.c.getenv("STEP5_BF16_TINY_STQ") orelse return error.SkipZigTest;
    if (mlx.noGpuBackend()) return error.SkipZigTest;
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
    try verifyPack(a, io, &src, &conf.cfg, cached.dir, null, &cached.summary, .identity_hessian);

    var out = try std.Io.Dir.cwd().openDir(io, cached.dir, .{});
    defer out.close(io);
    var pk = try Pack.open(a, io, out);
    defer pk.deinit(a);
    const pool = try pool_mod.Pool.init(a, 4);
    defer pool.deinit();
    var stages: stages_mod.Stages = .{};
    var nb: [96]u8 = undefined;
    for ([_][]const u8{ "self_attn.q_proj", "self_attn.o_proj" }) |leaf| {
        const base = try std.fmt.bufPrint(&nb, "model.layers.{d}.{s}", .{ conf.cfg.firstMoeLayer(), leaf });
        var wb: [128]u8 = undefined;
        const loc = src.tensors.get(try std.fmt.bufPrint(&wb, "{s}.weight", .{base})).?;
        const w = try a.alloc(f32, loc.shape[0] * loc.shape[1]);
        defer a.free(w);
        try src.readLinearPublic(a, base, loc.shape[0], loc.shape[1], w);
        var alone = try dsv41.quantizeDense(a, mlx.gpuStream(), pool, w, null, loc.shape[1], loc.shape[0], default_trunk_rate, encode.default_pin_pass, base, &stages);
        defer alone.deinit(a);
        try testing.expectEqualSlices(u16, alone.trellis, st.slice(u16, pk.get(try std.fmt.bufPrint(&wb, "{s}.trellis", .{base})).?));
        try testing.expectEqualSlices(u16, alone.suh, st.slice(u16, pk.get(try std.fmt.bufPrint(&wb, "{s}.suh", .{base})).?));
        try testing.expectEqualSlices(u16, alone.svh, st.slice(u16, pk.get(try std.fmt.bufPrint(&wb, "{s}.svh", .{base})).?));
    }
}

test "step5 convert: capture of identity sums and starved experts equals identity pack byte for byte (STEP5_BF16_TINY_STQ)" {
    const src_env = std.c.getenv("STEP5_BF16_TINY_STQ") orelse return error.SkipZigTest;
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const src_root = std.mem.span(src_env);
    var src_dir = try std.Io.Dir.cwd().openDir(io, src_root, .{ .iterate = true });
    defer src_dir.close(io);
    const conf = try readConfig(a, io, src_dir);
    defer a.free(conf.raw);

    const cap = try CaptureIdCache.get(io, src_root);
    const got = cap.summary;
    const cached = try IdentityCache.get(io, src_root);
    try testing.expect(std.mem.startsWith(u8, got.revision(), "capture-"));
    try testing.expectEqual(@as(usize, conf.cfg.moeLayerCount()) * conf.cfg.moe_num_experts * 2, got.short_banks);
    // `model.embed_tokens` plus any untapped MTP layers (7 STQ banks/layer without `trunk-LL.safetensors`).
    try testing.expectEqual(@as(usize, 1 + 7 * got.mtp_layers), got.untapped_banks);

    var pack_dir = try std.Io.Dir.cwd().openDir(io, cap.pack_dir, .{});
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
        banks += @intFromBool(std.mem.endsWith(u8, name, ".trellis") or std.mem.endsWith(u8, name, ".trellis_pm"));
    }
    try testing.expect(banks > 0);
    try testing.expectEqualStrings("capture", pk.files.get(pk.fileOf("lm_head.trellis").?).?.file.metadata.get("hessian").?);
}

test "step5 convert: capture pack beats identity pack under captured Hessians for trunk and routed experts (STEP5_BF16_TINY_STQ)" {
    const src_env = std.c.getenv("STEP5_BF16_TINY_STQ") orelse return error.SkipZigTest;
    if (mlx.noGpuBackend()) return error.SkipZigTest;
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
    const layer = cfg.firstMoeLayer();
    const only_layers = [_]u32{layer};
    try writeCalibLayers(a, io, paths[0], src_dir, &src, &cfg, 512, false, "", &only_layers);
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
    var pk_trunk = try PackFile.open(a, io, pack_dir, try layerTrunkFile(&tb, layer));
    defer pk_trunk.deinit(a);
    var ik_trunk = try PackFile.open(a, io, id_dir, try layerTrunkFile(&tb, layer));
    defer ik_trunk.deinit(a);
    var pk_exp = try PackFile.open(a, io, pack_dir, try layerExpertsFile(&eb, layer));
    defer pk_exp.deinit(a);
    var ik_exp = try PackFile.open(a, io, id_dir, try layerExpertsFile(&eb, layer));
    defer ik_exp.deinit(a);

    var sums_path: [std.fs.max_path_bytes]u8 = undefined;
    var sums = try dsv41.Sums.open(a, io, try std.fmt.bufPrint(&sums_path, "{s}/trunk-{d:0>2}.safetensors", .{ paths[0], layer }));
    defer sums.deinit(a);
    var nb: [160]u8 = undefined;
    const base = try std.fmt.bufPrint(&nb, "model.layers.{d}.self_attn.q_proj", .{layer});
    var wb: [192]u8 = undefined;
    const loc = src.tensors.get(try std.fmt.bufPrint(&wb, "{s}.weight", .{base})).?;
    const qw = try a.alloc(f32, loc.shape[0] * loc.shape[1]);
    defer a.free(qw);
    try src.readLinearPublic(a, base, loc.shape[0], loc.shape[1], qw);
    const q_gram = (try sums.get(try std.fmt.bufPrint(&sums_path, "layers.{d}.attn_in", .{layer}), loc.shape[1] * loc.shape[1])).?.gram;
    var q_errs: [2]f64 = undefined;
    for ([2]*const st.File{ &pk_trunk.file, &ik_trunk.file }, &q_errs) |p, *e| {
        const dec = try decodeBank(a, p, base, 0, loc.shape[1], loc.shape[0], default_trunk_rate, trunk_dec);
        defer a.free(dec);
        e.* = weightedError(qw, dec, q_gram, loc.shape[1], loc.shape[0]);
    }
    try testing.expect(q_errs[0] < q_errs[1]);

    // Expert 0's gate projection against the routed rows of `mlp-in-LL.bf16`.
    const hid = cfg.hidden_size;
    const inter = cfg.moe_intermediate_size;
    var rp: [std.fs.max_path_bytes]u8 = undefined;
    const ids = try dsv41.readRoutes(a, io, try std.fmt.bufPrint(&rp, "{s}/route-{d:0>2}.u16", .{ paths[0], layer }), cfg.moe_num_experts);
    defer a.free(ids);
    const rows_raw = try std.Io.Dir.cwd().readFileAlloc(io, try std.fmt.bufPrint(&rp, "{s}/mlp-in-{d:0>2}.bf16", .{ paths[0], layer }), a, .limited(1 << 30));
    defer a.free(rows_raw);
    const h = try a.alloc(f32, hid * hid);
    defer a.free(h);
    @memset(h, 0);
    for (ids, 0..) |e, p| if (e == 0) {
        const t = p / cfg.moe_top_k;
        for (0..hid) |i| for (0..hid) |j| {
            h[i * hid + j] += bf16At(rows_raw, t * hid + i) * bf16At(rows_raw, t * hid + j);
        };
    };
    const gw = try a.alloc(f32, hid * inter);
    defer a.free(gw);
    try src.readExpertPublic(a, .step5_vl, layer, false, .gate, 0, hid, inter, gw);
    const pre = try std.fmt.bufPrint(&nb, "model.layers.{d}.mlp.switch_mlp.gate_proj.g0", .{layer});
    var e_errs: [2]f64 = undefined;
    for ([2]*const st.File{ &pk_exp.file, &ik_exp.file }, &e_errs) |p, *e| {
        const dec = try decodeBank(a, p, pre, 0, hid, inter, .{ .n = 64 }, default_expert_dec);
        defer a.free(dec);
        e.* = weightedError(gw, dec, h, hid, inter);
    }
    try testing.expect(e_errs[0] < e_errs[1]);
}

test "step5 convert: f32 mlp-in matches bf16 twin and ambiguous both-forms capture is refused (STEP5_BF16_TINY_STQ)" {
    const src_env = std.c.getenv("STEP5_BF16_TINY_STQ") orelse return error.SkipZigTest;
    if (mlx.noGpuBackend()) return error.SkipZigTest;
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
    const only_layers = [_]u32{conf.cfg.firstMoeLayer()};
    try writeCalibLayers(a, io, paths[0], src_dir, &src, &conf.cfg, 128, true, "", &only_layers);
    const opts = Options{ .model_dir = src_root, .out_dir = paths[1], .rate = .{ .n = 64 }, .codes = .capture, .capture_dir = paths[0], .min_rows = 8, .only_layers = &only_layers, .version = "test" };
    _ = try run(a, io, opts, null);

    var calib_d = try std.Io.Dir.cwd().openDir(io, paths[0], .{});
    defer calib_d.close(io);
    var nb: [2][32]u8 = undefined;
    const l = only_layers[0];
    const bf = try std.fmt.bufPrint(&nb[0], "mlp-in-{d:0>2}.bf16", .{l});
    const raw = try calib_d.readFileAlloc(io, bf, a, .limited(1 << 30));
    defer a.free(raw);
    const wide = try a.alloc(u32, raw.len / 2);
    defer a.free(wide);
    for (wide, std.mem.bytesAsSlice(u16, raw)) |*w, h| w.* = @as(u32, h) << 16;
    try calib_d.writeFile(io, .{ .sub_path = try std.fmt.bufPrint(&nb[1], "mlp-in-{d:0>2}.f32", .{l}), .data = std.mem.sliceAsBytes(wide) });

    var both = opts;
    both.out_dir = paths[2];
    try testing.expectError(error.CaptureRowsAmbiguous, run(a, io, both, null));
    try calib_d.deleteFile(io, bf);
    _ = try run(a, io, both, null);

    var bf_dir = try std.Io.Dir.cwd().openDir(io, paths[1], .{});
    defer bf_dir.close(io);
    var f32_dir = try std.Io.Dir.cwd().openDir(io, paths[2], .{});
    defer f32_dir.close(io);
    var eb: [64]u8 = undefined;
    const shard_name = try layerExpertsFile(&eb, l);
    var bf_s = try PackFile.open(a, io, bf_dir, shard_name);
    defer bf_s.deinit(a);
    var f32_s = try PackFile.open(a, io, f32_dir, shard_name);
    defer f32_s.deinit(a);
    try testing.expectEqual(bf_s.file.tensors.count(), f32_s.file.tensors.count());
    var it = bf_s.file.tensors.iterator();
    while (it.next()) |kv| {
        const have = f32_s.file.tensors.get(kv.key_ptr.*) orelse return error.TestTensorMissing;
        try testing.expectEqualSlices(u8, kv.value_ptr.bytes, have.bytes);
    }
}

test "step5 convert: --resume keeps matching revision shards and produces byte-identical pack (STEP5_BF16_TINY_STQ)" {
    const src_env = std.c.getenv("STEP5_BF16_TINY_STQ") orelse return error.SkipZigTest;
    if (mlx.noGpuBackend()) return error.SkipZigTest;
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
    try testing.expectError(error.OutputNotEmpty, run(a, io, cut, null));
    cut.resuming = true;
    try testing.expectError(error.ResumePackComplete, run(a, io, cut, null));

    var eb: [64]u8 = undefined;
    var tb0: [64]u8 = undefined;
    var tb1: [64]u8 = undefined;
    const dropped = [_][]const u8{ "config.json", "model.safetensors.index.json", try layerExpertsFile(&eb, 3), try layerTrunkFile(&tb0, 4), try layerTrunkFile(&tb1, 7), globals_file };
    for (dropped) |f| try b_dir.deleteFile(io, f);
    var other = cut;
    other.rate = .{ .n = 48 };
    try testing.expectError(error.ResumeRevisionMismatch, run(a, io, other, null));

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
    try testing.expectEqual(@as(usize, conf.cfg.moeLayerCount()) - 1, resumed.experts_resumed);
    try testing.expectEqual(@as(usize, conf.cfg.num_hidden_layers) - 2 + cached.summary.mtp_layers, resumed.units_resumed);
}

test "step5 convert: pair_major routed tiles match pack-order through tileMajor, and cross-order --resume is refused (STEP5_BF16_TINY_STQ)" {
    const src_env = std.c.getenv("STEP5_BF16_TINY_STQ") orelse return error.SkipZigTest;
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

    const opts = Options{ .model_dir = src_root, .out_dir = paths[1], .rate = .{ .n = 64 }, .codes = .synthetic, .version = "test" };
    const pm_sum = try run(a, io, opts, null);
    var ref_opts = opts;
    ref_opts.out_dir = paths[2];
    const po_sum = try runLayout(a, io, ref_opts, null, false);
    try testing.expectEqualStrings(po_sum.revision(), pm_sum.revision());

    var pm_dir = try std.Io.Dir.cwd().openDir(io, paths[1], .{ .iterate = true });
    defer pm_dir.close(io);
    var po_dir = try std.Io.Dir.cwd().openDir(io, paths[2], .{ .iterate = true });
    defer po_dir.close(io);
    var routed: usize = 0;
    var it = po_dir.iterate();
    while (try it.next(io)) |entry| {
        if (entry.kind != .file or std.mem.eql(u8, entry.name, "config.json") or std.mem.eql(u8, entry.name, "model.safetensors.index.json")) continue;
        const want = try po_dir.readFileAlloc(io, entry.name, a, .limited(1 << 30));
        defer a.free(want);
        const got = try pm_dir.readFileAlloc(io, entry.name, a, .limited(1 << 30));
        defer a.free(got);
        if (!std.mem.startsWith(u8, entry.name, "model-layer-")) {
            try testing.expectEqualSlices(u8, want, got);
            continue;
        }
        routed += 1;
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
        try testing.expectEqualStrings("pair_major", fm.metadata.get("tile_order").?);
        var oit = fo.tensors.iterator();
        while (oit.next()) |t| {
            const name = t.key_ptr.*;
            const ref = t.value_ptr.*;
            if (!std.mem.endsWith(u8, name, ".trellis")) {
                try testing.expectEqualSlices(u8, ref.bytes, fm.tensors.get(name).?.bytes);
                continue;
            }
            var nb: [192]u8 = undefined;
            const have = fm.tensors.get(try std.fmt.bufPrint(&nb, "{s}_pm", .{name})).?;
            const experts, const ti, const to, const n = .{ ref.shape[0], ref.shape[1], ref.shape[2], ref.shape[3] };
            try testing.expectEqualSlices(usize, &.{ experts, to / 2, ti, 2, n }, have.shape);
            try testing.expectEqual(@as(usize, 0), (@intFromPtr(have.bytes.ptr) - @intFromPtr(raw_pm.ptr)) % shard.page);
            const per = ti * to * n;
            const want_pm = try a.alloc(u16, experts * per);
            defer a.free(want_pm);
            for (0..experts) |e| api.group_layout.tileMajor(u16, want_pm[e * per ..][0..per], st.slice(u16, ref)[e * per ..][0..per], ti, to, n);
            try testing.expectEqualSlices(u16, want_pm, st.slice(u16, have));
        }
    }
    try testing.expectEqual(@as(usize, conf.cfg.moeLayerCount()), routed);

    // Cross-order resume refusal in both directions.
    try pm_dir.deleteFile(io, "config.json");
    try po_dir.deleteFile(io, "config.json");
    var res_opts = opts;
    res_opts.resuming = true;
    res_opts.out_dir = paths[2];
    try testing.expectError(error.ResumeTileOrderMismatch, run(a, io, res_opts, null));
    res_opts.out_dir = paths[1];
    try testing.expectError(error.ResumeTileOrderMismatch, runLayout(a, io, res_opts, null, false));
}

test "step5 convert: every 2D text-layer linear maps to a capture sum and missing sums/routes are refused (STEP5_BF16_TINY_STQ)" {
    const src_env = std.c.getenv("STEP5_BF16_TINY_STQ") orelse return error.SkipZigTest;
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

    var linears: usize = 0;
    var it = src.tensors.iterator();
    while (it.next()) |e| {
        const name = e.key_ptr.*;
        const loc = e.value_ptr.*;
        const entry = try census.roleOf(&cfg, name);
        if (entry.layer == null or entry.role == .routed_expert or entry.role == .vision or entry.role == .mtp) continue;
        if (!std.mem.endsWith(u8, name, ".weight") or loc.shape.len != 2) continue;
        linears += 1;
        const kind = tapKindOf(name[0 .. name.len - ".weight".len]) orelse return error.TestUnmappedLinear;
        try testing.expectEqual(entry.layer.?, kind.layer.?);
    }
    try testing.expect(linears > 0);

    var kb: [64]u8 = undefined;
    var last: [64]u8 = undefined;
    const cases = [_]struct { omit: []const u8, drop: []const u8, err: anyerror }{
        .{ .omit = try std.fmt.bufPrint(&kb, "layers.{d}.shared_act", .{cfg.num_hidden_layers - 1}), .drop = "", .err = error.CaptureSumMissing },
        .{ .omit = "", .drop = try std.fmt.bufPrint(&last, "route-{d:0>2}.u16", .{cfg.firstMoeLayer()}), .err = error.CaptureFileMissing },
    };
    for (cases) |cs| {
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        var path_buf: [std.fs.max_path_bytes]u8 = undefined;
        const paths = try capturePaths(a, path_buf[0..try tmp.dir.realPath(io, &path_buf)]);
        defer for (paths) |p| a.free(p);
        try writeCalib(a, io, paths[0], src_dir, &src, &cfg, 8, true, cs.omit);
        if (cs.drop.len > 0) {
            var cd = try std.Io.Dir.cwd().openDir(io, paths[0], .{});
            defer cd.close(io);
            try cd.deleteFile(io, cs.drop);
        }
        try testing.expectError(cs.err, run(a, io, .{ .model_dir = src_root, .out_dir = paths[1], .rate = .{ .n = 64 }, .codes = .capture, .capture_dir = paths[0], .version = "test" }, null));
        var out = try std.Io.Dir.cwd().openDir(io, paths[1], .{ .iterate = true });
        defer out.close(io);
        var oit = out.iterate();
        try testing.expect(try oit.next(io) == null);
    }
}

test "step5 convert: custom --trunk-k 5 stamps trunk shards at K5, keeps lm_head/embed at K6 and k/v/indexers BF16 (STEP5_BF16_TINY_STQ)" {
    const src_env = std.c.getenv("STEP5_BF16_TINY_STQ") orelse return error.SkipZigTest;
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const out_dir = try std.fmt.allocPrint(a, "{s}/pack-k5", .{path_buf[0..try tmp.dir.realPath(io, &path_buf)]});
    defer a.free(out_dir);
    const k5 = format.Rate{ .n = 80 };
    _ = try run(a, io, .{ .model_dir = std.mem.span(src_env), .out_dir = out_dir, .rate = .{ .n = 40 }, .trunk_rate = k5, .codes = .synthetic, .version = "test" }, null);

    var out = try std.Io.Dir.cwd().openDir(io, out_dir, .{});
    defer out.close(io);
    var pk = try Pack.open(a, io, out);
    defer pk.deinit(a);
    // Large trunk projections (`q_proj`, `o_proj`, dense `mlp`, `share_expert`) use K5 (`n = 80`).
    try testing.expectEqual(@as(usize, 80), pk.get("model.layers.0.self_attn.q_proj.trellis").?.shape[2]);
    try testing.expectEqual(@as(usize, 80), pk.get("model.layers.0.self_attn.o_proj.trellis").?.shape[2]);
    try testing.expectEqual(@as(usize, 80), pk.get("model.layers.0.mlp.gate_proj.trellis").?.shape[2]);
    try testing.expectEqual(@as(usize, 80), pk.get("model.layers.3.share_expert.down_proj.trellis").?.shape[2]);
    try testing.expectEqualStrings("5", pk.files.get("model-trunk-00.safetensors").?.file.metadata.get("k").?);
    // `lm_head` and `model.embed_tokens` stay K6 (`n = 96`).
    try testing.expectEqual(@as(usize, 96), pk.get("lm_head.trellis").?.shape[2]);
    try testing.expectEqual(@as(usize, 96), pk.get("model.embed_tokens.trellis").?.shape[2]);
    try testing.expectEqualStrings("6", pk.files.get(globals_file).?.file.metadata.get("k").?);
    // Smaller attention KV projections (`k_proj`, `v_proj`), indexers, `g_proj`, and `moe.gate` stay BF16.
    try testing.expectEqualStrings("BF16", pk.get("model.layers.0.self_attn.k_proj.weight").?.dtype);
    try testing.expectEqualStrings("BF16", pk.get("model.layers.0.self_attn.v_proj.weight").?.dtype);
    try testing.expect(pk.get("model.layers.0.self_attn.k_proj.trellis") == null);
    try testing.expect(pk.get("model.layers.0.self_attn.v_proj.trellis") == null);
    const raw = try out.readFileAlloc(io, "config.json", a, .limited(1 << 20));
    defer a.free(raw);
    const parsed = try std.json.parseFromSlice(std.json.Value, a, raw, .{});
    defer parsed.deinit();
    // `trunk_quant.k` stamps the ceiling rate (`max(trunk_rate, head_rate) = 6`).
    try expectK(parsed.value.object.get("trunk_quant").?.object.get("k").?, 6);
    try expectK(parsed.value.object.get("expert_quant").?.object.get("k").?, 2.5);
}

test "step5 convert: revisionId hashes pin_pass, expert_dec window/table, and include_mtp and --resume rejects mismatch" {
    const base = Options{
        .model_dir = "/m",
        .out_dir = "/o",
        .rate = .{ .n = 64 },
        .codes = .identity_hessian,
        .version = "test",
    };
    var bufs: [6][64]u8 = undefined;
    const id_base = try revisionId(&bufs[0], &base, "cfg", "idx", "cap");

    var diff_pin = base;
    diff_pin.pin_pass = base.pin_pass + 1;
    const id_pin = try revisionId(&bufs[1], &diff_pin, "cfg", "idx", "cap");
    try testing.expect(!std.mem.eql(u8, id_base, id_pin));

    var diff_win = base;
    diff_win.expert_dec = .{ .codebook = .spec1, .window = .w15, .table = codebook_tables.indexOf("spec1-w15") };
    const id_spec1_w15 = try revisionId(&bufs[2], &diff_win, "cfg", "idx", "cap");
    var diff_win16 = diff_win;
    diff_win16.expert_dec.window = .w16;
    const id_spec1_w16 = try revisionId(&bufs[3], &diff_win16, "cfg", "idx", "cap");
    try testing.expect(!std.mem.eql(u8, id_spec1_w15, id_spec1_w16));

    var diff_table = diff_win;
    diff_table.expert_dec.table = null;
    const id_spec1_notab = try revisionId(&bufs[4], &diff_table, "cfg", "idx", "cap");
    try testing.expect(!std.mem.eql(u8, id_spec1_w15, id_spec1_notab));

    var diff_mtp = base;
    diff_mtp.include_mtp = !base.include_mtp;
    const id_mtp = try revisionId(&bufs[5], &diff_mtp, "cfg", "idx", "cap");
    try testing.expect(!std.mem.eql(u8, id_base, id_mtp));

    // Confirm --resume rejects changed --pin-pass on a real partial pack when fixture is available.
    const src_env = std.c.getenv("STEP5_BF16_TINY_STQ") orelse return;
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const out_dir = try std.fmt.allocPrint(a, "{s}/resume-pin", .{path_buf[0..try tmp.dir.realPath(io, &path_buf)]});
    defer a.free(out_dir);
    const run_opts = Options{ .model_dir = std.mem.span(src_env), .out_dir = out_dir, .rate = .{ .n = 64 }, .codes = .synthetic, .version = "test" };
    _ = try run(a, io, run_opts, null);
    var od = try std.Io.Dir.cwd().openDir(io, out_dir, .{});
    defer od.close(io);
    try od.deleteFile(io, "config.json");
    var bad_pin = run_opts;
    bad_pin.resuming = true;
    bad_pin.pin_pass = run_opts.pin_pass + 1;
    try testing.expectError(error.ResumeRevisionMismatch, run(a, io, bad_pin, null));
}

test "step5 convert: MTP layers L>=num_hidden_layers encode STQ policy, support capture fallback+calibration, and honor include_mtp=false (STEP5_BF16_TINY_STQ)" {
    const src_env = std.c.getenv("STEP5_BF16_TINY_STQ") orelse return error.SkipZigTest;
    const src_dir = std.mem.span(src_env);
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const cwd = std.Io.Dir.cwd();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = try a.dupe(u8, path_buf[0..try tmp.dir.realPath(io, &path_buf)]);
    defer a.free(root);

    const cfg_path = try std.fmt.allocPrint(a, "{s}/config.json", .{src_dir});
    defer a.free(cfg_path);
    const cfg_raw = try cwd.readFileAlloc(io, cfg_path, a, .limited(1 << 20));
    defer a.free(cfg_raw);
    const orig_cfg = try step5_config.parseSlice(a, cfg_raw);

    var use_src: []const u8 = src_dir;
    var fake_src_owned: ?[]u8 = null;
    defer if (fake_src_owned) |p| a.free(p);
    var cfg = orig_cfg;
    const mtp_l = orig_cfg.num_hidden_layers;
    var nb: [128]u8 = undefined;

    if (orig_cfg.num_nextn_predict_layers == 0) {
        // Legacy MTP-0 fixture fallback: synthesize 1 MTP layer at L = num_hidden_layers.
        const fake_src = try std.fmt.allocPrint(a, "{s}/src", .{root});
        fake_src_owned = fake_src;
        use_src = fake_src;
        try tmp.dir.createDirPath(io, "src");
        var sd = try tmp.dir.openDir(io, "src", .{});
        defer sd.close(io);
        const patched_cfg = blk: {
            var arena = std.heap.ArenaAllocator.init(a);
            defer arena.deinit();
            const ar = arena.allocator();
            const parsed = try std.json.parseFromSliceLeaky(std.json.Value, ar, cfg_raw, .{});
            if (parsed != .object) return error.SourceConfigInvalid;
            var root_obj = parsed.object;
            const target_obj = if (root_obj.getPtr("text_config")) |tc| blk_tc: {
                if (tc.* != .object) return error.SourceConfigInvalid;
                break :blk_tc &tc.object;
            } else &root_obj;
            try target_obj.put(ar, "num_nextn_predict_layers", .{ .integer = 1 });
            break :blk try std.json.Stringify.valueAlloc(a, std.json.Value{ .object = root_obj }, .{ .whitespace = .indent_2 });
        };
        defer a.free(patched_cfg);
        try sd.writeFile(io, .{ .sub_path = "config.json", .data = patched_cfg });
        cfg = try step5_config.parseSlice(a, patched_cfg);
        const src_shard = try std.fmt.allocPrint(a, "{s}/model.safetensors", .{src_dir});
        defer a.free(src_shard);
        try sd.symLink(io, src_shard, "model.safetensors", .{});

        const h0: usize = cfg.hidden_size;
        const q_dim: usize = cfg.qSize();
        const kv_dim: usize = cfg.kvSize();
        const inter: usize = cfg.intermediate_size;
        const vocab: usize = cfg.vocab_size;
        const heads: usize = cfg.num_attention_heads;
        const hd: usize = cfg.head_dim;

        var prng = std.Random.DefaultPrng.init(0x57e5_0092);
        const r = prng.random();
        const fillBf16 = struct {
            fn make(al: std.mem.Allocator, rand: std.Random, count: usize, scale: f32) ![]u16 {
                const buf = try al.alloc(u16, count);
                for (buf) |*v| v.* = @truncate(@as(u32, @bitCast(rand.floatNorm(f32) * scale)) >> 16);
                return buf;
            }
        }.make;
        const fillF32 = struct {
            fn make(al: std.mem.Allocator, rand: std.Random, count: usize) ![]f32 {
                const buf = try al.alloc(f32, count);
                for (buf) |*v| v.* = rand.floatNorm(f32) * 0.1;
                return buf;
            }
        }.make;

        var b = pack.ShardBuilder.init(a);
        defer b.deinit();
        var added_names = std.ArrayList([]u8).empty;
        defer {
            for (added_names.items) |nm| a.free(nm);
            added_names.deinit(a);
        }
        const Bf16Spec = struct { leaf: []const u8, rows: usize, cols: usize };
        for ([_]Bf16Spec{
            .{ .leaf = "eh_proj.weight", .rows = h0, .cols = 2 * h0 },
            .{ .leaf = "self_attn.q_proj.weight", .rows = q_dim, .cols = h0 },
            .{ .leaf = "self_attn.o_proj.weight", .rows = h0, .cols = q_dim },
            .{ .leaf = "mlp.gate_proj.weight", .rows = inter, .cols = h0 },
            .{ .leaf = "mlp.up_proj.weight", .rows = inter, .cols = h0 },
            .{ .leaf = "mlp.down_proj.weight", .rows = h0, .cols = inter },
            .{ .leaf = "transformer.shared_head.output.weight", .rows = vocab, .cols = h0 },
            .{ .leaf = "self_attn.k_proj.weight", .rows = kv_dim, .cols = h0 },
            .{ .leaf = "self_attn.v_proj.weight", .rows = kv_dim, .cols = h0 },
            .{ .leaf = "self_attn.g_proj.weight", .rows = heads, .cols = h0 },
        }) |sp| {
            const tname = try std.fmt.bufPrint(&nb, "model.layers.{d}.{s}", .{ mtp_l, sp.leaf });
            const vals = try fillBf16(a, r, sp.rows * sp.cols, 1.0 / @sqrt(@as(f32, @floatFromInt(sp.cols))));
            defer a.free(vals);
            try b.add(tname, "BF16", &.{ sp.rows, sp.cols }, std.mem.sliceAsBytes(vals));
            try added_names.append(a, try a.dupe(u8, tname));
        }
        const F32Spec = struct { leaf: []const u8, len: usize };
        for ([_]F32Spec{
            .{ .leaf = "enorm.weight", .len = h0 },
            .{ .leaf = "hnorm.weight", .len = h0 },
            .{ .leaf = "input_layernorm.weight", .len = h0 },
            .{ .leaf = "post_attention_layernorm.weight", .len = h0 },
            .{ .leaf = "self_attn.q_norm.weight", .len = hd },
            .{ .leaf = "self_attn.k_norm.weight", .len = hd },
            .{ .leaf = "transformer.shared_head.norm.weight", .len = h0 },
        }) |sp| {
            const tname = try std.fmt.bufPrint(&nb, "model.layers.{d}.{s}", .{ mtp_l, sp.leaf });
            const vals = try fillF32(a, r, sp.len);
            defer a.free(vals);
            try b.add(tname, "F32", &.{sp.len}, std.mem.sliceAsBytes(vals));
            try added_names.append(a, try a.dupe(u8, tname));
        }
        try b.flush(io, sd, "model-mtp-src.safetensors", &.{});

        const idx_path = try std.fmt.allocPrint(a, "{s}/model.safetensors.index.json", .{src_dir});
        defer a.free(idx_path);
        const idx_raw = try cwd.readFileAlloc(io, idx_path, a, .limited(1 << 22));
        defer a.free(idx_raw);
        const patched_idx = blk: {
            var arena = std.heap.ArenaAllocator.init(a);
            defer arena.deinit();
            const ar = arena.allocator();
            const parsed = try std.json.parseFromSliceLeaky(std.json.Value, ar, idx_raw, .{});
            if (parsed != .object) return error.TestIndexShape;
            var root_obj = parsed.object;
            const old_wm = root_obj.get("weight_map") orelse return error.TestIndexShape;
            if (old_wm != .object) return error.TestIndexShape;
            var new_wm = std.json.ObjectMap.empty;
            var it = old_wm.object.iterator();
            while (it.next()) |kv| try new_wm.put(ar, kv.key_ptr.*, kv.value_ptr.*);
            for (added_names.items) |nm| try new_wm.put(ar, nm, .{ .string = "model-mtp-src.safetensors" });
            try root_obj.put(ar, "weight_map", .{ .object = new_wm });
            break :blk try std.json.Stringify.valueAlloc(a, std.json.Value{ .object = root_obj }, .{ .whitespace = .indent_2 });
        };
        defer a.free(patched_idx);
        try sd.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = patched_idx });
    }

    var sd = try cwd.openDir(io, use_src, .{ .iterate = true });
    defer sd.close(io);
    const h: usize = cfg.hidden_size;
    const mtp_count: usize = cfg.num_nextn_predict_layers;
    try testing.expect(mtp_count >= 1);

    var mtp_file_buf: [32]u8 = undefined;
    const mtp_file = try layerMtpFile(&mtp_file_buf, mtp_l);

    // 1. `include_mtp = false`: all 17 * mtp_count MTP tensors skipped cleanly and no MTP shard written.
    const out_skip = try std.fmt.allocPrint(a, "{s}/pack-skip", .{root});
    defer a.free(out_skip);
    const skip_sum = try run(a, io, .{ .model_dir = use_src, .out_dir = out_skip, .rate = .{ .n = 64 }, .codes = .synthetic, .include_mtp = false, .version = "test" }, null);
    try testing.expectEqual(@as(usize, 17 * mtp_count), skip_sum.skipped_mtp);
    try testing.expectEqual(@as(usize, 0), skip_sum.mtp_layers);
    {
        var od = try cwd.openDir(io, out_skip, .{});
        defer od.close(io);
        var pk = try Pack.open(a, io, od);
        defer pk.deinit(a);
        try testing.expect(pk.fileOf(try std.fmt.bufPrint(&nb, "model.layers.{d}.eh_proj.weight", .{mtp_l})) == null);
        try testing.expect(pk.fileOf(try std.fmt.bufPrint(&nb, "model.layers.{d}.eh_proj.trellis", .{mtp_l})) == null);
        try testing.expectError(error.FileNotFound, od.access(io, mtp_file, .{}));
    }

    // 2. Default `include_mtp = true` with `--trunk-k 5`: exact STQ policy (trunk K5, shared_head.output K6, 10 kept BF16/F32) across all MTP layers.
    const out_inc = try std.fmt.allocPrint(a, "{s}/pack-mtp-k5", .{root});
    defer a.free(out_inc);
    const k5 = format.Rate{ .n = 80 };
    const inc_sum = try run(a, io, .{ .model_dir = use_src, .out_dir = out_inc, .rate = .{ .n = 64 }, .trunk_rate = k5, .codes = .synthetic, .version = "test" }, null);
    try testing.expectEqual(@as(usize, 0), inc_sum.skipped_mtp);
    try testing.expectEqual(mtp_count, inc_sum.mtp_layers);
    {
        var fake_src_obj = try source.SafetensorsSource.open(a, io, sd);
        defer fake_src_obj.deinit();
        var od = try cwd.openDir(io, out_inc, .{});
        defer od.close(io);
        var pk = try Pack.open(a, io, od);
        defer pk.deinit(a);

        for (0..mtp_count) |mi| {
            const ml: u32 = @intCast(mtp_l + mi);
            var mf_buf: [32]u8 = undefined;
            const mf = try layerMtpFile(&mf_buf, ml);
            // Every tensor in the MTP shard passes step5_census.roleOf as `.mtp`.
            const mtp_pf = pk.files.get(mf) orelse return error.TestFileMissing;
            try testing.expectEqualStrings("spec1", mtp_pf.file.metadata.get("codebook").?);
            try testing.expectEqualStrings("6", mtp_pf.file.metadata.get("k").?);
            try testing.expectEqualStrings(inc_sum.revision(), mtp_pf.file.metadata.get("pack_revision").?);
            var mit = mtp_pf.file.tensors.keyIterator();
            while (mit.next()) |t| {
                const ce = try census.roleOf(&cfg, t.*);
                try testing.expectEqual(census.Role.mtp, ce.role);
                try testing.expectEqual(ml, ce.layer.?);
            }

            // 6 trunk-tier MTP matrices -> K5 (`n = 80`) in `model-mtp-LL.safetensors`.
            for ([_][]const u8{ "eh_proj", "self_attn.q_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj" }) |leaf| {
                const tr_name = try std.fmt.bufPrint(&nb, "model.layers.{d}.{s}.trellis", .{ ml, leaf });
                try testing.expectEqualStrings(mf, pk.fileOf(tr_name).?);
                try testing.expectEqual(@as(usize, 80), pk.get(tr_name).?.shape[2]);
                try testing.expect(pk.get(try std.fmt.bufPrint(&nb, "model.layers.{d}.{s}.weight", .{ ml, leaf })) == null);
            }
            // `transformer.shared_head.output` -> K6 (`n = 96`) in `model-mtp-LL.safetensors`.
            const sh_tr = try std.fmt.bufPrint(&nb, "model.layers.{d}.transformer.shared_head.output.trellis", .{ml});
            try testing.expectEqualStrings(mf, pk.fileOf(sh_tr).?);
            try testing.expectEqual(@as(usize, 96), pk.get(sh_tr).?.shape[2]);

            // 10 kept BF16/F32 tensors copied byte-for-byte into `model-mtp-LL.safetensors`.
            for ([_][]const u8{
                "self_attn.k_proj.weight",
                "self_attn.v_proj.weight",
                "self_attn.g_proj.weight",
                "enorm.weight",
                "hnorm.weight",
                "input_layernorm.weight",
                "post_attention_layernorm.weight",
                "self_attn.q_norm.weight",
                "self_attn.k_norm.weight",
                "transformer.shared_head.norm.weight",
            }) |leaf| {
                const wname = try std.fmt.bufPrint(&nb, "model.layers.{d}.{s}", .{ ml, leaf });
                try testing.expectEqualStrings(mf, pk.fileOf(wname).?);
                const want = try fake_src_obj.readAllAlloc(a, wname);
                defer a.free(want);
                try testing.expectEqualSlices(u8, want, pk.get(wname).?.bytes);
            }
        }
    }

    // 3. Capture mode with MTP layers on GPU: falls back to identity Hessian when `trunk-08.safetensors` is absent,
    //    and uses calibrated Hessians when `trunk-08.safetensors` provides them.
    if (!mlx.noGpuBackend()) {
        var fake_src_obj = try source.SafetensorsSource.open(a, io, sd);
        defer fake_src_obj.deinit();

        // Reuse the shared identity-capture pack when running directly against `STEP5_BF16_TINY_STQ` (avoiding a
        // duplicate 11-layer STQ pass), and fall back to an inline pass only on legacy MTP-0 fixtures.
        var inline_calib: ?[]u8 = null;
        defer if (inline_calib) |p| a.free(p);
        var inline_pack: ?[]u8 = null;
        defer if (inline_pack) |p| a.free(p);
        const CapId = struct { calib_dir: []const u8, pack_dir: []const u8, summary: Summary };
        const cap_id: CapId = if (orig_cfg.num_nextn_predict_layers > 0) blk: {
            const cached = try CaptureIdCache.get(io, use_src);
            break :blk .{ .calib_dir = cached.calib_dir, .pack_dir = cached.pack_dir, .summary = cached.summary };
        } else blk: {
            inline_calib = try std.fmt.allocPrint(a, "{s}/calib", .{root});
            try writeCalib(a, io, inline_calib.?, sd, &fake_src_obj, &cfg, 16, true, "");
            inline_pack = try std.fmt.allocPrint(a, "{s}/pack-cap-id", .{root});
            const sum = try run(a, io, .{ .model_dir = use_src, .out_dir = inline_pack.?, .rate = .{ .n = 64 }, .codes = .capture, .capture_dir = inline_calib.?, .version = "test" }, null);
            break :blk .{ .calib_dir = inline_calib.?, .pack_dir = inline_pack.?, .summary = sum };
        };
        try testing.expectEqual(mtp_count, cap_id.summary.mtp_layers);
        try testing.expectEqual(@as(usize, 1 + 7 * mtp_count), cap_id.summary.untapped_banks);

        // Decode `eh_proj` from identity-fallback capture pack: low error!
        var cap_id_dir = try cwd.openDir(io, cap_id.pack_dir, .{ .iterate = true });
        defer cap_id_dir.close(io);
        var mtp_id_pf = try PackFile.open(a, io, cap_id_dir, mtp_file);
        defer mtp_id_pf.deinit(a);
        const eh_base = try std.fmt.bufPrint(&nb, "model.layers.{d}.eh_proj", .{mtp_l});
        const eh_w = try a.alloc(f32, h * (2 * h));
        defer a.free(eh_w);
        try fake_src_obj.readLinearPublic(a, eh_base, h, 2 * h, eh_w);
        const eh_dec_id = try decodeBank(a, &mtp_id_pf.file, eh_base, 0, 2 * h, h, default_trunk_rate, trunk_dec);
        defer a.free(eh_dec_id);
        try testing.expect(relError(eh_w, eh_dec_id) < 0.05);

        // Stage a local capture dir with calibrated anisotropic `layers.8.eh_in` in `trunk-08.safetensors`,
        // hardlink/copy all unchanged shards from `cap_id` (excluding `mtp_file`), and `--resume` so only
        // `model-mtp-08.safetensors` is re-encoded against the calibrated Hessian.
        const cal_root = try std.fmt.allocPrint(a, "{s}/cal-cap", .{root});
        defer a.free(cal_root);
        const cal_calib = try std.fmt.allocPrint(a, "{s}/calib", .{cal_root});
        defer a.free(cal_calib);
        try io_util.makeDirPath(io, cal_calib);
        {
            const src_cap_parent = std.fs.path.dirname(std.mem.trimEnd(u8, cap_id.calib_dir, "/")).?;
            var sp = try cwd.openDir(io, src_cap_parent, .{});
            defer sp.close(io);
            var dp = try cwd.openDir(io, cal_root, .{});
            defer dp.close(io);
            for ([_][]const u8{ "layer-major.json", "progress.json" }) |mf| try std.Io.Dir.copyFile(sp, mf, dp, mf, io, .{});

            var sc = try cwd.openDir(io, cap_id.calib_dir, .{ .iterate = true });
            defer sc.close(io);
            var dc = try cwd.openDir(io, cal_calib, .{});
            defer dc.close(io);
            var it = sc.iterate();
            while (try it.next(io)) |ent| {
                if (ent.kind != .file) continue;
                try std.Io.Dir.copyFile(sc, ent.name, dc, ent.name, io, .{});
            }
        }
        var cb = pack.ShardBuilder.init(a);
        defer cb.deinit();
        const eh_in = 2 * h;
        const gram = try a.alloc(f32, eh_in * eh_in);
        defer a.free(gram);
        @memset(gram, 0);
        var crng = std.Random.DefaultPrng.init(0x57e5_ca92);
        const cr = crng.random();
        const vx = try a.alloc(f32, eh_in);
        defer a.free(vx);
        for (0..64) |_| {
            for (vx, 0..) |*v, i| v.* = cr.floatNorm(f32) * columnScale(i);
            for (0..eh_in) |i| {
                const vi = vx[i];
                for (i..eh_in) |j| gram[i * eh_in + j] += vi * vx[j];
            }
        }
        for (0..eh_in) |i| for (i + 1..eh_in) |j| {
            gram[j * eh_in + i] = gram[i * eh_in + j];
        };
        var kb: [96]u8 = undefined;
        var rkb: [104]u8 = undefined;
        const eh_key = try std.fmt.bufPrint(&kb, "layers.{d}.eh_in", .{mtp_l});
        const eh_rows: i64 = 64;
        try cb.add(eh_key, "F32", &.{ eh_in, eh_in }, std.mem.sliceAsBytes(gram));
        try cb.add(try std.fmt.bufPrint(&rkb, "{s}.rows", .{eh_key}), "I64", &.{1}, std.mem.asBytes(&eh_rows));
        var cal_d = try cwd.openDir(io, cal_calib, .{});
        defer cal_d.close(io);
        var tf_buf: [32]u8 = undefined;
        try cb.flush(io, cal_d, try std.fmt.bufPrint(&tf_buf, "trunk-{d:0>2}.safetensors", .{mtp_l}), &.{});

        const out_cap_cal = try std.fmt.allocPrint(a, "{s}/pack-cap-cal", .{root});
        defer a.free(out_cap_cal);
        try io_util.makeDirPath(io, out_cap_cal);
        {
            var dst = try cwd.openDir(io, out_cap_cal, .{});
            defer dst.close(io);
            var it = cap_id_dir.iterate();
            while (try it.next(io)) |ent| {
                if (ent.kind != .file or !std.mem.endsWith(u8, ent.name, ".safetensors")) continue;
                if (std.mem.eql(u8, ent.name, mtp_file)) continue;
                try std.Io.Dir.copyFile(cap_id_dir, ent.name, dst, ent.name, io, .{});
            }
        }
        const cap_cal_sum = try run(a, io, .{ .model_dir = use_src, .out_dir = out_cap_cal, .rate = .{ .n = 64 }, .codes = .capture, .capture_dir = cal_calib, .resuming = true, .version = "test" }, null);
        // Only `mtp_file` was re-encoded: its `eh_proj` used the calibrated Hessian while its 6 remaining banks fell back to identity.
        try testing.expectEqual(@as(usize, 6), cap_cal_sum.untapped_banks);
        var cap_cal_dir = try cwd.openDir(io, out_cap_cal, .{});
        defer cap_cal_dir.close(io);
        var mtp_cal_pf = try PackFile.open(a, io, cap_cal_dir, mtp_file);
        defer mtp_cal_pf.deinit(a);
        const eh_dec_cal = try decodeBank(a, &mtp_cal_pf.file, eh_base, 0, 2 * h, h, default_trunk_rate, trunk_dec);
        defer a.free(eh_dec_cal);
        try testing.expect(weightedError(eh_w, eh_dec_cal, gram, 2 * h, h) < weightedError(eh_w, eh_dec_id, gram, 2 * h, h));
    }
}

test "step5 convert: checkCapture verifies layer-major.json source hashes and progress.json completion (STEP5_BF16_TINY_STQ)" {
    const src_env = std.c.getenv("STEP5_BF16_TINY_STQ") orelse return error.SkipZigTest;
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const src_root = std.mem.span(src_env);
    var src_dir = try std.Io.Dir.cwd().openDir(io, src_root, .{ .iterate = true });
    defer src_dir.close(io);
    const conf = try readConfig(a, io, src_dir);
    defer a.free(conf.raw);
    var src = try source.SafetensorsSource.open(a, io, src_dir);
    defer src.deinit();

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const paths = try capturePaths(a, path_buf[0..try tmp.dir.realPath(io, &path_buf)]);
    defer for (paths) |p| a.free(p);
    try writeCalib(a, io, paths[0], src_dir, &src, &conf.cfg, 8, true, "");

    const only_layers = [_]u32{conf.cfg.firstMoeLayer()};
    const base_opts = Options{
        .model_dir = src_root,
        .out_dir = paths[1],
        .rate = .{ .n = 64 },
        .codes = .capture,
        .capture_dir = paths[0],
        .only_layers = &only_layers,
        .version = "test",
    };

    // 1. Missing layer-major.json -> CaptureManifestMissing.
    const saved_manifest = try tmp.dir.readFileAlloc(io, "layer-major.json", a, .limited(1 << 20));
    defer a.free(saved_manifest);
    try tmp.dir.deleteFile(io, "layer-major.json");
    try testing.expectError(error.CaptureManifestMissing, run(a, io, base_opts, null));

    // 2. Mismatched config_sha256 -> CaptureSourceMismatch.
    const z64: [64]u8 = @splat('0');
    const f64_hex: [64]u8 = @splat('f');
    const bad_cfg_manifest = try std.fmt.allocPrint(a, "{{\"config_sha256\":\"{s}\",\"index_sha256\":\"{s}\"}}\n", .{ z64, z64 });
    defer a.free(bad_cfg_manifest);
    try tmp.dir.writeFile(io, .{ .sub_path = "layer-major.json", .data = bad_cfg_manifest });
    try testing.expectError(error.CaptureSourceMismatch, run(a, io, base_opts, null));

    // 3. Matching config_sha256 but mismatched index_sha256 -> CaptureSourceMismatch.
    const good_cfg_sha = sha256Hex(conf.raw);
    const bad_idx_manifest = try std.fmt.allocPrint(a, "{{\"config_sha256\":\"{s}\",\"index_sha256\":\"{s}\"}}\n", .{ good_cfg_sha, f64_hex });
    defer a.free(bad_idx_manifest);
    try tmp.dir.writeFile(io, .{ .sub_path = "layer-major.json", .data = bad_idx_manifest });
    try testing.expectError(error.CaptureSourceMismatch, run(a, io, base_opts, null));

    // 4. Valid manifest + progress.json with complete=false -> CaptureIncomplete.
    try tmp.dir.writeFile(io, .{ .sub_path = "layer-major.json", .data = saved_manifest });
    try tmp.dir.writeFile(io, .{ .sub_path = "progress.json", .data = "{\"complete\":false}\n" });
    try testing.expectError(error.CaptureIncomplete, run(a, io, base_opts, null));
}

test "step5 convert: --resume refuses missing, empty, or shardless --out without creating it (STEP5_BF16_TINY_STQ)" {
    const src_env = std.c.getenv("STEP5_BF16_TINY_STQ") orelse return error.SkipZigTest;
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const src_root = std.mem.span(src_env);
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = path_buf[0..try tmp.dir.realPath(io, &path_buf)];

    // 1. Missing --out -> ResumeNothingToResume and directory is NOT created.
    const missing_out = try std.fmt.allocPrint(a, "{s}/does-not-exist", .{root});
    defer a.free(missing_out);
    try testing.expectError(error.ResumeNothingToResume, run(a, io, .{
        .model_dir = src_root,
        .out_dir = missing_out,
        .rate = .{ .n = 64 },
        .codes = .synthetic,
        .resuming = true,
        .version = "test",
    }, null));
    try testing.expectError(error.FileNotFound, tmp.dir.statFile(io, "does-not-exist", .{}));

    // 2. Empty existing --out -> ResumeNothingToResume.
    try tmp.dir.createDirPath(io, "empty-out");
    const empty_out = try std.fmt.allocPrint(a, "{s}/empty-out", .{root});
    defer a.free(empty_out);
    try testing.expectError(error.ResumeNothingToResume, run(a, io, .{
        .model_dir = src_root,
        .out_dir = empty_out,
        .rate = .{ .n = 64 },
        .codes = .synthetic,
        .resuming = true,
        .version = "test",
    }, null));

    // 3. Non-empty --out holding only unrelated files (0 matching shards) -> ResumeNothingToResume.
    try tmp.dir.writeFile(io, .{ .sub_path = "empty-out/notes.txt", .data = "not a shard\n" });
    try testing.expectError(error.ResumeNothingToResume, run(a, io, .{
        .model_dir = src_root,
        .out_dir = empty_out,
        .rate = .{ .n = 64 },
        .codes = .synthetic,
        .resuming = true,
        .version = "test",
    }, null));
}

test "step5 convert: --resume refuses a truncated shard whose payload is shorter than data_offsets (STEP5_BF16_TINY_STQ)" {
    const src_env = std.c.getenv("STEP5_BF16_TINY_STQ") orelse return error.SkipZigTest;
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const src_root = std.mem.span(src_env);
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const out_dir = try std.fmt.allocPrint(a, "{s}/trunc-pack", .{path_buf[0..try tmp.dir.realPath(io, &path_buf)]});
    defer a.free(out_dir);

    const opts = Options{
        .model_dir = src_root,
        .out_dir = out_dir,
        .rate = .{ .n = 64 },
        .codes = .synthetic,
        .version = "test",
    };
    _ = try run(a, io, opts, null);

    var od = try std.Io.Dir.cwd().openDir(io, out_dir, .{});
    defer od.close(io);
    try od.deleteFile(io, "config.json");
    // Chop 1 byte off the tail of `model-trunk-00.safetensors`: header parses cleanly, but payload is short.
    var tb: [64]u8 = undefined;
    const trunk0 = try layerTrunkFile(&tb, 0);
    const full = try od.readFileAlloc(io, trunk0, a, .limited(1 << 30));
    defer a.free(full);
    try testing.expect(full.len > 16);
    try od.writeFile(io, .{ .sub_path = trunk0, .data = full[0 .. full.len - 1] });

    var res_opts = opts;
    res_opts.resuming = true;
    try testing.expectError(error.TruncatedSafetensors, run(a, io, res_opts, null));
}

test "step5 convert: capture-mode revisionId binds per-layer capture inputs beyond trunk-head.safetensors" {
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const cap_dir = root_buf[0..try tmp.dir.realPath(io, &root_buf)];
    try tmp.dir.writeFile(io, .{ .sub_path = "trunk-head.safetensors", .data = "HEAD_BYTES" });
    try tmp.dir.writeFile(io, .{ .sub_path = "trunk-00.safetensors", .data = "TRUNK0_A" });
    try tmp.dir.writeFile(io, .{ .sub_path = "trunk-01.safetensors", .data = "TRUNK1_A" });
    try tmp.dir.writeFile(io, .{ .sub_path = "route-01.u16", .data = "ROUTE1_A" });
    try tmp.dir.writeFile(io, .{ .sub_path = "mlp-in-01.bf16", .data = "MLPIN1_A" });

    var cfg: step5_config.Config = .{};
    cfg.num_hidden_layers = 2;
    cfg.moe_layers[1] = true;

    const opts = Options{
        .model_dir = "/m",
        .out_dir = "/o",
        .rate = .{ .n = 64 },
        .codes = .capture,
        .capture_dir = cap_dir,
        .version = "test",
    };

    const d0 = try captureDigest(a, io, cap_dir, &cfg, &.{ 0, 1 });
    const d0_rev = try captureDigest(a, io, cap_dir, &cfg, &.{ 1, 0 });
    try testing.expectEqualSlices(u8, &d0, &d0_rev);
    var rev_bufs: [4][64]u8 = undefined;
    const r0 = try revisionId(&rev_bufs[0], &opts, "cfg", "idx", &d0);

    try tmp.dir.writeFile(io, .{ .sub_path = "trunk-00.safetensors", .data = "TRUNK0_B" });
    const d1 = try captureDigest(a, io, cap_dir, &cfg, &.{ 0, 1 });
    const r1 = try revisionId(&rev_bufs[1], &opts, "cfg", "idx", &d1);
    try testing.expect(!std.mem.eql(u8, r0, r1));

    try tmp.dir.writeFile(io, .{ .sub_path = "route-01.u16", .data = "ROUTE1_B" });
    const d2 = try captureDigest(a, io, cap_dir, &cfg, &.{ 0, 1 });
    const r2 = try revisionId(&rev_bufs[2], &opts, "cfg", "idx", &d2);
    try testing.expect(!std.mem.eql(u8, r1, r2));

    try tmp.dir.writeFile(io, .{ .sub_path = "mlp-in-01.bf16", .data = "MLPIN1_B" });
    const d3 = try captureDigest(a, io, cap_dir, &cfg, &.{ 0, 1 });
    const r3 = try revisionId(&rev_bufs[3], &opts, "cfg", "idx", &d3);
    try testing.expect(!std.mem.eql(u8, r2, r3));
}
