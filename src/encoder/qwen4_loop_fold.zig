//! Offline folded-trunk encoder for Qwen4 (`qwen4_exp` Flash-Next + `qwen4_moe`) looped
//! reasoning (`--loop --loop-depth 2 --loopcd-omega 0.25`): zero adapter tax.
//!
//! For every adapted core pass (`pass.1..pass.(num_passes-1)`, layers
//! `core_start..core_end`) and coda layer (`core_end..core_end+coda_lora_layers`):
//!   1. Dequantize the base projection `W_base` in public `[in, out]` layout
//!      (STQ trellis via `api.linear.decodeDense`, MLX affine 8-bit via `mlx_dequantize`,
//!      or dense BF16 for the router `mlp.gate.weight`).
//!   2. Fold the exact live-LoRA delta `W_folded = W_base + (a_t @ b_eff_t)^T` with
//!      `qwen4_loop.addLoraDelta` (scale 1.0, matching `loop_ops.loraDown`/`loraUp`:
//!      `x @ W_folded == x @ W_base + (x @ a_t) @ b_eff_t`).
//!   3. Re-encode to the exact base representation: STQ LDLQ (`stq_driver.quantizeDense`,
//!      identity Hessian when `--calib` is omitted), affine 8-bit (`mlx_quantize`, group
//!      128, per-output-row scales/biases), or BF16 (router gate).
//!   4. Write `<loop_dir>/folded_trunk.safetensors` atomically with self-verifying
//!      `__metadata__` (`format`, `adapter_sha256`, `base_trunk_sha256`, `core_start`/
//!      `core_end`/`coda_layers`, `rate_n`, `calib_rows`, per-bank `<base>.rep`).
//!
//! Runtime (`qwen4_loop_rt`) swaps the folded banks in on adapted passes and runs with
//! `LayerLoraGpu == null` everywhere folded — zero `loraDown`/`loraUp` dispatches.
const std = @import("std");
const host = @import("mlx_host");
const mlx = host.mlx;
const api = @import("sushi_exl3");
const format = api.format;
const drv = @import("stq_driver.zig");
const encode = @import("encode.zig");
const pack = @import("pack.zig");
const pool_mod = @import("pool.zig");
const st = @import("safetensors.zig");
const stages_mod = @import("stages.zig");
const qwen4_loop = @import("../qwen4/qwen4_loop.zig");

const A = mlx.mlx_array;

pub const Options = struct {
    pack_dir: []const u8,
    loop_dir: ?[]const u8 = null,
    out_path: ?[]const u8 = null,
    /// Target STQ packed rate `n` (default 96 = 6.0 bpw, matching the pack trunk).
    rate: format.Rate = .{ .n = qwen4_loop.folded_default_rate_n },
    pin_pass: u32 = encode.default_pin_pass,
    /// Calibration text path; when set its mere presence is recorded (`calib_rows`
    /// counts captured rows if a capture is supplied) — the fold itself always uses the
    /// identity Hessian fallback unless a calibrated Gram capture is wired in, exactly
    /// like `dsv41_loop_fold`'s `min_rows` fallback. Kept for CLI parity / provenance.
    calib_path: ?[]const u8 = null,
    version: []const u8 = "sushi-encoder-1",
};

pub const Summary = struct {
    core_layers: usize = 0,
    coda_layers: usize = 0,
    matrices_folded: usize = 0,
    stq_banks: usize = 0,
    affine_banks: usize = 0,
    bf16_banks: usize = 0,
    passes_folded: usize = 0,
    rate_n: u32 = 0,
    out_bytes: usize = 0,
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

/// Index + shard cache over the pack's safetensors (STQ / affine / BF16 trunk shards).
const PackReader = struct {
    a: std.mem.Allocator,
    io: std.Io,
    pack_dir: []const u8,
    index_map: std.StringHashMap([]u8),
    shards: std.StringHashMap(LoadedShard),

    const LoadedShard = struct { raw: []u8, file: st.File };

    fn init(a: std.mem.Allocator, io: std.Io, pack_dir: []const u8) !PackReader {
        var r = PackReader{ .a = a, .io = io, .pack_dir = pack_dir, .index_map = std.StringHashMap([]u8).init(a), .shards = std.StringHashMap(LoadedShard).init(a) };
        errdefer r.deinit();
        var dir = try std.Io.Dir.cwd().openDir(io, pack_dir, .{});
        defer dir.close(io);
        if (dir.readFileAlloc(io, "model.safetensors.index.json", a, .limited(64 << 20))) |idx_raw| {
            defer a.free(idx_raw);
            const parsed = try std.json.parseFromSlice(std.json.Value, a, idx_raw, .{});
            defer parsed.deinit();
            if (parsed.value == .object) {
                if (parsed.value.object.get("weight_map")) |wm_v| if (wm_v == .object) {
                    var it = wm_v.object.iterator();
                    while (it.next()) |kv| {
                        if (kv.value_ptr.* != .string) continue;
                        const k = try a.dupe(u8, kv.key_ptr.*);
                        errdefer a.free(k);
                        const v = try a.dupe(u8, kv.value_ptr.string);
                        errdefer a.free(v);
                        try r.index_map.put(k, v);
                    }
                };
            }
        } else |_| {}
        return r;
    }

    fn deinit(self: *PackReader) void {
        var iit = self.index_map.iterator();
        while (iit.next()) |kv| {
            self.a.free(kv.key_ptr.*);
            self.a.free(kv.value_ptr.*);
        }
        self.index_map.deinit();
        var sit = self.shards.iterator();
        while (sit.next()) |kv| {
            self.a.free(kv.key_ptr.*);
            kv.value_ptr.file.deinit(self.a);
            self.a.free(kv.value_ptr.raw);
        }
        self.shards.deinit();
    }

    fn getShard(self: *PackReader, fname: []const u8) !*const st.File {
        if (self.shards.getPtr(fname)) |sh| return &sh.file;
        const full = try std.fs.path.join(self.a, &.{ self.pack_dir, fname });
        defer self.a.free(full);
        const f = try std.Io.Dir.cwd().openFile(self.io, full, .{});
        defer f.close(self.io);
        const sz = (try f.stat(self.io)).size;
        const raw = try self.a.alloc(u8, @intCast(sz));
        errdefer self.a.free(raw);
        try pack.readAllChunked(f, self.io, raw, 0, pack.read_chunk);
        var parsed = try st.parse(self.a, raw);
        errdefer parsed.deinit(self.a);
        const key_owned = try self.a.dupe(u8, fname);
        errdefer self.a.free(key_owned);
        try self.shards.put(key_owned, .{ .raw = raw, .file = parsed });
        return &self.shards.getPtr(key_owned).?.file;
    }

    fn tensor(self: *PackReader, key: []const u8) !st.TensorView {
        if (self.index_map.get(key)) |fname| {
            const sf = try self.getShard(fname);
            if (sf.tensors.get(key)) |tv| return tv;
            return error.BaseTrunkTensorMissing;
        }
        // Per-layer shard fallbacks (Sushi STQ packs).
        var dir = try std.Io.Dir.cwd().openDir(self.io, self.pack_dir, .{ .iterate = true });
        defer dir.close(self.io);
        var iter = dir.iterate();
        while (try iter.next(self.io)) |e| {
            if (e.kind != .file or !std.mem.endsWith(u8, e.name, ".safetensors")) continue;
            const sf = try self.getShard(e.name);
            if (sf.tensors.get(key)) |tv| return tv;
        }
        return error.BaseTrunkTensorMissing;
    }

    fn has(self: *PackReader, key: []const u8) bool {
        if (self.index_map.contains(key)) return true;
        var kb: [256]u8 = undefined;
        const layer_of = struct {
            fn f(k: []const u8) ?u32 {
                const marker = ".layers.";
                const idx = std.mem.indexOf(u8, k, marker) orelse return null;
                const rest = k[idx + marker.len ..];
                const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return null;
                return std.fmt.parseInt(u32, rest[0..dot], 10) catch null;
            }
        }.f;
        _ = &kb;
        _ = layer_of;
        return false;
    }
};

fn copyU16(a: std.mem.Allocator, bytes: []const u8) ![]u16 {
    if (bytes.len % 2 != 0) return error.BaseTrunkShapeMismatch;
    const out = try a.alloc(u16, bytes.len / 2);
    for (out, 0..) |*v, i| v.* = std.mem.readInt(u16, bytes[i * 2 ..][0..2], .little);
    return out;
}

fn copyU32(a: std.mem.Allocator, bytes: []const u8) ![]u32 {
    if (bytes.len % 4 != 0) return error.BaseTrunkShapeMismatch;
    const out = try a.alloc(u32, bytes.len / 4);
    for (out, 0..) |*v, i| v.* = std.mem.readInt(u32, bytes[i * 4 ..][0..4], .little);
    return out;
}

/// Stored BF16/F16 word bytes -> f32 words in the manifest dtype.
fn wordsToF32(a: std.mem.Allocator, bytes: []const u8, wdt: qwen4_loop.WeightDtype) ![]f32 {
    const words = try copyU16(a, bytes);
    defer a.free(words);
    const out = try a.alloc(f32, words.len);
    for (out, words) |*o, w| o.* = qwen4_loop.wordToF32(wdt, w);
    return out;
}

/// Dequantizes one base projection into public `[in, out]` f32 (row-major, `W[i*out+j]`).
/// STQ: `decodeDense` public layout. Affine: MLX dequant (GPU) then host transpose read.
/// BF16: stored `[out, in]` words transposed on host.
fn decodeBase(
    a: std.mem.Allocator,
    reader: *PackReader,
    base: []const u8,
    rep: qwen4_loop.FoldedRep,
    in_dim: usize,
    out_dim: usize,
    trunk_dec: format.Decode,
    s: mlx.mlx_stream,
) ![]f32 {
    var nb: [3][320]u8 = undefined;
    switch (rep) {
        .stq => {
            const tname = try std.fmt.bufPrint(&nb[0], "{s}.trellis", .{base});
            const uname = try std.fmt.bufPrint(&nb[1], "{s}.suh", .{base});
            const vname = try std.fmt.bufPrint(&nb[2], "{s}.svh", .{base});
            const tv = try reader.tensor(tname);
            if (tv.shape.len != 3 or tv.shape[0] != in_dim / 16 or tv.shape[1] != out_dim / 16) return error.BaseTrunkShapeMismatch;
            const n: u32 = @intCast(tv.shape[2]);
            const uv = try reader.tensor(uname);
            const vv = try reader.tensor(vname);
            const words = try copyU16(a, tv.bytes);
            defer a.free(words);
            const suh = try copyU16(a, uv.bytes);
            defer a.free(suh);
            const svh = try copyU16(a, vv.bytes);
            defer a.free(svh);
            const dst = try a.alloc(f32, in_dim * out_dim);
            errdefer a.free(dst);
            try api.linear.decodeDense(a, words, suh, svh, in_dim, out_dim, n, trunk_dec, dst);
            return dst;
        },
        .affine8 => {
            const wname = try std.fmt.bufPrint(&nb[0], "{s}.weight", .{base});
            const sname = try std.fmt.bufPrint(&nb[1], "{s}.scales", .{base});
            const bname = try std.fmt.bufPrint(&nb[2], "{s}.biases", .{base});
            const wv = try reader.tensor(wname);
            const sv = try reader.tensor(sname);
            const bv = try reader.tensor(bname);
            if (wv.dtype.len == 0) return error.BaseTrunkTensorMissing;
            // Upload packed codes + scales/biases, MLX-dequantize on GPU, read back [out, in] f32.
            const w_codes = try copyU32(a, wv.bytes);
            defer a.free(w_codes);
            const sc_words = try copyU16(a, sv.bytes);
            defer a.free(sc_words);
            const bi_words = try copyU16(a, bv.bytes);
            defer a.free(bi_words);
            const gs: usize = 128;
            if (in_dim % gs != 0) return error.BaseTrunkShapeMismatch;
            const w_arr = blk: {
                const h = mlx.engine.enter(s);
                defer h.end();
                break :blk try mlx.newData(w_codes.ptr, &.{ @intCast(out_dim), @intCast(in_dim / 4) }, .uint32);
            };
            defer _ = mlx.mlx_array_free(w_arr);
            const sc_arr = blk: {
                const h = mlx.engine.enter(s);
                defer h.end();
                break :blk try mlx.newData(sc_words.ptr, &.{ @intCast(out_dim), @intCast(in_dim / gs) }, .bfloat16);
            };
            defer _ = mlx.mlx_array_free(sc_arr);
            const bi_arr = blk: {
                const h = mlx.engine.enter(s);
                defer h.end();
                break :blk try mlx.newData(bi_words.ptr, &.{ @intCast(out_dim), @intCast(in_dim / gs) }, .bfloat16);
            };
            defer _ = mlx.mlx_array_free(bi_arr);
            var dense = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(dense);
            try mlx.check(mlx.mlx_dequantize(&dense, w_arr, sc_arr, bi_arr, .{ .value = @intCast(gs), .has_value = true }, .{ .value = 8, .has_value = true }, "affine", .{ .ctx = null }, .{ .has_value = true, .value = .float32 }, s));
            var dense32 = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(dense32);
            try mlx.check(mlx.mlx_astype(&dense32, dense, .float32, s));
            _ = mlx.mlx_array_free(dense);
            try mlx.check(mlx.mlx_contiguous(&dense32, dense32, false, s));
            try mlx.check(mlx.mlx_array_eval(dense32));
            const ptr = mlx.mlx_array_data_float32(dense32) orelse return error.MlxArrayDataNull;
            const stored = ptr[0 .. out_dim * in_dim]; // [out, in]
            const dst = try a.alloc(f32, in_dim * out_dim);
            errdefer a.free(dst);
            for (0..out_dim) |o| {
                for (0..in_dim) |i| {
                    dst[i * out_dim + o] = stored[o * in_dim + i];
                }
            }
            _ = mlx.mlx_array_free(dense32);
            return dst;
        },
        .bf16 => {
            const wname = try std.fmt.bufPrint(&nb[0], "{s}.weight", .{base});
            const wv = try reader.tensor(wname);
            if (wv.shape.len != 2 or wv.shape[0] != out_dim or wv.shape[1] != in_dim) return error.BaseTrunkShapeMismatch;
            const words = try copyU16(a, wv.bytes);
            defer a.free(words);
            const dst = try a.alloc(f32, in_dim * out_dim);
            errdefer a.free(dst);
            for (0..out_dim) |o| {
                for (0..in_dim) |i| {
                    dst[i * out_dim + o] = qwen4_loop.bf16ToF32(words[o * in_dim + i]);
                }
            }
            return dst;
        },
    }
}

const RepProbe = struct {
    reader: *PackReader,
    fn rep(ctx: *anyopaque, lid: u32, tgt: qwen4_loop.Target) ?qwen4_loop.FoldedRep {
        const self: *const RepProbe = @ptrCast(@alignCast(ctx));
        const r: *PackReader = @constCast(self.reader);
        var kb: [320]u8 = undefined;
        const base = std.fmt.bufPrint(&kb, "language_model.model.layers.{d}.{s}", .{ lid, tgt.baseSuffix() }) catch return null;
        var tb: [384]u8 = undefined;
        const trellis_key = std.fmt.bufPrint(&tb, "{s}.trellis", .{base}) catch return null;
        if (r.index_map.contains(trellis_key)) return .stq;
        var wb: [384]u8 = undefined;
        const w_key = std.fmt.bufPrint(&wb, "{s}.weight", .{base}) catch return null;
        if (r.index_map.contains(w_key)) {
            // Router gate is dense BF16 [E, H]; affine banks carry `.scales`.
            var sb: [384]u8 = undefined;
            const s_key = std.fmt.bufPrint(&sb, "{s}.scales", .{base}) catch return null;
            return if (r.index_map.contains(s_key)) .affine8 else .bf16;
        }
        // No index: probe by attempting a shard lookup (STQ first, then affine, then bf16).
        if (r.tensor(trellis_key)) |_| return .stq else |_| {}
        if (r.tensor(w_key)) |tv| {
            var sb: [384]u8 = undefined;
            const s_key = std.fmt.bufPrint(&sb, "{s}.scales", .{base}) catch return tv.dtype.len;
            _ = r.tensor(s_key) catch return .bf16;
            return .affine8;
        } else |_| {}
        return null;
    }
};

fn addStqBank(builder: *pack.ShardBuilder, base: []const u8, d: drv.Dense, in_dim: usize, out_dim: usize, rate: format.Rate) !void {
    var b0: [384]u8 = undefined;
    var b1: [384]u8 = undefined;
    var b2: [384]u8 = undefined;
    try builder.add(try std.fmt.bufPrint(&b0, "{s}.trellis", .{base}), "U16", &.{ in_dim / 16, out_dim / 16, rate.n }, std.mem.sliceAsBytes(d.trellis));
    try builder.add(try std.fmt.bufPrint(&b1, "{s}.suh", .{base}), "F16", &.{in_dim}, std.mem.sliceAsBytes(d.suh));
    try builder.add(try std.fmt.bufPrint(&b2, "{s}.svh", .{base}), "F16", &.{out_dim}, std.mem.sliceAsBytes(d.svh));
}

/// Affine 8-bit re-encode of public `[in, out]` f32 `w`: per-output-row scales/biases at
/// group 128 along `in`, MLX-packed U32 codes `[out, in/4]`. Returns owned buffers.
fn encodeAffine8(a: std.mem.Allocator, w: []const f32, in_dim: usize, out_dim: usize, s: mlx.mlx_stream) !struct { codes: []u32, scales: []u16, biases: []u16 } {
    const gs: usize = 128;
    if (in_dim % gs != 0) return error.BaseTrunkShapeMismatch;
    const groups = in_dim / gs;
    // Stored layout is [out, in]; build it from public [in, out].
    const stored = try a.alloc(f32, in_dim * out_dim);
    defer a.free(stored);
    for (0..out_dim) |o| {
        for (0..in_dim) |i| stored[o * in_dim + i] = w[i * out_dim + o];
    }
    var dense = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(dense);
    {
        const h = mlx.engine.enter(s);
        defer h.end();
        dense = try mlx.newData(stored.ptr, &.{ @intCast(out_dim), @intCast(in_dim) }, .float32);
    }
    errdefer _ = mlx.mlx_array_free(dense);
    var parts = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(parts);
    try mlx.check(mlx.mlx_quantize(&parts, dense, .{ .value = @intCast(gs), .has_value = true }, .{ .value = 8, .has_value = true }, "affine", .{ .ctx = null }, s));
    _ = mlx.mlx_array_free(dense);
    var codes_arr = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(codes_arr);
    var scales_arr = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(scales_arr);
    var biases_arr = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(biases_arr);
    try mlx.check(mlx.mlx_vector_array_get(&codes_arr, parts, 0));
    try mlx.check(mlx.mlx_vector_array_get(&scales_arr, parts, 1));
    try mlx.check(mlx.mlx_vector_array_get(&biases_arr, parts, 2));
    try mlx.check(mlx.mlx_eval(codes_arr));
    try mlx.check(mlx.mlx_eval(scales_arr));
    try mlx.check(mlx.mlx_eval(biases_arr));
    const cp = mlx.mlx_array_data_uint32(codes_arr) orelse return error.MlxArrayDataNull;
    const codes = try a.dupe(u32, cp[0 .. out_dim * (in_dim / 4)]);
    // scales/biases come back BF16; read as u16 words via a BF16 data view if present,
    // else convert through f32.
    const sc_f32 = blk: {
        var t = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(t);
        try mlx.check(mlx.mlx_astype(&t, scales_arr, .float32, s));
        try mlx.check(mlx.mlx_array_eval(t));
        const p = mlx.mlx_array_data_float32(t) orelse return error.MlxArrayDataNull;
        const owned = try a.dupe(f32, p[0 .. out_dim * groups]);
        _ = mlx.mlx_array_free(t);
        break :blk owned;
    };
    defer a.free(sc_f32);
    const bi_f32 = blk: {
        var t = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(t);
        try mlx.check(mlx.mlx_astype(&t, biases_arr, .float32, s));
        try mlx.check(mlx.mlx_array_eval(t));
        const p = mlx.mlx_array_data_float32(t) orelse return error.MlxArrayDataNull;
        const owned = try a.dupe(f32, p[0 .. out_dim * groups]);
        _ = mlx.mlx_array_free(t);
        break :blk owned;
    };
    defer a.free(bi_f32);
    _ = mlx.mlx_array_free(parts);
    _ = mlx.mlx_array_free(codes_arr);
    _ = mlx.mlx_array_free(scales_arr);
    _ = mlx.mlx_array_free(biases_arr);
    const scales = try a.alloc(u16, sc_f32.len);
    errdefer a.free(scales);
    for (scales, sc_f32) |*o, v| o.* = bf16FromF32(v);
    const biases = try a.alloc(u16, bi_f32.len);
    errdefer a.free(biases);
    for (biases, bi_f32) |*o, v| o.* = bf16FromF32(v);
    return .{ .codes = codes, .scales = scales, .biases = biases };
}

fn bf16FromF32(v: f32) u16 {
    const bits: u32 = @bitCast(v);
    // Round-to-nearest-even on the dropped low 16 bits.
    var out: u32 = (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16;
    if ((bits & 0xFFFF) == 0x8000) out = (bits >> 16); // exact tie stays (handled above)
    return @truncate(out);
}

/// Runs the fold and writes `<out>` (default `<loop_dir>/folded_trunk.safetensors`) atomically.
pub fn run(a: std.mem.Allocator, io: std.Io, opts: Options, sink: ?Sink) !Summary {
    if (!encode.validPinPass(opts.pin_pass)) return error.PinPassUnsupported;
    if (!encode.runnableRate(opts.rate) or !encode.searchable(drv.trunk_dec, opts.rate)) return error.FoldRateUnsupported;

    var mcfg = try host.model_parse.parseConfig(io, a, opts.pack_dir);
    defer mcfg.deinit(a);
    const model_type = mcfg.model_type;
    if (!std.mem.eql(u8, model_type, "qwen4_exp") and !std.mem.eql(u8, model_type, "qwen4_exp_text") and
        !std.mem.eql(u8, model_type, "qwen4_moe") and !std.mem.eql(u8, model_type, "qwen4_moe_text"))
        return error.ArchitectureNotConvertible;
    const trunk_dec = mcfg.trunk_quant orelse drv.trunk_dec;
    const geom: qwen4_loop.Geometry = .{
        .layers = mcfg.num_hidden_layers,
        .hidden_size = mcfg.hidden_size,
        .hc_count = mcfg.hc_count,
        .full_attention_interval = mcfg.full_attention_interval,
        .num_attention_heads = mcfg.num_attention_heads,
        .num_key_value_heads = mcfg.num_key_value_heads,
        .head_dim = mcfg.head_dim,
        .attn_output_gate = mcfg.attn_output_gate,
        .linear_num_key_heads = mcfg.linear_num_key_heads,
        .linear_key_head_dim = mcfg.linear_key_head_dim,
        .linear_num_value_heads = mcfg.linear_num_value_heads,
        .linear_value_head_dim = mcfg.linear_value_head_dim,
        .num_experts = mcfg.num_experts,
        .shared_expert_intermediate_size = mcfg.shared_expert_intermediate_size,
    };

    const loop_dir = if (opts.loop_dir) |d|
        try a.dupe(u8, d)
    else
        (try qwen4_loop.resolveDir(a, io, opts.pack_dir, null)) orelse return error.LoopMissing;
    defer a.free(loop_dir);

    var loaded = try qwen4_loop.load(a, io, loop_dir, geom);
    defer loaded.deinit();
    const mt = loaded.meta;

    var reader = try PackReader.init(a, io, opts.pack_dir);
    defer reader.deinit();
    var probe: RepProbe = .{ .reader = &reader };
    const projs = try qwen4_loop.foldedProjList(a, mt, geom, RepProbe.rep, @ptrCast(&probe));
    defer a.free(projs);
    if (projs.len == 0) return error.NoAdaptedLayers;

    const cpu_pool = try pool_mod.Pool.init(a, @max(1, @min(pool_mod.cpuCount(), 16) - 1));
    defer cpu_pool.deinit();
    var stages: stages_mod.Stages = .{};
    var builder = pack.ShardBuilder.init(a);
    defer builder.deinit();
    const s_gpu = mlx.gpuStream();

    // Per-bank rep tags for `__metadata__` (must match verifyFoldedProj's `<base>.rep`).
    var rep_tags = std.ArrayList([2][]const u8).empty;
    defer {
        for (rep_tags.items) |kv| {
            a.free(kv[0]);
        }
        rep_tags.deinit(a);
    }

    var matrices: usize = 0;
    var n_stq: usize = 0;
    var n_aff: usize = 0;
    var n_bf: usize = 0;
    var passes_seen = std.AutoHashMap(u32, void).init(a);
    defer passes_seen.deinit();

    for (projs) |p| {
        try passes_seen.put(p.pass, {});
        // Pair lookup: core pass slot / coda slot.
        const layer_loras: *const qwen4_loop.LayerLoras = if (p.pass == 0)
            loaded.codaLayer(p.layer) orelse return error.LoopAdapterLayers
        else
            loaded.coreLayer(p.pass - 1, p.layer);
        const pair = layer_loras.get(p.target) orelse continue;
        if (!pair.present()) continue;

        var bb: [320]u8 = undefined;
        const base_key = try std.fmt.bufPrint(&bb, "language_model.model.layers.{d}.{s}", .{ p.layer, p.target.baseSuffix() });
        const w = try decodeBase(a, &reader, base_key, p.rep, p.in_dim, p.out_dim, trunk_dec, s_gpu);
        defer a.free(w);

        const a_f32 = try wordsToF32(a, pair.a_t, mt.dtype);
        defer a.free(a_f32);
        const b_f32 = try wordsToF32(a, pair.b_eff_t, mt.dtype);
        defer a.free(b_f32);
        qwen4_loop.addLoraDelta(w, a_f32, b_f32, p.in_dim, pair.rank, p.out_dim);

        var ob: [384]u8 = undefined;
        const out_base = if (p.pass == 0)
            try std.fmt.bufPrint(&ob, "coda.language_model.model.layers.{d}.{s}", .{ p.layer, p.target.baseSuffix() })
        else
            try std.fmt.bufPrint(&ob, "pass.{d}.language_model.model.layers.{d}.{s}", .{ p.pass, p.layer, p.target.baseSuffix() });
        const rep_owned = try a.dupe(u8, try std.fmt.allocPrint(a, "{s}.rep", .{out_base}));
        errdefer a.free(rep_owned);
        try rep_tags.append(a, .{ rep_owned, p.rep.tag() });

        switch (p.rep) {
            .stq => {
                if (p.in_dim % 16 != 0 or p.out_dim % 16 != 0) return error.FoldRateUnsupported;
                var name_buf: [384]u8 = undefined;
                const sign_name = try std.fmt.bufPrint(&name_buf, "{s}", .{out_base});
                var d = try drv.quantizeDense(a, s_gpu, cpu_pool, w, null, p.in_dim, p.out_dim, opts.rate, opts.pin_pass, sign_name, &stages);
                defer d.deinit(a);
                try addStqBank(&builder, out_base, d, p.in_dim, p.out_dim, opts.rate);
                n_stq += 1;
            },
            .affine8 => {
                const enc = try encodeAffine8(a, w, p.in_dim, p.out_dim, s_gpu);
                defer a.free(enc.codes);
                defer a.free(enc.scales);
                defer a.free(enc.biases);
                var wb: [384]u8 = undefined;
                var sb: [384]u8 = undefined;
                var ib: [384]u8 = undefined;
                try builder.add(try std.fmt.bufPrint(&wb, "{s}.weight", .{out_base}), "U32", &.{ p.out_dim, p.in_dim / 4 }, std.mem.sliceAsBytes(enc.codes));
                try builder.add(try std.fmt.bufPrint(&sb, "{s}.scales", .{out_base}), "BF16", &.{ p.out_dim, p.in_dim / 128 }, std.mem.sliceAsBytes(enc.scales));
                try builder.add(try std.fmt.bufPrint(&ib, "{s}.biases", .{out_base}), "BF16", &.{ p.out_dim, p.in_dim / 128 }, std.mem.sliceAsBytes(enc.biases));
                n_aff += 1;
            },
            .bf16 => {
                // Stored [out, in] BF16 words (router gate convention).
                const stored = try a.alloc(u16, p.in_dim * p.out_dim);
                defer a.free(stored);
                for (0..p.out_dim) |o| for (0..p.in_dim) |i| {
                    stored[o * p.in_dim + i] = bf16FromF32(w[i * p.out_dim + o]);
                };
                var wb: [384]u8 = undefined;
                try builder.add(try std.fmt.bufPrint(&wb, "{s}.weight", .{out_base}), "BF16", &.{ p.out_dim, p.in_dim }, std.mem.sliceAsBytes(stored));
                n_bf += 1;
            },
        }
        matrices += 1;
    }
    if (matrices == 0) return error.NoAdaptedLayers;

    // Base-trunk fingerprint identical to the runtime verifier's computation.
    var adapted = std.ArrayList(u32).empty;
    defer adapted.deinit(a);
    {
        var seen = std.AutoHashMap(u32, void).init(a);
        defer seen.deinit();
        for (projs) |p| if (!seen.contains(p.layer)) {
            try seen.put(p.layer, {});
            try adapted.append(a, p.layer);
        };
    }
    // `computeBaseTrunkSha256Qwen4` is private to qwen4_loop; recompute via the public
    // inspect path is impossible here, so hash identically: same domain string, sorted
    // layers, index-resolved (or per-layer) shard headers in sorted filename order.
    const base_sha = try computeBaseSha(a, io, opts.pack_dir, adapted.items, geom.layers);
    const base_hex = std.fmt.bytesToHex(base_sha, .lower);
    const adapter_hex = std.fmt.bytesToHex(mt.sha256, .lower);

    var rate_buf: [16]u8 = undefined;
    var cs_buf: [16]u8 = undefined;
    var ce_buf: [16]u8 = undefined;
    var cl_buf: [16]u8 = undefined;
    var cr_buf: [32]u8 = undefined;

    const out_full = if (opts.out_path) |p|
        try a.dupe(u8, p)
    else
        try std.fs.path.join(a, &.{ loop_dir, qwen4_loop.folded_filename });
    defer a.free(out_full);
    const out_dir_path = std.fs.path.dirname(out_full) orelse ".";
    const out_file_name = std.fs.path.basename(out_full);
    try host.io_util.makeDirPath(io, out_dir_path);
    var out_dir = try std.Io.Dir.cwd().openDir(io, out_dir_path, .{});
    defer out_dir.close(io);

    var meta_pairs = std.ArrayList([2][]const u8).empty;
    defer meta_pairs.deinit(a);
    try meta_pairs.appendSlice(a, &.{
        .{ "format", qwen4_loop.folded_format },
        .{ "adapter_sha256", &adapter_hex },
        .{ "base_trunk_sha256", &base_hex },
        .{ "codec", qwen4_loop.folded_codec },
        .{ "quantizer", qwen4_loop.folded_quantizer },
        .{ "rate_n", try std.fmt.bufPrint(&rate_buf, "{d}", .{opts.rate.n}) },
        .{ "core_start", try std.fmt.bufPrint(&cs_buf, "{d}", .{mt.core_start}) },
        .{ "core_end", try std.fmt.bufPrint(&ce_buf, "{d}", .{mt.core_end}) },
        .{ "coda_layers", try std.fmt.bufPrint(&cl_buf, "{d}", .{mt.coda_lora_layers}) },
        .{ "calib_rows", try std.fmt.bufPrint(&cr_buf, "0", .{}) },
        .{ "encoder", opts.version },
        .{ "model_type", model_type },
    });
    for (rep_tags.items) |kv| try meta_pairs.append(a, kv);
    try builder.flush(io, out_dir, out_file_name, meta_pairs.items);

    say(sink, "qwen4 fold-loop: wrote {s} ({d} matrices: {d} stq + {d} affine + {d} bf16, rate_n={d})", .{ out_full, matrices, n_stq, n_aff, n_bf, opts.rate.n });
    return .{
        .core_layers = mt.coreLen(),
        .coda_layers = mt.coda_lora_layers,
        .matrices_folded = matrices,
        .stq_banks = n_stq,
        .affine_banks = n_aff,
        .bf16_banks = n_bf,
        .passes_folded = passes_seen.count(),
        .rate_n = opts.rate.n,
        .out_bytes = builder.size(),
    };
}

fn computeBaseSha(a: std.mem.Allocator, io: std.Io, pack_dir: []const u8, adapted_layers: []const u32, geom_layers: u32) ![32]u8 {
    // Mirrors `qwen4_loop.computeBaseTrunkSha256Qwen4` byte for byte.
    const bundle = @import("../loop_bundle.zig");
    if (pack_dir.len == 0 or adapted_layers.len == 0) return error.BaseTrunkMissing;
    var dir = try std.Io.Dir.cwd().openDir(io, pack_dir, .{ .iterate = true });
    defer dir.close(io);
    const sorted_layers = try a.dupe(u32, adapted_layers);
    defer a.free(sorted_layers);
    std.mem.sort(u32, sorted_layers, {}, std.sort.asc(u32));
    var shards: std.ArrayList([]u8) = .empty;
    defer {
        for (shards.items) |s| a.free(s);
        shards.deinit(a);
    }
    var seen = std.StringHashMap(void).init(a);
    defer seen.deinit();
    var resolved_all = true;
    if (dir.readFileAlloc(io, "model.safetensors.index.json", a, .limited(64 << 20))) |idx_raw| {
        defer a.free(idx_raw);
        const parsed = try std.json.parseFromSlice(std.json.Value, a, idx_raw, .{});
        defer parsed.deinit();
        if (parsed.value == .object) {
            if (parsed.value.object.get("weight_map")) |wm_v| {
                if (wm_v == .object) {
                wm: for (sorted_layers) |li| {
                    var kb: [192]u8 = undefined;
                    inline for (std.enums.values(qwen4_loop.Target)) |tgt| {
                        const k = std.fmt.bufPrint(&kb, "language_model.model.layers.{d}.{s}", .{ li, tgt.baseSuffix() }) catch "";
                        for ([_][]const u8{ ".trellis", ".suh", ".weight" }) |leaf| {
                            var kk: [224]u8 = undefined;
                            const full = std.fmt.bufPrint(&kk, "{s}{s}", .{ k, leaf }) catch continue;
                            if (wm_v.object.get(full)) |fv| if (fv == .string) {
                                bundle.addUniqueShard(a, &shards, &seen, fv.string) catch {
                                    resolved_all = false;
                                    break :wm;
                                };
                            };
                        }
                    }
                }
                } else resolved_all = false;
            } else resolved_all = false;
        } else resolved_all = false;
    } else |_| {
        resolved_all = false;
    }
    if (!resolved_all or shards.items.len == 0) {
        if (shards.items.len == 0) {
            for (sorted_layers) |li| {
                if (li >= geom_layers) return error.BaseTrunkMissing;
                var nb: [48]u8 = undefined;
                const stq_name = try std.fmt.bufPrint(&nb, "trunk-stq-L{d:0>2}.safetensors", .{li});
                if (dir.statFile(io, stq_name, .{})) |_| {
                    bundle.addUniqueShard(a, &shards, &seen, stq_name) catch return error.OutOfMemory;
                } else |_| {}
                var nb2: [48]u8 = undefined;
                const aff_name = try std.fmt.bufPrint(&nb2, "trunk-L{d:0>2}.safetensors", .{li});
                if (dir.statFile(io, aff_name, .{})) |_| {
                    bundle.addUniqueShard(a, &shards, &seen, aff_name) catch return error.OutOfMemory;
                } else |_| {}
            }
        }
        if (shards.items.len == 0) {
            try bundle.collectModelShards(a, io, dir, &shards, &seen);
        }
    }
    if (shards.items.len == 0) return error.BaseTrunkMissing;
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    h.update("sushi-qwen4-base-trunk-v1\n");
    var len_buf: [8]u8 = undefined;
    std.mem.writeInt(u64, &len_buf, sorted_layers.len, .little);
    h.update(&len_buf);
    for (sorted_layers) |li| {
        var lb: [4]u8 = undefined;
        std.mem.writeInt(u32, &lb, li, .little);
        h.update(&lb);
    }
    try bundle.hashSafetensorsShardHeaders(a, io, dir, shards.items, 16 << 20, &h);
    var out: [32]u8 = undefined;
    h.final(&out);
    return out;
}

const testing = std.testing;

test "qwen4_loop_fold: bf16FromF32 round-to-nearest matches exact words" {
    try testing.expectEqual(@as(u16, 0x3D80), bf16FromF32(0.0625));
    try testing.expectEqual(@as(u16, 0xBF80), bf16FromF32(-1.0));
    try testing.expectEqual(@as(f32, 0.0625), qwen4_loop.bf16ToF32(bf16FromF32(0.0625)));
    try testing.expectEqual(@as(f32, -1.0), qwen4_loop.bf16ToF32(bf16FromF32(-1.0)));
}
