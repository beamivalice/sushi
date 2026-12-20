//! Calibrated LDLQ Folded Trunk encoder for DeepSeek-V4.1 looped reasoning (`--loop`).
//!
//! Eliminates live LoRA connector dispatches on passes `q >= 1` (core) and `coda` by:
//! 1. Capturing per-linear activation Grams `H = X^T X` on actual looped passes (`q >= 1` for core layers
//!    and `coda` layers, strictly excluding pass `q == 0` stock core visits) via `dsv41_model.Model.tap`.
//! 2. Merging `W_merged = W_base + lora_scale * (A @ B)` in public `[in, out]` layout (either from an
//!    unquantized `--base-model` source checkpoint for zero double-quantization error, or by dequantizing
//!    the pack's own STQ trunk shards as fallback).
//! 3. Quantizing all 8 adapted trunk matrices per adapted layer with `dsv41.quantizeDense` (`spec1-w15`,
//!    default `rate.n = 80` = 5.0 bpw) against the captured looped-pass Gram `H`.
//! 4. Writing `<loop_dir>/folded_trunk.safetensors` atomically with self-verifying `__metadata__` bindings
//!    (`adapter_core_sha256`, `adapter_coda_sha256`, `base_trunk_sha256`, `codec`, `rate_n`, `quantizer`,
//!    `lora_scale`, `core_start`, `core_end`, `coda_layers`, `calib_rows`).
const std = @import("std");
const host = @import("mlx_host");
const api = @import("sushi_exl3");
const format = api.format;
const calib = @import("../core/calib.zig");
const cooler_ops = @import("../pipeline/cooler_ops.zig");
const dsv41 = @import("dsv41.zig");
const encode = @import("../codecs/encode.zig");
const metal_ctx = @import("../core/metal_ctx.zig");
const pack = @import("../core/pack.zig");
const pool_mod = @import("../core/pool.zig");
const source = @import("../core/source.zig");
const st = @import("../core/safetensors.zig");
const stages_mod = @import("../core/stages.zig");
const expectError = @import("../core/test_expect.zig").expectError;

const lanes = 8;
const Lanes = @Vector(lanes, f64);

const dsv_cfg = host.dsv41_config;
const dsv_model = host.dsv41_model;
const dsv_loop = dsv_model.loop_mod;
const dsv_lora = dsv_model.lora_mod;
const A = cooler_ops.Arr;

pub const Options = struct {
    pack_dir: []const u8,
    /// Optional explicit loop export directory (defaults to `<pack_dir>/loop`).
    loop_dir: ?[]const u8 = null,
    /// Optional unquantized base checkpoint directory for zero double-quantization error.
    base_model_dir: ?[]const u8 = null,
    /// Optional calibration text file or `.bin`/`.u32` token file.
    calib_path: ?[]const u8 = null,
    /// Optional explicit pre-tokenized calibration windows (programmatic/test caller).
    calib_windows: ?[]const []const u32 = null,
    /// Output safetensors file path (defaults to `<loop_dir>/folded_trunk.safetensors`).
    out_path: ?[]const u8 = null,
    /// Target STQ packed rate `n` (default `80` = 5.0 bpw).
    rate: format.Rate = .{ .n = dsv_loop.folded_default_rate_n },
    /// Maximum calibration tokens when tokenizing text or generating fallback windows.
    max_tokens: u32 = 4096,
    /// Maximum tokens per calibration forward window (clamped to `cfg.max_pos`).
    window_len: u32 = 512,
    /// Trellis search pin_pass width.
    pin_pass: u32 = encode.default_pin_pass,
    /// Minimum captured activation rows before using the calibrated Gram instead of identity fallback (matches `dsv41.Options.min_rows`).
    min_rows: u64 = 64,
    /// Expert cache budget for the calibration forward (16 GiB fits mixed-rate >=2.7bpw packs).
    expert_cache_bytes: u64 = 16 << 30,
    version: []const u8 = "sushi-encoder-1",
};

pub const Summary = struct {
    core_layers: usize = 0,
    coda_layers: usize = 0,
    matrices_quantized: usize = 0,
    calib_windows: usize = 0,
    calib_tokens: u64 = 0,
    calib_rows: u64 = 0,
    identity_grams: usize = 0,
    used_base_model: bool = false,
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

/// Exact f64-accumulated LoRA merge into public `[in, out]` weight matrix `w`:
/// `w[i, j] += scale * sum_{k=0..rank-1} a[i, k] * b[k, j]`.
pub fn addLoraDelta(w: []f32, a_mat: []const f32, b_mat: []const f32, in: usize, rank: usize, out: usize, scale: f32) void {
    std.debug.assert(w.len == in * out);
    std.debug.assert(a_mat.len == in * rank);
    std.debug.assert(b_mat.len == rank * out);
    const sc: f64 = scale;
    for (0..in) |i| {
        const a_row = a_mat[i * rank ..][0..rank];
        const w_row = w[i * out ..][0..out];
        var j: usize = 0;
        while (j + lanes <= out) : (j += lanes) {
            var acc: Lanes = @splat(0);
            for (0..rank) |k| {
                const av: Lanes = @splat(@as(f64, a_row[k]));
                const bv: Lanes = @floatCast(@as(@Vector(lanes, f32), b_mat[k * out + j ..][0..lanes].*));
                acc += av * bv;
            }
            const wv: Lanes = @floatCast(@as(@Vector(lanes, f32), w_row[j..][0..lanes].*));
            const res: Lanes = wv + @as(Lanes, @splat(sc)) * acc;
            const narrow: @Vector(lanes, f32) = @floatCast(res);
            w_row[j..][0..lanes].* = narrow;
        }
        while (j < out) : (j += 1) {
            var acc: f64 = 0;
            for (0..rank) |k| acc += @as(f64, a_row[k]) * @as(f64, b_mat[k * out + j]);
            w_row[j] = @floatCast(@as(f64, w_row[j]) + sc * acc);
        }
    }
}

/// The 6 input Gram slots captured per adapted layer during looped calibration.
const GramSlot = enum(usize) {
    attn_in = 0,
    q_lora = 1,
    wo_a_in = 2,
    wo_b_in = 3,
    ffn_in = 4,
    shared_act = 5,
};
const num_gram_slots = std.enums.values(GramSlot).len;

const LayerGrams = struct {
    layer: u32,
    acc: [num_gram_slots][]f64,
    rows: [num_gram_slots]u64 = @splat(0),

    fn init(a: std.mem.Allocator, layer: u32, geom: dsv_lora.Geometry) !LayerGrams {
        const sizes = [num_gram_slots]usize{
            geom.dim * geom.dim,
            geom.q_lora * geom.q_lora,
            geom.o_groups * geom.gin * geom.gin,
            geom.o_in * geom.o_in,
            geom.dim * geom.dim,
            geom.inter * geom.inter,
        };
        var acc: [num_gram_slots][]f64 = undefined;
        var made: usize = 0;
        errdefer for (acc[0..made]) |buf| a.free(buf);
        for (sizes, 0..) |sz, i| {
            acc[i] = try a.alloc(f64, sz);
            @memset(acc[i], 0);
            made = i + 1;
        }
        return .{ .layer = layer, .acc = acc };
    }

    fn deinit(self: *LayerGrams, a: std.mem.Allocator) void {
        for (self.acc) |buf| a.free(buf);
    }
};

/// Calibration tap callback: filters ONLY adapted visits (`q >= 1` inside core `[core_start, core_end)` or
/// `control`, plus `coda` layers `>= core_end`) and accumulates `H = X^T X` in f64 on host from GPU f32 matmuls.
const FoldTap = struct {
    a: std.mem.Allocator,
    ctx: *metal_ctx.Ctx,
    model: *const dsv_model.Model,
    meta: dsv_loop.Meta,
    layer_to_slot: []const ?usize,
    grams: []LayerGrams,
    total_adapted_rows: u64 = 0,

    fn tap(self: *FoldTap) dsv_model.Tap {
        return .{ .ctx = self, .input = onInput, .routes = onRoutes, .expert_act = onExpertAct };
    }

    fn onRoutes(_: *anyopaque, _: usize, _: A, _: A) anyerror!void {}
    fn onExpertAct(_: *anyopaque, _: usize, _: A, _: A) anyerror!void {}

    fn onInput(ctx_raw: *anyopaque, layer: usize, kind: dsv_model.TapKind, x: A) anyerror!void {
        const self: *FoldTap = @ptrCast(@alignCast(ctx_raw));
        if (layer >= self.layer_to_slot.len) return;
        const slot_idx = self.layer_to_slot[layer] orelse return;
        // Strictly exclude stock pass q == 0 visits inside the core (unless control export).
        if (layer < self.meta.core_end) {
            if (!self.meta.control and self.model.loop_pass == 0) return;
        }
        const gs: GramSlot = switch (kind) {
            .attn_in => .attn_in,
            .q_lora => .q_lora,
            .wo_a_in => .wo_a_in,
            .wo_b_in => .wo_b_in,
            .ffn_in => .ffn_in,
            .shared_act => .shared_act,
            else => return,
        };
        const grouped = gs == .wo_a_in;
        var gram_entry: ?metal_ctx.PoolEntry = null;
        defer if (gram_entry) |e| self.ctx.releasePooled(e);
        const info = try cooler_ops.syrkIntoPool(self.ctx, x, grouped, &gram_entry);
        const dst = self.grams[slot_idx].acc[@backingInt(gs)];
        const count = if (info.ndim == 3) info.dims[0] * info.dims[1] * info.dims[2] else info.dims[0] * info.dims[1];
        if (count != dst.len) return error.FoldGramShapeMismatch;
        const src_slice: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, gram_entry.?.buf.bytes()[0 .. count * @sizeOf(f32)]));
        addF32IntoF64(dst, src_slice);
        self.grams[slot_idx].rows[@backingInt(gs)] += info.rows;
        if (gs == .attn_in) self.total_adapted_rows += info.rows;
    }
};

/// Cache of parsed base STQ trunk shards from `pack_dir` for the fallback dequantization path
/// (when `--base-model` is not provided).
const PackTrunkReader = struct {
    a: std.mem.Allocator,
    io: std.Io,
    pack_dir: []const u8,
    trunk_dec: format.Decode,
    index_map: std.StringHashMap([]u8),
    shards: std.StringHashMap(LoadedShard),

    const LoadedShard = struct {
        raw: []u8,
        file: st.File,
    };

    fn init(a: std.mem.Allocator, io: std.Io, pack_dir: []const u8, trunk_dec: format.Decode) !PackTrunkReader {
        var r = PackTrunkReader{
            .a = a,
            .io = io,
            .pack_dir = pack_dir,
            .trunk_dec = trunk_dec,
            .index_map = std.StringHashMap([]u8).init(a),
            .shards = std.StringHashMap(LoadedShard).init(a),
        };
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

    fn deinit(self: *PackTrunkReader) void {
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

    fn getShard(self: *PackTrunkReader, fname: []const u8) !*const st.File {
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

    fn resolveFileForLayer(self: *PackTrunkReader, layer: u32, key: []const u8) ![]const u8 {
        if (self.index_map.get(key)) |fname| return fname;
        var nb: [48]u8 = undefined;
        const per_layer = try std.fmt.bufPrint(&nb, "model-trunk-{d:0>2}.safetensors", .{layer});
        var dir = try std.Io.Dir.cwd().openDir(self.io, self.pack_dir, .{});
        defer dir.close(self.io);
        if (dir.statFile(self.io, per_layer, .{})) |_| {
            const k = try self.a.dupe(u8, key);
            errdefer self.a.free(k);
            const v = try self.a.dupe(u8, per_layer);
            errdefer self.a.free(v);
            try self.index_map.put(k, v);
            return v;
        } else |_| {}
        return error.BaseTrunkTensorMissing;
    }

    const BankViews = struct {
        tv: st.TensorView,
        uv: st.TensorView,
        vv: st.TensorView,
    };

    fn resolveBank(self: *PackTrunkReader, layer: u32, tail: []const u8) !BankViews {
        const prefixes = [_][]const u8{ "layers", "model.layers" };
        for (prefixes) |pfx| {
            var kb: [128]u8 = undefined;
            const t_key = try std.fmt.bufPrint(&kb, "{s}.{d}.{s}.trellis", .{ pfx, layer, tail });
            const fname = self.resolveFileForLayer(layer, t_key) catch continue;
            const sf = try self.getShard(fname);
            const tv = sf.tensors.get(t_key) orelse continue;
            var ub: [128]u8 = undefined;
            const u_key = try std.fmt.bufPrint(&ub, "{s}.{d}.{s}.suh", .{ pfx, layer, tail });
            var vb: [128]u8 = undefined;
            const v_key = try std.fmt.bufPrint(&vb, "{s}.{d}.{s}.svh", .{ pfx, layer, tail });
            const uv = sf.tensors.get(u_key) orelse return error.BaseTrunkTensorMissing;
            const vv = sf.tensors.get(v_key) orelse return error.BaseTrunkTensorMissing;
            return .{ .tv = tv, .uv = uv, .vv = vv };
        }
        return error.BaseTrunkTensorMissing;
    }

    /// Decodes a non-grouped STQ trunk bank `<prefix>.<tail>` into f32 `[in, out]` public layout.
    fn decodeLinear(self: *PackTrunkReader, layer: u32, tail: []const u8, in: usize, out: usize, dst: []f32) !void {
        const b = try self.resolveBank(layer, tail);
        if (b.tv.shape.len != 3 or b.tv.shape[0] != in / 16 or b.tv.shape[1] != out / 16) return error.BaseTrunkShapeMismatch;
        const n: u32 = @intCast(b.tv.shape[2]);
        const words = try copyU16Slice(self.a, b.tv.bytes);
        defer self.a.free(words);
        const suh = try copyU16Slice(self.a, b.uv.bytes);
        defer self.a.free(suh);
        const svh = try copyU16Slice(self.a, b.vv.bytes);
        defer self.a.free(svh);
        try api.linear.decodeDense(self.a, words, suh, svh, in, out, n, self.trunk_dec, dst);
    }

    /// Decodes group `g` of grouped STQ `<prefix>.attn.wo_a` into f32 `[gin, o_lora]` public layout,
    /// slicing only group `g`'s exact byte range before copying.
    fn decodeWoAGroup(self: *PackTrunkReader, layer: u32, g: usize, groups: usize, gin: usize, o_lora: usize, dst: []f32) !void {
        const b = try self.resolveBank(layer, "attn.wo_a");
        if (b.tv.shape.len != 4 or b.tv.shape[0] != groups or b.tv.shape[1] != gin / 16 or b.tv.shape[2] != o_lora / 16) return error.BaseTrunkShapeMismatch;
        const n: u32 = @intCast(b.tv.shape[3]);
        const tile_words = (gin / 16) * (o_lora / 16) * @as(usize, n);
        const tw_bytes = tile_words * 2;
        const u_bytes = gin * 2;
        const v_bytes = o_lora * 2;
        if (b.tv.bytes.len != groups * tw_bytes or b.uv.bytes.len != groups * u_bytes or b.vv.bytes.len != groups * v_bytes)
            return error.BaseTrunkShapeMismatch;
        const words = try copyU16Slice(self.a, b.tv.bytes[g * tw_bytes ..][0..tw_bytes]);
        defer self.a.free(words);
        const suh = try copyU16Slice(self.a, b.uv.bytes[g * u_bytes ..][0..u_bytes]);
        defer self.a.free(suh);
        const svh = try copyU16Slice(self.a, b.vv.bytes[g * v_bytes ..][0..v_bytes]);
        defer self.a.free(svh);
        try api.linear.decodeDense(self.a, words, suh, svh, gin, o_lora, n, self.trunk_dec, dst);
    }
};

fn copyU16Slice(a: std.mem.Allocator, bytes: []const u8) ![]u16 {
    if (bytes.len % 2 != 0) return error.BaseTrunkShapeMismatch;
    const out = try a.alloc(u16, bytes.len / 2);
    for (out, 0..) |*v, i| v.* = std.mem.readInt(u16, bytes[i * 2 ..][0..2], .little);
    return out;
}

const CalibWindows = struct {
    owned_bufs: [][]u32,
    slices: [][]const u32,
    total_tokens: u64,

    fn deinit(self: *CalibWindows, a: std.mem.Allocator) void {
        for (self.owned_bufs) |b| a.free(b);
        a.free(self.owned_bufs);
        a.free(self.slices);
    }
};

fn buildCalibWindows(a: std.mem.Allocator, io: std.Io, opts: Options, dcfg: *const dsv_cfg.Config) !CalibWindows {
    const win_len: usize = @max(@as(usize, 1), @min(@as(usize, opts.window_len), @as(usize, dcfg.max_pos)));
    if (opts.calib_windows) |given| {
        const bufs = try a.alloc([]u32, given.len);
        var made: usize = 0;
        errdefer {
            for (bufs[0..made]) |b| a.free(b);
            a.free(bufs);
        }
        const slices = try a.alloc([]const u32, given.len);
        errdefer a.free(slices);
        var total: u64 = 0;
        for (given, 0..) |w, i| {
            const n = @min(w.len, win_len);
            bufs[i] = try a.dupe(u32, w[0..n]);
            slices[i] = bufs[i];
            made = i + 1;
            total += n;
        }
        return .{ .owned_bufs = bufs, .slices = slices, .total_tokens = total };
    }

    var all_tokens: std.ArrayList(u32) = .empty;
    defer all_tokens.deinit(a);
    const max_toks: usize = @max(@as(usize, 1), opts.max_tokens);

    if (opts.calib_path) |cp| {
        if (std.mem.endsWith(u8, cp, ".bin") or std.mem.endsWith(u8, cp, ".u32")) {
            const raw = try std.Io.Dir.cwd().readFileAlloc(io, cp, a, .limited(256 << 20));
            defer a.free(raw);
            const n_toks = @min(raw.len / 4, max_toks);
            try all_tokens.ensureTotalCapacity(a, n_toks);
            for (0..n_toks) |i| {
                const id = std.mem.readInt(u32, raw[i * 4 ..][0..4], .little);
                all_tokens.appendAssumeCapacity(id % dcfg.vocab);
            }
        } else {
            var tok = try host.tokenizer.loadTokenizerAny(io, a, opts.pack_dir);
            defer tok.deinit();
            var wins = try calib.fileWindows(a, io, &tok, cp, opts.max_tokens);
            defer wins.deinit();
            for (wins.ids) |id| {
                if (all_tokens.items.len >= max_toks) break;
                try all_tokens.append(a, id % dcfg.vocab);
            }
        }
    } else if (host.tokenizer.loadTokenizerAny(io, a, opts.pack_dir)) |tok_val| {
        var tok = tok_val;
        defer tok.deinit();
        const home = std.c.getenv("HOME");
        if (home) |h| {
            var cache_buf: [std.fs.max_path_bytes]u8 = undefined;
            const cache = try std.fmt.bufPrint(&cache_buf, "{s}/.sushi/cache", .{std.mem.span(h)});
            if (calib.defaultWindows(a, io, &tok, cache, opts.max_tokens, .{ .fetch = calib.curlFetch })) |wins_val| {
                var wins = wins_val;
                defer wins.deinit();
                for (wins.ids) |id| {
                    if (all_tokens.items.len >= max_toks) break;
                    try all_tokens.append(a, id % dcfg.vocab);
                }
            } else |_| {}
        }
    } else |_| {}

    // Fallback deterministic calibration tokens (e.g. tiny synthetic test packs without a tokenizer).
    if (all_tokens.items.len == 0) {
        const n_toks = @min(max_toks, win_len * 2);
        try all_tokens.ensureTotalCapacity(a, n_toks);
        var x: u64 = 0x51A7_F01D_CAFE_BEEF;
        for (0..n_toks) |_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            all_tokens.appendAssumeCapacity(@intCast(x % dcfg.vocab));
        }
    }

    const n_wins = (all_tokens.items.len + win_len - 1) / win_len;
    const bufs = try a.alloc([]u32, n_wins);
    var made: usize = 0;
    errdefer {
        for (bufs[0..made]) |b| a.free(b);
        a.free(bufs);
    }
    const slices = try a.alloc([]const u32, n_wins);
    errdefer a.free(slices);
    var off: usize = 0;
    var wi: usize = 0;
    while (off < all_tokens.items.len) : (wi += 1) {
        const take = @min(win_len, all_tokens.items.len - off);
        bufs[wi] = try a.dupe(u32, all_tokens.items[off .. off + take]);
        slices[wi] = bufs[wi];
        made = wi + 1;
        off += take;
    }
    return .{ .owned_bufs = bufs, .slices = slices, .total_tokens = all_tokens.items.len };
}

fn findAdapterLayer(ex: *const dsv_loop.Loaded, layer: u32) ?*const dsv_lora.Layer {
    if (ex.core) |*ad| for (ad.layers) |*al| if (al.index == layer) return al;
    if (ex.coda) |*ad| for (ad.layers) |*al| if (al.index == layer) return al;
    return null;
}

fn loraPairForMatrix(al: *const dsv_lora.Layer, matrix_idx: usize) ?dsv_lora.Pair {
    return switch (matrix_idx) {
        0 => al.q, // attn.wq_a
        1 => al.wide.kv, // attn.wkv
        2 => al.wide.q_b, // attn.wq_b
        3 => al.wide.o_a, // attn.wo_a
        4 => al.o, // attn.wo_b
        5 => al.wide.sh[0], // ffn.shared_experts.w1
        6 => al.wide.sh[1], // ffn.shared_experts.w3
        7 => al.wide.sh[2], // ffn.shared_experts.w2
        else => null,
    };
}

fn gramSlotForMatrix(matrix_idx: usize) GramSlot {
    return switch (matrix_idx) {
        0, 1 => .attn_in,
        2 => .q_lora,
        3 => .wo_a_in,
        4 => .wo_b_in,
        5, 6 => .ffn_in,
        7 => .shared_act,
        else => unreachable,
    };
}

fn addStqBank(
    builder: *pack.ShardBuilder,
    base: []const u8,
    d: dsv41.Dense,
    shape_lead: []const usize,
    in: usize,
    out: usize,
    rate: format.Rate,
) !void {
    var buf: [192]u8 = undefined;
    var shape: [5]usize = undefined;
    @memcpy(shape[0..shape_lead.len], shape_lead);
    const k = shape_lead.len;
    shape[k] = in / 16;
    shape[k + 1] = out / 16;
    shape[k + 2] = rate.n;
    try builder.add(try std.fmt.bufPrint(&buf, "{s}.trellis", .{base}), "U16", shape[0 .. k + 3], std.mem.sliceAsBytes(d.trellis));
    shape[k] = in;
    try builder.add(try std.fmt.bufPrint(&buf, "{s}.suh", .{base}), "F16", shape[0 .. k + 1], std.mem.sliceAsBytes(d.suh));
    shape[k] = out;
    try builder.add(try std.fmt.bufPrint(&buf, "{s}.svh", .{base}), "F16", shape[0 .. k + 1], std.mem.sliceAsBytes(d.svh));
}

/// Normalizes an accumulated `f64` Gram sum `H = X^T X` by `rows` before casting to `f32`,
/// returning `null` (identity fallback) when `rows == 0` or `rows < min_rows`, and rejecting
/// any non-finite entry with `error.FoldGramNonFinite`.
fn normalizeGramF64ToF32(a: std.mem.Allocator, acc: []const f64, rows: u64, min_rows: u64) !?[]f32 {
    if (rows == 0 or rows < min_rows) return null;
    const inv_rows: f64 = 1.0 / @as(f64, @floatFromInt(rows));
    const hf = try a.alloc(f32, acc.len);
    errdefer a.free(hf);
    for (hf, acc) |*dst_v, src_v| {
        const norm_v: f32 = @floatCast(src_v * inv_rows);
        if (!std.math.isFinite(norm_v)) return error.FoldGramNonFinite;
        dst_v.* = norm_v;
    }
    return hf;
}

/// Runs the full calibrated LDLQ fold pipeline and writes `<out_path>` (default `<loop_dir>/folded_trunk.safetensors`).
pub fn run(a: std.mem.Allocator, io: std.Io, raw_opts: Options, sink: ?Sink) !Summary {
    if (!encode.validPinPass(raw_opts.pin_pass)) return error.PinPassUnsupported;
    if (!encode.runnableRate(raw_opts.rate) or !encode.searchable(dsv41.trunk_dec, raw_opts.rate)) return error.FoldRateUnsupported;

    const pack_abs = try std.Io.Dir.cwd().realPathFileAlloc(io, raw_opts.pack_dir, a);
    defer a.free(pack_abs);
    var opts = raw_opts;
    opts.pack_dir = pack_abs;

    const loop_dir = if (opts.loop_dir) |d|
        try a.dupe(u8, d)
    else
        (try dsv_loop.resolveDir(a, io, opts.pack_dir, null)) orelse return error.LoopMissing;
    defer a.free(loop_dir);

    var mcfg = try host.model_parse.parseConfig(io, a, opts.pack_dir);
    defer mcfg.deinit(a);
    const dcfg = mcfg.dsv41 orelse return error.ArchitectureNotConvertible;
    const trunk_dec = dcfg.trunk_dec orelse return error.TrunkNotStq;
    const geom = dsv_lora.Geometry.of(&dcfg);

    var ex = try dsv_loop.load(a, io, loop_dir, geom);
    defer ex.deinit();
    if (ex.core) |*ad| if (ad.hasRouted()) return error.LoraRoutedUnsupported;
    if (ex.coda) |*ad| if (ad.hasRouted()) return error.LoraRoutedUnsupported;

    var adapted_layers: std.ArrayList(u32) = .empty;
    defer adapted_layers.deinit(a);
    if (ex.core) |ad| for (ad.layers) |al| try adapted_layers.append(a, al.index);
    if (ex.coda) |ad| for (ad.layers) |al| try adapted_layers.append(a, al.index);
    if (adapted_layers.items.len == 0) return error.NoAdaptedLayers;
    std.mem.sort(u32, adapted_layers.items, {}, std.sort.asc(u32));

    var layer_to_slot = try a.alloc(?usize, dcfg.layers);
    defer a.free(layer_to_slot);
    @memset(layer_to_slot, null);
    var grams = try a.alloc(LayerGrams, adapted_layers.items.len);
    var grams_made: usize = 0;
    defer {
        for (grams[0..grams_made]) |*g| g.deinit(a);
        a.free(grams);
    }
    for (adapted_layers.items, 0..) |li, idx| {
        layer_to_slot[li] = idx;
        grams[idx] = try LayerGrams.init(a, li, geom);
        grams_made = idx + 1;
    }

    var calib_wins = try buildCalibWindows(a, io, opts, &dcfg);
    defer calib_wins.deinit(a);

    const depth: usize = if (ex.meta.control) 1 else ex.meta.passes;
    say(sink, "step A: capturing looped-pass Grams (T={d}, {d} core + {d} coda layers, {d} window(s), {d} tokens)", .{
        depth,
        if (ex.core) |c| c.layers.len else 0,
        if (ex.coda) |c| c.layers.len else 0,
        calib_wins.slices.len,
        calib_wins.total_tokens,
    });

    // ── Step A: Run live-LoRA looped calibration forward with pass-aware Tap ──
    var total_adapted_rows: u64 = 0;
    {
        const cap_was = cooler_ops.eng.uncapped();
        defer cooler_ops.eng.capped(cap_was);
        defer cooler_ops.eng.trim();

        var run_cfg = try host.model_parse.parseConfig(io, a, opts.pack_dir);
        defer run_cfg.deinit(a);
        run_cfg.expert_streaming = true;
        run_cfg.stream_mtp_head = false;
        run_cfg.expert_cache_bytes = opts.expert_cache_bytes;
        run_cfg.expert_source_dir = try a.dupe(u8, opts.pack_dir);
        run_cfg.test_skip_warm = true;
        run_cfg.loop.spec = .{};
        host.cooler_side.forTest(&run_cfg, true);

        var weights = try host.model_weights.loadWeightsForConfig(io, a, opts.pack_dir, &run_cfg, false);
        defer weights.deinit();
        var xfm = try host.trunk.Trunk.init(io, a, run_cfg, &weights);
        defer xfm.deinit();
        const mdl: *dsv_model.Model = (if (comptime @hasField(@TypeOf(xfm.arch_state), "dsv41")) xfm.arch_state.dsv41.model else null) orelse return error.ArchitectureNotConvertible;
        // Disable CED splitting so all calibration tokens flow through core & coda layers.
        mdl.ced_split = null;
        const own = dsv_model.ownBegin(mdl);
        defer dsv_model.ownEnd(mdl, own);
        const lent = dsv_model.lendOwn(mdl);
        defer lent.end();

        // Attach live LoRA explicitly (never folded_trunk) so calibration observes true live-LoRA activations.
        // Trunk.init's LoadScope already reset `own_weights = false`; re-enable it for `bindLoopAdapter`'s
        // `owned_weights` wraps when running inside pure-Cooler `bento` (`enable_mlx = false`).
        {
            const prev_own_weights = cooler_ops.eng.own_weights;
            cooler_ops.eng.own_weights = true;
            defer cooler_ops.eng.own_weights = prev_own_weights;
            try dsv_model.attachLoop(mdl, &ex, depth);
        }

        const mctx = try metal_ctx.default();
        defer mctx.drainPool();
        var ftap: FoldTap = .{
            .a = a,
            .ctx = mctx,
            .model = mdl,
            .meta = ex.meta,
            .layer_to_slot = layer_to_slot,
            .grams = grams,
        };
        mdl.tap = ftap.tap();
        defer mdl.tap = null;

        for (calib_wins.slices, 0..) |win, wi| {
            dsv_model.resetState(mdl);
            const logits = try dsv_model.extend(mdl, win, .last);
            defer cooler_ops.free(logits);
            try cooler_ops.eval(logits);
            if ((wi + 1) % 8 == 0 or wi + 1 == calib_wins.slices.len) {
                say(sink, "  calib window {d}/{d} done ({d} adapted rows)", .{ wi + 1, calib_wins.slices.len, ftap.total_adapted_rows });
            }
        }
        dsv_model.resetState(mdl);
        total_adapted_rows = ftap.total_adapted_rows;
    }

    // ── Step B: Merge W_base + scale * (A @ B) and quantize via calibrated LDLQ ──
    say(sink, "step B: merging + LDLQ quantizing {d} layers x 8 matrices (spec1-w15, rate.n={d}, base={s})", .{
        adapted_layers.items.len,
        opts.rate.n,
        if (opts.base_model_dir != null) "unquantized source" else "pack STQ dequant",
    });

    var base_src: ?source.SafetensorsSource = null;
    defer if (base_src) |*s| s.deinit();
    if (opts.base_model_dir) |bdir| {
        var bd = try std.Io.Dir.cwd().openDir(io, bdir, .{ .iterate = true });
        defer bd.close(io);
        base_src = try source.SafetensorsSource.open(a, io, bd);
    }

    var pack_reader: ?PackTrunkReader = null;
    defer if (pack_reader) |*pr| pr.deinit();
    if (base_src == null) {
        pack_reader = try PackTrunkReader.init(a, io, opts.pack_dir, trunk_dec);
    }

    const cpu_pool = try pool_mod.Pool.init(a, @max(1, @min(pool_mod.cpuCount(), 16) - 1));
    defer cpu_pool.deinit();
    var stages: stages_mod.Stages = .{};
    var builder = pack.ShardBuilder.init(a);
    defer builder.deinit();

    const shapes = [8][2]usize{
        .{ geom.dim, geom.q_lora }, // 0: attn.wq_a
        .{ geom.dim, geom.kv_out }, // 1: attn.wkv
        .{ geom.q_lora, geom.q_out }, // 2: attn.wq_b
        .{ geom.gin, geom.o_lora }, // 3: attn.wo_a (grouped by geom.o_groups)
        .{ geom.o_in, geom.dim }, // 4: attn.wo_b
        .{ geom.dim, geom.inter }, // 5: ffn.shared_experts.w1
        .{ geom.dim, geom.inter }, // 6: ffn.shared_experts.w3
        .{ geom.inter, geom.dim }, // 7: ffn.shared_experts.w2
    };

    var identity_grams: usize = 0;
    var matrices_quantized: usize = 0;

    for (adapted_layers.items, 0..) |li, slot_idx| {
        const al = findAdapterLayer(&ex, li) orelse return error.LoopAdapterLayers;
        const scale = ex.meta.lora_scale;

        for (dsv_loop.folded_matrix_tails, shapes, 0..) |tail, sh, mi| {
            var out_base_buf: [128]u8 = undefined;
            const out_base = try std.fmt.bufPrint(&out_base_buf, "model.layers.{d}.{s}", .{ li, tail });
            const gs = gramSlotForMatrix(mi);
            const g_rows = grams[slot_idx].rows[@backingInt(gs)];
            const g_acc = grams[slot_idx].acc[@backingInt(gs)];

            const h_f32 = try normalizeGramF64ToF32(a, g_acc, g_rows, opts.min_rows);
            defer if (h_f32) |hf| a.free(hf);
            if (h_f32 == null) identity_grams += 1;

            if (mi == 3) {
                // Grouped attn.wo_a: [o_groups, gin, o_lora]
                const groups = geom.o_groups;
                const gin = sh[0];
                const ol = sh[1];
                const tiles = (gin / 16) * (ol / 16) * opts.rate.n;
                const tr_all = try a.alloc(u16, groups * tiles);
                defer a.free(tr_all);
                const suh_all = try a.alloc(u16, groups * gin);
                defer a.free(suh_all);
                const svh_all = try a.alloc(u16, groups * ol);
                defer a.free(svh_all);
                const part = try a.alloc(f32, gin * ol);
                defer a.free(part);

                var src_woa_all: ?[]f32 = null;
                defer if (src_woa_all) |sw| a.free(sw);
                if (base_src) |*bs| {
                    const sw = try a.alloc(f32, gin * groups * ol);
                    errdefer a.free(sw);
                    var sb: [128]u8 = undefined;
                    const src_base = blk: {
                        const k1 = try std.fmt.bufPrint(&sb, "layers.{d}.attn.wo_a.weight", .{li});
                        if (bs.tensors.contains(k1)) break :blk k1[0 .. k1.len - ".weight".len];
                        const k2 = try std.fmt.bufPrint(&sb, "model.layers.{d}.attn.wo_a.weight", .{li});
                        if (bs.tensors.contains(k2)) break :blk k2[0 .. k2.len - ".weight".len];
                        return error.BaseTrunkTensorMissing;
                    };
                    try bs.readLinearPublic(a, src_base, groups * ol, gin, sw);
                    src_woa_all = sw;
                }

                const pair_opt = loraPairForMatrix(al, mi);
                for (0..groups) |g| {
                    if (src_woa_all) |sw| {
                        const total_out = groups * ol;
                        for (0..gin) |r| @memcpy(part[r * ol ..][0..ol], sw[r * total_out + g * ol ..][0..ol]);
                    } else {
                        try pack_reader.?.decodeWoAGroup(li, g, groups, gin, ol, part);
                    }
                    if (pair_opt) |p| if (!p.b.zero) {
                        const rank = p.a.cols;
                        const a_g = p.a.data[g * gin * rank ..][0 .. gin * rank];
                        const b_g = p.b.data[g * rank * ol ..][0 .. rank * ol];
                        addLoraDelta(part, a_g, b_g, gin, rank, ol, scale);
                    };
                    var nb: [160]u8 = undefined;
                    const sign_name = try std.fmt.bufPrint(&nb, "{s}@{d}", .{ out_base, g });
                    const h_g: ?[]const f32 = if (h_f32) |hf| hf[g * gin * gin ..][0 .. gin * gin] else null;
                    var d = try dsv41.quantizeDense(a, cpu_pool, part, h_g, gin, ol, opts.rate, opts.pin_pass, sign_name, &stages);
                    defer d.deinit(a);
                    @memcpy(tr_all[g * tiles ..][0..tiles], d.trellis);
                    @memcpy(suh_all[g * gin ..][0..gin], d.suh);
                    @memcpy(svh_all[g * ol ..][0..ol], d.svh);
                }
                try addStqBank(&builder, out_base, .{ .trellis = tr_all, .suh = suh_all, .svh = svh_all }, &.{groups}, gin, ol, opts.rate);
            } else {
                const in_d = sh[0];
                const out_d = sh[1];
                const w = try a.alloc(f32, in_d * out_d);
                defer a.free(w);
                if (base_src) |*bs| {
                    var sb: [128]u8 = undefined;
                    const src_base = blk: {
                        const k1 = try std.fmt.bufPrint(&sb, "layers.{d}.{s}.weight", .{ li, tail });
                        if (bs.tensors.contains(k1)) break :blk k1[0 .. k1.len - ".weight".len];
                        const k2 = try std.fmt.bufPrint(&sb, "model.layers.{d}.{s}.weight", .{ li, tail });
                        if (bs.tensors.contains(k2)) break :blk k2[0 .. k2.len - ".weight".len];
                        return error.BaseTrunkTensorMissing;
                    };
                    try bs.readLinearPublic(a, src_base, out_d, in_d, w);
                } else {
                    try pack_reader.?.decodeLinear(li, tail, in_d, out_d, w);
                }
                if (loraPairForMatrix(al, mi)) |p| if (!p.b.zero) {
                    addLoraDelta(w, p.a.data, p.b.data, in_d, p.a.cols, out_d, scale);
                };
                var d = try dsv41.quantizeDense(a, cpu_pool, w, h_f32, in_d, out_d, opts.rate, opts.pin_pass, out_base, &stages);
                defer d.deinit(a);
                try addStqBank(&builder, out_base, d, &.{}, in_d, out_d, opts.rate);
            }
            matrices_quantized += 1;
        }
        say(sink, "  folded layer {d} ({d}/{d})", .{ li, slot_idx + 1, adapted_layers.items.len });
    }

    // ── Step C: Atomic Write with Self-Verifying __metadata__ ──
    const base_sha = try dsv_loop.computeBaseTrunkSha256(a, io, opts.pack_dir, adapted_layers.items);
    const base_sha_hex = std.fmt.bytesToHex(base_sha, .lower);
    const core_sha_hex: [64]u8 = if (ex.core) |c| std.fmt.bytesToHex(c.sha256, .lower) else @splat(0);
    const coda_sha_hex: [64]u8 = if (ex.coda) |c| std.fmt.bytesToHex(c.sha256, .lower) else @splat(0);

    var rate_buf: [16]u8 = undefined;
    var scale_buf: [32]u8 = undefined;
    var cs_buf: [16]u8 = undefined;
    var ce_buf: [16]u8 = undefined;
    var cl_buf: [16]u8 = undefined;
    var cr_buf: [32]u8 = undefined;

    const coda_count: u32 = if (ex.coda) |c| @intCast(c.layers.len) else 0;
    const out_bytes = builder.size();

    const out_full = if (opts.out_path) |p|
        try a.dupe(u8, p)
    else
        try std.fs.path.join(a, &.{ loop_dir, dsv_loop.folded_filename });
    defer a.free(out_full);

    const out_dir_path = std.fs.path.dirname(out_full) orelse ".";
    const out_file_name = std.fs.path.basename(out_full);
    try host.io_util.makeDirPath(io, out_dir_path);
    var out_dir = try std.Io.Dir.cwd().openDir(io, out_dir_path, .{});
    defer out_dir.close(io);

    try builder.flush(io, out_dir, out_file_name, &.{
        .{ "format", dsv_loop.folded_format },
        .{ "adapter_core_sha256", if (ex.core != null) &core_sha_hex else "" },
        .{ "adapter_coda_sha256", if (ex.coda != null) &coda_sha_hex else "" },
        .{ "base_trunk_sha256", &base_sha_hex },
        .{ "codec", dsv_loop.folded_codec },
        .{ "rate_n", try std.fmt.bufPrint(&rate_buf, "{d}", .{opts.rate.n}) },
        .{ "quantizer", dsv_loop.folded_quantizer },
        .{ "lora_scale", try std.fmt.bufPrint(&scale_buf, "{d}", .{ex.meta.lora_scale}) },
        .{ "core_start", try std.fmt.bufPrint(&cs_buf, "{d}", .{ex.meta.core_start}) },
        .{ "core_end", try std.fmt.bufPrint(&ce_buf, "{d}", .{ex.meta.core_end}) },
        .{ "coda_layers", try std.fmt.bufPrint(&cl_buf, "{d}", .{coda_count}) },
        .{ "calib_rows", try std.fmt.bufPrint(&cr_buf, "{d}", .{total_adapted_rows}) },
        .{ "encoder", opts.version },
    });

    say(sink, "wrote {s} ({d:.1} MB, {d} matrices, {d} adapted calib rows)", .{
        out_full,
        @as(f64, @floatFromInt(out_bytes)) / (1024.0 * 1024.0),
        matrices_quantized,
        total_adapted_rows,
    });

    return .{
        .core_layers = if (ex.core) |c| c.layers.len else 0,
        .coda_layers = coda_count,
        .matrices_quantized = matrices_quantized,
        .calib_windows = calib_wins.slices.len,
        .calib_tokens = calib_wins.total_tokens,
        .calib_rows = total_adapted_rows,
        .identity_grams = identity_grams,
        .used_base_model = opts.base_model_dir != null,
        .rate_n = opts.rate.n,
        .out_bytes = out_bytes,
    };
}

// ── unit tests ───────────────────────────────────────────────────────────

const testing = std.testing;

test "loop fold: addLoraDelta matches exact (x @ W_base) + scale * ((x @ A) @ B)" {
    const in: usize = 5;
    const rank: usize = 3;
    const out: usize = 4;
    const scale: f32 = 2.5;

    const w_base = [_]f32{
        0.1,  -0.2, 0.3,  -0.4,
        0.5,  -0.6, 0.7,  -0.8,
        0.2,  0.4,  -0.1, 0.9,
        -0.3, 0.8,  -0.5, 0.2,
        0.6,  -0.7, 0.1,  -0.2,
    };
    const a_mat = [_]f32{
        0.1,  -0.3, 0.2,
        0.4,  0.1,  -0.5,
        -0.2, 0.6,  0.3,
        0.5,  -0.1, 0.4,
        -0.3, 0.2,  -0.6,
    };
    const b_mat = [_]f32{
        0.3,  -0.1, 0.5,  0.2,
        -0.4, 0.7,  -0.2, 0.1,
        0.2,  0.3,  -0.6, 0.8,
    };
    const x = [_]f32{ 1.1, -0.7, 0.4, 1.5, -0.9 };

    var w_merged = w_base;
    addLoraDelta(&w_merged, &a_mat, &b_mat, in, rank, out, scale);

    // Reference: y_ref = x @ W_base + scale * ((x @ A) @ B)
    var mid: [rank]f64 = @splat(0);
    for (0..rank) |k| for (0..in) |i| {
        mid[k] += @as(f64, x[i]) * @as(f64, a_mat[i * rank + k]);
    };
    var y_ref: [out]f64 = @splat(0);
    for (0..out) |j| {
        var base: f64 = 0;
        for (0..in) |i| base += @as(f64, x[i]) * @as(f64, w_base[i * out + j]);
        var delta: f64 = 0;
        for (0..rank) |k| delta += mid[k] * @as(f64, b_mat[k * out + j]);
        y_ref[j] = base + @as(f64, scale) * delta;
    }

    // Folded: y_got = x @ W_merged
    for (0..out) |j| {
        var got: f64 = 0;
        for (0..in) |i| got += @as(f64, x[i]) * @as(f64, w_merged[i * out + j]);
        try testing.expectApproxEqAbs(@as(f32, @floatCast(y_ref[j])), @as(f32, @floatCast(got)), 1e-6);
    }
}

test "loop fold: normalizeGramF64ToF32 enforces min_rows, normalizes by rows, and rejects non-finite Grams" {
    const a = testing.allocator;
    const raw = [_]f64{ 128.0, -64.0, 256.0, 512.0 };

    // Below min_rows -> identity fallback (null).
    try testing.expect((try normalizeGramF64ToF32(a, &raw, 32, 64)) == null);
    try testing.expect((try normalizeGramF64ToF32(a, &raw, 0, 0)) == null);

    // At or above min_rows -> divides by rows before casting to f32.
    const norm = (try normalizeGramF64ToF32(a, &raw, 64, 64)) orelse return error.TestUnexpectedResult;
    defer a.free(norm);
    try testing.expectEqualSlices(f32, &.{ 2.0, -1.0, 4.0, 8.0 }, norm);

    // Non-finite entry -> FoldGramNonFinite.
    const bad_nan = [_]f64{ 1.0, std.math.nan(f64), 2.0, 3.0 };
    try expectError(error.FoldGramNonFinite, normalizeGramF64ToF32(a, &bad_nan, 64, 64));
    const bad_inf = [_]f64{ 1.0, std.math.inf(f64), 2.0, 3.0 };
    try expectError(error.FoldGramNonFinite, normalizeGramF64ToF32(a, &bad_inf, 64, 64));
}

test "loop_fold: the eight-lane LoRA delta equals the per-column loop bit for bit" {
    const t = std.testing;
    var prng = std.Random.DefaultPrng.init(101);
    const r = prng.random();
    const cases = [_][3]usize{
        .{ 0, 0, 0 },   .{ 1, 1, 1 },   .{ 2, 3, 7 },   .{ 3, 7, 8 },   .{ 7, 8, 15 },
        .{ 8, 15, 16 }, .{ 15, 16, 17 }, .{ 16, 17, 31 }, .{ 17, 31, 32 }, .{ 31, 32, 33 },
        .{ 33, 63, 64 }, .{ 64, 127, 128 }, .{ 128, 129, 255 }, .{ 256, 384, 512 },
    };
    for (cases) |c| {
        const in = c[0];
        const rank = c[1];
        const out = c[2];
        const want = try t.allocator.alloc(f32, in * out);
        defer t.allocator.free(want);
        const got = try t.allocator.alloc(f32, in * out);
        defer t.allocator.free(got);
        const am = try t.allocator.alloc(f32, in * rank);
        defer t.allocator.free(am);
        const bm = try t.allocator.alloc(f32, rank * out);
        defer t.allocator.free(bm);
        for (want) |*v| v.* = r.floatNorm(f32);
        @memcpy(got, want);
        for (am) |*v| v.* = r.floatNorm(f32);
        for (bm) |*v| v.* = r.floatNorm(f32);
        addLoraDeltaScalar(want, am, bm, in, rank, out, 0.37);
        addLoraDelta(got, am, bm, in, rank, out, 0.37);
        for (want, got) |x, y| try t.expectEqual(@as(u32, @bitCast(x)), @as(u32, @bitCast(y)));
    }
}

test "loop_fold: the eight-lane LoRA delta keeps NaN, Inf, subnormals and signed zeros" {
    const t = std.testing;
    const in = 17;
    const rank = 9;
    const out = 33;
    const want = try t.allocator.alloc(f32, in * out);
    defer t.allocator.free(want);
    const got = try t.allocator.alloc(f32, in * out);
    defer t.allocator.free(got);
    const am = try t.allocator.alloc(f32, in * rank);
    defer t.allocator.free(am);
    const bm = try t.allocator.alloc(f32, rank * out);
    defer t.allocator.free(bm);
    const specials = [_]f32{
        0.0,               -0.0,              std.math.floatMin(f32), std.math.floatTrueMin(f32),
        1e-38,             -1e-38,            std.math.floatMax(f32), -std.math.floatMax(f32),
        std.math.inf(f32), -std.math.inf(f32), std.math.nan(f32),     1.0,
        -1.0,              0.5,               -0.5,                   3.0,
    };
    for (want, 0..) |*v, i| v.* = specials[i % specials.len];
    @memcpy(got, want);
    for (am, 0..) |*v, i| v.* = specials[(i + 4) % specials.len];
    for (bm, 0..) |*v, i| v.* = specials[(i + 11) % specials.len];
    addLoraDeltaScalar(want, am, bm, in, rank, out, 0.37);
    addLoraDelta(got, am, bm, in, rank, out, 0.37);
    for (want, got) |x, y| {
        if (std.math.isNan(x) and std.math.isNan(y)) continue;
        try t.expectEqual(@as(u32, @bitCast(x)), @as(u32, @bitCast(y)));
    }
}

/// Elementwise `dst[i] += @as(f64, src[i])`, 8 lanes per vector (exact f32->f64 widen, bit-identical to scalar).
fn addF32IntoF64(dst: []f64, src: []const f32) void {
    std.debug.assert(dst.len == src.len);
    var i: usize = 0;
    while (i + lanes <= dst.len) : (i += lanes) {
        const s: Lanes = @floatCast(@as(@Vector(lanes, f32), src[i..][0..lanes].*));
        dst[i..][0..lanes].* = @as(Lanes, dst[i..][0..lanes].*) + s;
    }
    while (i < dst.len) : (i += 1) dst[i] += @as(f64, src[i]);
}

/// The per-column scalar form `addLoraDelta` replaced, kept here as the reference.
fn addLoraDeltaScalar(w: []f32, a_mat: []const f32, b_mat: []const f32, in: usize, rank: usize, out: usize, scale: f32) void {
    const sc: f64 = scale;
    for (0..in) |i| {
        const a_row = a_mat[i * rank ..][0..rank];
        const w_row = w[i * out ..][0..out];
        for (0..out) |j| {
            var acc: f64 = 0;
            for (0..rank) |k| acc += @as(f64, a_row[k]) * @as(f64, b_mat[k * out + j]);
            w_row[j] = @floatCast(@as(f64, w_row[j]) + sc * acc);
        }
    }
}

test "loop_fold: addF32IntoF64 matches scalar bit for bit across edge lengths and specials" {
    const t = std.testing;
    const alloc = t.allocator;
    var prng = std.Random.DefaultPrng.init(0x100b_f640);
    const rnd = prng.random();
    const specials = [_]f32{ 0.0, -0.0, 1.0, -1.0, std.math.floatMin(f32), std.math.floatMax(f32), std.math.inf(f32), -std.math.inf(f32) };
    for ([_]usize{ 0, 1, 3, 7, 8, 9, 15, 16, 17, 65 }) |n| {
        const want = try alloc.alloc(f64, n);
        defer alloc.free(want);
        const got = try alloc.alloc(f64, n);
        defer alloc.free(got);
        const src = try alloc.alloc(f32, n);
        defer alloc.free(src);
        for (0..n) |i| {
            want[i] = if (i < specials.len) @as(f64, specials[i]) else rnd.floatNorm(f64) * 5.0;
            got[i] = want[i];
            src[i] = if (i < specials.len) specials[(i + 3) % specials.len] else rnd.floatNorm(f32) * 2.0;
        }
        for (want, src) |*w, s| w.* += @as(f64, s);
        addF32IntoF64(got, src);
        for (want, got) |x, y| {
            if (std.math.isNan(x) and std.math.isNan(y)) continue;
            try t.expectEqual(@as(u64, @bitCast(x)), @as(u64, @bitCast(y)));
        }
    }
}
