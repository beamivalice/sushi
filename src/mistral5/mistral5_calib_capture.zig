//! Resident calibration. Binary streams share the token offset committed in calib_meta.json.
const std = @import("std");
const expectError = @import("../test_expect.zig").expectError;
const Allocator = std.mem.Allocator;
const Io = std.Io;

const Shape = struct {
    num_layers: usize,
    num_experts: usize,
    top_k: usize,
    latent: usize,
    dim: usize,
    mtp: bool,
    head: bool,

    fn banks(self: Shape) usize {
        return self.num_layers + @as(usize, @intFromBool(self.mtp));
    }
};

const Meta = struct {
    shape: Shape,
    model: []const u8,
    key: []const u8,
    tokens: usize,
    windows: usize,
    fisher: []const f64,
};

const Binary = struct {
    file: Io.File,
    offset: usize,
    stride: usize,

    fn append(self: *Binary, io: Io, values: anytype) !void {
        const bytes = std.mem.sliceAsBytes(values);
        try self.file.writePositionalAll(io, bytes, self.offset);
        self.offset += bytes.len;
    }
};

const Capture = struct {
    a: Allocator,
    io: Io,
    dir: Io.Dir,
    shape: Shape,
    model: []const u8,
    key: []const u8,
    tokens: usize = 0,
    windows: usize = 0,
    fisher: []f64,
    files: std.ArrayList(Binary) = .empty,

    fn open(a: Allocator, io: Io, dir: Io.Dir, shape: Shape, model: []const u8, key: []const u8) !Capture {
        var s: Capture = .{ .a = a, .io = io, .dir = dir, .shape = shape, .model = model, .key = key, .fisher = try a.alloc(f64, shape.banks() * shape.num_experts) };
        errdefer s.close();
        @memset(s.fisher, 0);
        const raw = dir.readFileAlloc(io, "calib_meta.json", a, .limited(16 << 20)) catch |err| switch (err) {
            error.FileNotFound => null,
            else => return err,
        };
        if (raw) |data| {
            defer a.free(data);
            const parsed = try std.json.parseFromSlice(Meta, a, data, .{});
            defer parsed.deinit();
            const m = parsed.value;
            if (!std.meta.eql(m.shape, shape) or !std.mem.eql(u8, m.model, model) or !std.mem.eql(u8, m.key, key) or m.fisher.len != s.fisher.len) return error.CaptureMismatch;
            @memcpy(s.fisher, m.fisher);
            s.tokens = m.tokens;
            s.windows = m.windows;
        } else {
            var entries = dir.iterate();
            while (try entries.next(io)) |entry| {
                if (!std.mem.eql(u8, entry.name, ".capture.tmp")) return error.CaptureMismatch;
            }
            try s.commit(0, 0);
        }
        for (0..shape.banks()) |i| {
            const mtp = i == shape.num_layers;
            var buf: [64]u8 = undefined;
            try s.add(if (mtp) "mtp-in-00.bf16" else try std.fmt.bufPrint(&buf, "mlp-in-{d:0>2}.bf16", .{i}), shape.latent * 2);
            try s.add(if (mtp) "mtp-routes-00.u32" else try std.fmt.bufPrint(&buf, "routes-{d:0>2}.u32", .{i}), shape.top_k * 4);
            try s.add(if (mtp) "mtp-weights-00.f32" else try std.fmt.bufPrint(&buf, "weights-{d:0>2}.f32", .{i}), shape.top_k * 4);
        }
        if (shape.head) try s.add("head-in.bf16", shape.dim * 2);
        return s;
    }

    fn add(s: *Capture, name: []const u8, stride: usize) !void {
        const offset = try std.math.mul(usize, s.tokens, stride);
        const f = try s.dir.createFile(s.io, name, .{ .truncate = false });
        errdefer f.close(s.io);
        if (try f.length(s.io) < offset) return error.ShortCapture;
        try f.setLength(s.io, offset);
        try s.files.append(s.a, .{ .file = f, .offset = offset, .stride = stride });
    }

    fn close(s: *Capture) void {
        for (s.files.items) |b| b.file.close(s.io);
        s.files.deinit(s.a);
        s.a.free(s.fisher);
    }

    fn rows(s: *Capture, layer: usize, input: []const u16, ids: []const u32, weights: []const f32, energies: []const f32) !void {
        const d = s.shape;
        if (layer >= d.banks() or ids.len != weights.len or ids.len != energies.len or ids.len * d.latent != input.len * d.top_k) return error.TensorShape;
        for (ids, weights, energies) |id, w, energy| {
            if (id >= d.num_experts or energy < 0) return error.InvalidExpert;
            const f = &s.fisher[layer * d.num_experts + id];
            f.* += @as(f64, w) * w * energy;
            if (!std.math.isFinite(f.*)) return error.NonFiniteFisher;
        }
        const files = s.files.items[3 * layer ..][0..3];
        try files[0].append(s.io, input);
        try files[1].append(s.io, ids);
        try files[2].append(s.io, weights);
    }

    fn headRows(s: *Capture, head: []const u16) !void {
        if (s.shape.head) try s.files.items[s.files.items.len - 1].append(s.io, head);
    }

    fn publish(s: *Capture, name: []const u8, data: []const u8) !void {
        const tmp = try s.dir.createFile(s.io, ".capture.tmp", .{});
        defer tmp.close(s.io);
        try tmp.writePositionalAll(s.io, data, 0);
        try tmp.sync(s.io);
        try s.dir.rename(".capture.tmp", s.dir, name, s.io);
    }

    fn commit(s: *Capture, windows: usize, tokens: usize) !void {
        for (s.files.items) |b| {
            if (b.offset != tokens * b.stride) return error.ShortCapture;
            try b.file.sync(s.io);
        }
        const data = try std.json.Stringify.valueAlloc(s.a, Meta{ .shape = s.shape, .model = s.model, .key = s.key, .tokens = tokens, .windows = windows, .fisher = s.fisher }, .{});
        defer s.a.free(data);
        try s.publish("calib_meta.json", data);
        s.windows = windows;
        s.tokens = tokens;
    }

    fn finish(s: *Capture, inputs: []const []const u32) !void {
        try writeTokens(s.a, s.io, s.dir, inputs);
        var buf: Io.Writer.Allocating = .init(s.a);
        defer buf.deinit();
        const w = &buf.writer;
        const d = s.shape;
        try w.print("{{\"num_layers\":{d},\"num_experts\":{d},\"top_k\":{d},\"latent\":{d},\"tokens\":{d},\"layers\":{{", .{ d.num_layers, d.num_experts, d.top_k, d.latent, s.tokens });
        for (0..d.num_layers) |i| {
            if (i != 0) try w.writeByte(',');
            try w.print("\"{d}\":", .{i});
            try std.json.Stringify.value(s.fisher[i * d.num_experts ..][0..d.num_experts], .{}, w);
        }
        try w.writeByte('}');
        if (d.mtp) {
            try w.writeAll(",\"mtp_0\":");
            try std.json.Stringify.value(s.fisher[d.num_layers * d.num_experts ..], .{}, w);
        }
        try w.writeAll("}\n");
        try s.publish("fisher-experts.json", buf.written());
    }
};

const api = @import("../tensor/api.zig");
const Arr = api.Arr;
const runtime = @import("mistral5_model.zig");
const moe = @import("mistral5_moe.zig");
const fwd = @import("mistral5_forward.zig");
const mlp = @import("mistral5_mlp.zig");
const nax = @import("mistral5_mxfp4_nax.zig");
const W = @import("mistral5_weights.zig");
const Ops = @import("../tensor_ops.zig").Ops;

// The serving NAX entry point returns the mixed vector. Stop its registered
// projection kernels one dispatch earlier to keep the unweighted W2 rows.
fn naxPairs(latent: Arr, ids: Arr, bank: W.Bank, clamp: f32) !Arr {
    const b = bank.dense;
    const dims = api.getShape(latent);
    const id_shape = api.getShape(ids);
    const experts = api.getShape(b.w1)[0];
    const count = id_shape[0] * id_shape[1];
    const capacity = @min(count, @divTrunc(count + 63, 64) + experts - 1);
    var sort: api.KernelConfig = .{ .grid = .{ 512, 1, 1 }, .group = .{ 512, 1, 1 } };
    try sort.addTemplate("EXPERTS", .{ .int = experts });
    try sort.addOutput(id_shape, .uint32);
    try sort.addOutput(&.{ capacity, 3 }, .uint32);
    const routes = try api.launch2(try mlp.kernel(nax.specs[1]), &.{ids}, &sort);
    defer for (routes) |v| api.free(v);
    const size = dims[0] * dims[1];
    var quant: api.KernelConfig = .{ .grid = .{ size, 1, 1 }, .group = .{ @min(size, 256), 1, 1 } };
    try quant.addOutput(dims, .int8);
    try quant.addOutput(&.{ dims[0], @divExact(dims[1], 32) }, .float32);
    const x = try api.launch2(try mlp.kernel(nax.specs[0]), &.{latent}, &quant);
    defer for (x) |v| api.free(v);
    var hidden: [3]Arr = @splat(api.none);
    defer for (hidden) |v| api.free(v);
    inline for (.{ true, false }) |up| {
        const w = if (up) b.w1 else b.w2;
        const n = api.getShape(w)[1];
        var cfg: api.KernelConfig = .{ .grid = .{ n * 4, capacity, 1 }, .group = .{ 256, 1, 1 } };
        try cfg.addTemplate("TOPK", .{ .int = id_shape[1] });
        try cfg.addTemplate("FUSE_ACT", .{ .boolean = up });
        try cfg.addTemplate("CLAMP", .{ .int = @bitCast(clamp) });
        try cfg.addOutput(if (up) &.{ count, n } else &.{1}, .int8);
        try cfg.addOutput(if (up) &.{ count, @divExact(n, 32) } else &.{1}, .float32);
        try cfg.addOutput(if (up) &.{1} else &.{ count, n }, .float32);
        const v = try api.launch3(try mlp.kernel(nax.specs[2]), &.{ if (up) x[0] else hidden[0], if (up) x[1] else hidden[1], w, if (up) b.w1_scale else b.w2_scale, routes[0], routes[1] }, &cfg);
        if (up) hidden = v else {
            api.free(v[0]);
            api.free(v[1]);
            return v[2];
        }
    }
}

fn pairsFor(latent: Arr, routes: [2]Arr, bank: W.Bank, opts: moe.RouteOpts) !Arr {
    switch (bank) {
        .streamed => return error.CaptureNeedsResidentExperts,
        .pair1 => |b| return @import("mistral5_pair1_moe.zig").forwardPairs(latent, routes[0], b, @intCast(opts.top_k)),
        .ragged => |b| return @import("mistral5_lossless_kernels.zig").forwardRaggedPairs(latent, routes[0], routes[1], b, opts.clamp_scale),
        .dense => |b| {
            const dims = api.getShape(latent);
            if (nax.isAvailable(@intCast(dims[0])) and @rem(dims[1], 64) == 0 and @rem(api.getShape(b.w1)[1], 64) == 0)
                return naxPairs(latent, routes[0], bank, opts.clamp_scale);
            const x = try api.astype(latent, .float32);
            defer api.free(x);
            const e = api.getShape(b.w1)[0];
            const k: c_int = @intCast(opts.top_k);
            const h = try moe.project(x, b.w1, b.w1_scale, routes[0], e, k, opts.clamp_scale, true);
            defer api.free(h);
            return moe.project(h, b.w2, b.w2_scale, routes[0], e, k, opts.clamp_scale, false);
        },
    }
}

// Retain just the compact outputs until the whole chunk is encoded, avoiding
// a CPU/GPU rendezvous at every layer.
const CalibSink = struct {
    taps: [@import("mistral5_config.zig").max_blocks + 1][4]Arr = undefined,
    count: usize = 0,

    fn deinit(s: *CalibSink) void {
        for (s.taps[0..s.count]) |tap| for (tap) |v| api.free(v);
    }

    pub fn routed(s: *CalibSink, latent: Arr, logits: Arr, w: W.LatentMoeW, eps: f32, opts: moe.RouteOpts, rotate: bool) !Arr {
        const routes = try moe.router(logits, w.router_biases, opts);
        errdefer for (routes) |v| api.free(v);
        const pairs = try pairsFor(latent, routes, w.bank, opts);
        defer api.free(pairs);
        const sq = try api.binary(.multiply, pairs, pairs);
        defer api.free(sq);
        const energy = try api.sumAxis(sq, 1, false);
        errdefer api.free(energy);
        const y = try moe.mixNormRotated(pairs, routes[1], w.routed_expert_norm, eps, api.getShape(latent)[1], @intCast(opts.top_k), rotate);
        errdefer api.free(y);
        s.taps[s.count] = .{ try api.retain(latent), routes[0], routes[1], energy };
        s.count += 1;
        return y;
    }

    fn flush(s: *CalibSink, dst: *Capture, head: Arr) !void {
        if (s.count != dst.shape.banks() or api.dtype(head) != .bfloat16) return error.TensorShape;
        try api.eval(head);
        for (s.taps[0..s.count], 0..) |tap, l| {
            if (api.dtype(tap[0]) != .bfloat16) return error.TensorShape;
            try dst.rows(l, try api.data(u16, tap[0]), try api.data(u32, tap[1]), try api.data(f32, tap[2]), try api.data(f32, tap[3]));
        }
        if (dst.shape.head) try dst.headRows(try api.data(u16, head));
    }
};

fn mtpRows(m: *runtime.Model, sink: *CalibSink, hidden: Arr, next: []const u32, pos: usize) !void {
    const w = &m.weights.mtp.?;
    const c = &m.config;
    const eps = c.norm_eps;
    var o: Ops = .{ .s = m.s };
    defer o.deinit();
    const e = try o.own(try m.embed(next));
    const joined = try o.concat(&.{ try o.rms(e, w.norm_e, eps), try o.rms(hidden, w.norm_h, eps) }, 1);
    const x = try fwd.linear(&o, joined, w.linear);
    const attn = try fwd.attention(&o, &m.own, c.num_dsa_blocks, pos, try o.rms(x, w.attention_norm, eps), w.attention, c.mtp.?.dsa);
    const routed = if (w.moe.shortcut_moe_pre_norm) |pre| try o.rms(x, pre, eps) else try o.rms(try o.binary(.add, x, attn), w.ffn_norm, eps);
    const logits = try o.own(try moe.gateLogits(routed, w.moe.gate.weight));
    const latent = try fwd.linear(&o, routed, w.moe.routed_expert_down_proj);
    api.free(try sink.routed(latent, logits, w.moe, eps, .{ .bias_on_score = c.moe.bias_on_score, .routed_scale = c.moe.routed_scale, .top_k = c.moe.top_k, .clamp_scale = c.clamp_scale }, false));
}

fn window(m: *runtime.Model, dst: *Capture, ids: []const u32, chunk: usize) !void {
    const scope = api.enter(m.s);
    defer scope.end();
    const req = &m.own;
    req.reset();
    try req.reserve(ids.len);
    var start: usize = 0;
    while (start < ids.len) : (start += chunk) {
        const end = @min(start + chunk, ids.len);
        const emb = try m.embed(ids[start..end]);
        defer api.free(emb);
        var sink: CalibSink = .{};
        defer sink.deinit();
        const h = try fwd.forwardCapture(m, req, emb, &sink);
        defer api.free(h);
        if (m.mtp_enabled) {
            // Head row i reads target hidden i and token i+1. Only the last
            // position lacks a teacher token, so take the target's greedy pick.
            if (end < ids.len) {
                try mtpRows(m, &sink, h, ids[start + 1 .. end + 1], start);
            } else {
                const last = try runtime.rows(h, end - start - 1, end - start);
                defer api.free(last);
                const logits = try m.lmHead(last);
                defer api.free(logits);
                const next = try dst.a.alloc(u32, end - start);
                defer dst.a.free(next);
                @memcpy(next[0 .. next.len - 1], ids[start + 1 ..]);
                next[next.len - 1] = util.greedy(try api.data(f32, logits));
                try mtpRows(m, &sink, h, next, start);
            }
        }
        try sink.flush(dst, h);
        try req.cache.advance(end - start);
    }
}

const kld = @import("../kld.zig");
const fixture = @import("../kld_fixture.zig");
const util = @import("../kld_capture_util.zig");
const lm = @import("../kld_layer_major.zig");

fn promptsFor(a: Allocator, io: Io, opts: kld.Options) ![]const fixture.Prompt {
    const prompts = try readPrompts(a, io, opts);
    if (prompts.len == 0) return error.NoPromptsFound;
    for (prompts) |p| if (p.force != null) return error.InvalidCalibrationOptions;
    return prompts;
}

fn readPrompts(a: Allocator, io: Io, opts: kld.Options) ![]const fixture.Prompt {
    const list = fixture.loadPrompts(a, io, opts.prompts, opts.limit) catch |err| {
        if (err != error.BadPromptJsonl) return err;
        // Raw chat corpora use text or messages alongside ordinary KLD rows.
        const body = try Io.Dir.cwd().readFileAlloc(io, opts.prompts, a, .limited(256 << 20));
        var lines = std.mem.splitScalar(u8, body, '\n');
        var items: std.ArrayList(fixture.Prompt) = .empty;
        while (lines.next()) |raw| {
            if (opts.limit > 0 and items.items.len >= opts.limit) break;
            const line = std.mem.trim(u8, raw, " \t\r");
            if (line.len == 0) continue;
            const row = try std.json.parseFromSliceLeaky(struct {
                prompt: ?[]const u8 = null,
                text: ?[]const u8 = null,
                messages: ?[]const struct { content: []const u8 } = null,
                prompt_ids: ?[]u32 = null,
                continuation_ids: ?[]u32 = null,
            }, a, line, .{ .ignore_unknown_fields = true });
            var contents: std.ArrayList([]const u8) = .empty;
            if (row.messages) |msgs| for (msgs) |msg| try contents.append(a, msg.content);
            const text = row.prompt orelse row.text orelse if (contents.items.len != 0)
                try std.mem.join(a, "\n", contents.items)
            else if (row.prompt_ids != null) "" else return error.BadPromptJsonl;
            const id = try std.fmt.allocPrint(a, "{d}", .{items.items.len});
            const copy = try a.dupe(u8, text);
            try items.append(a, .{ .id = id, .text = copy, .ids = row.prompt_ids, .force = row.continuation_ids });
        }
        return items.items;
    };
    return list.items;
}

const tokenizer = @import("../text_chat.zig").tokenizer;

fn encodeInputs(a: Allocator, prompts: []const fixture.Prompt, tok: *const tokenizer.Tokenizer, vocab: usize, max_pos: usize) ![][]u32 {
    return lm.encodePrompts(a, prompts, tok, vocab, max_pos, error.InvalidMistral5Input, error.Mistral5ContextExceeded, error.MissingTokenIds);
}

/// Use the original model directory and prompt corpus. Only tokenizer files are loaded.
pub fn backfillTokens(a: Allocator, io: Io, model_dir: []const u8, prompts_path: []const u8, calib: Io.Dir) !void {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const temp = arena.allocator();
    const prompts = try promptsFor(temp, io, .{ .prompts = prompts_path });
    var tok = try tokenizer.loadTokenizer(io, a, model_dir);
    defer tok.deinit();
    const inputs = try encodeInputs(temp, prompts, &tok, tok.definedVocabSize(), std.math.maxInt(usize));
    try writeTokens(a, io, calib, inputs);
}

fn writeTokens(a: Allocator, io: Io, dir: Io.Dir, inputs: []const []const u32) !void {
    const Window = struct { prompt_index: usize, tokens: usize, offset: usize };
    const Committed = struct { windows: ?usize = null, tokens: ?usize = null };
    var committed_windows: ?usize = null;
    var committed_tokens: ?usize = null;
    if (dir.readFileAlloc(io, "calib_meta.json", a, .limited(16 << 20))) |meta_raw| {
        defer a.free(meta_raw);
        const parsed_meta = try std.json.parseFromSlice(Committed, a, meta_raw, .{ .ignore_unknown_fields = true });
        defer parsed_meta.deinit();
        committed_windows = parsed_meta.value.windows;
        committed_tokens = parsed_meta.value.tokens;
    } else |err| switch (err) {
        error.FileNotFound => {},
        else => return err,
    }
    const target_windows = if (committed_windows) |cw| blk: {
        if (cw == 0 or cw > inputs.len) return error.CaptureMismatch;
        break :blk cw;
    } else inputs.len;
    const raw = try dir.readFileAlloc(io, "windows.jsonl", a, .limited(256 << 20));
    defer a.free(raw);
    var lines = std.mem.tokenizeScalar(u8, raw, '\n');
    var staged = try dir.createFileAtomic(io, "tokens.bin", .{ .replace = true });
    defer staged.deinit(io);
    var buf: [16384]u8 = undefined;
    var writer = staged.file.writer(io, &buf);
    var offset: usize = 0;
    for (inputs[0..target_windows], 0..) |ids, i| {
        const line = lines.next() orelse return error.CaptureMismatch;
        const parsed = try std.json.parseFromSlice(Window, a, line, .{});
        defer parsed.deinit();
        const row = parsed.value;
        if (row.prompt_index != i or row.offset != offset or row.tokens != ids.len) return error.CaptureMismatch;
        for (ids) |id| try writer.interface.writeInt(u32, id, .little);
        offset += ids.len;
    }
    if (committed_windows == null and lines.next() != null) return error.CaptureMismatch;
    if (committed_tokens) |ct| {
        if (ct == 0 or offset != ct) return error.CaptureMismatch;
    }
    try writer.interface.flush();
    try staged.file.sync(io);
    try staged.replace(io);
}

fn sourceKey(a: Allocator, io: Io, path: []const u8, inputs_hash: [64]u8, chunk: usize) ![64]u8 {
    var dir = try Io.Dir.cwd().openDir(io, path, .{ .iterate = true });
    defer dir.close(io);
    var names: std.ArrayList([]const u8) = .empty;
    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        if (std.mem.endsWith(u8, entry.name, ".safetensors") or std.mem.eql(u8, entry.name, "params.json") or
            std.mem.eql(u8, entry.name, "config.json") or std.mem.eql(u8, entry.name, @import("mistral5_store.zig").index_name))
        {
            const name = try a.dupe(u8, entry.name);
            try names.append(a, name);
        }
    }
    std.mem.sortUnstable([]const u8, names.items, {}, struct {
        fn less(_: void, x: []const u8, y: []const u8) bool {
            return std.mem.lessThan(u8, x, y);
        }
    }.less);
    var hash = std.crypto.hash.sha2.Sha256.init(.{});
    hash.update(&inputs_hash);
    hash.update(std.mem.asBytes(&chunk));
    for (names.items) |name| {
        const stat = try dir.statFile(io, name, .{});
        hash.update(name);
        hash.update(std.mem.asBytes(&stat.size));
        hash.update(std.mem.asBytes(&stat.mtime.nanoseconds));
    }
    return std.fmt.bytesToHex(hash.finalResult(), .lower);
}

pub fn tryRun(a: Allocator, io: Io, opts: kld.Options, out: *kld.Out) !bool {
    if (!opts.layer_major or opts.command != .capture) return false;
    var config = @import("../model_parse.zig").parseConfig(io, a, opts.model_dir) catch return false;
    defer config.deinit(a);
    if (!@import("../arch/config.zig").isOf(&config, "mistral5")) return false;
    try run(a, io, opts, out);
    return true;
}

pub fn run(a: Allocator, io: Io, opts: kld.Options, out: *kld.Out) !void {
    if (opts.command != .capture or opts.tokens != 1 or !opts.no_template or opts.hidden_out.len != 0 or opts.imatrix_out.len != 0 or opts.imatrix_windows != 0)
        return error.InvalidCalibrationOptions;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const temp = arena.allocator();
    const prompts = try promptsFor(temp, io, opts);
    var load = opts;
    load.mtp = opts.mtp orelse false;
    if (!opts.kv_quant_given) load.kv_quant_config = @import("../trunk.zig").KVQuantConfig.affine(8);
    load.resident_calibration = true;
    const loaded = try kld.loadModel(io, a, load);
    defer loaded.deinit();
    const m = try runtime.of(&loaded.xfm);
    const c = &m.config;
    if (m.stream != null) return error.CaptureNeedsResidentExperts;
    if (m.mtp_enabled != load.mtp.?) return error.MtpHeadMissing;
    const max_pos = if (opts.ctx_size == 0) c.max_pos else @min(opts.ctx_size, c.max_pos);
    const inputs = try encodeInputs(temp, prompts, &loaded.tok, c.vocab_size, max_pos);
    const chunk = kld.promptChunk(&loaded.config);
    if (chunk == 0) return error.InvalidMistral5Input;
    const key = try sourceKey(temp, io, opts.model_dir, util.inputsSha(prompts, inputs), chunk);
    const path = try std.fs.path.join(temp, &.{ opts.out_dir, "calib" });
    var dir = try Io.Dir.cwd().createDirPathOpen(io, path, .{ .open_options = .{ .iterate = true } });
    defer dir.close(io);
    const shape: Shape = .{ .num_layers = c.num_moe_blocks, .latent = c.moe.latent_dim, .dim = c.dim, .top_k = c.moe.top_k, .num_experts = c.moe.num_experts, .mtp = m.mtp_enabled, .head = !opts.no_head_rows };
    var dst = try Capture.open(a, io, dir, shape, opts.model_dir, &key);
    defer dst.close();
    var lines: Io.Writer.Allocating = .init(a);
    defer lines.deinit();
    var total: usize = 0;
    if (dst.windows > inputs.len) return error.CaptureMismatch;
    var remaining: usize = 0;
    for (inputs[dst.windows..]) |ids| remaining += ids.len;
    var row_bytes: usize = 0;
    for (dst.files.items) |file| row_bytes += file.stride;
    if (remaining != 0) try lm.checkDiskSpace(path, remaining *| row_bytes, error.CalibrationDiskFull);
    const batch = if (opts.batch_windows == 0) 16 else opts.batch_windows;
    for (inputs, 0..) |ids, i| {
        if (i == dst.windows) {
            if (total != dst.tokens) return error.CaptureMismatch;
            try util.waitWhilePaused(a, io, opts.pause_file, i, out);
        }
        if (i >= dst.windows) try window(m, &dst, ids, chunk);
        try lines.writer.print("{{\"prompt_index\":{d},\"tokens\":{d},\"offset\":{d}}}\n", .{ i, ids.len, total });
        total += ids.len;
        if (i >= dst.windows and (i + 1 - dst.windows == batch or i + 1 == inputs.len)) {
            try dst.publish("windows.jsonl", lines.written());
            try dst.commit(i + 1, total);
            out.print("[kld] resident calibration {d}/{d} windows, {d} tokens\n", .{ i + 1, inputs.len, total });
        }
    }
    if (total != dst.tokens) return error.CaptureMismatch;
    try dst.finish(inputs);
}

pub fn testCaptureLayout() !void {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const shape: Shape = .{ .num_layers = 1, .num_experts = 3, .top_k = 2, .latent = 2, .dim = 3, .mtp = true, .head = true };
    const input = [_]u16{ 0x3f80, 0xc000 };
    const ids = [_]u32{ 2, 0 };
    const weights = [_]f32{ 0.5, 0.25 };
    const head = [_]u16{ 1, 2, 3 };
    for (0..2) |i| {
        var s = try Capture.open(a, io, tmp.dir, shape, "model", "key");
        defer s.close();
        try std.testing.expectEqual(i, s.tokens);
        for (0..2) |l| try s.rows(l, &input, &ids, &weights, &.{ 25, 4 });
        try s.headRows(&head);
        try s.commit(i + 1, i + 1);
        if (i == 0) {
            try s.rows(0, &.{ 0, 0 }, &ids, &weights, &.{ 100, 100 });
        } else {
            try tmp.dir.writeFile(io, .{ .sub_path = "windows.jsonl", .data =
                \\{"prompt_index":0,"tokens":1,"offset":0}
                \\{"prompt_index":1,"tokens":1,"offset":1}
            });
            try s.finish(&.{ &.{0x01020304}, &.{5} });
        }
    }
    inline for (.{ "mlp-in-00.bf16", "mtp-in-00.bf16", "routes-00.u32", "mtp-routes-00.u32", "weights-00.f32", "mtp-weights-00.f32", "head-in.bf16" }, .{ input, input, ids, ids, weights, weights, head }) |name, values| {
        const bytes = try tmp.dir.readFileAlloc(io, name, a, .limited(64));
        defer a.free(bytes);
        try std.testing.expectEqualSlices(u8, std.mem.asBytes(&(values ++ values)), bytes);
    }
    const tokens = try tmp.dir.readFileAlloc(io, "tokens.bin", a, .limited(64));
    defer a.free(tokens);
    try std.testing.expectEqualSlices(u8, &.{ 4, 3, 2, 1, 5, 0, 0, 0 }, tokens);
    const raw = try tmp.dir.readFileAlloc(io, "fisher-experts.json", a, .limited(1024));
    defer a.free(raw);
    const result = try std.json.parseFromSlice(struct {
        num_layers: usize,
        num_experts: usize,
        top_k: usize,
        latent: usize,
        tokens: usize,
        layers: struct { @"0": [3]f64 },
        mtp_0: [3]f64,
    }, a, raw, .{});
    defer result.deinit();
    try std.testing.expectEqual(2, result.value.tokens);
    try std.testing.expectEqualSlices(f64, &.{ 0.5, 0, 12.5 }, &result.value.layers.@"0");
    try std.testing.expectEqual(result.value.layers.@"0", result.value.mtp_0);
    try expectError(error.CaptureMismatch, Capture.open(a, io, tmp.dir, shape, "model", "other"));
}

pub fn testCaptureOptions() !void {
    const opts = try kld.parseArgs(&.{ "capture", "--model", "/m", "--prompts", "/p", "--out", "/o", "--layer-major", "--tokens", "2", "--max-windows", "3", "--no-template" });
    try std.testing.expectEqual(3, opts.limit);
    var out: kld.Out = .{ .silent = true };
    try expectError(error.InvalidCalibrationOptions, run(std.testing.allocator, std.testing.io, opts, &out));
}

pub fn testDisabledRows() !void {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const shape: Shape = .{ .num_layers = 1, .num_experts = 2, .top_k = 1, .latent = 1, .dim = 2, .mtp = false, .head = false };
    {
        var s = try Capture.open(a, io, tmp.dir, shape, "m", "key");
        defer s.close();
        try s.rows(0, &.{0x3f80}, &.{1}, &.{0.5}, &.{4});
        try s.commit(1, 1);
        try tmp.dir.writeFile(io, .{ .sub_path = "windows.jsonl", .data =
            \\{"prompt_index":0,"tokens":1,"offset":0}
        });
        try s.finish(&.{&.{1}});
    }
    try expectError(error.FileNotFound, tmp.dir.access(io, "head-in.bf16", .{}));
    try expectError(error.FileNotFound, tmp.dir.access(io, "mtp-in-00.bf16", .{}));
    const json = try tmp.dir.readFileAlloc(io, "fisher-experts.json", a, .limited(1024));
    defer a.free(json);
    const parsed = try std.json.parseFromSlice(std.json.Value, a, json, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.InvalidFisherJson;
    try std.testing.expect(parsed.value.object.get("mtp_0") == null);
    try tmp.dir.writeFile(io, .{ .sub_path = "weights-00.f32", .data = "" });
    try expectError(error.ShortCapture, Capture.open(a, io, tmp.dir, shape, "m", "key"));
}

pub fn testPromptWindows() !void {
    try testTokenBackfill();
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "rows.jsonl", .data =
        \\{"text":"abc"}
        \\{"prompt":"def"}
        \\{"messages":[{"role":"user","content":"g"},{"role":"assistant","content":"hi"}]}
        \\{"prompt_ids":[1,2]}
        \\{"text":"ignored"}
    });
    const path = try tmp.dir.realPathFileAlloc(io, "rows.jsonl", a);
    const prompts = try promptsFor(a, io, .{ .prompts = path, .limit = 4 });
    try std.testing.expectEqual(4, prompts.len);
    try std.testing.expectEqualStrings("abc", prompts[0].text);
    try std.testing.expectEqualStrings("def", prompts[1].text);
    try std.testing.expectEqualStrings("g\nhi", prompts[2].text);
    try std.testing.expectEqualSlices(u32, &.{ 1, 2 }, prompts[3].ids.?);
}

fn testTokenBackfill() !void {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const tekken = comptime
        \\{"config":{"version":"v15","default_vocab_size":3,"default_num_special_tokens":1,"pattern":
    ++ std.fmt.comptimePrint("{f}", .{std.json.fmt(@import("../text/tokenizer_types.zig").tekken_pattern, .{})}) ++
        \\},"special_tokens":[{"rank":0,"token_str":"<s>","is_control":true}],
        \\"vocab":[{"rank":0,"token_bytes":"YQ=="},{"rank":1,"token_bytes":"Yg=="}]}
    ;
    try tmp.dir.writeFile(io, .{ .sub_path = "tekken.json", .data = tekken });
    try tmp.dir.writeFile(io, .{ .sub_path = "rows.jsonl", .data =
        \\{"text":"ba"}
        \\{"prompt_ids":[2]}
    });
    const prompts = try tmp.dir.realPathFileAlloc(io, "rows.jsonl", a);
    defer a.free(prompts);
    const model = std.fs.path.dirname(prompts).?;
    try tmp.dir.writeFile(io, .{ .sub_path = "windows.jsonl", .data =
        \\{"prompt_index":0,"tokens":2,"offset":0}
        \\{"prompt_index":1,"tokens":1,"offset":2}
    });
    try backfillTokens(a, io, model, prompts, tmp.dir);
    try tmp.dir.writeFile(io, .{ .sub_path = "windows.jsonl", .data =
        \\{"prompt_index":0,"tokens":1,"offset":0}
        \\{"prompt_index":1,"tokens":2,"offset":1}
    });
    try expectError(error.CaptureMismatch, backfillTokens(a, io, model, prompts, tmp.dir));
    const bytes = try tmp.dir.readFileAlloc(io, "tokens.bin", a, .limited(64));
    defer a.free(bytes);
    try std.testing.expectEqualSlices(u8, &.{ 2, 0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0 }, bytes);

    // When calib_meta.json specifies committed (windows, tokens), backfillTokens consumes strictly that prefix
    // and rejects inconsistent committed token/window counts.
    try tmp.dir.writeFile(io, .{ .sub_path = "windows.jsonl", .data =
        \\{"prompt_index":0,"tokens":2,"offset":0}
        \\{"prompt_index":1,"tokens":1,"offset":2}
    });
    try tmp.dir.writeFile(io, .{ .sub_path = "calib_meta.json", .data = "{\"windows\":1,\"tokens\":2}" });
    try backfillTokens(a, io, model, prompts, tmp.dir);
    const prefix_bytes = try tmp.dir.readFileAlloc(io, "tokens.bin", a, .limited(64));
    defer a.free(prefix_bytes);
    try std.testing.expectEqualSlices(u8, &.{ 2, 0, 0, 0, 1, 0, 0, 0 }, prefix_bytes);

    try tmp.dir.writeFile(io, .{ .sub_path = "calib_meta.json", .data = "{\"windows\":1,\"tokens\":3}" });
    try expectError(error.CaptureMismatch, backfillTokens(a, io, model, prompts, tmp.dir));
}

pub fn testFlashCapture() !void {
    const t = std.testing;
    var tmp = t.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const shape: Shape = .{ .num_layers = 36, .num_experts = 512, .top_k = 10, .latent = 1536, .dim = 5632, .mtp = true, .head = false };
    var s = try Capture.open(t.allocator, t.io, tmp.dir, shape, "flash", "key");
    defer s.close();
    const input: [1536]u16 = @splat(0x3f80);
    const ids = [_]u32{ 511, 0, 1, 2, 3, 4, 5, 6, 7, 8 };
    const weights: [10]f32 = @splat(0.5);
    for (0..shape.banks()) |i| {
        const energy: [10]f32 = @splat(@floatFromInt(i + 1));
        try s.rows(i, &input, &ids, &weights, &energy);
    }
    try s.commit(1, 1);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "windows.jsonl", .data =
        \\{"prompt_index":0,"tokens":1,"offset":0}
    });
    try s.finish(&.{&.{1}});
    for ([_][]const u8{ "mlp-in-35.bf16", "mtp-in-00.bf16", "routes-35.u32", "mtp-weights-00.f32" }, [_]usize{ 3072, 3072, 40, 40 }) |name, size|
        try t.expectEqual(size, (try tmp.dir.statFile(t.io, name, .{})).size);
    const raw = try tmp.dir.readFileAlloc(t.io, "fisher-experts.json", t.allocator, .limited(1 << 20));
    defer t.allocator.free(raw);
    const parsed = try std.json.parseFromSlice(struct { layers: std.json.ArrayHashMap([]f32), mtp_0: []f32 }, t.allocator, raw, .{ .ignore_unknown_fields = true });
    defer parsed.deinit();
    try t.expectEqual(36, parsed.value.layers.map.count());
    try t.expectEqual(9, parsed.value.layers.map.get("35").?[511]);
    try t.expectEqual(9.25, parsed.value.mtp_0[511]);
}
