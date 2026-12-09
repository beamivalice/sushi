//! Native streamed GLM capture; standard KLD files, independent engine provenance.
const std = @import("std");
const arch_config = @import("../arch/config.zig");
const model = @import("../model.zig");
const model_parse = @import("../model_parse.zig");
const model_weights = @import("../model_weights.zig");
const kld = @import("../kld.zig");
const fixture_mod = @import("../kld_fixture.zig");
const util = @import("../kld_capture_util.zig");
const tokenizer_mod = @import("../text/tokenizer.zig");
const mlx = @import("../mlx.zig");
const native = @import("glm5_diagnostic.zig");
const forward = @import("glm5_forward.zig");
const streaming = @import("glm5_stream.zig");
const hidden_capture = @import("../hidden_capture.zig");
const imatrix_capture = @import("../imatrix.zig");
const trunk_mod = @import("../trunk.zig");
const glm5_state = @import("glm5_state.zig");
const Sha256 = std.crypto.hash.sha2.Sha256;
const Arr = mlx.mlx_array;
const testing = std.testing;
fn captureBudgetBytes(opts: kld.Options) u64 {
    return if (opts.memory_budget_bytes > 0) opts.memory_budget_bytes else opts.ssd_budget_bytes;
}

pub fn accepts(cfg: *const model.ModelConfig, opts: kld.Options) !bool {
    if (!arch_config.isOf(cfg, "glm5") or opts.command != .capture) return false;
    // GLM's recurrent state is KDA and always f32; the Qwen GDN arm's flag has
    // nothing to switch here, so name it rather than take it and do nothing.
    if (!opts.qwen_gdn_f32) return error.GlmTeacherHasNoQwenGdnState;
    // The FP8 release is a block quantization of the BF16 one, never a teacher.
    if (cfg.expert_layout == .fp8_individual) return error.NativeGlmTeacherRequiresLosslessStreaming;
    // A pack captures its own served path (a student reference, not the teacher) at a BF16 latent.
    if (cfg.expert_layout != .bf16_individual) {
        if (opts.kv_quant_config.isQuant()) return error.GlmStudentReferenceNeedsBf16Latent;
        return false;
    }
    if (cfg.quant_bits != 0 or
        opts.tokens == 0 or captureBudgetBytes(opts) == 0 or opts.pick_tolerance != 0 or
        !opts.no_template or (opts.mtp orelse false) or
        opts.kv_quant_config.scheme != .off or (opts.wired_margin_bytes orelse 0) != 0)
        return error.NativeGlmTeacherRequiresLosslessStreaming;
    // A layer-major window ends with its prefill: no layer's cache outlives that layer.
    if (opts.layer_major and opts.tokens != 1) return error.GlmLayerMajorNeedsOneRow;
    if (opts.imatrix_windows != 0 and !opts.layer_major) return error.ImatrixWindowsNeedLayerMajor;
    return true;
}
pub fn tryRun(a: std.mem.Allocator, io: std.Io, opts: kld.Options, out: *kld.Out) !bool {
    if (opts.command != .capture) return false;
    var cfg = try model_parse.parseConfig(io, a, opts.model_dir);
    defer cfg.deinit(a);
    if (!try accepts(&cfg, opts)) return false;
    try run(a, io, &cfg, opts, out);
    return true;
}
pub const imatrix_naming = imatrix_capture.Naming{ .layer_prefix = "model.language_model.layers." };

/// Block boundaries precede the final mixer and keep every hyper-connection stream.
pub fn hiddenCaptureWidth(config: *const model.ModelConfig) usize {
    return @as(usize, config.hidden_size) * @max(config.hc_count, 1);
}

pub fn capturePromptChunks(allocator: std.mem.Allocator, l: *kld.Loaded, ctx: *trunk_mod.ForwardCtx, ids: []const u32, writer: *hidden_capture.Writer, chunk: usize) !mlx.mlx_array {
    const request = glm5_state.requestOf(ctx) orelse return error.GlmRequestMissing;
    if (request.boundaries != null) return error.GlmHiddenCaptureAlreadyActive;
    const saved_prefill = request.prefill_async;
    const saved_decode = request.decode_async;
    request.prefill_async = false;
    request.decode_async = false;
    defer {
        request.prefill_async = saved_prefill;
        request.decode_async = saved_decode;
    }
    const counts = try allocator.alloc(usize, l.config.num_hidden_layers + 1);
    defer allocator.free(counts);
    @memset(counts, 0);
    const Sink = struct {
        writer: *hidden_capture.Writer,
        stream: mlx.mlx_stream,
        counts: []usize,
        fn append(raw: *anyopaque, boundary: usize, rows: mlx.mlx_array) !void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            if (boundary >= self.counts.len) return error.HiddenCaptureBoundaryCount;
            self.counts[boundary] += try self.writer.appendRows(self.stream, boundary, rows, null);
        }
    };
    var sink = Sink{ .writer = writer, .stream = l.xfm.s, .counts = counts };
    request.boundaries = .{ .ctx = &sink, .append = Sink.append };
    defer request.boundaries = null;
    const logits = try kld.forwardPromptChunks(allocator, l, ctx, ids, chunk);
    errdefer _ = mlx.mlx_array_free(logits);
    for (counts) |n| if (n != ids.len) return error.HiddenCaptureBoundaryCount;
    try writer.appendTokens(ids);
    return logits;
}

test "GLM native KLD capture takes the lossless teacher before the generic loader" {
    const cfg = model.ModelConfig{ .model_type = "glm5_next", .expert_layout = .bf16_individual };
    const opts = kld.Options{ .command = .capture, .no_template = true, .tokens = 512, .ssd_budget_bytes = 100 << 30 };
    if (!(try accepts(&cfg, opts))) return error.MissingNativeGlmCapture;
}

test "GLM native KLD capture refuses --qwen-gdn 16: its KDA state is f32 already" {
    const cfg = model.ModelConfig{ .model_type = "glm5_next", .expert_layout = .bf16_individual };
    var opts = kld.Options{ .command = .capture, .no_template = true, .tokens = 512, .ssd_budget_bytes = 100 << 30, .qwen_gdn_f32 = false };
    try std.testing.expectError(error.GlmTeacherHasNoQwenGdnState, accepts(&cfg, opts));
    opts.qwen_gdn_f32 = true;
    try std.testing.expect(try accepts(&cfg, opts));
}

const HeaderAudit = struct { trunk_bytes: u64 = 0, trunk_bf16: usize = 0, trunk_f32: usize = 0, expert_bf16: usize = 0, shard_stat_sha256: [64]u8 = @splat(0) };

fn textKey(key: []const u8, layers: usize) bool {
    if (std.mem.startsWith(u8, key, "model.language_model.layers.")) {
        const tail = key["model.language_model.layers.".len..];
        const end = std.mem.indexOfScalar(u8, tail, '.') orelse return false;
        if ((std.fmt.parseInt(usize, tail[0..end], 10) catch return false) >= layers) return false;
    }
    return std.mem.indexOf(u8, key, ".mtp.") == null and
        (std.mem.startsWith(u8, key, "model.language_model.") or std.mem.startsWith(u8, key, "lm_head."));
}
fn expertKey(key: []const u8) bool {
    return std.mem.indexOf(u8, key, ".mlp.experts.") != null or std.mem.indexOf(u8, key, ".mlp.switch_mlp.") != null;
}
fn auditTensor(value: std.json.Value, expert: bool, file_bytes: u64, base: u64, audit: *HeaderAudit) !void {
    if (value != .object) return error.InvalidGlmTeacherHeader;
    const dtype = value.object.get("dtype") orelse return error.InvalidGlmTeacherHeader;
    if (dtype != .string) return error.InvalidGlmTeacherHeader;
    const bf16 = std.mem.eql(u8, dtype.string, "BF16");
    const fp32 = std.mem.eql(u8, dtype.string, "F32");
    if ((!bf16 and !fp32) or (expert and !bf16)) return error.NativeGlmTeacherUnsupportedDtype;
    const shape = value.object.get("shape") orelse return error.InvalidGlmTeacherHeader;
    if (shape != .array) return error.InvalidGlmTeacherHeader;
    var elements: u64 = 1;
    for (shape.array.items) |dim| {
        if (dim != .integer or dim.integer <= 0) return error.InvalidGlmTeacherHeader;
        elements = try std.math.mul(u64, elements, @intCast(dim.integer));
    }
    const offsets = value.object.get("data_offsets") orelse return error.InvalidGlmTeacherHeader;
    if (offsets != .array or offsets.array.items.len != 2) return error.InvalidGlmTeacherHeader;
    const start = offsets.array.items[0];
    const end = offsets.array.items[1];
    if (start != .integer or end != .integer or start.integer < 0 or end.integer < start.integer) return error.InvalidGlmTeacherHeader;
    const bytes: u64 = @intCast(end.integer - start.integer);
    if (bytes != try std.math.mul(u64, elements, if (bf16) 2 else 4) or
        try std.math.add(u64, base, @intCast(end.integer)) > file_bytes) return error.InvalidGlmTeacherHeader;
    if (expert) audit.expert_bf16 += 1 else {
        audit.trunk_bytes = try std.math.add(u64, audit.trunk_bytes, bytes);
        if (bf16) audit.trunk_bf16 += 1 else audit.trunk_f32 += 1;
    }
}

/// Read only index-owned text tensor headers before the lazy loader can evaluate.
fn auditHeaders(a: std.mem.Allocator, io: std.Io, directory: []const u8, cfg: *const model.ModelConfig, check_tensors: bool) !HeaderAudit {
    var dir = try std.Io.Dir.openDirAbsolute(io, directory, .{});
    defer dir.close(io);
    const raw = try dir.readFileAlloc(io, "model.safetensors.index.json", a, .limited(16 * 1024 * 1024));
    defer a.free(raw);
    const index = try std.json.parseFromSlice(std.json.Value, a, raw, .{});
    defer index.deinit();
    if (index.value != .object) return error.InvalidGlmWeightIndex;
    const wm = index.value.object.get("weight_map") orelse return error.InvalidGlmWeightIndex;
    if (wm != .object) return error.InvalidGlmWeightIndex;
    var files = std.StringHashMap(void).init(a);
    defer files.deinit();
    var entries = wm.object.iterator();
    while (entries.next()) |entry| {
        if (!textKey(entry.key_ptr.*, cfg.num_hidden_layers)) continue;
        const file = entry.value_ptr.*;
        if (file != .string or file.string.len == 0 or std.mem.indexOfAny(u8, file.string, "/\\") != null or std.mem.eql(u8, file.string, "..")) return error.InvalidGlmShardName;
        try files.put(file.string, {});
    }
    var names: std.ArrayList([]const u8) = .empty;
    defer names.deinit(a);
    var shards = files.keyIterator();
    while (shards.next()) |shard| try names.append(a, shard.*);
    std.mem.sort([]const u8, names.items, {}, struct {
        fn less(_: void, left: []const u8, right: []const u8) bool {
            return std.mem.lessThan(u8, left, right);
        }
    }.less);
    var audit: HeaderAudit = .{};
    var hash = std.crypto.hash.sha2.Sha256.init(.{});
    for (names.items) |shard| {
        const path = try std.fmt.allocPrintSentinel(a, "{s}/{s}", .{ directory, shard }, 0);
        defer a.free(path);
        const fd = std.c.open(path.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
        if (fd < 0) return error.MissingIndexedGlmWeight;
        defer _ = std.c.close(fd);
        var st: std.c.Stat = undefined;
        if (std.c.fstat(fd, &st) != 0 or st.size < 8) return error.InvalidGlmTeacherHeader;
        const mt = st.mtime();
        const stamp = try std.fmt.allocPrint(a, "{s}:{d}:{d}:{d}:{d}\n", .{ shard, st.ino, st.size, mt.sec, mt.nsec });
        defer a.free(stamp);
        hash.update(stamp);
        if (!check_tensors) continue;
        var length: [8]u8 = undefined;
        try @import("../expert_io.zig").readExact(fd, &length, 0);
        const n = std.mem.readInt(u64, &length, .little);
        if (n == 0 or n > 128 * 1024 * 1024 or n > @as(u64, @intCast(st.size)) - 8) return error.InvalidGlmTeacherHeader;
        const header = try a.alloc(u8, @intCast(n));
        defer a.free(header);
        try @import("../expert_io.zig").readExact(fd, header, 8);
        const parsed = try std.json.parseFromSlice(std.json.Value, a, header, .{});
        defer parsed.deinit();
        if (parsed.value != .object) return error.InvalidGlmTeacherHeader;
        entries = wm.object.iterator();
        while (entries.next()) |entry| {
            if (!textKey(entry.key_ptr.*, cfg.num_hidden_layers) or !std.mem.eql(u8, entry.value_ptr.string, shard)) continue;
            const tensor = parsed.value.object.get(entry.key_ptr.*) orelse return error.MissingIndexedGlmWeight;
            try auditTensor(tensor, expertKey(entry.key_ptr.*), @intCast(st.size), n + 8, &audit);
        }
    }
    if (check_tensors and (audit.trunk_bf16 + audit.trunk_f32 == 0 or audit.expert_bf16 == 0)) return error.MissingIndexedGlmWeight;
    var digest: [32]u8 = undefined;
    hash.final(&digest);
    audit.shard_stat_sha256 = std.fmt.bytesToHex(digest, .lower);
    return audit;
}

/// Dispatches of every arm a NAX capture can take, so a fixture states which route made it.
fn armDispatches() struct { hc_prefill: usize, hc_collapse_simd32: usize, kda_value_rows: usize, kda_prefill_cluster: usize, mla_head_batch: usize, packed_attention: usize, index_scores_nax: usize, decode_b1: usize } {
    return .{
        .hc_prefill = @import("glm5_hc_prefill.zig").dispatchCount(),
        .hc_collapse_simd32 = @import("glm5_hc_collapse_simd32.zig").dispatchCount(),
        .kda_value_rows = @import("glm5_kda_value_rows.zig").dispatchCount(),
        .kda_prefill_cluster = @import("glm5_kda_prefill_cluster.zig").dispatchCount(),
        .mla_head_batch = @import("glm5_mla_prefill_batch.zig").dispatchCount(),
        .packed_attention = @import("glm5_attention_nax_packed.zig").dispatchCount(),
        .index_scores_nax = @import("glm5_indexpool_nax.zig").dispatchCount(),
        .decode_b1 = @import("glm5_attention_decode_batch.zig").b1Calls(),
    };
}

extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
extern "c" fn unsetenv(name: [*:0]const u8) c_int;

fn normalizeTeacherTf32() !void {
    if (std.c.getenv("MLX_ENABLE_TF32")) |value| {
        if (!std.mem.eql(u8, std.mem.span(value), "0")) return error.NativeGlmTeacherRequiresTf32Off;
    } else if (setenv("MLX_ENABLE_TF32", "0", 0) != 0) return error.NativeGlmTeacherEnvironmentFailed;
}

fn teacherEnvironment() !void {
    try normalizeTeacherTf32();
    if (model_parse.getConfigOverrides() != null) return error.NativeGlmTeacherOverrides;
    @import("glm5_model.zig").enterTeacher();
}

/// Widening BF16 to F32 is exact. Any other native dtype is refused, never repaired.
fn exportRow(s: mlx.mlx_stream, logits: Arr, row: []f32) !mlx.mlx_dtype {
    if (mlx.mlx_array_size(logits) != row.len) return error.InvalidGlmDiagnosticLogits;
    const dtype = mlx.mlx_array_dtype(logits);
    if (dtype != .bfloat16 and dtype != .float32) return error.NativeGlmTeacherUnsupportedLogits;
    var wide = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wide);
    try mlx.check(mlx.mlx_astype(&wide, logits, .float32, s));
    try mlx.check(mlx.mlx_array_eval(wide));
    @memcpy(row, (mlx.mlx_array_data_float32(wide) orelse return error.MlxArrayDataNull)[0..row.len]);
    var nonzero = false;
    for (row) |v| {
        if (!std.math.isFinite(v)) return error.NonfiniteGlmLogits;
        nonzero = nonzero or v != 0;
    }
    if (!nonzero) return error.NativeGlmTeacherZeroNormLogits;
    return dtype;
}
fn activeBound(limit: u64, remaining: u64) !usize {
    var active: usize = 0;
    try mlx.check(mlx.mlx_get_active_memory(&active));
    if (active > limit or remaining > limit - active) return error.GlmResidentBudgetExceeded;
    return active;
}

/// What a resumed layer-major capture must match byte for byte (`layer-major.json`).
const LayerMajorRun = struct {
    schema: []const u8 = "sushi-glm-layer-major-capture-v1",
    model: []const u8,
    config_sha256: []const u8,
    index_sha256: []const u8,
    tokenizer_sha256: []const u8,
    shard_stat_sha256: []const u8,
    prompts: []const u8,
    inputs_sha256: []const u8,
    prompt_count: usize,
    tokens: u32,
    chunk: usize,
    top_k: u32,
    label: []const u8,
    hidden_out: []const u8,
    hidden_width: usize,
    hidden_boundaries: usize,
    engine_sha256: []const u8,
};

/// One line of `windows.jsonl`, written only after the window's logits and boundary rows reached the device.
const WindowRecord = struct {
    window: usize,
    id: []const u8,
    dir: []const u8,
    tokens: usize,
    token_offset: u64,
    chosen: u32,
    nll_bits: u64,
    entropy_bits: ?u64 = null,
    logits_dtype: []const u8,
    ids_sha256: []const u8,
    logits_sha256: []const u8,
    hidden_sha256: []const u8,
};

/// The resumable state of a layer-major capture inside `<out>.partial`: the run it belongs to and the windows it
/// committed. A rerun of the same command verifies every committed window by hash and continues after them.
const Ledger = struct {
    a: std.mem.Allocator,
    staging: []const u8,
    run: LayerMajorRun,
    arena: std.heap.ArenaAllocator,
    records: []WindowRecord = &.{},
    committed_tokens: u64 = 0,
    log_fd: std.c.fd_t = -1,

    fn open(a: std.mem.Allocator, io: std.Io, staging: []const u8, run_value: LayerMajorRun) !Ledger {
        const expected = try std.json.Stringify.valueAlloc(a, run_value, .{ .whitespace = .indent_2 });
        defer a.free(expected);
        const cwd = std.Io.Dir.cwd();
        const manifest = try std.fmt.allocPrint(a, "{s}/layer-major.json", .{staging});
        defer a.free(manifest);
        if (cwd.access(io, staging, .{})) |_| {
            const stored = cwd.readFileAlloc(io, manifest, a, .limited(1 << 20)) catch |err| return if (err == error.FileNotFound) error.GlmLayerMajorStagingUnknown else err;
            defer a.free(stored);
            if (!std.mem.eql(u8, stored, expected)) {
                @import("../log.zig").err("[kld] layer-major: {s} belongs to another run.\nstored:\n{s}\nthis run:\n{s}\n", .{ staging, stored, expected });
                return error.GlmLayerMajorResumeMismatch;
            }
        } else |err| {
            if (err != error.FileNotFound) return err;
            // Only a fresh run refuses rows it did not write; a resume owns its hidden files and truncates them.
            if (run_value.hidden_out.len != 0 and try hidden_capture.holdsData(run_value.hidden_out, run_value.hidden_boundaries)) return error.GlmLayerMajorHiddenNotEmpty;
            try cwd.createDir(io, staging, .default_dir);
            const tmp = try std.fmt.allocPrint(a, "{s}.tmp", .{manifest});
            defer a.free(tmp);
            try cwd.writeFile(io, .{ .sub_path = tmp, .data = expected });
            try util.fsyncPath(tmp);
            try cwd.rename(tmp, cwd, manifest, io);
        }
        var self = Ledger{ .a = a, .staging = staging, .run = run_value, .arena = .init(a) };
        errdefer self.deinit();
        var buf: [std.fs.max_path_bytes]u8 = undefined;
        const log_path = try std.fmt.bufPrintSentinel(&buf, "{s}/windows.jsonl", .{staging}, 0);
        self.log_fd = std.c.open(log_path, .{ .ACCMODE = .RDWR, .CREAT = true, .APPEND = true, .NOFOLLOW = true }, @as(std.c.mode_t, 0o644));
        if (self.log_fd < 0) return error.GlmLayerMajorLogUnreadable;
        const arena = self.arena.allocator();
        const body = try cwd.readFileAlloc(io, log_path, arena, .limited(1 << 30));
        // A line without its newline was being written when the run died; it commits nothing.
        const whole = if (std.mem.lastIndexOfScalar(u8, body, '\n')) |end| end + 1 else 0;
        if (whole != body.len and std.c.ftruncate(self.log_fd, @intCast(whole)) != 0) return error.GlmLayerMajorLogUnreadable;
        var lines: std.ArrayList(WindowRecord) = .empty;
        var it = std.mem.splitScalar(u8, body[0..whole], '\n');
        while (it.next()) |line| {
            if (line.len == 0) continue;
            try lines.append(arena, std.json.parseFromSliceLeaky(WindowRecord, arena, line, .{}) catch return error.GlmLayerMajorLogCorrupt);
        }
        self.records = lines.items;
        return self;
    }

    fn deinit(self: *Ledger) void {
        if (self.log_fd >= 0) _ = std.c.close(self.log_fd);
        self.arena.deinit();
    }

    /// Every committed window must still be the same input, logits row and boundary rows.
    fn verify(self: *Ledger, io: std.Io, prompts: []const fixture_mod.Prompt, inputs: []const []u32) !void {
        var offset: u64 = 0;
        for (self.records, 0..) |r, i| {
            if (r.window != i or i >= prompts.len or !std.mem.eql(u8, r.id, prompts[i].id) or r.tokens != inputs[i].len or r.token_offset != offset) return error.GlmLayerMajorWindowChanged;
            const ids_sha = util.shaHex(std.mem.sliceAsBytes(inputs[i]));
            const path = try std.fmt.allocPrint(self.a, "{s}/{s}/logits.f32", .{ self.staging, r.dir });
            defer self.a.free(path);
            const logits = std.Io.Dir.cwd().readFileAlloc(io, path, self.a, .limited(64 << 20)) catch return error.GlmLayerMajorWindowChanged;
            defer self.a.free(logits);
            const logits_sha = util.shaHex(logits);
            if (!std.mem.eql(u8, r.ids_sha256, &ids_sha) or !std.mem.eql(u8, r.logits_sha256, &logits_sha)) return error.GlmLayerMajorWindowChanged;
            if (!try self.idListIs(io, r.dir, "prompt_tokens.txt", inputs[i]) or !try self.idListIs(io, r.dir, "generated_tokens.txt", &.{r.chosen})) return error.GlmLayerMajorWindowChanged;
            offset += r.tokens;
        }
        self.committed_tokens = offset;
        if (self.run.hidden_out.len != 0 and self.records.len != 0) try self.verifyHidden(inputs);
    }

    /// A committed window's token file, byte for byte what the fixture writer emits for `ids`; a missing one differs.
    fn idListIs(self: *Ledger, io: std.Io, dir: []const u8, leaf: []const u8, ids: []const u32) !bool {
        const path = try std.fmt.allocPrint(self.a, "{s}/{s}/{s}", .{ self.staging, dir, leaf });
        defer self.a.free(path);
        const stored = std.Io.Dir.cwd().readFileAlloc(io, path, self.a, .limited(64 << 20)) catch return false;
        defer self.a.free(stored);
        var want: std.Io.Writer.Allocating = .init(self.a);
        defer want.deinit();
        try fixture_mod.writeIdList(&want.writer, ids);
        return std.mem.eql(u8, stored, want.written());
    }

    fn verifyHidden(self: *Ledger, inputs: []const []u32) !void {
        const Check = struct {
            ledger: *const Ledger,
            inputs: []const []u32,
            fds: []std.c.fd_t,
            changed: std.atomic.Value(bool) = .init(false),
            fn worker(c: *@This(), first: usize, step: usize) void {
                const buf = std.heap.page_allocator.alloc(u8, 8 << 20) catch return c.changed.store(true, .release);
                defer std.heap.page_allocator.free(buf);
                var i = first;
                while (i < c.ledger.records.len and !c.changed.load(.acquire)) : (i += step) {
                    if (!(c.window(i, buf) catch false)) c.changed.store(true, .release);
                }
            }
            fn window(c: *@This(), i: usize, buf: []u8) !bool {
                const r = c.ledger.records[i];
                const row_bytes: u64 = c.ledger.run.hidden_width * 2;
                var h = Sha256.init(.{});
                for (c.fds[0 .. c.fds.len - 1]) |fd| {
                    var at = r.token_offset * row_bytes;
                    const end = at + r.tokens * row_bytes;
                    while (at < end) {
                        const n: usize = @intCast(@min(buf.len, end - at));
                        try @import("../expert_io.zig").readExact(fd, buf[0..n], at);
                        h.update(buf[0..n]);
                        at += n;
                    }
                }
                const digest = std.fmt.bytesToHex(h.finalResult(), .lower);
                const ids = std.mem.sliceAsBytes(c.inputs[i]);
                try @import("../expert_io.zig").readExact(c.fds[c.fds.len - 1], buf[0..ids.len], r.token_offset * 4);
                return std.mem.eql(u8, buf[0..ids.len], ids) and std.mem.eql(u8, r.hidden_sha256, &digest);
            }
        };
        const fds = try self.a.alloc(std.c.fd_t, self.run.hidden_boundaries + 1);
        defer self.a.free(fds);
        @memset(fds, -1);
        defer for (fds) |fd| if (fd >= 0) {
            _ = std.c.close(fd);
        };
        var buf: [std.fs.max_path_bytes]u8 = undefined;
        for (fds, 0..) |*fd, b| {
            const path = if (b == self.run.hidden_boundaries) try std.fmt.bufPrintSentinel(&buf, "{s}/tokens.bin", .{self.run.hidden_out}, 0) else try std.fmt.bufPrintSentinel(&buf, "{s}/boundary-{d:0>2}.bin", .{ self.run.hidden_out, b }, 0);
            fd.* = std.c.open(path, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
            if (fd.* < 0) return error.GlmLayerMajorWindowChanged;
        }
        var check = Check{ .ledger = self, .inputs = inputs, .fds = fds };
        var threads: [8]std.Thread = undefined;
        const count = @min(threads.len, self.records.len);
        var spawned: usize = 0;
        defer for (threads[0..spawned]) |t| t.join();
        while (spawned < count) : (spawned += 1) threads[spawned] = try std.Thread.spawn(.{}, Check.worker, .{ &check, spawned, count });
        for (threads[0..spawned]) |t| t.join();
        spawned = 0;
        if (check.changed.load(.acquire)) return error.GlmLayerMajorWindowChanged;
    }

    // The imatrix sums of the first `n` committed windows are `imatrix-<n>.safetensors`. A batch writes its file before its
    // log lines, and the earlier file goes only after those lines are durable, so one file always matches the log.
    fn imatrixStatePath(self: *Ledger, buf: []u8, n: usize, tmp: bool) ![]const u8 {
        return std.fmt.bufPrint(buf, "{s}/imatrix-{d}{s}.safetensors", .{ self.staging, n, if (tmp) ".tmp" else "" });
    }

    fn saveImatrix(self: *Ledger, io: std.Io, c: *imatrix_capture.Collector, n: usize) !void {
        var tmp_buf: [std.fs.max_path_bytes]u8 = undefined;
        var final_buf: [std.fs.max_path_bytes]u8 = undefined;
        const tmp = try self.imatrixStatePath(&tmp_buf, n, true);
        const final = try self.imatrixStatePath(&final_buf, n, false);
        try c.saveState(tmp);
        try util.fsyncPath(tmp);
        const cwd = std.Io.Dir.cwd();
        try cwd.rename(tmp, cwd, final, io);
    }

    fn restoreImatrix(self: *Ledger, io: std.Io, c: *imatrix_capture.Collector, n: usize) !void {
        self.dropImatrixStatesExcept(io, n);
        if (n == 0) return;
        var buf: [std.fs.max_path_bytes]u8 = undefined;
        const path = try self.imatrixStatePath(&buf, n, false);
        std.Io.Dir.cwd().access(io, path, .{}) catch return error.GlmLayerMajorImatrixStateMissing;
        try c.loadState(path);
    }

    fn dropImatrixStatesExcept(self: *Ledger, io: std.Io, keep: usize) void {
        const cwd = std.Io.Dir.cwd();
        var dir = cwd.openDir(io, self.staging, .{ .iterate = true }) catch return;
        defer dir.close(io);
        var keep_buf: [64]u8 = undefined;
        const keep_name = std.fmt.bufPrint(&keep_buf, "imatrix-{d}.safetensors", .{keep}) catch return;
        var it = dir.iterate();
        while (it.next(io) catch null) |entry| {
            if (std.mem.startsWith(u8, entry.name, "imatrix-") and !std.mem.eql(u8, entry.name, keep_name)) dir.deleteFile(io, entry.name) catch {};
        }
    }

    /// How many of the first `windows` windows the imatrix counts.
    fn covered(b: Batch, windows: usize) usize {
        return if (b.imatrix_windows == 0) windows else @min(windows, b.imatrix_windows);
    }

    const Batch = struct {
        io: std.Io,
        s: mlx.mlx_stream,
        net: *const forward.Model,
        prompts: []const fixture_mod.Prompt,
        inputs: []const []u32,
        chunk: usize,
        batch: u32,
        hidden: ?*hidden_capture.Writer,
        imatrix: ?*imatrix_capture.Collector,
        /// The imatrix covers the first this-many windows (0 = all).
        imatrix_windows: usize,
        row: []f32,
        limit: usize,
        pause_file: []const u8,
        out: *kld.Out,
    };

    /// Restores a committed window's exact Shannon entropy: directly from `entropy_bits` when
    /// recorded, or from its verified `logits.f32` when resuming a pre-`entropy_bits` staging log.
    fn restoredEntropy(a: std.mem.Allocator, io: std.Io, staging: []const u8, r: WindowRecord, row: []f32) !f64 {
        if (r.entropy_bits) |bits| {
            const ent: f64 = @bitCast(bits);
            if (!std.math.isFinite(ent) or ent < 0) return error.GlmLayerMajorLogCorrupt;
            return ent;
        }
        const path = try std.fmt.allocPrint(a, "{s}/{s}/logits.f32", .{ staging, r.dir });
        defer a.free(path);
        const bytes = std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(64 << 20)) catch |err|
            return if (err == error.OutOfMemory) err else error.GlmLayerMajorWindowChanged;
        defer a.free(bytes);
        if (bytes.len != std.mem.sliceAsBytes(row).len or r.chosen >= row.len) return error.GlmLayerMajorWindowChanged;
        @memcpy(std.mem.sliceAsBytes(row), bytes);
        const ent = fixture_mod.rowNllAndEntropy(row, r.chosen).entropy;
        if (!std.math.isFinite(ent) or ent < 0) return error.GlmLayerMajorWindowChanged;
        return ent;
    }

    /// Runs every uncommitted window, a batch at a time, and leaves `records` with every window's fixture record.
    fn capture(self: *Ledger, b: Batch, records: *std.ArrayList(fixture_mod.PromptRecord), logits_dtype: *?mlx.mlx_dtype) !void {
        const a = self.a;
        for (self.records) |r| {
            const dtype = std.meta.stringToEnum(mlx.mlx_dtype, r.logits_dtype) orelse return error.GlmLayerMajorLogCorrupt;
            if (logits_dtype.*) |prior| if (prior != dtype) return error.NativeGlmTeacherLogitsDtypeChanged;
            logits_dtype.* = dtype;
            const nll: f64 = @bitCast(r.nll_bits);
            const ent = try restoredEntropy(a, b.io, self.staging, r, b.row);
            const id = try a.dupe(u8, r.id);
            errdefer a.free(id);
            const dir = try a.dupe(u8, r.dir);
            errdefer a.free(dir);
            try records.ensureUnusedCapacity(a, 1);
            records.appendAssumeCapacity(.{ .id = id, .dir = dir, .prompt_tokens = r.tokens, .generated_tokens = 1, .strict_nll_mean = nll, .strict_perplexity = @exp(nll), .entropy_mean = ent });
        }
        if (b.hidden) |w| try w.truncateTo(self.committed_tokens);
        if (b.imatrix) |c| try self.restoreImatrix(b.io, c, covered(b, self.records.len));
        var next = self.records.len;
        var offset = self.committed_tokens;
        const run_clock = @import("../expert_stream/metrics.zig").Clock.init();
        var run_tokens: u64 = 0;
        var remaining: u64 = 0;
        for (b.inputs[next..]) |ids| remaining += ids.len;
        // A full disk would stop the run mid-batch; refuse before the first batch instead, with a 16 GiB margin.
        const needed = layerMajorDiskBytes(remaining, b.prompts.len - next, if (b.hidden != null) self.run.hidden_boundaries else 0, self.run.hidden_width, b.row.len);
        if (@import("../disk_placement.zig").volumeSpace(if (b.hidden != null) self.run.hidden_out else self.staging)) |space| if (space.free < needed + (16 << 30)) {
            @import("../log.zig").err("[kld] layer-major: {d} GB still to write, {d} GB free (16 GiB margin)\n", .{ needed / 1_000_000_000, space.free / 1_000_000_000 });
            return error.GlmLayerMajorDiskTooSmall;
        };
        while (next < b.prompts.len) {
            try util.waitWhilePaused(a, b.io, b.pause_file, next, b.out);
            const counted = b.imatrix != null and (b.imatrix_windows == 0 or next < b.imatrix_windows);
            // A batch never straddles the imatrix cutoff: its windows are all counted or none is.
            const end = @min(if (counted and b.imatrix_windows != 0) b.imatrix_windows else b.prompts.len, next + b.batch);
            b.net.expert_stream.?.imatrix = if (counted) b.imatrix else null;
            var sink = try BatchSink.init(a, b, self.staging, next, end, logits_dtype);
            defer sink.deinit();
            const stats = try @import("glm5_layer_major.zig").prefill(a, b.net, b.inputs[next..end], b.chunk, sink.sink());
            if (b.hidden) |w| {
                for (b.inputs[next..end]) |ids| try w.appendTokens(ids);
                try w.sync();
            }
            if (counted) try self.saveImatrix(b.io, b.imatrix.?, end);
            var tokens: u64 = 0;
            for (sink.results, next..) |*res, i| {
                const record = res.record orelse return error.NativeGlmTeacherRowCountMismatch;
                for ([_][]const u8{ "logits.f32", "prompt_tokens.txt", "generated_tokens.txt" }) |leaf| {
                    const path = try std.fmt.allocPrint(a, "{s}/{s}/{s}", .{ self.staging, record.dir, leaf });
                    defer a.free(path);
                    try util.fsyncPath(path);
                }
                const ids_sha = util.shaHex(std.mem.sliceAsBytes(b.inputs[i]));
                const hidden_sha = std.fmt.bytesToHex(sink.hashes[i - next].finalResult(), .lower);
                const line = try std.json.Stringify.valueAlloc(a, WindowRecord{
                    .window = i,
                    .id = record.id,
                    .dir = record.dir,
                    .tokens = b.inputs[i].len,
                    .token_offset = offset,
                    .chosen = res.chosen,
                    .nll_bits = @bitCast(record.strict_nll_mean),
                    .entropy_bits = @bitCast(record.entropy_mean),
                    .logits_dtype = @tagName(res.dtype),
                    .ids_sha256 = &ids_sha,
                    .logits_sha256 = &res.logits_sha256,
                    .hidden_sha256 = if (b.hidden != null) &hidden_sha else "",
                }, .{});
                defer a.free(line);
                try util.appendLine(self.log_fd, line);
                offset += b.inputs[i].len;
                tokens += b.inputs[i].len;
            }
            if (std.c.fsync(self.log_fd) != 0) return error.LayerMajorSyncFailed;
            if (b.imatrix != null) self.dropImatrixStatesExcept(b.io, covered(b, end));
            for (sink.results) |*res| {
                try records.append(a, res.record.?);
                res.record = null;
            }
            const wall = @as(f64, @floatFromInt(stats.wall_ns)) / 1e9;
            const fill = @as(f64, @floatFromInt(stats.fill_ns)) / 1e9;
            run_tokens += tokens;
            remaining -= tokens;
            const rate = @as(f64, @floatFromInt(run_tokens)) / (@as(f64, @floatFromInt(run_clock.start.untilNow(run_clock.io, .boot).nanoseconds)) / 1e9);
            try util.json(a, b.io, self.staging, "progress.json", .{ .complete = false, .phase = "layer-major", .committed_windows = end, .total_windows = b.prompts.len, .batch_windows = b.batch, .batch_seconds = wall, .batch_fill_seconds = fill, .batch_fill_bytes = stats.fill_bytes, .batch_tokens = tokens, .tokens_per_second = rate, .eta_hours = @as(f64, @floatFromInt(remaining)) / rate / 3600 });
            b.out.print("[kld] layer-major windows {d}..{d} of {d}: {d} tokens in {d:.1} s ({d:.2} tok/s), read {d:.1} GB in {d:.1} s; this run {d:.2} tok/s, {d:.2} h left\n", .{ next, end, b.prompts.len, tokens, wall, @as(f64, @floatFromInt(tokens)) / wall, @as(f64, @floatFromInt(stats.fill_bytes)) / 1e9, fill, rate, @as(f64, @floatFromInt(remaining)) / rate / 3600 });
            next = end;
        }
    }
};

/// Bytes the remaining windows still write: every boundary row, their token ids and one F32 logits row each.
fn layerMajorDiskBytes(tokens: u64, windows: u64, boundaries: u64, width: u64, vocab: u64) u64 {
    return tokens * (boundaries * width * 2 + 4) + windows * vocab * 4;
}

/// Receives one layer-major batch: boundary rows go to the hidden capture as they are made, each window's
/// logits row becomes its fixture directory.
const BatchSink = struct {
    a: std.mem.Allocator,
    b: Ledger.Batch,
    staging: []const u8,
    first: usize,
    logits_dtype: *?mlx.mlx_dtype,
    hashes: []Sha256,
    results: []Result,

    const Result = struct { record: ?fixture_mod.PromptRecord = null, chosen: u32 = 0, logits_sha256: [64]u8 = undefined, dtype: mlx.mlx_dtype = .float32 };

    fn init(a: std.mem.Allocator, b: Ledger.Batch, staging: []const u8, first: usize, end: usize, logits_dtype: *?mlx.mlx_dtype) !BatchSink {
        const hashes = try a.alloc(Sha256, end - first);
        errdefer a.free(hashes);
        for (hashes) |*h| h.* = Sha256.init(.{});
        const results = try a.alloc(Result, end - first);
        @memset(results, .{});
        return .{ .a = a, .b = b, .staging = staging, .first = first, .logits_dtype = logits_dtype, .hashes = hashes, .results = results };
    }
    fn deinit(self: *BatchSink) void {
        for (self.results) |r| if (r.record) |record| record.deinit(self.a);
        self.a.free(self.results);
        self.a.free(self.hashes);
    }
    fn sink(self: *BatchSink) @import("glm5_layer_major.zig").Sink {
        return .{ .ctx = self, .boundary = boundary, .logits = logits };
    }
    fn boundary(ctx: *anyopaque, window: usize, index: usize, rows: Arr) anyerror!void {
        const self: *BatchSink = @ptrCast(@alignCast(ctx));
        if (@import("builtin").is_test) if (interrupt_boundaries_for_test) |*left| {
            if (left.* == 0) return error.TestInterrupted;
            left.* -= 1;
        };
        if (self.b.hidden) |w| _ = try w.appendRows(self.b.s, index, rows, &self.hashes[window]);
    }
    fn logits(ctx: *anyopaque, window: usize, value: Arr) anyerror!void {
        const self: *BatchSink = @ptrCast(@alignCast(ctx));
        const i = self.first + window;
        const dtype = try exportRow(self.b.s, value, self.b.row);
        if (self.logits_dtype.*) |prior| {
            if (prior != dtype) return error.NativeGlmTeacherLogitsDtypeChanged;
        } else self.logits_dtype.* = dtype;
        const chosen = util.greedy(self.b.row);
        const p = self.b.prompts[i];
        var writer = try fixture_mod.PromptWriter.begin(self.a, self.b.io, self.staging, i, p.id);
        defer writer.deinit();
        try writer.appendRow(self.b.row, chosen);
        self.results[window] = .{ .record = try writer.finish(p.text, p.text, self.b.inputs[i], &[_]u32{chosen}), .chosen = chosen, .logits_sha256 = util.shaHex(std.mem.sliceAsBytes(self.b.row)), .dtype = dtype };
        _ = try activeBound(self.b.limit, 0);
    }
};

fn run(a: std.mem.Allocator, io: std.Io, cfg: *const model.ModelConfig, opts: kld.Options, out: *kld.Out) !void {
    try teacherEnvironment();
    out.print("[glm] NAX arms {s}\n", .{if (@import("glm5_model.zig").naxArms()) "on: B1 decode attention, HC and KDA fused prefill, MLA head batches, packed sparse attention and NAX index scores past 2051 tokens" else "off: reference arms (scalar latent attention, staged HC and KDA)"});
    const cwd = std.Io.Dir.cwd();
    if (cwd.access(io, opts.out_dir, .{})) |_| return error.NativeGlmTeacherOutputExists else |err| if (err != error.FileNotFound) return err;
    const staging = try std.fmt.allocPrint(a, "{s}.partial", .{opts.out_dir});
    defer a.free(staging);
    if (!opts.layer_major) try cwd.createDir(io, staging, .default_dir);
    var prompts = try fixture_mod.loadPrompts(a, io, opts.prompts, opts.limit);
    defer prompts.deinit();
    if (prompts.items.len == 0) return error.NoPromptsFound;
    var tok = try @import("../text/tokenizer.zig").loadTokenizer(io, a, opts.model_dir);
    defer tok.deinit();
    const inputs = try a.alloc([]u32, prompts.items.len);
    defer a.free(inputs);
    var encoded: usize = 0;
    defer for (inputs[0..encoded]) |ids| a.free(ids);
    var max_tokens: usize = 0;
    for (prompts.items, inputs) |p, *ids| {
        ids.* = if (p.ids) |given| try a.dupe(u32, given) else try tok.encodeRequest(a, p.text);
        encoded += 1;
        if (ids.len == 0) return error.EmptyPrompt;
        for (ids.*) |id| if (id >= cfg.vocab_size) return error.InvalidGlmPrompt;
        const capacity = try std.math.add(usize, ids.len, opts.tokens);
        if (capacity > cfg.max_position_embeddings or (opts.ctx_size != 0 and capacity > opts.ctx_size)) return error.GlmContextExceeded;
        max_tokens = @max(max_tokens, capacity);
    }
    const chunk = @min(@as(usize, 512), max_tokens);
    const reserve_floor: u64 = if (@import("builtin").is_test) reserve_floor_for_test else 8 << 30;
    const reserve = @max(reserve_floor, try streaming.minimumReserve(cfg, max_tokens, chunk) + try streaming.armsReserve(cfg, chunk));
    const config_sha = try util.metadataHash(a, io, opts.model_dir, "config.json");
    const index_sha = try util.metadataHash(a, io, opts.model_dir, "model.safetensors.index.json");
    const tokenizer_sha = try util.metadataHash(a, io, opts.model_dir, "tokenizer.json");
    const headers = try auditHeaders(a, io, opts.model_dir, cfg, true);
    const capture_budget = captureBudgetBytes(opts);
    const batch: u32 = if (!opts.layer_major) 0 else if (opts.batch_windows != 0) opts.batch_windows else try streaming.layerMajorWindows(cfg, capture_budget, headers.trunk_bytes, reserve, max_tokens, chunk, 32);
    const planned = if (opts.layer_major) try streaming.layerMajorBudget(cfg, capture_budget, headers.trunk_bytes, reserve, max_tokens, chunk, batch) else null;
    const trunk_limit = try streaming.trunkLimit(cfg, capture_budget, reserve + if (planned) |p| p.carried else 0);
    if (headers.trunk_bytes > trunk_limit) return error.GlmResidentBudgetExceeded;
    const inputs_sha = util.inputsSha(prompts.items, inputs);
    const engine_sha: [64]u8 = if (opts.layer_major) try util.engineSha(a, io) else @splat('0');
    var ledger: ?Ledger = if (opts.layer_major) try Ledger.open(a, io, staging, .{
        .model = opts.model_dir,
        .config_sha256 = &config_sha,
        .index_sha256 = &index_sha,
        .tokenizer_sha256 = &tokenizer_sha,
        .shard_stat_sha256 = &headers.shard_stat_sha256,
        .prompts = opts.prompts,
        .inputs_sha256 = &inputs_sha,
        .prompt_count = prompts.items.len,
        .tokens = opts.tokens,
        .chunk = chunk,
        .top_k = opts.top_k,
        .label = opts.label,
        .hidden_out = opts.hidden_out,
        .hidden_width = hiddenCaptureWidth(cfg),
        .hidden_boundaries = cfg.num_hidden_layers + 1,
        .engine_sha256 = &engine_sha,
    }) else null;
    defer if (ledger) |*l| l.deinit();
    if (ledger) |*l| try l.verify(io, prompts.items, inputs);
    try util.json(a, io, staging, "source-header-audit.json", headers);
    try util.json(a, io, staging, "progress.json", .{ .complete = false, .phase = "validated", .prompts = prompts.items.len, .tokens_per_prompt = opts.tokens });
    const limit: usize = std.math.cast(usize, capture_budget) orelse return error.InvalidGlmStreamBudget;
    const recommended = mlx.maxRecommendedWorkingSet();
    if (recommended == 0 or limit > recommended) return error.InvalidGlmWiredLimit;
    var old_memory: usize = 0;
    var old_cache: usize = 0;
    var old_wired: usize = 0;
    var ignored: usize = 0;
    try mlx.check(mlx.mlx_set_memory_limit(&old_memory, limit));
    defer _ = mlx.mlx_set_memory_limit(&ignored, old_memory);
    try mlx.check(mlx.mlx_set_cache_limit(&old_cache, 0));
    defer _ = mlx.mlx_set_cache_limit(&ignored, old_cache);
    try mlx.check(mlx.mlx_set_wired_limit(&old_wired, limit));
    defer _ = mlx.mlx_set_wired_limit(&ignored, old_wired);
    try mlx.check(mlx.mlx_clear_cache());
    try mlx.check(mlx.mlx_reset_peak_memory());
    const s = mlx.gpuStream();
    const started = std.Io.Timestamp.now(io, .awake);
    try util.json(a, io, staging, "progress.json", .{ .complete = false, .phase = "loading" });
    var weights = try native.loadWeightsBounded(io, a, opts.model_dir, s, true, trunk_limit);
    defer weights.deinit();
    const payload = native.storedBytes(&weights);
    if (payload != headers.trunk_bytes) return error.NativeGlmTeacherStoredBytesChanged;
    const budget = planned orelse try streaming.captureBudget(cfg, capture_budget, payload, reserve, max_tokens, chunk);
    var engine = try @import("../expert_stream.zig").Engine.initWithOptions(a, opts.model_dir, cfg.expertGeometry(), budget.cache, s, .{ .layout = .bf16_individual });
    defer engine.deinit();
    var net = try forward.Model.loadStreamed(a, cfg.*, &weights, s, .{ .engine = &engine, .max_tokens = max_tokens, .max_chunk = chunk });
    defer net.deinit();
    const imatrix: ?*imatrix_capture.Collector = if (opts.imatrix_out.len == 0) null else try imatrix_capture.Collector.init(a, s, opts.imatrix_out, cfg.num_hidden_layers, @intCast(cfg.num_experts), imatrix_naming);
    defer if (imatrix) |c| c.deinit();
    net.expert_stream.?.imatrix = imatrix;
    const loaded_active = try activeBound(limit, reserve + budget.carried);
    const hidden = if (opts.hidden_out.len > 0) try hidden_capture.Writer.open(a, io, opts.hidden_out, cfg.num_hidden_layers, hiddenCaptureWidth(cfg)) else null;
    defer if (hidden) |w| w.close();
    var records: std.ArrayList(fixture_mod.PromptRecord) = .empty;
    defer {
        for (records.items) |r| r.deinit(a);
        records.deinit(a);
    }
    const row = try a.alloc(f32, cfg.vocab_size);
    defer a.free(row);
    var logits_dtype: ?mlx.mlx_dtype = null;
    var final_offset: usize = 0;
    if (ledger) |*l| {
        try l.capture(.{ .io = io, .s = s, .net = &net, .prompts = prompts.items, .inputs = inputs, .chunk = chunk, .batch = batch, .hidden = hidden, .imatrix = imatrix, .imatrix_windows = opts.imatrix_windows, .row = row, .limit = limit, .pause_file = opts.pause_file, .out = out }, &records, &logits_dtype);
        final_offset = inputs[inputs.len - 1].len;
    } else try windowMajor(a, io, s, &net, staging, prompts.items, inputs, chunk, opts.tokens, hidden, row, limit, &records, &logits_dtype, &final_offset);
    if (imatrix) |c| _ = try c.flush();
    if (ledger) |*l| l.dropImatrixStatesExcept(io, std.math.maxInt(usize));
    const elapsed = @as(f64, @floatFromInt(started.untilNow(io, .awake).nanoseconds)) / 1e9;
    try fixture_mod.writeBaseline(a, io, staging, .{ .rope = kld.ropeOf(cfg), .label = opts.label, .model = opts.model_dir, .run = opts.label, .kv_cache_format = "bf16", .inference_profile = "greedy-native-glm-streamed", .prompt_set = opts.prompts, .ssd_budget_gb = capture_budget >> 30, .tokens_per_prompt = opts.tokens, .top_k = opts.top_k, .elapsed_secs = elapsed }, records.items);
    var peak: usize = 0;
    var cached: usize = 0;
    try mlx.check(mlx.mlx_get_peak_memory(&peak));
    try mlx.check(mlx.mlx_get_cache_memory(&cached));
    const active = try activeBound(limit, 0);
    if (!std.mem.eql(u8, &config_sha, &try util.metadataHash(a, io, opts.model_dir, "config.json")) or
        !std.mem.eql(u8, &index_sha, &try util.metadataHash(a, io, opts.model_dir, "model.safetensors.index.json")) or
        !std.mem.eql(u8, &tokenizer_sha, &try util.metadataHash(a, io, opts.model_dir, "tokenizer.json"))) return error.NativeGlmTeacherSourceChanged;
    const final_shards = try auditHeaders(a, io, opts.model_dir, cfg, false);
    if (!std.mem.eql(u8, &headers.shard_stat_sha256, &final_shards.shard_stat_sha256)) return error.NativeGlmTeacherSourceChanged;
    try util.completeBaseline(a, io, staging, records.items.len, opts.tokens);
    if (cached != 0 or peak > limit) return error.GlmResidentBudgetExceeded;
    try util.json(a, io, staging, "identity.json", .{ .schema = "sushi-native-glm-capture-v1", .complete = true, .engine = "sushi-native-glm", .model = opts.model_dir, .source_storage = "indexed BF16/F32 trunk; individual BF16 experts, as stored", .config_sha256 = &config_sha, .index_sha256 = &index_sha, .tokenizer_sha256 = &tokenizer_sha, .kda_unary_modes = try @import("glm5_kda_fused.zig").unaryModes(s), .kda_body_dispatches = @import("glm5_kda_fused.zig").dispatchCount(), .kda_post_dispatches = @import("glm5_kda_fused.zig").postDispatchCount(), .kda_prework_dispatches = @import("glm5_kda_prework.zig").dispatchCount(), .trunk_header_audit = headers, .shard_stat_sha256 = &headers.shard_stat_sha256, .logits_dtype = @tagName(logits_dtype.?), .logits_export = "exact full-vocabulary little-endian float32", .vocab_size = cfg.vocab_size, .tokens_per_prompt = opts.tokens, .prompt_count = records.items.len, .prefix_chunk = chunk, .final_request_offset = final_offset, .kv_cache_format = "bf16", .kda_state_format = "float32", .dense_prefill = true, .synchronous_layers = true, .mtp = false, .dflash = false, .tf32 = false, .nax_arms = @import("glm5_model.zig").naxArms(), .reference_numerics = @import("glm5_model.zig").reference_numerics, .arm_dispatches = armDispatches(), .template = false, .prefix_reuse = false, .layer_major = opts.layer_major, .batch_windows = batch, .hidden_out = opts.hidden_out, .hidden_width = if (hidden != null) hiddenCaptureWidth(cfg) else 0, .stream_budget = budget, .stream_cache_slots = engine.plan.slots_per_layer, .stream_fill_bytes = engine.fill_bytes_total, .loaded_active_bytes = loaded_active, .active_bytes = active, .peak_bytes = peak, .memory_limit_bytes = limit, .wired_limit_bytes = limit, .allocator_cache_bytes = cached, .elapsed_seconds = elapsed });
    try util.json(a, io, staging, "progress.json", .{ .complete = true, .phase = "complete", .completed_prompts = records.items.len, .completed_rows = records.items.len * opts.tokens });
    try cwd.renamePreserve(staging, cwd, opts.out_dir, io);
    out.print("[kld] native GLM captured {d} prompts x {d} full-vocabulary rows into {s}\n", .{ records.items.len, opts.tokens, opts.out_dir });
}

/// One prompt after another: prefill chunks, then greedy rows; a hidden capture takes the prefill's boundaries.
fn windowMajor(a: std.mem.Allocator, io: std.Io, s: mlx.mlx_stream, net: *const forward.Model, staging: []const u8, prompts: []const fixture_mod.Prompt, inputs: []const []u32, chunk: usize, tokens: u32, hidden: ?*hidden_capture.Writer, row: []f32, limit: usize, records: *std.ArrayList(fixture_mod.PromptRecord), logits_dtype: *?mlx.mlx_dtype, final_offset: *usize) !void {
    var request = try forward.Request.init(a, net.layers.len);
    defer request.deinit();
    request.dense_prefill = true;
    request.prefill_async = false;
    request.decode_async = false;
    request.prefill_sync_layers = 1;
    const generated = try a.alloc(u32, tokens);
    defer a.free(generated);
    const Rows = struct {
        writer: *hidden_capture.Writer,
        s: mlx.mlx_stream,
        fn append(ctx: *anyopaque, boundary: usize, rows: Arr) anyerror!void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            _ = try self.writer.appendRows(self.s, boundary, rows, null);
        }
    };
    for (prompts, inputs, 0..) |p, ids, index| {
        request.reset();
        var writer = try fixture_mod.PromptWriter.begin(a, io, staging, index, p.id);
        defer writer.deinit();
        var rows: Rows = undefined;
        if (hidden) |w| {
            rows = .{ .writer = w, .s = s };
            request.boundaries = .{ .ctx = &rows, .append = Rows.append };
        }
        defer request.boundaries = null;
        var logits = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(logits);
        var cursor: usize = 0;
        while (cursor < ids.len) {
            const end = @min(ids.len, cursor + chunk);
            const input = mlx.mlx_array_new_data(ids[cursor..end].ptr, &.{ 1, @intCast(end - cursor) }, 2, .uint32);
            defer _ = mlx.mlx_array_free(input);
            const next = try net.forwardLast(&request, input, true);
            _ = mlx.mlx_array_free(logits);
            logits = next;
            try mlx.check(mlx.mlx_array_eval(logits));
            _ = try activeBound(limit, 0);
            cursor = end;
            try util.json(a, io, staging, "progress.json", .{ .complete = false, .phase = "prefill", .prompt = p.id, .prefill_tokens = cursor, .completed_rows = 0 });
        }
        request.boundaries = null;
        if (hidden) |w| try w.appendTokens(ids);
        for (generated, 0..) |*chosen, step| {
            const dtype = try exportRow(s, logits, row);
            if (logits_dtype.*) |prior| {
                if (prior != dtype) return error.NativeGlmTeacherLogitsDtypeChanged;
            } else logits_dtype.* = dtype;
            chosen.* = util.greedy(row);
            try writer.appendRow(row, chosen.*);
            _ = try activeBound(limit, 0);
            try util.json(a, io, staging, "progress.json", .{ .complete = false, .phase = "capture", .prompt = p.id, .completed_prompts = index, .completed_rows = step + 1, .total_rows = tokens, .request_offset = request.offset });
            if (step + 1 == generated.len) break;
            const input = mlx.mlx_array_new_data(chosen, &.{ 1, 1 }, 2, .uint32);
            defer _ = mlx.mlx_array_free(input);
            const next = try net.forwardLast(&request, input, true);
            _ = mlx.mlx_array_free(logits);
            logits = next;
        }
        if (writer.rows != tokens or request.offset != ids.len + tokens - 1) return error.NativeGlmTeacherRowCountMismatch;
        final_offset.* = request.offset;
        const record = try writer.finish(p.text, p.text, ids, generated);
        errdefer record.deinit(a);
        try records.append(a, record);
    }
}

test "GLM native KLD capture rejects lossy options" {
    const cfg = model.ModelConfig{ .model_type = "glm5_next", .expert_layout = .bf16_individual };
    var opts = kld.Options{ .command = .capture, .no_template = true, .tokens = 512, .ssd_budget_bytes = 100 << 30 };
    opts.mtp = true;
    try std.testing.expectError(error.NativeGlmTeacherRequiresLosslessStreaming, accepts(&cfg, opts));
    opts.mtp = false;
    opts.pick_tolerance = 0.3;
    try std.testing.expectError(error.NativeGlmTeacherRequiresLosslessStreaming, accepts(&cfg, opts));
    opts.pick_tolerance = 0;
    // A wired margin is refused where one is given and is not zero; an omitted flag gives none.
    opts.wired_margin_bytes = 0;
    try std.testing.expect(try accepts(&cfg, opts));
    opts.wired_margin_bytes = 1 << 30;
    try std.testing.expectError(error.NativeGlmTeacherRequiresLosslessStreaming, accepts(&cfg, opts));
    opts.wired_margin_bytes = null;
    opts.kv_quant_config = @import("../trunk.zig").KVQuantConfig.affine(8);
    try std.testing.expectError(error.NativeGlmTeacherRequiresLosslessStreaming, accepts(&cfg, opts));
    opts.command = .compare;
    try std.testing.expect(!try accepts(&cfg, opts));
}

test "GLM native KLD capture CPU header audit refuses nonteacher storage" {
    const a = std.testing.allocator;
    for ([_][]const u8{ "BF16", "F32", "F16", "U16", "F8_E4M3" }) |dtype| {
        const raw = try std.fmt.allocPrint(a, "{{\"dtype\":\"{s}\",\"shape\":[2],\"data_offsets\":[0,{d}]}}", .{ dtype, if (std.mem.eql(u8, dtype, "F32")) @as(u8, 8) else 4 });
        defer a.free(raw);
        const parsed = try std.json.parseFromSlice(std.json.Value, a, raw, .{});
        defer parsed.deinit();
        var audit: HeaderAudit = .{};
        if (std.mem.eql(u8, dtype, "BF16") or std.mem.eql(u8, dtype, "F32")) {
            try auditTensor(parsed.value, false, 64, 8, &audit);
            try std.testing.expect(audit.trunk_bytes == 4 or audit.trunk_bytes == 8);
        } else try std.testing.expectError(error.NativeGlmTeacherUnsupportedDtype, auditTensor(parsed.value, false, 64, 8, &audit));
        if (std.mem.eql(u8, dtype, "BF16")) {
            try auditTensor(parsed.value, true, 64, 8, &audit);
            try std.testing.expectEqual(@as(usize, 1), audit.expert_bf16);
        } else try std.testing.expectError(error.NativeGlmTeacherUnsupportedDtype, auditTensor(parsed.value, true, 64, 8, &audit));
    }
    try std.testing.expect(!textKey("model.language_model.layers.40.mlp.gate.weight", 40));
    try std.testing.expect(!textKey("model.language_model.mtp.weight", 40));
    try std.testing.expect(!textKey("model.visual.weight", 40));
}

test "GLM native KLD capture CPU exact logits export and greedy full vocabulary" {
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const bits = [_]u16{ 0xbf80, 0x3f80, 0x4080, 0x4080, 0x0001 };
    const x = mlx.mlx_array_new_data(&bits, &.{ 1, 1, 5 }, 3, .bfloat16);
    defer _ = mlx.mlx_array_free(x);
    var row: [5]f32 = undefined;
    try std.testing.expectEqual(mlx.mlx_dtype.bfloat16, try exportRow(s, x, &row));
    for (bits, row) |b, f| try std.testing.expectEqual(@as(u32, b) << 16, @as(u32, @bitCast(f)));
    try std.testing.expectEqual(@as(u32, 2), util.greedy(&row));
    const half = [_]f16{ 1, 2 };
    const y = mlx.mlx_array_new_data(&half, &.{ 1, 1, 2 }, 3, .float16);
    defer _ = mlx.mlx_array_free(y);
    try std.testing.expectError(error.NativeGlmTeacherUnsupportedLogits, exportRow(s, y, row[0..2]));
}

test "GLM native KLD capture CPU rejects zero norm logits" {
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const data = [_]f32{ 0, 0 };
    const x = mlx.mlx_array_new_data(&data, &.{ 1, 1, 2 }, 3, .float32);
    defer _ = mlx.mlx_array_free(x);
    var row: [2]f32 = undefined;
    try std.testing.expectError(error.NativeGlmTeacherZeroNormLogits, exportRow(s, x, &row));
}

test "GLM teacher capture takes the NAX arms on a NAX GPU and the reference arms without one" {
    const a = std.testing.allocator;
    const base = @import("glm5_model.zig");
    const saved = if (std.c.getenv("MLX_ENABLE_TF32")) |value| try a.dupeSentinel(u8, std.mem.span(value), 0) else null;
    defer {
        if (saved) |value| {
            _ = setenv("MLX_ENABLE_TF32", value, 1);
            a.free(value);
        } else _ = unsetenv("MLX_ENABLE_TF32");
        base.leaveTeacher();
    }
    for ([_]?bool{ null, false }) |nax| {
        const forced = @import("sushi_exl3").device.forceMatrix(nax);
        defer forced.end();
        _ = unsetenv("MLX_ENABLE_TF32");
        try std.testing.expect(!base.teacher);
        try teacherEnvironment();
        try std.testing.expect(base.teacher);
        try std.testing.expectEqual(!base.naxArms(), base.reference_numerics);
        try std.testing.expectEqualStrings("0", std.mem.span(std.c.getenv("MLX_ENABLE_TF32").?));
        const arms = [_]bool{
            @import("glm5_hc_prefill.zig").enabled(),
            @import("glm5_hc_collapse_simd32.zig").enabled(),
            @import("glm5_kda_prefill_cluster.zig").enabled(),
            @import("glm5_attention_nax_packed.zig").enabled(),
            @import("glm5_indexpool_nax.zig").enabled(),
            @import("glm5_attention_decode_batch.zig").enabled(),
        };
        for (arms) |on| try std.testing.expectEqual(base.naxArms(), on);
        base.leaveTeacher();
        try std.testing.expect(!base.teacher and !base.reference_numerics);
    }
    _ = setenv("MLX_ENABLE_TF32", "1", 1);
    try std.testing.expectError(error.NativeGlmTeacherRequiresTf32Off, teacherEnvironment());
}

test "GLM KLD capture sends a pack to the generic student reference, at a BF16 latent only" {
    var cfg = model.ModelConfig{ .model_type = "glm5_next", .expert_layout = .exl3_k4 };
    const kv = @import("../kv_quant.zig").KVQuantConfig;
    var opts = kld.Options{ .command = .capture, .no_template = true, .tokens = 256 };
    try std.testing.expect(!(try accepts(&cfg, opts)));
    for ([_]kv{ kv.affine(4), kv.affine(6), kv.affine(8) }) |quant| {
        opts.kv_quant_config = quant;
        try std.testing.expectError(error.GlmStudentReferenceNeedsBf16Latent, accepts(&cfg, opts));
    }
    opts.command = .compare;
    try std.testing.expect(!(try accepts(&cfg, opts)));
    cfg.expert_layout = .fp8_individual;
    try std.testing.expect(!(try accepts(&cfg, opts)));
    opts.command = .capture;
    opts.kv_quant_config = .dense;
    try std.testing.expectError(error.NativeGlmTeacherRequiresLosslessStreaming, accepts(&cfg, opts));
    cfg.expert_layout = .bf16_individual;
    opts = .{ .command = .capture, .no_template = true, .tokens = 256 };
    try std.testing.expectError(error.NativeGlmTeacherRequiresLosslessStreaming, accepts(&cfg, opts));
    opts.ssd_budget_bytes = 100 << 30;
    try std.testing.expect(try accepts(&cfg, opts));
}

test "GLM native KLD capture refuses a kv8 latent cache" {
    const cfg = model.ModelConfig{ .model_type = "glm5_next", .expert_layout = .bf16_individual };
    const opts = kld.Options{ .command = .capture, .no_template = true, .tokens = 512, .ssd_budget_bytes = 100 << 30, .kv_quant_config = @import("../kv_quant.zig").KVQuantConfig.affine(8) };
    try std.testing.expectError(error.NativeGlmTeacherRequiresLosslessStreaming, accepts(&cfg, opts));
}

test "GLM layer-major CPU disk bill counts every boundary row, token id and logits row still to write" {
    // The first tune portion plus the held-out windows: 550 windows of 500 tokens, 46 boundaries of four 4096 streams.
    try std.testing.expectEqual(@as(u64, 414_857_036_000), layerMajorDiskBytes(275_000, 550, 46, 16384, 154880));
    try std.testing.expectEqual(@as(u64, 550 * 154880 * 4), layerMajorDiskBytes(275_000, 550, 0, 0, 154880) - 275_000 * 4);
}

test "GLM layer-major capture CPU flags: one row per window, native teacher only" {
    const t = std.testing;
    const opts = try kld.parseArgs(&.{ "capture", "--model", "/m", "--prompts", "/p.jsonl", "--out", "/o", "--tokens", "1", "--no-template", "--layer-major", "--batch-windows", "4", "--pause-file", "/pause" });
    try t.expect(opts.layer_major);
    try t.expectEqual(@as(u32, 4), opts.batch_windows);
    try t.expectEqualStrings("/pause", opts.pause_file);
    try t.expectError(error.LayerMajorFlagWithoutLayerMajor, kld.parseArgs(&.{ "capture", "--model", "/m", "--prompts", "/p", "--out", "/o", "--batch-windows", "4" }));
    const cut = try kld.parseArgs(&.{ "capture", "--model", "/m", "--prompts", "/p.jsonl", "--out", "/o", "--tokens", "1", "--no-template", "--layer-major", "--imatrix-windows", "12" });
    try t.expectEqual(@as(u32, 12), cut.imatrix_windows);
    try t.expectError(error.LayerMajorFlagWithoutLayerMajor, kld.parseArgs(&.{ "capture", "--model", "/m", "--prompts", "/p", "--out", "/o", "--imatrix-windows", "12" }));
    const cfg = model.ModelConfig{ .model_type = "glm5_next", .expert_layout = .bf16_individual };
    var teacher = kld.Options{ .command = .capture, .no_template = true, .tokens = 1, .ssd_budget_bytes = 100 << 30, .layer_major = true, .hidden_out = "/h" };
    try t.expect(try accepts(&cfg, teacher));
    teacher.tokens = 2;
    try t.expectError(error.GlmLayerMajorNeedsOneRow, accepts(&cfg, teacher));
}

/// Test-only: the number of boundary appends a layer-major capture makes before it fails as if killed.
var interrupt_boundaries_for_test: ?usize = null;
var reserve_floor_for_test: u64 = 8 << 30;

/// A tiny GLM BF16 checkpoint and seven token-id windows of different lengths, under one temporary root.
const TinyCapture = struct {
    tmp: std.testing.TmpDir,
    root: []const u8,
    model: []const u8,
    prompts: []const u8,
    arena: std.heap.ArenaAllocator,

    fn init(a: std.mem.Allocator) !TinyCapture {
        var self = TinyCapture{ .tmp = std.testing.tmpDir(.{}), .root = "", .model = "", .prompts = "", .arena = .init(a) };
        errdefer self.deinit();
        const arena = self.arena.allocator();
        var buf: [std.fs.max_path_bytes]u8 = undefined;
        self.root = try arena.dupe(u8, buf[0..try self.tmp.dir.realPath(std.testing.io, &buf)]);
        try self.tmp.dir.createDirPath(std.testing.io, "model");
        var model_dir = try self.tmp.dir.openDir(std.testing.io, "model", .{});
        defer model_dir.close(std.testing.io);
        try @import("glm_stream_fixture.zig").writeCheckpoint(a, model_dir, 0x61a7);
        self.model = try std.fmt.allocPrint(arena, "{s}/model", .{self.root});
        var lines: std.ArrayList(u8) = .empty;
        var prng = std.Random.DefaultPrng.init(3);
        for ([_]usize{ 9, 13, 5, 12, 10, 7, 11 }, 0..) |n, w| {
            try lines.print(arena, "{{\"id\":\"w{d:0>5}\",\"prompt_ids\":[", .{w});
            for (0..n) |i| try lines.print(arena, "{s}{d}", .{ if (i == 0) "" else ",", prng.random().uintLessThan(u32, 16) });
            try lines.appendSlice(arena, "]}\n");
        }
        try self.tmp.dir.writeFile(std.testing.io, .{ .sub_path = "windows.jsonl", .data = lines.items });
        self.prompts = try std.fmt.allocPrint(arena, "{s}/windows.jsonl", .{self.root});
        return self;
    }
    fn deinit(self: *TinyCapture) void {
        self.arena.deinit();
        self.tmp.cleanup();
    }
    fn opts(self: *TinyCapture, name: []const u8, batch: u32) !kld.Options {
        const arena = self.arena.allocator();
        return .{
            .command = .capture,
            .model_dir = self.model,
            .prompts = self.prompts,
            .out_dir = try std.fmt.allocPrint(arena, "{s}/{s}", .{ self.root, name }),
            .hidden_out = try std.fmt.allocPrint(arena, "{s}/{s}-hidden", .{ self.root, name }),
            .tokens = 1,
            .no_template = true,
            .ssd_budget_bytes = (1 << 30) + (256 << 20),
            .label = "tiny",
            .layer_major = batch != 0,
            .batch_windows = batch,
        };
    }
    fn capture(self: *TinyCapture, a: std.mem.Allocator, opts_value: kld.Options) !void {
        _ = self;
        var out = kld.Out{ .silent = true };
        defer @import("glm5_model.zig").leaveTeacher();
        // The tiny checkpoint needs no production-sized floor; all computed bills and Metal limits still apply.
        const prior = reserve_floor_for_test;
        reserve_floor_for_test = 128 << 20;
        defer reserve_floor_for_test = prior;
        if (!try tryRun(a, std.testing.io, opts_value, &out)) return error.NativeGlmCaptureNotTaken;
    }
    fn read(self: *TinyCapture, sub: []const u8) ![]u8 {
        return self.tmp.dir.readFileAlloc(std.testing.io, sub, self.arena.allocator(), .limited(64 << 20));
    }
    /// Every fixture and boundary byte the two captures wrote, the baseline apart from its wall time.
    fn expectSame(self: *TinyCapture, want: []const u8, got: []const u8) !void {
        const arena = self.arena.allocator();
        for (0..7) |w| for ([_][]const u8{ "logits.f32", "generated_tokens.txt", "prompt_tokens.txt", "id.txt" }) |leaf| {
            const sub = try std.fmt.allocPrint(arena, "prompts/{d:0>2}_w{d:0>5}/{s}", .{ w, w, leaf });
            try std.testing.expectEqualSlices(u8, try self.read(try std.fmt.allocPrint(arena, "{s}/{s}", .{ want, sub })), try self.read(try std.fmt.allocPrint(arena, "{s}/{s}", .{ got, sub })));
        };
        for (0..@import("glm_stream_fixture.zig").Tiny.layers + 2) |b| {
            const leaf = if (b == 0) try arena.dupe(u8, "tokens.bin") else try std.fmt.allocPrint(arena, "boundary-{d:0>2}.bin", .{b - 1});
            const bytes = try self.read(try std.fmt.allocPrint(arena, "{s}-hidden/{s}", .{ want, leaf }));
            try std.testing.expect(bytes.len > 0);
            try std.testing.expectEqualSlices(u8, bytes, try self.read(try std.fmt.allocPrint(arena, "{s}-hidden/{s}", .{ got, leaf })));
        }
        var lines = [2]std.ArrayList(u8){ .empty, .empty };
        for ([_][]const u8{ want, got }, &lines) |name, *kept| {
            var it = std.mem.splitScalar(u8, try self.read(try std.fmt.allocPrint(arena, "{s}/baseline.json", .{name})), '\n');
            while (it.next()) |line| if (std.mem.indexOf(u8, line, "\"elapsed_secs\"") == null and std.mem.indexOf(u8, line, "\"label\"") == null) try kept.appendSlice(arena, line);
        }
        try std.testing.expectEqualStrings(lines[0].items, lines[1].items);
    }
};

test "GLM native teacher refuses a budget above Metal's recommended working set" {
    try mlx.requireGpu();
    const a = std.testing.allocator;
    var tiny = try TinyCapture.init(a);
    defer tiny.deinit();
    var opts = try tiny.opts("above-wired", 0);
    opts.ssd_budget_bytes = @max(@as(u64, 10) << 30, @as(u64, mlx.maxRecommendedWorkingSet()) + 1);
    var out = kld.Out{ .silent = true };
    defer @import("glm5_model.zig").leaveTeacher();
    try std.testing.expectError(error.InvalidGlmWiredLimit, tryRun(a, std.testing.io, opts, &out));
}

test "GLM layer-major capture writes window-major's fixture and boundaries byte for byte, across batches and a resume" {
    try mlx.requireGpu();
    const a = std.testing.allocator;
    var tiny = try TinyCapture.init(a);
    defer tiny.deinit();
    try tiny.capture(a, try tiny.opts("window-major", 0));
    try tiny.capture(a, try tiny.opts("batch2", 2));
    try tiny.expectSame("window-major", "batch2");
    try tiny.capture(a, try tiny.opts("batch3", 3));
    try tiny.expectSame("window-major", "batch3");

    // Interrupted in the middle of its second batch (each window appends six boundaries per batch),
    // then resumed with another batch size.
    interrupt_boundaries_for_test = 3 * 6 + 8;
    try std.testing.expectError(error.TestInterrupted, tiny.capture(a, try tiny.opts("resumed", 3)));
    interrupt_boundaries_for_test = null;
    var it = std.mem.splitScalar(u8, std.mem.trimEnd(u8, try tiny.read("resumed.partial/windows.jsonl"), "\n"), '\n');
    var committed: usize = 0;
    while (it.next()) |_| committed += 1;
    try std.testing.expectEqual(@as(usize, 3), committed);
    try tiny.capture(a, try tiny.opts("resumed", 2));
    try tiny.expectSame("window-major", "resumed");
}

/// An imatrix file's F32 entries by name (safetensors: u64 header length, JSON header, data).
fn imatrixEntry(a: std.mem.Allocator, bytes: []const u8, name: []const u8) ![]f32 {
    const header_len: usize = @intCast(std.mem.readInt(u64, bytes[0..8], .little));
    const parsed = try std.json.parseFromSlice(std.json.Value, a, bytes[8 .. 8 + header_len], .{});
    defer parsed.deinit();
    const entry = (parsed.value.object.get(name) orelse return error.ImatrixEntryMissing).object;
    try std.testing.expectEqualStrings("F32", entry.get("dtype").?.string);
    const range = entry.get("data_offsets").?.array.items;
    const data = bytes[8 + header_len + @as(usize, @intCast(range[0].integer)) ..][0..@as(usize, @intCast(range[1].integer - range[0].integer))];
    const out = try a.alloc(f32, data.len / 4);
    for (out, 0..) |*v, i| v.* = @bitCast(std.mem.readInt(u32, data[i * 4 ..][0..4], .little));
    return out;
}

/// Every MoE layer's rows sum to tokens x top_k, and `got` matches `want` entry by entry.
fn expectImatrixMatches(tiny: *TinyCapture, cfg: *const model.ModelConfig, tokens: f32, want_name: []const u8, got_name: []const u8) !void {
    const arena = tiny.arena.allocator();
    const want_bytes = try tiny.read(want_name);
    const got_bytes = try tiny.read(got_name);
    for (cfg.first_k_dense_replace..cfg.num_hidden_layers) |layer| {
        for ([_][]const u8{ "gate_up_proj.rows", "gate_up_proj", "down_proj" }) |leaf| {
            const key = try std.fmt.allocPrint(arena, "model.language_model.layers.{d}.mlp.experts.{s}", .{ layer, leaf });
            const want = try imatrixEntry(arena, want_bytes, key);
            const got = try imatrixEntry(arena, got_bytes, key);
            try std.testing.expectEqual(want.len, got.len);
            if (std.mem.endsWith(u8, leaf, ".rows")) {
                var total: f32 = 0;
                for (got) |v| total += v;
                try std.testing.expectEqual(tokens * @as(f32, @floatFromInt(cfg.num_experts_per_tok)), total);
            }
            for (want, got) |w, g| try std.testing.expectApproxEqRel(w, g, 1e-4);
        }
    }
}

test "GLM capture writes an imatrix whose counts reconcile, that batches leave alone and that moves no forward byte" {
    try mlx.requireGpu();
    const a = std.testing.allocator;
    var tiny = try TinyCapture.init(a);
    defer tiny.deinit();
    const arena = tiny.arena.allocator();
    var cfg = try model_parse.parseConfig(std.testing.io, a, tiny.model);
    defer cfg.deinit(a);
    const names = [_][]const u8{ "plain", "wm", "b2", "b3" };
    const batches = [_]u32{ 2, 0, 2, 3 };
    for (names, batches) |name, batch| {
        var o = try tiny.opts(name, batch);
        if (!std.mem.eql(u8, name, "plain")) o.imatrix_out = try std.fmt.allocPrint(arena, "{s}/{s}.imatrix.safetensors", .{ tiny.root, name });
        try tiny.capture(a, o);
    }
    try tiny.expectSame("plain", "wm");
    try tiny.expectSame("plain", "b2");
    try expectImatrixMatches(&tiny, &cfg, 67, "wm.imatrix.safetensors", "wm.imatrix.safetensors");
    try expectImatrixMatches(&tiny, &cfg, 67, "wm.imatrix.safetensors", "b2.imatrix.safetensors");
    try expectImatrixMatches(&tiny, &cfg, 67, "wm.imatrix.safetensors", "b3.imatrix.safetensors");
}

test "GLM layer-major resume carries the imatrix across an interruption and a new batch size" {
    try mlx.requireGpu();
    const a = std.testing.allocator;
    var tiny = try TinyCapture.init(a);
    defer tiny.deinit();
    const arena = tiny.arena.allocator();
    var cfg = try model_parse.parseConfig(std.testing.io, a, tiny.model);
    defer cfg.deinit(a);
    var whole = try tiny.opts("whole", 3);
    whole.imatrix_out = try std.fmt.allocPrint(arena, "{s}/whole.imatrix.safetensors", .{tiny.root});
    try tiny.capture(a, whole);
    try std.testing.expectError(error.FileNotFound, tiny.tmp.dir.access(std.testing.io, "whole/imatrix-7.safetensors", .{}));
    var broken = try tiny.opts("resumed", 3);
    broken.imatrix_out = try std.fmt.allocPrint(arena, "{s}/resumed.imatrix.safetensors", .{tiny.root});
    interrupt_boundaries_for_test = 3 * 6 + 8;
    try std.testing.expectError(error.TestInterrupted, tiny.capture(a, broken));
    interrupt_boundaries_for_test = null;
    var again = try tiny.opts("resumed", 2);
    again.imatrix_out = broken.imatrix_out;
    try tiny.capture(a, again);
    try expectImatrixMatches(&tiny, &cfg, 67, "whole.imatrix.safetensors", "resumed.imatrix.safetensors");
}

test "GLM layer-major imatrix covers only the first N windows, across batches and a resume" {
    try mlx.requireGpu();
    const a = std.testing.allocator;
    var tiny = try TinyCapture.init(a);
    defer tiny.deinit();
    const arena = tiny.arena.allocator();
    var cfg = try model_parse.parseConfig(std.testing.io, a, tiny.model);
    defer cfg.deinit(a);
    // Windows 0..3 hold 9 + 13 + 5 + 12 = 39 tokens; the batch of three must stop at the cutoff.
    var all = try tiny.opts("all-wm", 0);
    all.imatrix_out = try std.fmt.allocPrint(arena, "{s}/all-wm.imatrix.safetensors", .{tiny.root});
    all.imatrix_windows = 4;
    try std.testing.expectError(error.ImatrixWindowsNeedLayerMajor, tiny.capture(a, all));
    var cut = try tiny.opts("cut", 3);
    cut.imatrix_out = try std.fmt.allocPrint(arena, "{s}/cut.imatrix.safetensors", .{tiny.root});
    cut.imatrix_windows = 4;
    try tiny.capture(a, cut);
    const plain = try tiny.opts("plain", 3);
    try tiny.capture(a, plain);
    try tiny.expectSame("plain", "cut");
    try expectImatrixMatches(&tiny, &cfg, 39, "cut.imatrix.safetensors", "cut.imatrix.safetensors");
    var broken = try tiny.opts("resumed", 3);
    broken.imatrix_out = try std.fmt.allocPrint(arena, "{s}/resumed.imatrix.safetensors", .{tiny.root});
    broken.imatrix_windows = 4;
    interrupt_boundaries_for_test = 5 * 6 + 8;
    try std.testing.expectError(error.TestInterrupted, tiny.capture(a, broken));
    interrupt_boundaries_for_test = null;
    broken.batch_windows = 2;
    try tiny.capture(a, broken);
    try expectImatrixMatches(&tiny, &cfg, 39, "cut.imatrix.safetensors", "resumed.imatrix.safetensors");
}

test "GLM layer-major resume refuses an imatrix capture whose committed sums are gone" {
    try mlx.requireGpu();
    const a = std.testing.allocator;
    var tiny = try TinyCapture.init(a);
    defer tiny.deinit();
    var o = try tiny.opts("run", 3);
    o.imatrix_out = try std.fmt.allocPrint(tiny.arena.allocator(), "{s}/run.imatrix.safetensors", .{tiny.root});
    interrupt_boundaries_for_test = 3 * 6 + 8;
    try std.testing.expectError(error.TestInterrupted, tiny.capture(a, o));
    interrupt_boundaries_for_test = null;
    try tiny.tmp.dir.deleteFile(std.testing.io, "run.partial/imatrix-3.safetensors");
    try std.testing.expectError(error.GlmLayerMajorImatrixStateMissing, tiny.capture(a, o));
}

test "GLM capture identity records whether the NAX arms were on and what each dispatched" {
    try mlx.requireGpu();
    const a = std.testing.allocator;
    var tiny = try TinyCapture.init(a);
    defer tiny.deinit();
    try tiny.capture(a, try tiny.opts("identity", 0));
    const parsed = try std.json.parseFromSlice(std.json.Value, a, try tiny.read("identity/identity.json"), .{});
    defer parsed.deinit();
    const nax = @import("glm5_model.zig").naxArms();
    try std.testing.expectEqual(nax, parsed.value.object.get("nax_arms").?.bool);
    try std.testing.expectEqual(!nax, parsed.value.object.get("reference_numerics").?.bool);
    const arms = parsed.value.object.get("arm_dispatches").?.object;
    for ([_][]const u8{ "hc_prefill", "hc_collapse_simd32", "kda_value_rows", "kda_prefill_cluster", "mla_head_batch", "packed_attention", "index_scores_nax", "decode_b1" }) |name| {
        try std.testing.expect(arms.get(name).? == .integer);
    }
}

test "GLM layer-major resume refuses a changed committed window or a different run" {
    try mlx.requireGpu();
    const a = std.testing.allocator;
    var tiny = try TinyCapture.init(a);
    defer tiny.deinit();
    interrupt_boundaries_for_test = 2 * 6 + 3;
    try std.testing.expectError(error.TestInterrupted, tiny.capture(a, try tiny.opts("run", 2)));
    interrupt_boundaries_for_test = null;
    var other = try tiny.opts("run", 2);
    other.label = "another";
    try std.testing.expectError(error.GlmLayerMajorResumeMismatch, tiny.capture(a, other));
    // Flip one bit in the first window's rows of one boundary.
    const path = try std.fmt.allocPrint(tiny.arena.allocator(), "{s}/run-hidden/boundary-03.bin", .{tiny.root});
    const bytes = try tiny.read("run-hidden/boundary-03.bin");
    bytes[17] ^= 1;
    try std.Io.Dir.cwd().writeFile(std.testing.io, .{ .sub_path = path, .data = bytes });
    try std.testing.expectError(error.GlmLayerMajorWindowChanged, tiny.capture(a, try tiny.opts("run", 2)));
}

test "GLM layer-major resume refuses a mutated, deleted or truncated committed token file" {
    try mlx.requireGpu();
    const a = std.testing.allocator;
    var tiny = try TinyCapture.init(a);
    defer tiny.deinit();
    interrupt_boundaries_for_test = 2 * 6 + 3;
    try std.testing.expectError(error.TestInterrupted, tiny.capture(a, try tiny.opts("run", 2)));
    interrupt_boundaries_for_test = null;
    const arena = tiny.arena.allocator();
    for ([_][]const u8{ "prompt_tokens.txt", "generated_tokens.txt" }) |leaf| {
        const sub = try std.fmt.allocPrint(arena, "run.partial/prompts/01_w00001/{s}", .{leaf});
        const path = try std.fmt.allocPrint(arena, "{s}/{s}", .{ tiny.root, sub });
        const original = try tiny.read(sub);
        try std.testing.expect(original.len > 0);
        const altered = try arena.dupe(u8, original);
        altered[0] = if (altered[0] == '9') '8' else altered[0] + 1;
        for ([_][]const u8{ altered, original[0 .. original.len - 1], "" }) |body| {
            try std.Io.Dir.cwd().writeFile(std.testing.io, .{ .sub_path = path, .data = body });
            try std.testing.expectError(error.GlmLayerMajorWindowChanged, tiny.capture(a, try tiny.opts("run", 2)));
        }
        try std.Io.Dir.cwd().deleteFile(std.testing.io, path);
        try std.testing.expectError(error.GlmLayerMajorWindowChanged, tiny.capture(a, try tiny.opts("run", 2)));
        try std.Io.Dir.cwd().writeFile(std.testing.io, .{ .sub_path = path, .data = original });
    }
    try tiny.capture(a, try tiny.opts("run", 2));
    try tiny.capture(a, try tiny.opts("window-major", 0));
    try tiny.expectSame("window-major", "run");
}

test "GLM layer-major capture interrupted inside its first batch resumes to the uninterrupted bytes" {
    try mlx.requireGpu();
    const a = std.testing.allocator;
    var tiny = try TinyCapture.init(a);
    defer tiny.deinit();
    try tiny.capture(a, try tiny.opts("window-major", 0));
    interrupt_boundaries_for_test = 3 + 5;
    try std.testing.expectError(error.TestInterrupted, tiny.capture(a, try tiny.opts("resumed", 3)));
    interrupt_boundaries_for_test = null;
    try std.testing.expectEqual(@as(usize, 0), (try tiny.read("resumed.partial/windows.jsonl")).len);
    try std.testing.expect((try tiny.read("resumed-hidden/boundary-00.bin")).len > 0);
    try tiny.capture(a, try tiny.opts("resumed", 2));
    try tiny.expectSame("window-major", "resumed");
}

test "GLM layer-major capture refuses a hidden directory that already holds rows, and keeps refusing" {
    try mlx.requireGpu();
    const a = std.testing.allocator;
    var tiny = try TinyCapture.init(a);
    defer tiny.deinit();
    try tiny.tmp.dir.createDirPath(std.testing.io, "run-hidden");
    try tiny.tmp.dir.writeFile(std.testing.io, .{ .sub_path = "run-hidden/boundary-02.bin", .data = "stale" });
    for (0..2) |_| try std.testing.expectError(error.GlmLayerMajorHiddenNotEmpty, tiny.capture(a, try tiny.opts("run", 2)));
    try std.testing.expectEqualStrings("stale", try tiny.read("run-hidden/boundary-02.bin"));
}

test "GLM layer-major capture idles on its pause file and continues when it is removed" {
    try mlx.requireGpu();
    const a = std.testing.allocator;
    var tiny = try TinyCapture.init(a);
    defer tiny.deinit();
    var opts = try tiny.opts("paused", 4);
    opts.pause_file = try std.fmt.allocPrint(tiny.arena.allocator(), "{s}/pause", .{tiny.root});
    try tiny.tmp.dir.writeFile(std.testing.io, .{ .sub_path = "pause", .data = "" });
    const Release = struct {
        fn run(dir: std.Io.Dir, stop: *std.atomic.Value(bool)) void {
            while (!stop.load(.acquire)) {
                if (dir.access(std.testing.io, "pause.ack", .{})) |_| break else |_| {}
                var tick = std.c.timespec{ .sec = 0, .nsec = 10_000_000 };
                _ = std.c.nanosleep(&tick, null);
            }
            dir.deleteFile(std.testing.io, "pause") catch {};
        }
    };
    var stop = std.atomic.Value(bool).init(false);
    const thread = try std.Thread.spawn(.{}, Release.run, .{ tiny.tmp.dir, &stop });
    defer {
        stop.store(true, .release);
        thread.join();
    }
    try tiny.capture(a, opts);
    if (tiny.tmp.dir.access(std.testing.io, "pause.ack", .{})) |_| return error.TestUnexpectedResult else |_| {}
    try tiny.capture(a, try tiny.opts("window-major", 0));
    try tiny.expectSame("window-major", "paused");
}

test "kld: a GLM pack captures its BF16-latent reference in prompt chunks and compare scores kv8 against it" {
    try mlx.requireGpu();
    const allocator = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var metal: bool = false;
    mlx.check(mlx.mlx_metal_is_available(&metal)) catch return error.SkipZigTest;
    if (!metal) return error.SkipZigTest;
    const glm = @import("glm5_forward.zig");
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer_config.json", .data = "{}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer.json", .data =
        \\{"pre_tokenizer":{"type":"ByteLevel"},"model":{"type":"BPE",
        \\ "vocab":{"a":0,"b":1,"c":2,"d":3},"merges":[]}}
    });
    try tmp.dir.writeFile(io, .{ .sub_path = "prompts.jsonl", .data =
        \\{"id":"p0","prompt_ids":[1,3,0,2,2,1,3]}
        \\{"id":"p1","prompt_ids":[2,0,1]}
    });
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = try arena.dupe(u8, path_buf[0..try tmp.dir.realPath(io, &path_buf)]);

    var weights = model_weights.Weights.init(allocator);
    defer weights.deinit();
    var cfg = try glm.completeFixture(&weights);
    cfg.max_position_embeddings = 64;
    var loaded = kld.Loaded{ .allocator = allocator, .io = io, .config = cfg, .tok = try tokenizer_mod.loadTokenizer(io, allocator, root), .chat_config = undefined, .weights = undefined, .xfm = undefined };
    defer loaded.tok.deinit();
    loaded.xfm = try trunk_mod.Trunk.init(io, allocator, cfg, &weights);
    defer loaded.xfm.deinit();

    // Chunked prompt forwards continue one request exactly as the native model run in the same chunks.
    var reference = try glm.Model.load(allocator, cfg, &weights, loaded.xfm.s);
    defer reference.deinit();
    var request = try glm.Request.init(allocator, cfg.num_hidden_layers);
    defer request.deinit();
    request.dense_prefill = true;
    request.prefill_async = true;
    const ids = [_]u32{ 1, 3, 0, 2, 2, 1, 3 };
    try loaded.xfm.resetCache();
    var ctx = loaded.xfm.defaultCtx();
    const chunked = try kld.forwardPromptChunks(allocator, &loaded, &ctx, &ids, 3);
    defer _ = mlx.mlx_array_free(chunked);
    var expected = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(expected);
    for ([_][2]usize{ .{ 0, 3 }, .{ 3, 6 }, .{ 6, 7 } }) |r| {
        const part = mlx.mlx_array_new_data(ids[r[0]..r[1]].ptr, &[_]c_int{ 1, @intCast(r[1] - r[0]) }, 2, .uint32);
        defer _ = mlx.mlx_array_free(part);
        _ = mlx.mlx_array_free(expected);
        expected = try reference.forwardLast(&request, part, true);
    }
    var same = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(same);
    try mlx.check(mlx.mlx_array_equal(&same, chunked, expected, true, loaded.xfm.s));
    var equal = false;
    try mlx.check(mlx.mlx_array_item_bool(&equal, same));
    try testing.expect(equal);
    try testing.expectEqual(@as(usize, 7), glm5_state.ownRequestOf(&loaded.xfm).?.offset);

    var quiet: kld.Out = .{ .silent = true };
    const fixture = try std.fmt.allocPrint(arena, "{s}/reference", .{root});
    try kld.runCapture(io, allocator, &loaded, .{ .model_dir = root, .prompts = try std.fmt.allocPrint(arena, "{s}/prompts.jsonl", .{root}), .out_dir = fixture, .tokens = 4, .no_template = true }, &quiet);
    for ([_]trunk_mod.KVQuantConfig{ .dense, .affine(8), .affine(6) }) |kv| {
        // As `kld.loadModel` applies the flag to the loaded cache.
        if (kv.isQuant()) try loaded.xfm.cache.reinit(cfg.num_hidden_layers, kv);
        const json_path = try std.fmt.allocPrint(arena, "{s}/compare-{s}.json", .{ root, kld.kvCacheFormat(kv) });
        try kld.runCompare(io, allocator, &loaded, .{ .command = .compare, .model_dir = root, .fixture = fixture, .json_out = json_path, .kv_quant_config = kv }, &quiet);
        const text = try std.Io.Dir.cwd().readFileAlloc(io, json_path, arena, .limited(1 << 20));
        const parsed = try std.json.parseFromSlice(std.json.Value, arena, text, .{});
        const mean_kld = try util.jsonNumber(parsed.value.object.get("mean_kld").?);
        try testing.expectEqual(@as(f64, 8), try util.jsonNumber(parsed.value.object.get("positions").?));
        try testing.expect(std.math.isFinite(mean_kld));
        if (!kv.isQuant()) try testing.expectEqual(@as(f64, 0), mean_kld);
        try testing.expectEqual(@as(u8, if (kv.isQuant()) kv.bits else 0), glm5_state.ownRequestOf(&loaded.xfm).?.latent_bits);
    }
}

test "kld: GLM full-stream hidden capture retains chunked boundaries and native logits" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const io = testing.io;
    const glm = @import("glm5_forward.zig");
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = try arena.dupe(u8, path_buf[0..try tmp.dir.realPath(io, &path_buf)]);
    var weights = model_weights.Weights.init(a);
    defer weights.deinit();
    const cfg = try glm.routedFixture(&weights, 4);
    var loaded = kld.Loaded{ .allocator = a, .io = io, .config = cfg, .tok = undefined, .chat_config = undefined, .weights = undefined, .xfm = undefined };
    loaded.xfm = try trunk_mod.Trunk.init(io, a, cfg, &weights);
    defer loaded.xfm.deinit();
    const ids = [_]u32{ 1, 3, 0, 2, 2, 1, 3 };
    var ctx = loaded.xfm.defaultCtx();
    const expected = try kld.forwardPromptChunks(a, &loaded, &ctx, &ids, 3);
    defer _ = mlx.mlx_array_free(expected);
    try loaded.xfm.resetCache();
    const dir = try std.fmt.allocPrint(arena, "{s}/hidden", .{root});
    const writer = try hidden_capture.Writer.open(a, io, dir, cfg.num_hidden_layers, cfg.hidden_size * cfg.hc_count);
    defer writer.close();
    var capture_ctx = loaded.xfm.defaultCtx();
    const actual = try capturePromptChunks(a, &loaded, &capture_ctx, &ids, writer, 3);
    defer _ = mlx.mlx_array_free(actual);
    try mlx.check(mlx.mlx_array_eval(actual));
    try mlx.check(mlx.mlx_array_eval(expected));
    var same = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(same);
    try mlx.check(mlx.mlx_array_equal(&same, actual, expected, true, loaded.xfm.s));
    var equal = false;
    try mlx.check(mlx.mlx_array_item_bool(&equal, same));
    try testing.expect(equal);
    try writer.sync();
    for (0..cfg.num_hidden_layers + 1) |b| {
        const path = try std.fmt.allocPrint(arena, "hidden/boundary-{d:0>2}.bin", .{b});
        const bytes = try tmp.dir.readFileAlloc(io, path, arena, .limited(1 << 20));
        try testing.expectEqual(@as(usize, ids.len * cfg.hidden_size * cfg.hc_count * 2), bytes.len);
    }
    const tokens = try tmp.dir.readFileAlloc(io, "hidden/tokens.bin", arena, .limited(1 << 20));
    try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&ids), tokens);
    try testing.expect(glm5_state.ownRequestOf(&loaded.xfm).?.boundaries == null);
}

test "GLM layer-major CPU resume restores exact entropy_mean from entropy_bits and legacy logits.f32" {
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = path_buf[0..try tmp.dir.realPath(io, &path_buf)];

    const logits = [_]f32{ -1.25, 0.5, 2.75, 0.125, -0.75, 1.5, 0.0, 2.0 };
    const chosen: u32 = 2;
    var writer = try fixture_mod.PromptWriter.begin(a, io, root, 0, "w00000");
    defer writer.deinit();
    try writer.appendRow(&logits, chosen);
    const written = try writer.finish("t", "t", &.{ 1, 2, 3 }, &.{chosen});
    defer written.deinit(a);
    try testing.expect(written.entropy_mean > 0);

    var scratch: [logits.len]f32 = undefined;
    const with_bits = WindowRecord{
        .window = 0,
        .id = written.id,
        .dir = written.dir,
        .tokens = 3,
        .token_offset = 0,
        .chosen = chosen,
        .nll_bits = @bitCast(written.strict_nll_mean),
        .entropy_bits = @bitCast(written.entropy_mean),
        .logits_dtype = "float32",
        .ids_sha256 = "",
        .logits_sha256 = "",
        .hidden_sha256 = "",
    };
    const json_with = try std.json.Stringify.valueAlloc(a, with_bits, .{});
    defer a.free(json_with);
    const parsed_with = try std.json.parseFromSlice(WindowRecord, a, json_with, .{});
    defer parsed_with.deinit();
    try testing.expectEqual(@as(u64, @bitCast(written.entropy_mean)), @as(u64, @bitCast(try Ledger.restoredEntropy(a, io, root, parsed_with.value, &scratch))));

    // Legacy windows.jsonl line without `entropy_bits` still parses and recovers exact entropy from logits.f32.
    const legacy_json = try std.fmt.allocPrint(a, "{{\"window\":0,\"id\":\"{s}\",\"dir\":\"{s}\",\"tokens\":3,\"token_offset\":0,\"chosen\":{d},\"nll_bits\":{d},\"logits_dtype\":\"float32\",\"ids_sha256\":\"\",\"logits_sha256\":\"\",\"hidden_sha256\":\"\"}}", .{
        written.id,
        written.dir,
        chosen,
        @as(u64, @bitCast(written.strict_nll_mean)),
    });
    defer a.free(legacy_json);
    const parsed_legacy = try std.json.parseFromSlice(WindowRecord, a, legacy_json, .{});
    defer parsed_legacy.deinit();
    try testing.expect(parsed_legacy.value.entropy_bits == null);
    try testing.expectEqual(@as(u64, @bitCast(written.entropy_mean)), @as(u64, @bitCast(try Ledger.restoredEntropy(a, io, root, parsed_legacy.value, &scratch))));

    // High-bit u64 round-trips losslessly through std.json; negative and non-finite entropy_bits are rejected.
    var bad_bits = with_bits;
    bad_bits.entropy_bits = @bitCast(@as(f64, -1.0));
    const json_neg = try std.json.Stringify.valueAlloc(a, bad_bits, .{});
    defer a.free(json_neg);
    const parsed_neg = try std.json.parseFromSlice(WindowRecord, a, json_neg, .{});
    defer parsed_neg.deinit();
    try testing.expectEqual(@as(?u64, @bitCast(@as(f64, -1.0))), parsed_neg.value.entropy_bits);
    try testing.expectError(error.GlmLayerMajorLogCorrupt, Ledger.restoredEntropy(a, io, root, parsed_neg.value, &scratch));
    bad_bits.entropy_bits = @bitCast(std.math.nan(f64));
    try testing.expectError(error.GlmLayerMajorLogCorrupt, Ledger.restoredEntropy(a, io, root, bad_bits, &scratch));

    // Legacy fallback rejects out-of-range chosen, empty row, truncated/corrupt/missing logits.f32.
    var bad_legacy = parsed_legacy.value;
    try testing.expectError(error.GlmLayerMajorWindowChanged, Ledger.restoredEntropy(a, io, root, bad_legacy, &.{}));
    bad_legacy.chosen = logits.len;
    try testing.expectError(error.GlmLayerMajorWindowChanged, Ledger.restoredEntropy(a, io, root, bad_legacy, &scratch));
    const logits_path = try std.fmt.allocPrint(a, "{s}/{s}/logits.f32", .{ root, written.dir });
    defer a.free(logits_path);
    var nan_logits = logits;
    nan_logits[0] = std.math.nan(f32);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = logits_path, .data = std.mem.sliceAsBytes(&nan_logits) });
    try testing.expectError(error.GlmLayerMajorWindowChanged, Ledger.restoredEntropy(a, io, root, parsed_legacy.value, &scratch));
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = logits_path, .data = std.mem.sliceAsBytes(logits[0 .. logits.len - 1]) });
    try testing.expectError(error.GlmLayerMajorWindowChanged, Ledger.restoredEntropy(a, io, root, parsed_legacy.value, &scratch));
    try std.Io.Dir.cwd().deleteFile(io, logits_path);
    try testing.expectError(error.GlmLayerMajorWindowChanged, Ledger.restoredEntropy(a, io, root, parsed_legacy.value, &scratch));
}
