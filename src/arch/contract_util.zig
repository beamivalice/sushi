//! Shared test helpers for per-architecture Cooler contracts (`<arch>_contract.zig`).
const std = @import("std");
const mlx = @import("../tensor.zig");
const model_mod = @import("../model.zig");
const model_weights = @import("../model_weights.zig");
const Trunk = @import("../trunk.zig").Trunk;
const prefill_job = @import("../prefill_job.zig");
const generate = @import("../generate.zig");
const sampler = @import("../sampler.zig");
const drafter_rows = @import("../drafter_rows.zig");
const row_store = @import("../row_store.zig");
const Tokenizer = @import("../text_chat.zig").tokenizer.Tokenizer;

/// Configures a streamed expert test load on `config` with optional drafter head retention.
pub fn prepareStreamed(
    a: std.mem.Allocator,
    config: *model_mod.ModelConfig,
    dir: []const u8,
    ships_head: bool,
    cache_bytes: u64,
) !void {
    config.expert_streaming = true;
    config.stream_mtp_head = ships_head;
    config.expert_cache_bytes = cache_bytes;
    config.expert_source_dir = try a.dupe(u8, dir);
}

/// True when the pack uses trellis trunk weights with EXL3 K=4 experts (exact verify-row parity).
pub fn isTrellisK4(config: *const model_mod.ModelConfig) bool {
    return config.trunk_quant_rate != null and config.expert_layout == .trellis_k4;
}

/// Reads `oracle.safetensors`'s int32 `"ids"` tensor on CPU (capped to `max_len` when set),
/// falling back to `fallback_len` seeded ids drawn from `config.json`'s `text_config.vocab_size`.
pub fn oraclePrompt(
    a: std.mem.Allocator,
    dir: []const u8,
    max_len: ?usize,
    fallback_len: usize,
    seed: u64,
    missing_err: anyerror,
) ![]u32 {
    const path = try std.fmt.allocPrintSentinel(a, "{s}/oracle.safetensors", .{dir}, 0);
    defer a.free(path);
    const io = std.Io.Threaded.global_single_threaded.io();
    std.Io.Dir.cwd().access(io, path, .{}) catch return seededPrompt(a, dir, fallback_len, seed);
    const cpu = mlx.engine.stream();
    defer _ = mlx.mlx_stream_free(cpu);
    var w = model_weights.Weights.init(a);
    defer w.deinit();
    try model_weights.loadSafetensorsFile(a, &w, path.ptr, cpu, true);
    // Read as stored, with no op: the engine refuses an MLX stream while a test's held load stands.
    const ids = w.get("ids") orelse return missing_err;
    if (mlx.mlx_array_dtype(ids) != .int32) return missing_err;
    try mlx.check(mlx.mlx_array_eval(ids));
    const total: usize = @intCast(mlx.mlx_array_size(ids));
    const n: usize = if (max_len) |cap| blk: {
        if (total < cap) return missing_err;
        break :blk cap;
    } else total;
    const v = (mlx.mlx_array_data_int32(ids) orelse return error.HostRead)[0..n];
    const out = try a.alloc(u32, n);
    errdefer a.free(out);
    for (v, out) |x, *d| {
        if (x < 0) return missing_err;
        d.* = @intCast(x);
    }
    return out;
}

fn seededPrompt(a: std.mem.Allocator, dir: []const u8, len: usize, seed: u64) ![]u32 {
    const io = std.Io.Threaded.global_single_threaded.io();
    var d = try std.Io.Dir.openDirAbsolute(io, dir, .{});
    defer d.close(io);
    const raw = try d.readFileAlloc(io, "config.json", a, .limited(1 << 20));
    defer a.free(raw);
    const parsed = try std.json.parseFromSlice(struct { text_config: struct { vocab_size: u32 } }, a, raw, .{ .ignore_unknown_fields = true });
    defer parsed.deinit();
    const vocab = parsed.value.text_config.vocab_size;
    if (vocab <= 1) return error.InvalidVocabSize;
    const out = try a.alloc(u32, len);
    var r = std.Random.DefaultPrng.init(seed);
    for (out) |*id| id.* = r.random().uintLessThan(u32, vocab - 1) + 1;
    return out;
}

/// Counts tensors in `w` whose backing store is not inside a Cooler owned region.
pub fn weightsMapOutsideRegions(w: *const model_weights.Weights) !usize {
    var outside: usize = 0;
    var it = w.map.iterator();
    while (it.next()) |e| {
        try mlx.check(mlx.mlx_array_eval(e.value_ptr.*));
        if (!model_weights.ownsPointer(mlx.engine.storePointer(e.value_ptr.*))) outside += 1;
    }
    return outside;
}

pub fn drafterDiagForDepth(depth: u32) drafter_rows.Diag {
    return if (depth == 0) .off else .{ .rows = @intCast(depth + 1) };
}

/// Runs speculative decoding rounds through `next_round_fn` and collects emitted tokens.
pub fn collectSpecTokens(
    a: std.mem.Allocator,
    xfm: *Trunk,
    ids: []const u32,
    n: u32,
    sampling: sampler.SamplingParams,
    opts: generate.Generator.InitOptions,
    diag: ?drafter_rows.Diag,
    comptime next_round_fn: anytype,
) !std.ArrayList(u32) {
    var tok = Tokenizer.initEmpty(a);
    defer tok.deinit();
    try xfm.resetCache();
    var gen = try prefill_job.initWithOptions(
        std.Io.Threaded.global_single_threaded.io(),
        a,
        xfm,
        &tok,
        ids,
        n,
        sampling,
        &.{},
        opts,
    );
    defer gen.deinit(a);
    if (diag) |d| gen.drafter_diag = d;
    var got: std.ArrayList(u32) = .empty;
    errdefer got.deinit(a);
    while (try next_round_fn(&gen, a)) |r| {
        defer a.free(r.tokens);
        try got.appendSlice(a, r.tokens);
    }
    return got;
}

pub fn freeArrayList(a: std.mem.Allocator, list: *std.ArrayList(mlx.mlx_array)) void {
    for (list.items) |x| _ = mlx.mlx_array_free(x);
    list.deinit(a);
}

pub fn appendOptionalFields(
    a: std.mem.Allocator,
    out: *std.ArrayList(mlx.mlx_array),
    container: anytype,
    comptime field_names: anytype,
) !void {
    inline for (field_names) |f| if (@field(container, f)) |x| {
        var h = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(h);
        try mlx.check(mlx.mlx_array_set(&h, x));
        try out.append(a, h);
    };
}

pub fn appendContiguous(
    a: std.mem.Allocator,
    out: *std.ArrayList(mlx.mlx_array),
    view: mlx.mlx_array,
    s: mlx.mlx_stream,
) !void {
    var whole = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(whole);
    try mlx.check(mlx.mlx_contiguous(&whole, view, false, s));
    try out.append(a, whole);
}

pub fn appendRowStore(
    a: std.mem.Allocator,
    out: *std.ArrayList(mlx.mlx_array),
    rows: row_store.Store,
    s: mlx.mlx_stream,
) !void {
    if (rows.used == 0) return;
    for (0..rows.n) |i| {
        const view = try rows.held(i, s);
        defer _ = mlx.mlx_array_free(view);
        try appendContiguous(a, out, view, s);
    }
}
