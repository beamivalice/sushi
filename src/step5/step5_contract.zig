//! What the shared Sushi Cooler contract (`src/cooler_contract_test.zig`) asks of a Step-5-Preview load:
//! its tiny fixture (`STEP5_BF16_TINY`), oracle prompt, region ownership audit, and request state readout.
const std = @import("std");
const mlx = @import("../mlx.zig");
const model_mod = @import("../model.zig");
const model_weights = @import("../model_weights.zig");
const Trunk = @import("../trunk.zig").Trunk;
const step5_store = @import("step5_store.zig");

pub const fixtures = [_][:0]const u8{"STEP5_BF16_TINY"};

pub const openTurn = @import("../test_support.zig").openTurn;

/// Every Step-5 load runs on Sushi Cooler: there is no MLX arm to opt out to.
pub const mlx_arm = false;

/// A forward reads out its last row alone (`step5_model.Model.Readout.last`).
pub const reads_out_last_row_only = true;

/// Prompt lengths spanning 1 row, region boundaries (`region_block_size = 8`), sliding window (`16`), and full oracle prompt.
pub const prompt_lengths = [_]usize{ 1, 2, 7, 8, 9, 16, 17, 32 };

/// A test load streams routed experts through the `bf16_split` expert stream engine and keeps MTP-3 where shipped.
pub fn prepare(a: std.mem.Allocator, config: *model_mod.ModelConfig, dir: []const u8) !void {
    config.expert_streaming = true;
    config.stream_mtp_head = @import("step5_load.zig").shipsHead(std.Io.Threaded.global_single_threaded.io(), a, dir);
    config.expert_cache_bytes = 4 << 20;
    config.expert_source_dir = try a.dupe(u8, dir);
    if (config.max_position_embeddings < 73728) config.max_position_embeddings = 73728;
}

/// The oracle prompt ids (allocated with `a`), read before any load; falls back to seeded ids when no oracle exists.
pub fn prompt(a: std.mem.Allocator, dir: []const u8) ![]u32 {
    const path = try std.fmt.allocPrintSentinel(a, "{s}/oracle.safetensors", .{dir}, 0);
    defer a.free(path);
    const io = std.Io.Threaded.global_single_threaded.io();
    std.Io.Dir.cwd().access(io, path, .{}) catch return seededPrompt(a, dir);
    const cpu = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(cpu);
    var w = model_weights.Weights.init(a);
    defer w.deinit();
    try model_weights.loadSafetensorsFile(a, &w, path.ptr, cpu, true);
    const ids = w.get("ids") orelse return error.Step5OracleIds;
    if (mlx.mlx_array_dtype(ids) != .int32) return error.Step5OracleIds;
    try mlx.check(mlx.mlx_array_eval(ids));
    const n: usize = @intCast(mlx.mlx_array_size(ids));
    const v = (mlx.mlx_array_data_int32(ids) orelse return error.HostRead)[0..n];
    const out = try a.alloc(u32, n);
    for (v, out) |x, *d| d.* = @intCast(x);
    return out;
}

fn seededPrompt(a: std.mem.Allocator, dir: []const u8) ![]u32 {
    const io = std.Io.Threaded.global_single_threaded.io();
    var d = try std.Io.Dir.openDirAbsolute(io, dir, .{});
    defer d.close(io);
    const raw = try d.readFileAlloc(io, "config.json", a, .limited(1 << 20));
    defer a.free(raw);
    const parsed = try std.json.parseFromSlice(struct { text_config: struct { vocab_size: u32 } }, a, raw, .{ .ignore_unknown_fields = true });
    defer parsed.deinit();
    const out = try a.alloc(u32, 32);
    var r = std.Random.DefaultPrng.init(0x57e5);
    for (out) |*id| id.* = r.random().uintLessThan(u32, parsed.value.text_config.vocab_size - 1) + 1;
    return out;
}

/// Counts model weights held outside an owned region: must be zero on a Cooler load.
pub fn weightsOutsideRegions(xfm: *Trunk) !usize {
    const w = xfm.arch_state.step5.weights orelse return error.Step5ModelMissing;
    var outside: usize = 0;
    var it = w.map.iterator();
    while (it.next()) |e| {
        try mlx.check(mlx.mlx_array_eval(e.value_ptr.*));
        if (!model_weights.ownsPointer(mlx.engine.storePointer(e.value_ptr.*))) outside += 1;
    }
    return outside;
}

/// Whether the load holds an MTP-3 drafter head.
pub fn headLoaded(xfm: *Trunk) bool {
    return xfm.arch_state.step5.drafter != null;
}

pub fn specIsGreedy(config: *const model_mod.ModelConfig) bool {
    return config.trunk_quant_rate != null and config.expert_layout == .exl3_k4;
}

pub fn specTokens(a: std.mem.Allocator, xfm: *Trunk, ids: []const u32, n: u32) !std.ArrayList(u32) {
    return specTokensWith(a, xfm, ids, n, .{ .temperature = 0.0 });
}

pub fn specTokensWith(a: std.mem.Allocator, xfm: *Trunk, ids: []const u32, n: u32, sampling: @import("../sampler.zig").SamplingParams) !std.ArrayList(u32) {
    return specRounds(a, xfm, ids, n, sampling, .sweep);
}

pub fn specTokensAt(a: std.mem.Allocator, xfm: *Trunk, ids: []const u32, n: u32, sampling: @import("../sampler.zig").SamplingParams, depth: u32) !std.ArrayList(u32) {
    return specRounds(a, xfm, ids, n, sampling, if (depth == 0) .off else .{ .rows = @intCast(depth + 1) });
}

fn specRounds(
    a: std.mem.Allocator,
    xfm: *Trunk,
    ids: []const u32,
    n: u32,
    sampling: @import("../sampler.zig").SamplingParams,
    diag: @import("../drafter_rows.zig").Diag,
) !std.ArrayList(u32) {
    if (xfm.arch_state.step5.drafter == null) return error.SkipZigTest;
    var tok = @import("../text/tokenizer.zig").Tokenizer.initEmpty(a);
    defer tok.deinit();
    try xfm.resetCache();
    var gen = try @import("../prefill_job.zig").initWithOptions(
        std.Io.Threaded.global_single_threaded.io(),
        a,
        xfm,
        &tok,
        ids,
        n,
        sampling,
        &.{},
        .{ .drafter_enabled = true },
    );
    defer gen.deinit(a);
    gen.drafter_diag = diag;
    var got: std.ArrayList(u32) = .empty;
    errdefer got.deinit(a);
    while (try @import("step5_drafter.zig").nextDrafterRound(&gen, a)) |r| {
        defer a.free(r.tokens);
        try got.appendSlice(a, r.tokens);
    }
    return got;
}

/// Deterministic snapshot of everything a Step-5 forward reads from request state `r`.
pub fn stateRead(a: std.mem.Allocator, m: anytype, r: anytype) !std.ArrayList(mlx.mlx_array) {
    var out: std.ArrayList(mlx.mlx_array) = .empty;
    errdefer {
        for (out.items) |x| _ = mlx.mlx_array_free(x);
        out.deinit(a);
    }
    for (r.state[0..m.config.num_hidden_layers]) |*st| {
        switch (st.*) {
            .sliding => |*sl| {
                inline for (.{ "k_bf16", "v_bf16", "k_q", "v_q", "k_s", "k_b", "v_s", "v_b" }) |f| if (@field(sl, f)) |x| {
                    var h = mlx.mlx_array_new();
                    errdefer _ = mlx.mlx_array_free(h);
                    try mlx.check(mlx.mlx_array_set(&h, x));
                    try out.append(a, h);
                };
            },
            .dsa => |*d| {
                for ([_]?@import("../row_store.zig").Store{ d.kv_bf16, d.k_qstore, d.v_qstore }) |maybe| if (maybe) |rows| for (0..rows.n) |i| {
                    if (rows.used == 0) continue;
                    const view = try rows.held(i, m.s);
                    defer _ = mlx.mlx_array_free(view);
                    var whole = mlx.mlx_array_new();
                    errdefer _ = mlx.mlx_array_free(whole);
                    try mlx.check(mlx.mlx_contiguous(&whole, view, false, m.s));
                    try out.append(a, whole);
                };
                if (d.summary_init and d.summary.used > 0) {
                    const view = try d.summary.held(0, m.s);
                    defer _ = mlx.mlx_array_free(view);
                    var whole = mlx.mlx_array_new();
                    errdefer _ = mlx.mlx_array_free(whole);
                    try mlx.check(mlx.mlx_contiguous(&whole, view, false, m.s));
                    try out.append(a, whole);
                }
                if (d.pending_len > 0) {
                    for ([_]?mlx.mlx_array{ d.pending_k_buf, d.pending_z_buf }) |maybe| if (maybe) |x| {
                        const view = try step5_store.headRows(x, d.pending_len, m.s);
                        defer _ = mlx.mlx_array_free(view);
                        var whole = mlx.mlx_array_new();
                        errdefer _ = mlx.mlx_array_free(whole);
                        try mlx.check(mlx.mlx_contiguous(&whole, view, false, m.s));
                        try out.append(a, whole);
                    };
                }
            },
        }
    }
    return out;
}
