//! What Flash-Next's load checks beside the generic loaders. Reached through `arch/load.zig`.
const std = @import("std");
const log = @import("../log.zig");
const model_mod = @import("../model.zig");
const dflash_mod = @import("../dflash.zig");
const model_load_streaming = @import("../model_load/streaming.zig");
const tokenizer_mod = @import("../text/tokenizer.zig");
const qwen4_config = @import("qwen4_config.zig");
const qwen4_loop = @import("qwen4_loop.zig");
const qwen4_mtp = @import("qwen4_mtp.zig");
const qwen4_state = @import("qwen4_state.zig");
const mlx = @import("../mlx.zig");
const trunk = @import("../trunk.zig");
const io_util_mod = @import("../io_util.zig");
const forward_diag = @import("../forward_diag.zig");
const arch_state_mod = @import("../arch/handle.zig");
const testing = std.testing;
const Trunk = trunk.Trunk;
const ForwardCtx = trunk.ForwardCtx;
const KVQuantConfig = trunk.KVQuantConfig;
const MAX_BATCH_ROWS = trunk.MAX_BATCH_ROWS;
const SpecWarmSlot = Trunk.SpecWarmSlot;
const specWarmIds = Trunk.specWarmIds;
const specWarmEvalFree = Trunk.specWarmEvalFree;
const verifyQmmNaxAvailable = trunk.verifyQmmNaxAvailable;

/// Computes exact PLE-excluded resident weight bytes for resident BF16 checkpoints (skipping SSD-only PLE shards,
/// including mixed shards) and adds the loop adapter's resident bytes when `--loop` is requested.
/// Returns null on quantized packs without `--loop` so their stock path stays 100% byte-identical.
pub fn residentLoadBytes(
    io: std.Io,
    allocator: std.mem.Allocator,
    model_dir: []const u8,
    config: *const model_mod.ModelConfig,
    load_vision: bool,
    mtp_on: bool,
) !?u64 {
    const wants_bf16_bill = !config.expert_streaming and config.quant_bits == 0 and config.expert_layout == .bf16_fused;
    if (!config.loop.spec.isRequested() and !wants_bf16_bill) return null;
    const base = model_load_streaming.sushiResidentLoadBytes(io, allocator, model_dir, config, load_vision, mtp_on) catch |err| {
        if (!config.loop.spec.isRequested() and (err == error.InvalidSafetensorsIndex or err == error.NoWeightFiles or err == error.FileNotFound)) return null;
        return err;
    };
    // When loop is inactive (e.g. `--loop --loop-depth 1`) or `config.loop.resident_bytes` was already stamped
    // (e.g. by `stampLoopAvailability`), `sushiResidentLoadBytes` already has the exact `residentExtra` — never double-count.
    if (!config.loop.billedActive() or config.loop.resident_bytes > 0) return base;
    const dir_opt = qwen4_loop.resolveDirForSpec(allocator, io, model_dir, config.loop.spec) catch |err| switch (err) {
        error.LoopMissing => return base,
        else => return err,
    };
    const dir = dir_opt orelse return base;
    defer allocator.free(dir);
    // Folded trunk (header-only probe) bills folded banks instead of live LoRAs when present.
    if (qwen4_loop.readMetaFromDir(allocator, io, dir)) |mt| {
        const geom: qwen4_loop.Geometry = .{
            .layers = config.num_hidden_layers,
            .hidden_size = config.hidden_size,
            .hc_count = config.hc_count,
            .full_attention_interval = config.full_attention_interval,
            .num_attention_heads = config.num_attention_heads,
            .num_key_value_heads = config.num_key_value_heads,
            .head_dim = config.head_dim,
            .attn_output_gate = config.attn_output_gate,
            .linear_num_key_heads = config.linear_num_key_heads,
            .linear_key_head_dim = config.linear_key_head_dim,
            .linear_num_value_heads = config.linear_num_value_heads,
            .linear_value_head_dim = config.linear_value_head_dim,
            .num_experts = config.num_experts,
            .shared_expert_intermediate_size = config.shared_expert_intermediate_size,
        };
        const RepAll = struct {
            has_stq: bool,
            fn rep(ctx: *anyopaque, lid: u32, tgt: qwen4_loop.Target) ?qwen4_loop.FoldedRep {
                _ = lid;
                const self: *const @This() = @ptrCast(@alignCast(ctx));
                if (tgt == .moe_gate) return .bf16;
                if (tgt == .gdn_a or tgt == .gdn_b) return .affine8;
                return if (self.has_stq) .stq else .affine8;
            }
        };
        var rep_ctx: RepAll = .{ .has_stq = config.trunk_quant != null };
        if (qwen4_loop.foldedProjList(allocator, mt, geom, RepAll.rep, @ptrCast(&rep_ctx))) |projs| {
            defer allocator.free(projs);
            if (qwen4_loop.probeFoldedTrunk(allocator, io, dir, mt, geom, projs)) |fp| {
                return base +| fp.resident_bytes +| (16 << 20);
            }
        } else |_| {}
    } else |_| {}
    const extra = qwen4_loop.estimateResidentBytesFromDir(allocator, io, dir) catch |err| switch (err) {
        error.LoopMissing => 0,
        else => return err,
    };
    return base +| extra;
}

/// The resident key of a streamed tensor of the native fused BF16 checkpoint; null drops it.
pub fn fusedStreamKey(buf: []u8, key: []const u8) ?[]const u8 {
    const trunk_prefix = "model.language_model.";
    if (std.mem.indexOf(u8, key, ".ple.ple_embedding.ngram_embedding.shard_") != null) return null;
    if (std.mem.startsWith(u8, key, trunk_prefix)) {
        return std.fmt.bufPrint(buf, "language_model.model.{s}", .{key[trunk_prefix.len..]}) catch null;
    }
    if (std.mem.startsWith(u8, key, "mtp.")) {
        return std.fmt.bufPrint(buf, "language_model.mtp.{s}", .{key[4..]}) catch null;
    }
    if (std.mem.eql(u8, key, "lm_head.weight")) return "language_model.lm_head.weight";
    return key;
}

/// The norms the native checkpoint stores as a delta from one.
pub fn fusedStreamFoldsNorm(key: []const u8) bool {
    const suffixes = [_][]const u8{
        "hc_norm.weight",
        "q_norm.weight",
        "k_norm.weight",
        "q_layernorm.weight",
        "k_layernorm.weight",
        "ple.norm_key.weight",
        "ple.norm_query.weight",
        "ple.norm_conv.weight",
        "pre_fc_norm_embedding.weight",
        "pre_fc_norm_hidden.weight",
    };
    for (suffixes) |suffix| if (std.mem.endsWith(u8, key, suffix)) return true;
    return false;
}

pub fn drafterChosen(io: std.Io, allocator: std.mem.Allocator, config: *model_mod.ModelConfig, drafter_dir: []const u8, no_drafter: bool, mtp_on: bool) !void {
    if (drafter_dir.len > 0) return model_load_streaming.stampDflashRequestTerms(io, allocator, config, drafter_dir);
    const why: []const u8 = if (no_drafter) "--no-drafter" else "DFlash2: --drafter <path>";
    log.info("[spec] Qwen3.8-Flash-Next decodes with {s} ({s})\n", .{ if (mtp_on) "MTP" else "plain ticks", why });
}

/// The widest verify whose rows are decode-tick identical (`mtp.MAX_DEPTH` drafts + t1).
const DFLASH_MAX_ROWS: u32 = 9;

/// The rows a DFlash2 round may verify, from the flags or the defaults; the drafter's own block and the verify path
/// bound them.
pub fn dflashRowBoundsOf(min: ?u32, max: ?u32, config_block: u32) error{DrafterDepthUnsupported}!dflash_mod.RowBounds {
    const hi = max orelse @min(config_block, DFLASH_MAX_ROWS);
    const lo = min orelse @min(dflash_mod.DRAFTER_DEPTH_MIN, hi);
    if (hi > @min(config_block, DFLASH_MAX_ROWS) or lo > hi or lo < dflash_mod.DRAFTER_DEPTH_MIN) return error.DrafterDepthUnsupported;
    return .{ .min = lo, .max = hi };
}

pub fn dflashRowBounds(min: ?u32, max: ?u32, config_block: u32) !?u32 {
    const bounds = dflashRowBoundsOf(min, max, config_block) catch |err| {
        log.err("--drafter-min-depth/--drafter-max-depth: this drafter serves {d}..{d} rows per round on Qwen3.8-Flash-Next\n", .{ dflash_mod.DRAFTER_DEPTH_MIN, @min(config_block, DFLASH_MAX_ROWS) });
        return err;
    };
    return bounds.max;
}

pub fn bindDflash(_: std.mem.Allocator, xfm: *Trunk, d: *dflash_mod.DflashModel, _: KVQuantConfig, _: *tokenizer_mod.Tokenizer) !bool {
    if (@import("../cooler_side.zig").onEngine(&xfm.config)) return error.DflashUnsupportedOnCooler;
    d.sliding_serving = true;
    try d.bind(xfm);
    return true;
}

pub fn logDflashReady(block_size: u32) void {
    log.info("[spec] Qwen3.8-Flash-Next decodes with DFlash2 ({d}..{d} rows per round; --drafter outranks MTP, --no-drafter selects it)\n", .{ dflash_mod.minRows(), block_size });
}

test "Flash-Next rows default to 2..block and are bounded by the drafter block and the verify path" {
    const RowBounds = dflash_mod.RowBounds;
    try testing.expectEqual(RowBounds{ .min = 2, .max = 8 }, try dflashRowBoundsOf(null, null, 8));
    try testing.expectEqual(RowBounds{ .min = 2, .max = 3 }, try dflashRowBoundsOf(null, 3, 8));
    try testing.expectEqual(RowBounds{ .min = 4, .max = 8 }, try dflashRowBoundsOf(4, null, 8));
    try testing.expectEqual(RowBounds{ .min = 4, .max = 4 }, try dflashRowBoundsOf(4, 4, 8));
    try testing.expectEqual(RowBounds{ .min = 2, .max = 3 }, try dflashRowBoundsOf(null, null, 3));
    try testing.expectError(error.DrafterDepthUnsupported, dflashRowBoundsOf(null, 10, 16));
    try testing.expectError(error.DrafterDepthUnsupported, dflashRowBoundsOf(null, 6, 5));
    try testing.expectError(error.DrafterDepthUnsupported, dflashRowBoundsOf(5, 3, 8));
    try testing.expectError(error.DrafterDepthUnsupported, dflashRowBoundsOf(9, null, 8));
}

test "specWarmVerify frees only the rows specWarmIds made before a failure" {
    const Fake = struct {
        var freed: [MAX_BATCH_ROWS]bool = @splat(false);
        fn free(r: u32) void {
            freed[r] = true;
        }
    };
    const Warm = struct {
        ids: *[MAX_BATCH_ROWS][MAX_WARM_SEQ]i32,
        seq: usize,
        fail_at: ?usize,
        fn make(w: *const @This(), i: usize) mlx.HostArrayRefused!u32 {
            if (w.fail_at) |k| if (i == k) return error.HostArrayRefused;
            const buf: []i32 = w.ids[i][0..w.seq];
            @memset(buf, @intCast(i));
            return @intCast(i);
        }
    };

    var ids: [MAX_BATCH_ROWS][MAX_WARM_SEQ]i32 = undefined;

    // Failure at index 0 frees nothing and leaves all rows untouched.
    Fake.freed = @splat(false);
    var rows0: [MAX_BATCH_ROWS]u32 = @splat(0xdead);
    const warm0: Warm = .{ .ids = &ids, .seq = 4, .fail_at = 0 };
    try testing.expectError(error.HostArrayRefused, fillWarmRows(u32, &rows0, &warm0, Warm.make, Fake.free));
    for (Fake.freed) |was| try testing.expect(!was);
    for (rows0) |r| try testing.expectEqual(@as(u32, 0xdead), r);

    // Mid-way failure frees only the rows already created (0..3), never the uninitialized tail.
    Fake.freed = @splat(false);
    var rows3: [MAX_BATCH_ROWS]u32 = @splat(0xdead);
    const warm3: Warm = .{ .ids = &ids, .seq = 4, .fail_at = 3 };
    try testing.expectError(error.HostArrayRefused, fillWarmRows(u32, &rows3, &warm3, Warm.make, Fake.free));
    for (Fake.freed, 0..) |was, i| try testing.expectEqual(i < 3, was);
    for (rows3[3..]) |r| try testing.expectEqual(@as(u32, 0xdead), r);

    // Full success returns rows.len, frees nothing, and writes through `*const Warm`'s mutable `ids` pointer.
    Fake.freed = @splat(false);
    var rows_ok: [MAX_BATCH_ROWS]u32 = @splat(0xdead);
    const warm_ok: Warm = .{ .ids = &ids, .seq = 4, .fail_at = null };
    const filled = try fillWarmRows(u32, &rows_ok, &warm_ok, Warm.make, Fake.free);
    try testing.expectEqual(rows_ok.len, filled);
    for (Fake.freed) |was| try testing.expect(!was);
    for (rows_ok, 0..) |r, i| {
        try testing.expectEqual(@as(u32, @intCast(i)), r);
        try testing.expectEqual(@as(i32, @intCast(i)), ids[i][0]);
        try testing.expectEqual(@as(i32, @intCast(i)), ids[i][3]);
    }
}

/// The binder places the PLE by exact equality and nothing downstream notices its absence: a PLE-less trunk emits
/// plausible text.
pub fn checkPlePlacement(config: *const model_mod.ModelConfig, has_ple: []const bool) !void {
    if (qwen4_config.qwen4PleInstalledAt(has_ple, config.ple_layer_idx)) return;
    log.err("[qwen4] the PLE was not installed at layer {d} ({d} layers carry PLE weights)\n", .{ config.ple_layer_idx, std.mem.count(bool, has_ple, &.{true}) });
    return error.Qwen4PleNotInstalled;
}

fn specWarmMarker(scope: [16]u8, max_width: u32, joined: usize, kv: KVQuantConfig) [16]u8 {
    const manifest = @import("../pipeline_manifest.zig");
    var d: manifest.Digest = .{};
    d.add("qwen4 spec warm", &scope);
    d.addInt("max width", max_width);
    d.addInt("joined", joined);
    d.addInt("kv scheme", @backingInt(kv.scheme));
    d.addInt("kv bits", kv.bits);
    d.addInt("kv group", kv.group_size);
    d.addInt("verify nax", @intFromBool(verifyQmmNaxAvailable()));
    return d.hex();
}

/// The head's verify at every draft width up to `max_width`, before the first request; a load without the head skips.
pub fn warmVerify(config: *const model_mod.ModelConfig, xfm: *Trunk, max_width: u32, kv_config: KVQuantConfig) !void {
    if (qwen4_state.mtpOf(xfm) == null) return;
    const on_engine = @import("../cooler_side.zig").onEngine(config);
    const joined: usize = @import("qwen4_sched.zig").rowCap(config) orelse 1;
    const marker: ?[16]u8 = if (on_engine) if (@import("../arch/cooler_pipelines.zig").settledScope()) |scope| specWarmMarker(scope, max_width, joined, kv_config) else null else null;
    if (marker) |mk| if (mlx.engine.pipeline_registry.takeMarker(&mk)) {
        log.info("[spec-warmup] skipped: the manifest holds all verify, group and head pipelines\n", .{});
        return;
    };
    if (on_engine and mlx.engine.isStream(xfm.s) and try @import("qwen4_plan.zig").warmSpecVerifyDry(xfm, max_width, kv_config)) {
        if (marker) |mk| mlx.engine.pipeline_registry.recordMarker("qwen4 spec warm", &mk);
        return;
    }
    try warmupSpecVerify(xfm, max_width, kv_config);
    if (marker) |mk| mlx.engine.pipeline_registry.recordMarker("qwen4 spec warm", &mk);
}

/// Fills `rows` from `make`; a failure at index k frees only the k rows made, never the uninitialized tail.
fn fillWarmRows(comptime Row: type, rows: []Row, ctx: anytype, comptime make: fn (@TypeOf(ctx), usize) error{HostArrayRefused}!Row, comptime free: fn (Row) void) !usize {
    var filled: usize = 0;
    errdefer for (rows[0..filled]) |r| free(r);
    for (rows, 0..) |*row, i| {
        row.* = try make(ctx, i);
        filled = i + 1;
    }
    return filled;
}

fn freeWarmRow(r: mlx.mlx_array) void {
    _ = mlx.mlx_array_free(r);
}

fn specWarmVerify(self: *Trunk, slots: []const *SpecWarmSlot, seq: usize) !void {
    var ids: [MAX_BATCH_ROWS][MAX_WARM_SEQ]i32 = undefined;
    var rows: [MAX_BATCH_ROWS]mlx.mlx_array = undefined;
    var ctxs: [MAX_BATCH_ROWS]*ForwardCtx = undefined;
    const Warm = struct {
        ids: *[MAX_BATCH_ROWS][MAX_WARM_SEQ]i32,
        seq: usize,
        fn make(w: *const @This(), i: usize) mlx.HostArrayRefused!mlx.mlx_array {
            return specWarmIds(w.ids[i][0..w.seq]);
        }
    };
    const warm: Warm = .{ .ids = &ids, .seq = seq };
    // `specWarmIds` can fail part-way: only the rows it made may be freed.
    var filled: usize = 0;
    defer for (rows[0..filled]) |r| freeWarmRow(r);
    filled = try fillWarmRows(mlx.mlx_array, rows[0..slots.len], &warm, Warm.make, freeWarmRow);
    for (slots, 0..) |sl, i| ctxs[i] = &sl.ctx;
    var logits: [MAX_BATCH_ROWS]mlx.mlx_array = undefined;
    var last: [MAX_BATCH_ROWS]mlx.mlx_array = undefined;
    var all: [MAX_BATCH_ROWS]mlx.mlx_array = undefined;
    try self.forwardRowAxisVerify(rows[0..slots.len], ctxs[0..slots.len], logits[0..slots.len], last[0..slots.len], all[0..slots.len], null, null);
    specWarmEvalFree(logits[0..slots.len]);
    specWarmEvalFree(last[0..slots.len]);
    specWarmEvalFree(all[0..slots.len]);
}

const MAX_WARM_SEQ: usize = MAX_WIDTH_WARM + 1;
const MAX_WIDTH_WARM: usize = 8;
/// Wider than the expert decode chain (16 rows) and the multi-row trunk kernel (8): a prefill forward.
const SPEC_WARM_PREFILL_ROWS: usize = 64;

// The verify at each draft width, the grouped verify at each row total and the head's own step
// each JIT their Metal pipelines on first dispatch; left to the first live request that compile
// lands inside a measured round and the table folds it as that width's price.
fn warmupSpecVerify(self: *Trunk, max_width: u32, kv_config: KVQuantConfig) !void {
    const owned_wide = if (self.arch_state.qwen4.plans != null) mlx.engine.widePhase() else null;
    defer if (owned_wide) |w| w.end();
    forward_diag.moe_dump_warmup_depth += 1;
    defer forward_diag.moe_dump_warmup_depth -= 1;
    var lap = io_util_mod.Stopwatch.init(std.Io.Threaded.global_single_threaded.io());
    const width_cap: usize = @min(@max(max_width, 1), MAX_WIDTH_WARM);
    const group_cap: usize = if (verifyQmmNaxAvailable())
        (if (mlx.engine.isStream(self.s)) @min(@import("qwen4_sched.zig").rowCap(&self.config) orelse 16, MAX_BATCH_ROWS) else 16)
    else
        7;
    const max_rows: usize = @min(specWarmGroupRows(group_cap), MAX_BATCH_ROWS);

    var slots: [MAX_BATCH_ROWS]*SpecWarmSlot = undefined;
    var n_slots: usize = 0;
    defer {
        for (slots[0..n_slots]) |sl| {
            arch_state_mod.releaseGroup(self, &sl.ctx) catch {};
            sl.deinit(self.allocator);
        }
        if (mlx.engine.isStream(self.s)) mlx.engine.trim() else _ = mlx.mlx_clear_cache();
    }
    var head_in = mlx.mlx_array_new();
    defer if (head_in.ctx != null) {
        _ = mlx.mlx_array_free(head_in);
    };
    while (n_slots < max_rows) {
        const first = n_slots == 0;
        slots[n_slots] = try SpecWarmSlot.init(self, kv_config, SPEC_WARM_PREFILL_ROWS);
        // Counted before its forward, so a forward that fails gives the slot back with the rest.
        const sl = slots[n_slots];
        n_slots += 1;
        if (self.arch_state.qwen4.plans != null) {
            try @import("qwen4_store.zig").reserveFor(self, &sl.cache, sl.entries, SPEC_WARM_PREFILL_ROWS, null);
        }
        var prompt_ids: [SPEC_WARM_PREFILL_ROWS]i32 = undefined;
        // The first slot's prompt is prefill-shaped, so the first request does not pay the prefill kernels' first use.
        const prompt = try specWarmIds(prompt_ids[0..if (first) SPEC_WARM_PREFILL_ROWS else 8]);
        defer _ = mlx.mlx_array_free(prompt);
        var stream = mlx.mlx_array_new();
        errdefer if (stream.ctx != null) {
            _ = mlx.mlx_array_free(stream);
        };
        qwen4_state.ctxOf(&sl.ctx).capture_stream_all = if (first) &stream else null;
        defer qwen4_state.ctxOf(&sl.ctx).capture_stream_all = null;
        sl.ctx.skip_lm_head = first;
        defer sl.ctx.skip_lm_head = false;
        const logits = try self.forwardWith(&sl.ctx, prompt);
        errdefer _ = mlx.mlx_array_free(logits);
        if (first and stream.ctx != null) {
            const sh = mlx.getShape(stream);
            try mlx.check(mlx.mlx_slice(&head_in, stream, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ sh[0], 1, sh[2] }, 3, &[_]c_int{ 1, 1, 1 }, 3, self.s));
        }
        specWarmEvalFree(&[_]mlx.mlx_array{ logits, stream });
    }

    var w: usize = 1;
    while (w <= width_cap) : (w += 1) try specWarmVerify(self, slots[0..1], w + 1);

    var n: usize = 2;
    var group_seq_max: usize = 0;
    while (n <= n_slots) : (n += 1) {
        const per_row_cap = specWarmGroupSeq(group_cap, n, width_cap) - 1;
        group_seq_max = @max(group_seq_max, per_row_cap + 1);
        var seq: usize = 2;
        while (seq <= per_row_cap + 1) : (seq += 1) try specWarmVerify(self, slots[0..n], seq);
    }
    if (head_in.ctx != null) try specWarmHead(self, head_in);
    log.info("[spec-warmup] verify widths 1..{d} solo, group rows 2..{d} at up to {d} tokens each, head width 1 ({d} ms).\n", .{ width_cap, n_slots, group_seq_max, lap.read() / std.time.ns_per_ms });
}

// Mirror of `mtp_tick.mtpSubGroupSize`: the slots one row-axis tick can carry at this row
// budget (Cooler NAX wide lane 32, legacy MLX NAX lane 16, stock SIMD lane 7) and the drafts each slot gets.
fn specWarmGroupRows(group_cap: usize) usize {
    return if (group_cap >= 32) 8 else if (group_cap >= 16) 4 else 3;
}

fn specWarmGroupSeq(group_cap: usize, rows: usize, width_cap: usize) usize {
    return @min(group_cap / rows - 1, width_cap) + 1;
}

fn specWarmHead(self: *Trunk, stream_row: mlx.mlx_array) !void {
    var st = try qwen4_mtp.qwen4MtpStateNew(self);
    defer st.deinit();
    // No request runs the warm: its head state is bound at the two one-row steps it writes.
    st.cache.bound(2);
    @import("qwen4_qsa_state.zig").qsaAccel(&st.entry).end_rows = 2;
    if (self.arch_state.qwen4.plans != null) {
        var live = qwen4_mtp.qwen4MtpLiveState(&st);
        try @import("qwen4_store.zig").reserveMtpLive(self, &live, 2);
    }
    var id_buf: [1]i32 = undefined;
    const id_arr = try specWarmIds(&id_buf);
    defer _ = mlx.mlx_array_free(id_arr);
    for ([_]qwen4_mtp.Qwen4MtpProject{ .mixed_last_row, .none }, 0..) |project, i| {
        const out = try qwen4_mtp.qwen4MtpForwardOn(self, &st, stream_row, id_arr, @intCast(1 + i), null, project);
        specWarmEvalFree(&[_]mlx.mlx_array{ out.logits, out.stream, out.mixed });
    }
}

test "spec warm-up covers exactly the group shapes the scheduler can build" {
    try testing.expectEqual(@as(usize, 8), specWarmGroupRows(32));
    try testing.expectEqual(@as(usize, 4), specWarmGroupRows(16));
    try testing.expectEqual(@as(usize, 3), specWarmGroupRows(7));
    try testing.expectEqual(@as(usize, 6), specWarmGroupSeq(32, 5, 6));
    try testing.expectEqual(@as(usize, 4), specWarmGroupSeq(32, 8, 6));
    try testing.expectEqual(@as(usize, 7), specWarmGroupSeq(16, 2, 6));
    try testing.expectEqual(@as(usize, 5), specWarmGroupSeq(16, 3, 6));
    try testing.expectEqual(@as(usize, 4), specWarmGroupSeq(16, 4, 6));
    try testing.expectEqual(@as(usize, 3), specWarmGroupSeq(7, 2, 6));
    try testing.expectEqual(@as(usize, 2), specWarmGroupSeq(7, 3, 6));
    try testing.expectEqual(@as(usize, 3), specWarmGroupSeq(16, 2, 2));
}

test "qwen4 load: residentLoadBytes propagates malformed loop adapter errors instead of swallowing them as zero" {
    const io = std.Io.Threaded.global_single_threaded.io();
    const a = testing.allocator;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    // Minimal valid BF16 safetensors file + index so sushiResidentLoadBytes returns a non-zero base bill.
    const hdr = "{\"language_model.model.embed_tokens.weight\":{\"dtype\":\"BF16\",\"shape\":[4,4],\"data_offsets\":[0,32]}}";
    var st_buf: [8 + hdr.len + 32]u8 = @splat(0);
    std.mem.writeInt(u64, st_buf[0..8], hdr.len, .little);
    @memcpy(st_buf[8 .. 8 + hdr.len], hdr);
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = &st_buf });
    try tmp.dir.writeFile(io, .{
        .sub_path = "model.safetensors.index.json",
        .data = "{\"metadata\":{},\"weight_map\":{\"language_model.model.embed_tokens.weight\":\"model.safetensors\"}}",
    });

    var root_buf: [512]u8 = undefined;
    const model_dir = root_buf[0..try tmp.dir.realPath(io, &root_buf)];

    var cfg: model_mod.ModelConfig = .{
        .model_type = "qwen4_exp",
        .expert_layout = .bf16_fused,
        .quant_bits = 0,
        .expert_streaming = false,
        .loop = .{ .spec = .{ .enabled = true, .dir = "/nonexistent/loop/dir" } },
    };
    // Missing loop adapter returns base cleanly (LoopMissing -> 0 extra).
    const base_missing = (try residentLoadBytes(io, a, model_dir, &cfg, false, false)) orelse return error.TestUnexpectedResult;
    try testing.expectEqual(@as(u64, 32), base_missing);

    // Valid manifest + corrupt safetensors header must propagate error.LoopHeaderMalformed (never catch 0).
    try tmp.dir.createDir(io, "loop", .default_dir);
    const manifest =
        \\{"format":"mlx_serve_looped_qwen4_exp_v1","sha256":"0000000000000000000000000000000000000000000000000000000000000000","num_passes":3,"core_start":1,"core_end":2,"hc_count":1,"hidden_size":4,"mixer_layers":[],"mixer_source":"core_exit","s_hat_mode":"mul_ref_rms","coda_lora_layers":0,"loop_cd_omega":0.0,"loop_cd_ref":"prev","loop_cd_rms_mode":"per_stream","dtype":"bfloat16","tensor_count":1}
    ;
    try tmp.dir.writeFile(io, .{ .sub_path = "loop/loop_adapter_mlx.json", .data = manifest });
    try tmp.dir.writeFile(io, .{ .sub_path = "loop/loop_adapter_mlx.safetensors", .data = "bad" });
    cfg.loop = .{ .spec = .{ .enabled = true } };
    try testing.expectError(error.LoopHeaderMalformed, residentLoadBytes(io, a, model_dir, &cfg, false, false));

    // Malformed manifest JSON must propagate error.LoopMalformed.
    try tmp.dir.writeFile(io, .{ .sub_path = "loop/loop_adapter_mlx.json", .data = "{not json" });
    try testing.expectError(error.LoopMalformed, residentLoadBytes(io, a, model_dir, &cfg, false, false));
}
