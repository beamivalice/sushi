//! What Flash-Next's load checks beside the generic loaders. Reached through `arch/load.zig`.
const std = @import("std");
const log = @import("../log.zig");
const model_mod = @import("../model.zig");
const model_load_streaming = @import("../model_load/streaming.zig");
const qwen4_config = @import("qwen4_config.zig");
const qwen4_flags = @import("qwen4_flags.zig");
const qwen4_loop = @import("qwen4_loop.zig");
const qwen4_attn = @import("qwen4_attn_call.zig");
const qwen4_mtp = @import("qwen4_forward_call.zig");
const qwen4_state = @import("qwen4_state.zig");
const mlx = @import("../tensor.zig");
const trunk = @import("../trunk.zig");
const io_util_mod = @import("../io_util.zig");
const forward_diag = @import("../forward_diag.zig");
const arch_state_mod = @import("../arch/handle.zig");
const expectError = @import("../test_expect.zig").expectError;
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
    var unprobed_lora_bytes: u64 = 0;
    if (config.lora.spec.isRequested() and !config.lora.probed) {
        const dir = config.lora.spec.dir orelse return error.FileNotFound;
        const pr = try qwen4_attn.probeLoraHeader(allocator, io, config, dir);
        unprobed_lora_bytes = pr.resident_bytes;
    }
    const need_unprobed_lora_bill = config.lora.spec.isRequested() and !config.lora.probed;
    if (!config.loop.spec.isRequested() and !need_unprobed_lora_bill and !wants_bf16_bill) return null;
    const base = model_load_streaming.sushiResidentLoadBytes(io, allocator, model_dir, config, load_vision, mtp_on) catch |err| {
        if (!config.loop.spec.isRequested() and !config.lora.spec.isRequested() and (err == error.InvalidSafetensorsIndex or err == error.NoWeightFiles or err == error.FileNotFound)) return null;
        return err;
    };
    const base_plus_lora = base +| unprobed_lora_bytes;
    // When loop is inactive (e.g. `--loop --loop-depth 1`) or `config.loop.resident_bytes` was already stamped
    // (e.g. by `stampLoopAvailability`), `sushiResidentLoadBytes` already has the exact `residentExtra` — never double-count.
    if (!config.loop.billedActive() or config.loop.resident_bytes > 0) return base_plus_lora;
    const dir_opt = qwen4_loop.resolveDirForSpec(allocator, io, model_dir, config.loop.spec) catch |err| switch (err) {
        error.LoopMissing => return base_plus_lora,
        else => return err,
    };
    const dir = dir_opt orelse return base_plus_lora;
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
        var rep_ctx = qwen4_flags.FoldedRepCtx.forConfig(config);
        if (qwen4_loop.foldedProjList(allocator, mt, geom, qwen4_flags.FoldedRepCtx.rep, @ptrCast(&rep_ctx))) |projs| {
            defer allocator.free(projs);
            if (qwen4_loop.probeFoldedTrunk(allocator, io, dir, mt, geom, projs)) |fp| {
                return base_plus_lora +| fp.resident_bytes +| (16 << 20);
            }
        } else |_| {}
    } else |_| {}
    const extra = qwen4_loop.estimateResidentBytesFromDir(allocator, io, dir) catch |err| switch (err) {
        error.LoopMissing => 0,
        else => return err,
    };
    return base_plus_lora +| extra;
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
    try expectError(error.HostArrayRefused, fillWarmRows(u32, &rows0, &warm0, Warm.make, Fake.free));
    for (Fake.freed) |was| try testing.expect(!was);
    for (rows0) |r| try testing.expectEqual(@as(u32, 0xdead), r);

    // Mid-way failure frees only the rows already created (0..3), never the uninitialized tail.
    Fake.freed = @splat(false);
    var rows3: [MAX_BATCH_ROWS]u32 = @splat(0xdead);
    const warm3: Warm = .{ .ids = &ids, .seq = 4, .fail_at = 3 };
    try expectError(error.HostArrayRefused, fillWarmRows(u32, &rows3, &warm3, Warm.make, Fake.free));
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
    const joined: usize = @import("qwen4_sched.zig").rowCap(config) orelse 1;
    const marker: ?[16]u8 = if (@import("../arch/cooler_pipelines.zig").settledScope()) |scope| specWarmMarker(scope, max_width, joined, kv_config) else null;
    if (marker) |mk| if (mlx.engine.pipeline_registry.takeMarker(&mk)) {
        log.info("[spec-warmup] skipped: the manifest holds all verify, group and head pipelines\n", .{});
        return;
    };
    if (try @import("qwen4_plan.zig").warmSpecVerifyDry(xfm, max_width, kv_config)) {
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
    const owned_wide = if (qwen4_state.ofConst(self).plans != null) mlx.engine.widePhase() else null;
    defer if (owned_wide) |w| w.end();
    forward_diag.shared().moe_dump_warmup_depth += 1;
    defer forward_diag.shared().moe_dump_warmup_depth -= 1;
    var lap = io_util_mod.Stopwatch.init(std.Io.Threaded.global_single_threaded.io());
    const width_cap: usize = @min(@max(max_width, 1), MAX_WIDTH_WARM);
    const group_cap: usize = if (verifyQmmNaxAvailable())
        @min(@import("qwen4_sched.zig").rowCap(&self.config) orelse 16, MAX_BATCH_ROWS)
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
        mlx.engine.trim();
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
        if (qwen4_state.ofConst(self).plans != null) {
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
    if (qwen4_state.ofConst(self).plans != null) {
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
    // Missing loop adapter returns base cleanly (LoopMissing -> 0 extra; Cooler page-rounds the 32 B tensor to 16 KiB).
    const base_missing = (try residentLoadBytes(io, a, model_dir, &cfg, false, false)) orelse return error.TestUnexpectedResult;
    try testing.expectEqual(@as(u64, 16_384), base_missing);

    // Valid manifest + corrupt safetensors header must propagate error.LoopHeaderMalformed (never catch 0).
    try tmp.dir.createDir(io, "loop", .default_dir);
    const manifest =
        \\{"format":"mlx_serve_looped_qwen4_exp_v1","sha256":"0000000000000000000000000000000000000000000000000000000000000000","num_passes":3,"core_start":1,"core_end":2,"hc_count":1,"hidden_size":4,"mixer_layers":[],"mixer_source":"core_exit","s_hat_mode":"mul_ref_rms","coda_lora_layers":0,"loop_cd_omega":0.0,"loop_cd_ref":"prev","loop_cd_rms_mode":"per_stream","dtype":"bfloat16","tensor_count":1}
    ;
    try tmp.dir.writeFile(io, .{ .sub_path = "loop/loop_adapter_mlx.json", .data = manifest });
    try tmp.dir.writeFile(io, .{ .sub_path = "loop/loop_adapter_mlx.safetensors", .data = "bad" });
    cfg.loop = .{ .spec = .{ .enabled = true } };
    try expectError(error.LoopHeaderMalformed, residentLoadBytes(io, a, model_dir, &cfg, false, false));

    // Malformed manifest JSON must propagate error.LoopMalformed.
    try tmp.dir.writeFile(io, .{ .sub_path = "loop/loop_adapter_mlx.json", .data = "{not json" });
    try expectError(error.LoopMalformed, residentLoadBytes(io, a, model_dir, &cfg, false, false));
}

test "qwen4 resident BF16 loader remaps keys, splits trunk+MTP experts, folds norms, transposes conv1d, skips PLE, and bills resident bytes accurately" {
    const t = std.testing;
    const io = t.io;
    const a = t.allocator;
    const model_weights = @import("../model_weights.zig");

    var tmp = t.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const model_dir = path_buf[0..try tmp.dir.realPath(io, &path_buf)];

    const gu_vals = [_]u16{
        0x3f80, 0x4000, 0x4040, 0x4080, 0x40a0, 0x40c0, 0x40e0, 0x4100,
        0x4000, 0x4040, 0x4080, 0x40a0, 0x40c0, 0x40e0, 0x4100, 0x3f80,
    };
    const dn_vals = [_]u16{ 0x3f80, 0x4000, 0x4040, 0x4080, 0x40a0, 0x40c0, 0x40e0, 0x4100 };
    const ple_vals = [_]u16{ 0x3f80, 0x4000, 0x4040, 0x4080 };
    const gate_vals = [_]u16{ 0x3f80, 0x4000 };
    const norm_vals = [_]u16{0x0000};
    const conv_vals = [_]u16{ 0x3f80, 0x4000 };
    const mtp_gu_vals = [_]u16{ 0x3f80, 0x4000, 0x4040, 0x4080 };
    const mtp_dn_vals = [_]u16{ 0x40a0, 0x40c0 };
    const mtp_norm_vals = [_]u16{0x3f80};
    const head_vals = [_]u16{ 0x3f80, 0x4000 };
    const vis_vals = [_]u16{ 0x4040, 0x4080 };

    const header =
        \\{"model.language_model.layers.0.mlp.experts.gate_up_proj":{"dtype":"BF16","shape":[2,4,2],"data_offsets":[0,32]},
        \\"model.language_model.layers.0.mlp.experts.down_proj":{"dtype":"BF16","shape":[2,2,2],"data_offsets":[32,48]},
        \\"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight":{"dtype":"BF16","shape":[2,2],"data_offsets":[48,56]},
        \\"model.language_model.layers.0.mlp.gate.weight":{"dtype":"BF16","shape":[2],"data_offsets":[56,60]},
        \\"model.language_model.layers.0.self_attn.q_norm.weight":{"dtype":"BF16","shape":[1],"data_offsets":[60,62]},
        \\"model.language_model.layers.0.linear_attn.conv1d.weight":{"dtype":"BF16","shape":[1,1,2],"data_offsets":[62,66]},
        \\"mtp.layers.0.mlp.experts.gate_up_proj":{"dtype":"BF16","shape":[1,4,1],"data_offsets":[66,74]},
        \\"mtp.layers.0.mlp.experts.down_proj":{"dtype":"BF16","shape":[1,1,2],"data_offsets":[74,78]},
        \\"mtp.pre_fc_norm_hidden.weight":{"dtype":"BF16","shape":[1],"data_offsets":[78,80]},
        \\"lm_head.weight":{"dtype":"BF16","shape":[1,2],"data_offsets":[80,84]},
        \\"model.visual.patch_embed.bias":{"dtype":"BF16","shape":[2],"data_offsets":[84,88]}}
    ;
    const payload_len: usize = 88;
    const padded_header_len = std.mem.alignForward(usize, header.len, 8);
    const file_bytes = try a.alloc(u8, 8 + padded_header_len + payload_len);
    defer a.free(file_bytes);
    std.mem.writeInt(u64, file_bytes[0..8], padded_header_len, .little);
    @memset(file_bytes[8 .. 8 + padded_header_len], ' ');
    @memcpy(file_bytes[8 .. 8 + header.len], header);
    var p = file_bytes[8 + padded_header_len ..];
    const chunks = [_][]const u8{
        std.mem.sliceAsBytes(&gu_vals),
        std.mem.sliceAsBytes(&dn_vals),
        std.mem.sliceAsBytes(&ple_vals),
        std.mem.sliceAsBytes(&gate_vals),
        std.mem.sliceAsBytes(&norm_vals),
        std.mem.sliceAsBytes(&conv_vals),
        std.mem.sliceAsBytes(&mtp_gu_vals),
        std.mem.sliceAsBytes(&mtp_dn_vals),
        std.mem.sliceAsBytes(&mtp_norm_vals),
        std.mem.sliceAsBytes(&head_vals),
        std.mem.sliceAsBytes(&vis_vals),
    };
    var cursor: usize = 0;
    for (chunks) |ch| {
        @memcpy(p[cursor .. cursor + ch.len], ch);
        cursor += ch.len;
    }
    try t.expectEqual(payload_len, cursor);
    try tmp.dir.writeFile(io, .{ .sub_path = "model-00001.safetensors", .data = file_bytes });
    const index_json =
        \\{"weight_map":{
        \\"model.language_model.layers.0.mlp.experts.gate_up_proj":"model-00001.safetensors",
        \\"model.language_model.layers.0.mlp.experts.down_proj":"model-00001.safetensors",
        \\"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight":"model-00001.safetensors",
        \\"model.language_model.layers.0.mlp.gate.weight":"model-00001.safetensors",
        \\"model.language_model.layers.0.self_attn.q_norm.weight":"model-00001.safetensors",
        \\"model.language_model.layers.0.linear_attn.conv1d.weight":"model-00001.safetensors",
        \\"mtp.layers.0.mlp.experts.gate_up_proj":"model-00001.safetensors",
        \\"mtp.layers.0.mlp.experts.down_proj":"model-00001.safetensors",
        \\"mtp.pre_fc_norm_hidden.weight":"model-00001.safetensors",
        \\"lm_head.weight":"model-00001.safetensors",
        \\"model.visual.patch_embed.bias":"model-00001.safetensors"
        \\}}
    ;
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = index_json });

    var cfg = model_mod.ModelConfig{ .model_type = "qwen4_moe", .expert_layout = .bf16_fused, .quant_bits = 0 };
    {
        var w = try model_weights.loadWeightsForConfig(io, a, model_dir, &cfg, true);
        defer w.deinit();
        try t.expect(w.get("model.language_model.layers.0.mlp.experts.gate_up_proj") == null);
        try t.expect(w.get("language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight") == null);
        try t.expect(w.get("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight") == null);
        const gate_w = w.get("language_model.model.layers.0.mlp.switch_mlp.gate_proj.weight") orelse return error.TestUnexpectedResult;
        const up_w = w.get("language_model.model.layers.0.mlp.switch_mlp.up_proj.weight") orelse return error.TestUnexpectedResult;
        const down_w = w.get("language_model.model.layers.0.mlp.switch_mlp.down_proj.weight") orelse return error.TestUnexpectedResult;
        try t.expectEqualSlices(c_int, &.{ 2, 2, 2 }, mlx.getShape(gate_w));
        try t.expectEqualSlices(c_int, &.{ 2, 2, 2 }, mlx.getShape(up_w));
        try t.expectEqualSlices(c_int, &.{ 2, 2, 2 }, mlx.getShape(down_w));
        try mlx.check(mlx.mlx_array_eval(gate_w));
        try mlx.check(mlx.mlx_array_eval(up_w));
        const want_gate = [_]u16{ 0x3f80, 0x4000, 0x4040, 0x4080, 0x4000, 0x4040, 0x4080, 0x40a0 };
        const want_up = [_]u16{ 0x40a0, 0x40c0, 0x40e0, 0x4100, 0x40c0, 0x40e0, 0x4100, 0x3f80 };
        try t.expectEqualSlices(u8, std.mem.sliceAsBytes(&want_gate), mlx.mlx_array_data_uint8(gate_w).?[0..16]);
        try t.expectEqualSlices(u8, std.mem.sliceAsBytes(&want_up), mlx.mlx_array_data_uint8(up_w).?[0..16]);

        const qnorm = w.get("language_model.model.layers.0.self_attn.q_norm.weight") orelse return error.TestUnexpectedResult;
        try mlx.check(mlx.mlx_array_eval(qnorm));
        try t.expectEqual(@as(u16, 0x3f80), std.mem.readInt(u16, mlx.mlx_array_data_uint8(qnorm).?[0..2], .little));

        const conv = w.get("language_model.model.layers.0.linear_attn.conv1d.weight") orelse return error.TestUnexpectedResult;
        try t.expectEqualSlices(c_int, &.{ 1, 2, 1 }, mlx.getShape(conv));

        const mtp_gate = w.get("language_model.mtp.layers.0.mlp.switch_mlp.gate_proj.weight") orelse return error.TestUnexpectedResult;
        const mtp_up = w.get("language_model.mtp.layers.0.mlp.switch_mlp.up_proj.weight") orelse return error.TestUnexpectedResult;
        try t.expect(w.get("language_model.mtp.layers.0.mlp.switch_mlp.down_proj.weight") != null);
        try t.expectEqualSlices(c_int, &.{ 1, 2, 1 }, mlx.getShape(mtp_gate));
        try t.expectEqualSlices(c_int, &.{ 1, 2, 1 }, mlx.getShape(mtp_up));
        const mtp_norm = w.get("language_model.mtp.pre_fc_norm_hidden.weight") orelse return error.TestUnexpectedResult;
        try mlx.check(mlx.mlx_array_eval(mtp_norm));
        try t.expectEqual(@as(u16, 0x4000), std.mem.readInt(u16, mlx.mlx_array_data_uint8(mtp_norm).?[0..2], .little));

        try t.expect(w.get("language_model.lm_head.weight") != null);
        try t.expect(w.get("model.visual.patch_embed.bias") != null);
    }

    {
        var cfg_off = cfg;
        cfg_off.overrides.mtp = false;
        var w = try model_weights.loadWeightsForConfig(io, a, model_dir, &cfg_off, false);
        defer w.deinit();
        try t.expect(w.get("language_model.model.layers.0.mlp.switch_mlp.gate_proj.weight") != null);
        try t.expect(w.get("language_model.mtp.layers.0.mlp.switch_mlp.gate_proj.weight") == null);
        try t.expect(w.get("language_model.mtp.pre_fc_norm_hidden.weight") == null);
        try t.expect(w.get("model.visual.patch_embed.bias") == null);
    }

    const split_all = try model_weights.residentWeightBytes(io, a, model_dir, true, true, false);
    try t.expectEqual(@as(u64, 66), split_all.trunk);
    try t.expectEqual(@as(u64, 14), split_all.mtp);
    const split_no_mtp_vis = try model_weights.residentWeightBytes(io, a, model_dir, false, false, false);
    try t.expectEqual(@as(u64, 62), split_no_mtp_vis.trunk);
    try t.expectEqual(@as(u64, 0), split_no_mtp_vis.mtp);
    const load_bill_no_mtp = (try residentLoadBytes(io, a, model_dir, &cfg, true, false)) orelse return error.TestUnexpectedResult;
    try t.expectEqual(@as(u64, 7 * 16_384), load_bill_no_mtp);
    const load_bill_text = (try residentLoadBytes(io, a, model_dir, &cfg, false, false)) orelse return error.TestUnexpectedResult;
    try t.expectEqual(@as(u64, 6 * 16_384), load_bill_text);
    var tiny_cfg = cfg;
    tiny_cfg.vocab_size = 1;
    tiny_cfg.hidden_size = 2;
    const load_bill_mtp = (try residentLoadBytes(io, a, model_dir, &tiny_cfg, true, true)) orelse return error.TestUnexpectedResult;
    try t.expectEqual(@as(u64, 10 * 16_384), load_bill_mtp);

    var conv_tmp = t.tmpDir(.{ .iterate = true });
    defer conv_tmp.cleanup();
    var conv_path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const conv_dir = conv_path_buf[0..try conv_tmp.dir.realPath(io, &conv_path_buf)];
    const conv_hdr = "{\"language_model.model.layers.0.self_attn.q_norm.weight\":{\"dtype\":\"BF16\",\"shape\":[1],\"data_offsets\":[0,2]}}";
    const conv_pad = std.mem.alignForward(usize, conv_hdr.len, 8);
    const conv_file = try a.alloc(u8, 8 + conv_pad + 2);
    defer a.free(conv_file);
    std.mem.writeInt(u64, conv_file[0..8], conv_pad, .little);
    @memset(conv_file[8 .. 8 + conv_pad], ' ');
    @memcpy(conv_file[8 .. 8 + conv_hdr.len], conv_hdr);
    @memcpy(conv_file[8 + conv_pad ..], std.mem.sliceAsBytes(&[_]u16{0x3f80}));
    try conv_tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = conv_file });
    var w_conv = try model_weights.loadWeightsForConfig(io, a, conv_dir, &cfg, false);
    defer w_conv.deinit();
    const conv_qnorm = w_conv.get("language_model.model.layers.0.self_attn.q_norm.weight") orelse return error.TestUnexpectedResult;
    try mlx.check(mlx.mlx_array_eval(conv_qnorm));
    try t.expectEqual(@as(u16, 0x3f80), std.mem.readInt(u16, mlx.mlx_array_data_uint8(conv_qnorm).?[0..2], .little));
}
