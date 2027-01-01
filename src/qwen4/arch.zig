//! Flash-Next (`qwen4_exp`) as the registry sees it: its one public face.
const std = @import("std");
const qwen4_forward = @import("qwen4_forward_call.zig");
const qwen4_exp = @import("qwen4_exp.zig");
const qwen4_common = @import("qwen4_common.zig");
const mlx = @import("../tensor.zig");
const trunk = @import("../trunk.zig");
const qwen4_state = @import("qwen4_state.zig");
const qwen4_sched = @import("qwen4_sched.zig");
const qwen4_qsa_select = qwen4_forward;
const qwen4_qsa_gather = qwen4_forward;
const qwen4_qsa_state = @import("qwen4_qsa_state.zig");
const qwen4_mtp = qwen4_forward;
const qwen4_hc = qwen4_forward;
const qwen4_ssm_group = @import("qwen4_ssm_group.zig");
const unit_call = @import("../unit_call.zig");
const layer_weights = @import("../layer_weights.zig");
const kv_quant = @import("../kv_quant.zig");
const mtp_mod = @import("../mtp.zig");
const log = @import("../log.zig");
const admission = @import("../arch/config.zig");
const arch_meta = @import("../arch/meta.zig");
const arch_handle = @import("../arch/handle.zig");
const traits = @import("../arch/traits.zig");
const tp_kit = @import("../arch/tp_kit.zig");
const tp = @import("../tp_types.zig");
const qwen4_tp = @import("qwen4_tp.zig");
const expectError = @import("../test_expect.zig").expectError;
const Trunk = trunk.Trunk;

pub const model_types = arch_meta.archs.qwen4.model_types;
pub const Config = @import("../model.zig").ModelConfig;
pub const Model = *Trunk;
pub const State = qwen4_state.State;
pub const Ctx = qwen4_state.Ctx;

const StateHooks = struct {
    pub fn init(self: *State, args: arch_handle.InitArgs) anyerror!?Trunk.ExpertStreamParts {
        return loadState(self, args);
    }

    pub fn verifyRowsGrouped(t: *Trunk, token_rows: []const mlx.mlx_array, ctxs: []const *trunk.ForwardCtx) bool {
        return qwen4_forward.qwen4VerifyRowsEligible(t, token_rows, ctxs);
    }

    pub fn forwardVerifyRowsGrouped(t: *Trunk, token_rows: []const mlx.mlx_array, ctxs: []const *trunk.ForwardCtx, out_logits: []mlx.mlx_array, out_last: []mlx.mlx_array, out_all: []mlx.mlx_array) anyerror!void {
        return qwen4_forward.forwardQwen4VerifyRows(t, token_rows, ctxs, out_logits, out_last, out_all);
    }

    pub fn applyHeadKvQuant(t: *Trunk, kv: kv_quant.KVQuantConfig) anyerror!void {
        return qwen4_mtp.qwen4MtpApplyKvQuant(t, kv);
    }

    pub fn buildDraftRerank(t: *Trunk) anyerror!bool {
        return qwen4_mtp.qwen4BuildDraftRerank(t);
    }

    pub fn draftShortlists(t: *Trunk, x: mlx.mlx_array, suppress: ?mlx.mlx_array, out: []mtp_mod.Shortlist) anyerror!bool {
        return qwen4_mtp.qwen4DraftShortlistsBatched(t, x, suppress, out);
    }

    pub fn markHeadCheckpoint(t: *Trunk, row: usize) anyerror!void {
        return qwen4_mtp.qwen4MtpMarkQsaLeftover(t, row);
    }

    pub fn releaseGroup(t: *Trunk, ctx: *trunk.ForwardCtx) anyerror!void {
        return qwen4_ssm_group.ssmGroupRelease(t, ctx);
    }

    pub fn dropGroup(t: *Trunk, entries: []trunk.SSMCacheEntry) anyerror!void {
        return qwen4_ssm_group.ssmGroupDrop(t, entries);
    }

    pub fn warmDraftTokens(t: *Trunk, ctxs: []const *trunk.ForwardCtx, tokens: []const []const u32) void {
        qwen4_hc.warmDraftPle(t, ctxs, tokens);
    }
};

pub fn exportStateHooks() void {
    comptime {
        unit_call.verifySigs(qwen4_state.HookSigs, StateHooks);
        unit_call.exportAll("sushi_qwen4_state_", StateHooks);
    }
}

comptime {
    unit_call.verifySigs(qwen4_state.HookSigs, StateHooks);
    if (!@import("build_options").host_tier and @import("../shared_cell.zig").isUnitOwner(.qwen4)) exportStateHooks();
}

fn loadState(self: *State, args: arch_handle.InitArgs) anyerror!?Trunk.ExpertStreamParts {
    const allocator = args.allocator;
    const config = args.config.*;
    const weights = args.weights;
    const weight_prefix = args.prefix;
    const name_buf = args.name_buf;
    const s = args.s;
    const owned_bf16 = args.owned_bf16;
    var extra: std.ArrayList(mlx.mlx_array) = .empty;
    defer extra.deinit(allocator);
    var extra_taken = false;
    errdefer if (!extra_taken) for (extra.items) |a| {
        _ = mlx.mlx_array_free(a);
    };
    var mb: [160]u8 = undefined;
    var mixer = try layer_weights.loadHcWeights(weights, &config, std.fmt.bufPrint(&mb, "{s}.hyper_connection_mixer", .{weight_prefix}) catch unreachable, false, config.hc_count, config.hidden_size, &extra, allocator, s);
    try layer_weights.bindHcLinears(&mixer, &config);
    if (extra.items.len > 0) {
        const eval_vec = mlx.mlx_vector_array_new_data(extra.items.ptr, extra.items.len);
        defer _ = mlx.mlx_vector_array_free(eval_vec);
        try mlx.check(mlx.mlx_eval(eval_vec));
        const old = owned_bf16.* orelse &[_]mlx.mlx_array{};
        const merged = try std.mem.concat(allocator, mlx.mlx_array, &.{ old, extra.items });
        if (owned_bf16.*) |o| allocator.free(o);
        owned_bf16.* = merged;
        extra_taken = true;
    }
    if (config.indexer_n_heads > 0 or config.indexer_budget > 0) {
        try qwen4_qsa_state.checkQsaCompressRatio(config.indexer_compress_ratio);
    }
    const eos: u32 = config.ngram_eos;
    const st = try allocator.create(qwen4_exp.Qwen4State);
    {
        errdefer allocator.destroy(st);
        if (config.ple_layer_idx >= 0) {
            const cache_ram_bytes = qwen4_exp.ngramCacheRamBytes(&config);
            const cap: qwen4_exp.NgramTable.CacheLimit = .{
                .rows = qwen4_exp.ngramRowCacheCapRowsWithEnv(cache_ram_bytes, config.engramOptions().pins),
                .bytes = qwen4_exp.ngramRowCacheBytes(&config),
            };
            st.* = .{
                .hash = try qwen4_exp.NgramHash.init(config.vocab_size, config.ngram_size, config.heads_per_ngram, config.ngram_vocab_base, config.ngram_vocab_divisor, config.ngram_seed, 0, eos),
                .table = switch (config.ngramTableSource()) {
                    .bf16_override => blk: {
                        const dir = config.ngram_bf16_dir.?;
                        log.info("[qwen4] ngram table from the bf16 shards in {s} (SUSHI_NGRAM_BF16_DIR)\n", .{dir});
                        break :blk try qwen4_exp.NgramTable.openBf16WithCap(allocator, dir, cache_ram_bytes, cap);
                    },
                    .bf16_streamed => try qwen4_exp.NgramTable.openBf16WithCap(allocator, config.expert_source_dir orelse return error.MissingExpertSourceDir, cache_ram_bytes, cap),
                    .quantized => blk: {
                        const model_dir = config.expert_source_dir orelse if (config.ngram_table_path) |p| std.fs.path.dirname(p) else null;
                        if (model_dir) |dir| {
                            if (config.ngram_sharded) {
                                break :blk try qwen4_exp.NgramTable.openBf16WithCap(allocator, dir, cache_ram_bytes, cap);
                            }
                        }
                        break :blk try qwen4_exp.NgramTable.openWithCap(config.ngram_table_path orelse return error.MissingNgramTable, cache_ram_bytes, cap);
                    },
                },
            };
        } else {
            st.* = .{
                .hash = .{
                    .ngram_size = 2,
                    .heads_per_ngram = 0,
                    .n_heads = 0,
                    .eos = eos,
                    .multipliers = @splat(0),
                    .vocab = @splat(0),
                    .offsets = @splat(0),
                    .total_rows = 0,
                },
                .table = qwen4_exp.NgramTable.empty(),
            };
        }
    }
    errdefer {
        st.deinit();
        allocator.destroy(st);
    }
    if (config.ple_layer_idx >= 0) {
        if (st.table.rows != st.hash.total_rows or st.table.dim * st.hash.n_heads != config.ple_embed_dim) {
            log.err("[qwen4] ngram_table.bin geometry {d}x{d} does not match the config ({d} rows, {d} heads x dim)\n", .{ st.table.rows, st.table.dim, st.hash.total_rows, st.hash.n_heads });
            return error.NgramTableMismatch;
        }
    }
    const skip_warm = if (comptime @import("build_options").test_seams) config.test_skip_warm else false;
    var stream: ?Trunk.ExpertStreamParts = null;
    errdefer if (stream) |parts| {
        parts.engine.deinit();
        allocator.destroy(parts.engine);
        if (parts.imatrix) |c| c.deinit();
    };
    if (config.expert_streaming) {
        stream = try Trunk.initExpertStreamWithOptions(allocator, &config, s, .{ .defer_resident_load = true });
        const eng = stream.?.engine;
        if (eng.plan.resident) {
            try eng.startAsyncResidentLoad();
        } else if (!skip_warm) {
            try eng.startAsyncWarmCache();
        }
    }
    var mtp = try qwen4_mtp.loadQwen4Mtp(allocator, config, weights, name_buf, s);
    errdefer if (mtp) |*m| m.deinit(allocator);
    if (config.expert_streaming) {
        if (mtp) |*mtp_head| try qwen4_mtp.evalQwen4MtpResident(mtp_head);
    }
    var ones_hidden: ?mlx.mlx_array = null;
    errdefer if (ones_hidden) |o| {
        _ = mlx.mlx_array_free(o);
    };
    if (arch_config.hyperConnected(&config)) {
        const one_val = try trunk.bf16Scalar(1.0, s);
        defer _ = mlx.mlx_array_free(one_val);
        const h_shape = [_]c_int{@intCast(config.hidden_size)};
        ones_hidden = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_full(&ones_hidden.?, &h_shape, 1, one_val, .bfloat16, s));
    }
    if (config.ple_layer_idx >= 0) {
        log.info("[qwen4] n-gram table {d} rows x {d} ({d}-bit, {s}), PLE at layer {d}, QSA budget {d}/{d}\n", .{ st.table.rows, st.table.dim, st.table.bits, if (st.table.bf16 != null) "sharded pread" else "direct pread", config.ple_layer_idx, config.indexer_budget, config.indexer_compress_ratio });
        if (stream) |parts| {
            const p = parts.engine.plan;
            st.table.enforcePageCacheHeadroom(
                p.cache_bytes +| p.workspace_bytes +| p.bounce_bytes,
                qwen4_exp.ngramCacheRamBytes(&config),
            );
        }
        const store = @import("../engram_store_types.zig");
        const rc = st.table.row_cache;
        const bytes = if (rc) |r| store.RowCache.bytesFor(r.keys.len, r.wl, r.sl) else 0;
        var label: [96]u8 = undefined;
        log.info("[engram] N-gram total={d:.2} GB RAM, row_cache={s}, mode={s}, config={s}, tune via --engram-cache-rows or WebUI Advanced\n", .{
            @as(f64, @floatFromInt(bytes)) / 1e9,                                                    store.cacheLabel(&label, if (rc) |r| r.keys.len else 0, bytes),
            if (st.table.isMapped()) "mmap+page_cache" else if (rc != null) "RowCache" else "pread", @tagName(config.engramOptions().rows_source),
        });
        if (!skip_warm) st.table.startWarm();
    } else {
        log.info("[qwen4] PLE disabled, QSA budget {d}/{d}\n", .{ config.indexer_budget, config.indexer_compress_ratio });
    }
    self.* = .{
        .model = st,
        .mixer = mixer,
        .mtp = mtp,
        .decode_async_ladder = qwen4_common.qwen4DecodeLadderStride(
            if (std.c.getenv("SUSHI_DECODE_ASYNC_LADDER")) |v| std.mem.span(v) else null,
        ),
        .ones_hidden = ones_hidden,
    };
    return stream;
}

pub const packs = struct { // slot:packs (S2h)
    pub const product = "Qwen3.8-Flash-Next";
    pub const aliases = [_]@import("../arch/config.zig").Alias{
        .{ .name = "qwen3.8-flash-next", .tag = "2bpw", .repo = "beamster/Qwen3.8-Flash-Next-Sushi-STQ-2bpw", .tier_gb = 48, .recommend_gb = 32, .serve_flags = "--mtp --kv-quant 8 --mtp-head-kv-quant --qwen-gdn 16 --ctx-size 131072 --max-tokens 32000 --prefix-cache-disk 20GB --temp 1" },
        .{ .name = "qwen3.8-flash-next", .tag = "2.75bpw", .repo = "beamster/Qwen3.8-Flash-Next-Sushi-STQ-2.75bpw", .is_default = true, .tier_gb = 64, .recommend_gb = 64, .serve_flags = "--mtp --kv-quant 8 --mtp-head-kv-quant --qwen-gdn 16 --ctx-size 250000 --max-tokens 32000 --prefix-cache-disk 20GB --temp 1" },
        .{ .name = "qwen3.8-flash-next", .tag = "4bpw", .repo = "beamster/Qwen3.8-Flash-Next-Sushi-STQ-4bpw", .tier_gb = 96, .recommend_gb = 96, .serve_flags = "--mtp --kv-quant 8 --mtp-head-kv-quant --ctx-size 500000 --prefill-chunk-max 2048 --max-tokens 64000 --prefix-cache-disk 20GB --temp 1" },
        .{ .name = "qwen4-35b-a3b", .tag = "2.25bpw", .repo = "beamster/Qwen4-35B-A3B-Sushi-STQ-2.25bpw", .tier_gb = 24, .recommend_gb = 16, .serve_flags = "--memory-budget-gb 10 --mtp --kv-quant 8 --mtp-head-kv-quant --qwen-gdn 16 --ctx-size 32768 --max-tokens 16000 --prefix-cache-disk 20GB --temp 1" },
        .{ .name = "qwen4-35b-a3b", .tag = "3bpw", .repo = "beamster/Qwen4-35B-A3B-Sushi-STQ-3bpw", .tier_gb = 24, .recommend_gb = 24, .serve_flags = "--mtp --kv-quant 8 --mtp-head-kv-quant --qwen-gdn 16 --ctx-size 32768 --max-tokens 16000 --prefix-cache-disk 20GB --temp 1" },
        .{ .name = "qwen4-35b-a3b", .tag = "4bpw", .repo = "beamster/Qwen4-35B-A3B-Sushi-STQ-4bpw", .is_default = true, .tier_gb = 32, .recommend_gb = 32, .serve_flags = "--mtp --kv-quant 8 --mtp-head-kv-quant --ctx-size 131072 --max-tokens 32000 --prefix-cache-disk 20GB --temp 1" },
    };
};
/// A streamed Sushi EXL3 pack keeps its MTP head, whose resident tensors carry the canonical `language_model.mtp.` keys.
pub const streamed_mtp_head = struct {
    pub const phrase = "a Sushi EXL3 Qwen3.8-Flash-Next pack";
    pub fn supported(layout: @import("../expert_quant.zig").Layout) bool {
        return layout == .trellis_k4;
    }
};

pub const flags = @import("qwen4_flags.zig"); // slot:flags (S2h)

pub const drafter = @import("qwen4_drafter.zig");
pub const spec_rounds = struct {};

pub const load = @import("qwen4_load.zig");

pub const sched = @import("qwen4_sched.zig"); // slot:sched (S2b)

pub const prefix = @import("qwen4_prefix.zig"); // slot:prefix (S2c)

pub const bill = @import("qwen4_bill.zig"); // slot:bill (S2d)
pub const kv_offload = bill.kv_offload;
pub const offload = @import("qwen4_offload.zig");

comptime {
    std.debug.assert(bill.max_offload_layers == offload.max_offload_layers);
}

pub const kernels = struct {
    pub const batchedGatherOn = qwen4_forward.qsaBatchedGatherOn;
    pub const batchedGatherFloor = qwen4_forward.qsaBatchedGatherFloor;
    pub const scoreFusedFor = qwen4_qsa_select.qsaScoreFusedActiveFor;
    pub const warmEnvCaches = qwen4_forward.warmQsaEnvCaches;
    pub const diagArmed = @import("qwen4_profile_env.zig").profileArmed;

    pub fn sharedFoldEngaged() void {
        @import("../log.zig").info("[qwen] shared expert rides the routed launches engaged\n", .{});
    }

    pub fn moeStandin() traits.MoeStandin {
        const s = qwen4_common.qwen4Standin();
        return .{ .moe_shared = s.moe_shared, .moe_router = s.moe_router, .moe_gateup = s.moe_gateup, .moe_down = s.moe_down };
    }
};

const config_file = @import("qwen4_config.zig");
const arch_config = @import("../arch/config.zig");
pub const config_types = arch_meta.archs.qwen4.config_types;
pub const discovery_types = config_types;
pub const config_facts: arch_config.Facts = .{ .interleave_chunk = 2048, .thinks_by_default = true, .hyper_connected = true, .long_ctx_gated = true, .sushi_quant_memory_bill = true, .thinking_off_checkpoint = true, .skips_mtp_weights_when_off = true, .expert_source = .language_model_banks, .ssd_tables = &.{".ple.ple_embedding.ngram_embedding.shard_"}, .resident_bf16 = true, .mtp_adaptive_calibrated = true, .mtp_head_markers = &.{ "\"language_model.mtp.fc_hidden.weight\"", "\"mtp.fc_hidden.weight\"" }, .streams_rate_groups = true, .mtp_draft_temp = 1.0, .cost_layout = .long, .reads_yarn = true, .static_chunk_max = 16384, .static_chunk_default = 4096 };
pub const pack_layout: arch_config.PackLayout = .{ .prefix = "language_model.model", .head = .{ .layer = "language_model.mtp.layers.0" }, .streams_groups = true };
pub const parseConfig = config_file.parseFamily;
pub const parseDir = config_file.parseDir;
pub const samplingDefaults = config_file.samplingDefaults;

pub const TpModelSpec = qwen4_tp.TpModelSpec;
pub const tp_arch_token: tp.contract.TpArchToken = tp.contract.bindModel(TpModelSpec);
pub const tpShardSpec = qwen4_tp.tpShardSpec;
pub const tpConfigDigest = qwen4_tp.tpConfigDigest;

/// Propagates load-stamped loop state (`active`, `depth`, `trained_passes`, `cd_omega`, `cd_ref`, etc.)
/// from the loaded trunk's config back to the caller's `ModelConfig` for `/props`, `/v1/models`, and billing.
pub fn adoptLoaded(config: *Config, loaded: *const Config) void {
    config.loop = loaded.loop;
    config.lora = loaded.lora;
    config.kv_offload_active = loaded.kv_offload_active;
    config.kv_offload_slab_bytes = loaded.kv_offload_slab_bytes;
    if (loaded.engram_host_bytes) |bytes| config.engram_host_bytes = bytes;
}

pub fn kvOffloadEffective(config: *const Config) bool {
    const attn_layers = config.attnCacheLayerCount();
    if (attn_layers == 0 or attn_layers > bill.max_offload_layers) return false;
    if (config.kv_offload_active) return true;
    const mode = @import("../runtime_state.zig").activeKvOffloadMode().value;
    return mode == .on and bill.pageGeometryFor(config, 16).offloaded_layers > 0;
}

/// Resident GPU weight bytes (loop or regular LoRA adapter) and headroom-gated host PLE `NgramRowCache` bytes held beside the trunk.
pub fn residentExtra(config: *const Config) u64 {
    return qwen4_exp.ngramRowCacheBytes(config) +| config.loop.residentBytes() +| config.lora.residentBytes();
}

pub const media = @import("qwen4_media.zig"); // slot:media (S2f)

pub const kld = @import("qwen4_kld.zig");
test {
    _ = @import("qwen4_kld.zig");
}

pub fn init(io: std.Io, allocator: std.mem.Allocator, config: Config, weights: *trunk.Weights, s: mlx.mlx_stream) !Trunk {
    @import("../log.zig").info("[qwen4] forwards: on Sushi Cooler, the engine of our own\n", .{});
    {
        const trellis_kernels = @import("sushi_trellis").kernels;
        if (config.expert_layout == .trellis_k4) {
            try trellis_kernels.prepareGemmNax(config.expertDecode(), if (config.expert_tile_order == .pair_major) .tile_major else .pack, s);
            if (config.mtp_expert_quant) |m| {
                try trellis_kernels.prepareGemmNax(config.mtpExpertDecode(), if (m.tile_order == .pair_major) .tile_major else .pack, s);
            }
        }
        if (config.trunk_quant) |dec| try trellis_kernels.prepareGemmNax(dec, .pack, s);
    }
    if (config.indexer_budget != 0) {
        try qwen4_qsa_select.qsaScoreFusedArm(s);
        try qwen4_qsa_gather.qsaNaxArm(s);
    }
    var xfm = try Trunk.initTrunk(io, allocator, config, weights, s);
    errdefer {
        // Join any in-flight background expert SSD read BEFORE releasing trunk/arch state.
        if (xfm.expert_stream) |eng| {
            eng.deinit();
            allocator.destroy(eng);
            xfm.expert_stream = null;
        }
        if (xfm.arch_state.getMut(qwen4_state.State)) |qs| qs.deinit(allocator);
        xfm.arch_state.clear();
        xfm.deinitTrunk();
    }
    xfm.config.engram_host_bytes = if (qwen4_state.ofConst(&xfm).model) |qs_m| qs_m.table.hostBytes() else 0;
    if (qwen4_state.ofConst(&xfm).mtp != null and mlx.streamIsGpu(s) and !@import("../tensor/core.zig").planActive()) {
        xfm.mtp_chain_buffers = try @import("../mtp_gate.zig").ChainBuffers.init();
    }
    if (xfm.config.loop.spec.isRequested() and xfm.config.lora.spec.isRequested()) {
        return error.LoraUnsupportedFormat;
    }
    if (xfm.config.loop.spec.isRequested()) {
        const qwen4_loop_rt = @import("qwen4_loop_rt.zig");
        const model_dir = if (xfm.config.expert_source_dir) |d|
            d
        else if (xfm.config.ngram_table_path) |p|
            std.fs.path.dirname(p) orelse ""
        else
            "";
        const loop_layers: ?[]trunk.MoeLayerWeights = xfm.moe_layers;
        var loop_owned = std.ArrayList(mlx.mlx_array).empty;
        errdefer for (loop_owned.items) |a| {
            _ = mlx.mlx_array_free(a);
        };
        defer loop_owned.deinit(allocator);
        if (try qwen4_loop_rt.loadForConfigLayers(io, allocator, &xfm.config, model_dir, s, loop_layers, &loop_owned)) |rt| {
            qwen4_state.of(&xfm).loop = rt;
            if (loop_owned.items.len > 0) {
                // Folded banks join the trunk's owned set so they outlive this scope and
                // are freed with the trunk; `appendWeights` also re-appends them for Cooler.
                if (xfm.moe_owned_bf16) |prev| {
                    const merged = try allocator.alloc(mlx.mlx_array, prev.len + loop_owned.items.len);
                    @memcpy(merged[0..prev.len], prev);
                    @memcpy(merged[prev.len..], loop_owned.items);
                    allocator.free(prev);
                    xfm.moe_owned_bf16 = merged;
                } else {
                    xfm.moe_owned_bf16 = try allocator.dupe(mlx.mlx_array, loop_owned.items);
                }
                loop_owned.clearRetainingCapacity();
            }
            var loop_line_buf: [256]u8 = undefined;
            if (flags.loopBootLine(&xfm.config, .{ .loop = xfm.config.loop.spec }, rt.meta, &loop_line_buf)) |ll| {
                @import("../log.zig").info("{s}\n", .{ll});
            }
        }
    }
    if (xfm.config.lora.spec.isRequested()) {
        const qwen4_attn = @import("qwen4_attn_call.zig");
        if (try qwen4_attn.loadLoraForConfig(io, allocator, &xfm.config, s)) |lr| {
            qwen4_state.of(&xfm).lora = lr;
            var lora_line_buf: [256]u8 = undefined;
            if (flags.loraBootLine(&xfm.config, lr.active_layers, lr.active_pairs, &lora_line_buf)) |ll| {
                @import("../log.zig").info("{s}\n", .{ll});
            }
        }
    }
    try qwen4_cooler.ownBuiltWeights(&xfm);
    if (kvOffloadEffective(&xfm.config)) {
        const bills_policy = @import("../billing/policy.zig");
        const kv = bills_policy.configuredKvQuantFor(&xfm.config);
        const kv_bits: u8 = if (kv.isQuant()) kv.bits else 16;
        var geom = bill.pageGeometryFor(&xfm.config, kv_bits);
        const has_mtp = qwen4_state.ofConst(&xfm).mtp != null;
        const off_layers: u16 = geom.offloaded_layers;
        if (off_layers > 0) {
            const conc: u32 = @max(xfm.config.max_concurrent, 1);
            const min_slabs = geom.requiredSlabs(conc, 4);
            const pool_bytes: u64 = if (xfm.config.kv_offload_slab_bytes > 0)
                xfm.config.kv_offload_slab_bytes
            else
                @import("../runtime_state.zig").kvOffloadRamOverrideBytes();
            const asked_slabs: u64 = if (pool_bytes > 0)
                pool_bytes / geom.page_bytes
            else
                min_slabs;
            const n_slabs: u32 = @intCast(@max(asked_slabs, min_slabs));
            // Short warmup stages (`<= 256` tok) stay dense-only, so size `max_slots` directly to
            // `conc` (maximizing per-window pin headroom on tight benchmark pools).
            const max_slots: u8 = @intCast(@min(@max(conc, 1), offload.max_slots_cap));
            // When `n_slabs` has headroom above `requiredSlabs(max_slots, 4)`, raise per-window pin budget
            // up to `32768 / max_slots` (keeping total joined window pins <= 32768 = 4 MiB ring) so
            // 4096-row wide prefill chunks (both tiled and M5 Max NAX `.rows`) run in 1 pass up to ~390K
            // tokens (c=1) / ~98K tokens (c=4) and depth-6 MTP verify never hits `TooManyMisses`/`TooManyPins`.
            const tail_slabs: u64 = geom.activeTailSlabs(max_slots);
            const win_denom: u64 = @as(u64, max_slots) * @max(@as(u64, geom.max_pinned_windows), 1);
            if (n_slabs > tail_slabs + 64 and win_denom > 0) {
                const avail_per_win: u64 = (@as(u64, n_slabs) - tail_slabs - 64) / win_denom;
                const per_slot_cap: u64 = @max(@as(u64, 32_768) / @as(u64, max_slots), 8192);
                const boosted: u32 = @intCast(@min(per_slot_cap, avail_per_win));
                if (boosted > geom.max_unique_pages_per_window) {
                    geom.max_unique_pages_per_window = boosted;
                }
            }
            const topk_blocks: u32 = @intCast(@max(xfm.config.indexer_budget / @max(xfm.config.indexer_compress_ratio, 1), 1));
            var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
            const dir = resolveOffloadDir(io, &dir_buf);
            try @import("../io_util.zig").makeDirPath(io, dir);
            // Trunk QSA layers only: the MTP head stays strictly RAM-resident in a bounded local window
            // (`<= indexer_budget`), eliminating SSD misses and `.kvp` spill on draft steps.
            const min_page_tokens: u64 = @max(@as(u64, geom.page_tokens), 1);
            const ctx_cap: u64 = @max(@as(u64, xfm.config.contextWindow()), @as(u64, xfm.config.contextCap()));
            const needed_pages: u32 = @intCast((ctx_cap + min_page_tokens - 1) / min_page_tokens + 64);
            const max_pages: u32 = @max(@as(u32, 262_144), needed_pages);
            const rt = try offload.Runtime.create(allocator, .{
                .hkv = xfm.config.num_key_value_heads,
                .head_dim = xfm.config.head_dim,
                .ratio = @max(xfm.config.indexer_compress_ratio, 1),
                .trunk_kv = kv,
                .mtp_kv = null,
                .offloaded_layers = off_layers,
                .mtp_layer_ord = null,
                .geometry = geom,
                .n_slabs = n_slabs,
                .max_slots = max_slots,
                .max_pages = max_pages,
                .dir = dir,
                .entries_per_window = @max(@as(u32, max_slots) * topk_blocks * 16, 8192),
                .max_tail_rows_per_window = @max(@as(u32, max_slots) * 16, 128),
                .prefill_entries = 2_113_536, // 4096 rows * 512 (NAX) or 1024 tiles * 2064 (tiled) in 1 pass (8 MiB x 2)!
                .prefill_max_tiles = 4096,
            });
            qwen4_state.of(&xfm).kv_offload = rt;
            xfm.config.kv_offload_active = true;
            xfm.config.kv_offload_slab_bytes = @as(u64, n_slabs) * geom.page_bytes;
            @import("../log.zig").info(
                "[qwen4] SSD KV offload enabled: {d} trunk layers (mtp={s}), {d} x {d}B slabs ({d} MiB), dir={s}\n",
                .{ off_layers, if (has_mtp) "local" else "off", n_slabs, geom.page_bytes, (@as(u64, n_slabs) * geom.page_bytes) / (1024 * 1024), dir },
            );
        }
    }
    try settleExpertStream(allocator, &xfm);
    // Commit and synchronously wire Metal residency sets for all weights + resident/warmed expert slabs before serving.
    mlx.engine.touchSync();
    return xfm;
}

fn settleExpertStream(allocator: std.mem.Allocator, xfm: *Trunk) !void {
    const eng = xfm.expert_stream orelse return;
    // Join any background expert SSD read strictly before setting the loop visit schedule
    // (`setVisitSchedule` refuses concurrent mutation with `error.AsyncLoadActive` while `async_task != null`).
    try eng.awaitAsyncResidentLoad();
    try eng.awaitAsyncWarmCache();
    if (qwen4_state.ofConst(xfm).loop) |rt| if (rt.isActive()) {
        try @import("qwen4_loop_rt.zig").syncVisitScheduleWith(allocator, xfm, rt);
    };
}

fn resolveOffloadDir(io: std.Io, buf: *[std.fs.max_path_bytes]u8) []const u8 {
    var override_buf: [std.fs.max_path_bytes]u8 = undefined;
    return @import("../disk_placement_client.zig").kvOffloadDir(@import("../runtime_state.zig").activeKvOffloadDir(io, &override_buf), buf);
}

pub fn deinit(xfm: Model) void {
    tp_kit.deinitWithTp(xfm, deinitLocal);
}

fn deinitLocal(xfm: Model) void {
    const rt = if (xfm.arch_state.getMut(qwen4_state.State)) |qs| blk: {
        const r = qs.kv_offload;
        qs.kv_offload = null;
        break :blk r;
    } else null;
    if (xfm.arch_state.getMut(qwen4_state.State)) |qs| qs.deinit(xfm.allocator);
    xfm.arch_state.clear();
    xfm.deinitTrunk();
    if (rt) |r| r.destroy();
}

const qwen4_cooler = @import("qwen4_cooler.zig");

/// What the shared Sushi Cooler contract suite asks of this arch (`src/cooler_contract_test.zig`).
pub const cooler_contract = @import("qwen4_contract.zig");

/// A Cooler load runs on the engine's stream.
pub const coolerGap = qwen4_cooler.coolerGap;

/// The pipeline manifest a Qwen load reads and writes (`arch/cooler_pipelines.zig`): kernels follow the pack's shapes
/// and formats, never its weights, so two packs alike in these share one.
/// The served warm's packed gather past the indexer's budget (`qwen4_qsa.warmPackedGather`), over the warm's cache.
pub const warmPackedGather = qwen4_forward.warmPackedGather;

/// Output logit dtypes emitted by forward passes, preserving sample-arena sizing contracts during warm.
pub const warm_logits_dtypes: []const mlx.mlx_dtype = &.{.bfloat16};

pub fn coolerPipelineScope(config: *const Config) [16]u8 {
    const manifest = @import("../pipeline_manifest.zig");
    var d: manifest.Digest = .{};
    d.add("model type", config.model_type);
    d.addInt("mtp fc q8", @intFromBool(@import("qwen4_common.zig").fcQ8Enabled()));
    for ([_]struct { []const u8, u64 }{
        .{ "layers", config.num_hidden_layers },                                             .{ "hidden", config.hidden_size },
        .{ "heads", config.num_attention_heads },                                            .{ "vocab", config.vocab_size },
        .{ "experts", config.num_experts },                                                  .{ "expert width", config.moe_intermediate_size },
        .{ "indexer budget", config.indexer_budget },                                        .{ "indexer head dim", config.indexer_head_dim },
        .{ "kda sigmoid gate", @intFromBool(config.kda_sigmoid_out_gate) },                  .{ "ple layer", @as(u32, @bitCast(config.ple_layer_idx)) },
        .{ "expert layout", @backingInt(config.expert_layout) },                             .{ "codebook", @backingInt(config.expert_quant_codebook) },
        .{ "window", @backingInt(config.expert_quant_window) },                              .{ "table", config.expert_quant_table orelse 0xff },
        .{ "rate", config.expert_quant_rate.n },                                             .{ "rates lo", @truncate(config.expert_quant_rates orelse 0) },
        .{ "rates hi", @truncate((config.expert_quant_rates orelse 0) >> 64) },              .{ "tile order", @backingInt(config.expert_tile_order) },
        .{ "expert rate groups", config.expert_rate_groups },                                .{ "quant bits", config.quant_bits },
        .{ "quant group", config.quant_group_size },                                         .{ "quant mode", @backingInt(config.quant_mode) },
        .{ "quant overrides", config.quant_overrides_hash },                                 .{ "trunk codebook", if (config.trunk_quant) |t| @backingInt(t.codebook) else 0xff },
        .{ "trunk window", if (config.trunk_quant) |t| @backingInt(t.window) else 0xff },    .{ "trunk table", if (config.trunk_quant) |t| t.table orelse 0xff else 0xff },
        .{ "trunk rate", if (config.trunk_quant_rate) |r| r.n else 0 },                      .{ "mtp codebook", if (config.mtp_expert_quant) |m| @backingInt(m.codebook) else 0xff },
        .{ "mtp window", if (config.mtp_expert_quant) |m| @backingInt(m.window) else 0xff }, .{ "mtp table", if (config.mtp_expert_quant) |m| m.table orelse 0xff else 0xff },
        .{ "mtp rate", if (config.mtp_expert_quant) |m| m.rate.n else 0 },                   .{ "mtp tile order", if (config.mtp_expert_quant) |m| @backingInt(m.tile_order) else 0xff },
        .{ "kv offload", @intFromBool(kvOffloadEffective(config)) },
    }) |f| d.addInt(f[0], f[1]);
    // The loop as the launch asked for it + probed/loaded adapter identity: `stampLoopAvailability` stamps the
    // manifest digest, `delta_rms_match`, `w_dtype`, and `core_start..core_end` before `beginPipelinesAsync`
    // reads this scope, and `loadForConfig` stamps the exact same values once loaded, so in-place `<model>/loop/`
    // adapter upgrades always invalidate cached pipeline manifests and warm markers while pure scalar/pass
    // runtime knobs (`depth`, `cd_omega`, `cd_ref`, `dir`) share compiled MSL kernels.
    const lp = config.loop;
    if (lp.spec.isRequested() or lp.active) {
        d.addInt("loop active", 1);
        d.addInt("loop digest", lp.digest);
        d.addInt("loop delta rms match", @intFromBool(lp.delta_rms_match));
        d.addInt("loop w dtype", lp.w_dtype_tag);
        d.addInt("loop core start", lp.core_start);
        d.addInt("loop core end", lp.core_end);
    }
    const lr = config.lora;
    if (lr.billedActive()) {
        d.addInt("lora active", 1);
        d.addInt("lora digest", lr.digest);
        d.addInt("lora w dtype", lr.w_dtype_tag);
        d.addInt("lora round", lr.round_tag);
    }
    @import("../arch/cooler_pipelines.zig").addRecipeEnv(&d);
    return d.hex();
}

pub fn resetCache(xfm: Model) !void {
    return tp_kit.resetCacheWithTp(xfm, null, resetCacheLocal);
}

fn resetCacheLocal(xfm: Model) !void {
    if (qwen4_state.ofConst(xfm).kv_offload) |rt| rt.resetAllSlots();
    return xfm.resetTrunk();
}

fn trunkWarmMarker(scope: [16]u8, kv: @import("../kv_quant.zig").KVQuantConfig) [16]u8 {
    const manifest = @import("../pipeline_manifest.zig");
    var d: manifest.Digest = .{};
    d.add("qwen4 trunk warm", &scope);
    @import("../arch/cooler_pipelines.zig").addKvQuantDigest(&d, kv);
    return d.hex();
}

pub fn warmup(xfm: Model) !void {
    return tp_kit.warmupWithTp(xfm, warmupLocal);
}

fn warmupLocal(xfm: Model) !void {
    const cooler_pipelines = @import("../arch/cooler_pipelines.zig");
    const kv = @import("../billing/policy.zig").configuredKvQuantFor(&xfm.config);
    const marker: ?[16]u8 = if (!tp.on())
        (if (cooler_pipelines.settledScope()) |scope| trunkWarmMarker(scope, kv) else null)
    else
        null;
    if (cooler_pipelines.takeWarmMarker(marker, "[warm] qwen4 trunk warmup skipped: the manifest holds all trunk pipelines\n")) return;
    if (try qwen4_plan.warmTrunkDry(xfm, kv)) {
        cooler_pipelines.recordWarmMarker("qwen4 trunk warm", marker);
        return;
    }
    try xfm.warmupTrunk();
    cooler_pipelines.recordWarmMarker("qwen4 trunk warm", marker);
}

fn qwen4FollowerOps() qwen4_tp.RuntimeOps {
    const OpsImpl = struct {
        fn selfOf(raw: *anyopaque) Model {
            return @ptrCast(@alignCast(raw));
        }
        fn onWarmup(raw: *anyopaque) anyerror!void {
            return warmup(selfOf(raw));
        }
        fn onResetCache(raw: *anyopaque) anyerror!void {
            return resetCache(selfOf(raw));
        }
        fn onRunTokens(raw: *anyopaque, _: u64, ids_u32: []const u32, pos: u32) anyerror!void {
            const xfm = selfOf(raw);
            var ids_stack: [64]i32 = undefined;
            var ids_heap: ?[]i32 = null;
            defer if (ids_heap) |h| xfm.allocator.free(h);
            const ids_i32: []i32 = if (ids_u32.len <= ids_stack.len)
                ids_stack[0..ids_u32.len]
            else blk: {
                const h = try xfm.allocator.alloc(i32, ids_u32.len);
                ids_heap = h;
                break :blk h;
            };
            for (ids_u32, ids_i32) |tok, *dst| dst.* = @intCast(tok);
            const ids_arr = try mlx.newData(ids_i32.ptr, &[_]c_int{ 1, @intCast(ids_i32.len) }, .int32);
            defer _ = mlx.mlx_array_free(ids_arr);
            var ctx = xfm.defaultCtx();
            ctx.cache.step = pos;
            ctx.moe_seq_offset.* = pos;
            const out = try forward(xfm, &ctx, ids_arr);
            defer _ = mlx.mlx_array_free(out);
            try mlx.check(mlx.mlx_array_eval(out));
        }
        fn onDropReq(_: *anyopaque, _: u64) void {}
    };
    return .{
        .warmup = OpsImpl.onWarmup,
        .reset_cache = OpsImpl.onResetCache,
        .run_tokens = OpsImpl.onRunTokens,
        .drop_req = OpsImpl.onDropReq,
    };
}

/// Tensor-parallel follower loop connected exclusively through `tp.runFollower(FollowerContract)`.
pub fn followLoop(xfm: Model) !void {
    return qwen4_tp.runFollowerWithOps(xfm.allocator, @ptrCast(xfm), qwen4FollowerOps(), false);
}

pub fn followUntilWarmDone(xfm: Model) !void {
    return qwen4_tp.runFollowerWithOps(xfm.allocator, @ptrCast(xfm), qwen4FollowerOps(), true);
}

pub fn warmDryPipelines(xfm: Model, chunk: u32, beside: u32) !bool {
    return qwen4_plan.makeWarmPipelines(xfm, chunk, beside);
}

const qwen4_plan = @import("qwen4_plan.zig");
const qwen4_sample_plan = @import("qwen4_sample_plan.zig");

pub fn planRecord(xfm: Model, loaded_tower: ?*@import("../arch/media.zig").Tower) !void {
    const qs = qwen4_state.of(xfm);
    if (qs.plans != null or qs.recorded != null) return;
    if (qs.model == null) return;
    const bills_policy = @import("../billing/policy.zig");
    const bills_ledger = @import("../billing/ledger_plan.zig");
    const reach: usize = bills_ledger.recordReachForRoom(&xfm.config, bills_ledger.openLedgerRoom(&xfm.config));
    const kv = bills_policy.configuredKvQuantFor(&xfm.config);
    const joined: usize = qwen4_sched.rowCap(&xfm.config) orelse 1;
    const masks: qwen4_sample_plan.Masks = .{ .suppress = xfm.suppress_mask };
    var fallback_dry: ?@import("qwen_vision.zig").QwenVision = if (xfm.config.qwen_vision and xfm.config.vision_dynamic and loaded_tower == null)
        try @import("qwen_vision.zig").QwenVision.initDry(xfm.allocator, xfm.config)
    else
        null;
    defer if (fallback_dry) |*dt| dt.deinit();
    const vision_tower: ?*@import("qwen_vision.zig").QwenVision = if (xfm.config.qwen_vision and xfm.config.visionEnabled())
        (if (loaded_tower) |t| t.as(.qwen4, @import("qwen_vision.zig").QwenVision) else if (fallback_dry) |*dt| dt else null)
    else
        null;
    const max_patches: u64 = if (vision_tower != null) @import("../arch/media.zig").maxImagePatches(media.preproc(&xfm.config)) else 0;

    const cooler_pipelines = @import("../arch/cooler_pipelines.zig");
    const env_offload: cooler_pipelines.EnvelopeKvOffload = if (qs.kv_offload) |rt|
        cooler_pipelines.EnvelopeKvOffload.on(rt.geometry.page_bytes, @backingInt(kv_offload.policy), rt.n_slabs)
    else
        .off;
    const env_key: ?[32]u8 = if (cooler_pipelines.activeManifestKey()) |mk|
        qwen4_plan.envelopeKeyForOffload(mk, xfm, reach, kv, joined, vision_tower, max_patches, masks.suppress != null, env_offload)
    else
        null;
    if (cooler_pipelines.loadCachedPlanEnvelope(xfm.allocator, qwen4_plan.envelope_arch, env_key)) |loaded_in| {
        var loaded = loaded_in;
        defer loaded.deinit(xfm.allocator);
        qs.recorded = try qwen4_plan.restoreFromEnvelope(xfm, xfm.allocator, reach, kv, joined, masks, &loaded);
        return;
    }

    const p = try qwen4_plan.record(xfm, xfm.allocator, reach, kv, joined);
    errdefer {
        p.deinit();
        xfm.allocator.destroy(p);
    }
    try qwen4_sample_plan.record(xfm, p, masks);
    if (vision_tower) |t| {
        try qwen4_plan.recordEncode(p, .{ .tower = t, .max_patches = max_patches });
    }
    p.envelope_key = env_key;
    p.envelope_dirty = env_key != null;
    qs.recorded = p;
}

pub fn planArena(xfm: Model, chunk: u32) !?u64 {
    const qs = qwen4_state.ofConst(xfm);
    const p = qs.recorded orelse qs.plans orelse return null;
    const need = try qwen4_plan.regionAt(xfm, p, @min(@as(usize, chunk), p.reach));
    return p.billedArenaBytesWith(need);
}

pub fn planBuild(xfm: Model) !void {
    const qs = qwen4_state.of(xfm);
    if (qs.plans != null) return;
    if (qs.model == null) return;
    try planRecord(xfm, null);
    const p = qs.recorded orelse return;
    const chunk = @min(@import("../prefill_plan.zig").widestPrefillWidth(&xfm.config), p.reach);
    _ = try qwen4_plan.regionAt(xfm, p, chunk);
    const alias_eng = if (xfm.config.tail_alias_wide_arena)
        qwen4_plan.aliasEngineForServing(xfm.expert_stream)
    else
        null;
    try qwen4_plan.makeArenaWithBorrowBudget(xfm, p, alias_eng, .within_wide);
    if (p.envelope_dirty) qwen4_plan.saveEnvelope(p);
    qs.recorded = null;
    qs.plans = p;
}

pub fn sampleBegin(xfm: Model, mix: @import("../sampler.zig").Mix) !bool {
    return qwen4_sample_plan.begin(xfm, mix);
}

pub fn sampleToken(xfm: Model, lazy: mlx.mlx_array) !mlx.mlx_array {
    return qwen4_sample_plan.token(xfm, lazy);
}

pub fn sampleForced(xfm: Model, id: u32) !?mlx.mlx_array {
    return qwen4_sample_plan.forced(xfm, id);
}

pub fn sampleEnd(xfm: Model) !void {
    return qwen4_sample_plan.end(xfm);
}

pub fn sampleFail(xfm: Model) void {
    qwen4_sample_plan.fail(xfm);
}

pub fn forwardIds(xfm: Model, ids: []const i32) !?mlx.mlx_array {
    return qwen4_plan.idsInput(xfm, ids);
}

pub fn glueBegin(xfm: Model) !bool {
    const p = qwen4_state.ofConst(xfm).plans orelse return false;
    if (@import("../tensor/plan/plan_api.zig").current().mode != .off) return false;
    p.glue_guard = try p.host.beginNarrow();
    return true;
}

pub fn glueKeep(xfm: Model, arr: *mlx.mlx_array) !void {
    return qwen4_plan.keepGlue(xfm, arr);
}

pub fn glueEnd(xfm: Model) !void {
    if (qwen4_state.ofConst(xfm).plans) |p| try p.glue_guard.finish();
}

pub fn glueAbort(xfm: Model) void {
    if (qwen4_state.ofConst(xfm).plans) |p| p.glue_guard.deinit();
}

pub fn forward(xfm: Model, ctx: *trunk.ForwardCtx, ids: mlx.mlx_array) !mlx.mlx_array {
    // Only a batched GDN tick binds the persistent group, so no other arch has one to release.
    if (ctx.batch_slots == null) try qwen4_ssm_group.ssmGroupRelease(xfm, ctx);
    return qwen4_forward.forwardQwen4With(xfm, ctx, ids);
}

pub fn macroPrefillChunkMax(xfm: Model, ctx: *const trunk.ForwardCtx, base_step: usize) usize {
    return qwen4_forward.macroPrefillChunkMax(xfm, ctx, base_step);
}

pub fn forwardMacroPrefillIds(xfm: Model, ctx: *trunk.ForwardCtx, ids: []const i32) !mlx.mlx_array {
    try qwen4_ssm_group.ssmGroupRelease(xfm, ctx);
    try qwen4_forward.forwardMacroPrefill(xfm, ctx, ids);
    return mlx.mlx_array_new();
}

pub fn lmHeadForDraft(xfm: Model, x: mlx.mlx_array) !mlx.mlx_array {
    return xfm.lmHeadProject(x, false);
}

pub fn ownsModuleDecodeState(xfm: Model) bool {
    _ = xfm;
    return false;
}

const expert_bias_preset = @import("../expert_bias/preset.zig");
const expert_bias_contract = @import("../expert_bias/contract.zig");

/// Unified dimensionless log-weight tolerance scale (`delta in [0, 2.0]`) for `--expert-cache-bias`.
pub const cache_bias_scale: expert_bias_preset.CacheBiasScale = expert_bias_preset.CacheBiasScale.unified;

pub const ExpertBiasSpec = struct {
    pub const descriptor: expert_bias_contract.BiasSpecDescriptor = .{
        .arch = "qwen4",
        .supports_auto = true,
        .has_gap_sampler = true,
        .has_warmup_guard = true,
        .has_prefix_isolation = true,
        .preset_scale = cache_bias_scale,
    };

    pub fn routerScoreKind(_: *const Config) ?expert_bias_contract.RouterScoreKind {
        return .pre_softmax_logit;
    }
};

pub const expert_bias_token: expert_bias_contract.ExpertBiasToken = expert_bias_contract.bindModel(ExpertBiasSpec);

/// A quantized pack drops experts by its usage list; every streamed layout's router can favour the cached experts
/// with per-layer router-gap auto calibration at every named preset (`low|medium|high|max`).
pub fn expertStream(config: *const Config) admission.ExpertStreamTraits {
    const bf16 = config.expert_layout == .bf16_fused or config.expert_layout == .bf16_individual;
    return .{ .drop_expert = !bf16, .stq_experts = !bf16, .cache_bias = true };
}

pub const memory_bill = struct {
    pub const envelope_arch: []const u8 = qwen4_plan.envelope_arch;

    pub const OptionState = struct {
        gdn_f32: ?bool = null,
    };

    pub const SavedGlobals = struct {
        gdn_f32: bool = true,
    };

    pub fn parseFlag(state: *OptionState, args: []const []const u8, i: *usize) ?@import("../arch/memory_bill.zig").FlagParseResult {
        const a = args[i.*];
        if (!std.mem.eql(u8, a, "--qwen-gdn")) return null;
        if (!@import("../flag_value.zig").follows(args, i.*)) {
            return .{ .err = .{ .code = .missing_value, .flag = a, .detail = "expected 16 or 32" } };
        }
        i.* += 1;
        if (std.mem.eql(u8, args[i.*], "16")) {
            state.gdn_f32 = false;
        } else if (std.mem.eql(u8, args[i.*], "32")) {
            state.gdn_f32 = true;
        } else {
            return .{ .err = .{ .code = .bad_value, .flag = a, .detail = "expected 16 or 32" } };
        }
        return .consumed;
    }

    pub fn saveGlobals() SavedGlobals {
        return .{ .gdn_f32 = @import("../model.zig").shared().qwen_gdn_f32 };
    }

    pub fn applyGlobals(state: OptionState) void {
        if (state.gdn_f32) |f32_on| @import("../model.zig").shared().qwen_gdn_f32 = f32_on;
    }

    pub fn restoreGlobals(saved: SavedGlobals) void {
        @import("../model.zig").shared().qwen_gdn_f32 = saved.gdn_f32;
    }

    pub fn fillFlagUse(state: OptionState, use: *@import("../arch/flags.zig").LaunchFlagUse) void {
        use.qwen_gdn_16 = state.gdn_f32 == false;
    }
};

pub const billing_traits: traits.BillingTraits = traits.make(traits.BillingTraits, .{
    .chunk_block_bytes = bill.chunkBlockBytes,
    .commit_bytes = bill.commitBytes,
    .cooler_pipeline_scope = coolerPipelineScope,
    .dense_rebuild_rows = bill.denseRebuildRows,
    .engram_host_bytes = qwen4_exp.ngramRowCacheBytes,
    .fp8_scratch = bill.fp8Scratch,
    .gathered_mask_bytes = bill.gatheredMaskBytes,
    .head_kv_bits = bill.headKvBits,
    .head_kv_per_token = bill.headKvPerToken,
    .head_qsa_ring = bill.headQsaRing,
    .head_state_per_token = bill.headStatePerToken,
    .holds_off_grid_points = prefix.holds_off_grid_points,
    .ledger_terms = bill.ledgerTerms,
    .ledger_terms_env = bill.ledgerTermsEnv,
    .load_fused_stream_folds_norm = load.fusedStreamFoldsNorm,
    .load_fused_stream_key = load.fusedStreamKey,
    .resident_checkpoint_cap = bill.residentCheckpointCap,
    .thought_point = bill.thoughtPoint,
    .transient_reserve = bill.transientReserve,
    .transient_reserve_credit = bill.transientReserveCredit,
    .transient_reserve_env = bill.transientReserveEnv,
});

pub const kernel_traits: traits.KernelTraits = traits.make(traits.KernelTraits, .{
    .batched_gather_on = kernels.batchedGatherOn,
    .batched_gather_floor = kernels.batchedGatherFloor,
    .score_fused_for = kernels.scoreFusedFor,
    .moe_standin = kernels.moeStandin,
    .shared_fold_engaged = kernels.sharedFoldEngaged,
    .diag_armed = kernels.diagArmed,
    .warm_env_caches = kernels.warmEnvCaches,
});

pub fn reconfigLoopParams(
    allocator: std.mem.Allocator,
    xfm: Model,
    config: *Config,
    depth_opt: ?u32,
    cd_omega_opt: ?f64,
    cd_ref_opt: ?@import("../loop_spec.zig").CdRef,
    exit_cos_opt: ?f64,
) bool {
    const loop_spec = @import("../loop_spec.zig");
    const qwen4_loop = @import("qwen4_loop.zig");
    if (exit_cos_opt) |ec| if (!std.math.isFinite(ec) or ec < loop_spec.default_exit_cos) return false;
    const qs = qwen4_state.of(xfm);
    const lp = qs.loop orelse return false;
    const spec: loop_spec.LoopSpec = .{
        .enabled = true,
        .depth = depth_opt,
        .cd_omega = if (cd_omega_opt) |o| @floatCast(o) else 0,
        .cd_omega_given = cd_omega_opt != null,
        .cd_ref = cd_ref_opt orelse .prev,
        .cd_ref_given = cd_ref_opt != null,
    };
    if (qwen4_loop.refusal(spec, lp.meta, config.num_hidden_layers) != null) return false;
    const eff_depth: u32 = @intCast(lp.meta.effectiveDepth(spec));
    const eff_omega: f32 = lp.meta.effectiveCdOmega(spec, eff_depth);
    const eff_ref = lp.meta.effectiveCdRef(spec);
    if (qs.plans != null) {
        const cur_cd_armed = lp.cd_omega != 0.0 and lp.depth >= 2;
        const next_cd_armed = eff_omega != 0.0 and eff_depth >= 2;
        if (eff_depth != lp.depth or next_cd_armed != cur_cd_armed or eff_ref != lp.cd_ref) {
            return false;
        }
        lp.cd_omega = if (eff_depth > 1) eff_omega else 0;
    } else {
        xfm.resetTrunk() catch return false;
        const prev_depth = lp.depth;
        const prev_omega = lp.cd_omega;
        const prev_ref = lp.cd_ref;
        lp.depth = eff_depth;
        lp.cd_omega = if (eff_depth > 1) eff_omega else 0;
        lp.cd_ref = eff_ref;
        @import("qwen4_loop_rt.zig").syncVisitScheduleWith(allocator, xfm, qwen4_state.ofConst(xfm).loop) catch {
            lp.depth = prev_depth;
            lp.cd_omega = prev_omega;
            lp.cd_ref = prev_ref;
            return false;
        };
    }
    const folded_opt: ?u64 = if (lp.folded_active) lp.folded_digest else null;
    lp.digest = lp.meta.runtimeDigestWithFolded(spec, folded_opt);
    xfm.config.loop.active = lp.depth > 1;
    xfm.config.loop.depth = lp.depth;
    xfm.config.loop.cd_omega = lp.cd_omega;
    xfm.config.loop.cd_ref = lp.cd_ref;
    xfm.config.loop.digest = lp.digest;
    config.loop = xfm.config.loop;
    return true;
}

pub fn reconfigSeats(xfm: Model, n: u32) bool {
    if (n == 0) return false;
    if (qwen4_state.ofConst(xfm).kv_offload) |rt| {
        if (!rt.canAccommodateConcurrency(n)) return false;
    }
    return true;
}

pub const runtime_traits: traits.RuntimeTraits = traits.make(traits.RuntimeTraits, .{
    .init = init,
    .deinit = deinit,
    .reset_cache = resetCache,
    .warmup = warmup,
    .follow_loop = followLoop,
    .forward = forward,
    .lm_head_for_draft = lmHeadForDraft,
    .owns_module_decode_state = ownsModuleDecodeState,
    .warm_packed_gather = warmPackedGather,
    .warm_dry_pipelines = warmDryPipelines,
    .warm_logits_dtypes = warm_logits_dtypes,
    .plan_record = planRecord,
    .plan_arena = planArena,
    .plan_build = planBuild,
    .sample_begin = sampleBegin,
    .sample_token = sampleToken,
    .sample_forced = sampleForced,
    .sample_end = sampleEnd,
    .sample_fail = sampleFail,
    .forward_ids = forwardIds,
    .macro_prefill_chunk_max = macroPrefillChunkMax,
    .forward_macro_prefill_ids = forwardMacroPrefillIds,
    .macro_prefill_captures = true,
    .glue_begin = glueBegin,
    .glue_keep = glueKeep,
    .glue_end = glueEnd,
    .glue_abort = glueAbort,
    .load_resident_bytes = load.residentLoadBytes,
    .load_warm_verify = load.warmVerify,
    .load_check_ple_placement = load.checkPlePlacement,
    .load_follow_until_warm_done = followUntilWarmDone,
    .reconfig_seats = reconfigSeats,
    .reconfig_loop_params = reconfigLoopParams,
});

pub const PrefixTypes = traits.PrefixTraits(void, void);
pub const host_prefix_traits: PrefixTypes = traits.make(
    PrefixTypes,
    .{
        .disk_layout_key = prefix.diskLayoutKey,
    },
);
pub const prefix_traits: PrefixTypes = traits.make(
    PrefixTypes,
    .{
        .capture_checkpoint = prefix.captureCheckpoint,
        .bind_rows = prefix.bindRows,
        .disk_layout_key = prefix.diskLayoutKey,
        .set_disk_grown_spec = prefix.setDiskGrownSpec,
        .adopt_spec_head = prefix.adoptSpecHead,
        .head_digest = prefix.headDigest,
    },
);

pub const SpecTypes = traits.SpecTraits(drafter.Head, drafter.Cache);
pub const host_spec_traits: SpecTypes = traits.make(
    SpecTypes,
    .{
        .kinds = &drafter.kinds,
        .head_kind = drafter.head_kind,
        .batches_head_rows = drafter.batches_head_rows,
    },
);
pub const spec_traits: SpecTypes = traits.make(
    SpecTypes,
    .{
        .kinds = &drafter.kinds,
        .head_kind = drafter.head_kind,
        .batches_head_rows = drafter.batches_head_rows,
        .head_of = drafter.headOf,
        .module_owned = drafter.moduleOwned,
        .make_cache = drafter.makeCache,
        .forward = drafter.forward,
        .append_history = drafter.appendHistory,
        .forward_batched_step = drafter.forwardBatchedStep,
        .draft_select_batched = drafter.draftSelectBatched,
        .can_rerank_drafts = drafter.canRerankDrafts,
        .draft_select = drafter.draftSelect,
        .draft_shortlist = drafter.draftShortlist,
        .cost_surface = drafter.costSurface,
        .ev_seed = drafter.evSeed,
        .set_ev_seed = drafter.setEvSeed,
        .local_history_window = drafter.localHistoryWindow,
    },
);

pub const spec_round_traits: traits.SpecRoundTraits = traits.make(traits.SpecRoundTraits, .{});

test "qwen4 coolerPipelineScope keys a looped load apart from stock before the loop loads, and shares scope across runtime loop knobs" {
    const base: Config = .{ .model_type = "qwen4_exp", .num_hidden_layers = 4, .hidden_size = 256, .num_experts = 8 };
    const stock_key = coolerPipelineScope(&base);
    const specs = [_]@import("../loop_spec.zig").LoopSpec{
        .{ .enabled = true, .dir = "/loops/default_t2", .depth = 2 },
        .{ .enabled = true, .dir = "/loops/default_t2", .depth = 3 },
        .{ .enabled = true, .dir = "/loops/default_t2", .cd_omega = 0.3, .cd_omega_given = true },
        .{ .enabled = true, .dir = "/loops/other", .depth = 2, .cd_ref = .first, .cd_ref_given = true },
    };
    var looped_key: ?[16]u8 = null;
    for (specs) |spec| {
        var cfg = base;
        cfg.loop.spec = spec;
        // `model_load.beginPipelinesAsync` reads the scope here: no loop is active yet.
        try std.testing.expect(!cfg.loop.active);
        const key = coolerPipelineScope(&cfg);
        try std.testing.expect(!std.mem.eql(u8, &stock_key, &key));
        if (looped_key) |k| try std.testing.expectEqualSlices(u8, &k, &key) else looped_key = key;
        // The loaded loop leaves the key as the load began it (the manifest the warm writes is the one it read).
        cfg.loop.active = true;
        cfg.loop.depth = spec.depth orelse 2;
        cfg.loop.trained_passes = 3;
        cfg.loop.cd_omega = spec.cd_omega;
        try std.testing.expectEqualSlices(u8, &key, &coolerPipelineScope(&cfg));
    }
    // Stock and looped warm markers follow their scopes apart.
    const kv = @import("../kv_quant.zig").KVQuantConfig.engine_default;
    try std.testing.expect(!std.mem.eql(u8, &trunkWarmMarker(stock_key, kv), &trunkWarmMarker(looped_key.?, kv)));
}

test "issue #483: qwen4 coolerPipelineScope invalidates across in-place loop adapter v3 vs v4 delta_rms_match swap" {
    const t = std.testing;
    const io = std.testing.io;
    const a = t.allocator;
    const qwen4_loop = @import("qwen4_loop.zig");
    const qwen4_loop_rt = @import("qwen4_loop_rt.zig");
    const load_settings = @import("../model_load/settings.zig");
    try mlx.requireGpu();

    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();

    var tmp = t.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();

    var model_cfg: Config = .{
        .model_type = "qwen4_exp",
        .num_hidden_layers = 8,
        .full_attention_interval = 4,
        .hidden_size = 64,
        .hc_count = 4,
        .num_attention_heads = 4,
        .num_key_value_heads = 2,
        .head_dim = 16,
        .attn_output_gate = true,
        .linear_num_key_heads = 2,
        .linear_num_value_heads = 4,
        .linear_key_head_dim = 16,
        .linear_value_head_dim = 16,
        .num_experts = 8,
        .shared_expert_intermediate_size = 64,
        .expert_layout = .trellis_k4,
        .expert_quant_codebook = .spec1,
    };
    model_cfg.loop.spec = .{ .enabled = true, .depth = 2 };

    const geom: qwen4_loop.Geometry = .{
        .layers = model_cfg.num_hidden_layers,
        .full_attention_interval = model_cfg.full_attention_interval,
        .hidden_size = model_cfg.hidden_size,
        .hc_count = model_cfg.hc_count,
        .num_attention_heads = model_cfg.num_attention_heads,
        .num_key_value_heads = model_cfg.num_key_value_heads,
        .head_dim = model_cfg.head_dim,
        .linear_num_key_heads = model_cfg.linear_num_key_heads,
        .linear_num_value_heads = model_cfg.linear_num_value_heads,
        .linear_key_head_dim = model_cfg.linear_key_head_dim,
        .linear_value_head_dim = model_cfg.linear_value_head_dim,
        .num_experts = model_cfg.num_experts,
        .shared_expert_intermediate_size = model_cfg.shared_expert_intermediate_size,
    };
    var root_buf: [512]u8 = undefined;
    const model_dir = root_buf[0..try tmp.dir.realPath(io, &root_buf)];

    // 1. Baked `<model_dir>/loop/` v3 BF16 (`delta_rms_match = false`).
    const v3_dir = try qwen4_loop.writeMinimalTestAdapter(a, io, tmp.dir, "loop", geom, .{
        .num_passes = 2,
        .core_start = 2,
        .core_end = 6,
        .wdt = .bfloat16,
        .delta_rms_match = false,
    });
    defer a.free(v3_dir);
    var cfg_v3 = model_cfg;
    load_settings.stampLoopAvailability(io, &cfg_v3, model_dir);
    const scope_v3_pre = coolerPipelineScope(&cfg_v3);
    const rt_v3 = (try qwen4_loop_rt.loadForConfig(io, a, &cfg_v3, model_dir, s)).?;
    defer {
        rt_v3.deinit();
        a.destroy(rt_v3);
    }
    const scope_v3_post = coolerPipelineScope(&cfg_v3);
    try t.expectEqualSlices(u8, &scope_v3_pre, &scope_v3_post);

    // 2. Swap `<model_dir>/loop/` in-place to v4 F16 (`delta_rms_match = true`, same `spec.dir == null` & `depth == 2`).
    try tmp.dir.deleteTree(io, "loop");
    const v4_dir = try qwen4_loop.writeMinimalTestAdapter(a, io, tmp.dir, "loop", geom, .{
        .num_passes = 2,
        .core_start = 2,
        .core_end = 6,
        .wdt = .float16,
        .delta_rms_match = true,
        .sushi_compat = true,
    });
    defer a.free(v4_dir);
    var cfg_v4 = model_cfg;
    load_settings.stampLoopAvailability(io, &cfg_v4, model_dir);
    const scope_v4_pre = coolerPipelineScope(&cfg_v4);
    const rt_v4 = (try qwen4_loop_rt.loadForConfig(io, a, &cfg_v4, model_dir, s)).?;
    defer {
        rt_v4.deinit();
        a.destroy(rt_v4);
    }
    const scope_v4_post = coolerPipelineScope(&cfg_v4);
    try t.expectEqualSlices(u8, &scope_v4_pre, &scope_v4_post);

    try t.expect(rt_v3.digest != rt_v4.digest);
    try t.expect(!std.mem.eql(u8, &scope_v3_post, &scope_v4_post));
}

test "qwen4 coolerPipelineScope hashes both 64-bit halves of expert_quant_rates" {
    var base: Config = .{ .model_type = "qwen4_exp", .num_hidden_layers = 4, .hidden_size = 256, .num_experts = 8 };
    base.expert_quant_rates = 3;
    const s0 = coolerPipelineScope(&base);

    var high_bit = base;
    high_bit.expert_quant_rates = (@as(u128, 1) << 70) | 3;
    const s1 = coolerPipelineScope(&high_bit);

    var other_high = base;
    other_high.expert_quant_rates = (@as(u128, 1) << 96) | 3;
    const s2 = coolerPipelineScope(&other_high);

    try std.testing.expect(!std.mem.eql(u8, &s0, &s1));
    try std.testing.expect(!std.mem.eql(u8, &s0, &s2));
    try std.testing.expect(!std.mem.eql(u8, &s1, &s2));
}

test "qwen4 coolerPipelineScope distinguishes EXL3 (.mcg/.mul1), STQ, windows, and affine vs STQ trunk" {
    const t = std.testing;
    const base: Config = .{
        .model_type = "qwen4_exp",
        .num_hidden_layers = 48,
        .hidden_size = 2560,
        .num_experts = 512,
        .moe_intermediate_size = 640,
        .expert_layout = .trellis_k4,
        .expert_quant_codebook = .mcg,
        .expert_quant_window = .w15,
        .expert_quant_rate = .{ .n = 32 },
        .quant_bits = 8,
        .quant_group_size = 64,
        .trunk_quant = null,
    };
    const s_mcg_w15 = coolerPipelineScope(&base);

    var mcg_w16 = base;
    mcg_w16.expert_quant_window = .w16;
    const s_mcg_w16 = coolerPipelineScope(&mcg_w16);

    var mcg_w12 = base;
    mcg_w12.expert_quant_window = .w12;
    const s_mcg_w12 = coolerPipelineScope(&mcg_w12);

    var mul1_w15 = base;
    mul1_w15.expert_quant_codebook = .mul1;
    const s_mul1_w15 = coolerPipelineScope(&mul1_w15);

    var spec1_aff = base;
    spec1_aff.expert_quant_codebook = .spec1;
    spec1_aff.expert_quant_table = 0;
    const s_spec1_aff = coolerPipelineScope(&spec1_aff);

    var spec1_stq_trunk = spec1_aff;
    spec1_stq_trunk.trunk_quant = .{ .codebook = .spec1, .window = .w15, .table = 0 };
    spec1_stq_trunk.trunk_quant_rate = .{ .n = 96 };
    const s_spec1_stq = coolerPipelineScope(&spec1_stq_trunk);

    var spec1_stq_w16 = spec1_stq_trunk;
    spec1_stq_w16.trunk_quant = .{ .codebook = .spec1, .window = .w16, .table = 1 };
    const s_spec1_stq_w16 = coolerPipelineScope(&spec1_stq_w16);

    var mcg_mixed_gs = base;
    mcg_mixed_gs.quant_overrides_hash = 0x1234_5678_9abc_def0;
    const s_mcg_mixed_gs = coolerPipelineScope(&mcg_mixed_gs);

    var mcg_rg2 = base;
    mcg_rg2.expert_rate_groups = 2;
    const s_mcg_rg2 = coolerPipelineScope(&mcg_rg2);

    const scopes = [_][16]u8{ s_mcg_w15, s_mcg_w16, s_mcg_w12, s_mul1_w15, s_spec1_aff, s_spec1_stq, s_spec1_stq_w16, s_mcg_mixed_gs, s_mcg_rg2 };
    for (scopes, 0..) |a, i| {
        for (scopes[i + 1 ..]) |b| {
            try t.expect(!std.mem.eql(u8, &a, &b));
        }
    }
}

test "a model stamped as qwen4 is dispatched to qwen4" {
    const tag = arch_meta.ofModelType(model_types[0]) orelse return;
    var xfm: Trunk = undefined;
    xfm.arch = tag;
    try std.testing.expectEqual(tag, arch_handle.handleOf(&xfm).tag);
}

test "qwen4 arch TpModelSpec binds comptime tp_arch_token, specProfile, and validates Bucket 0" {
    const t = std.testing;
    try t.expect(tp_arch_token.isValid());
    try t.expectEqualStrings("qwen4", tp_arch_token.arch_name);
    try t.expectEqual(tp.Locality.rank0_local, tp_arch_token.drafter_locality);
    try t.expectEqual(tp.Locality.rank0_local, tp_arch_token.head_locality);
    try t.expect(tp_arch_token.spec_capable);
    const exp_cfg: Config = .{ .model_type = "qwen4_exp", .hidden_size = 2560, .expert_layout = .trellis_k4 };
    const exp_wg = TpModelSpec.wireGeometry(&exp_cfg);
    try t.expectEqual(@as(u32, 5120), exp_wg.max_row_bytes);
    try t.expectEqual(@as(usize, 96), exp_wg.rdmaZeroCreditMaxRows());
    try exp_wg.validateBucket0(qwen4_tp.bucket0_bytes);
    const exp_desc = TpModelSpec.specProfile(&exp_cfg, .tp2);
    try t.expectEqual(tp.CodecKind.stq_trellis, exp_desc.codec);
    try t.expectEqual(@as(usize, 96), exp_desc.cost_policy.resident.rdma_zero_credit_max_rows);

    const moe_cfg: Config = .{ .model_type = "qwen4_moe", .hidden_size = 2048, .expert_layout = .trellis_k4 };
    const moe_wg = TpModelSpec.wireGeometry(&moe_cfg);
    try t.expectEqual(@as(u32, 4096), moe_wg.max_row_bytes);
    try t.expectEqual(@as(usize, 120), moe_wg.rdmaZeroCreditMaxRows());
    try moe_wg.validateBucket0(qwen4_tp.bucket0_bytes);
    const moe_desc = TpModelSpec.specProfile(&moe_cfg, .tp2);
    try t.expectEqual(tp.CodecKind.stq_trellis, moe_desc.codec);
    try t.expectEqual(@as(usize, 120), moe_desc.cost_policy.resident.rdma_zero_credit_max_rows);
}

test "an unbound persistent group releases nothing, so a forward on another arch needs no release" {
    var group: trunk.PersistentSsmGroup = .{};
    var ctx: trunk.ForwardCtx = undefined;
    ctx.ssm_entries = &.{};
    try qwen4_ssm_group.ssmGroupReleaseCtx(&group, mlx.mlx_stream{ .ctx = null }, &ctx);
    try std.testing.expect(!group.live);
}

test "qwen4 residentExtra bills NgramRowCache host RAM and honors memory-budget-gb tiers" {
    const engram_store = @import("../engram_store_types.zig");
    const status_mod = @import("../status.zig");
    const t = std.testing;
    const io = t.io;
    const gib: u64 = 1 << 30;

    const saved_mem = status_mod.shared().total_mem_override;
    defer status_mod.shared().total_mem_override = saved_mem;

    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const rows: usize = 64;
    const dim: usize = 256;
    const key0 = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight";
    const data_bytes = rows * dim * 2;
    const header = try std.fmt.allocPrint(t.allocator, "{{\"{s}\":{{\"dtype\":\"BF16\",\"shape\":[{d},{d}],\"data_offsets\":[0,{d}]}}}}", .{ key0, rows, dim, data_bytes });
    defer t.allocator.free(header);
    const file_bytes = try t.allocator.alloc(u8, 8 + header.len + data_bytes);
    defer t.allocator.free(file_bytes);
    std.mem.writeInt(u64, file_bytes[0..8], header.len, .little);
    @memcpy(file_bytes[8 .. 8 + header.len], header);
    @memset(file_bytes[8 + header.len ..], 0);
    try tmp.dir.writeFile(io, .{ .sub_path = "shard0.safetensors", .data = file_bytes });
    const index = try std.fmt.allocPrint(t.allocator, "{{\"weight_map\":{{\"{s}\":\"shard0.safetensors\"}}}}", .{key0});
    defer t.allocator.free(index);
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = index });
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = path_buf[0..try tmp.dir.realPath(io, &path_buf)];

    status_mod.shared().total_mem_override = 128 * gib;
    var tbl = try qwen4_exp.NgramTable.openBf16(t.allocator, dir);
    defer tbl.close();
    tbl.disablePageCache();
    const rc = tbl.row_cache orelse return error.TestUnexpectedResult;
    const alloc_bytes = engram_store.RowCache.bytesFor(rc.keys.len, rc.wl, rc.sl);

    var cfg: Config = .{ .model_type = "qwen4_exp", .hidden_size = 2048, .num_hidden_layers = 4, .ple_layer_idx = 1 };
    const billed = residentExtra(&cfg);
    try t.expect(alloc_bytes > 0);
    try t.expect(billed >= alloc_bytes);

    // Release 160-dim BF16 PLE geometry on 128 GiB vs 256 GiB and under --memory-budget-gb tiers.
    var rel: Config = .{
        .model_type = "qwen4_exp",
        .hidden_size = 2560,
        .ple_embed_dim = 2560,
        .num_hidden_layers = 48,
        .ple_layer_idx = 1,
        .ngram_size = 3,
        .heads_per_ngram = 8,
        .ngram_vocab_base = 20_000_000,
        .ngram_vocab_divisor = 128,
    };
    const want_1m = engram_store.RowCache.bytesFor(1 << 20, 320, 0);
    const want_256k = engram_store.RowCache.bytesFor(256 << 10, 320, 0);

    // 128 GiB and 256 GiB: unconditional F_NOCACHE=1 + RowCache always bills 1M RowCache (328.5 MiB).
    status_mod.shared().total_mem_override = 128 * gib;
    try t.expectEqual(want_1m, residentExtra(&rel));
    status_mod.shared().total_mem_override = 256 * gib;
    try t.expectEqual(want_1m, residentExtra(&rel));

    // Explicit --memory-budget-gb (48 -> 256K rows, 24 -> 0 B) and model-settings fallback.
    status_mod.shared().total_mem_override = 128 * gib;
    rel.expert_memory_budget_tenths = 480;
    try t.expectEqual(want_256k, residentExtra(&rel));
    rel.expert_memory_budget_tenths = 240;
    try t.expectEqual(@as(u64, 0), residentExtra(&rel));
    rel.expert_memory_budget_tenths = 0;
    rel.overrides.memory_budget_tenths = 240;
    try t.expectEqual(@as(u64, 0), residentExtra(&rel));

    // qwen4_moe (ple_layer_idx = -1) always bills 0 PLE RowCache bytes.
    const moe: Config = .{ .model_type = "qwen4_moe", .hidden_size = 2048, .num_hidden_layers = 40, .ple_layer_idx = -1 };
    try t.expectEqual(@as(u64, 0), residentExtra(&moe));
}

fn writeGroupedTrellisTestFixture(dir: std.Io.Dir) !void {
    const t = std.testing;
    const a = t.allocator;
    const quant = @import("../expert_quant.zig");
    var header: std.ArrayList(u8) = .empty;
    defer header.deinit(a);
    var index: std.ArrayList(u8) = .empty;
    defer index.deinit(a);
    try header.append(a, '{');
    try index.appendSlice(a, "{\"weight_map\":{");
    var offset: usize = 0;
    const group_n = [_]usize{ 32, 48 };
    const experts_per_group: usize = 2;
    for (1..3) |layer| {
        for (0..2) |g| {
            for (0..9) |ci| {
                const c: quant.Component = @fromBackingInt(@intCast(ci));
                const weight = ci % 3 == 0;
                const n = group_n[g];
                const bytes: usize = experts_per_group * (if (weight) 8 * 8 * n * 2 else 128 * 2);
                const key = try std.fmt.allocPrint(a, "model.layers.{d}.mlp.switch_mlp.{s}_proj.g{d}.{s}", .{
                    layer,
                    @tagName(quant.projectionOf(c)),
                    g,
                    if (weight) "trellis" else if (ci % 3 == 1) "suh" else "svh",
                });
                defer a.free(key);
                const shape = if (weight)
                    try std.fmt.allocPrint(a, "{d},8,8,{d}", .{ experts_per_group, n })
                else
                    try std.fmt.allocPrint(a, "{d},128", .{experts_per_group});
                defer a.free(shape);
                const sep = if (offset == 0) "" else ",";
                const item = try std.fmt.allocPrint(a, "{s}\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[{s}],\"data_offsets\":[{d},{d}]}}", .{
                    sep, key, if (weight) "U16" else "F16", shape, offset, offset + bytes,
                });
                defer a.free(item);
                try header.appendSlice(a, item);
                const entry = try std.fmt.allocPrint(a, "{s}\"{s}\":\"grouped.safetensors\"", .{ sep, key });
                defer a.free(entry);
                try index.appendSlice(a, entry);
                offset += bytes;
            }
        }
    }
    try header.append(a, '}');
    try index.appendSlice(a, "}}");
    const file = try a.alloc(u8, 8 + header.items.len + offset);
    defer a.free(file);
    std.mem.writeInt(u64, file[0..8], header.items.len, .little);
    @memcpy(file[8..][0..header.items.len], header.items);
    @memset(file[8 + header.items.len ..], 0);
    try dir.writeFile(t.io, .{ .sub_path = "grouped.safetensors", .data = file });
    try dir.writeFile(t.io, .{ .sub_path = "model.safetensors.index.json", .data = index.items });
}

test "issue #1071: qwen4 settleExpertStream joins async warm/resident loads before setVisitSchedule, and reconfig/kld stay in sync" {
    const t = std.testing;
    const a = t.allocator;
    const expert_stream = @import("../expert_stream_types.zig");
    const qwen4_loop_rt = @import("qwen4_loop_rt.zig");

    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try writeGroupedTrellisTestFixture(tmp.dir);
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = path_buf[0..try tmp.dir.realPath(t.io, &path_buf)];

    const geometry: expert_stream.Geometry = .{
        .layers = 3,
        .experts = 4,
        .hidden = 128,
        .intermediate = 128,
        .first_moe_layer = 1,
        .trellis_n = 48,
    };
    const s = mlx.engine.stream();
    var cfg: Config = .{
        .model_type = "qwen4_moe",
        .hidden_size = 128,
        .num_hidden_layers = 3,
        .num_attention_heads = 2,
        .num_key_value_heads = 1,
        .head_dim = 64,
        .vocab_size = 64,
        .expert_streaming = true,
    };
    var xfm = Trunk.initHost(a, cfg, s) catch |err| {
        _ = mlx.mlx_stream_free(s);
        return err;
    };
    defer xfm.deinitTrunk();

    var lp = testLoopRuntime();
    qwen4_state.of(&xfm).loop = &lp;
    defer qwen4_state.of(&xfm).loop = null;

    // 1. Streamed grouped EXL3 with active async warm-cache task (exact #1071 repro path).
    var full_probe = try expert_stream.Engine.initWithOptions(a, dir, geometry, 64 << 20, s, .{ .layout = .trellis_k4, .defer_resident_load = true });
    const streamed_budget = full_probe.plan.cache_bytes / 2;
    full_probe.deinit();

    {
        var streamed = try expert_stream.Engine.initWithOptions(a, dir, geometry, streamed_budget, s, .{ .layout = .trellis_k4 });
        defer {
            xfm.expert_stream = null;
            streamed.deinit();
        }
        try t.expect(!streamed.plan.resident);
        try t.expect(streamed.canBulkFillGrouped());
        xfm.expert_stream = &streamed;

        try streamed.startAsyncWarmCache();
        try t.expect(streamed.async_task != null);
        // Calling setVisitSchedule before joining async_task reproduces #1071.
        try expectError(error.AsyncLoadActive, qwen4_loop_rt.syncVisitScheduleWith(a, &xfm, qwen4_state.ofConst(&xfm).loop));
        // settleExpertStream joins async warm-cache first, then installs [0, 1, 1, 2].
        try settleExpertStream(a, &xfm);
        try t.expect(streamed.async_task == null);
        try t.expectEqual(@as(usize, 4), streamed.visitCount());
        for ([_]u16{ 0, 1, 1, 2 }, 0..) |want, v| try t.expectEqual(@as(?u16, want), streamed.visitLayer(v));

        // reconfigLoopParams updates visit schedule and rolls back atomically if AsyncLoadActive.
        var dummy: expert_stream.AsyncTask = undefined;
        dummy.kind = .warm_cache;
        streamed.async_task = &dummy;
        try t.expect(!reconfigLoopParams(a, &xfm, &cfg, 3, null, null, null));
        streamed.async_task = null;
        try t.expectEqual(@as(u32, 2), lp.depth);
        try t.expectEqual(@as(usize, 4), streamed.visitCount());

        try t.expect(reconfigLoopParams(a, &xfm, &cfg, 3, null, null, null));
        try t.expectEqual(@as(usize, 5), streamed.visitCount());
        for ([_]u16{ 0, 1, 1, 1, 2 }, 0..) |want, v| try t.expectEqual(@as(?u16, want), streamed.visitLayer(v));

        try t.expect(reconfigLoopParams(a, &xfm, &cfg, 1, null, null, null));
        try t.expect(streamed.visit_layers == null);
        try t.expectEqual(@as(usize, 3), streamed.visitCount());

        // qwen4_kld.setLoopArm keeps expert_stream visit schedule in sync across sweep arms.
        var lbl2 = "t2".*;
        var lbl1 = "t1".*;
        try kld.setLoopArm(a, &xfm, &cfg, .{ .label = &lbl2, .depth = 2, .cd_omega = 0.0, .cd_ref = .prev });
        try t.expectEqual(@as(usize, 4), streamed.visitCount());
        for ([_]u16{ 0, 1, 1, 2 }, 0..) |want, v| try t.expectEqual(@as(?u16, want), streamed.visitLayer(v));
        try kld.setLoopArm(a, &xfm, &cfg, .{ .label = &lbl1, .depth = 1, .cd_omega = 0.0, .cd_ref = .prev });
        try t.expect(streamed.visit_layers == null);
        try t.expectEqual(@as(usize, 3), streamed.visitCount());
    }

    // 2. Resident grouped EXL3 with active async resident-load task.
    lp.depth = 2;
    {
        var resident = try expert_stream.Engine.initWithOptions(a, dir, geometry, 64 << 20, s, .{ .layout = .trellis_k4, .defer_resident_load = true });
        defer {
            xfm.expert_stream = null;
            resident.deinit();
        }
        try t.expect(resident.plan.resident);
        try t.expect(resident.canBulkFillGrouped());
        xfm.expert_stream = &resident;

        try resident.startAsyncResidentLoad();
        try t.expect(resident.async_task != null);
        try expectError(error.AsyncLoadActive, qwen4_loop_rt.syncVisitScheduleWith(a, &xfm, qwen4_state.ofConst(&xfm).loop));
        try settleExpertStream(a, &xfm);
        try t.expect(resident.async_task == null);
        try t.expect(resident.allResident());
        try t.expectEqual(@as(usize, 4), resident.visitCount());
        for ([_]u16{ 0, 1, 1, 2 }, 0..) |want, v| try t.expectEqual(@as(?u16, want), resident.visitLayer(v));
    }
}

fn testLoopRuntime() @import("qwen4_loop_rt.zig").LoopRuntime {
    return .{
        .gpa = std.testing.allocator,
        .meta = .{
            .sha256 = @splat(0),
            .num_passes = 3,
            .core_start = 1,
            .core_end = 2,
            .hc_count = 4,
            .hidden_size = 128,
            .mixer_source = .core_exit,
            .s_hat_mode = .rms_match,
            .coda_lora_layers = 0,
            .dtype = .bfloat16,
            .tensor_count = 0,
        },
        .depth = 2,
        .cd_omega = 0.0,
        .cd_ref = .prev,
        .cd_rms_mode = .global,
        .s_hat_mode = .rms_match,
        .w_dtype = .bfloat16,
        .digest = 1,
        .resident_bytes = 0,
    };
}

test "qwen4 reconfigLoopParams refreshes live and folded digests and refuses non-finite exit cosine" {
    const t = std.testing;
    const a = t.allocator;
    var cfg: Config = .{ .model_type = "qwen4_moe", .num_hidden_layers = 3, .hidden_size = 128 };
    const stream = mlx.mlx_stream_new();
    var xfm = Trunk.initHost(a, cfg, stream) catch |err| {
        _ = mlx.mlx_stream_free(stream);
        return err;
    };
    defer xfm.deinitTrunk();
    var lp = testLoopRuntime();
    var plans: @import("qwen4_plan.zig").Plans = .{ .gpa = a, .reach = 1 };
    const qs = qwen4_state.of(&xfm);
    qs.loop = &lp;
    defer qs.loop = null;
    defer qs.plans = null;

    for ([_]?u64{ null, 42 }) |folded| {
        qs.plans = if (folded != null) &plans else null;
        lp.folded_active = folded != null;
        lp.folded_digest = folded orelse 0;
        lp.cd_omega = 0.25;
        var spec: @import("../loop_spec.zig").LoopSpec = .{ .enabled = true, .depth = 2, .cd_omega = lp.cd_omega, .cd_omega_given = true };
        const prior = lp.meta.runtimeDigestWithFolded(spec, folded);
        lp.digest = prior;
        xfm.config.loop.digest = prior;
        cfg.loop.digest = prior;

        spec.cd_omega = 0.5;
        try t.expect(reconfigLoopParams(a, &xfm, &cfg, 2, spec.cd_omega, null, null));
        const expected = lp.meta.runtimeDigestWithFolded(spec, folded);
        try t.expect(lp.digest != prior);
        try t.expectEqual(expected, lp.digest);
        try t.expectEqual(expected, xfm.config.loop.digest);
        try t.expectEqual(expected, cfg.loop.digest);
        try t.expectEqual(spec.cd_omega, lp.cd_omega);
    }
    try t.expect(!reconfigLoopParams(a, &xfm, &cfg, 2, 0.25, null, std.math.nan(f64)));
}

test "qwen4_state: dense Qwen4 load accepts a disabled indexer with zero compression ratio" {
    const a = std.testing.allocator;
    try mlx.requireGpu();
    const s = mlx.engine.stream();
    defer _ = mlx.mlx_stream_free(s);
    var weights = @import("../model_weights.zig").Weights.init(a);
    defer weights.deinit();
    inline for (.{ "input_mix_weight_down", "input_mix_weight_up", "hc_norm" }) |part| {
        var w = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(w);
        try mlx.check(mlx.mlx_zeros(&w, &[_]c_int{ 1, 1 }, 2, .bfloat16, s));
        const name = try a.dupe(u8, "model.hyper_connection_mixer." ++ part ++ ".weight");
        errdefer a.free(name);
        try weights.map.put(name, w);
    }
    var owned: ?[]mlx.mlx_array = null;
    defer if (owned) |arrays| {
        for (arrays) |arr| _ = mlx.mlx_array_free(arr);
        a.free(arrays);
    };
    var state: State = .{};
    defer state.deinit(a);
    var buf: [256]u8 = undefined;
    _ = try state.init(.{
        .allocator = a,
        .config = &.{ .hidden_size = 1, .hc_count = 1, .ple_layer_idx = -1, .indexer_n_heads = 0, .indexer_budget = 0, .indexer_compress_ratio = 0 },
        .weights = &weights,
        .prefix = "model",
        .name_buf = &buf,
        .s = s,
        .owned_bf16 = &owned,
    });
    try std.testing.expect(state.model != null);
}

test "qwen4 arch ExpertBiasSpec binds comptime expert_bias_token, unified scale, and pre_softmax_logit kind" {
    const t = std.testing;
    comptime expert_bias_contract.verifyBound(ExpertBiasSpec, expert_bias_token);
    try t.expect(expert_bias_token.isValid());
    try t.expectEqualStrings("qwen4", expert_bias_token.arch);
    try t.expectEqual(expert_bias_preset.CacheBiasScale.unified, cache_bias_scale);
    try t.expectEqual(expert_bias_preset.CacheBiasScale.unified, expert_bias_token.preset_scale);

    const exp_cfg: Config = .{ .model_type = "qwen4_exp", .expert_layout = .trellis_k4 };
    const moe_cfg: Config = .{ .model_type = "qwen4_moe", .expert_layout = .bf16_fused };
    try t.expectEqual(expert_bias_contract.RouterScoreKind.pre_softmax_logit, ExpertBiasSpec.routerScoreKind(&exp_cfg).?);
    try t.expectEqual(expert_bias_contract.RouterScoreKind.pre_softmax_logit, ExpertBiasSpec.routerScoreKind(&moe_cfg).?);
    try t.expect(expertStream(&exp_cfg).cache_bias);
    try t.expect(expertStream(&moe_cfg).cache_bias);
}
