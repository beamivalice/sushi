//! What a Flash-Next model owns beyond the trunk: the n-gram hash and table, the final hyper-connection mixer, the MTP
//! head, the QSA scratch, the GDN constants and the persistent SSM group. It lives in `Trunk.arch_state.qwen4`
//! (`arch/arch_state.zig`), loaded after the trunk's own weights and freed before them.
const std = @import("std");
const mlx = @import("../tensor.zig");
const log = @import("../log.zig");
const mrope_mod = @import("../mrope.zig");
const layer_weights = @import("../layer_weights.zig");
const trunk = @import("../trunk.zig");
const arch_state = @import("../arch/handle.zig");
const arch_config = @import("../arch/config.zig");
const qwen4_mod = @import("qwen4_exp.zig");
const qwen4_forward = @import("qwen4_forward.zig");
const qwen4_common = @import("qwen4_common.zig");
const qwen4_gdn = @import("qwen4_gdn.zig");
const qwen4_mtp = @import("qwen4_mtp.zig");
const qwen4_qsa_state = @import("qwen4_qsa_state.zig");
const qwen4_qsa_select = @import("qwen4_qsa_select.zig");
const qwen4_hc = @import("qwen4_hc.zig");
const qwen4_qsa = @import("qwen4_qsa.zig");
const qwen4_ssm_group = @import("qwen4_ssm_group.zig");
const qwen4_plan = @import("qwen4_plan_exec.zig");
const qwen4_loop_rt = @import("qwen4_loop_rt.zig");
const qwen4_offload = @import("qwen4_offload.zig");
const model = @import("../model.zig");
const Trunk = trunk.Trunk;

/// The model-lifetime state.
pub const State = struct {
    /// The n-gram hash and mmapped table; non-null exactly when a Flash-Next model is loaded.
    model: ?*qwen4_mod.Qwen4State = null,
    /// Run the residual streams in f32 (set by the oracle test): the checkpoint is bf16 end to end, the f32 fixture
    /// is the tighter bar for the math.
    stream_f32: bool = false,
    /// The final hyper-connection read that replaces `model.norm`.
    mixer: ?layer_weights.HcWeights = null,
    /// nb-keyed QSA block constants.
    qsa_consts: qwen4_qsa_select.QsaBlockConsts = .{},
    /// QSA pooled-block cos/sin, built once per forward.
    qsa_pooled_rope: qwen4_qsa_select.QsaPooledRope = .{},
    /// True while `qwen4_plan` owns the active execution/dry-probe scope and will call `clearExecCaches`
    /// before that execution ends; false when an external arena/recording wraps a Qwen4 forward.
    exec_caches_owned: bool = false,
    /// Test meter: how many times `qsaScoreBank` built or extended the transposed f32 operand.
    qsa_score_bank_builds: usize = 0,
    /// The MTP head, loaded when the pack carries `mtp.*`.
    mtp: ?qwen4_mtp.Qwen4Mtp = null,
    /// Whose per-request state the head currently holds (`qwen4MtpActivate`).
    mtp_owner: ?*qwen4_mtp.Qwen4MtpState = null,
    /// GatedDeltaNet decode constants, built on first use: ones([dk]) for the parameter-free rms_norm, the bf16
    /// scalars 1/dk and 1/sqrt(dk), and the f32 `rms_norm_eps` of the fused norm-gate kernel.
    gdn_ones_w: ?mlx.mlx_array = null,
    gdn_q_scale: ?mlx.mlx_array = null,
    gdn_k_scale: ?mlx.mlx_array = null,
    gdn_eps: ?mlx.mlx_array = null,
    gdn_zero_state: ?mlx.mlx_array = null,
    gdn_zero_conv: ?mlx.mlx_array = null,
    ssm_group: trunk.PersistentSsmGroup = .{},
    /// The batched decode's async-eval layer stride (0 = off); serial decode uses the trunk's `decode_async_ladder`.
    decode_async_ladder: u32 = 0,
    /// D97 static-bill arena plans (`qwen4_plan`): `recorded` between `planRecord` and `planBuild`; `plans` once live.
    recorded: ?*qwen4_plan.Plans = null,
    plans: ?*qwen4_plan.Plans = null,
    /// Cooler-native looped reasoning runtime (`qwen4_loop_rt`); null when loop is off (`T = 1` stock bypass).
    loop: ?*qwen4_loop_rt.LoopRuntime = null,
    /// SSD KV-offload runtime (`qwen4_offload.Runtime`); null when `--kv-offload` is off.
    kv_offload: ?*qwen4_offload.Runtime = null,
    /// Active layer's GPU LoRA bundle during a core pass >= 1 or coda visit (scoped per visit; null when off).
    active_lora: ?*const qwen4_common.LayerLoraGpu = null,
    ones_hidden: ?mlx.mlx_array = null,
    /// Test seam only (no env): `false` runs the old per-tick merge/split path so the
    /// transition tests can compare bytes. The persistent group is an exact change.
    persistent_group_state_override: ?bool = null,
    /// Test seam only (no env): `false` runs the old per-slot KV update for byte comparisons.
    batched_kv_append_override: ?bool = null,

    /// The n-gram hash and table are read-only. Every per-request thing lives on the slot's `SSMCacheEntry` (GDN pair,
    /// PLE window and tokens, QSA keys and pooled blocks), so slots interleave and batch; the MTP head's cache is the
    /// one model-owned piece, and the scheduler makes the slot that uses it exclusive (`slotExclusiveDecode`).
    pub fn sharesReadonly(self: *const State) bool {
        return self.model != null;
    }

    /// GDN per-position capture, the PLE window and token capture and the positional QSA key histories
    /// (`ssmRollbackFromCapture`) rewind a rejected tail, so the MTP head's verify can roll back.
    pub fn specRollsBack(self: *const State) bool {
        return self.mtp != null;
    }

    /// The single-verify features, the grouped MoE rows and the per-row rollback are this trunk's verify kernels.
    pub fn rowVerify(self: *const State) bool {
        return self.model != null;
    }

    pub fn headCache(self: *const State) ?*const trunk.KVCache {
        return if (self.mtp) |*m| &m.cache else null;
    }

    /// Only the swapped-in module cache takes the owner's identity. Batched peers keep their own.
    pub fn mtpCacheKey(self: *const State, cache: ?*const trunk.KVCache) usize {
        const kv = cache orelse return 0;
        if (kv == self.headCache()) {
            if (self.mtp_owner) |owner| return @intFromPtr(&owner.cache);
        }
        return @intFromPtr(kv);
    }

    pub fn headEntry(self: *State) ?*trunk.SSMCacheEntry {
        return if (self.mtp) |*m| &m.entry else null;
    }

    pub fn verifyRowsGrouped(t: *Trunk, token_rows: []const mlx.mlx_array, ctxs: []const *trunk.ForwardCtx) bool {
        return qwen4_forward.qwen4VerifyRowsEligible(t, token_rows, ctxs);
    }

    pub const forwardVerifyRowsGrouped = qwen4_forward.forwardQwen4VerifyRows;

    pub const applyHeadKvQuant = qwen4_mtp.qwen4MtpApplyKvQuant;
    pub const buildDraftRerank = qwen4_mtp.qwen4BuildDraftRerank;
    pub const draftShortlists = qwen4_mtp.qwen4DraftShortlistsBatched;
    pub const markHeadCheckpoint = qwen4_mtp.qwen4MtpMarkQsaLeftover;

    pub fn logHeadCheckpointFailure(err_str: []const u8) void {
        log.debug("[qwen4] MTP head leftover mark failed: {s}\n", .{err_str});
    }
    pub const markTablesStale = qwen4_qsa.markQsaPooledRopeStale;
    pub const resetTables = qwen4_qsa.resetQsaPooledRope;
    pub const releaseGroup = qwen4_ssm_group.ssmGroupRelease;
    pub const dropGroup = qwen4_ssm_group.ssmGroupDrop;
    pub const warmDraftTokens = qwen4_hc.warmDraftPle;

    pub fn init(self: *State, args: arch_state.InitArgs) !?Trunk.ExpertStreamParts {
        return load(self, args);
    }

    pub fn scanAffinePrefill(self: *const State, config: *model.ModelConfig) !void {
        const hidden = Trunk.dimHint(config.hidden_size);
        if (self.mixer) |*mx| try Trunk.scanHcLinears(config, mx);
        if (self.mtp) |*mtp| {
            try Trunk.recordAffineLinear(config, &mtp.fc_emb, hidden);
            try Trunk.recordAffineLinear(config, &mtp.fc_hid, hidden);
            try Trunk.scanHcLinears(config, &mtp.mixer);
            try Trunk.scanLayerLinears(config, &mtp.layer, config.num_hidden_layers);
        }
    }

    /// No-op on Sushi Cooler (zero MLX JIT closures).
    pub fn clearCompiled(_: *State) void {}

    /// Frees what `init` made and what the forward grew beside it; safe to call twice.
    pub fn deinit(self: *State, allocator: std.mem.Allocator) void {
        if (self.plans) |p| {
            p.deinit();
            allocator.destroy(p);
            self.plans = null;
        }
        if (self.recorded) |p| {
            p.deinit();
            allocator.destroy(p);
            self.recorded = null;
        }
        if (self.loop) |lp| {
            lp.deinit();
            allocator.destroy(lp);
            self.loop = null;
        }
        self.qsa_consts.deinit();
        self.qsa_pooled_rope.deinit();
        if (self.mtp) |*m| m.deinit(allocator);
        self.mtp = null;
        self.mtp_owner = null;
        self.mixer = null;
        if (self.model) |st| {
            st.deinit();
            allocator.destroy(st);
            self.model = null;
        }
        self.clearCompiled();
        inline for (.{ &self.gdn_ones_w, &self.gdn_q_scale, &self.gdn_k_scale, &self.gdn_eps, &self.gdn_zero_state, &self.gdn_zero_conv, &self.ones_hidden }) |a| {
            if (a.*) |arr| _ = mlx.mlx_array_free(arr);
            a.* = null;
        }
        self.ssm_group.deinit();
        if (self.kv_offload) |rt| {
            self.kv_offload = null;
            rt.destroy();
        }
    }
};

const empty_state: State = .{};
const empty_ctx: Ctx = .{};

/// Flash-Next's state on `t` (lazily initialized on first mutable access).
pub fn of(t: *Trunk) *State {
    return t.arch_state.ensure(.qwen4, State);
}

pub fn ofConst(t: *const Trunk) *const State {
    return t.arch_state.get(State) orelse &empty_state;
}

/// Flash-Next's state on `t`.
pub fn stateOf(t: *Trunk) *State {
    return of(t);
}

pub fn stateOfConst(t: *const Trunk) *const State {
    return ofConst(t);
}

/// Flash-Next's part of a forward context.
pub fn ctxOf(c: *trunk.ForwardCtx) *Ctx {
    return c.arch_ctx.ensure(.qwen4, Ctx);
}

pub fn ctxOfConst(c: *const trunk.ForwardCtx) *const Ctx {
    return c.arch_ctx.get(Ctx) orelse &empty_ctx;
}

/// Builds a `CtxBox` initialized with `val` for inline `ForwardCtx` struct literals.
pub fn ctxBox(val: Ctx) arch_state.Ctx {
    var box: arch_state.Ctx = .{};
    box.set(.qwen4, val);
    return box;
}

/// Whether `t` holds a loaded Flash-Next model.
pub fn isLoaded(t: *const Trunk) bool {
    return stateOfConst(t).model != null;
}

/// The loaded MTP head; null without one.
pub fn mtpOf(t: *Trunk) ?*qwen4_mtp.Qwen4Mtp {
    return if (stateOf(t).mtp) |*m| m else null;
}

pub fn mtpOfConst(t: *const Trunk) ?*const qwen4_mtp.Qwen4Mtp {
    return if (stateOfConst(t).mtp) |*m| m else null;
}

/// What a forward context carries for Flash-Next (`ForwardCtx.arch_ctx.qwen4`).
pub const Ctx = struct {
    /// Interleaved M-RoPE: the server-computed flat `[3 × mrope_total]` position table (axis-major t,h,w rows),
    /// borrowed from the slot, and the delta that shifts the scalar decode RoPE. `mrope_cos/sin_cur` are the
    /// per-prefill-chunk tables `beginMropeChunk` builds for every full-attention layer of the chunk. All null/0 for a
    /// text-only request.
    mrope_pos: ?[]const i32 = null,
    mrope_total: usize = 0,
    mrope_delta: i32 = 0,
    mrope_base: usize = 0,
    mrope_cos_cur: ?mlx.mlx_array = null,
    mrope_sin_cur: ?mlx.mlx_array = null,
    /// The bool `[B, 1, S, kv]` QSA mask (indexer-selected blocks ∧ causal) this layer applies; null-ctx = dense.
    qsa_mask: mlx.mlx_array = .{ .ctx = null },
    /// The sorted `[B, S, kb]` int32 block selection (INT_MAX past each row's count) for the gather arms, set instead
    /// of `qsa_mask`; null-ctx = not selected.
    qsa_blocks: mlx.mlx_array = .{ .ctx = null },
    /// Which QSA arm served each full-attention call of this request: the `[qsa-arms]` line is a per-request meter
    /// (`logMeters`), and a batched forward notes each call on every slot's own ctx. The MTP head's forward builds its
    /// own ctx, so its QSA layer is not in the trunk's tally.
    qsa_arms: qwen4_qsa_state.QsaArmCounts = .{},
    /// MTP head: its one QSA entry, not `ssm_entries[layer]`, and the absolute position of its key row 0. Null/0 on
    /// the trunk.
    qsa_entry: ?*trunk.SSMCacheEntry = null,
    qsa_pos_base: c_int = 0,
    /// Receives the pre-mixer hyper-connection stream `[B, L, hc*hidden]` (all positions), what the MTP head consumes.
    capture_stream_all: ?*mlx.mlx_array = null,
    /// A layer-at-a-time capture: the stream entering the layer, in place of the embedding, and whether the layer
    /// skips the PLE injection (it is not the PLE layer).
    stream_in: ?mlx.mlx_array = null,
    skip_ple: bool = false,
    /// A speculative verify block: its hidden captures stay lazy and ride the lm_head's dispatch, where a prefill
    /// chunk's settle so the chunk's arrays go.
    verify_rows: bool = false,

    /// Marks the forward a speculative verify block (`on`) or not.
    pub fn setVerifyRows(self: *Ctx, on: bool) void {
        self.verify_rows = on;
    }

    pub fn mrope(self: *const Ctx) ?mrope_mod.PositionContext {
        const pos = self.mrope_pos orelse return null;
        return .{ .pos = pos, .total = self.mrope_total, .delta = self.mrope_delta, .base = self.mrope_base };
    }

    /// Scalar decode RoPE shift on an M-RoPE request (`mrope_base + mrope_delta`), or 0 for text-only.
    pub fn mropeScalarShift(self: *const Ctx) c_int {
        if (self.mrope_pos == null) return 0;
        return @as(c_int, @intCast(self.mrope_base)) + self.mrope_delta;
    }

    pub fn setLayerCapture(self: *Ctx, input: ?mlx.mlx_array, skip_ple: bool) void {
        self.skip_ple = skip_ple;
        if (input) |i| self.stream_in = i;
    }

    pub fn setMrope(self: *Ctx, pos: ?[]const i32, total: usize, delta: i32) void {
        self.mrope_pos = pos;
        self.mrope_total = total;
        self.mrope_delta = delta;
        self.mrope_base = 0;
    }

    /// The `[qsa-arms]` line: which QSA arm served this request's calls. Resets the tally.
    pub fn logMeters(self: *Ctx) void {
        const c = self.qsa_arms.take() orelse return;
        const arm = c.majority() orelse return;
        log.info(
            "  [qsa-arms] qsa={s} calls={d} mask={d} decode={d} verify={d} prefill={d}\n",
            .{ @tagName(arm), c.total(), c.mask, c.decode, c.verify, c.prefill },
        );
    }

    /// The widest verify block whose rows keep their decode tick's arithmetic: a trellis trunk's linears keep a row's
    /// one-row arm only to `rowsMax` rows, past which they take the sorted GEMM; an affine trunk's, at every width.
    pub const verifyRowsMax = qwen4_gdn.verifyRowsMax;
};

/// `owned_bf16` takes the mixer's pre-transposed arrays so the trunk frees them with its own.
fn load(self: *State, args: arch_state.InitArgs) !?Trunk.ExpertStreamParts {
    const allocator = args.allocator;
    const config = args.config.*;
    const weights = args.weights;
    const prefix = args.prefix;
    const name_buf = args.name_buf;
    const s = args.s;
    const owned_bf16 = args.owned_bf16;
    var extra: std.ArrayList(mlx.mlx_array) = .empty;
    defer extra.deinit(allocator);
    // Until `owned_bf16` takes them, the mixer's arrays are this load's to free.
    var extra_taken = false;
    errdefer if (!extra_taken) for (extra.items) |a| {
        _ = mlx.mlx_array_free(a);
    };
    var mb: [160]u8 = undefined;
    var mixer = try layer_weights.loadHcWeights(weights, &config, std.fmt.bufPrint(&mb, "{s}.hyper_connection_mixer", .{prefix}) catch unreachable, false, config.hc_count, config.hidden_size, &extra, allocator, s);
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
    // The `0` is the PLE's ordinal among the config's injection points, not
    // `config.ple_layer_idx` (pinned by the oracle fixture with `ple_layer_ids=[2]`).
    const st = try allocator.create(qwen4_mod.Qwen4State);
    {
        errdefer allocator.destroy(st);
        if (config.ple_layer_idx >= 0) {
            const cache_ram_bytes = qwen4_mod.ngramCacheRamBytes(&config);
            const cap: qwen4_mod.NgramTable.CacheLimit = .{
                .rows = qwen4_mod.ngramRowCacheCapRowsWithEnv(cache_ram_bytes, config.engramOptions().pins),
                .bytes = qwen4_mod.ngramRowCacheBytes(&config),
            };
            st.* = .{
                .hash = try qwen4_mod.NgramHash.init(config.vocab_size, config.ngram_size, config.heads_per_ngram, config.ngram_vocab_base, config.ngram_vocab_divisor, config.ngram_seed, 0, eos),
                .table = switch (config.ngramTableSource()) {
                    .bf16_override => blk: {
                        const dir = config.ngram_bf16_dir.?;
                        log.info("[qwen4] ngram table from the bf16 shards in {s} (SUSHI_NGRAM_BF16_DIR)\n", .{dir});
                        break :blk try qwen4_mod.NgramTable.openBf16WithCap(allocator, dir, cache_ram_bytes, cap);
                    },
                    .bf16_streamed => try qwen4_mod.NgramTable.openBf16WithCap(allocator, config.expert_source_dir orelse return error.MissingExpertSourceDir, cache_ram_bytes, cap),
                    .quantized => blk: {
                        const model_dir = config.expert_source_dir orelse if (config.ngram_table_path) |p| std.fs.path.dirname(p) else null;
                        if (model_dir) |dir| {
                            if (config.ngram_sharded) {
                                break :blk try qwen4_mod.NgramTable.openBf16WithCap(allocator, dir, cache_ram_bytes, cap);
                            }
                        }
                        break :blk try qwen4_mod.NgramTable.openWithCap(config.ngram_table_path orelse return error.MissingNgramTable, cache_ram_bytes, cap);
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
                .table = qwen4_mod.NgramTable.empty(),
            };
        }
    }
    // Release the opened n-gram table (fd, BatchPool, RowCache) if subsequent init fails.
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
    // Overlap bulk expert SSD reads with MTP head loading/eval, `ones_hidden`, and `qwen4_cooler.ownBuiltWeights`.
    // Qwen4 does not run `probeReadRate()` / SSD prefetch, so streamed cache warming is always safe here when not skipped.
    const skip_warm = if (comptime @import("builtin").is_test) config.test_skip_warm else false;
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
    // A hyper-connected trunk: ones(hidden_size) for its weight-less RMS norm.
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
        // Account for any upcoming streamed-expert slabs planned after the table opened so
        // tight-RAM streamed hosts downgrade back to F_NOCACHE=1 instead of warming into swap.
        if (stream) |parts| {
            const p = parts.engine.plan;
            st.table.enforcePageCacheHeadroom(
                p.cache_bytes +| p.workspace_bytes +| p.bounce_bytes,
                qwen4_mod.ngramCacheRamBytes(&config),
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
        // The weights load just evicted the n-gram table from the page cache; a host with
        // table + 32 GiB free warms it back in, in the background, so the first long prompt
        // hits resident pages instead of faulting them in off the SSD.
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

test "Flash-Next state: an empty state releases as a no-op, twice" {
    var state: State = .{};
    state.deinit(std.testing.allocator);
    state.deinit(std.testing.allocator);
    try std.testing.expect(state.model == null and state.mtp == null);
}

test "Flash-Next state: a speculative verify marks the forward's context, and only for its span" {
    var cfg = model.ModelConfig{};
    cfg.model_type = "qwen4_exp"; // arch-scan-exempt: test fixture, not a gate
    var c: arch_state.Ctx = .{};
    arch_state.setVerifyRows(&cfg, &c, true);
    try std.testing.expect((c.get(Ctx) orelse &empty_ctx).verify_rows);
    arch_state.setVerifyRows(&cfg, &c, false);
    try std.testing.expect(!(c.get(Ctx) orelse &empty_ctx).verify_rows);
}

test "Flash-Next state: M-RoPE context propagates mrope_base into PositionContext and scalar shift" {
    const pos = [_]i32{ 0, 1, 2, 0, 1, 2, 0, 1, 2 };
    var c: Ctx = .{};
    try std.testing.expectEqual(@as(c_int, 0), c.mropeScalarShift());
    c.setMrope(&pos, 3, -552);
    try std.testing.expectEqual(@as(usize, 0), c.mrope().?.base);
    try std.testing.expectEqual(@as(c_int, -552), c.mropeScalarShift());
    c.mrope_base = 1024;
    try std.testing.expectEqual(@as(usize, 1024), c.mrope().?.base);
    try std.testing.expectEqual(@as(c_int, 472), c.mropeScalarShift());
    // `setMrope` resets `mrope_base` back to 0 for trunk contexts.
    c.setMrope(&pos, 3, -10);
    try std.testing.expectEqual(@as(usize, 0), c.mrope().?.base);
    try std.testing.expectEqual(@as(c_int, -10), c.mropeScalarShift());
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

test "qwen4_state: scanAffinePrefill scans mixer affine linears through StateBox" {
    try mlx.requireGpu();
    const s = mlx.engine.stream();
    defer _ = mlx.mlx_stream_free(s);
    var w = mlx.mlx_array_new();
    var sc = mlx.mlx_array_new();
    var b = mlx.mlx_array_new();
    defer {
        _ = mlx.mlx_array_free(w);
        _ = mlx.mlx_array_free(sc);
        _ = mlx.mlx_array_free(b);
    }
    try mlx.check(mlx.mlx_zeros(&w, &[_]c_int{ 64, 4 }, 2, .uint32, s));
    try mlx.check(mlx.mlx_zeros(&sc, &[_]c_int{ 64, 1 }, 2, .bfloat16, s));
    try mlx.check(mlx.mlx_zeros(&b, &[_]c_int{ 64, 1 }, 2, .bfloat16, s));

    var box: arch_state.State = .{};
    var st: State = .{};
    var solved: @import("../linear.zig").Affine.Solved = .{ .bits = 2, .group = 64, .mode = .affine };
    const empty: mlx.mlx_array = .{ .ctx = null };
    const hc: layer_weights.HcWeights = .{
        .norm_w = empty,
        .down_w = w,
        .down_s = sc,
        .down_b = b,
        .up_w = empty,
        .up_s = empty,
        .up_b = empty,
        .down = .{ .affine = .{ .w = w, .s = sc, .b = b, .solved = &solved } },
    };
    st.mixer = hc;
    box.set(.qwen4, st);

    var cfg: model.ModelConfig = .{ .model_type = "qwen4_exp", .hidden_size = 64, .hc_count = 1 };
    try arch_state.scanAffinePrefill(&box, &cfg);
    try std.testing.expect(cfg.affine_prefill.has_dq_fallback);
    try std.testing.expect(cfg.affine_prefill.max_dq_weight_bytes > 0);
}
