//! What a Flash-Next model owns beyond the trunk: the n-gram hash and table, the final hyper-connection mixer, the MTP
//! head, the QSA scratch, the GDN constants and the persistent SSM group. It lives in `Trunk.arch_state.qwen4`
//! (`arch/arch_state.zig`), loaded after the trunk's own weights and freed before them.
const std = @import("std");
const mlx = @import("../mlx.zig");
const log = @import("../log.zig");
const mrope_mod = @import("../mrope.zig");
const layer_weights = @import("../layer_weights.zig");
const trunk = @import("../trunk.zig");
const arch_state = @import("../arch/arch_state.zig");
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
const model_weights = @import("../model_weights.zig");
const model = @import("../model.zig");
const Trunk = trunk.Trunk;

pub fn controlVectorPath() ?[]const u8 {
    const path = std.mem.span(std.c.getenv("SUSHI_CONTROL_VECTOR") orelse return null);
    return if (path.len == 0) null else path;
}

fn loadControlVectors(allocator: std.mem.Allocator, path: []const u8, s: mlx.mlx_stream, hidden_size: u32) !qwen4_mod.ControlVectorLayers {
    var cv_weights = model_weights.Weights.init(allocator);
    defer cv_weights.deinit();
    const path_z = try allocator.dupeSentinel(u8, path, 0);
    defer allocator.free(path_z);
    try model_weights.loadSafetensorsFile(allocator, &cv_weights, path_z, s, false);
    const dir_arr = cv_weights.get("directions") orelse return error.MissingControlVectorDirections;
    try mlx.check(mlx.mlx_array_eval(dir_arr));
    const shape = mlx.getShape(dir_arr);
    if (shape.len != 2 or shape[0] != 48 or shape[1] != hidden_size) return error.InvalidControlVectorShape;
    var digest = std.crypto.hash.sha2.Sha256.init(.{});
    var cv_layers: qwen4_mod.ControlVectorLayers = .{
        .d_col = @splat(.{ .ctx = null }),
        .d_row = @splat(.{ .ctx = null }),
    };
    errdefer cv_layers.deinit();
    const hidden: c_int = @intCast(hidden_size);
    const col_shape = [_]c_int{ hidden, 1 };
    const row_shape = [_]c_int{ 1, 1, 1, hidden };
    for (0..48) |l_idx| {
        const l_int: c_int = @intCast(l_idx);
        var d_1d = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(d_1d);
        try mlx.check(mlx.mlx_slice(
            &d_1d,
            dir_arr,
            &[_]c_int{ l_int, 0 },
            2,
            &[_]c_int{ l_int + 1, hidden },
            2,
            &[_]c_int{ 1, 1 },
            2,
            s,
        ));
        var d_bf16 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(d_bf16);
        try mlx.check(mlx.mlx_astype(&d_bf16, d_1d, .bfloat16, s));
        var col = mlx.mlx_array_new();
        {
            errdefer _ = mlx.mlx_array_free(col);
            try mlx.check(mlx.mlx_reshape(&col, d_bf16, &col_shape, 2, s));
            try mlx.check(mlx.mlx_array_eval(col));
        }
        const words = mlx.mlx_array_data_bfloat16(col) orelse {
            _ = mlx.mlx_array_free(col);
            return error.ControlVectorReadback;
        };
        digest.update(std.mem.sliceAsBytes(words[0..hidden_size]));
        cv_layers.d_col[l_idx] = col;
        var row = mlx.mlx_array_new();
        {
            errdefer _ = mlx.mlx_array_free(row);
            try mlx.check(mlx.mlx_reshape(&row, d_bf16, &row_shape, 4, s));
            try mlx.check(mlx.mlx_array_eval(row));
        }
        cv_layers.d_row[l_idx] = row;
    }
    digest.final(&cv_layers.digest);
    return cv_layers;
}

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
    /// exp(-exp(A_log)·softplus(a+dt_bias)) as one kernel.
    compiled_gdn_gate: ?mlx.mlx_closure = null,
    /// The hyper-connection elementwise tails, one kernel each: silu(down), mean(σ(up)·normed), 2σ(inject),
    /// stream + out·inj.
    compiled_hc_silu: ?mlx.mlx_closure = null,
    compiled_hc_mix: ?mlx.mlx_closure = null,
    compiled_hc_inj: ?mlx.mlx_closure = null,
    compiled_hc_write: ?mlx.mlx_closure = null,
    ssm_group: trunk.PersistentSsmGroup = .{},
    /// The batched decode's async-eval layer stride (0 = off); serial decode uses the trunk's `decode_async_ladder`.
    decode_async_ladder: u32 = 0,
    /// D97 static-bill arena plans (`qwen4_plan`): `recorded` between `planRecord` and `planBuild`; `plans` once live.
    recorded: ?*qwen4_plan.Plans = null,
    plans: ?*qwen4_plan.Plans = null,
    /// Cooler-native looped reasoning runtime (`qwen4_loop_rt`); null when loop is off (`T = 1` stock bypass).
    loop: ?*qwen4_loop_rt.LoopRuntime = null,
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

    pub fn headEntry(self: *State) ?*trunk.SSMCacheEntry {
        return if (self.mtp) |*m| &m.entry else null;
    }

    pub fn verifyRowsGrouped(t: *Trunk, token_rows: []const mlx.mlx_array, ctxs: []const *trunk.ForwardCtx) bool {
        return qwen4_forward.qwen4VerifyRowsEligible(t, token_rows, ctxs);
    }

    pub const forwardVerifyRowsGrouped = qwen4_forward.forwardQwen4VerifyRows;

    pub fn compile(t: *Trunk, set: arch_state.CompileSet) void {
        if (!isLoaded(t)) return;
        if (t.config.linear_num_key_heads > 0) qwen4_gdn.compileGdnGate(t);
        if (set == .all) qwen4_hc.compileQwen4Hc(t);
    }

    pub const applyHeadKvQuant = qwen4_mtp.qwen4MtpApplyKvQuant;
    pub const buildDraftRerank = qwen4_mtp.qwen4BuildDraftRerank;
    pub const draftShortlists = qwen4_mtp.qwen4DraftShortlistsBatched;
    pub const markHeadCheckpoint = qwen4_mtp.qwen4MtpMarkQsaLeftover;

    pub fn logHeadCheckpointFailure(e: anyerror) void {
        log.debug("[qwen4] MTP head leftover mark failed: {s}\n", .{@errorName(e)});
    }
    pub const markTablesStale = qwen4_qsa.markQsaPooledRopeStale;
    pub const resetTables = qwen4_qsa.resetQsaPooledRope;
    pub const releaseGroup = qwen4_ssm_group.ssmGroupRelease;
    pub const dropGroup = qwen4_ssm_group.ssmGroupDrop;
    pub const flushDeferred = qwen4_hc.flushDeferredPle;
    pub const flushDeferredGroup = qwen4_hc.flushDeferredPleGroup;
    pub const discardDeferred = qwen4_hc.discardDeferredPle;

    pub fn init(self: *State, args: arch_state.InitArgs) !?Trunk.ExpertStreamParts {
        return load(self, args);
    }

    /// Frees the compiled closures; the forward falls back to the unfused ops until they are compiled again.
    pub fn clearCompiled(self: *State) void {
        const closures = .{ &self.compiled_gdn_gate, &self.compiled_hc_silu, &self.compiled_hc_mix, &self.compiled_hc_inj, &self.compiled_hc_write };
        inline for (closures) |c| {
            if (c.*) |closure| _ = mlx.mlx_closure_free(closure);
            c.* = null;
        }
    }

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
    }
};

/// Flash-Next's state on `t`.
pub fn stateOf(t: *Trunk) *State {
    return &t.arch_state.qwen4;
}

pub fn stateOfConst(t: *const Trunk) *const State {
    return &t.arch_state.qwen4;
}

/// Flash-Next's part of a forward context.
pub fn ctxOf(c: *trunk.ForwardCtx) *Ctx {
    return &c.arch_ctx.qwen4;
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
    /// The PLE rows a forward over lazy ids (`ForwardCtx.lazy_ids`) left unfilled: `flushDeferredPle` gathers them on
    /// the host right before the graph is evaluated; a forward evaluated with them pending reads zero rows.
    ple_pending: ?qwen4_hc.PlePending = null,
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
        return .{ .pos = pos, .total = self.mrope_total, .delta = self.mrope_delta };
    }

    pub fn setLayerCapture(self: *Ctx, input: ?mlx.mlx_array, skip_ple: bool) void {
        self.skip_ple = skip_ple;
        if (input) |i| self.stream_in = i;
    }

    pub fn setMrope(self: *Ctx, pos: ?[]const i32, total: usize, delta: i32) void {
        self.mrope_pos = pos;
        self.mrope_total = total;
        self.mrope_delta = delta;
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
    const eos: u32 = config.ngram_eos;
    // The `0` is the PLE's ordinal among the config's injection points, not
    // `config.ple_layer_idx` (pinned by the oracle fixture with `ple_layer_ids=[2]`).
    try qwen4_qsa_state.checkQsaCompressRatio(config.indexer_compress_ratio);
    const st = try allocator.create(qwen4_mod.Qwen4State);
    {
        errdefer allocator.destroy(st);
        if (config.ple_layer_idx >= 0) {
            const cache_ram_bytes = qwen4_mod.ngramCacheRamBytes(&config);
            st.* = .{
                .hash = try qwen4_mod.NgramHash.init(config.vocab_size, config.ngram_size, config.heads_per_ngram, config.ngram_vocab_base, config.ngram_vocab_divisor, config.ngram_seed, 0, eos),
                .table = switch (config.ngramTableSource()) {
                    .bf16_override => blk: {
                        const dir = config.ngram_bf16_dir.?;
                        log.info("[qwen4] ngram table from the bf16 shards in {s} (SUSHI_NGRAM_BF16_DIR)\n", .{dir});
                        break :blk try qwen4_mod.NgramTable.openBf16WithRamBytes(allocator, dir, cache_ram_bytes);
                    },
                    .bf16_streamed => try qwen4_mod.NgramTable.openBf16WithRamBytes(allocator, config.expert_source_dir orelse return error.MissingExpertSourceDir, cache_ram_bytes),
                    .quantized => blk: {
                        const model_dir = config.expert_source_dir orelse if (config.ngram_table_path) |p| std.fs.path.dirname(p) else null;
                        if (model_dir) |dir| {
                            if (@import("../ngram_store.zig").hasShardsInDir(allocator, dir)) {
                                break :blk try qwen4_mod.NgramTable.openBf16WithRamBytes(allocator, dir, cache_ram_bytes);
                            }
                        }
                        break :blk try qwen4_mod.NgramTable.openWithRamBytes(config.ngram_table_path orelse return error.MissingNgramTable, cache_ram_bytes);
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
    // Once published the state may run its table's warm thread, which `deinit` joins.
    errdefer {
        st.deinit();
        allocator.destroy(st);
    }
    if (controlVectorPath()) |cv_path| {
        st.control_vectors = loadControlVectors(allocator, cv_path, s, config.hidden_size) catch |err| {
            log.err("[qwen4] failed to load control vector from {s}: {s}\n", .{ cv_path, @errorName(err) });
            return err;
        };
        log.info("[qwen4] loaded & pre-cached control vector from {s}\n", .{cv_path});
    }
    if (config.ple_layer_idx >= 0) {
        if (st.table.rows != st.hash.total_rows or st.table.dim * st.hash.n_heads != config.ple_embed_dim) {
            log.err("[qwen4] ngram_table.bin geometry {d}x{d} does not match the config ({d} rows, {d} heads x dim)\n", .{ st.table.rows, st.table.dim, st.hash.total_rows, st.hash.n_heads });
            return error.NgramTableMismatch;
        }
        var gpu_bytes: usize = 0;
        _ = mlx.mlx_get_active_memory(&gpu_bytes);
        st.table.calibrateArm();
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
        log.info("[qwen4] n-gram table {d} rows x {d} ({d}-bit, {s}), PLE at layer {d}, QSA budget {d}/{d}\n", .{ st.table.rows, st.table.dim, st.table.bits, if (st.table.bf16 != null) "sharded pread" else "mmapped", config.ple_layer_idx, config.indexer_budget, config.indexer_compress_ratio });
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
    try std.testing.expect(c.qwen4.verify_rows);
    arch_state.setVerifyRows(&cfg, &c, false);
    try std.testing.expect(!c.qwen4.verify_rows);
}
