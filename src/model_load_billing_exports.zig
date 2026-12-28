//! Model-load & billing C-ABI exports (`sushi_mlb_*`) compiled exclusively inside
//! `model_load_billing.o` (`src/model_load_billing_unit.zig`). Every entry is comptime-checked
//! against `model_load_billing_call.Sigs`.
const std = @import("std");
const unit_call = @import("unit_call.zig");
const split = @import("unit_split.zig");
const mlb_call = @import("model_load_billing_call.zig");
const mlb_kld_call = @import("mlb_kld_call.zig");
const billing_call = @import("billing/engine_call.zig");
const state = @import("scheduler/state.zig");
const control_plane = @import("scheduler/control_plane.zig");
const model_lifecycle = @import("scheduler/model_lifecycle.zig");
const memory_bill = @import("memory_bill.zig");
const model_load = @import("model_load.zig");
const load_settings = @import("model_load/settings.zig");
const load_streaming = @import("model_load/streaming.zig");
const load_weights = @import("model_load/weights.zig");
const prefix_attach = @import("model_load/prefix_attach.zig");
const prefix_cache_ops = @import("prefix_cache_ops_types.zig");
const bills = @import("billing/root.zig");
const bills_ledger = @import("billing/ledger_plan.zig");
const bills_policy = @import("billing/policy.zig");
const bills_machine = @import("billing/machine.zig");
const bills_warm = @import("billing/warm.zig");
const billing_types = @import("billing/types.zig");
const billing_ledger = @import("billing/ledger.zig");
const static_bill = @import("billing/static_bill.zig");
const streaming_budget = @import("billing/budget.zig");
const request_media = @import("media_types.zig");
const runtime_state = @import("runtime_state.zig");
const decode_constraints = @import("text_chat.zig").decode_constraints;
const model_mod = @import("model.zig");
const model_registry_mod = @import("model_registry.zig");
const model_settings_mod = @import("model_settings.zig");
const model_weights = @import("model_weights.zig");
const settings_resolve = @import("settings_resolve.zig");
const checkpoint_catalog = @import("checkpoint_catalog.zig");
const kv_quant_config = @import("kv_quant_config.zig");
const tokenizer_mod = @import("text_chat.zig").tokenizer;
const chat_mod = @import("text_chat.zig").chat;
const trunk = @import("trunk.zig");
const vision_queue = @import("media_types.zig");
const offline_opts = @import("offline_opts.zig");
const kld_abi = @import("kld_abi.zig");
const log = @import("log.zig");

const Scheduler = state.Scheduler;
const Slot = state.Slot;
const LoadParams = state.LoadParams;
const LoadRequest = state.LoadRequest;
const UnloadRequest = control_plane.UnloadRequest;
const LoadReport = state.LoadReport;
const UnloadedIdle = state.UnloadedIdle;
const LoadedModel = model_registry_mod.LoadedModel;
const ModelConfig = model_mod.ModelConfig;
const Tokenizer = tokenizer_mod.Tokenizer;
const ChatConfig = chat_mod.ChatConfig;
const Weights = model_weights.Weights;
const Trunk = trunk.Trunk;
const CheckpointCatalog = checkpoint_catalog.CheckpointCatalog;

// Host-exported callbacks for the two host-owned scheduler service hooks.
// Linked in `-Dunits=true` non-host-tier builds where `model_load_billing` exports C-ABI symbols
// (`model_load_billing.o` or GPU test binaries keeping `model_load_billing` local via `exportGpuTestHost`);
// `host_tier` tests and monolithic (`-Dunits=false`) builds supply these via `server.serverServices()` or leave them null.
const host_hooks = if (split.export_model_load_billing and !@import("build_options").host_tier) struct {
    extern fn sushi_host_note_activity() callconv(.c) void;
    extern fn sushi_host_loop_close_bound(
        alloc_ptr: *const std.mem.Allocator,
        lm: *LoadedModel,
        tok: *const Tokenizer,
        prompt_ptr: [*]const u32,
        prompt_len: usize,
        enable_thinking: bool,
        out: *decode_constraints.ThinkBound,
    ) callconv(.c) bool;

    const note_activity: ?state.services_mod.NoteActivityFn = sushi_host_note_activity;
    const loop_close_bound: ?state.services_mod.LoopCloseBoundFn = sushi_host_loop_close_bound;
} else struct {
    const note_activity: ?state.services_mod.NoteActivityFn = null;
    const loop_close_bound: ?state.services_mod.LoopCloseBoundFn = null;
};

/// Fills billing/model-load server default resolvers and service hooks inside `model_load_billing.o`
/// when `params.use_server_defaults` is true so `host.o` and `scheduler.o` never take addresses of
/// billing/model-load functions directly.
pub fn applyServerDefaults(params_in: LoadParams) LoadParams {
    var params = params_in;
    if (!params.use_server_defaults) return params;
    if (params.prefix_cache_mem_resolver == null) params.prefix_cache_mem_resolver = control_plane.wrapMemResolver(bills.prefixCacheMemForLoad);
    if (params.prefix_cache_disk_resolver == null) params.prefix_cache_disk_resolver = control_plane.wrapDiskResolver(bills.prefixCacheDiskForLoad);
    if (params.expert_cache_fit_resolver == null) params.expert_cache_fit_resolver = streaming_budget.wrapFitResolver(streaming_budget.expertCacheFitForLoad);
    params.services = params.services.withDefaults(.{
        .admission = .{
            .fits = state.services_mod.AdmissionHooks.wrapFits(bills.prefillFitsNow),
            .numbers = state.services_mod.AdmissionHooks.wrapNumbers(bills.prefillBillNumbersNow),
            .request_chunk = state.services_mod.wrapRequestChunk(bills.requestPrefillChunkNow),
            .adapt = state.services_mod.AdmissionHooks.wrapAdapt(bills.adaptivePrefillWidthNow),
            .adaptive_enabled = state.services_mod.AdmissionHooks.wrapAdaptiveEnabled(bills_ledger.adaptivePrefillChunkEnabled),
            .widen_ok = state.services_mod.AdmissionHooks.wrapWidenOk(bills.adaptivePrefillWidenStillFits),
            .refused_log = state.services_mod.AdmissionHooks.wrapRefusedLog(bills.logPrefillRefusal),
        },
        .vision = .{
            .encode_available = state.services_mod.VisionHooks.wrapEncodeAvailable(bills.visionEncodeAvailable),
            .image_decode = state.services_mod.VisionHooks.wrapImageDecode(request_media.decodeEncodedImage),
            .encode_bill = state.services_mod.VisionHooks.wrapEncodeBill(request_media.visionEncodeBillBytes),
            .fit_fault = state.services_mod.VisionHooks.wrapFitFault(request_media.towerFitFault),
        },
        .storage = .{
            .load_serving_bill = state.services_mod.wrapLoadServingBill(bills.loadServingBill),
            .disk_ask = state.services_mod.StorageHooks.wrapDiskAsk(bills_policy.diskAskFor),
            .effective_ssm_stride = state.services_mod.StorageHooks.wrapEffectiveSsmStride(bills_policy.effectiveSsmCheckpointStride),
        },
        .thinking = .{
            .loop_close_bound = host_hooks.loop_close_bound,
        },
        .activity = .{
            .note_activity = host_hooks.note_activity,
        },
        .shutdown_flag = &runtime_state.shared().shutdown_requested,
    });
    return params;
}

fn resolveKldBudgetInternal(config: *ModelConfig, opts: *const kld_abi.Options) !streaming_budget.CheckedBudget {
    if (opts.ignore_model_settings_budget) {
        config.overrides.memory_budget_tenths = 0;
        config.overrides.weight_budget_tenths = 0;
        config.overrides.ssd_budget_gb = 0;
        config.overrides.budget_settings_conflict = false;
    }
    return streaming_budget.resolveBudgetCheckedDual(
        config,
        opts.memory_budget_tenths,
        opts.weight_budget_tenths,
        opts.ssd_budget_bytes,
        null,
        null,
    );
}

pub const fns = struct {
    pub fn applyServerDefaults(params_in: LoadParams) LoadParams {
        return @import("model_load_billing_exports.zig").applyServerDefaults(params_in);
    }
    pub fn cmd_memoryBill(allocator: std.mem.Allocator, io: std.Io, args: []const []const u8) anyerror!void {
        return memory_bill.cmdMemoryBill(allocator, io, args);
    }
    pub fn model_load_packShipsMtpHead(io: std.Io, allocator: std.mem.Allocator, model_type: []const u8, model_dir: []const u8) bool {
        return model_load.packShipsMtpHead(io, allocator, model_type, model_dir);
    }
    pub fn model_load_visionModeFor(config: *const ModelConfig, streamed: bool) model_settings_mod.VisionModeChoice {
        return load_settings.visionModeFor(config, streamed);
    }

    pub fn model_load_signalStarted(sch: *Scheduler) void {
        return model_load.signalStarted(sch);
    }
    pub fn model_load_doLoadStartup(sch: *Scheduler, params: LoadParams) anyerror!void {
        return model_load.doLoadOnInferenceThread(sch, params);
    }
    pub fn model_load_recordLoadError(sch: *Scheduler, ename: []const u8) void {
        return model_load.recordLoadError(sch, ename);
    }
    pub fn model_load_runLoadRequest(sch: *Scheduler, req: *LoadRequest) bool {
        return model_load.runLoadRequest(sch, req);
    }
    pub fn model_load_runUnloadRequest(sch: *Scheduler, req: *UnloadRequest) void {
        return model_load.runUnloadRequest(sch, req);
    }
    pub fn model_load_rearmDeclinedTiers(sch: *Scheduler, target: control_plane.BudgetReviseTarget) void {
        const attach = control_plane.cacheAttach(
            prefix_attach.CacheAttach,
            sch.prefix_cache_mem_resolver,
            sch.prefix_cache_disk_resolver,
            sch.ssm_checkpoint_stride,
            sch.ssm_checkpoint_max,
        );
        control_plane.rearmDeclinedTiers(
            prefix_attach.CacheAttach,
            sch.allocator,
            &sch.rearm,
            &sch.tiers_declined,
            attach,
            target,
            prefix_attach.rearmDiskTier,
        );
    }
    pub fn model_load_offlineLoadAndSetup(
        io: std.Io,
        allocator: std.mem.Allocator,
        opts: offline_opts.OfflinePromptOpts,
        config: *ModelConfig,
        tok: *Tokenizer,
        chat_config: *ChatConfig,
        out_weights: *Weights,
        out_xfm: *Trunk,
    ) anyerror!void {
        {
            const st = runtime_state.shared();
            const saved_lora = st.lora_flag;
            var saved_dir_buf: [std.fs.max_path_bytes]u8 = undefined;
            const saved_dir_len = st.lora_model_dir_len;
            @memcpy(saved_dir_buf[0..saved_dir_len], st.loraModelDir());
            defer {
                st.lora_flag = saved_lora;
                st.setLoraModelDir(saved_dir_buf[0..saved_dir_len]);
            }
            st.lora_flag = opts.lora;
            st.setLoraModelDir(if (opts.lora.isRequested()) opts.model_dir else "");
            load_settings.stampLoraAvailability(io, config, opts.model_dir);
        }
        var launch_buf: [384]u8 = undefined;
        if (load_settings.launchRefusalFor(&launch_buf, config, opts.kv_quant_flag, opts.ctx_size, trunk.Trunk.mtpHeadKvQuantFlag().*, .offline)) |r| {
            log.err("{s}\n", .{r.line});
            return r.err;
        }
        load_settings.logIgnoredSettings(config);
        log.info("Loading weights...\n", .{});
        const load_vision = config.has_vision and !opts.no_vision;
        try load_weights.loadTrunkCore(io, allocator, .{
            .profile = .offline,
            .model_dir = opts.model_dir,
            .config = config,
            .load_vision = load_vision,
            .out_weights = out_weights,
            .out_xfm = out_xfm,
        });
        errdefer {
            out_xfm.deinit();
            out_weights.deinit();
        }
        try load_weights.bindTokenizerRuntime(config, tok, chat_config, out_xfm);
        const kv_cache = bills_policy.kvCacheForLaunch(config, opts.kv_quant_flag);
        log.info("[kv-cache] {s} ({s})\n", .{ kv_cache.label(), kv_cache.sourceName() });
        const mtp_choice = load_settings.mtpChoiceFor(opts.mtp_flag, config);
        log.info("[mtp] {s} ({s})\n", .{ mtp_choice.label(), mtp_choice.sourceName() });
        try load_weights.applyRuntimeSetup(.{
            .profile = .offline,
            .config = config,
            .xfm = out_xfm,
            .kv_quant = kv_cache.config,
        });
    }

    pub fn scheduler_ensureLoaded(self: *Scheduler, id_or_empty: []const u8, report: ?*LoadReport) anyerror!*LoadedModel {
        return model_lifecycle.ensureLoaded(self, id_or_empty, report);
    }
    pub fn scheduler_ensureLoadedFresh(self: *Scheduler, id_or_empty: []const u8, report: ?*LoadReport) anyerror!*LoadedModel {
        return model_lifecycle.ensureLoadedFresh(self, id_or_empty, report);
    }
    pub fn scheduler_release(self: *Scheduler, lm: *LoadedModel) void {
        return model_lifecycle.release(self, lm);
    }
    pub fn scheduler_releaseStatus(self: *Scheduler, lm: *LoadedModel) void {
        return model_lifecycle.releaseStatus(self, lm);
    }
    pub fn scheduler_unloadModel(self: *Scheduler, id_or_empty: []const u8) anyerror!void {
        return model_lifecycle.unloadModel(self, id_or_empty);
    }
    pub fn scheduler_unloadModelIfIdle(self: *Scheduler, id_or_empty: []const u8, idle_window_ms: ?i64) anyerror!void {
        return model_lifecycle.unloadModelIfIdle(self, id_or_empty, idle_window_ms);
    }
    pub fn scheduler_requestDiskRearm(self: *Scheduler) void {
        return model_lifecycle.requestDiskRearm(self);
    }
    pub fn scheduler_prefixAdmin(self: *Scheduler, req_in: prefix_cache_ops.ClearRequest) anyerror!prefix_cache_ops.ClearRequest {
        return model_lifecycle.prefixAdmin(self, req_in);
    }
    pub fn scheduler_unloadLruIdleModel(self: *Scheduler, keep: []const u8) ?UnloadedIdle {
        return model_lifecycle.unloadLruIdleModel(self, keep);
    }

    pub fn static_bill_requestEnded(slot: *Slot) void {
        return static_bill.requestEnded(slot);
    }
    pub fn static_bill_admitProtecting(slot: *Slot, protect_ids: []const u64) error{PrefillDoesNotFit}!void {
        return static_bill.admitProtecting(slot, protect_ids);
    }

    pub fn billing_pinAutoContext(config: *ModelConfig) u32 {
        return bills.pinAutoContextImpl(config);
    }
    pub fn billing_prefillAdmissionBill(config: *const ModelConfig, model: ?*LoadedModel, prompt_len: usize, max_tokens: u32, kv_override: ?kv_quant_config.KVQuantConfig, unchunked_prefill: bool, prompt_tokens: ?[]const u32, warm: billing_ledger.WarmPrefix) billing_types.AdmissionBill {
        return bills.prefillAdmissionBillImpl(config, model, prompt_len, max_tokens, kv_override, unchunked_prefill, prompt_tokens, warm);
    }
    pub fn billing_requestContextRefusal(config: *const ModelConfig, prompt_len: usize, max_tokens: u32, kv: kv_quant_config.KVQuantConfig, bill: billing_types.AdmissionBill, warm: billing_ledger.WarmPrefix) ?model_registry_mod.MemoryContextRefusal {
        return bills.requestContextRefusalImpl(config, prompt_len, max_tokens, kv, bill, warm);
    }
    pub fn billing_memoryContextRefusalMessage(allocator: std.mem.Allocator, refusal: model_registry_mod.MemoryContextRefusal) anyerror![]u8 {
        return bills.memoryContextRefusalMessageImpl(allocator, refusal);
    }
    pub fn billing_memoryRefusalMessage(allocator: std.mem.Allocator, prompt_len: usize, max_tokens: u32, fitting_max_tokens: u32, bill: billing_types.AdmissionBill, carries_cache: bool) anyerror![]u8 {
        return bills.memoryRefusalMessageImpl(allocator, prompt_len, max_tokens, fitting_max_tokens, bill, carries_cache);
    }
    pub fn billing_logAdmissionDecision(bill: billing_types.AdmissionBill) void {
        return bills.logAdmissionDecisionImpl(bill);
    }
    pub fn billing_preflightAvailableNow() ?u64 {
        return bills_machine.preflightAvailableNow();
    }
    pub fn billing_transferHeadroomLiveNow(config: *const ModelConfig) u64 {
        return bills_policy.transferHeadroomNow(config, 0).live;
    }
    pub fn billing_transferBytesAdd(bytes: u64) void {
        _ = bills_policy.transferBytes().fetchAdd(bytes, .acq_rel);
    }
    pub fn billing_transferBytesSub(bytes: u64) void {
        var cur = bills_policy.transferBytes().load(.acquire);
        while (true) {
            const next = cur -| bytes;
            cur = bills_policy.transferBytes().cmpxchgWeak(cur, next, .acq_rel, .acquire) orelse return;
        }
    }
    pub fn billing_getEffectiveContextLength(config: *const ModelConfig) u32 {
        return bills_ledger.getEffectiveContextLength(config);
    }
    pub fn billing_admissionCommitBytes(config: *const ModelConfig, prompt_len: usize, max_tokens: u32, kv_bits: u64, width: u32, warm: billing_ledger.WarmPrefix) u64 {
        return bills_ledger.admissionCommitBytes(config, prompt_len, max_tokens, kv_bits, width, warm);
    }
    pub fn billing_walkStrideBase(config: *const ModelConfig, chunk: usize, widens: bool) usize {
        return bills_ledger.walkStrideBase(config, chunk, widens);
    }
    pub fn billing_chunkBoundsOf(config: *const ModelConfig) settings_resolve.ChunkBounds {
        return bills_ledger.chunkBoundsOf(config);
    }
    pub fn billing_speculativeRowsPastEnd(config: *const ModelConfig, warm: billing_ledger.WarmPrefix) u64 {
        return bills_policy.speculativeRowsPastEnd(config, warm);
    }
    pub fn billing_gateEstimateBytes(bytes_on_disk: ?u64, num_hidden_layers: u32, hidden_size: u32) u64 {
        return bills_policy.gateEstimateBytes(bytes_on_disk, num_hidden_layers, hidden_size);
    }
    pub fn billing_launchCheckpointStride(config: *const ModelConfig) u32 {
        return bills_policy.launchCheckpointStride(config);
    }
    pub fn billing_warmRequestBill(config: *const ModelConfig, kv_bits: u64, chunk: u64, mtp_on: bool) u64 {
        return bills_warm.warmRequestBill(config, kv_bits, chunk, mtp_on);
    }
    pub fn billing_warmPlan(config: *const ModelConfig) billing_call.WarmPlan {
        const top = bills_ledger.widestServedRung(config);
        const kv = bills_policy.configuredKvQuantFor(config);
        const bits: u64 = if (kv.scheme == .off) 16 else kv.bits;
        const pick = bills_warm.resolveWarmChunk(config, bits, top);
        const ceil = bills_machine.ceilingNow();
        const floor = bills_policy.PREFILL_CHUNK_LADDER[bills_policy.PREFILL_CHUNK_LADDER.len - 1];
        return .{
            .top = top,
            .kv = kv,
            .chunk = pick.chunk,
            .headroom = pick.headroom,
            .floor_peak = pick.floor_peak,
            .floor_chunk = floor,
            .ceiling_declared = ceil.declared,
            .ceiling_unplanned = ceil.unplanned,
            .ceiling_margin = ceil.margin,
            .ceiling_gpu_floor = ceil.gpu_floor,
            .ceiling_limit = ceil.limit(),
            .longest = if (pick.chunk != 0) @intCast(bills_policy.warmLongestPrompt(config, pick.chunk)) else 0,
            .warm_reply_tokens = bills_policy.WARM_REPLY_TOKENS,
        };
    }

    pub fn static_bill_kvRefusal(buf: []u8, config: *const ModelConfig, kv: kv_quant_config.KVQuantConfig) anyerror!?[]const u8 {
        return static_bill.kvRefusalImpl(buf, config, kv);
    }
    pub fn static_bill_check(config: *const ModelConfig, prompt_len: usize, max_tokens: u32, media: ?*const vision_queue.DeferredMedia, ablated: bool) billing_types.StaticCheck {
        return static_bill.checkImpl(config, prompt_len, max_tokens, media, ablated);
    }
    pub fn static_bill_offLedgerMediaFault(config: *const ModelConfig, media: *const vision_queue.DeferredMedia) ?request_media.MediaFault {
        return static_bill.offLedgerMediaFaultImpl(config, media);
    }
    pub fn static_bill_sealContext(config: *const ModelConfig, room: u64, terms: billing_ledger.RequestTerms) billing_types.SealContext {
        return static_bill.sealContextImpl(config, room, terms);
    }
    pub fn static_bill_sealFloorBytes(config: *const ModelConfig, budget: u64, model_bill_bytes: u64, terms: billing_ledger.RequestTerms, context: u32) u64 {
        return static_bill.sealFloorBytesImpl(config, budget, model_bill_bytes, terms, context);
    }
    pub fn static_bill_syncParked(entry: *LoadedModel) void {
        return static_bill.syncParkedImpl(entry);
    }
    pub fn static_bill_propsJson(allocator: std.mem.Allocator, config: *const ModelConfig) anyerror!?[]u8 {
        return static_bill.propsJsonImpl(allocator, config);
    }
    pub fn static_bill_holdBillProtecting(config: *const ModelConfig, model: ?*const LoadedModel, prompt_len: usize, max_tokens: u32, media: ?*const vision_queue.DeferredMedia, protect_ids: []const u64, ablated: bool) ?state.services_mod.MemoryBill {
        return static_bill.holdBillProtectingImpl(config, model, prompt_len, max_tokens, media, protect_ids, ablated);
    }

    pub fn kld_parseBudgetFlag(kind: mlb_kld_call.KldBudgetFlagKind, raw: []const u8) anyerror!mlb_kld_call.KldBudgetParseResult {
        return switch (kind) {
            .memory_budget_gb => blk: {
                const t = streaming_budget.parseMemoryBudgetGbTenths(raw) catch return error.BadFlagValue;
                break :blk .{ .tenths = t, .bytes = streaming_budget.memoryBudgetTenthsToBytes(t) };
            },
            .weight_budget_gb => blk: {
                const t = streaming_budget.parseWeightBudgetGbTenths(raw) catch return error.BadFlagValue;
                break :blk .{ .tenths = t, .bytes = streaming_budget.memoryBudgetTenthsToBytes(t) };
            },
            .ssd_budget_gb => .{ .bytes = streaming_budget.parseSsdBudgetGb(raw) catch return error.BadFlagValue },
            .wired_margin_gib => .{ .bytes = bills_machine.parseWiredMarginGib(raw) catch return error.BadFlagValue },
        };
    }
    pub fn kld_checkBudgetConflict(weight_bytes: u64, ssd_bytes: u64) anyerror!u32 {
        streaming_budget.checkBudgetFlagConflict(weight_bytes, ssd_bytes) catch return error.ConflictingBudgetFlags;
        return streaming_budget.bytesToMemoryBudgetTenthsCeil(ssd_bytes);
    }
    pub fn kld_prepareConfig(io: std.Io, allocator: std.mem.Allocator, config: *ModelConfig, opts: *const kld_abi.Options) anyerror!bool {
        {
            const st = runtime_state.shared();
            const saved_loop_flag = st.loop_flag;
            const saved_lora_flag = st.lora_flag;
            var saved_dir_buf: [std.fs.max_path_bytes]u8 = undefined;
            const saved_dir_len = st.lora_model_dir_len;
            @memcpy(saved_dir_buf[0..saved_dir_len], st.loraModelDir());
            defer {
                st.loop_flag = saved_loop_flag;
                st.lora_flag = saved_lora_flag;
                st.setLoraModelDir(saved_dir_buf[0..saved_dir_len]);
            }
            st.loop_flag = opts.loop;
            st.lora_flag = opts.lora;
            st.setLoraModelDir(if (opts.lora.isRequested()) opts.model_dir else "");
            load_settings.applyKldSettings(config, model_settings_mod.overrideFor(allocator, io, opts.model_dir), opts);
            if (opts.test_skip_warm) config.test_skip_warm = true;
            load_settings.stampLoopAvailability(io, config, opts.model_dir);
            load_settings.stampLoraAvailability(io, config, opts.model_dir);
        }
        var launch_buf: [384]u8 = undefined;
        if (load_settings.launchRefusalFor(&launch_buf, config, if (opts.kv_quant_given) opts.kv_quant_config else null, opts.ctx_size, trunk.Trunk.mtpHeadKvQuantFlag().*, .offline)) |r| {
            log.err("{s}\n", .{r.line});
            return r.err;
        }
        config.overrides.ctx = model_settings_mod.contextPick(opts.ctx_size, config.overrides.ctx).value;
        const checked = try resolveKldBudgetInternal(config, opts);
        return checked.streamed;
    }
    pub fn kld_resolveStreaming(io: std.Io, allocator: std.mem.Allocator, config: *ModelConfig, catalog: ?*const CheckpointCatalog, opts: *const kld_abi.Options) anyerror!mlb_kld_call.KldStreamingSummary {
        // `kld_prepareConfig` already validated budget conflicts & logged legacy deprecation once.
        const budget = try streaming_budget.resolveBudgetDual(
            opts.memory_budget_tenths,
            opts.weight_budget_tenths,
            opts.ssd_budget_bytes,
            config.overrides.memory_budget_tenths,
            config.overrides.weight_budget_tenths,
            config.overrides.ssd_budget_gb,
            config.supportsExpertStreaming(),
        );
        var settle: bills_machine.SettleBudget = .{};
        const rs = try load_streaming.resolveStreamingBudgetPlan(io, allocator, .{
            .profile = if (opts.resident_calibration) .offline else .kld,
            .model_dir = opts.model_dir,
            .config = config,
            .catalog = catalog,
            .budget = budget,
            .mtp_flag = opts.mtp,
            .settle_budget = &settle,
        });
        if (opts.resident_calibration and !config.expert_resident) return error.CaptureNeedsResidentExperts;
        return .{
            .cache_bytes = rs.plan.cache.cache_bytes,
            .slots_per_layer = rs.plan.cache.slots_per_layer,
        };
    }
    pub fn kld_loadTrunkAndSetup(
        io: std.Io,
        allocator: std.mem.Allocator,
        model_dir: []const u8,
        config: *ModelConfig,
        catalog: ?*const CheckpointCatalog,
        kv_quant: kv_quant_config.KVQuantConfig,
        out_weights: *Weights,
        out_xfm: *Trunk,
    ) anyerror!void {
        try load_weights.loadTrunkCore(io, allocator, .{
            .profile = .kld,
            .model_dir = model_dir,
            .config = config,
            .catalog = catalog,
            .out_weights = out_weights,
            .out_xfm = out_xfm,
        });
        errdefer {
            out_xfm.deinit();
            out_weights.deinit();
        }
        try load_weights.applyRuntimeSetup(.{
            .profile = .kld,
            .config = config,
            .xfm = out_xfm,
            .kv_quant = kv_quant,
        });
    }
    pub fn kld_wiredMarginRefusal(buf: []u8) ?[]const u8 {
        var tmp: [bills_machine.WIRED_MARGIN_REFUSAL_MAX]u8 = undefined;
        const why = bills_machine.wiredMarginRefusal(&tmp, bills_machine.ceilingNow()) orelse return null;
        const n = @min(why.len, buf.len);
        @memcpy(buf[0..n], why[0..n]);
        return buf[0..n];
    }
};

pub fn exportAll() void {
    unit_call.verifySigs(mlb_call.Sigs, fns);
    unit_call.exportAll("sushi_mlb_", fns);
}
