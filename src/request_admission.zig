//! Request admission, memory precheck (`checkAttentionMemory`), speculation /
//! MTP eligibility, batching verdicts, and per-request identity/timeout helpers
//! extracted from `server.zig` and `generation_stream.zig`.
const std = @import("std");
const arch_handle = @import("arch/handle.zig");
const bills = @import("billing/root.zig");
const bills_policy = @import("billing/policy.zig");
const bills_refusal = @import("billing/refusal.zig");
const decode_constraints = @import("text/decode_constraints.zig");
const generate_mod = @import("generate.zig");
const http = @import("http.zig");
const http_conn = @import("http_conn.zig");
const log = @import("log.zig");
const model_mod = @import("model.zig");
const model_parse = @import("model_parse.zig");
const model_weights = @import("model_weights.zig");
const model_registry_mod = @import("model_registry.zig");
const mtp_mod = @import("mtp.zig");
const mtp_plan = @import("mtp_plan.zig");
const sampler = @import("sampler.zig");
const sched_policy = @import("sched_policy.zig");
const scheduler_mod = @import("scheduler.zig");
const server_state = @import("server_state.zig");
const slot_admission = @import("slot_admission.zig");
const static_bill = @import("billing/static_bill.zig");
const trunk = @import("trunk.zig");
const vision_queue = @import("vision_queue.zig");

const LoadedModel = model_registry_mod.LoadedModel;

pub const StreamMode = enum { regular, drafter, mtp };

pub const RequestSpec = struct { use_mtp: bool, use_drafter: bool };

/// The ONE request-level spec dispatch, shared by every surface x stream /
/// non-stream. Priority: DFlash > MTP, mirroring `sched_policy.specInitWiring`.
/// A grammar constraint disables every mode; a repeat or presence penalty
/// disables only the sidecar and the drafter, since MTP shifts its verify rows for it.
pub fn requestSpecModes(
    enable_drafter: bool,
    enable_mtp: bool,
    dflash_loaded: bool,
    mtp_loaded: bool,
    sampling: sampler.SamplingParams,
) RequestSpec {
    const spec_ok = !mtp_plan.mtpUnsupported(sampling);
    const sidecar = spec_ok and !sampler.penaltyActive(sampling) and enable_drafter and dflash_loaded;
    const use_dflash = sidecar and dflash_loaded;
    const use_mtp = !use_dflash and spec_ok and enable_mtp and mtp_loaded;
    const use_drafter = use_dflash or (!use_mtp and sidecar);
    return .{
        .use_mtp = use_mtp,
        .use_drafter = use_drafter,
    };
}

/// A request that asked for MTP and runs without it says why; the boot line says MTP is on.
pub fn noteMtpRefused(enable_mtp: bool, mtp_loaded: bool, sampling: sampler.SamplingParams) void {
    if (!enable_mtp or !mtp_loaded) return;
    if (mtp_plan.mtpRefusal(sampling)) |why| log.info("  mtp=disabled ({s})\n", .{why});
}

pub fn pickStreamMode(
    enable_drafter: bool,
    enable_mtp: bool,
    dflash_loaded: bool,
    mtp_loaded: bool,
    sampling: sampler.SamplingParams,
) StreamMode {
    const r = requestSpecModes(enable_drafter, enable_mtp, dflash_loaded, mtp_loaded, sampling);
    if (r.use_mtp) return .mtp;
    if (r.use_drafter) return .drafter;
    return .regular;
}

/// Will this request build the MTP head's cache? The admission bill prices the head's KV, state and QSA ring
/// only then: a request a DFlash2 drafter serves never allocates them.
pub fn requestBillsMtpHead(
    enable_drafter: bool,
    enable_mtp: bool,
    dflash_loaded: bool,
    mtp_loaded: bool,
    sampling: sampler.SamplingParams,
) bool {
    return requestSpecModes(enable_drafter, enable_mtp, dflash_loaded, mtp_loaded, sampling).use_mtp;
}

/// The per-request `enable_mtp` default, for a request that omitted the field.
/// `served`: `model.served_model_types` default ON with a head loaded; the
/// expert-streaming path keeps the `force` rule.
pub fn defaultEnableMtp(mtp_loaded: bool, is_moe: bool, force: bool, native_measured: bool, served: bool) bool {
    if (!mtp_loaded) return false;
    return !is_moe or force or native_measured or served;
}

pub fn defaultEnableMtpForStreaming(mtp_loaded: bool, is_moe: bool, force: bool, native_measured: bool, served: bool, expert_streaming: bool) bool {
    if (expert_streaming) return mtp_loaded and force;
    return defaultEnableMtp(mtp_loaded, is_moe, force, native_measured, served);
}

/// Does this model's MTP head carry the measured native-MoE exemption?
pub fn nativeMeasuredMoeHead(lm: *LoadedModel) bool {
    const x = arch_handle.trunk(lm.handle orelse return false);
    return x.nativeMoeMtpHeadMeasured();
}

/// Can this model run an MTP-flagged request speculatively?
pub fn mtpCapable(lm: *LoadedModel) bool {
    return lm.mtp != null;
}

/// The id of the request a handler has just read, which its log lines carry from the `POST` line on.
pub fn takeRequestId() u64 {
    const sch = server_state.global_scheduler orelse return 0;
    return sch.takeRequestId();
}

/// What drafts for a request that speculates through this model's head: `mtp`, or the arch's own drafter.
pub fn headDrafterName(lm: *const LoadedModel) []const u8 {
    return if (lm.mtp) |head| @tagName(head.kind()) else "mtp";
}

/// A block drafter (DSpark, DFly2) or Step-5 MTP-3 drafter verifies each row under that row's grammar mask.
pub fn rowMaskedDrafter(lm: *LoadedModel) bool {
    return if (lm.mtp) |head| head.usesDrafterRounds() else false;
}

/// `--max-mtp-ctx` admission: MTP is refused past the operator's context ceiling.
pub fn admitMtpForCtx(enable_mtp: bool, prompt_tokens: usize) bool {
    if (!enable_mtp) return false;
    const max = generate_mod.max_mtp_ctx;
    if (mtp_mod.mtpCtxWithinLimit(max, prompt_tokens)) return true;
    log.info("  mtp=off (ctx {d} > --max-mtp-ctx {d})\n", .{ prompt_tokens, max });
    return false;
}

pub fn getTimeoutNs() u64 {
    if (server_state.server_config.request_timeout_sec == 0) return 0;
    return @as(u64, server_state.server_config.request_timeout_sec) * std.time.ns_per_s;
}

/// The model-level half of `Scheduler.batchVerdict`: does this loaded model
/// batch decode at all? Per-slot arms (spec, grammar) come later.
pub fn batchVerdictFor(entry: *const LoadedModel) sched_policy.BatchVerdict {
    const exclusive = if (entry.handle) |h| arch_handle.ownsModuleDecodeState(h) else false;
    return batchVerdictOf(entry.config, exclusive);
}

pub fn batchVerdictOf(cfg: ?*const model_mod.ModelConfig, exclusive: bool) sched_policy.BatchVerdict {
    if (exclusive) return .exclusive;
    const c = cfg orelse return .arch;
    return if (slot_admission.configBatchesDecode(c)) .ok else .arch;
}

/// The boot line's account of concurrent requests, from the verdict `/props` reports.
pub fn concurrencyClause(verdict: sched_policy.BatchVerdict) []const u8 {
    return switch (verdict) {
        .ok => "batched decode on",
        .exclusive => "batched decode off; concurrent requests queue, one at a time",
        else => "batched decode off; concurrent requests interleave serially",
    };
}

/// `fitAfterUnloadingIdle`'s context for one request: each unload re-bills the same prompt.
const IdleUnloadFit = struct {
    sch: *scheduler_mod.Scheduler,
    model: ?*LoadedModel,
    bill: *bills.AdmissionBill,
    config: *const model_mod.ModelConfig,
    prompt_ids: []const u32,
    max_tokens: u32,
    kv_override: ?trunk.KVQuantConfig,
    unchunked_prefill: bool,
    enable_mtp: bool,

    fn unloadOne(self: *IdleUnloadFit) bool {
        const gone = self.sch.unloadLruIdleModel(if (self.model) |m| m.id else "") orelse return false;
        log.info("  prompt {d} tokens does not fit: unloaded idle model {s} ({d} MB)\n", .{ self.prompt_ids.len, gone.id, gone.bytes / (1024 * 1024) });
        self.bill.* = bills.prefillAdmissionBill(self.config, self.model, self.prompt_ids.len, self.max_tokens, self.kv_override, self.unchunked_prefill, self.prompt_ids, .{ .mtp_on = self.enable_mtp });
        return true;
    }
};

/// `model` is the requested model (null in a test with none), whose hot cache alone is credited and which stays loaded.
/// `media` is the request's deferred images, which a load on the ledger bills with the request.
pub fn checkAttentionMemory(
    allocator: std.mem.Allocator,
    stream: *http_conn.Conn,
    prompt_ids: []const u32,
    max_tokens: u32,
    config: *const model_mod.ModelConfig,
    model: ?*LoadedModel,
    is_anthropic: bool,
    kv_override: ?trunk.KVQuantConfig,
    unchunked_prefill: bool,
    enable_mtp: bool,
    media: ?*const vision_queue.DeferredMedia,
) !bool {
    const pricing = bills_policy.priceAblation(stream.ablation != null);
    defer bills_policy.setPricingAblation(pricing);
    const kv = kv_override orelse bills_policy.configuredKvQuantFor(config);
    var kv_buf: [384]u8 = undefined;
    if (try static_bill.kvRefusal(&kv_buf, config, kv)) |msg| {
        if (is_anthropic) {
            try http_conn.sendAnthropicError(allocator, stream, "invalid_request_error", msg, 400);
        } else {
            try http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", msg, null);
        }
        return false;
    }
    const prompt_len: usize = prompt_ids.len;
    // Refused before any byte, so a stream and a non-stream request answer the same; the scheduler refuses the same rule.
    if (config.max_kv_tokens > 0) {
        const reservation = @as(u64, prompt_len) + max_tokens;
        if (reservation > config.max_kv_tokens) {
            var buf: [512]u8 = undefined;
            const msg = slot_admission.maxKvTokensRefusal(&buf, config.max_kv_tokens, reservation, prompt_len, max_tokens);
            http.countRejected();
            if (is_anthropic) {
                try http_conn.sendAnthropicError(allocator, stream, "invalid_request_error", msg, 400);
            } else {
                try http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", msg, 400);
            }
            return false;
        }
    }
    if (config.static_ledger != null) switch (static_bill.check(config, prompt_len, max_tokens, media)) {
        .proceed => return true,
        .refused => |r| {
            const msg = try bills.memoryContextRefusalMessage(allocator, r);
            defer allocator.free(msg);
            http.countRejected();
            if (is_anthropic) {
                try http_conn.sendAnthropicError(allocator, stream, "invalid_request_error", msg, 400);
            } else {
                try http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", msg, 400);
            }
            return false;
        },
    };
    // Off-ledger multimodal requests must prove their vision encode fits before HTTP 200 OK streaming begins,
    // matching `vision_queue.EncodeRun.step` so oversized images/videos return HTTP 400 rather than failing mid-stream.
    if (media) |d| {
        var media_fault = static_bill.offLedgerMediaFault(config, d);
        if (media_fault != null) if (server_state.global_scheduler) |sch| {
            while (media_fault != null) {
                const gone = sch.unloadLruIdleModel(if (model) |m| m.id else "") orelse break;
                log.info("  media encode does not fit: unloaded idle model {s} ({d} MB)\n", .{ gone.id, gone.bytes / (1024 * 1024) });
                media_fault = static_bill.offLedgerMediaFault(config, d);
            }
        };
        if (media_fault) |fault| {
            log.warn("  media encode refused at ingress ({s})\n", .{fault.text()});
            http.countRejected();
            if (is_anthropic) {
                try http_conn.sendAnthropicError(allocator, stream, "invalid_request_error", fault.text(), 400);
            } else {
                try http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", fault.text(), 400);
            }
            return false;
        }
    }
    if (config.num_attention_heads == 0) return true; // unknown architecture, skip check
    // The connection thread has no slot and no cache: it bills cold and defers a warm prompt.
    var bill = bills.prefillAdmissionBill(config, model, prompt_len, max_tokens, kv_override, unchunked_prefill, prompt_ids, .{ .mtp_on = enable_mtp });
    bills.logAdmissionDecision(bill);
    const needed = bill.needed;
    const available = bill.available;
    if (needed > available and bill.fitsAfterEviction()) {
        const u = bills_refusal.Mem.unitOf(needed, available +| bill.evictable);
        log.info("  prompt {d} tokens needs {f}, {f} available + {f} reclaimable hot cache (of {f} resident) — admitting, the prefill will evict\n", .{
            prompt_len, bills_refusal.Mem.need(needed, u), bills_refusal.Mem.have(available, u), bills_refusal.Mem.have(bill.evictionCredit(), u), bills_refusal.Mem.have(bill.evictable, u),
        });
        return true;
    }
    if (needed > available and bills.pinnedResidentBytes(bill) > 0) {
        const u = bills_refusal.Mem.unitOf(needed, available +| bills.pinnedResidentBytes(bill));
        log.info("  prompt {d} tokens needs {f} cold, {f} available, and {f} of hot cache is a prefix this prompt would SHARE — deferring to the prefill, which bills the warm request\n", .{
            prompt_len, bills_refusal.Mem.need(needed, u), bills_refusal.Mem.have(available, u), bills_refusal.Mem.have(bills.pinnedResidentBytes(bill), u),
        });
        return true;
    }
    if (needed > available) if (server_state.global_scheduler) |sch| {
        var unloading = IdleUnloadFit{ .sch = sch, .model = model, .bill = &bill, .config = config, .prompt_ids = prompt_ids, .max_tokens = max_tokens, .kv_override = kv_override, .unchunked_prefill = unchunked_prefill, .enable_mtp = enable_mtp };
        if (bills.fitAfterUnloadingIdle(&bill, &unloading, IdleUnloadFit.unloadOne)) return true;
    };
    if (bill.needed > bill.available) if (server_state.global_scheduler) |sch| {
        const live = slot_admission.liveHold(sch);
        if (live.requests > 0 and bill.fitsOnceAlone(live.bytes)) {
            const u = bills_refusal.Mem.unitOf(bill.needed, bill.available +| bill.evictionCredit() +| live.bytes);
            log.info("[admission] prompt {d} tokens needs {f}, {f} available + {f} reclaimable hot cache + {f} the running requests hold — deferring until {d} running requests finish\n", .{
                prompt_len, bills_refusal.Mem.need(bill.needed, u), bills_refusal.Mem.have(bill.available, u), bills_refusal.Mem.have(bill.evictionCredit(), u), bills_refusal.Mem.have(live.bytes, u), live.requests,
            });
            return true;
        }
    };
    if (bill.needed > bill.available) {
        const u = bills_refusal.Mem.unitOf(bill.needed, bill.available +| bill.evictable);
        log.warn("  prompt {d} tokens needs {f} (KV+working+margin) at prefill chunk {d}, {f} available + {f} reclaimable of {f} resident hot cache — rejecting\n", .{
            prompt_len, bills_refusal.Mem.need(bill.needed, u), bill.chunk, bills_refusal.Mem.have(bill.available, u), bills_refusal.Mem.have(bill.evictionCredit(), u), bills_refusal.Mem.have(bill.evictable, u),
        });
        const refusal = bills.requestContextRefusal(config, prompt_len, max_tokens, kv, bill, .{ .mtp_on = enable_mtp });
        const msg = if (refusal) |r|
            try bills.memoryContextRefusalMessage(allocator, r)
        else
            try bills.memoryRefusalMessage(allocator, prompt_len, max_tokens, fitting: {
                const carries = config.admissionEvictsHotCache();
                const Need = struct {
                    config: *const model_mod.ModelConfig,
                    model: ?*LoadedModel,
                    prompt_ids: []const u32,
                    kv_override: ?trunk.KVQuantConfig,
                    unchunked_prefill: bool,
                    enable_mtp: bool,
                    pub fn at(n: @This(), m: u32) u64 {
                        return bills.prefillAdmissionBill(n.config, n.model, n.prompt_ids.len, m, n.kv_override, n.unchunked_prefill, n.prompt_ids, .{ .mtp_on = n.enable_mtp }).needed;
                    }
                };
                const need: Need = .{ .config = config, .model = model, .prompt_ids = prompt_ids, .kv_override = kv_override, .unchunked_prefill = unchunked_prefill, .enable_mtp = enable_mtp };
                break :fitting bills.fittingMaxTokensBy(max_tokens, if (carries) bill.available +| bill.evictionCredit() else bill.available, need);
            }, bill, config.admissionEvictsHotCache());
        defer allocator.free(msg);
        http.countRejected();
        if (is_anthropic) {
            try http_conn.sendAnthropicError(allocator, stream, "invalid_request_error", msg, 400);
        } else {
            try http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", msg, 400);
        }
        return false;
    }
    return true;
}

// ── Tests ──

const test_note = @import("test_note.zig");
const fixtures = @import("billing/fixtures_test.zig");
const ModelRegistry = model_registry_mod.ModelRegistry;

test "requestSpecModes: a loaded DFlash sidecar outranks the checkpoint's MTP head" {
    const plain = sampler.SamplingParams{};
    var r = requestSpecModes(true, true, true, true, plain);
    try std.testing.expect(r.use_drafter and !r.use_mtp);
    try std.testing.expectEqual(StreamMode.drafter, pickStreamMode(true, true, true, true, plain));
    r = requestSpecModes(true, true, false, true, plain);
    try std.testing.expect(r.use_mtp and !r.use_drafter);
    try std.testing.expectEqual(StreamMode.mtp, pickStreamMode(true, true, false, true, plain));
    r = requestSpecModes(false, true, true, true, plain);
    try std.testing.expect(r.use_mtp and !r.use_drafter);
    var dummy: decode_constraints.Constraint = .{ .grammar = undefined, .token_bytes = undefined, .mask_buf = &.{} };
    r = requestSpecModes(true, true, true, true, .{ .constraint = &dummy });
    try std.testing.expect(!r.use_mtp and !r.use_drafter);
    r = requestSpecModes(true, true, false, false, plain);
    try std.testing.expect(!r.use_mtp and !r.use_drafter);
    try std.testing.expectEqual(StreamMode.regular, pickStreamMode(true, true, false, false, plain));
}

test "requestSpecModes: a repeat, presence or frequency penalty keeps the sidecar off but MTP on" {
    const presence = sampler.SamplingParams{ .presence_penalty = 1.5 };
    const repeat = sampler.SamplingParams{ .repeat_penalty = 1.1 };
    const frequency = sampler.SamplingParams{ .frequency_penalty = 0.5 };
    for ([_]sampler.SamplingParams{ presence, repeat, frequency }) |sampling| {
        var r = requestSpecModes(true, true, true, true, sampling);
        try std.testing.expect(r.use_mtp and !r.use_drafter);
        try std.testing.expectEqual(StreamMode.mtp, pickStreamMode(true, true, true, true, sampling));
        r = requestSpecModes(true, true, false, true, sampling);
        try std.testing.expect(r.use_mtp and !r.use_drafter);
        r = requestSpecModes(true, false, true, false, sampling);
        try std.testing.expect(!r.use_mtp and !r.use_drafter);
    }
}

test "the bill prices the MTP head only for a request that runs it: a DFlash2 request never builds the head's cache" {
    try test_note.needArchs(&.{"qwen4"});
    const t = std.testing;
    const saved_force = server_state.server_config.default_force_mtp;
    defer server_state.server_config.default_force_mtp = saved_force;
    server_state.server_config.default_force_mtp = false;
    const plain = sampler.SamplingParams{};
    try t.expect(!requestBillsMtpHead(true, true, true, true, plain));
    try t.expect(requestBillsMtpHead(false, true, true, true, plain));
    try t.expect(requestBillsMtpHead(true, true, true, true, .{ .presence_penalty = 1.5 }));
    try t.expect(requestBillsMtpHead(true, true, false, true, plain));
    try t.expect(!requestBillsMtpHead(true, false, false, true, plain));
    var cfg = fixtures.qwen4ExpOomConfig();
    cfg.overrides.mtp = null;
    cfg.dflash.loaded = true;
    const seq: u64 = 100_000;
    const dflash = bills.prefillRequestTerms(&cfg, seq, 4096, 8, 4096, .{ .mtp_on = requestBillsMtpHead(true, true, true, true, plain) });
    const head = bills.prefillRequestTerms(&cfg, seq, 4096, 8, 4096, .{ .mtp_on = requestBillsMtpHead(false, true, true, true, plain) });
    try t.expectEqual(@as(u64, 0), dflash.mtp_head_kv_bytes);
    try t.expect(head.mtp_head_kv_bytes > 0);
    try t.expect(head.state_bytes > dflash.state_bytes);
    try t.expect(head.qsa_ring_bytes > dflash.qsa_ring_bytes);
}

test "getTimeoutNs computes correctly" {
    const saved = server_state.server_config.request_timeout_sec;
    defer server_state.server_config.request_timeout_sec = saved;

    server_state.server_config.request_timeout_sec = 0;
    try std.testing.expectEqual(@as(u64, 0), getTimeoutNs());

    server_state.server_config.request_timeout_sec = 300;
    try std.testing.expectEqual(@as(u64, 300) * std.time.ns_per_s, getTimeoutNs());
}

test "defaultEnableMtp: --mtp forces the native head on for MoE targets" {
    const t = std.testing;
    try t.expect(!defaultEnableMtp(false, false, false, false, false));
    try t.expect(!defaultEnableMtp(false, true, true, false, false));
    try t.expect(defaultEnableMtp(true, false, false, false, false));
    try t.expect(defaultEnableMtp(true, false, true, false, false));
    try t.expect(!defaultEnableMtp(true, true, false, false, false));
    try t.expect(defaultEnableMtp(true, true, true, false, false));
    try t.expect(defaultEnableMtp(true, true, false, true, false));
    try t.expect(!defaultEnableMtp(false, true, false, true, false));
    try t.expect(!defaultEnableMtpForStreaming(true, false, false, true, false, true));
    try t.expect(defaultEnableMtpForStreaming(true, true, true, false, false, true));
}

test "defaultEnableMtp: a served MoE pack with its head loaded defaults ON; streaming keeps --mtp" {
    const t = std.testing;
    try t.expect(defaultEnableMtp(true, true, false, false, true));
    try t.expect(!defaultEnableMtp(false, true, false, false, true));
    try t.expect(!defaultEnableMtp(true, true, false, false, false));
    try t.expect(!defaultEnableMtpForStreaming(true, true, false, false, true, true));
    try t.expect(defaultEnableMtpForStreaming(true, true, true, false, true, true));
    try t.expect(defaultEnableMtpForStreaming(true, true, false, false, true, false));
    try t.expect(model_mod.isServedArch("qwen4_exp") and model_mod.isServedArch("mimo_v2"));
}

test "admitMtpForCtx: the --max-mtp-ctx ceiling outranks the request's own flag" {
    const saved = generate_mod.max_mtp_ctx;
    defer generate_mod.max_mtp_ctx = saved;

    generate_mod.max_mtp_ctx = 0;
    try std.testing.expect(admitMtpForCtx(true, 1_000_000));
    try std.testing.expect(!admitMtpForCtx(false, 1));

    generate_mod.max_mtp_ctx = 4096;
    try std.testing.expect(admitMtpForCtx(true, 4096));
    try std.testing.expect(!admitMtpForCtx(true, 4097));

    try std.testing.expect(!admitMtpForCtx(false, 1));
}

test "the concurrency verdict: a resident GLM and qwen4 batch, an exclusive model queues, another MoE interleaves" {
    try test_note.needArchs(&.{ "qwen4", "glm5" });
    const glm = try model_parse.parseConfigFromJson(std.testing.allocator, @embedFile("fixtures/glm5_config.json"));
    const qwen4 = model_mod.ModelConfig{ .model_type = "qwen4_exp", .full_attention_interval = 4, .num_experts = 8, .num_experts_per_tok = 2 };
    const moe = model_mod.ModelConfig{ .model_type = "qwen3_moe", .num_experts = 8, .num_experts_per_tok = 2 };
    try std.testing.expectEqual(sched_policy.BatchVerdict.ok, batchVerdictOf(&glm, false));
    try std.testing.expectEqual(sched_policy.BatchVerdict.arch, batchVerdictOf(&moe, false));
    try std.testing.expectEqual(sched_policy.BatchVerdict.exclusive, batchVerdictOf(&glm, true));
    try std.testing.expectEqual(sched_policy.BatchVerdict.ok, batchVerdictOf(&qwen4, false));
    try std.testing.expectEqual(sched_policy.BatchVerdict.arch, batchVerdictOf(null, false));
    try std.testing.expectEqualStrings("batched decode off; concurrent requests interleave serially", concurrencyClause(.arch));
    try std.testing.expectEqualStrings("batched decode off; concurrent requests queue, one at a time", concurrencyClause(.exclusive));
    try std.testing.expectEqualStrings("batched decode on", concurrencyClause(.ok));
}

test "a request a non-Sushi bill refuses for its max_tokens names the max_tokens that fits, and that one is admitted" {
    try test_note.needArchs(&.{"qwen4"});
    const t = std.testing;
    const a = t.allocator;
    const saved_ctx = server_state.server_config.max_context_size;
    defer server_state.server_config.max_context_size = saved_ctx;
    const saved_mtp = server_state.configured_mtp;
    defer server_state.configured_mtp = saved_mtp;
    server_state.server_config.max_context_size = 1_048_576;
    server_state.configured_mtp = null;
    var cfg = fixtures.qwen4RequestTestConfig();
    cfg.num_key_value_heads = 256;
    try t.expect(!model_weights.usesSushiQuantMemoryBill(&cfg));
    var prompt: [64]u32 = undefined;
    for (&prompt, 0..) |*p, i| p.* = @intCast(i + 10);
    var sv: [2]std.posix.fd_t = undefined;
    try t.expect(std.c.socketpair(1, 1, 0, &sv) == 0);
    defer _ = std.c.close(sv[1]);
    var conn: http_conn.Conn = undefined;
    http_conn.Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, t.io);
    const admitted = try checkAttentionMemory(a, &conn, &prompt, 1_000_000, &cfg, null, false, null, false, false, null);
    _ = std.c.close(sv[0]);
    var buf: [8192]u8 = undefined;
    const raw = http_conn.readAllFromPair(sv[1], &buf);
    const body = raw[(std.mem.indexOf(u8, raw, "\r\n\r\n") orelse 0)..];
    errdefer std.debug.print("the refusal (admitted {}): {s}\n", .{ admitted, body });
    try t.expect(!admitted);
    const key = "max_tokens ";
    const at = std.mem.indexOf(u8, body, " fits: lower max_tokens to ") orelse return error.TestUnexpectedResult;
    const start = std.mem.lastIndexOf(u8, body[0..at], key).? + key.len;
    const fits = try std.fmt.parseInt(u32, body[start..at], 10);
    try t.expect(fits > 0);
    const bill = bills.prefillAdmissionBill(&cfg, null, prompt.len, fits, null, false, &prompt, .{});
    try t.expect(bill.needed <= bill.available);
}

test "a request whose max_tokens alone does not fit is refused on the connection thread in the inference thread's words, with the max_tokens that fits" {
    try test_note.needArchs(&.{"qwen4"});
    const t = std.testing;
    const a = t.allocator;
    const saved_ctx = server_state.server_config.max_context_size;
    defer server_state.server_config.max_context_size = saved_ctx;
    const saved_mtp = server_state.configured_mtp;
    defer server_state.configured_mtp = saved_mtp;
    server_state.server_config.max_context_size = 1_048_576;
    server_state.configured_mtp = null;
    var cfg = fixtures.qwen4RequestTestConfig();
    cfg.expert_layout = .exl3_k4;
    cfg.cooler.for_test = true;
    cfg.num_key_value_heads = 256;
    var prompt: [64]u32 = undefined;
    for (&prompt, 0..) |*p, i| p.* = @intCast(i + 10);
    const asked: u32 = 1_000_000;
    var sv: [2]std.posix.fd_t = undefined;
    try t.expect(std.c.socketpair(1, 1, 0, &sv) == 0);
    defer _ = std.c.close(sv[1]);
    var conn: http_conn.Conn = undefined;
    http_conn.Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, t.io);
    const admitted = try checkAttentionMemory(a, &conn, &prompt, asked, &cfg, null, false, null, false, false, null);
    _ = std.c.close(sv[0]);
    var buf: [8192]u8 = undefined;
    const raw = http_conn.readAllFromPair(sv[1], &buf);
    const body = raw[(std.mem.indexOf(u8, raw, "\r\n\r\n") orelse 0)..];
    errdefer std.debug.print("the connection thread's refusal (admitted {}): {s}\n", .{ admitted, body });
    try t.expect(!admitted);
    try t.expect(std.mem.indexOf(u8, body, " does not fit in GPU memory: the request needs ") != null);
    try t.expect(std.mem.indexOf(u8, body, " fits (asked 1000000); maximum context: ") != null);
}

test "admission: a prompt that fits once the running requests finish waits in the queue, and one that would not fit even then is refused in today's words" {
    try test_note.needArchs(&.{"qwen4"});
    const t = std.testing;
    const a = t.allocator;
    const saved_ctx = server_state.server_config.max_context_size;
    defer server_state.server_config.max_context_size = saved_ctx;
    server_state.server_config.max_context_size = 1_048_576;
    var cfg = fixtures.qwen4RequestTestConfig();
    cfg.expert_layout = .exl3_k4;
    cfg.cooler.for_test = true;
    cfg.num_key_value_heads = 256;
    var prompt: [64]u32 = undefined;
    for (&prompt, 0..) |*p, i| p.* = @intCast(i + 10);

    const reg = try ModelRegistry.init(a, t.io, null, 1, 0, null);
    defer reg.deinit();
    var sch = scheduler_mod.submitTestScheduler(a, 8);
    sch.registry = reg;
    sch.mtp = null;
    sch.digest_mu = .init;
    const prev_sch = server_state.global_scheduler;
    defer server_state.global_scheduler = prev_sch;
    server_state.global_scheduler = &sch;

    const gib: u64 = 1 << 30;
    const Need = struct {
        cfg: *const model_mod.ModelConfig,
        prompt: []const u32,
        pub fn at(n: @This(), m: u32) u64 {
            return bills.prefillAdmissionBill(n.cfg, null, n.prompt.len, m, null, false, n.prompt, .{}).needed;
        }
    };
    const free = bills.prefillAdmissionBill(&cfg, null, prompt.len, 0, null, false, &prompt, .{}).available;
    const asked = bills.fittingMaxTokensBy(1_000_000, free + 8 * gib, Need{ .cfg = &cfg, .prompt = &prompt }) + 1;
    const bill = bills.prefillAdmissionBill(&cfg, null, prompt.len, asked, null, false, &prompt, .{});
    if (bill.needed < bill.available + 6 * gib) return error.ReplyNotPastFreeMemory;
    const gap = bill.needed - bill.available;
    const Case = struct { held: u64, admitted: bool };
    for ([_]Case{ .{ .held = gap + 4 * gib, .admitted = true }, .{ .held = gap - 4 * gib, .admitted = false } }) |c| {
        sch.live_hold = .{ .requests = 1, .bytes = c.held };
        var sv: [2]std.posix.fd_t = undefined;
        try t.expect(std.c.socketpair(1, 1, 0, &sv) == 0);
        defer _ = std.c.close(sv[1]);
        var conn: http_conn.Conn = undefined;
        http_conn.Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, t.io);
        const admitted = try checkAttentionMemory(a, &conn, &prompt, asked, &cfg, null, false, null, false, false, null);
        _ = std.c.close(sv[0]);
        var buf: [8192]u8 = undefined;
        const raw = http_conn.readAllFromPair(sv[1], &buf);
        errdefer std.debug.print("held {d} MB past a {d} MB gap: admitted {}, answered {s}\n", .{ c.held >> 20, gap >> 20, admitted, raw });
        try t.expectEqual(c.admitted, admitted);
        if (c.admitted) {
            try t.expectEqual(@as(usize, 0), raw.len);
        } else {
            try t.expect(std.mem.indexOf(u8, raw, " does not fit in GPU memory: the request needs ") != null);
        }
    }
}

test "a request naming another kv_quant than a load on the ledger serves is refused in one text that names the width the load serves, whichever width the arch's cache stores" {
    try test_note.needArchs(&.{"hy4flash"});
    const t = std.testing;
    const Case = struct { own: trunk.KVQuantConfig, asked: trunk.KVQuantConfig, serves: []const u8, cache_says: bool };
    const cases = [_]Case{
        .{ .own = trunk.KVQuantConfig.affine(8), .asked = trunk.KVQuantConfig.dense, .serves = "serves only kv_quant 8", .cache_says = false },
        .{ .own = trunk.KVQuantConfig.affine(8), .asked = trunk.KVQuantConfig.affine(4), .serves = "serves only kv_quant 8", .cache_says = true },
        .{ .own = trunk.KVQuantConfig.affine(8), .asked = trunk.KVQuantConfig.affine(6), .serves = "serves only kv_quant 8", .cache_says = true },
        .{ .own = trunk.KVQuantConfig.dense, .asked = trunk.KVQuantConfig.affine(8), .serves = "serves only kv_quant off", .cache_says = false },
        .{ .own = trunk.KVQuantConfig.dense, .asked = trunk.KVQuantConfig.affine(4), .serves = "serves only kv_quant off", .cache_says = true },
    };
    for (cases) |c| {
        var l: @import("billing/ledger.zig").Ledger = .{};
        var cfg = model_mod.ModelConfig{ .model_type = "hy_v4_flash", .overrides = .{ .kv_quant = c.own } };
        cfg.static_ledger = &l;
        var sv: [2]std.posix.fd_t = undefined;
        try t.expect(std.c.socketpair(1, 1, 0, &sv) == 0);
        defer _ = std.c.close(sv[1]);
        var conn: http_conn.Conn = undefined;
        http_conn.Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, t.io);
        const admitted = try checkAttentionMemory(t.allocator, &conn, &.{ 1, 2, 3 }, 8, &cfg, null, false, c.asked, false, false, null);
        _ = std.c.close(sv[0]);
        var buf: [4096]u8 = undefined;
        const raw = http_conn.readAllFromPair(sv[1], &buf);
        errdefer std.debug.print("own {s} asked {s} (admitted {}): {s}\n", .{ c.own.wireName(), c.asked.wireName(), admitted, raw });
        try t.expect(!admitted);
        try t.expect(std.mem.startsWith(u8, raw, "HTTP/1.1 400"));
        try t.expect(std.mem.indexOf(u8, raw, c.serves) != null);
        try t.expectEqual(c.cache_says, std.mem.indexOf(u8, raw, "latent cache supports kv_quant 8 or off") != null);
    }
}

test "a kv_quant the arch refuses ends a Responses WebSocket turn in its error frame" {
    if (!fixtures.archBuilt("glm5")) return error.SkipZigTest;
    const a = std.testing.allocator;
    const Frames = struct {
        out: std.ArrayList(u8) = .empty,
        fn record(impl: *anyopaque, data: []const u8) anyerror!void {
            const self: *@This() = @ptrCast(@alignCast(impl));
            try self.out.appendSlice(std.testing.allocator, data);
        }
    };
    var frames = Frames{};
    defer frames.out.deinit(a);
    var bridge: http_conn.WsBridge = .{ .impl = &frames, .sendTextFn = &Frames.record };
    var conn: http_conn.Conn = undefined;
    conn.ws_mode = &bridge;
    const cfg = try fixtures.glmAssistantFixture();
    try std.testing.expect(!try checkAttentionMemory(a, &conn, &.{ 1, 2, 3 }, 8, &cfg, null, false, trunk.KVQuantConfig.affine(4), false, false, null));
    try std.testing.expect(std.mem.startsWith(u8, frames.out.items, "{\"type\":\"error\",\"status\":400,"));
}

test "off-ledger checkAttentionMemory refuses oversized deferred_media with HTTP 400 before streaming begins" {
    const t = std.testing;
    const a = t.allocator;
    const GiB: u64 = 1 << 30;
    const gpu_mem = @import("gpu_mem.zig");
    const bills_machine = @import("billing/machine.zig");
    const status = @import("status.zig");
    const chat_mod = @import("chat.zig");

    const saved_active = gpu_mem.active_bytes_override;
    const saved_cache = gpu_mem.cache_bytes_override;
    const saved_ceil = bills_machine.static_ceiling_override.*;
    const saved_wired = bills_machine.wired_limit_mb_override.*;
    const saved_avail = status.available_mem_override;
    defer {
        gpu_mem.active_bytes_override = saved_active;
        gpu_mem.cache_bytes_override = saved_cache;
        bills_machine.static_ceiling_override.* = saved_ceil;
        bills_machine.wired_limit_mb_override.* = saved_wired;
        status.available_mem_override = saved_avail;
    }

    var cfg = model_mod.ModelConfig{
        .model_type = "qwen4_exp",
        .num_hidden_layers = 4,
        .hidden_size = 2048,
        .intermediate_size = 4096,
        .intermediate_size_declared = true,
        .num_attention_heads = 16,
        .num_key_value_heads = 4,
        .head_dim = 128,
        .max_position_embeddings = 32768,
        .has_vision = true,
        .qwen_vision = true,
        .qv_heads = 16,
        .qv_head_dim = 72,
        .qv_hidden = 1152,
        .qv_intermediate = 4304,
        .qv_out_hidden = 2048,
        .qv_patch = 16,
        .qv_temporal_patch = 2,
        .qv_merge = 2,
    };
    try t.expect(cfg.static_ledger == null);

    gpu_mem.active_bytes_override = 10 * GiB;
    gpu_mem.cache_bytes_override = 0;
    bills_machine.static_ceiling_override.* = 12 * GiB;
    bills_machine.wired_limit_mb_override.* = 0;
    status.available_mem_override = 2 * GiB;

    const img = [_]chat_mod.ImageData{.{ .pixels = &.{}, .width = 1536, .height = 1536, .grid_h = 96, .grid_w = 96, .undecoded = true }};
    const blocks = [_]vision_queue.MediaBlock{.{ .kind = .image, .rows = 2304 }};
    const deferred = vision_queue.DeferredMedia{
        .allocator = a,
        .images = &img,
        .videos = &.{},
        .blocks = &blocks,
    };

    var prompt: [256]u32 = @splat(1);
    for ([_]bool{ false, true }) |is_anthropic| {
        var wire: http_conn.TestWire = undefined;
        try wire.init();
        defer wire.deinit();
        const admitted = try checkAttentionMemory(a, &wire.conn, &prompt, 64, &cfg, null, is_anthropic, null, false, false, &deferred);
        try t.expect(!admitted);
        var buf: [4096]u8 = undefined;
        const raw = wire.read(&buf);
        try t.expect(std.mem.startsWith(u8, raw, "HTTP/1.1 400 "));
        try t.expect(std.mem.indexOf(u8, raw, "GPU memory to encode") != null);
    }

    // Raising headroom past visionEncodeBill lets the request admit cleanly.
    bills_machine.static_ceiling_override.* = 32 * GiB;
    status.available_mem_override = 22 * GiB;
    var wire_ok: http_conn.TestWire = undefined;
    try wire_ok.init();
    defer wire_ok.deinit();
    try t.expect(try checkAttentionMemory(a, &wire_ok.conn, &prompt, 64, &cfg, null, false, null, false, false, &deferred));
}

test "currentGpuMemoryCeiling and off-ledger checkAttentionMemory treat unread available_mem == 0 as unknown working_set" {
    const t = std.testing;
    const a = t.allocator;
    const GiB: u64 = 1 << 30;
    const gpu_mem = @import("gpu_mem.zig");
    const bills_machine = @import("billing/machine.zig");
    const status = @import("status.zig");

    const saved_active = gpu_mem.active_bytes_override;
    const saved_cache = gpu_mem.cache_bytes_override;
    const saved_ceil = bills_machine.static_ceiling_override.*;
    const saved_wired = bills_machine.wired_limit_mb_override.*;
    const saved_avail = status.available_mem_override;
    defer {
        gpu_mem.active_bytes_override = saved_active;
        gpu_mem.cache_bytes_override = saved_cache;
        bills_machine.static_ceiling_override.* = saved_ceil;
        bills_machine.wired_limit_mb_override.* = saved_wired;
        status.available_mem_override = saved_avail;
    }

    var cfg = model_mod.ModelConfig{
        .model_type = "not_a_served_arch",
        .num_hidden_layers = 4,
        .hidden_size = 2048,
        .intermediate_size = 4096,
        .intermediate_size_declared = true,
        .num_attention_heads = 16,
        .num_key_value_heads = 4,
        .head_dim = 128,
        .max_position_embeddings = 32768,
    };

    gpu_mem.active_bytes_override = 16 * GiB;
    gpu_mem.cache_bytes_override = 0;
    bills_machine.static_ceiling_override.* = 96 * GiB;
    bills_machine.wired_limit_mb_override.* = 0;
    status.available_mem_override = 0;

    try t.expectEqual(@as(u64, 96 * GiB), bills_machine.currentGpuMemoryCeiling(16 * GiB));
    var wire: http_conn.TestWire = undefined;
    try wire.init();
    defer wire.deinit();
    const prompt = [_]u32{ 1, 2, 3, 4 };
    try t.expect(try checkAttentionMemory(a, &wire.conn, &prompt, 16, &cfg, null, false, null, false, false, null));
}

test "respellPrompt trims max_tokens to preserve HTTP-admitted reach below effective_ctx" {
    const t = std.testing;
    const a = t.allocator;
    const GiB: u64 = 1 << 30;
    const tokenizer_mod = @import("text/tokenizer.zig");
    const prefix_cache = @import("prefix_cache.zig");

    var byte_map: [256]u21 = undefined;
    for (0..256) |b| byte_map[b] = @intCast(b);
    var tok: tokenizer_mod.Tokenizer = undefined;
    tok = .{
        .vocab = std.StringHashMap(u32).init(a),
        .id_to_token = std.AutoHashMap(u32, []const u8).init(a),
        .merge_ranks = @TypeOf(tok.merge_ranks).init(a),
        .allocator = a,
        .special_tokens = std.StringHashMap(u32).init(a),
        .byte_to_unicode = byte_map,
        .unicode_to_byte = std.AutoHashMap(u21, u8).init(a),
        .bos_id = null,
        .eos_id = null,
        .parsed_json = null,
        .borrowed_strings = true,
    };
    defer tok.deinit();
    for (0..256) |b| try tok.unicode_to_byte.put(@intCast(b), @intCast(b));

    try tok.id_to_token.put(1, "a");
    try tok.id_to_token.put(2, "b");
    try tok.id_to_token.put(3, "ab");
    try tok.id_to_token.put(4, "c");
    try tok.id_to_token.put(99, "<|im_end|>");
    try tok.special_tokens.put("<|im_end|>", 99);

    var cfg = model_mod.ModelConfig{ .model_type = "mimo_v2", .max_position_embeddings = 4096, .pinned_context = 4096 };
    var hc = prefix_cache.HotPrefixCache.initWithMem(a, 4, 1 * GiB);
    try hc.entries.append(a, .{
        .id = 1,
        .tokens = try a.dupe(u32, &.{ 1, 2, 1, 2, 1, 2, 99 }),
        .has_tools = false,
        .snapshot = .{ .entries = &.{}, .step = 7, .allocator = a, .config = .dense },
        .last_used = 1,
        .quant_config = .dense,
        .kv_bytes = 1024,
        .checkout = null,
    });
    var lm: LoadedModel = undefined;
    lm.id = "mimo-respell";
    lm.config = &cfg;
    lm.handle = null;
    lm.tokenizer = &tok;
    lm.prefix_cache = hc;
    defer {
        if (lm.prefix_cache) |*p| p.deinit();
        lm.prefix_cache = null;
    }

    // 1. Prompt grows 5 -> 8 tokens with max_tokens=10 (admitted reach 15): max_tokens trims 10 -> 7 so reach stays 15.
    const slot = try scheduler_mod.Slot.init(a, t.io, &cfg, .{
        .prompt_ids = &.{ 3, 3, 3, 99, 4 },
        .sampling = .{},
        .eos_token_ids = &.{},
        .max_tokens = 10,
        .model = &lm,
    }, .dense);
    defer slot.deinit();
    const admitted_reach = slot.full_prompt.len + slot.max_tokens;
    scheduler_mod.respellPrompt(slot);
    try t.expectEqual(@as(usize, 8), slot.full_prompt.len);
    try t.expectEqual(@as(u32, 7), slot.max_tokens);
    try t.expectEqual(admitted_reach, slot.full_prompt.len + slot.max_tokens);

    // 2. When prompt growth (+3) would consume all of max_tokens (3), respell is abandoned so at least 1 token remains.
    const tight = try scheduler_mod.Slot.init(a, t.io, &cfg, .{
        .prompt_ids = &.{ 3, 3, 3, 99, 4 },
        .sampling = .{},
        .eos_token_ids = &.{},
        .max_tokens = 3,
        .model = &lm,
    }, .dense);
    defer tight.deinit();
    scheduler_mod.respellPrompt(tight);
    try t.expectEqual(@as(usize, 5), tight.full_prompt.len);
    try t.expectEqual(@as(u32, 3), tight.max_tokens);
}
