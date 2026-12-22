//! Cross-unit C-ABI client for the `billing_*` and `static_bill_*` entrypoints of
//! `model_load_billing.o` (`sushi_mlb_*`). Kept free of `scheduler/state.zig` so
//! `billing/root.zig` and `billing/static_bill.zig` never form a cross-domain cycle
//! with the scheduler domain.
const std = @import("std");
const unit_call = @import("../unit_call.zig");
const model_mod = @import("../model.zig");
const model_registry_mod = @import("../model_registry.zig");
const kv_quant_config = @import("../kv_quant_config.zig");
const billing_ledger = @import("ledger.zig");
const billing_types = @import("types.zig");
const media_types = @import("../media_types.zig");
const settings_resolve = @import("../settings_resolve.zig");

const ModelConfig = model_mod.ModelConfig;
const LoadedModel = model_registry_mod.LoadedModel;

pub const WarmPlan = struct {
    top: u32,
    kv: kv_quant_config.KVQuantConfig,
    chunk: u32,
    headroom: u64,
    floor_peak: u64,
    floor_chunk: u32,
    ceiling_declared: ?u64,
    ceiling_unplanned: u64,
    ceiling_margin: u64,
    ceiling_gpu_floor: u64,
    ceiling_limit: ?u64,
    longest: usize,
    warm_reply_tokens: u32,
};

pub const Sigs = struct {
    pub const billing_pinAutoContext = fn (*ModelConfig) u32;
    pub const billing_prefillAdmissionBill = fn (*const ModelConfig, ?*LoadedModel, usize, u32, ?kv_quant_config.KVQuantConfig, bool, ?[]const u32, billing_ledger.WarmPrefix) billing_types.AdmissionBill;
    pub const billing_requestContextRefusal = fn (*const ModelConfig, usize, u32, kv_quant_config.KVQuantConfig, billing_types.AdmissionBill, billing_ledger.WarmPrefix) ?model_registry_mod.MemoryContextRefusal;
    pub const billing_memoryContextRefusalMessage = fn (std.mem.Allocator, model_registry_mod.MemoryContextRefusal) anyerror![]u8;
    pub const billing_memoryRefusalMessage = fn (std.mem.Allocator, usize, u32, u32, billing_types.AdmissionBill, bool) anyerror![]u8;
    pub const billing_logAdmissionDecision = fn (billing_types.AdmissionBill) void;
    pub const billing_preflightAvailableNow = fn () ?u64;
    pub const billing_transferHeadroomLiveNow = fn (*const ModelConfig) u64;
    pub const billing_transferBytesAdd = fn (u64) void;
    pub const billing_transferBytesSub = fn (u64) void;
    pub const billing_priceAblation = fn (bool) bool;
    pub const billing_setPricingAblation = fn (bool) void;
    pub const billing_getEffectiveContextLength = fn (*const ModelConfig) u32;
    pub const billing_admissionCommitBytes = fn (*const ModelConfig, usize, u32, u64, u32, billing_ledger.WarmPrefix) u64;
    pub const billing_walkStrideBase = fn (*const ModelConfig, usize, bool) usize;
    pub const billing_chunkBoundsOf = fn (*const ModelConfig) settings_resolve.ChunkBounds;
    pub const billing_speculativeRowsPastEnd = fn (*const ModelConfig, billing_ledger.WarmPrefix) u64;
    pub const billing_gateEstimateBytes = fn (?u64, u32, u32) u64;
    pub const billing_launchCheckpointStride = fn (*const ModelConfig) u32;
    pub const billing_warmRequestBill = fn (*const ModelConfig, u64, u64, bool) u64;
    pub const billing_warmPlan = fn (*const ModelConfig) WarmPlan;

    pub const static_bill_kvRefusal = fn ([]u8, *const ModelConfig, kv_quant_config.KVQuantConfig) anyerror!?[]const u8;
    pub const static_bill_check = fn (*const ModelConfig, usize, u32, ?*const media_types.DeferredMedia) billing_types.StaticCheck;
    pub const static_bill_offLedgerMediaFault = fn (*const ModelConfig, *const media_types.DeferredMedia) ?media_types.MediaFault;
    pub const static_bill_sealContext = fn (*const ModelConfig, u64, billing_ledger.RequestTerms) billing_types.SealContext;
    pub const static_bill_sealFloorBytes = fn (*const ModelConfig, u64, u64, billing_ledger.RequestTerms, u32) u64;
    pub const static_bill_syncParked = fn (*LoadedModel) void;
    pub const static_bill_propsJson = fn (std.mem.Allocator, *const ModelConfig) anyerror!?[]u8;
};

inline fn call(comptime name: []const u8, args: std.meta.ArgsTuple(@field(Sigs, name))) @typeInfo(@field(Sigs, name)).@"fn".return_type.? {
    return unit_call.callTyped("sushi_mlb_" ++ name, @field(Sigs, name), args);
}

pub fn billingPinAutoContext(config: *ModelConfig) u32 {
    return call("billing_pinAutoContext", .{config});
}
pub fn billingPrefillAdmissionBill(config: *const ModelConfig, model: ?*LoadedModel, prompt_len: usize, max_tokens: u32, kv_override: ?kv_quant_config.KVQuantConfig, unchunked_prefill: bool, prompt_tokens: ?[]const u32, warm: billing_ledger.WarmPrefix) billing_types.AdmissionBill {
    return call("billing_prefillAdmissionBill", .{ config, model, prompt_len, max_tokens, kv_override, unchunked_prefill, prompt_tokens, warm });
}
pub fn billingRequestContextRefusal(config: *const ModelConfig, prompt_len: usize, max_tokens: u32, kv: kv_quant_config.KVQuantConfig, bill: billing_types.AdmissionBill, warm: billing_ledger.WarmPrefix) ?model_registry_mod.MemoryContextRefusal {
    return call("billing_requestContextRefusal", .{ config, prompt_len, max_tokens, kv, bill, warm });
}
pub fn billingMemoryContextRefusalMessage(allocator: std.mem.Allocator, refusal: model_registry_mod.MemoryContextRefusal) anyerror![]u8 {
    return call("billing_memoryContextRefusalMessage", .{ allocator, refusal });
}
pub fn billingMemoryRefusalMessage(allocator: std.mem.Allocator, prompt_len: usize, max_tokens: u32, fitting_max_tokens: u32, bill: billing_types.AdmissionBill, carries_cache: bool) anyerror![]u8 {
    return call("billing_memoryRefusalMessage", .{ allocator, prompt_len, max_tokens, fitting_max_tokens, bill, carries_cache });
}
pub fn billingLogAdmissionDecision(bill: billing_types.AdmissionBill) void {
    return call("billing_logAdmissionDecision", .{bill});
}
pub fn billingPreflightAvailableNow() ?u64 {
    return call("billing_preflightAvailableNow", .{});
}
pub fn billingTransferHeadroomLiveNow(config: *const ModelConfig) u64 {
    return call("billing_transferHeadroomLiveNow", .{config});
}
pub fn billingTransferBytesAdd(bytes: u64) void {
    return call("billing_transferBytesAdd", .{bytes});
}
pub fn billingTransferBytesSub(bytes: u64) void {
    return call("billing_transferBytesSub", .{bytes});
}
pub fn billingPriceAblation(ablated: bool) bool {
    return call("billing_priceAblation", .{ablated});
}
pub fn billingSetPricingAblation(prev: bool) void {
    return call("billing_setPricingAblation", .{prev});
}
pub fn billingGetEffectiveContextLength(config: *const ModelConfig) u32 {
    return call("billing_getEffectiveContextLength", .{config});
}
pub fn billingAdmissionCommitBytes(config: *const ModelConfig, prompt_len: usize, max_tokens: u32, kv_bits: u64, width: u32, warm: billing_ledger.WarmPrefix) u64 {
    return call("billing_admissionCommitBytes", .{ config, prompt_len, max_tokens, kv_bits, width, warm });
}
pub fn billingWalkStrideBase(config: *const ModelConfig, chunk: usize, widens: bool) usize {
    return call("billing_walkStrideBase", .{ config, chunk, widens });
}
pub fn billingChunkBoundsOf(config: *const ModelConfig) settings_resolve.ChunkBounds {
    return call("billing_chunkBoundsOf", .{config});
}
pub fn billingSpeculativeRowsPastEnd(config: *const ModelConfig, warm: billing_ledger.WarmPrefix) u64 {
    return call("billing_speculativeRowsPastEnd", .{ config, warm });
}
pub fn billingGateEstimateBytes(bytes_on_disk: ?u64, num_hidden_layers: u32, hidden_size: u32) u64 {
    return call("billing_gateEstimateBytes", .{ bytes_on_disk, num_hidden_layers, hidden_size });
}
pub fn billingLaunchCheckpointStride(config: *const ModelConfig) u32 {
    return call("billing_launchCheckpointStride", .{config});
}
pub fn billingWarmRequestBill(config: *const ModelConfig, kv_bits: u64, chunk: u64, mtp_on: bool) u64 {
    return call("billing_warmRequestBill", .{ config, kv_bits, chunk, mtp_on });
}
pub fn billingWarmPlan(config: *const ModelConfig) WarmPlan {
    return call("billing_warmPlan", .{config});
}

pub fn staticBillKvRefusal(buf: []u8, config: *const ModelConfig, kv: kv_quant_config.KVQuantConfig) anyerror!?[]const u8 {
    return call("static_bill_kvRefusal", .{ buf, config, kv });
}
pub fn staticBillCheck(config: *const ModelConfig, prompt_len: usize, max_tokens: u32, media: ?*const media_types.DeferredMedia) billing_types.StaticCheck {
    return call("static_bill_check", .{ config, prompt_len, max_tokens, media });
}
pub fn staticBillOffLedgerMediaFault(config: *const ModelConfig, media: *const media_types.DeferredMedia) ?media_types.MediaFault {
    return call("static_bill_offLedgerMediaFault", .{ config, media });
}
pub fn staticBillSealContext(config: *const ModelConfig, room: u64, terms: billing_ledger.RequestTerms) billing_types.SealContext {
    return call("static_bill_sealContext", .{ config, room, terms });
}
pub fn staticBillSealFloorBytes(config: *const ModelConfig, budget: u64, model_bill_bytes: u64, terms: billing_ledger.RequestTerms, served_ctx: u32) u64 {
    return call("static_bill_sealFloorBytes", .{ config, budget, model_bill_bytes, terms, served_ctx });
}
pub fn staticBillSyncParked(entry: *LoadedModel) void {
    return call("static_bill_syncParked", .{entry});
}
pub fn staticBillPropsJson(allocator: std.mem.Allocator, config: *const ModelConfig) anyerror!?[]u8 {
    return call("static_bill_propsJson", .{ allocator, config });
}
