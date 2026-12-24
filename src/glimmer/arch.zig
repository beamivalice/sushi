//! Muse-Glimmer-1.5 (`muse_glimmer` / `muse_glimmer_text`) Cooler architecture face.
//! Supports BF16 and Meta QAD INT4 (`fractional_q4_gs256`) weights through `src/dense_linear.zig`
//! and hybrid 39 SWA-2048 BF16 / 13 Global NoPE `sym_i8_gs16` (or BF16 / `kv4`) KV cache.
const std = @import("std");
const api = @import("../tensor/api.zig");
const trunk = @import("../trunk.zig");
const host = @import("../arch/host.zig");
const ac = @import("../arch/config.zig");
const traits = @import("../arch/traits.zig");
const chat_types = @import("../chat_types.zig");
const model_weights = @import("../model_weights.zig");

const fwd_call = @import("glimmer_forward_call.zig");
const native = @import("glimmer_state.zig");
const plan = @import("glimmer_plan.zig");

pub const glimmer_config = @import("glimmer_config.zig");
pub const Config = @import("../model.zig").ModelConfig;
pub const OwnConfig = glimmer_config.Config;
pub const Model = *trunk.Trunk;
pub const State = native.State;
pub const Ctx = native.Ctx;
pub const flags = @import("glimmer_flags.zig");
pub const sched = @import("glimmer_sched.zig");
pub const prefix = @import("glimmer_prefix.zig");
pub const bill = @import("glimmer_bill.zig");
pub const load = fwd_call.load;
pub const kld = @import("glimmer_kld_capture.zig");
pub const cooler_contract = @import("glimmer_contract.zig");

pub const model_types = @import("../arch/meta.zig").archs.glimmer.model_types;
pub const config_types = model_types;
pub const discovery_types = model_types;
pub const sampling_defaults = glimmer_config.sampling_defaults;
pub const samplingDefaults = glimmer_config.samplingDefaults;

pub const packs = struct {
    pub const product = "Muse-Glimmer-1.5";
    pub const aliases = [_]ac.Alias{
        .{ .name = "glimmer-1.5", .tag = "4bpw", .repo = "meta-models/Muse-Glimmer-1.5-30B-INT4", .is_default = true, .tier_gb = 24, .recommend_gb = 32, .streams_experts = false },
        .{ .name = "glimmer-1.5", .tag = "16bpw", .repo = "meta-models/Muse-Glimmer-1.5-30B", .is_default = false, .tier_gb = 64, .recommend_gb = 96, .streams_experts = false },
    };
};

pub const pack_layout: ac.PackLayout = .{ .prefix = "model.language_model" };

pub const config_facts: ac.Facts = .{
    .reads_own_source = true,
    .renders_own_chat_template = true,
    .thinks_by_default = true,
    .serves_video = false,
    .state_beside_kv = true,
    .streams_experts = false,
    .resident_bf16 = true,
};

// Wave 2B (`glimmer_media.zig` + `glimmer_vision.zig`) replaces this minimal stub on merge.
pub const media = struct {
    pub const mode = @import("../arch/meta.zig").Mode.glimmer;

    pub const Tower = struct {
        pub fn deinit(_: *Tower) void {}
        pub fn forward(_: *Tower, _: api.Arr, _: u32, _: u32) !api.Arr {
            return error.GlimmerVisionUnavailable;
        }
    };

    pub fn claims(_: *const Config) bool {
        return false;
    }

    pub fn preproc(_: *const Config) chat_types.VisionPreproc {
        return .{};
    }

    pub fn initTower(_: std.mem.Allocator, _: Config, _: *model_weights.Weights) !Tower {
        return error.GlimmerVisionUnavailable;
    }

    pub fn scratchBytes(_: *const Config, _: u64) u64 {
        return 0;
    }
};

pub fn serveDefaults(comptime D: type) D {
    return OwnConfig.serveDefaults(D);
}

pub fn expertStream(_: *const Config) ac.ExpertStreamTraits {
    return .{ .resident_only = true };
}

pub const memory_bill = struct {
    pub const catalogResidentSplit = load.catalogResidentSplit;
};

pub fn kvBytesPerToken(config: *const Config) ?u64 {
    const c = OwnConfig.ofPtr(config) orelse return null;
    const kv_mode = @import("glimmer_types.zig").GlobalKvMode.ofModelConfig(config) orelse .sym_i8_gs16;
    return bill.kvBytesPerToken(c, kv_mode.toKvBits());
}

pub fn cacheLayoutNamespace(config: *const Config) ?[]const u8 {
    return switch (@import("glimmer_types.zig").GlobalKvMode.ofModelConfig(config) orelse .sym_i8_gs16) {
        .bf16 => "glimmer-v1-swa-bf16-global-bf16",
        .sym_i8_gs16 => "glimmer-v1-swa-bf16-global-i8gs16",
        .kv4_affine => "glimmer-v1-swa-bf16-global-kv4gs64",
    };
}

pub fn parseConfig(config: *Config, root: std.json.ObjectMap, obj: std.json.ObjectMap) !void {
    const c = try OwnConfig.parseJsonObject(root, obj);
    c.applyToModelConfig(config);
}

pub fn init(_: std.Io, a: std.mem.Allocator, config: Config, weights: *trunk.Weights, _: api.Stream) !trunk.Trunk {
    const s = api.stream();
    var shell = try host.initHost(a, config, s);
    errdefer host.deinitHost(&shell);
    const m = try fwd_call.modelInit(a, &config, weights, s);
    errdefer fwd_call.modelDeinit(m);
    native.of(&shell).* = .{ .model = m, .weights = fwd_call.modelStorage(m) };
    host.finishCoolerBoot(&config);
    return shell;
}

pub fn deinit(xfm: Model) void {
    native.of(xfm).deinit(xfm.allocator);
    host.deinitHost(xfm);
}

pub fn resetCache(xfm: Model) !void {
    const m = try fwd_call.of(xfm);
    fwd_call.modelOwn(m).reset();
    try host.resetHost(xfm);
}

pub fn warmup(xfm: Model) !void {
    try host.warmupHost(xfm);
}

pub const forward = fwd_call.forwardTrunk;

pub fn lmHeadForDraft(xfm: Model, x: api.Arr) !api.Arr {
    return fwd_call.modelLmHead(try fwd_call.of(xfm), x, false);
}

pub fn ownsModuleDecodeState(_: Model) bool {
    return false;
}

fn sessionBytes(config: *const Config, kv_bits: u64) ?u64 {
    const c = OwnConfig.ofPtr(config) orelse return null;
    return bill.globalBytesPerToken(c, kv_bits);
}

fn slotRing(config: *const Config, _: u64) ?u64 {
    const c = OwnConfig.ofPtr(config) orelse return null;
    return bill.swaRingBytes(c);
}

fn transientReserve(config: *const Config, _: u64, chunk: u64, seq: u64) ?u64 {
    const c = OwnConfig.ofPtr(config) orelse return null;
    const fwd = @min(@max(chunk, 1), @max(seq, 1));
    return bill.prefillScratchBytesFor(c, fwd);
}

pub const kernel_traits: traits.KernelTraits = .{};

pub const billing_traits = traits.make(traits.BillingTraits, .{
    .cooler_pipeline_scope = plan.coolerPipelineScope,
    .ledger_terms = bill.ledgerTerms,
    .load_warmup = bill.loadWarmup,
    .prefill_chunk_cap = bill.prefillChunkCap,
    .request_bill = bill.requestBill,
    .session_bytes = sessionBytes,
    .slot_ring = slotRing,
    .transient_reserve = transientReserve,
    .disk_token_bytes = bill.diskTokenBytes,
    .checkpoints_required = prefix.checkpointsRequired,
    .checkpoint_reserve = prefix.checkpointReserve,
});

pub const runtime_traits = traits.make(traits.RuntimeTraits, .{
    .init = init,
    .deinit = deinit,
    .reset_cache = resetCache,
    .warmup = warmup,
    .forward = forward,
    .lm_head_for_draft = lmHeadForDraft,
    .owns_module_decode_state = ownsModuleDecodeState,
    .load_weights = load.weights,
    .load_resident_bytes = load.residentLoadBytes,
});

pub const PrefixTypes = traits.PrefixTraits(prefix.State, void);

pub const host_prefix_traits: PrefixTypes = traits.make(PrefixTypes, .{
    .checkpoint_max = prefix.checkpointMax,
    .entry_checkpoint_max = prefix.entryCheckpointMax,
    .lean_points = prefix.leanPoints,
    .disk_checkpoint_cap = prefix.disk_checkpoint_cap,
    .request_capture_backoff = prefix.requestCaptureBackoff,
    .disk_layout_key = prefix.diskLayoutKey,
});

pub const prefix_traits = traits.make(PrefixTypes, .{
    .restore_point_model = prefix.restorePointModel,
    .checkpoint_max = prefix.checkpointMax,
    .entry_checkpoint_max = prefix.entryCheckpointMax,
    .lean_points = prefix.leanPoints,
    .disk_checkpoint_cap = prefix.disk_checkpoint_cap,
    .set_disk_grown_spec = prefix.setDiskGrownSpec,
    .capture_request = prefix.captureRequest,
    .capture_checkpoint = prefix.captureCheckpoint,
    .reset = prefix.reset,
    .state_digest = prefix.stateDigest,
    .restore_disk = prefix.restoreDisk,
    .restore_entry = prefix.restoreEntry,
    .request_capture_backoff = prefix.requestCaptureBackoff,
    .disk_layout_key = prefix.diskLayoutKey,
});

// Wave 2C (`glimmer_dflash2.zig`) wires DFlash-2 into `SpecTypes` / `spec_traits` / `spec_round_traits`.
pub const SpecTypes = traits.SpecTraits(void, void);
pub const spec_traits: SpecTypes = .{ .kinds = &.{} };
pub const spec_round_traits: traits.SpecRoundTraits = .{};

test "glimmer arch: parses release fixture, wires EOS, billing, and namespace" {
    const parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, @import("glimmer_fixtures.zig").config, .{});
    defer parsed.deinit();
    var config: Config = .{};
    try parseConfig(&config, parsed.value.object, parsed.value.object);
    try std.testing.expectEqual(@as(u32, 52), config.num_hidden_layers);
    try std.testing.expectEqual(@as(u32, 6656), config.hidden_size);
    try std.testing.expectEqual(@as(u32, 202048), config.vocab_size);
    try std.testing.expectEqualSlices(u32, &.{ 200001, 200008 }, config.eosTokenSlice());
    config.overrides.kv_quant = .engine_default;
    try std.testing.expectEqual(@as(?u64, 7488), kvBytesPerToken(&config));
    try std.testing.expectEqualStrings("glimmer-v1-swa-bf16-global-i8gs16", cacheLayoutNamespace(&config).?);
    config.overrides.kv_quant = .dense;
    try std.testing.expectEqual(@as(?u64, 13312), kvBytesPerToken(&config));
    try std.testing.expectEqualStrings("glimmer-v1-swa-bf16-global-bf16", cacheLayoutNamespace(&config).?);
    try std.testing.expectEqual(@as(?u64, 97 * 1024 * 1024 + 512 * 1024), billing_traits.slot_ring.?(&config, 8));
}
