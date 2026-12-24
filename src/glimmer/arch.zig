//! Muse-Glimmer-1.5 (`muse_glimmer` / `muse_glimmer_text`) Cooler architecture face.
//! Supports BF16 and Meta QAD INT4 (`fractional_q4_gs256`) weights through `src/dense_linear.zig`
//! and hybrid 39 SWA-2048 BF16 / 13 Global NoPE `sym_i8_gs16` (or BF16 / `kv4`) KV cache.
const std = @import("std");
const api = @import("../tensor/api.zig");
const trunk = @import("../trunk.zig");
const host = @import("../arch/host.zig");
const ac = @import("../arch/config.zig");
const traits = @import("../arch/traits.zig");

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
pub const media = @import("glimmer_media.zig");
pub const drafter = @import("glimmer_drafter.zig");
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
    .serves_video = true,
    .state_beside_kv = true,
    .streams_experts = false,
    .resident_bf16 = true,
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

pub fn drafterOn(config: *const Config) bool {
    if (config.overrides.mtp == false) return false;
    if (OwnConfig.ofPtr(config)) |c| if (c.dflash2.enabled) return true;
    return flags.draftModelDir() != null;
}

pub fn residentExtra(config: *const Config) u64 {
    const c = OwnConfig.ofPtr(config) orelse return 0;
    if (!drafterOn(config)) return 0;
    return bill.dflash2WeightBytes(c);
}

pub fn shipsHead(io: std.Io, a: std.mem.Allocator, _: []const u8) bool {
    const dir = flags.draftModelDir() orelse return false;
    return bill.probeDraftDir(io, a, dir) != null;
}

pub fn parseDir(config: *Config, a: std.mem.Allocator, _: []const u8) !void {
    const dir = flags.draftModelDir() orelse return;
    if (config.overrides.mtp == false) return;
    const io = std.Io.Threaded.global_single_threaded.io();
    if (bill.probeDraftDir(io, a, dir)) |meta| {
        if (OwnConfig.ofMut(config)) |c| c.dflash2 = meta;
    }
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

pub fn init(io: std.Io, a: std.mem.Allocator, config: Config, weights: *trunk.Weights, _: api.Stream) !trunk.Trunk {
    const s = api.stream();
    var shell = try host.initHost(a, config, s);
    errdefer host.deinitHost(&shell);
    const m = try fwd_call.modelInit(a, &config, weights, s);
    errdefer fwd_call.modelDeinit(m);
    if (config.overrides.mtp != false) {
        if (flags.draftModelDir()) |draft_dir| {
            try fwd_call.modelLoadDrafter(io, m, draft_dir);
            if (OwnConfig.ofMut(&shell.config)) |c| {
                c.dflash2 = fwd_call.modelConfig(m).dflash2;
            }
        }
    }
    native.of(&shell).* = .{ .model = m, .weights = fwd_call.modelStorage(m) };
    host.finishCoolerBoot(&shell.config);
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
    return bill.stateFixedBytes(c);
}

fn transientReserve(config: *const Config, _: u64, chunk: u64, seq: u64) ?u64 {
    const c = OwnConfig.ofPtr(config) orelse return null;
    const fwd = @min(@max(chunk, 1), @max(seq, 1));
    return bill.prefillScratchBytesFor(c, fwd);
}

pub const kernel_traits: traits.KernelTraits = .{};

pub const billing_traits = traits.make(traits.BillingTraits, .{
    .cooler_pipeline_scope = plan.coolerPipelineScope,
    .load_ships_head = shipsHead,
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

pub const SpecTypes = traits.SpecTraits(drafter.Head, void);
pub const host_spec_traits: SpecTypes = traits.make(SpecTypes, .{
    .kinds = &drafter.kinds,
    .head_kind = drafter.head_kind,
    .uses_drafter_rounds = drafter.uses_drafter_rounds,
    .solo_cost_priors = drafter.soloCostPriors,
});
pub const spec_traits: SpecTypes = traits.make(SpecTypes, .{
    .kinds = &drafter.kinds,
    .head_kind = drafter.head_kind,
    .uses_drafter_rounds = drafter.uses_drafter_rounds,
    .head_of = drafter.headOf,
    .drafter_diag = drafter.drafterDiag,
    .stage_block = drafter.stageBlock,
    .solo_cost_priors = drafter.soloCostPriors,
});
pub const spec_round_traits: traits.SpecRoundTraits = traits.make(traits.SpecRoundTraits, .{
    .next_drafter_round = drafter.nextDrafterRound,
    .drafter_resume_after_forced = drafter.drafterResumeAfterForced,
});

test "glimmer arch: parses release fixture, wires EOS, vision, DFlash-2 billing, and namespace" {
    const parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, @import("glimmer_fixtures.zig").config, .{});
    defer parsed.deinit();
    var config: Config = .{};
    try parseConfig(&config, parsed.value.object, parsed.value.object);
    try std.testing.expectEqual(@as(u32, 52), config.num_hidden_layers);
    try std.testing.expectEqual(@as(u32, 6656), config.hidden_size);
    try std.testing.expectEqual(@as(u32, 202048), config.vocab_size);
    try std.testing.expectEqualSlices(u32, &.{ 200001, 200008 }, config.eosTokenSlice());
    try std.testing.expect(!config.has_vision);
    try std.testing.expect(!media.claims(&config));
    config.overrides.kv_quant = .engine_default;
    try std.testing.expectEqual(@as(?u64, 7488), kvBytesPerToken(&config));
    try std.testing.expectEqualStrings("glimmer-v1-swa-bf16-global-i8gs16", cacheLayoutNamespace(&config).?);
    config.overrides.kv_quant = .dense;
    try std.testing.expectEqual(@as(?u64, 13312), kvBytesPerToken(&config));
    try std.testing.expectEqualStrings("glimmer-v1-swa-bf16-global-bf16", cacheLayoutNamespace(&config).?);
    try std.testing.expectEqual(@as(?u64, 97 * 1024 * 1024 + 512 * 1024), billing_traits.slot_ring.?(&config, 8));

    // Vision config enables `has_vision`, `media.claims`, and ViT-G/14 preproc.
    const vis_json =
        \\{"model_type":"muse_glimmer","vision_config":{"num_hidden_layers":50,"hidden_size":1536,"patch_size":14,"spatial_merge_size":2},"text_config":{"hidden_size":6656,"intermediate_size":19968,"num_hidden_layers":52,"num_attention_heads":32,"num_key_value_heads":2,"head_dim":128,"vocab_size":202048,"sliding_window":2048}}
    ;
    const vis_parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, vis_json, .{});
    defer vis_parsed.deinit();
    var vis_cfg: Config = .{};
    try parseConfig(&vis_cfg, vis_parsed.value.object, vis_parsed.value.object);
    try std.testing.expect(vis_cfg.has_vision);
    try std.testing.expect(media.claims(&vis_cfg));
    try std.testing.expectEqual(@as(u32, 14), media.preproc(&vis_cfg).patch);
    try std.testing.expectEqual(@as(u32, 4096), media.preproc(&vis_cfg).max_tokens);

    // DFlash-2 active adds exact 40.31 MiB (`42,270,720 B`) KV ring to `slot_ring` and drafter weights to `residentExtra`.
    OwnConfig.ofMut(&vis_cfg).?.dflash2.enabled = true;
    OwnConfig.ofMut(&vis_cfg).?.dflash2.weight_bytes = 2_400_000_000;
    try std.testing.expect(drafterOn(&vis_cfg));
    try std.testing.expectEqual(@as(u64, 2_400_000_000), residentExtra(&vis_cfg));
    try std.testing.expectEqual(@as(?u64, 97 * 1024 * 1024 + 512 * 1024 + 42_270_720), billing_traits.slot_ring.?(&vis_cfg, 8));
}
