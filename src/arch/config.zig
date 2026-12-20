//! The config side of the arch seam: the arch a parsed config carries, each arch's parse, and what a config states
//! about its arch without loading it. An arch declares its part in the `slot:config` lines of its `arch.zig`.
const std = @import("std");
const expert_quant = @import("../expert_quant.zig");
const model = @import("../model.zig");
const model_settings = @import("../model_settings.zig");
const model_weights = @import("../model_weights.zig");
const registry = @import("registry.zig");
const traits = @import("traits.zig");

pub const Tag = registry.Tag;
pub const Spec = registry.Spec;
pub const MoeStandin = traits.MoeStandin;

/// The arch of a config, resolved once by the parse. A config built by hand names its arch by `model_type` alone.
/// `model_type` must not be reassigned after the parse: the tag and the string would then disagree.
pub const ArchSpec = struct {
    tag: ?Tag = null,
};

/// Which context grid an arch's round-cost table is measured on (`round_cost.Layout`).
pub const CostLayout = @import("../round_cost.zig").Layout;

/// How a pack stores the routed experts the streamed loader reads; the layout probe of its weight map follows it. The
/// first two are banks under the checkpoint's `language_model.model.layers.` and `model.layers.` nesting.
/// `fused_banks`: fused BF16 banks `model.layers.L.mlp.experts.{gate_up,down}_proj` in every routed layer.
/// `split_bf16_banks`: 3 separate 3D BF16 banks `model.layers.L.moe.{gate,up,down}_proj.weight` per routed layer.
/// `mxfp4_w12`: two-matrix MXFP4 or grouped PAIR1 experts (`layers.S.experts.E.w{1,2}.weight` or compacted ragged `layers.S.experts.expert_h`).
pub const ExpertSource = enum { none, language_model_banks, flat_banks, individual_source, mxfp4_w123, fused_banks, split_bf16_banks, mxfp4_w12 };

/// Constants an arch states about its config; the defaults are what an arch with nothing special says.
pub const Facts = struct {
    /// A request that names no thinking preference renders with thinking on.
    thinks_by_default: bool = false,
    /// Its packs may store pair-major expert tiles.
    reads_pair_major: bool = false,
    /// Its packs may store the pack-order expert tiles; false: a pack-order pack is refused (`sushi repack` migrates it).
    reads_pack_order: bool = true,
    /// The routed layers start here until the config's own dense prefix is read.
    stub_first_moe: u16 = 0,
    /// Tensor-name fragments of the tables it reads from the SSD, never loads (Engram): a shard holding only these is
    /// not counted as weights the model holds in memory (`bytes_on_disk`).
    ssd_tables: []const []const u8 = &.{},
    /// The config's `moe_layer_freq` names the dense prefix.
    dense_prefix_in_layer_freq: bool = false,
    /// Video input is wired.
    serves_video: bool = true,
    /// It renders its own chat template, so a pack with no template file still chats.
    renders_own_chat_template: bool = false,
    /// The residual is a set of hyper-connection streams: the layers carry no norms (the stream read normalizes),
    /// each loads its hyper-connection weights and the PLE, and the trunk keeps a weight-less RMS norm's ones.
    hyper_connected: bool = false,
    /// A dense embedding table's dtype is the residual's, where others widen or narrow it to bf16.
    residual_from_embedding: bool = false,
    /// The MoE routing scores stay f32 into the expert sum, which is narrowed back to the activations' dtype.
    moe_scores_f32: bool = false,
    /// The attention binder takes a fused QKV split by per-head K and V widths (or the source FP8 QKV whole).
    qkv_split_rows: bool = false,
    /// The routed layers route by sigmoid with a selection-only bias, carry no shared expert, and bank biasless.
    bias_routed_moe: bool = false,
    /// Where its routed experts live in a pack that streams them; `none`: they cannot stream.
    expert_source: ExpertSource = .none,
    /// A streamed pack may group its EXL3 layers by rate.
    streams_rate_groups: bool = false,
    /// The width its prefill starts at, resolved per request by the admission bill; 0 = not a per-request arch of this kind.
    prefill_start_width: u32 = 0,
    /// `prefill_start_width` by the GPU's name (`chip.chipBrand()`), where it is set.
    prefill_start_width_of: ?*const fn (chip: []const u8) u32 = null,
    /// Hard upper bound on this arch's prefill chunk width in rows (e.g. a fixed numerics cap); 0 = uncapped beyond `prefill_plan.boundedPrefillChunk`.
    prefill_chunk_ceiling: u32 = 0,
    /// A load on the static bill fixes its prefill chunk once, within `--prefill-chunk-min`/`--prefill-chunk-max` (D4):
    /// this is the widest forward it runs, in rows. 0 = not on the static bill (its chunk is chosen as before).
    static_chunk_max: u32 = 0,
    /// The chunk a static-bill load fixes at most when no bound names its max; 0: `static_chunk_max`.
    static_chunk_default: u32 = 0,
    /// The MLX buffer pool its streamed decode holds, billed in the SSD-budget ledger.
    expert_pool_bytes: u64 = 0,
    /// Its routed experts always stream.
    streams_experts: bool = false,
    /// Unquantized BF16 checkpoints can load resident without expert streaming (explicit memory/SSD budgets still stream).
    resident_bf16: bool = false,
    /// Its MTP head draws its drafts at this temperature; null takes the shared sidecar head's.
    mtp_draft_temp: ?f32 = null,
    /// The adaptive MTP controller's cost surface was calibrated for its head, though the head is not one the trunk carries.
    mtp_adaptive_calibrated: bool = false,
    /// Quoted tensor keys whose presence in `model.safetensors.index.json` says a pack carries the arch's MTP head.
    mtp_head_markers: []const []const u8 = &.{},
    /// The context length below which the adaptive switch does not exist; 0 takes the shared floor.
    mtp_adaptive_min_kv: u32 = 0,
    /// A speculative round rolls the cache back by truncating it: the layers keep no recurrent state to restore.
    mtp_rollback_by_truncate: bool = false,
    /// The round-cost grid its persisted table uses.
    cost_layout: CostLayout = .legacy,
    /// Its requests keep state beside the KV cache that a prefix entry restores whole: the cache is hybrid, and its
    /// checkpoints thin by recency.
    state_beside_kv: bool = false,
    /// It runs no MTP head: the engine's `[mtp]` line and head default do not apply.
    no_mtp_head: bool = false,
    /// The MTP settings and flags do not reach it.
    mtp_unserved: bool = false,
    /// Its DFlash2 assistant loads only when `--drafter` names it, is billed by the shared assistant terms and stays
    /// resident on a streamed load.
    dflash_by_flag: bool = false,
    /// A streamed load keeps images on: its vision tower is resident beside the streamed experts.
    vision_on_streamed: bool = false,
    /// The KV cache holds an MLA latent per layer, not per-head K and V; the pooled index keeps key/gate pairs and no QSA history.
    latent_kv: bool = false,
    /// A recurrent state of KDA's own: f32 whatever the GDN state width, owned by the request, not by SSM entries.
    kda_state: bool = false,
    /// Its sliding layers keep a ring of the window.
    sliding_ring: bool = false,
    /// Every long-context mechanism (KV reservation, pad-waste cap, checkpoint thinning, admission terms, chunk bar) is on.
    long_ctx_gated: bool = false,
    /// Admission credits the hot cache and evicts it to admit a prefill though the arch is not long-context gated.
    evicts_hot_cache: bool = false,
    /// A resident EXL3 pack has the measured load envelope and component bills.
    sushi_quant_memory_bill: bool = false,
    /// A checkpoint can declare thinking off: the table keeps no default word, and a request's on switch alone leaves it off.
    thinking_off_checkpoint: bool = false,
    /// Its MTP tensors load only when the head will run.
    skips_mtp_weights_when_off: bool = false,
    /// `--kv-quant` has nothing to quantize: it keeps its own compressed state.
    own_kv_state: bool = false,
    /// Attention scores only each row's picked keys, billed in its own transient: no dense score sheet narrows its prefill chunk.
    scores_picked_keys: bool = false,
    /// Its DFlash2 assistant is billed by the arch's own bill, not the shared sliding-assistant terms.
    own_dflash_bill: bool = false,
    /// Streamed experts fill preallocated slabs in place: the fill stages nothing beyond the workspace and bounce.
    fills_slabs_in_place: bool = false,
    /// The drafter's block size is capped by the chip's wide verify lane, and the load line names the cap; false where
    /// the arch's `dflashRowBounds` decides the rows alone.
    chip_capped_drafter_block: bool = true,
    /// Its weight loader reads and checks the pack itself; the shared EXL3 pack index check does not apply.
    reads_own_source: bool = false,
    /// Its RoPE reads `rope_parameters` of type yarn, so a per-model `yarn_factor` reaches it.
    /// A request's decode owns state the whole model shares, so the model serves one request at a time.
    exclusive_decode: bool = false,
    /// `exclusive_decode` read from the config, where the arch's answer depends on it (a streamed load).
    exclusive_decode_of: ?*const fn (*const model.ModelConfig) bool = null,
    reads_yarn: bool = false,
    ssd_first_capable: bool = false,
    /// The widest prefill chunk beside a decoding request on Sushi Cooler (`ModelConfig.interleave_prefill_chunk`):
    /// one chunk is how long those streams wait. One fact per arch, never sized in flight. 0 = a chunk keeps its width.
    interleave_chunk: u32 = 0,
};

/// The config data only `name`'s arch reads, parsed once with the config: its `OwnConfig`, or an empty struct where the
/// arch is not built or declares none.
pub fn OwnConfig(comptime name: []const u8) type {
    if (@hasField(Tag, name)) {
        const M = registry.Mod(@field(Tag, name));
        if (@hasDecl(M, "OwnConfig")) return M.OwnConfig;
    }
    return struct {};
}

fn releaseMod(comptime name: []const u8) ?type {
    if (!@hasField(Tag, name)) return null;
    const M = registry.Mod(@field(Tag, name));
    return if (@hasDecl(M, "releaseOwn")) M else null;
}

/// For tests of shared code at an arch's geometry: the `OwnConfig` of its release checkpoint; null where the arch is not built.
pub fn releaseOwn(comptime name: []const u8) !?OwnConfig(name) {
    return if (comptime releaseMod(name)) |M| try M.releaseOwn() else null;
}

/// For tests of shared code at an arch's geometry: what the arch serves with no flag or setting.
pub fn releaseServeDefaults(comptime name: []const u8) model.ServeDefaults {
    return if (comptime releaseMod(name)) |M| M.serveDefaults(model.ServeDefaults) else .{};
}

/// `Facts.hyper_connected` of the config's arch; false for an unclaimed config.
pub fn hyperConnected(config: *const model.ModelConfig) bool {
    return if (facts(config)) |f| f.hyper_connected else false;
}

/// One of the config's arch's `Facts`; false for an unclaimed config.
pub fn fact(config: *const model.ModelConfig, comptime name: []const u8) bool {
    return if (facts(config)) |f| @field(f, name) else false;
}

/// Whether a request of this model owns decode state the whole model shares, so it serves one request at a time.
pub fn exclusiveDecode(config: *const model.ModelConfig) bool {
    const f = facts(config) orelse return false;
    if (f.exclusive_decode_of) |fn_of| return fn_of(config);
    return f.exclusive_decode;
}

/// Whether `config`'s arch declares `billing_traits.ledger_terms` (static-bill ledger arch).
pub fn hasLedgerTerms(config: *const model.ModelConfig) bool {
    const tag = tagOf(config) orelse return false;
    return switch (tag) {
        inline else => |t| registry.Mod(t).billing_traits.ledger_terms != null,
    };
}

/// Whether `config`'s arch builds a coarse draft-rerank `lm_head` at load (`State.buildDraftRerank`).
pub fn hasDraftRerank(config: *const model.ModelConfig) bool {
    const tag = tagOf(config) orelse return false;
    return switch (tag) {
        inline else => |t| @hasDecl(registry.Mod(t).State, "buildDraftRerank"),
    };
}

/// The widest chunk a load of the config's arch may fix when it is on the static bill (`Facts.static_chunk_max`); 0 when
/// it is not, or the config is unclaimed.
pub fn staticChunkMax(config: *const model.ModelConfig) u32 {
    return if (facts(config)) |f| f.static_chunk_max else 0;
}

/// Hard upper bound on this arch's prefill chunk width in rows (`Facts.prefill_chunk_ceiling`); 0 = uncapped.
pub fn prefillChunkCeiling(config: *const model.ModelConfig) u32 {
    return if (facts(config)) |f| f.prefill_chunk_ceiling else 0;
}

/// The arch's `Facts.interleave_chunk`; 0 for an unclaimed config.
pub fn interleaveChunk(config: *const model.ModelConfig) u32 {
    return if (facts(config)) |f| f.interleave_chunk else 0;
}

/// The widest chunk a static-bill load of the config's arch fixes when no bound names its max.
pub fn staticChunkDefault(config: *const model.ModelConfig) u32 {
    const f = facts(config) orelse return 0;
    return if (f.static_chunk_default != 0) f.static_chunk_default else f.static_chunk_max;
}

/// The `mtp_head_markers` of every built arch that declares any.
pub const mtp_head_markers = blk: {
    var out: []const []const u8 = &.{};
    for (std.enums.values(Tag)) |t| {
        for (registry.Mod(t).config_facts.mtp_head_markers) |marker| {
            if (marker.len != 0) out = out ++ &[_][]const u8{marker};
        }
    }
    const final = out[0..out.len].*;
    break :blk final;
};

pub fn tagOf(config: *const model.ModelConfig) ?Tag {
    return config.arch.tag orelse tagOfType(config.model_type);
}

/// The arch that serves `model_type`, or whose config parse reads it (a text-only twin such as `<type>_text`, which a
/// stub's config.json may declare by itself); null when no enabled arch does.
pub fn tagOfType(model_type: []const u8) ?Tag {
    return registry.ofModelType(model_type) orelse ofConfigType(model_type);
}

/// `is` for a config held by value or by pointer.
pub fn isOf(config: anytype, comptime name: []const u8) bool {
    return switch (@typeInfo(@TypeOf(config))) {
        .pointer => is(config, name),
        else => is(&config, name),
    };
}

pub fn is(config: *const model.ModelConfig, comptime name: []const u8) bool {
    const want = comptime std.meta.stringToEnum(Tag, name);
    return want != null and tagOf(config) == want.?;
}

fn claims(comptime types: anytype, model_type: []const u8) bool {
    inline for (types) |t| if (std.mem.eql(u8, t, model_type)) return true;
    return false;
}

/// The arch whose config parse reads `model_type`: its served types and the text-only twins of them.
pub fn ofConfigType(model_type: []const u8) ?Tag {
    inline for (comptime std.enums.values(Tag)) |tag| {
        if (claims(registry.Mod(tag).config_types, model_type)) return tag;
    }
    return null;
}

/// Whether the arch that parses `model_type` reads YaRN `rope_parameters`.
pub fn readsYarn(model_type: []const u8) bool {
    const tag = ofConfigType(model_type) orelse return false;
    return factsOf(tag).reads_yarn;
}

/// Whether discovery lists a directory declaring `model_type`.
pub fn discovers(model_type: []const u8) bool {
    inline for (comptime std.enums.values(Tag)) |tag| {
        if (claims(registry.Mod(tag).discovery_types, model_type)) return true;
    }
    return false;
}

/// `model_type` as the enabled arch that discovers it spells it, a slice of that arch's own constant: static, never
/// allocated or freed, so a holder keeps it across anything. Null when no enabled arch discovers it.
pub fn discoveredType(model_type: []const u8) ?[]const u8 {
    inline for (comptime std.enums.values(Tag)) |tag| {
        inline for (registry.Mod(tag).discovery_types) |t| if (std.mem.eql(u8, t, model_type)) return t;
    }
    return null;
}

/// What `sushi repack` needs of an arch whose STQ packs can be pair-major; the arch declares `repack` in its `arch.zig`.
pub const Repack = struct {
    /// The key text between a routed layer's prefix (a trunk layer's or a head's) and its `<proj>.g<N>.trellis`.
    routed_marker: []const u8 = ".mlp.switch_mlp.",
    /// The `text_config` key of the width a routed expert takes in and gives out; its other width is `moe_intermediate_size`.
    hidden_key: []const u8 = "hidden_size",
};

/// The `repack` declaration of the enabled arch that serves `model_type`; null when it declares none or no arch serves it.
pub fn repackOf(model_type: []const u8) ?Repack {
    const tag = registry.ofModelType(model_type) orelse return null;
    switch (tag) {
        inline else => |t| return if (@hasDecl(registry.Mod(t), "repack")) registry.Mod(t).repack else null,
    }
}

/// The facts of the arch that serves `model_type`, or whose config parse reads it (a text-only twin); null when no
/// enabled arch does.
pub fn factsOfType(model_type: []const u8) ?Facts {
    const tag = tagOfType(model_type) orelse return null;
    return factsOf(tag);
}

/// The facts of the arch that serves `model_type` itself, never a text-only twin: expert streaming is implemented for
/// the served layouts only.
pub fn servedFactsOfType(model_type: []const u8) ?Facts {
    const tag = registry.ofModelType(model_type) orelse return null;
    return factsOf(tag);
}

fn factsOf(tag: Tag) Facts {
    return switch (tag) {
        inline else => |t| registry.Mod(t).config_facts,
    };
}

pub fn facts(config: *const model.ModelConfig) ?Facts {
    return factsOf(tagOf(config) orelse return null);
}

/// The pool the ledger bills beside the model: the arch's own answer for this config where it has one, else its fact.
pub fn expertPoolBytes(config: *const model.ModelConfig) u64 {
    const tag = tagOf(config) orelse return 0;
    switch (tag) {
        inline else => |t| return if (@hasDecl(registry.Mod(t), "expertPoolBytes")) registry.Mod(t).expertPoolBytes(config) else registry.Mod(t).config_facts.expert_pool_bytes,
    }
}

/// Whether the arch's load keeps its streamed experts' scale vectors in host memory; an arch that says nothing keeps none.
pub fn expertKeepsScales(config: *const model.ModelConfig) bool {
    const tag = tagOf(config) orelse return false;
    switch (tag) {
        inline else => |t| return if (@hasDecl(registry.Mod(t), "expertKeepsScales")) registry.Mod(t).expertKeepsScales(config) else false,
    }
}

/// Concrete special-token lookup interface used by `snapshotBackoff` so `arch/config.zig` stays free of `tokenizer.zig`.
pub const TokenLookup = struct {
    ctx: *const anyopaque,
    special_token_id: *const fn (*const anyopaque, []const u8) ?u32,

    pub fn specialTokenId(self: TokenLookup, name: []const u8) ?u32 {
        return self.special_token_id(self.ctx, name);
    }

    pub fn from(comptime T: type, tok: *const T) TokenLookup {
        const Adapter = struct {
            fn call(ctx: *const anyopaque, name: []const u8) ?u32 {
                const ptr: *const T = @ptrCast(@alignCast(ctx));
                return ptr.specialTokenId(name);
            }
        };
        return .{ .ctx = @ptrCast(tok), .special_token_id = Adapter.call };
    }
};

/// Tokens the prompt's chunk loop holds back for its last forward, from an arch that places the prompt-end snapshot
/// by its own template (`tok` looks its markers up); null is the shared `prefill_plan.SSM_SNAPSHOT_BACKOFF`.
pub fn snapshotBackoff(config: *const model.ModelConfig, tok: TokenLookup, prompt_ids: []const u32) ?usize {
    const tag = tagOf(config) orelse return null;
    switch (tag) {
        inline else => |t| return if (@hasDecl(registry.Mod(t), "snapshotBackoff")) registry.Mod(t).snapshotBackoff(tok, prompt_ids) else null,
    }
}

/// The arch's part of the parse, on top of the fields every arch shares.
pub fn parseFamily(config: *model.ModelConfig, tag: Tag, root: std.json.ObjectMap, cfg_obj: std.json.ObjectMap) !void {
    config.arch = .{ .tag = tag };
    switch (tag) {
        inline else => |t| try registry.Mod(t).parseConfig(config, root, cfg_obj),
    }
}

/// What the arch adds once the pack directory is known (paths, environment).
pub fn parseDir(config: *model.ModelConfig, allocator: std.mem.Allocator, model_dir: []const u8) !void {
    const tag = tagOf(config) orelse return;
    switch (tag) {
        inline else => |t| if (@hasDecl(registry.Mod(t), "parseDir")) try registry.Mod(t).parseDir(config, allocator, model_dir),
    }
}

/// What the arch changes once the pack's expert layout and its rate groups are known.
pub fn adoptLayout(config: *model.ModelConfig) void {
    const tag = tagOf(config) orelse return;
    switch (tag) {
        inline else => |t| if (@hasDecl(registry.Mod(t), "adoptLayout")) registry.Mod(t).adoptLayout(config),
    }
}

/// What the arch changes once the expert plan is known (`expert_resident` and the cache the plan made).
pub fn adoptPlan(config: *model.ModelConfig) void {
    const tag = tagOf(config) orelse return;
    switch (tag) {
        inline else => |t| if (@hasDecl(registry.Mod(t), "adoptPlan")) registry.Mod(t).adoptPlan(config),
    }
}

/// What the arch's load decided that its bills read, from the loaded trunk's config onto `config`, the caller's copy.
pub fn adoptLoaded(config: *model.ModelConfig, loaded: *const model.ModelConfig) void {
    const tag = tagOf(config) orelse return;
    switch (tag) {
        inline else => |t| if (@hasDecl(registry.Mod(t), "adoptLoaded")) registry.Mod(t).adoptLoaded(config, loaded),
    }
}

/// The family's documented sampling truncation, for a checkpoint that ships no generation_config.json.
pub fn samplingDefaults(config: *model.ModelConfig) void {
    const tag = tagOf(config) orelse return;
    switch (tag) {
        inline else => |t| if (@hasDecl(registry.Mod(t), "samplingDefaults")) registry.Mod(t).samplingDefaults(config),
    }
}

/// The stored-state layout name of the arch's disk cache namespace; null when the arch has none of its own.
pub fn cacheLayoutNamespace(config: *const model.ModelConfig) ?[]const u8 {
    const tag = tagOf(config) orelse return null;
    return switch (tag) {
        inline else => |t| if (@hasDecl(registry.Mod(t), "cacheLayoutNamespace")) registry.Mod(t).cacheLayoutNamespace(config) else null,
    };
}

/// The bytes of per-token state the arch keeps for one cached token; null when the arch bills it by other terms.
pub fn kvBytesPerToken(config: *const model.ModelConfig) ?u64 {
    const tag = tagOf(config) orelse return null;
    return switch (tag) {
        inline else => |t| if (@hasDecl(registry.Mod(t), "kvBytesPerToken")) registry.Mod(t).kvBytesPerToken(config) else null,
    };
}

/// A Sushi Cooler arch's opt-out to MLX, declared once in its `cooler.opt_out`: the launch flag that keeps its loads
/// on MLX (parsed from here, `arch_flags.options`) and its model-settings key.
pub const CoolerOptOut = struct { flag: []const u8, setting: []const u8 };

/// Who asked a load onto MLX instead of Sushi Cooler: nobody, the launch flag, or the model setting.
pub const CoolerAsk = enum { none, flag, setting };

/// How an arch stands on Sushi Cooler, declared by its arch module as `cooler`; an arch that declares none runs on
/// MLX. `opt_out` keeps a load on MLX by the user's ask; null runs every load on Sushi Cooler (there is no MLX route).
pub const Cooler = struct { opt_out: ?CoolerOptOut };

/// The Sushi Cooler declaration of the arch `t`; null for an arch on MLX only.
pub fn cooler(comptime t: Tag) ?Cooler {
    return if (@hasDecl(registry.Mod(t), "cooler")) registry.Mod(t).cooler else null;
}

/// The opt-out of the arch `t`; null for an arch without Sushi Cooler or without an opt-out.
pub fn coolerOptOut(comptime t: Tag) ?CoolerOptOut {
    return if (cooler(t)) |c| c.opt_out else null;
}

comptime {
    for (std.meta.tags(Tag)) |t| if (cooler(t)) |c| {
        const M = registry.Mod(t);
        if (!@hasDecl(M, "cooler_contract")) @compileError(@tagName(t) ++ " is on Sushi Cooler without cooler_contract");
        // Every drafter kind a Cooler load serves (DFlash2 runs on MLX only) is held to the contract, greedy and sampled.
        if (@hasDecl(M, "drafter")) for (M.drafter.kinds) |k| if (k != .dflash2) {
            for ([_][]const u8{ "specTokens", "specTokensWith" }) |decl| {
                if (!@hasDecl(M.cooler_contract, decl)) @compileError(@tagName(t) ++ " serves " ++ @tagName(k) ++ " drafts on Sushi Cooler without cooler_contract." ++ decl);
            }
        };
        // The rows one forward of its Cooler load carries, or why one: never a silent default (`arch/sched.coolerRows`).
        if (!@hasDecl(M.sched, "coolerRows")) @compileError(@tagName(t) ++ " is on Sushi Cooler without sched.coolerRows");
        if (c.opt_out) |o| {
            if (@import("../model_settings.zig").findKey(&@import("../model_settings.zig").model_keys, o.setting) == null) @compileError(o.flag ++ " names no model setting " ++ o.setting);
        }
    };
}

/// Whether this load keeps the arch's DSpark drafter stages resident.
pub fn drafterOn(config: *const model.ModelConfig) bool {
    const tag = tagOf(config) orelse return false;
    return switch (tag) {
        inline else => |t| if (@hasDecl(registry.Mod(t), "drafterOn")) registry.Mod(t).drafterOn(config) else false,
    };
}

/// What a streamed load keeps resident when the arch reads its own source layout; null takes the indexed scan.
pub fn streamedResidentSplit(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8, config: *const model.ModelConfig) !?model_weights.ResidentSplit {
    const tag = tagOf(config) orelse return null;
    return switch (tag) {
        inline else => |t| if (@hasDecl(registry.Mod(t), "streamedResidentSplit"))
            try registry.Mod(t).streamedResidentSplit(io, allocator, model_dir, config)
        else
            null,
    };
}

/// The layers a pack of `config`'s arch stores after the trunk's (its MTP layers under the trunk's key prefix); 0 when
/// the arch declares none.
pub fn trailingPackLayers(config: *const model.ModelConfig) u32 {
    const tag = tagOf(config) orelse return 0;
    return switch (tag) {
        inline else => |t| if (@hasDecl(registry.Mod(t), "trailingPackLayers")) registry.Mod(t).trailingPackLayers(config) else 0,
    };
}

/// Where a pack's routed experts sit and what its preflight (`pack_index.validateExl3Source`) checks. An arch states it
/// as `pack_layout` in its `arch.zig`; the defaults are the layout of an unclaimed pack.
pub const PackLayout = struct {
    /// Key prefix of the trunk's layers.
    prefix: []const u8 = "language_model.model",
    /// Router weight suffix under `<prefix>.layers.<L>.` (`moe.gate.weight` on Step-5, `mlp.gate.weight` elsewhere).
    router_suffix: []const u8 = "mlp.gate.weight",
    /// Every shard's codebook stamp must agree with the config.
    stamped: bool = false,
    /// The MTP head's routed layer: a key prefix of its own, the `trailingPackLayers` under `prefix`, or none.
    head: union(enum) { none, layer: []const u8, trailing } = .{ .layer = "language_model.mtp.layers.0" },
    /// A rate-grouped layer streams group by group.
    streams_groups: bool = false,
    /// A rate-grouped layer is refused.
    refuses_rate_groups: bool = false,
};

pub fn packLayout(config: *const model.ModelConfig) PackLayout {
    const tag = tagOf(config) orelse return .{};
    return switch (tag) {
        inline else => |t| if (@hasDecl(registry.Mod(t), "pack_layout")) registry.Mod(t).pack_layout else .{},
    };
}

/// The committed config of the arch registered as `name` (`fixtures.config` in its chat face), for a shared test;
/// null when the build left the arch out.
pub fn fixtureConfig(comptime name: []const u8) ?[]const u8 {
    if (comptime !@hasField(Tag, name)) return null;
    return registry.Chat(@field(Tag, name)).fixtures.config;
}

/// A config no arch claims, which a shared fixture parses in place of an arch the build left out.
pub const unbuilt_config = "{\"model_type\":\"unbuilt\",\"hidden_size\":64,\"vocab_size\":32}";

/// The names the arch gate's refusal lists: the enabled archs, in the order they were first documented.
pub const gate_text = blk: {
    var text: []const u8 = "";
    for (registry.registered_model_types) |t| {
        if (registry.ofModelType(t) != null) text = text ++ (if (text.len > 0) ", " else "") ++ t;
    }
    break :blk text;
};

test "every enabled arch declares its config side" {
    inline for (comptime std.enums.values(Tag)) |tag| {
        const M = registry.Mod(tag);
        inline for (.{ "config_types", "discovery_types", "config_facts", "parseConfig" }) |decl| {
            if (!@hasDecl(M, decl)) @compileError(@tagName(tag) ++ "/arch.zig lacks " ++ decl);
        }
        for (M.model_types) |t| try std.testing.expect(claims(M.config_types, t) and claims(M.discovery_types, t));
    }
}

test "the arch gate text lists every enabled arch's model types and no other" {
    for (registry.served_model_types) |t| try std.testing.expect(std.mem.indexOf(u8, gate_text, t) != null);
    for (registry.registered_model_types) |t| {
        if (registry.ofModelType(t) == null) try std.testing.expect(std.mem.indexOf(u8, gate_text, t) == null);
    }
}

test "a config type resolves to the arch that parses it and an unknown one to none" {
    try std.testing.expectEqual(@as(?Tag, null), ofConfigType("mistral"));
    try std.testing.expectEqual(@as(?Tag, null), ofConfigType(""));
    inline for (comptime std.enums.values(Tag)) |tag| {
        for (registry.Mod(tag).config_types) |t| try std.testing.expectEqual(@as(?Tag, tag), ofConfigType(t));
    }
}

test "a text-only config type keeps its arch through tagOf and factsOfType, so a stub declaring it keeps its features" {
    try std.testing.expectEqual(@as(?Tag, null), tagOfType("mistral"));
    try std.testing.expect(factsOfType("mistral") == null);
    inline for (comptime std.enums.values(Tag)) |tag| {
        for (registry.Mod(tag).config_types) |t| {
            try std.testing.expectEqual(@as(?Tag, tag), tagOfType(t));
            try std.testing.expect(factsOfType(t) != null);
            const cfg: model.ModelConfig = .{ .model_type = t };
            try std.testing.expectEqual(@as(?Tag, tag), tagOf(&cfg));
        }
    }
}

test "the arch gate text keeps the order its refusal has always listed" {
    if (registry.served_model_types.len != 4) return;
    try std.testing.expectEqualStrings("qwen4_exp, mimo_v2, glm5_next, deepseek_v41", gate_text);
}

test "a per-request-prefill arch states its start width and the others state none" {
    if (factsOfType("glm5_next")) |f| try std.testing.expectEqual(@as(u32, 2048), f.prefill_start_width);
    if (factsOfType("qwen4_exp")) |f| try std.testing.expectEqual(@as(u32, 0), f.prefill_start_width);
    // DeepSeek's is the GPU's: its config reads it per chip and prices every request from it.
    if (factsOfType("deepseek_v41")) |f| {
        try std.testing.expect(f.prefill_start_width_of != null);
        const c = model.ModelConfig{ .model_type = "deepseek_v41" };
        try std.testing.expect(c.perRequestPrefillChunk());
        try std.testing.expectEqual(f.prefill_start_width_of.?(@import("../chip.zig").chipBrand()), c.prefillStartWidth());
    }
}

test "a config takes its arch's pack layout; an unclaimed one the default" {
    inline for (comptime std.enums.values(Tag)) |t| {
        const M = registry.Mod(t);
        const c = model.ModelConfig{ .model_type = M.config_types[0] };
        try std.testing.expectEqualDeep(if (@hasDecl(M, "pack_layout")) M.pack_layout else PackLayout{}, packLayout(&c));
    }
    try std.testing.expectEqualDeep(PackLayout{}, packLayout(&.{ .model_type = "mistral" }));
}

// ============================================================================
// Spec resolution (folded from src/arch/spec.zig)
// ============================================================================

/// The arch that claims the config's `model_type`; null when no enabled arch does.
pub fn of(config: *const model.ModelConfig) ?Spec {
    const tag = tagOf(config) orelse return null;
    return switch (tag) {
        inline else => |t| @unionInit(Spec, @tagName(t), config),
    };
}

test "the registry serves the model types model.zig gates on" {
    const served = registry.served_model_types;
    for (model.served_model_types) |t| {
        if (registry.ofModelType(t) == null) continue;
        try std.testing.expect(for (served) |s| {
            if (std.mem.eql(u8, s, t)) break true;
        } else false);
    }
    for (served) |t| try std.testing.expect(model.isServedArch(t));
}

test "a config resolves to the spec prong of its model type and an unknown one to none" {
    var config = model.ModelConfig{ .model_type = "mistral" };
    try std.testing.expect(of(&config) == null);
    inline for (registry.Mod(@as(registry.Tag, @fromBackingInt(@intCast(0)))).model_types) |t| {
        config.model_type = t;
        try std.testing.expectEqual(@as(registry.Tag, @fromBackingInt(@intCast(0))), std.meta.activeTag(of(&config).?));
    }
}

// ============================================================================
// Published packs & gate order (folded from src/arch/packs.zig)
// ============================================================================

pub const Alias = struct {
    /// Short name before the ':', e.g. "qwen3.8-flash-next".
    name: []const u8,
    /// Tag after the ':'; empty = selectable only by full name:tag.
    tag: []const u8,
    repo: []const u8,
    /// Picked when the user gives the bare name with no tag.
    is_default: bool = false,
    /// Installed RAM, in GB, the README and docs/usage.md document for running the pack in memory.
    tier_gb: u32,
    /// Installed RAM, in GB, from which `sushi list` recommends the pack (the largest such pack of a
    /// family at or under the machine's RAM); 0 = never recommended.
    recommend_gb: u32 = 0,
    /// Its experts always stream from the SSD (DeepSeek): `tier_gb` is the memory it streams from, not "in memory".
    streams_experts: bool = false,
    /// The flags of the pack's recommended `sushi serve --model <pack>` in docs/usage.md.
    serve_flags: []const u8 = "",
    /// Derived from `registry.deprecatedInV2(t)`: true for packs whose architecture is removed in Sushi 2.0.
    deprecated_in_v2: bool = false,
};

pub const v2_sushi1_install = "brew install beamivalice/tap/sushi@1 (run as sushi1)";
pub const v2_arch_deprecation_notice = "Leaving in Sushi 2.0. To keep running this model after upgrading, install Sushi 1 side-by-side: " ++ v2_sushi1_install ++ ".";

/// Whether the enabled arch `tag` is retiring in Sushi 2.0.
pub fn deprecatedInV2(comptime tag: Tag) bool {
    return registry.deprecatedInV2(tag);
}

/// Whether `model_type` (served or text-only config type) belongs to an architecture retiring in Sushi 2.0.
pub fn isDeprecatedArchType(model_type: []const u8) bool {
    if (tagOfType(model_type)) |tag| {
        return switch (tag) {
            inline else => |t| comptime registry.deprecatedInV2(t),
        };
    }
    return registry.isDeprecatedModelType(model_type);
}

/// Whether `model_type` belongs to an enabled architecture that exposes a Sushi Cooler opt-out setting.
pub fn hasCoolerOptOutType(model_type: []const u8) bool {
    const tag = tagOfType(model_type) orelse return false;
    return switch (tag) {
        inline else => |t| comptime coolerOptOut(t) != null,
    };
}

/// The enabled archs in the order the arch gate lists them (`gate_rank`), which is the order `sushi list` shows packs in.
pub const gate_order = blk: {
    const tags = std.meta.tags(registry.Tag);
    var order: [tags.len]registry.Tag = undefined;
    for (tags, 0..) |t, i| order[i] = t;
    for (1..order.len) |i| {
        var j = i;
        while (j > 0 and registry.gateRank(order[j]) < registry.gateRank(order[j - 1])) : (j -= 1) {
            const a = order[j];
            order[j] = order[j - 1];
            order[j - 1] = a;
        }
    }
    break :blk order;
};

/// Every enabled arch's packs, in gate order.
pub const aliases = blk: {
    var out: []const Alias = &.{};
    for (gate_order) |t| {
        const dep = registry.deprecatedInV2(t);
        for (registry.Mod(t).packs.aliases) |a| {
            var copy = a;
            copy.deprecated_in_v2 = dep;
            out = out ++ &[_]Alias{copy};
        }
    }
    const final = out[0..out.len].*;
    break :blk final;
};

/// Unique short-name families of every enabled arch's published packs, in gate order,
/// e.g. "qwen3.8-flash-next[:tag], qwen4-35b-a3b[:tag], ...".
pub const pull_short_names = blk: {
    var out: []const u8 = "";
    var seen: [aliases.len][]const u8 = undefined;
    var n: usize = 0;
    for (aliases, 0..) |a, i| {
        const dup = for (seen[0..n]) |s| {
            if (std.mem.eql(u8, s, a.name)) break true;
        } else false;
        if (dup) continue;
        seen[n] = a.name;
        n += 1;
        if (out.len > 0) out = out ++ ", ";
        out = out ++ a.name;
        for (aliases[i + 1 ..]) |other| {
            if (std.mem.eql(u8, a.name, other.name)) {
                out = out ++ "[:tag]";
                break;
            }
        }
    }
    break :blk out;
};

/// Whether a published pack of the model in `dir` is smaller than it; null when `dir`, by its folder name, is no
/// published pack (a pack of one's own may have smaller siblings this build does not list).
pub fn smallerPack(dir: []const u8) ?bool {
    const base = std.fs.path.basename(std.mem.trimEnd(u8, dir, "/"));
    const own = for (aliases) |a| {
        if (std.ascii.eqlIgnoreCase(std.fs.path.basename(a.repo), base)) break a;
    } else return null;
    for (aliases) |a| if (std.mem.eql(u8, a.name, own.name) and bitsPerWeight(a) < bitsPerWeight(own)) return true;
    return false;
}

/// The bits per weight a pack's tag names ("2.7bpw", or "lossless" for lossless MXFP4+FAST6): its size, which its RAM tier is not once its experts stream.
fn bitsPerWeight(a: Alias) f64 {
    if (std.mem.eql(u8, a.tag, "lossless")) return 4.5;
    return std.fmt.parseFloat(f64, a.tag[0 .. std.mem.indexOf(u8, a.tag, "bpw") orelse a.tag.len]) catch std.math.inf(f64);
}

/// "qwen4_exp (Qwen3.8-Flash-Next), mimo_v2 (MiMo-V2.6-Flash), and ...": what a build loads, for the load refusal.
pub const served_list = blk: {
    var text: []const u8 = "";
    for (gate_order, 0..) |t, i| {
        const sep = if (i == 0) "" else if (gate_order.len == 2) " and " else if (i + 1 == gate_order.len) ", and " else ", ";
        text = text ++ sep ++ registry.Mod(t).model_types[0] ++ " (" ++ registry.Mod(t).packs.product ++ ")";
    }
    break :blk text;
};

/// "qwen4_exp, mimo_v2, glm5_next or deepseek_v41": the types a refusal names where it asks for a supported checkpoint.
pub const served_types_or = blk: {
    var text: []const u8 = "";
    for (gate_order, 0..) |t, i| {
        const sep = if (i == 0) "" else if (i + 1 == gate_order.len) " or " else ", ";
        text = text ++ sep ++ registry.Mod(t).model_types[0];
    }
    break :blk text;
};

fn dflashTargets(comptime word: []const u8) []const u8 {
    comptime {
        var n = 0;
        for (gate_order) |t| {
            if (@hasDecl(registry.Mod(t).packs, "dflash_target")) n += 1;
        }
        var text: []const u8 = "";
        var i = 0;
        for (gate_order) |t| {
            if (!@hasDecl(registry.Mod(t).packs, "dflash_target")) continue;
            text = text ++ (if (i == 0) "" else if (n == 2) " " ++ word ++ " " else if (i + 1 == n) ", " ++ word ++ " " else ", ") ++ registry.Mod(t).packs.product;
            i += 1;
        }
        return text;
    }
}

/// "Qwen3.8-Flash-Next and GLM-5.3-Flash": the products of the built archs that bind a DFlash2 drafter (`dflash_target`).
pub const dflash_targets_and = dflashTargets("and");
pub const dflash_targets_or = dflashTargets("or");

/// Whether `t` declares published packs (default `true` unless its `packs` slot sets `pub const published: bool = false;`).
pub fn isPublished(comptime t: registry.Tag) bool {
    const p = registry.Mod(t).packs;
    return if (@hasDecl(p, "published")) p.published else true;
}

test "catalog: families with multiple packs have comparable bits per weight" {
    for (aliases) |a| {
        if (std.math.isFinite(bitsPerWeight(a))) continue;
        try std.testing.expectEqualStrings("lossless", a.tag);
        for (aliases) |other| {
            if (!std.mem.eql(u8, a.name, other.name)) continue;
            try std.testing.expectEqualStrings(a.repo, other.repo);
        }
    }
}

test "catalog: the alias table lists every arch's packs, in the arch gate's order, with their tiers and serve flags" {
    if (std.meta.tags(registry.Tag).len != 7) return error.SkipZigTest;
    const Row = struct { name: []const u8, tag: []const u8, repo: []const u8, is_default: bool, tier_gb: u32, recommend_gb: u32, streams: bool, flags: []const u8 };
    const qwen_flags = "--mtp --kv-quant 8 --mtp-head-kv-quant --qwen-gdn 16 --ctx-size ";
    const rows = [_]Row{
        .{ .name = "qwen3.8-flash-next", .tag = "2bpw", .repo = "beamster/Qwen3.8-Flash-Next-Sushi-STQ-2bpw", .is_default = false, .tier_gb = 48, .recommend_gb = 32, .streams = false, .flags = qwen_flags ++ "131072 --max-tokens 32000 --prefix-cache-disk 20GB --temp 1" },
        .{ .name = "qwen3.8-flash-next", .tag = "2.75bpw", .repo = "beamster/Qwen3.8-Flash-Next-Sushi-STQ-2.75bpw", .is_default = true, .tier_gb = 64, .recommend_gb = 64, .streams = false, .flags = qwen_flags ++ "250000 --max-tokens 32000 --prefix-cache-disk 20GB --temp 1" },
        .{ .name = "qwen3.8-flash-next", .tag = "4bpw", .repo = "beamster/Qwen3.8-Flash-Next-Sushi-STQ-4bpw", .is_default = false, .tier_gb = 96, .recommend_gb = 96, .streams = false, .flags = "--mtp --kv-quant 8 --mtp-head-kv-quant --ctx-size 500000 --prefill-chunk-max 2048 --max-tokens 64000 --prefix-cache-disk 20GB --temp 1" },
        .{ .name = "qwen4-35b-a3b", .tag = "2.25bpw", .repo = "beamster/Qwen4-35B-A3B-Sushi-STQ-2.25bpw", .is_default = false, .tier_gb = 24, .recommend_gb = 16, .streams = false, .flags = "--memory-budget-gb 10 " ++ qwen_flags ++ "32768 --max-tokens 16000 --prefix-cache-disk 20GB --temp 1" },
        .{ .name = "qwen4-35b-a3b", .tag = "3bpw", .repo = "beamster/Qwen4-35B-A3B-Sushi-STQ-3bpw", .is_default = false, .tier_gb = 24, .recommend_gb = 24, .streams = false, .flags = qwen_flags ++ "32768 --max-tokens 16000 --prefix-cache-disk 20GB --temp 1" },
        .{ .name = "qwen4-35b-a3b", .tag = "4bpw", .repo = "beamster/Qwen4-35B-A3B-Sushi-STQ-4bpw", .is_default = true, .tier_gb = 32, .recommend_gb = 32, .streams = false, .flags = "--mtp --kv-quant 8 --mtp-head-kv-quant --ctx-size 131072 --max-tokens 32000 --prefix-cache-disk 20GB --temp 1" },
        .{ .name = "glm-5.3-flash", .tag = "2bpw", .repo = "beamster/GLM-5.3-Flash-Sushi-2bpw", .is_default = false, .tier_gb = 96, .recommend_gb = 96, .streams = false, .flags = "" },
        .{ .name = "glm-5.3-flash", .tag = "2.4bpw", .repo = "beamster/GLM-5.3-Flash-Sushi-2.4bpw", .is_default = true, .tier_gb = 128, .recommend_gb = 128, .streams = false, .flags = "" },
        .{ .name = "deepseek-v4.1-flash", .tag = "1.75bpw", .repo = "beamster/DeepSeek-V4.1-Flash-1214-Sushi-STQ-1.75bpw", .is_default = true, .tier_gb = 64, .recommend_gb = 64, .streams = true, .flags = "" },
        .{ .name = "deepseek-v4.1-flash", .tag = "2.7bpw", .repo = "beamster/DeepSeek-V4.1-Flash-1214-Sushi-STQ-2.7bpw", .is_default = false, .tier_gb = 64, .recommend_gb = 256, .streams = true, .flags = "" },
        .{ .name = "hy4-flash", .tag = "4bpw", .repo = "beamster/Hy4-Flash-Sushi-STQ-4bpw", .is_default = true, .tier_gb = 96, .recommend_gb = 96, .streams = false, .flags = "" },
        .{ .name = "hy4-flash", .tag = "2.25bpw", .repo = "beamster/Hy4-Flash-Sushi-STQ-2.25bpw", .is_default = false, .tier_gb = 64, .recommend_gb = 48, .streams = false, .flags = "" },
        .{ .name = "nemochonk-nano", .tag = "2bpw", .repo = "beamster/NemoChonk-Nano-95B-A7B-Preview-Sushi-STQ-2bpw", .is_default = false, .tier_gb = 32, .recommend_gb = 32, .streams = true, .flags = "" },
        .{ .name = "nemochonk-nano", .tag = "lossless", .repo = "beamster/NemoChonk-Nano-95B-A7B-Preview-Sushi", .is_default = true, .tier_gb = 64, .recommend_gb = 64, .streams = true, .flags = "" },
        .{ .name = "nemochonk-flash", .tag = "2.4bpw", .repo = "beamster/NemoChonk-Flash-422B-A24B-Preview-Sushi-STQ-2.4bpw", .is_default = false, .tier_gb = 128, .recommend_gb = 128, .streams = true, .flags = "" },
        .{ .name = "nemochonk-flash", .tag = "lossless", .repo = "beamster/NemoChonk-Flash-422B-A24B-Preview-Sushi", .is_default = true, .tier_gb = 128, .recommend_gb = 256, .streams = true, .flags = "" },
    };
    try std.testing.expectEqual(rows.len, aliases.len);
    for (rows, 0..) |want, i| {
        const got = aliases[i];
        try std.testing.expectEqualStrings(want.name, got.name);
        try std.testing.expectEqualStrings(want.tag, got.tag);
        try std.testing.expectEqualStrings(want.repo, got.repo);
        try std.testing.expectEqual(want.is_default, got.is_default);
        try std.testing.expectEqual(want.tier_gb, got.tier_gb);
        try std.testing.expectEqual(want.recommend_gb, got.recommend_gb);
        try std.testing.expectEqual(want.streams, got.streams_experts);
        try std.testing.expectEqualStrings(want.flags, got.serve_flags);
    }
}

test "every arch declares a product name and published archs declare at least one pack" {
    inline for (comptime std.meta.tags(registry.Tag)) |t| {
        const p = registry.Mod(t).packs;
        try std.testing.expect(p.product.len > 0);
        if (isPublished(t)) {
            try std.testing.expect(p.aliases.len > 0);
        } else {
            try std.testing.expectEqual(@as(usize, 0), p.aliases.len);
        }
    }
}

test "catalog: deprecated_in_v2 on every alias mirrors its arch's registry declaration" {
    inline for (comptime std.meta.tags(registry.Tag)) |t| {
        const want = registry.deprecatedInV2(t);
        for (registry.Mod(t).packs.aliases) |own| {
            var matched = false;
            for (aliases) |a| {
                if (std.mem.eql(u8, a.repo, own.repo)) {
                    try std.testing.expectEqual(want, a.deprecated_in_v2);
                    matched = true;
                }
            }
            try std.testing.expect(matched);
        }
    }
}

test "smallerPack: a published pack knows whether a smaller pack of its model exists, and a pack it does not list is unknown" {
    if (comptime @hasField(registry.Tag, "qwen4")) {
        try std.testing.expectEqual(@as(?bool, false), smallerPack("/models/Qwen3.8-Flash-Next-Sushi-STQ-2bpw"));
        try std.testing.expectEqual(@as(?bool, true), smallerPack("/models/Qwen3.8-Flash-Next-Sushi-STQ-2.75bpw"));
        try std.testing.expectEqual(@as(?bool, false), smallerPack("/models/Qwen4-35B-A3B-Sushi-STQ-2.25bpw"));
        try std.testing.expectEqual(@as(?bool, true), smallerPack("/models/Qwen4-35B-A3B-Sushi-STQ-3bpw"));
        try std.testing.expectEqual(@as(?bool, true), smallerPack("/models/Qwen4-35B-A3B-Sushi-STQ-4bpw"));
    }
    if (comptime @hasField(registry.Tag, "dsv41")) {
        try std.testing.expectEqual(@as(?bool, false), smallerPack("/models/DeepSeek-V4.1-Flash-1214-Sushi-STQ-1.75bpw/"));
        try std.testing.expectEqual(@as(?bool, true), smallerPack("DeepSeek-V4.1-Flash-1214-Sushi-STQ-2.7bpw"));
    }
    if (comptime @hasField(registry.Tag, "hy4flash")) {
        try std.testing.expectEqual(@as(?bool, false), smallerPack("/models/Hy4-Flash-Sushi-STQ-2.25bpw"));
        try std.testing.expectEqual(@as(?bool, true), smallerPack("/models/Hy4-Flash-Sushi-STQ-4bpw"));
    }
    if (comptime @hasField(registry.Tag, "mistral5")) {
        try std.testing.expectEqual(@as(?bool, false), smallerPack("beamster/NemoChonk-Nano-95B-A7B-Preview-Sushi-STQ-2bpw"));
        try std.testing.expectEqual(@as(?bool, true), smallerPack("beamster/NemoChonk-Nano-95B-A7B-Preview-Sushi"));
        try std.testing.expectEqual(@as(?bool, false), smallerPack("beamster/NemoChonk-Flash-422B-A24B-Preview-Sushi-STQ-2.4bpw"));
        try std.testing.expectEqual(@as(?bool, true), smallerPack("beamster/NemoChonk-Flash-422B-A24B-Preview-Sushi"));
    }
    try std.testing.expectEqual(@as(?bool, null), smallerPack("/models/My-Own-Quant"));
}

// ============================================================================
// Admission & expert-stream traits (folded from src/arch/admission.zig)
// ============================================================================

pub const ExpertStreamTraits = struct {
    /// This pack has no streamable layout even if the architecture normally streams.
    resident_only: bool = false,
    /// `--drop-expert` is accepted.
    drop_expert: bool = false,
    /// `--ssd-prefetch` is accepted: the arch has an expert prefetcher.
    prefetch: bool = false,
    /// The expert slabs are read tile-major.
    tile_major: bool = false,
    /// The routed experts are STQ rate groups.
    stq_experts: bool = false,
    /// The router takes `--expert-cache-bias` on the experts it streams.
    cache_bias: bool = false,
    /// The router samples decode-width score gaps for `--expert-cache-bias auto` calibration.
    cache_bias_auto: bool = false,
    /// `--record-expert-usage` counts every route of this pack: each streamed and resident layer reports its picks.
    usage_record: bool = false,
    /// `--expert-usage-ranking` and `--expert-usage-allround` rank this pack's warm preload (rate-grouped layers).
    usage_ranking: bool = false,
};

/// Bytes a load keeps resident beside the trunk that only the arch knows of, streamed or resident; 0 where it has none.
pub fn residentExtra(config: *const model.ModelConfig) u64 {
    const s = of(config) orelse return 0;
    return switch (s) {
        inline else => |c, t| if (@hasDecl(registry.Mod(t), "residentExtra")) registry.Mod(t).residentExtra(c) else 0,
    };
}

/// Whether a streamed pack of `config`'s arch at `layout` keeps its MTP head resident and verifies on the streamed
/// decode path (an arch's `streamed_mtp_head.supported`).
pub fn streamedMtpHead(config: *const model.ModelConfig, layout: expert_quant.Layout) bool {
    const tag = tagOf(config) orelse return false;
    return switch (tag) {
        inline else => |t| if (@hasDecl(registry.Mod(t), "streamed_mtp_head")) registry.Mod(t).streamed_mtp_head.supported(layout) else false,
    };
}

/// What the load refusal says a streamed MTP head needs: the `streamed_mtp_head.phrase` of every built arch that has one.
pub const mtp_unsupported = blk: {
    var text: []const u8 = "MTP under expert streaming needs --mtp on ";
    var first = true;
    for (gate_order) |t| {
        if (@hasDecl(registry.Mod(t), "streamed_mtp_head")) {
            text = text ++ (if (first) "" else " or ") ++ registry.Mod(t).streamed_mtp_head.phrase;
            first = false;
        }
    }
    break :blk text;
};

/// A config no enabled arch claims streams plain, with no drop.
pub fn expertStream(config: *const model.ModelConfig) ExpertStreamTraits {
    const s = of(config) orelse return .{};
    return switch (s) {
        inline else => |c, t| registry.Mod(t).expertStream(c),
    };
}

/// Native router-unit penalties for `low | medium | high | max` on `config`'s architecture; null where unsupported.
pub fn cacheBiasScale(config: *const model.ModelConfig) ?model_settings.CacheBiasScale {
    const tag = tagOf(config) orelse return null;
    return switch (tag) {
        inline else => |t| if (@hasDecl(registry.Mod(t), "cache_bias_scale")) registry.Mod(t).cache_bias_scale else null,
    };
}

test "a streamed MTP head is an arch's own declaration, and the refusal names the archs that have one" {
    if (registry.ofModelType("qwen4_exp") != null) {
        const q = model.ModelConfig{ .model_type = "qwen4_exp" };
        try std.testing.expect(streamedMtpHead(&q, .exl3_k4));
        try std.testing.expect(!streamedMtpHead(&q, .bf16_fused));
    }
    if (registry.ofModelType("deepseek_v41") != null) {
        const d = model.ModelConfig{ .model_type = "deepseek_v41" };
        try std.testing.expect(streamedMtpHead(&d, .mxfp4_w123));
        try std.testing.expect(streamedMtpHead(&d, .exl3_k4));
        try std.testing.expect(!streamedMtpHead(&d, .mxfp4_individual));
    }
    if (registry.ofModelType("step5_vl") != null) {
        const s5 = model.ModelConfig{ .model_type = "step5_vl" };
        try std.testing.expect(streamedMtpHead(&s5, .bf16_split));
        try std.testing.expect(streamedMtpHead(&s5, .exl3_k4));
        try std.testing.expect(!streamedMtpHead(&s5, .mxfp4_w123));
    }
    const m = model.ModelConfig{ .model_type = "mimo_v2" };
    try std.testing.expect(!streamedMtpHead(&m, .exl3_k4));
    if (registry.ofModelType("qwen4_exp") != null and registry.ofModelType("deepseek_v41") != null and registry.ofModelType("hy_v4_flash") != null and registry.ofModelType("step5_vl") != null) {
        const expected = if (registry.ofModelType("mistral5") != null)
            "MTP under expert streaming needs --mtp on a Sushi EXL3 Qwen3.8-Flash-Next pack or DeepSeek-V4.1-Flash or a Hy4-Flash pack that ships DFly2 or a Step-5 pack that ships MTP or a Mistral 5 pack that ships MTP"
        else
            "MTP under expert streaming needs --mtp on a Sushi EXL3 Qwen3.8-Flash-Next pack or DeepSeek-V4.1-Flash or a Hy4-Flash pack that ships DFly2 or a Step-5 pack that ships MTP";
        try std.testing.expectEqualStrings(expected, mtp_unsupported);
    }
}

test "expert-stream traits per model type and layout" {
    const T = ExpertStreamTraits;
    const rows = [_]struct { model_type: []const u8, layout: @TypeOf(@as(model.ModelConfig, .{}).expert_layout), want: T }{
        .{ .model_type = "deepseek_v41", .layout = .exl3_k4, .want = .{ .drop_expert = true, .prefetch = true, .tile_major = true, .cache_bias = true, .cache_bias_auto = true, .usage_record = true, .usage_ranking = true } },
        .{ .model_type = "deepseek_v41", .layout = .mxfp4_w123, .want = .{ .drop_expert = true, .prefetch = true, .tile_major = false, .cache_bias = false } },
        .{ .model_type = "hy_v4_flash", .layout = .exl3_k4, .want = .{ .prefetch = true, .stq_experts = true, .tile_major = true, .cache_bias = true } },
        .{ .model_type = "hy_v4_flash", .layout = .bf16_fused, .want = .{ .prefetch = true, .cache_bias = false } },
        .{ .model_type = "step5_vl", .layout = .exl3_k4, .want = .{ .prefetch = true, .stq_experts = true, .tile_major = true, .cache_bias = true } },
        .{ .model_type = "step5_vl", .layout = .bf16_split, .want = .{ .prefetch = true, .cache_bias = true } },
        .{ .model_type = "glm5_next", .layout = .exl3_k4, .want = .{} },
        .{ .model_type = "qwen4_exp", .layout = .exl3_k4, .want = .{ .drop_expert = true, .stq_experts = true, .cache_bias = true, .cache_bias_auto = true, .usage_ranking = true } },
        .{ .model_type = "qwen4_exp", .layout = .bf16_fused, .want = .{ .cache_bias = true, .cache_bias_auto = true } },
        .{ .model_type = "qwen4_moe", .layout = .exl3_k4, .want = .{ .drop_expert = true, .stq_experts = true, .cache_bias = true, .cache_bias_auto = true, .usage_ranking = true } },
        .{ .model_type = "qwen4_moe", .layout = .quantized_split, .want = .{ .drop_expert = true, .stq_experts = true, .cache_bias = true, .cache_bias_auto = true } },
        .{ .model_type = "qwen4_moe", .layout = .bf16_fused, .want = .{ .cache_bias = true, .cache_bias_auto = true } },
        .{ .model_type = "mistral5", .layout = .mxfp4_w12, .want = .{ .cache_bias = true, .cache_bias_auto = true } },
        .{ .model_type = "mimo_v2", .layout = .exl3_k4, .want = .{} },
        .{ .model_type = "mistral", .layout = .exl3_k4, .want = .{} },
    };
    for (rows) |r| {
        const claimed = registry.ofModelType(r.model_type) != null or !model.isServedArch(r.model_type);
        if (!claimed) continue;
        var config = model.ModelConfig{ .model_type = r.model_type, .expert_layout = r.layout };
        try std.testing.expectEqual(r.want, expertStream(&config));
        if (r.want.cache_bias) {
            const scale = cacheBiasScale(&config) orelse return error.TestUnexpectedResult;
            try std.testing.expect(scale.low > 0 and scale.low < scale.medium and scale.medium < scale.high and scale.high < scale.max and scale.max <= model_settings.expert_cache_bias_max);
        }
    }
    for ([_][]const u8{ "glm5_next", "mimo_v2", "mistral" }) |mt| {
        if (registry.ofModelType(mt) == null and model.isServedArch(mt)) continue;
        var config = model.ModelConfig{ .model_type = mt };
        try std.testing.expect(cacheBiasScale(&config) == null);
    }
}

// ============================================================================
// Kernel-sizing & diagnostic hooks (folded from src/arch/kernels.zig, typed via KernelTraits)
// ============================================================================

/// Whether a batched step of `seq_len` rows gathers only the selected KV blocks.
pub fn batchedGatherOn(config: *const model.ModelConfig, seq_len: c_int) bool {
    return if (traits.kernelsFor(config).batched_gather_on) |f| f(seq_len) else false;
}

/// The KV length a batched step of `seq_len` rows needs before it gathers.
pub fn batchedGatherFloor(config: *const model.ModelConfig, seq_len: c_int, quantized: bool) c_int {
    return if (traits.kernelsFor(config).batched_gather_floor) |f| f(seq_len, quantized) else 0;
}

/// Whether the indexer's block scores fuse into the selection, so a slot holds no score bank.
pub fn scoreFusedFor(config: *const model.ModelConfig, batch: c_int, n_idx: c_int, idx_hd: c_int) bool {
    return if (traits.kernelsFor(config).score_fused_for) |f| f(batch, n_idx, idx_hd) else false;
}

/// The stand-ins of the built arch that reads them; none where no built arch does.
pub inline fn moeStandin() MoeStandin {
    inline for (comptime std.enums.values(registry.Tag)) |t| {
        if (comptime registry.Mod(t).kernel_traits.moe_standin) |f| return f();
    }
    return .{};
}

/// The shared-expert fold ran for the first time: the arch that folds says so in the log.
pub fn sharedFoldEngaged() void {
    inline for (comptime std.enums.values(registry.Tag)) |t| {
        if (comptime registry.Mod(t).kernel_traits.shared_fold_engaged) |f| f();
    }
}

/// A diagnostic env switch of a built arch is armed: the round-cost table is not persisted from such a run.
pub fn diagArmed() bool {
    inline for (comptime std.enums.values(registry.Tag)) |t| {
        if (comptime registry.Mod(t).kernel_traits.diag_armed) |f| if (f()) return true;
    }
    return false;
}

/// Every built arch's lazily cached env reads, resolved on the main thread before other threads exist.
pub fn warmEnvCaches() void {
    inline for (comptime std.enums.values(registry.Tag)) |t| {
        if (comptime registry.Mod(t).kernel_traits.warm_env_caches) |f| f();
    }
}
