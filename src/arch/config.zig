//! The config side of the arch seam: the arch a parsed config carries, each arch's parse, and what a config states
//! about its arch without loading it. An arch declares its part in the `slot:config` lines of its `arch.zig`.
const std = @import("std");
const model = @import("../model.zig");
const model_weights = @import("../model_weights.zig");
const registry = @import("registry.zig");

pub const Tag = registry.Tag;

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
pub const ExpertSource = enum { none, language_model_banks, flat_banks, individual_source, mxfp4_w123, fused_banks, split_bf16_banks };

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
    /// Single-turn image-to-SVG specialist: advertises `"svg_trace"` (omitting `"chat"`/`"tool_use"`/`"json_schema"`).
    svg_trace_specialist: bool = false,
    /// Disables prefix caching for unique one-shot media prefixes that never reuse KV state.
    disable_prefix_cache: bool = false,
    /// Relaxes `TailGuard`'s fuzzy Tier 3 diversity check (keeping exact-cycle aborts) for dense structured syntax like SVG paths.
    relax_tail_guard_fuzzy: bool = false,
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
    if (f.exclusive_decode_of) |of| return of(config);
    return f.exclusive_decode;
}

/// Whether `config`'s arch declares `bill.ledgerTerms` (static-bill ledger arch).
pub fn hasLedgerTerms(config: *const model.ModelConfig) bool {
    const tag = tagOf(config) orelse return false;
    return switch (tag) {
        inline else => |t| @hasDecl(registry.Mod(t).bill, "ledgerTerms"),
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

/// The arch's `Facts.interleave_chunk`; 0 for an unclaimed config.
pub fn interleaveChunk(config: *const model.ModelConfig) u32 {
    return if (facts(config)) |f| f.interleave_chunk else 0;
}

/// The widest chunk a static-bill load of the config's arch fixes when no bound names its max.
pub fn staticChunkDefault(config: *const model.ModelConfig) u32 {
    const f = facts(config) orelse return 0;
    return if (f.static_chunk_default != 0) f.static_chunk_default else f.static_chunk_max;
}

/// The model types whose loads are on the static bill, for the refusal of their flags elsewhere.
pub const static_bill_types = blk: {
    var out: []const u8 = "";
    for (std.meta.tags(Tag)) |t| if (registry.Mod(t).config_facts.static_chunk_max != 0) {
        out = out ++ (if (out.len == 0) "" else ", ") ++ registry.Mod(t).model_types[0];
    };
    break :blk out;
};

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

/// Composite config.json arch claim: lets an arch claim checkpoints whose top-level `model_type` is shared with
/// another family (e.g. `deepseek_vl_v2` with `use_mla: false` + `deeplip_b_l`) via `Chat(tag).claimsConfigJson(root)`.
pub fn tagOfConfigJson(root: std.json.ObjectMap) ?Tag {
    inline for (comptime std.enums.values(Tag)) |tag| {
        const face = registry.Chat(tag);
        if (@hasDecl(face, "claimsConfigJson") and face.claimsConfigJson(root)) return tag;
    }
    return null;
}

/// Canonical static `model_type` for a config.json claimed via `tagOfConfigJson`, or null when none claims it.
pub fn claimedTypeFromJson(root: std.json.ObjectMap) ?[]const u8 {
    const tag = tagOfConfigJson(root) orelse return null;
    return switch (tag) {
        inline else => |t| registry.Mod(t).model_types[0],
    };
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
