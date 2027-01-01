//! Generic comptime builder turning an architecture's `(Mod, Chat, loop_catalog)` modules
//! into a type-erased `vtable.ArchVTable`.
//!
//! Zero concrete architecture imports: invoked by `src/arch/registry.zig` in Wave 2C-1
//! and by each per-arch `src/<arch>/unit.zig` in Wave 2C-2.
const std = @import("std");
const build_options = @import("build_options");
const err_name = @import("../err_name.zig");
const io_util = @import("../io_util.zig");
const meta = @import("meta.zig");
const handles = @import("handles.zig");
const config_types = @import("config_types.zig");
const sched_abi = @import("sched_abi.zig");
const traits = @import("traits.zig");
const vtable = @import("vtable.zig");
const arch_handle = @import("handle.zig");

const ablation = @import("../ablation.zig");
const catalog_mod = @import("../checkpoint_catalog.zig");
const chat = @import("../chat_types.zig");
const expert_bias_contract = @import("../expert_bias/contract.zig");
const generate_types = @import("../generate_types.zig");
const hidden_capture = @import("../hidden_capture.zig");
const kld_abi = @import("../kld_abi.zig");
const kld = @import("../kld_types.zig");
const kv_disk_types = @import("../kv_disk_types.zig");
const kv_quant_config = @import("../kv_quant_config.zig");
const loop_spec = @import("../loop_spec.zig");
const mlx = @import("../tensor.zig");
const mlx_pages = @import("../tensor_pages.zig");
const model = @import("../model.zig");
const model_weights = @import("../model_weights.zig");
const model_weights_types = @import("../model_weights_types.zig");
const mrope = @import("../mrope.zig");
const mtp_types = @import("../mtp_types.zig");
const pc_abi = @import("../prefix_cache_abi.zig");
const sampler_types = @import("../sampler_types.zig");
const spec_kind = @import("../spec_kind.zig");
const spec_types = @import("../spec_types.zig");
const ssm_cache = @import("../ssm_cache.zig");
const tokenizer_mod = @import("../text_chat.zig").tokenizer;
const tokenizer_types = @import("../text/tokenizer_types.zig");
const tp_contract = @import("../tp/contract.zig");
const tp_shard = @import("../tp/shard_spec.zig");
const tp_slice = @import("../tp/slice_plan.zig");
const trunk = @import("../trunk.zig");
const trunk_types = @import("../trunk_types.zig");

const Trunk = trunk.Trunk;
const TrunkOpaque = trunk_types.TrunkOpaque;
const ForwardCtx = trunk_types.ForwardCtx;
const ModelConfig = model.ModelConfig;
const KVCache = trunk_types.KVCache;
const KVQuantConfig = kv_quant_config.KVQuantConfig;

fn adapt(comptime DstFnPtr: type, comptime f: anytype) DstFnPtr {
    return traits.adaptFn(DstFnPtr, f);
}

/// Builds the complete `ArchVTable` for `tag` from its concrete `Mod` and `loop_catalog`.
pub fn build(
    comptime tag: meta.Tag,
    comptime Mod: type,
    comptime loop_catalog: []const loop_spec.CatalogEntry,
) vtable.ArchVTable {
    return buildImpl(tag, Mod, loop_catalog, false);
}

/// Builds a CPU-only host `ArchVTable` for `test-host-bills` and `test-host-core`: keeps all
/// metadata, billing, config, flags, traits, prefix/media/sched policy, kv-offload, and
/// memory-bill hooks while omitting GPU forward/load/plan/drafter/offline codegen.
pub fn buildHost(
    comptime tag: meta.Tag,
    comptime Mod: type,
    comptime loop_catalog: []const loop_spec.CatalogEntry,
) vtable.ArchVTable {
    return buildImpl(tag, Mod, loop_catalog, true);
}

fn hostStubInit(_: std.Io, _: std.mem.Allocator, _: ModelConfig, _: *model_weights_types.WeightsOpaque, _: mlx.mlx_stream, _: *TrunkOpaque) err_name.Result(void) {
    unreachable;
}
fn hostStubDeinit(_: *TrunkOpaque) void {
    unreachable;
}
fn hostStubResetCache(_: *TrunkOpaque) err_name.Result(void) {
    unreachable;
}
fn hostStubWarmup(_: *TrunkOpaque) err_name.Result(void) {
    unreachable;
}
fn hostStubForward(_: *TrunkOpaque, _: *ForwardCtx, _: mlx.mlx_array) err_name.Result(mlx.mlx_array) {
    unreachable;
}
fn hostStubLmHead(_: *TrunkOpaque, _: mlx.mlx_array) err_name.Result(mlx.mlx_array) {
    unreachable;
}
fn hostStubOwnsDecode(_: *TrunkOpaque) bool {
    return false;
}
fn hostStubCmdRun(_: std.mem.Allocator, _: std.Io, _: []const []const u8) err_name.Result(void) {
    unreachable;
}

fn buildImpl(
    comptime tag: meta.Tag,
    comptime Mod: type,
    comptime loop_catalog: []const loop_spec.CatalogEntry,
    comptime host_only: bool,
) vtable.ArchVTable {
    comptime if (!host_only) validateContracts(tag, Mod);
    return .{
        .tag = tag,
        .name = @tagName(tag),
        .model_types = &Mod.model_types,
        .config_types = &Mod.config_types,
        .discovery_types = &Mod.discovery_types,
        .host_sized_plan = @hasDecl(Mod, "host_sized_plan") and Mod.host_sized_plan,
        .loop_catalog = loop_catalog,
        .config = buildConfig(Mod, host_only),
        .flags = buildFlags(Mod, host_only),
        .billing = Mod.billing_traits,
        .kernels = Mod.kernel_traits,
        .runtime = if (host_only) .{
            .init = &hostStubInit,
            .deinit = &hostStubDeinit,
            .reset_cache = &hostStubResetCache,
            .warmup = &hostStubWarmup,
            .forward = &hostStubForward,
            .lm_head_for_draft = &hostStubLmHead,
            .owns_module_decode_state = &hostStubOwnsDecode,
        } else Mod.runtime_traits,
        .state = if (host_only) buildStateHost(tag, Mod) else buildState(tag, Mod),
        .prefix = buildPrefix(tag, Mod, host_only),
        .drafter = if (host_only) buildDrafterHost(tag, Mod) else buildDrafter(tag, Mod),
        .spec_rounds = if (host_only) .{} else Mod.spec_round_traits,
        .media = buildMedia(tag, Mod, host_only),
        .sched = buildSched(Mod, host_only),
        .kv_offload = buildKvOffload(Mod),
        .memory_bill = buildMemoryBill(Mod),
        .offline = if (host_only) buildOfflineHost(Mod) else buildOffline(Mod),
    };
}

fn validateContracts(comptime tag: meta.Tag, comptime Mod: type) void {
    // Cooler contract checks (previously in `arch/config.zig`).
    if (!@hasDecl(Mod, "cooler_contract")) @compileError(@tagName(tag) ++ " is on Sushi Cooler without cooler_contract");
    if (@hasDecl(Mod, "drafter")) for (Mod.drafter.kinds) |k| {
        for ([_][]const u8{ "specTokens", "specTokensWith" }) |decl| {
            if (!@hasDecl(Mod.cooler_contract, decl)) @compileError(@tagName(tag) ++ " serves " ++ @tagName(k) ++ " drafts on Sushi Cooler without cooler_contract." ++ decl);
        }
    };
    if (!@hasDecl(Mod.sched, "coolerRows")) @compileError(@tagName(tag) ++ " is on Sushi Cooler without sched.coolerRows");

    // Spec round contract checks (previously in `arch/spec_dispatch.zig`).
    const st = Mod.spec_traits;
    const rt = Mod.spec_round_traits;
    const has_rounds = if (st.head_kind) |hk| hk.blockDrafter() or st.uses_drafter_rounds else false;
    if (rt.next_drafter_round != null or rt.drafter_resume_after_forced != null) {
        if (!has_rounds) @compileError(@tagName(tag) ++ "'s spec_round_traits declares drafter rounds but spec_traits does not opt in");
    }

    // Prefix contract checks (previously in `arch/prefix.zig`).
    const pt = Mod.prefix_traits;
    const owns_state = Mod.PrefixTypes.State != void;
    const facts = if (@hasDecl(Mod, "config_facts")) Mod.config_facts else config_types.Facts{};
    if (owns_state) {
        if (pt.reset == null) @compileError(@tagName(tag) ++ " declares prefix_traits State without reset");
        if (pt.restore_disk == null) @compileError(@tagName(tag) ++ " declares prefix_traits State without restore_disk");
        if (pt.restore_entry == null) @compileError(@tagName(tag) ++ " declares prefix_traits State without restore_entry");
        if (pt.state_digest == null) @compileError(@tagName(tag) ++ " declares prefix_traits State without state_digest");
    }
    if (owns_state and pt.set_disk_grown_spec != null) {
        if (!facts.state_beside_kv) @compileError(@tagName(tag) ++ " declares State + set_disk_grown_spec without config_facts.state_beside_kv = true");
        if (pt.disk_checkpoint_cap == null or pt.disk_checkpoint_cap.? < 64)
            @compileError(@tagName(tag) ++ " declares State + set_disk_grown_spec without prefix_traits.disk_checkpoint_cap >= 64");
    }
    if (pt.ram_backing != null and !(facts.ssd_first_capable or facts.long_ctx_gated)) {
        @compileError(@tagName(tag) ++ " declares prefix_traits.ram_backing without ssd_first_capable or long_ctx_gated");
    }

    // Runtime TP follower hooks require the full sealed TP contract.
    if (Mod.runtime_traits.follow_loop != null or Mod.runtime_traits.load_follow_until_warm_done != null) {
        if (!@hasDecl(Mod, "TpModelSpec") or !@hasDecl(Mod, "tp_arch_token") or
            !@hasDecl(Mod, "tpShardSpec") or !@hasDecl(Mod, "tpConfigDigest"))
        {
            @compileError(@tagName(tag) ++ " wires TP follower runtime hooks without full sealed TP contract");
        }
    }
}

fn validateTpContract(comptime Mod: type) void {
    const has_follow_hook = @hasDecl(Mod, "followLoop") or (@hasDecl(Mod, "load") and @hasDecl(Mod.load, "followUntilWarmDone"));
    const declares_tp = @hasDecl(Mod, "tpShardSpec") or @hasDecl(Mod, "tpSlicePlan") or
        @hasDecl(Mod, "tpConfigDigest") or @hasDecl(Mod, "tp_arch_token") or
        @hasDecl(Mod, "TpModelSpec") or has_follow_hook;
    if (!declares_tp) return;
    if (!@hasDecl(Mod, "TpModelSpec"))
        @compileError(@typeName(Mod) ++ " declares TP hooks without `pub const TpModelSpec`");
    if (!@hasDecl(Mod, "tp_arch_token"))
        @compileError(@typeName(Mod) ++ " declares TP hooks without `pub const tp_arch_token = tp.contract.bindModel(TpModelSpec)`");
    tp_contract.verifyBound(Mod.TpModelSpec, Mod.tp_arch_token);
    if (!@hasDecl(Mod, "tpShardSpec"))
        @compileError(@typeName(Mod) ++ " declares TP contract without `pub fn tpShardSpec`");
    if (!@hasDecl(Mod, "tpConfigDigest"))
        @compileError(@typeName(Mod) ++ " declares TP contract without `pub fn tpConfigDigest`");
}

fn validateExpertBiasContract(comptime Mod: type) void {
    const declares_bias = @hasDecl(Mod, "cache_bias_scale") or
        @hasDecl(Mod, "ExpertBiasSpec") or
        @hasDecl(Mod, "expert_bias_token");
    if (!declares_bias) return;
    if (!@hasDecl(Mod, "ExpertBiasSpec"))
        @compileError(@typeName(Mod) ++ " declares expert-cache-bias without `pub const ExpertBiasSpec`");
    if (!@hasDecl(Mod, "expert_bias_token"))
        @compileError(@typeName(Mod) ++ " declares expert-cache-bias without `pub const expert_bias_token = expert_bias.contract.bindModel(ExpertBiasSpec)`");
    if (!@hasDecl(Mod, "cache_bias_scale"))
        @compileError(@typeName(Mod) ++ " declares expert-cache-bias without `pub const cache_bias_scale`");
    expert_bias_contract.verifyBound(Mod.ExpertBiasSpec, Mod.expert_bias_token);
    if (!std.meta.eql(Mod.cache_bias_scale, Mod.expert_bias_token.preset_scale))
        @compileError(@typeName(Mod) ++ ": `cache_bias_scale` must match `ExpertBiasSpec.descriptor.preset_scale`");
}

fn buildConfig(comptime Mod: type, comptime host_only: bool) vtable.ConfigVTable {
    _ = host_only;
    comptime validateTpContract(Mod);
    comptime validateExpertBiasContract(Mod);
    return .{
        .facts = if (@hasDecl(Mod, "config_facts")) Mod.config_facts else .{},
        .aliases = if (@hasDecl(Mod, "packs") and @hasDecl(Mod.packs, "aliases")) &Mod.packs.aliases else &.{},
        .pack_layout = if (@hasDecl(Mod, "pack_layout")) Mod.pack_layout else .{},
        .repack = if (@hasDecl(Mod, "repack")) Mod.repack else null,
        .per_layer_rope_theta = @hasDecl(Mod, "per_layer_rope_theta") and Mod.per_layer_rope_theta,
        .has_draft_rerank = @hasDecl(Mod, "State") and @hasDecl(Mod.State, "buildDraftRerank"),
        .has_cooler_gap = @hasDecl(Mod, "coolerGap"),
        .cache_bias_scale = if (@hasDecl(Mod, "cache_bias_scale")) Mod.cache_bias_scale else null,
        .expert_bias_token = if (@hasDecl(Mod, "expert_bias_token")) Mod.expert_bias_token else null,
        .router_score_kind = if (@hasDecl(Mod, "ExpertBiasSpec")) &Mod.ExpertBiasSpec.routerScoreKind else null,
        .serve_defaults = if (@hasDecl(Mod, "serveDefaults")) Mod.serveDefaults(model.ServeDefaults) else .{},
        .release_config = if (@hasDecl(Mod, "release_config")) Mod.release_config else null,
        .cooler_gap = if (@hasDecl(Mod, "coolerGap")) &Mod.coolerGap else null,
        .expert_pool_bytes = if (@hasDecl(Mod, "expertPoolBytes")) &Mod.expertPoolBytes else null,
        .expert_keeps_scales = if (@hasDecl(Mod, "expertKeepsScales")) &Mod.expertKeepsScales else null,
        .snapshot_backoff = if (@hasDecl(Mod, "snapshotBackoff")) &Mod.snapshotBackoff else null,
        .parse_config = &struct {
            fn call(cfg: *ModelConfig, root: std.json.ObjectMap, cfg_obj: std.json.ObjectMap) err_name.Result(void) {
                return .from(Mod.parseConfig(cfg, root, cfg_obj));
            }
        }.call,
        .parse_dir = if (@hasDecl(Mod, "parseDir")) adapt(*const fn (*ModelConfig, std.mem.Allocator, []const u8) err_name.Result(void), Mod.parseDir) else null,
        .adopt_layout = if (@hasDecl(Mod, "adoptLayout")) &Mod.adoptLayout else null,
        .adopt_plan = if (@hasDecl(Mod, "adoptPlan")) &Mod.adoptPlan else null,
        .adopt_loaded = if (@hasDecl(Mod, "adoptLoaded")) &Mod.adoptLoaded else null,
        .sampling_defaults = if (@hasDecl(Mod, "samplingDefaults")) &struct {
            fn call(cfg: *ModelConfig) void {
                Mod.samplingDefaults(cfg);
            }
        }.call else null,
        .cache_layout_namespace = if (@hasDecl(Mod, "cacheLayoutNamespace")) &Mod.cacheLayoutNamespace else null,
        .kv_bytes_per_token = if (@hasDecl(Mod, "kvBytesPerToken")) &Mod.kvBytesPerToken else null,
        .drafter_on = if (@hasDecl(Mod, "drafterOn")) &Mod.drafterOn else null,
        .streamed_resident_split = if (@hasDecl(Mod, "streamedResidentSplit")) adapt(*const fn (std.Io, std.mem.Allocator, []const u8, *const ModelConfig) err_name.Result(?model_weights.ResidentSplit), Mod.streamedResidentSplit) else null,
        .trailing_pack_layers = if (@hasDecl(Mod, "trailingPackLayers")) &Mod.trailingPackLayers else null,
        .resident_extra = if (@hasDecl(Mod, "residentExtra")) &Mod.residentExtra else null,
        .streamed_mtp_supported = if (@hasDecl(Mod, "streamed_mtp_head")) &Mod.streamed_mtp_head.supported else null,
        .expert_stream = &Mod.expertStream,
        .tp_arch_token = if (@hasDecl(Mod, "tp_arch_token")) Mod.tp_arch_token else null,
        .tp_shard_spec = if (@hasDecl(Mod, "tpShardSpec")) adapt(*const fn (*const ModelConfig, u32, u32) err_name.Result(?tp_shard.TpShardSpec), Mod.tpShardSpec) else null,
        .tp_slice_plan = if (@hasDecl(Mod, "tpSlicePlan")) adapt(*const fn (*const ModelConfig, u32, u32) err_name.Result(?tp_slice.SlicePlan), Mod.tpSlicePlan) else null,
        .tp_config_digest = if (@hasDecl(Mod, "tpConfigDigest")) &Mod.tpConfigDigest else null,
        .release_own = if (build_options.test_seams and @hasDecl(Mod, "releaseOwn")) &struct {
            fn call(dst: *handles.OwnConfigBox) err_name.Result(void) {
                const val = Mod.releaseOwn() catch |e| return .fail(e);
                dst.set(val);
                return .of({});
            }
        }.call else null,
        .release_stq_for_test = if (build_options.test_seams and @hasDecl(Mod, "releaseStqForTest")) &struct {
            fn call(dst: *handles.OwnConfigBox) err_name.Result(void) {
                const val = Mod.releaseStqForTest() catch |e| return .fail(e);
                dst.set(val);
                return .of({});
            }
        }.call else null,
    };
}

fn buildFlags(comptime Mod: type, comptime host_only: bool) vtable.FlagsVTable {
    const F = Mod.flags;
    return .{
        .options = if (@hasDecl(F, "options")) &F.options else &.{},
        .help = if (@hasDecl(F, "help")) &F.help else &.{},
        .think_rank = if (@hasDecl(F, "think_rank")) F.think_rank else null,
        .think_help = if (@hasDecl(F, "think_help")) F.think_help else null,
        .think_refusal = if (@hasDecl(F, "think_refusal")) F.think_refusal else null,
        .supports_loop = @hasDecl(F, "supports_loop") and F.supports_loop,
        .supports_loop_exit = @hasDecl(F, "supports_loop") and F.supports_loop and @hasDecl(F, "supports_loop_exit") and F.supports_loop_exit,
        .default_loop_depth = if (@hasDecl(F, "supports_loop") and F.supports_loop and @hasDecl(F, "default_loop_depth")) F.default_loop_depth else 0,
        .default_loop_cd_omega = if (@hasDecl(F, "supports_loop") and F.supports_loop and @hasDecl(F, "default_loop_cd_omega")) F.default_loop_cd_omega else 0,
        .probe_loop = if (@hasDecl(F, "probeLoop")) adapt(*const fn (std.Io, *ModelConfig, []const u8, bool) void, F.probeLoop) else null,
        .supports_lora = @hasDecl(F, "supports_lora") and F.supports_lora,
        .supports_mtp_lora = @hasDecl(F, "supports_mtp_lora") and F.supports_mtp_lora,
        .probe_lora = if (@hasDecl(F, "probeLora")) adapt(*const fn (std.Io, *ModelConfig, []const u8, bool) void, F.probeLora) else null,
        .cache_geometry = if (@hasDecl(F, "cacheGeometry")) &F.cacheGeometry else null,
        .engram_kind = if (@hasDecl(F, "engramKind")) &F.engramKind else null,
        .refusal = if (@hasDecl(F, "refusal")) &F.refusal else null,
        .mtp_depth_cap = if (@hasDecl(F, "mtpDepthCap")) &F.mtpDepthCap else null,
        .kv_format = if (@hasDecl(F, "kvFormat")) &F.kvFormat else null,
        .configure_kv = if (@hasDecl(F, "configureKv")) &F.configureKv else null,
        .kv_quant_choices = if (@hasDecl(F, "kv_quant_choices")) &F.kv_quant_choices else &.{},
        .settings_kv_quant_ignored = if (@hasDecl(F, "settings_kv_quant_ignored")) F.settings_kv_quant_ignored else null,
        .mtp_off_line = if (@hasDecl(F, "mtp_off_line")) F.mtp_off_line else null,
        .kv_quant_request_refusal = if (@hasDecl(F, "kvQuantRequestRefusal")) &F.kvQuantRequestRefusal else null,
        .command = if (@hasDecl(F, "command")) .{
            .name = F.command.name,
            .runs_gpu = F.command.runs_gpu,
            .run = if (host_only) &hostStubCmdRun else adapt(*const fn (std.mem.Allocator, std.Io, []const []const u8) err_name.Result(void), F.command.run),
        } else null,
    };
}

fn hasDecl(comptime T: type, comptime name: []const u8) bool {
    return T != void and @hasDecl(T, name);
}

pub fn buildStateHost(comptime tag: meta.Tag, comptime Mod: type) vtable.StateVTable {
    comptime if (!@import("builtin").is_test) @compileError("vtable_builder.buildStateHost is host-test-only");
    const C = if (@hasDecl(Mod, "Ctx")) Mod.Ctx else void;
    const keeps_req = C != void and @hasField(C, "request");

    return .{
        .mrope_of = if (hasDecl(C, "mrope")) &struct {
            fn call(box: *const handles.CtxBox) ?mrope.PositionContext {
                const c = box.get(C) orelse return null;
                return c.mrope();
            }
        }.call else null,
        .set_layer_capture = if (hasDecl(C, "setLayerCapture")) &struct {
            fn call(box: *handles.CtxBox, input: ?mlx.mlx_array, skip_ple: bool) void {
                box.ensure(tag, C).setLayerCapture(input, skip_ple);
            }
        }.call else null,
        .set_mrope = if (hasDecl(C, "setMrope")) &struct {
            fn call(box: *handles.CtxBox, pos: ?[]const i32, total: usize, delta: i32) void {
                box.ensure(tag, C).setMrope(pos, total, delta);
            }
        }.call else null,
        .set_verify_rows = if (hasDecl(C, "setVerifyRows")) &struct {
            fn call(box: *handles.CtxBox, on: bool) void {
                box.ensure(tag, C).setVerifyRows(on);
            }
        }.call else null,
        .verify_rows_max = if (hasDecl(C, "verifyRowsMax")) &struct {
            fn call(cfg: *const ModelConfig) ?usize {
                return C.verifyRowsMax(cfg);
            }
        }.call else null,
        .slot_request = if (keeps_req) blk: {
            const ReqT = @typeInfo(@typeInfo(@FieldType(C, "request")).optional.child).pointer.child;
            break :blk .{
                .init_request = if (@hasDecl(Mod.sched, "initRequest")) &struct {
                    fn call(allocator: std.mem.Allocator, config: *const ModelConfig) err_name.Result(?handles.SlotRequest) {
                        const req = (Mod.sched.initRequest(allocator, config) catch |e| return .fail(e)) orelse return .of(null);
                        const sr = handles.SlotRequest.createHost(tag, allocator, req) catch |e| return .fail(e);
                        return .of(sr);
                    }
                }.call else null,
                .ctx_for_slot = &struct {
                    fn call(req: *handles.SlotRequest) handles.CtxBox {
                        var out: handles.CtxBox = .{ .tag = tag };
                        var c: C = .{};
                        if (req.as(tag, ReqT)) |typed| {
                            c.request = typed;
                            out.request_ptr = req.ptr;
                        }
                        out.set(tag, c);
                        return out;
                    }
                }.call,
                .request_of_ctx = &struct {
                    fn posFn(raw: *const anyopaque) callconv(.c) usize {
                        const typed: *const ReqT = @ptrCast(@alignCast(raw));
                        return if (comptime @hasDecl(ReqT, "position")) typed.position() else typed.offset;
                    }
                    fn call(box: *const handles.CtxBox) ?handles.RequestRef {
                        const c = box.get(C) orelse return null;
                        const r = c.request orelse return null;
                        return .{ .tag = tag, .ptr = @ptrCast(r), .position_fn = &posFn };
                    }
                }.call,
                .request_ablated = if (@hasField(ReqT, "ablation")) &struct {
                    fn call(raw: *const handles.SlotRequestOpaque) bool {
                        const r: *const ReqT = @ptrCast(@alignCast(raw));
                        return r.ablation != null;
                    }
                }.call else null,
                .stamp_request = if (@hasField(ReqT, "ablation")) &struct {
                    fn call(raw: *handles.SlotRequestOpaque, active: ?ablation.Active, session: [32]u8) void {
                        const r: *ReqT = @ptrCast(@alignCast(raw));
                        r.ablation = active;
                        r.session_tag = session;
                    }
                }.call else null,
            };
        } else null,
    };
}

pub fn buildState(comptime tag: meta.Tag, comptime Mod: type) vtable.StateVTable {
    const S = if (@hasDecl(Mod, "State")) Mod.State else void;
    const C = if (@hasDecl(Mod, "Ctx")) Mod.Ctx else void;
    const keeps_req = C != void and @hasField(C, "request");

    return .{
        .ctx_of = if (hasDecl(S, "ctx")) &struct {
            fn call(box: *handles.StateBox) handles.CtxBox {
                var out: handles.CtxBox = .{ .tag = tag };
                if (box.getMut(S)) |st| {
                    out.set(tag, st.ctx());
                } else {
                    var def: S = .{};
                    out.set(tag, def.ctx());
                }
                return out;
            }
        }.call else null,
        .runs_own_model = if (hasDecl(S, "runsOwnModel")) &struct {
            fn call(box: *const handles.StateBox) bool {
                const st = box.get(S) orelse return false;
                return st.runsOwnModel();
            }
        }.call else null,
        .served_warm_begin = if (hasDecl(S, "servedWarmBegin")) &struct {
            fn call(box: *handles.StateBox) void {
                if (box.getMut(S)) |st| st.servedWarmBegin();
            }
        }.call else null,
        .served_warm_end = if (hasDecl(S, "servedWarmEnd")) &struct {
            fn call(box: *handles.StateBox) void {
                if (box.getMut(S)) |st| st.servedWarmEnd();
            }
        }.call else null,
        .shares_readonly = if (hasDecl(S, "sharesReadonly")) &struct {
            fn call(box: *const handles.StateBox) bool {
                const st = box.get(S) orelse return false;
                return st.sharesReadonly();
            }
        }.call else null,
        .compile = if (hasDecl(S, "compile")) adapt(*const fn (*TrunkOpaque, config_types.CompileSet) void, S.compile) else null,
        .apply_head_kv_quant = if (hasDecl(S, "applyHeadKvQuant")) adapt(*const fn (*TrunkOpaque, KVQuantConfig) err_name.Result(void), S.applyHeadKvQuant) else null,
        .build_draft_rerank = if (hasDecl(S, "buildDraftRerank")) adapt(*const fn (*TrunkOpaque) err_name.Result(bool), S.buildDraftRerank) else null,
        .draft_shortlists = if (hasDecl(S, "draftShortlists")) adapt(*const fn (*TrunkOpaque, mlx.mlx_array, ?mlx.mlx_array, []mtp_types.Shortlist) err_name.Result(bool), S.draftShortlists) else null,
        .mark_head_checkpoint = if (hasDecl(S, "markHeadCheckpoint")) adapt(*const fn (*TrunkOpaque, usize) err_name.Result(void), S.markHeadCheckpoint) else null,
        .log_head_checkpoint_failure = if (hasDecl(S, "logHeadCheckpointFailure")) &S.logHeadCheckpointFailure else null,
        .mark_tables_stale = if (hasDecl(S, "markTablesStale")) adapt(*const fn (*TrunkOpaque) void, S.markTablesStale) else null,
        .reset_tables = if (hasDecl(S, "resetTables")) adapt(*const fn (*TrunkOpaque) void, S.resetTables) else null,
        .release_group = if (hasDecl(S, "releaseGroup")) adapt(*const fn (*TrunkOpaque, *ForwardCtx) err_name.Result(void), S.releaseGroup) else null,
        .drop_group = if (hasDecl(S, "dropGroup")) adapt(*const fn (*TrunkOpaque, []trunk_types.SSMCacheEntry) err_name.Result(void), S.dropGroup) else null,
        .flush_deferred = if (hasDecl(S, "flushDeferred")) adapt(*const fn (*TrunkOpaque, *ForwardCtx) err_name.Result(void), S.flushDeferred) else null,
        .flush_deferred_group = if (hasDecl(S, "flushDeferredGroup")) adapt(*const fn (*TrunkOpaque, []const *ForwardCtx) err_name.Result(void), S.flushDeferredGroup) else null,
        .discard_deferred = if (hasDecl(S, "discardDeferred")) adapt(*const fn (*TrunkOpaque, *ForwardCtx) void, S.discardDeferred) else null,
        .scan_affine_prefill = if (hasDecl(S, "scanAffinePrefill")) &struct {
            fn call(box: *const handles.StateBox, cfg: *ModelConfig) err_name.Result(void) {
                const st = box.get(S) orelse return err_name.Result(void).of({});
                return err_name.Result(void).from(st.scanAffinePrefill(cfg));
            }
        }.call else null,
        .out_stream = if (hasDecl(S, "outStream")) &struct {
            fn call(box: *const handles.StateBox, s: mlx.mlx_stream) mlx.mlx_stream {
                const st = box.get(S) orelse return s;
                return st.outStream(s);
            }
        }.call else null,
        .mrope_of = if (hasDecl(C, "mrope")) &struct {
            fn call(box: *const handles.CtxBox) ?mrope.PositionContext {
                const c = box.get(C) orelse return null;
                return c.mrope();
            }
        }.call else null,
        .set_layer_capture = if (hasDecl(C, "setLayerCapture")) &struct {
            fn call(box: *handles.CtxBox, input: ?mlx.mlx_array, skip_ple: bool) void {
                box.ensure(tag, C).setLayerCapture(input, skip_ple);
            }
        }.call else null,
        .set_mrope = if (hasDecl(C, "setMrope")) &struct {
            fn call(box: *handles.CtxBox, pos: ?[]const i32, total: usize, delta: i32) void {
                box.ensure(tag, C).setMrope(pos, total, delta);
            }
        }.call else null,
        .set_verify_rows = if (hasDecl(C, "setVerifyRows")) &struct {
            fn call(box: *handles.CtxBox, on: bool) void {
                box.ensure(tag, C).setVerifyRows(on);
            }
        }.call else null,
        .verify_rows_max = if (hasDecl(C, "verifyRowsMax")) &struct {
            fn call(cfg: *const ModelConfig) ?usize {
                return C.verifyRowsMax(cfg);
            }
        }.call else null,
        .log_meters = if (hasDecl(C, "logMeters")) &struct {
            fn call(box: *handles.CtxBox) void {
                if (box.getMut(C)) |c| c.logMeters();
            }
        }.call else null,
        .spec_rolls_back = if (hasDecl(S, "specRollsBack")) &struct {
            fn call(box: *const handles.StateBox) bool {
                const st = box.get(S) orelse return false;
                return st.specRollsBack();
            }
        }.call else null,
        .row_verify = if (hasDecl(S, "rowVerify")) &struct {
            fn call(box: *const handles.StateBox) bool {
                const st = box.get(S) orelse return false;
                return st.rowVerify();
            }
        }.call else null,
        .head_cache = if (hasDecl(S, "headCache")) &struct {
            fn call(box: *const handles.StateBox) ?*const KVCache {
                const st = box.get(S) orelse return null;
                return st.headCache();
            }
        }.call else null,
        .head_entry = if (hasDecl(S, "headEntry")) &struct {
            fn call(box: *const handles.StateBox) ?*trunk.SSMCacheEntry {
                const st = box.get(S) orelse return null;
                return @constCast(st).headEntry();
            }
        }.call else null,
        .verify_rows_grouped = if (hasDecl(S, "verifyRowsGrouped")) adapt(*const fn (*TrunkOpaque, []const mlx.mlx_array, []const *ForwardCtx) bool, S.verifyRowsGrouped) else null,
        .forward_verify_rows_grouped = if (hasDecl(S, "forwardVerifyRowsGrouped")) adapt(*const fn (*TrunkOpaque, []const mlx.mlx_array, []const *ForwardCtx, []mlx.mlx_array, []mlx.mlx_array, []mlx.mlx_array) err_name.Result(void), S.forwardVerifyRowsGrouped) else null,
        .warm_draft_tokens = if (hasDecl(S, "warmDraftTokens")) adapt(*const fn (*TrunkOpaque, []const *ForwardCtx, []const []const u32) void, S.warmDraftTokens) else null,
        .raw_embedding = if (hasDecl(S, "rawEmbedding")) &struct {
            fn call(box: *const handles.StateBox, ids: mlx.mlx_array) err_name.Result(?mlx.mlx_array) {
                const st = box.get(S) orelse return .of(null);
                return .from(st.rawEmbedding(ids));
            }
        }.call else null,
        .init_state = if (hasDecl(S, "init")) &struct {
            fn call(box: *handles.StateBox, args: vtable.InitArgs) err_name.Result(?trunk_types.ExpertStreamPartsOpaque) {
                const concrete_args: arch_handle.InitArgs = .{
                    .allocator = args.allocator,
                    .config = args.config,
                    .weights = model_weights.Weights.fromOpaque(args.weights),
                    .prefix = args.prefix,
                    .name_buf = args.name_buf,
                    .s = args.s,
                    .owned_bf16 = args.owned_bf16,
                };
                const res = box.ensure(tag, S).init(concrete_args) catch |e| return .fail(e);
                return .of(if (res) |p| .{
                    .engine = @ptrCast(p.engine),
                    .imatrix = if (p.imatrix) |im| @ptrCast(im) else null,
                } else null);
            }
        }.call else null,
        .head_shortlist = if (hasDecl(S, "headShortlist")) &struct {
            fn call(t_opaque: *const TrunkOpaque, x: mlx.mlx_array) err_name.Result(?mlx.mlx_array) {
                const t = Trunk.fromOpaqueConst(t_opaque);
                const st = t.arch_state.get(S) orelse return .of(null);
                return .from(st.headShortlist(t, x));
            }
        }.call else null,
        .consume_kv_offload_cold_round = if (S != void and @hasField(S, "kv_offload")) &struct {
            fn call(box: *handles.StateBox) bool {
                const st = box.getMut(S) orelse return false;
                const rt = st.kv_offload orelse return false;
                return if (comptime @hasDecl(@TypeOf(rt.*), "consumeColdRoundFlag")) rt.consumeColdRoundFlag() else false;
            }
        }.call else null,
        .slot_request = if (keeps_req) blk: {
            const ReqT = @typeInfo(@typeInfo(@FieldType(C, "request")).optional.child).pointer.child;
            break :blk .{
                .init_request = if (@hasDecl(Mod.sched, "initRequest")) &struct {
                    fn call(allocator: std.mem.Allocator, config: *const ModelConfig) err_name.Result(?handles.SlotRequest) {
                        var req = (Mod.sched.initRequest(allocator, config) catch |e| return .fail(e)) orelse return .of(null);
                        const sr = handles.SlotRequest.create(tag, allocator, req) catch |e| {
                            req.deinit();
                            return .fail(e);
                        };
                        return .of(sr);
                    }
                }.call else null,
                .ctx_for_slot = &struct {
                    fn call(req: *handles.SlotRequest) handles.CtxBox {
                        var out: handles.CtxBox = .{ .tag = tag };
                        var c: C = .{};
                        if (req.as(tag, ReqT)) |typed| {
                            c.request = typed;
                            out.request_ptr = req.ptr;
                        }
                        out.set(tag, c);
                        return out;
                    }
                }.call,
                .request_of_ctx = &struct {
                    fn posFn(raw: *const anyopaque) callconv(.c) usize {
                        const typed: *const ReqT = @ptrCast(@alignCast(raw));
                        return if (comptime @hasDecl(ReqT, "position")) typed.position() else typed.offset;
                    }
                    fn call(box: *const handles.CtxBox) ?handles.RequestRef {
                        const c = box.get(C) orelse return null;
                        const r = c.request orelse return null;
                        return .{ .tag = tag, .ptr = @ptrCast(r), .position_fn = &posFn };
                    }
                }.call,
                .request_ablated = if (@hasField(ReqT, "ablation")) &struct {
                    fn call(raw: *const handles.SlotRequestOpaque) bool {
                        const r: *const ReqT = @ptrCast(@alignCast(raw));
                        return r.ablation != null;
                    }
                }.call else null,
                .stamp_request = if (@hasField(ReqT, "ablation")) &struct {
                    fn call(raw: *handles.SlotRequestOpaque, active: ?ablation.Active, session: [32]u8) void {
                        const r: *ReqT = @ptrCast(@alignCast(raw));
                        r.ablation = active;
                        r.session_tag = session;
                    }
                }.call else null,
            };
        } else null,
    };
}

fn buildPrefixAux(comptime Aux: type) *const vtable.PrefixAuxVTable {
    const V = struct {
        fn verifyQsaCapture(a: std.mem.Allocator, e: *const ssm_cache.SSMCacheEntry, snap: *ssm_cache.SSMCacheEntrySnapshot, s: mlx.mlx_stream) err_name.Result(handles.VerifyQsaSavedBox) {
            const val = Aux.verifyQsaCapture(a, e, snap, s) catch |err| return .fail(err);
            return .of(handles.VerifyQsaSavedBox.init(val));
        }
        fn verifyQsaRestore(e: *ssm_cache.SSMCacheEntry, box: *handles.VerifyQsaSavedBox, s: mlx.mlx_stream) void {
            if (box.getMut(Aux.VerifyQsaSaved)) |saved| Aux.verifyQsaRestore(e, saved, s);
        }
        fn verifyQsaDeinit(box: *handles.VerifyQsaSavedBox) void {
            if (box.getMut(Aux.VerifyQsaSaved)) |saved| Aux.verifyQsaDeinit(saved);
            box.clear();
        }
        fn qsaKeyAppendPlan(rows: usize, cap: usize, add: usize, hold: trunk.Hold, block: usize) vtable.QsaKeyAppendPlan {
            const p = Aux.qsaKeyAppendPlan(rows, cap, add, hold, block);
            return .{ .new_cap = p.new_cap, .write_at = p.write_at, .new_rows = p.new_rows };
        }
        const table: vtable.PrefixAuxVTable = .{
            .ssm_hooks = Aux.ssm_hooks,
            .verify_qsa_capture = &verifyQsaCapture,
            .verify_qsa_restore = &verifyQsaRestore,
            .verify_qsa_deinit = &verifyQsaDeinit,
            .clear_qsa_reservation = &Aux.clearQsaReservation,
            .kept_pooled_blocks = &Aux.keptPooledBlocks,
            .truncate_pooled = adapt(*const fn (*mlx.mlx_array, c_int, c_int, mlx.mlx_stream, bool) err_name.Result(void), Aux.truncatePooled),
            .seed_cap_buf = adapt(*const fn (mlx.mlx_stream, mlx.mlx_array, usize, usize) err_name.Result(mlx_pages.InPlace), Aux.seedCapBuf),
            .cap_buf_append = adapt(*const fn (mlx.mlx_stream, *mlx_pages.InPlace, *mlx.mlx_array, *c_int, mlx.mlx_array, usize, trunk.Hold, usize) err_name.Result(void), Aux.capBufAppend),
            .qsa_history_rows = &Aux.qsaHistoryRows,
            .qsa_raw_key_bytes = &Aux.qsaRawKeyBytes,
            .ssm_aux_is_qsa_history = &Aux.ssmAuxIsQsaHistory,
            .ssm_free_qsa_state = &Aux.ssmFreeQsaState,
            .qsa_key_append_plan = &qsaKeyAppendPlan,
            .qsa_pooled_capacity = &Aux.qsaPooledCapacity,
            .qsa_leftover_at = adapt(*const fn (mlx.mlx_array, c_int, c_int, c_int, mlx.mlx_stream) err_name.Result(mlx.mlx_array), Aux.qsaLeftoverAt),
            .qsa_reslice_to_keep = adapt(*const fn (*ssm_cache.SSMCacheEntry, c_int, mlx.mlx_stream) err_name.Result(bool), Aux.qsaResliceToKeep),
            .apply_qsa_history_at = adapt(*const fn ([]ssm_cache.SSMCacheEntry, *const ssm_cache.SSMCheckpoint, usize, mlx.mlx_stream, bool) err_name.Result(void), Aux.applyQsaHistoryAt),
            .attach_qsa_history_to_latest = adapt(*const fn ([]ssm_cache.SSMCheckpoint, []const ssm_cache.SSMCacheEntry, mlx.mlx_stream) err_name.Result(void), Aux.attachQsaHistoryToLatest),
            .handoff_qsa_history_to_latest = adapt(*const fn ([]ssm_cache.SSMCheckpoint, []const ssm_cache.SSMCacheEntry, mlx.mlx_stream) err_name.Result(void), Aux.handoffQsaHistoryToLatest),
            .lend_qsa_history_to_latest = adapt(*const fn ([]ssm_cache.SSMCheckpoint, []const ssm_cache.SSMCacheEntry, mlx.mlx_stream) err_name.Result(void), Aux.lendQsaHistoryToLatest),
            .commit_qsa_history_to_latest = adapt(*const fn ([]ssm_cache.SSMCheckpoint, []const ssm_cache.SSMCacheEntry, mlx.mlx_stream) err_name.Result(void), Aux.commitQsaHistoryToLatest),
            .slice_qsa_history_onto_checkpoint = adapt(*const fn (*ssm_cache.SSMCheckpoint, *const ssm_cache.SSMCheckpoint, usize, mlx.mlx_stream) err_name.Result(void), Aux.sliceQsaHistoryOntoCheckpoint),
            .keep_only_latest_qsa_history = &Aux.keepOnlyLatestQsaHistory,
            .drop_qsa_history = &Aux.dropQsaHistory,
            .reserve_qsa_history_with_head = &Aux.reserveQsaHistoryWithHead,
            .grow_qsa_history_ahead = adapt(*const fn (?[]ssm_cache.SSMCacheEntry, usize, mlx.mlx_stream) err_name.Result(void), Aux.growQsaHistoryAhead),
            .checkpoint_has_qsa_pooled = &Aux.checkpointHasQsaPooled,
            .checkpoint_list_has_qsa_pooled = &Aux.checkpointListHasQsaPooled,
            .checkpoint_qsa_covers_pos = &Aux.checkpointQsaCoversPos,
            .entries_have_qsa_history = &Aux.entriesHaveQsaHistory,
            .qsa_restore_satisfies_forward = &Aux.qsaRestoreSatisfiesForward,
            .snapshot_has_qsa_history = &Aux.snapshotHasQsaHistory,
            .snapshot_has_loop_extra_kv = &Aux.snapshotHasLoopExtraKv,
            .sliced_loop_extra_kv_bytes = &Aux.slicedLoopExtraKvBytes,
        };
    };
    return &V.table;
}

fn buildPrefixDisk(comptime Disk: type) *const vtable.PrefixDiskVTable {
    const V = struct {
        const table: vtable.PrefixDiskVTable = .{
            .qsa_history_rows_of = &Disk.qsaHistoryRowsOf,
            .newest_qsa_checkpoint = &Disk.newestQsaCheckpoint,
            .write_qsa_history_file = adapt(*const fn (*kv_disk_types.DiskTierOpaque, []const u8, *const trunk_types.SSMCheckpoint, mlx.mlx_stream) err_name.Result(u64), Disk.writeQsaHistoryFile),
            .load_qsa_history_file = adapt(*const fn (*kv_disk_types.DiskTierOpaque, u64, usize) err_name.Result(trunk_types.SSMCheckpoint), Disk.loadQsaHistoryFile),
            .persist_qsa_history = adapt(*const fn (*kv_disk_types.DiskTierOpaque, []const u8, ?[]const trunk_types.SSMCheckpoint, bool, u32, u64, bool, u32, mlx.mlx_stream, kv_disk_types.SegPrev) err_name.Result(kv_disk_types.QsaHistoryResult), Disk.persistQsaHistory),
            .link_inherited_qsa = adapt(*const fn (*kv_disk_types.DiskTierOpaque, kv_disk_types.ChunkDonor, u64) bool, Disk.linkInheritedQsa),
        };
    };
    return &V.table;
}

fn hostStubPrefixReset(_: *handles.PrefixStateOpaque) void {
    unreachable;
}
fn hostStubPrefixStateDigest(_: *handles.PrefixStateOpaque, _: *std.crypto.hash.sha2.Sha256, _: mlx.mlx_stream) err_name.Result(void) {
    unreachable;
}
fn hostStubPrefixRestoreDisk(_: *pc_abi.HotPrefixCacheOpaque, _: *kv_disk_types.DiskTierOpaque, _: *handles.PrefixStateOpaque, _: *KVCache, _: usize, _: []const u32, _: bool, _: kv_disk_types.MediaLimits, _: mlx.mlx_stream) ?pc_abi.LookupResult {
    unreachable;
}
fn hostStubPrefixRestoreEntry(_: *pc_abi.HotPrefixCacheOpaque, _: *handles.PrefixStateOpaque, _: *pc_abi.EntryOpaque, _: usize, _: []const u32) err_name.Result(usize) {
    unreachable;
}

fn buildPrefix(comptime tag: meta.Tag, comptime Mod: type, comptime host_only: bool) vtable.PrefixVTable {
    _ = tag;
    const pt = if (host_only and @hasDecl(Mod, "host_prefix_traits")) Mod.host_prefix_traits else Mod.prefix_traits;
    const StateT = Mod.PrefixTypes.State;
    const CacheStateT = Mod.PrefixTypes.CacheState;
    const P = Mod.prefix;
    const has_state = StateT != void;
    const has_cache = CacheStateT != void;

    if (host_only) {
        return .{
            .has_cache_state = has_cache,
            .checkpoint_max = pt.checkpoint_max,
            .entry_checkpoint_max = pt.entry_checkpoint_max,
            .lean_points = pt.lean_points,
            .disk_checkpoint_cap = pt.disk_checkpoint_cap,
            .disk_layout_key = pt.disk_layout_key,
            .state = if (has_state) .{
                .reset = &hostStubPrefixReset,
                .state_digest = &hostStubPrefixStateDigest,
                .restore_disk = &hostStubPrefixRestoreDisk,
                .restore_entry = &hostStubPrefixRestoreEntry,
            } else null,
            .restorable_at = pt.restorable_at,
            .request_checkpoint_stride = pt.request_checkpoint_stride,
            .request_capture_stride = pt.request_capture_stride,
            .request_capture_backoff = pt.request_capture_backoff,
            .request_chunk_end = pt.request_chunk_end,
        };
    }

    return .{
        .has_cache_state = has_cache,
        .restore_point_model = pt.restore_point_model,
        .ram_backing = pt.ram_backing,
        .parked_seat_bytes = pt.parked_seat_bytes,
        .capture_checkpoint = pt.capture_checkpoint,
        .borrow_checkpoint = pt.borrow_checkpoint,
        .row_caps = pt.row_caps,
        .bind_rows = pt.bind_rows,
        .checkpoint_max = pt.checkpoint_max,
        .entry_checkpoint_max = pt.entry_checkpoint_max,
        .lean_points = pt.lean_points,
        .disk_checkpoint_cap = pt.disk_checkpoint_cap,
        .set_disk_grown_spec = pt.set_disk_grown_spec,
        .disk_layout_key = pt.disk_layout_key,
        .adopt_spec_head = pt.adopt_spec_head,
        .head_digest = pt.head_digest,
        .commit_kv_offload_sidecar = if (@hasDecl(P, "commitKvOffloadSidecar")) adapt(*const fn (*TrunkOpaque, *KVCache, ?*const KVCache, usize, *kv_disk_types.DiskTierOpaque, u64, usize, mlx.mlx_stream) void, P.commitKvOffloadSidecar) else null,
        .restore_kv_offload_sidecar = if (@hasDecl(P, "restoreKvOffloadSidecar")) adapt(*const fn (*TrunkOpaque, *KVCache, ?[]trunk_types.SSMCacheEntry, ?*KVCache, *kv_disk_types.DiskTierOpaque, u64, usize, usize, mlx.mlx_stream) err_name.Result(bool), P.restoreKvOffloadSidecar) else null,
        .state = if (has_state) .{
            .reset = &struct {
                fn call(raw: *handles.PrefixStateOpaque) void {
                    pt.reset.?(@ptrCast(@alignCast(raw)));
                }
            }.call,
            .state_digest = &struct {
                fn call(raw: *handles.PrefixStateOpaque, h: *std.crypto.hash.sha2.Sha256, st: mlx.mlx_stream) err_name.Result(void) {
                    return pt.state_digest.?(@ptrCast(@alignCast(raw)), h, st);
                }
            }.call,
            .live_variant = if (pt.live_variant != null) &struct {
                fn call(raw: *handles.PrefixStateOpaque) bool {
                    return pt.live_variant.?(@ptrCast(@alignCast(raw)));
                }
            }.call else null,
            .check_lent = if (pt.check_lent != null) &struct {
                fn call(raw: *handles.PrefixStateOpaque) err_name.Result(void) {
                    return pt.check_lent.?(@ptrCast(@alignCast(raw)));
                }
            }.call else null,
            .handover = if (pt.handover != null) &struct {
                fn call(hc: *pc_abi.HotPrefixCacheOpaque, raw: *handles.PrefixStateOpaque, st: mlx.mlx_stream) void {
                    pt.handover.?(hc, @ptrCast(@alignCast(raw)), st);
                }
            }.call else null,
            .rollback_live = if (pt.rollback_live != null) &struct {
                fn call(hc: *pc_abi.HotPrefixCacheOpaque, raw: *handles.PrefixStateOpaque, kc: *KVCache, off: *usize, st: mlx.mlx_stream, ids: []const u32, tools: bool, ml: kv_disk_types.MediaLimits, rm: ?pc_abi.RamMatch) ?pc_abi.LookupResult {
                    return pt.rollback_live.?(hc, @ptrCast(@alignCast(raw)), kc, off, st, ids, tools, ml, rm);
                }
            }.call else null,
            .plan_disk_restore = if (pt.plan_disk_restore != null) &struct {
                fn call(hc: *pc_abi.HotPrefixCacheOpaque, d: *kv_disk_types.DiskTierOpaque, raw: *handles.PrefixStateOpaque, kc: *KVCache, ram_eff: usize, ids: []const u32, tools: bool, ml: kv_disk_types.MediaLimits) ?pc_abi.LookupResult {
                    return pt.plan_disk_restore.?(hc, d, @ptrCast(@alignCast(raw)), kc, ram_eff, ids, tools, ml);
                }
            }.call else null,
            .restore_disk = &struct {
                fn call(hc: *pc_abi.HotPrefixCacheOpaque, d: *kv_disk_types.DiskTierOpaque, raw: *handles.PrefixStateOpaque, kc: *KVCache, ram_eff: usize, ids: []const u32, tools: bool, ml: kv_disk_types.MediaLimits, st: mlx.mlx_stream) ?pc_abi.LookupResult {
                    return pt.restore_disk.?(hc, d, @ptrCast(@alignCast(raw)), kc, ram_eff, ids, tools, ml, st);
                }
            }.call,
            .restore_entry = &struct {
                fn call(hc: *pc_abi.HotPrefixCacheOpaque, raw: *handles.PrefixStateOpaque, e: *pc_abi.EntryOpaque, cap: usize, ids: []const u32) err_name.Result(usize) {
                    return pt.restore_entry.?(hc, @ptrCast(@alignCast(raw)), e, cap, ids);
                }
            }.call,
        } else null,
        .live_record = if (has_cache and pt.live_record != null) &struct {
            fn call(raw: *const anyopaque, i: usize) ?traits.LiveRecord {
                return pt.live_record.?(@ptrCast(@alignCast(raw)), i);
            }
        }.call else null,
        .capture_request = if (has_state and pt.capture_request != null) &struct {
            fn call(a: std.mem.Allocator, raw: *anyopaque, pos: usize, s: mlx.mlx_stream) err_name.Result(trunk.SSMCheckpoint) {
                return pt.capture_request.?(a, @ptrCast(@alignCast(raw)), pos, s);
            }
        }.call else null,
        .restorable_at = pt.restorable_at,
        .request_checkpoint_stride = pt.request_checkpoint_stride,
        .request_capture_stride = pt.request_capture_stride,
        .request_capture_backoff = pt.request_capture_backoff,
        .request_chunk_end = pt.request_chunk_end,
        .aux = if (@hasDecl(P, "aux")) buildPrefixAux(P.aux) else null,
        .disk = if (@hasDecl(P, "disk")) buildPrefixDisk(P.disk) else null,
    };
}

fn hostStubHeadOf(_: *TrunkOpaque, _: bool, _: ?*anyopaque) ?*TrunkOpaque {
    unreachable;
}
fn hostStubCacheActivate(_: *const handles.DraftCacheHandle) void {
    unreachable;
}
fn hostStubCacheStep(_: *const handles.DraftCacheHandle) usize {
    unreachable;
}
fn hostStubCacheKv(_: *const handles.DraftCacheHandle) ?*KVCache {
    unreachable;
}
fn hostStubCacheTruncate(_: *handles.DraftCacheHandle, _: usize, _: mlx.mlx_stream) err_name.Result(void) {
    unreachable;
}
fn hostStubCacheDeinit(_: *handles.DraftCacheHandle) void {
    unreachable;
}
fn hostStubCacheAppendEvalArrays(_: *const handles.DraftCacheHandle, _: mlx.mlx_vector_array) void {
    unreachable;
}
fn hostStubCacheReserve(_: *const handles.DraftCacheHandle, _: trunk_types.Hold, _: mlx.mlx_stream) err_name.Result(void) {
    unreachable;
}

fn buildDrafterHost(comptime tag: meta.Tag, comptime Mod: type) vtable.DrafterVTable {
    _ = tag;
    const st = if (@hasDecl(Mod, "host_spec_traits")) Mod.host_spec_traits else Mod.spec_traits;
    const has_head = Mod.SpecTypes.Head != void;
    const has_cache = Mod.SpecTypes.Cache != void;
    return .{
        .kinds = st.kinds,
        .head_kind = st.head_kind,
        .uses_drafter_rounds = st.uses_drafter_rounds,
        .batches_head_rows = st.batches_head_rows,
        .head = if (has_head) .{
            .head_of = &hostStubHeadOf,
        } else null,
        .cache = if (has_cache) .{
            .activate = &hostStubCacheActivate,
            .step = &hostStubCacheStep,
            .kv = &hostStubCacheKv,
            .truncate = &hostStubCacheTruncate,
            .deinit = &hostStubCacheDeinit,
            .append_eval_arrays = &hostStubCacheAppendEvalArrays,
            .reserve = &hostStubCacheReserve,
        } else null,
        .solo_cost_priors = st.solo_cost_priors,
    };
}

fn buildDrafter(comptime tag: meta.Tag, comptime Mod: type) vtable.DrafterVTable {
    const st = Mod.spec_traits;
    const HeadT = Mod.SpecTypes.Head;
    const CacheT = Mod.SpecTypes.Cache;
    const has_head = HeadT != void;
    const has_cache = CacheT != void;
    comptime {
        if (has_head and HeadT != *Trunk) @compileError(@tagName(tag) ++ ": Drafter Head must be *Trunk");
        if (has_head and st.head_of == null) @compileError(@tagName(tag) ++ ": Drafter Head must provide spec_traits.head_of");
    }

    return .{
        .kinds = st.kinds,
        .head_kind = st.head_kind,
        .uses_drafter_rounds = st.uses_drafter_rounds,
        .batches_head_rows = st.batches_head_rows,
        .head = if (has_head) .{
            .head_of = adapt(*const fn (*TrunkOpaque, bool, ?*anyopaque) ?*TrunkOpaque, st.head_of.?),
            .lookup_only = if (st.lookup_only != null) adapt(*const fn (*TrunkOpaque) bool, st.lookup_only.?) else null,
            .module_owned = if (st.module_owned != null) adapt(*const fn (*TrunkOpaque) bool, st.module_owned.?) else null,
            .destroy_head = if (st.destroy_head != null) adapt(*const fn (*TrunkOpaque, std.mem.Allocator) void, st.destroy_head.?) else null,
            .make_cache = if (has_cache and st.make_cache != null) &struct {
                fn call(h: *TrunkOpaque, a: std.mem.Allocator) err_name.Result(handles.DraftCacheHandle) {
                    const r = st.make_cache.?(Trunk.fromOpaque(h), a);
                    if (!r.ok) return .{ .ok = false, .err_ptr = r.err_ptr, .err_len = r.err_len };
                    return .of(handles.DraftCacheHandle.of(tag, r.value));
                }
            }.call else null,
            .forward = if (has_cache and st.forward != null) &struct {
                fn call(h: *TrunkOpaque, target: *TrunkOpaque, cache: *handles.DraftCacheHandle, id_arr: mlx.mlx_array, hidden: mlx.mlx_array, rope_offset: c_int, want: mtp_types.StepWant, mrope_ctx: ?mtp_types.MropeContext, host_ids: ?[]const u32) err_name.Result(mtp_types.StepOut) {
                    return st.forward.?(Trunk.fromOpaque(h), target, cache.asMut(CacheT), id_arr, hidden, rope_offset, want, mrope_ctx, host_ids);
                }
            }.call else null,
            .append_history = if (has_cache and st.append_history != null) &struct {
                fn call(h: *TrunkOpaque, target: *TrunkOpaque, cache: *handles.DraftCacheHandle, token_ids: []const u32, hidden: mlx.mlx_array, rope_offset: c_int, mrope_ctx: ?mtp_types.MropeContext, a: std.mem.Allocator) err_name.Result(void) {
                    return st.append_history.?(Trunk.fromOpaque(h), target, cache.asMut(CacheT), token_ids, hidden, rope_offset, mrope_ctx, a);
                }
            }.call else null,
            .forward_batched_step = if (has_cache and st.forward_batched_step != null) &struct {
                fn call(h: *TrunkOpaque, target: *TrunkOpaque, caches: []const *const handles.DraftCacheHandle, rows: []const spec_types.MtpBatchRowView, step_idx: u32, to: u32, want: mtp_types.StepWant, outs: []mtp_types.StepOut) err_name.Result(void) {
                    var arch_caches: [trunk_types.MAX_BATCH_ROWS]*const CacheT = undefined;
                    if (caches.len > arch_caches.len) return .fail(error.MtpBatchTooWide);
                    for (caches, arch_caches[0..caches.len]) |c, *dst| dst.* = c.as(CacheT);
                    return st.forward_batched_step.?(Trunk.fromOpaque(h), target, arch_caches[0..caches.len], rows, step_idx, to, want, outs);
                }
            }.call else null,
            .draft_select_batched = if (st.draft_select_batched != null) adapt(*const fn (*TrunkOpaque, *TrunkOpaque, mlx.mlx_array, ?mlx.mlx_array) err_name.Result(mlx.mlx_array), st.draft_select_batched.?) else null,
            .can_rerank_drafts = if (st.can_rerank_drafts != null) adapt(*const fn (*TrunkOpaque) bool, st.can_rerank_drafts.?) else null,
            .draft_select = if (st.draft_select != null) adapt(*const fn (*TrunkOpaque, *TrunkOpaque, mlx.mlx_array, ?mlx.mlx_array) err_name.Result(mlx.mlx_array), st.draft_select.?) else null,
            .draft_shortlist = if (st.draft_shortlist != null) adapt(*const fn (*TrunkOpaque, *TrunkOpaque, mlx.mlx_array, ?mlx.mlx_array) err_name.Result(?mtp_types.Shortlist), st.draft_shortlist.?) else null,
            .cost_surface = if (st.cost_surface != null) adapt(*const fn (*TrunkOpaque, *const TrunkOpaque, KVQuantConfig) spec_kind.MtpCostSurface, st.cost_surface.?) else null,
            .ev_seed = if (st.ev_seed != null) adapt(*const fn (*TrunkOpaque) ?spec_types.EvSeed, st.ev_seed.?) else null,
            .set_ev_seed = if (st.set_ev_seed != null) adapt(*const fn (*TrunkOpaque, [mtp_types.MAX_DEPTH]f32, u32) void, st.set_ev_seed.?) else null,
            .local_history_window = if (st.local_history_window != null) adapt(*const fn (*TrunkOpaque, *const TrunkOpaque) ?spec_types.LocalHistoryWindow, st.local_history_window.?) else null,
        } else null,
        .cache = if (has_cache) .{
            .activate = &struct {
                fn call(c: *const handles.DraftCacheHandle) void {
                    c.as(CacheT).activate();
                }
            }.call,
            .step = &struct {
                fn call(c: *const handles.DraftCacheHandle) usize {
                    return c.as(CacheT).step();
                }
            }.call,
            .kv = &struct {
                fn call(c: *const handles.DraftCacheHandle) ?*KVCache {
                    return c.as(CacheT).kv();
                }
            }.call,
            .head = if (@hasDecl(CacheT, "head")) &struct {
                fn call(c: *const handles.DraftCacheHandle) ?*TrunkOpaque {
                    return if (c.as(CacheT).head()) |h| h.toOpaque() else null;
                }
            }.call else null,
            .truncate = &struct {
                fn call(c: *handles.DraftCacheHandle, len: usize, s: mlx.mlx_stream) err_name.Result(void) {
                    return .from(c.asMut(CacheT).truncate(len, s));
                }
            }.call,
            .deinit = &struct {
                fn call(c: *handles.DraftCacheHandle) void {
                    c.asMut(CacheT).deinit();
                }
            }.call,
            .append_eval_arrays = &struct {
                fn call(c: *const handles.DraftCacheHandle, vec: mlx.mlx_vector_array) void {
                    c.as(CacheT).appendEvalArrays(vec);
                }
            }.call,
            .rebuilt_from_tail = @hasDecl(CacheT, "rebuilt_from_tail") and CacheT.rebuilt_from_tail,
            .position_drift = if (@hasDecl(CacheT, "positionDrift")) &struct {
                fn call(c: *const handles.DraftCacheHandle, off0: usize) i64 {
                    return c.as(CacheT).positionDrift(off0);
                }
            }.call else null,
            .reserve = &struct {
                fn call(c: *const handles.DraftCacheHandle, hold: trunk_types.Hold, s: mlx.mlx_stream) err_name.Result(void) {
                    return .from(c.as(CacheT).reserve(hold, s));
                }
            }.call,
            .reseed_after_forced_commit = if (@hasDecl(CacheT, "reseedAfterForcedCommit")) &struct {
                fn call(c: *const handles.DraftCacheHandle) err_name.Result(bool) {
                    c.as(CacheT).reseedAfterForcedCommit() catch |e| return .fail(e);
                    return .of(true);
                }
            }.call else null,
        } else null,
        .drafter_diag = st.drafter_diag,
        .stage_block = st.stage_block,
        .solo_cost_priors = st.solo_cost_priors,
        .test_loop_cost_priors = if (build_options.test_seams and @hasDecl(Mod, "drafter") and @hasDecl(Mod.drafter, "testLoopCostPriors")) adapt(*const fn () err_name.Result(void), Mod.drafter.testLoopCostPriors) else null,
    };
}

fn hostStubInitTower(_: std.mem.Allocator, _: ModelConfig, _: *model_weights_types.WeightsOpaque) err_name.Result(*anyopaque) {
    unreachable;
}
fn hostStubDeinitTower(_: *anyopaque, _: std.mem.Allocator) void {
    unreachable;
}
fn hostStubTowerForward(_: *anyopaque, _: mlx.mlx_array, _: u32, _: u32) err_name.Result(mlx.mlx_array) {
    unreachable;
}

fn buildMedia(comptime tag: meta.Tag, comptime Mod: type, comptime host_only: bool) vtable.MediaVTable {
    const M = Mod.media;
    const TowerT = M.Tower;
    const has_dyn_vision = @hasDecl(M, "hasVisionWeights") or @hasDecl(M, "visionAttachBytes") or @hasDecl(M, "attachTower") or @hasDecl(M, "initDryTowerForPlan");
    comptime {
        const expected = meta.mediaModeOf(tag);
        if (!std.mem.eql(u8, @tagName(M.mode), @tagName(expected))) {
            @compileError(@tagName(tag) ++ ": media.mode disagrees with src/arch/meta.zig");
        }
        if (has_dyn_vision) {
            if (!@hasDecl(M, "hasVisionWeights") or !@hasDecl(M, "visionAttachBytes")) {
                @compileError(@tagName(tag) ++ ": dynamic vision requires both media.hasVisionWeights and media.visionAttachBytes");
            }
        }
    }
    return .{
        .mode = meta.mediaModeOf(tag),
        .claims = &M.claims,
        .preproc = &M.preproc,
        .init_tower = if (host_only) &hostStubInitTower else &struct {
            fn call(a: std.mem.Allocator, cfg: ModelConfig, weights: *model_weights_types.WeightsOpaque) err_name.Result(*anyopaque) {
                const p = a.create(TowerT) catch |e| return .fail(e);
                p.* = M.initTower(a, cfg, model_weights.Weights.fromOpaque(weights)) catch |e| {
                    a.destroy(p);
                    return .fail(e);
                };
                return .of(@ptrCast(p));
            }
        }.call,
        .deinit_tower = if (host_only) &hostStubDeinitTower else &struct {
            fn call(raw: *anyopaque, a: std.mem.Allocator) void {
                const p: *TowerT = @ptrCast(@alignCast(raw));
                p.deinit();
                a.destroy(p);
            }
        }.call,
        .dynamic_vision = if (has_dyn_vision) .{
            .has_vision_weights = &M.hasVisionWeights,
            .vision_attach_bytes = &M.visionAttachBytes,
            .attach_tower = if (!host_only and @hasDecl(M, "attachTower")) &struct {
                fn call(io: std.Io, a: std.mem.Allocator, model_dir: []const u8, cfg: ModelConfig) err_name.Result(*anyopaque) {
                    const p = a.create(TowerT) catch |e| return .fail(e);
                    p.* = M.attachTower(io, a, model_dir, cfg) catch |e| {
                        a.destroy(p);
                        return .fail(e);
                    };
                    return .of(@ptrCast(p));
                }
            }.call else null,
            .init_dry_tower_for_plan = if (!host_only and @hasDecl(M, "initDryTowerForPlan")) &struct {
                fn call(a: std.mem.Allocator, cfg: ModelConfig) err_name.Result(*anyopaque) {
                    const p = a.create(TowerT) catch |e| return .fail(e);
                    p.* = M.initDryTowerForPlan(a, cfg) catch |e| {
                        a.destroy(p);
                        return .fail(e);
                    };
                    return .of(@ptrCast(p));
                }
            }.call else null,
        } else null,
        .tower_own_stream = if (!host_only and @hasDecl(TowerT, "ownStream")) &struct {
            fn call(raw: *const anyopaque) ?mlx.mlx_stream {
                const p: *const TowerT = @ptrCast(@alignCast(raw));
                return p.ownStream();
            }
        }.call else null,
        .tower_forward = if (host_only) &hostStubTowerForward else &struct {
            fn call(raw: *anyopaque, patches: mlx.mlx_array, gh: u32, gw: u32) err_name.Result(mlx.mlx_array) {
                const p: *TowerT = @ptrCast(@alignCast(raw));
                return .from(p.forward(patches, gh, gw));
            }
        }.call,
        .tower_writes_media = if (!host_only and @hasDecl(TowerT, "writesMedia")) &struct {
            fn call(raw: *const anyopaque) bool {
                const p: *const TowerT = @ptrCast(@alignCast(raw));
                return p.writesMedia();
            }
        }.call else if (!host_only and @hasDecl(TowerT, "encodeInto")) &struct {
            fn call(_: *const anyopaque) bool {
                return true;
            }
        }.call else null,
        .tower_make_media = if (!host_only and @hasDecl(TowerT, "makeMedia")) &struct {
            fn call(raw: *anyopaque, rows: usize) err_name.Result(mlx.mlx_array) {
                const p: *TowerT = @ptrCast(@alignCast(raw));
                return .from(p.makeMedia(rows));
            }
        }.call else null,
        .tower_encode_into = if (!host_only and @hasDecl(TowerT, "encodeInto")) &struct {
            fn call(raw: *anyopaque, xfm: *TrunkOpaque, media_arr: *mlx.mlx_array, row0: usize, pixels: []const u8, gh: u32, gw: u32) err_name.Result(void) {
                const p: *TowerT = @ptrCast(@alignCast(raw));
                return .from(p.encodeInto(Trunk.fromOpaque(xfm), media_arr, row0, pixels, gh, gw));
            }
        }.call else null,
        .tower_forward_video = if (!host_only and @hasDecl(TowerT, "forwardVideo")) &struct {
            fn call(raw: *anyopaque, patches: mlx.mlx_array, gt: u32, gh: u32, gw: u32) err_name.Result(mlx.mlx_array) {
                const p: *TowerT = @ptrCast(@alignCast(raw));
                return .from(p.forwardVideo(patches, gt, gh, gw));
            }
        }.call else null,
        .scratch_bytes = &M.scratchBytes,
        .media_bill = if (@hasDecl(M, "mediaBill")) &struct {
            fn call(cfg: *const ModelConfig, pixels: u64, tokens: u64, n: usize) ?u64 {
                return M.mediaBill(cfg, pixels, tokens, n);
            }
        }.call else null,
        .planned_image_rows = if (@hasDecl(M, "plannedImageRows")) &M.plannedImageRows else null,
        .max_image_patches = if (@hasDecl(M, "maxImagePatches")) &M.maxImagePatches else null,
        .max_image_rows = if (@hasDecl(M, "maxImageRows")) &M.maxImageRows else null,
        .image_rows = if (@hasDecl(M, "imageRows")) &M.imageRows else null,
        .expand_video = if (@hasDecl(M, "expandVideo")) &struct {
            fn call(a: std.mem.Allocator, out: *std.ArrayList(u32), cfg: *const ModelConfig, tok: ?*const tokenizer_types.TokenizerOpaque, v: chat.VideoData, count: usize) err_name.Result(void) {
                const tok_handle: ?tokenizer_mod.Tokenizer = if (tok) |t| .{ .ptr = @constCast(t) } else null;
                const concrete_tok: ?*const tokenizer_mod.Tokenizer = if (tok_handle) |*h| h else null;
                return .from(M.expandVideo(a, out, cfg, concrete_tok, v, count));
            }
        }.call else null,
        .mrope_positions = if (@hasDecl(M, "mropePositions")) adapt(*const fn (std.mem.Allocator, []const u32, []const chat.ImageData, []const chat.VideoData, *const ModelConfig) err_name.Result(config_types.Mrope), M.mropePositions) else null,
        .plan_image = if (@hasDecl(M, "planImage")) &M.planImage else null,
        .resize = if (@hasDecl(M, "resize")) &M.resize else null,
        .decode_image = if (@hasDecl(M, "decodeImage")) &M.decodeImage else null,
        .normalize_chw = if (@hasDecl(M, "normalizeChw")) adapt(*const fn (std.mem.Allocator, chat.VisionPreproc, []f32, []const u8, u32, u32, u32, u32, u32) err_name.Result(void), M.normalizeChw) else null,
        .video_resize = if (@hasDecl(M, "videoResize")) &M.videoResize else null,
        .test_config = if (build_options.test_seams and @hasDecl(M, "testConfig")) &M.testConfig else null,
        .quant_group_at_load = if (@hasDecl(M, "quantGroupAtLoad")) &M.quantGroupAtLoad else null,
        .expand_image = if (@hasDecl(M, "expandImage")) &struct {
            fn call(a: std.mem.Allocator, out: *std.ArrayList(u32), items: *std.ArrayList(chat.PlacedMedia), cfg: *const ModelConfig, tok: ?*const tokenizer_types.TokenizerOpaque, im: chat.ImageData, token: u32) err_name.Result(usize) {
                const tok_handle: ?tokenizer_mod.Tokenizer = if (tok) |t| .{ .ptr = @constCast(t) } else null;
                const concrete_tok: ?*const tokenizer_mod.Tokenizer = if (tok_handle) |*h| h else null;
                return .from(M.expandImage(a, out, items, cfg, concrete_tok, im, token));
            }
        }.call else null,
        .decode_tile_payload = if (@hasDecl(M, "decodeTilePayload")) &M.decodeTilePayload else null,
        .needs_tile_expansion = if (@hasDecl(M, "needsTileExpansion")) &M.needsTileExpansion else null,
        .expand_rgb_to_tile_images = if (@hasDecl(M, "expandRgbToTileImages")) adapt(*const fn (std.mem.Allocator, []const u8, u32, u32, chat.VisionPreproc, *std.ArrayList(chat.ImageData), *std.ArrayList([]u8)) err_name.Result(usize), M.expandRgbToTileImages) else null,
    };
}

fn buildSched(comptime Mod: type, comptime host_only: bool) vtable.SchedVTable {
    const S = Mod.sched;
    if (host_only) {
        return .{
            .facts = if (@hasDecl(S, "facts")) &S.facts else null,
            .row_cap_override = if (@hasDecl(S, "row_cap_override")) S.row_cap_override else null,
            .max_concurrent_slots = if (@hasDecl(S, "max_concurrent_slots")) S.max_concurrent_slots else null,
            .has_cooler_rows = @hasDecl(S, "coolerRows"),
            .cooler_rows = if (@hasDecl(S, "coolerRows")) &S.coolerRows else null,
            .single_request_streamed_one_row = if (@hasDecl(S, "single_request_streamed_one_row")) S.single_request_streamed_one_row else false,
            .batches = if (@hasDecl(S, "batches")) &S.batches else null,
            .row_cap = if (@hasDecl(S, "rowCap")) &S.rowCap else null,
            .pads_batch = if (@hasDecl(S, "padsBatch")) &S.padsBatch else null,
            .has_rows_forward = @hasDecl(S, "rowsForward"),
            .rows_company_min = if (@hasDecl(S, "rows_company_min")) S.rows_company_min else 2,
            .joined_rows_min = if (@hasDecl(S, "joined_rows_min")) S.joined_rows_min else 1,
            .check_kv_quant = if (@hasDecl(S, "checkKvQuant")) adapt(*const fn (*const ModelConfig, KVQuantConfig) err_name.Result(void), S.checkKvQuant) else null,
            .cold_load_bill = if (@hasDecl(S, "coldLoadBill")) adapt(*const fn (sched_abi.ColdLoad) err_name.Result(?u64), S.coldLoadBill) else null,
            .cancelled_needs_checkpoints = if (@hasDecl(S, "cancelledNeedsCheckpoints")) &S.cancelledNeedsCheckpoints else null,
            .prepare_commit_label = if (@hasDecl(S, "prepare_commit_label")) S.prepare_commit_label else null,
            .cancelled_entry_label = if (@hasDecl(S, "cancelled_entry_label")) S.cancelled_entry_label else null,
            .thought_grid = if (@hasDecl(S, "thoughtGrid")) adapt(*const fn (*const generate_types.GeneratorOpaque) ?u32, S.thoughtGrid) else null,
        };
    }
    return .{
        .packed_prefill_eligible = if (@hasDecl(S, "packedPrefillEligible")) adapt(*const fn (*const sched_abi.SlotConstViewOpaque) bool, S.packedPrefillEligible) else null,
        .packed_max_tokens = if (@hasDecl(S, "packedMaxTokens")) adapt(*const fn (*const TrunkOpaque) usize, S.packedMaxTokens) else null,
        .forward_prefill_rows = if (@hasDecl(S, "forwardPrefillRows")) adapt(*const fn (*TrunkOpaque, []const mlx.mlx_array, []const *ForwardCtx, []const *trunk_types.PrefilledRow) err_name.Result(void), S.forwardPrefillRows) else null,
        .facts = if (@hasDecl(S, "facts")) &S.facts else null,
        .row_cap_override = if (@hasDecl(S, "row_cap_override")) S.row_cap_override else null,
        .max_concurrent_slots = if (@hasDecl(S, "max_concurrent_slots")) S.max_concurrent_slots else null,
        .has_cooler_rows = @hasDecl(S, "coolerRows"),
        .cooler_rows = if (@hasDecl(S, "coolerRows")) &S.coolerRows else null,
        .single_request_streamed_one_row = if (@hasDecl(S, "single_request_streamed_one_row")) S.single_request_streamed_one_row else false,
        .batches = if (@hasDecl(S, "batches")) &S.batches else null,
        .row_cap = if (@hasDecl(S, "rowCap")) &S.rowCap else null,
        .model_batches = if (@hasDecl(S, "modelBatches")) adapt(*const fn (*const TrunkOpaque) bool, S.modelBatches) else null,
        .ready_to_batch = if (@hasDecl(S, "readyToBatch")) adapt(*const fn (*const TrunkOpaque, *ForwardCtx) bool, S.readyToBatch) else null,
        .pads_batch = if (@hasDecl(S, "padsBatch")) &S.padsBatch else null,
        .batch_arm = if (@hasDecl(S, "batchArm")) adapt(*const fn (*TrunkOpaque, []const *ForwardCtx) ?sched_abi.BatchArm, S.batchArm) else null,
        .batched_forward = if (@hasDecl(S, "batchedForward")) adapt(*const fn (*const sched_abi.BatchCtxOpaque, std.mem.Allocator, *TrunkOpaque, *[]*sched_abi.SlotViewOpaque, []const u32, []const *ForwardCtx, []const u32, sched_abi.BatchArm, ?*?[]mlx.mlx_array) err_name.Result([]mlx.mlx_array), S.batchedForward) else null,
        .sample_joined_rows = if (@hasDecl(S, "sampleJoinedRows")) adapt(*const fn (*TrunkOpaque, []const *generate_types.GeneratorOpaque, []const mlx.mlx_array, []sampler_types.SamplingParams, []i32) err_name.Result(bool), S.sampleJoinedRows) else null,
        .observe_batched_tick = if (@hasDecl(S, "observeBatchedTick")) adapt(*const fn (*TrunkOpaque, u64) void, S.observeBatchedTick) else null,
        .has_rows_forward = @hasDecl(S, "rowsForward"),
        .rows_forward = if (@hasDecl(S, "rowsForward")) adapt(*const fn (*TrunkOpaque, []const u32, []const *ForwardCtx, []const u32, sched_abi.BatchArm, ?*?[]mlx.mlx_array) err_name.Result([]mlx.mlx_array), S.rowsForward) else null,
        .planner_observes_plain_rows = if (@hasDecl(S, "plannerObservesPlainRows")) adapt(*const fn (*const TrunkOpaque) bool, S.plannerObservesPlainRows) else null,
        .tick_class = if (@hasDecl(S, "tickClass")) adapt(*const fn (*const sched_abi.SlotConstViewOpaque) sched_abi.TickClass, S.tickClass) else null,
        .mtp_groupable = if (@hasDecl(S, "mtpGroupable")) adapt(*const fn (*const sched_abi.SlotConstViewOpaque) bool, S.mtpGroupable) else null,
        .allows_hosted_narrow = if (@hasDecl(S, "allowsHostedNarrow")) adapt(*const fn (*const sched_abi.SlotConstViewOpaque) bool, S.allowsHostedNarrow) else null,
        .rows_company_min = if (@hasDecl(S, "rows_company_min")) S.rows_company_min else 2,
        .joined_rows_min = if (@hasDecl(S, "joined_rows_min")) S.joined_rows_min else 1,
        .check_kv_quant = if (@hasDecl(S, "checkKvQuant")) adapt(*const fn (*const ModelConfig, KVQuantConfig) err_name.Result(void), S.checkKvQuant) else null,
        .cold_load_bill = if (@hasDecl(S, "coldLoadBill")) adapt(*const fn (sched_abi.ColdLoad) err_name.Result(?u64), S.coldLoadBill) else null,
        .model_state_bytes = if (@hasDecl(S, "modelStateBytes")) adapt(*const fn (*const sched_abi.SlotConstViewOpaque) u64, S.modelStateBytes) else null,
        .parked_state_bytes = if (@hasDecl(S, "parkedStateBytes")) adapt(*const fn (*const sched_abi.LoadedViewOpaque) u64, S.parkedStateBytes) else null,
        .release_parked = if (@hasDecl(S, "releaseParked")) adapt(*const fn (*const sched_abi.LoadedViewOpaque, sched_abi.ParkedAsk) void, S.releaseParked) else null,
        .parked_beside_live = if (@hasDecl(S, "parkedBesideLive")) adapt(*const fn (*const sched_abi.LoadedViewOpaque) u64, S.parkedBesideLive) else null,
        .park_state = if (@hasDecl(S, "parkState")) adapt(*const fn (*sched_abi.SlotViewOpaque) void, S.parkState) else null,
        .commits_at_cull = if (@hasDecl(S, "commitsAtCull")) adapt(*const fn (*const sched_abi.SlotConstViewOpaque) bool, S.commitsAtCull) else null,
        .prepare_commit = if (@hasDecl(S, "prepareCommit")) adapt(*const fn (*sched_abi.SlotViewOpaque) err_name.Result(void), S.prepareCommit) else null,
        .publish_live = if (@hasDecl(S, "publishLive")) adapt(*const fn (sched_abi.PublishCtx, *sched_abi.SlotViewOpaque, *pc_abi.HotPrefixCacheOpaque, []const u32) void, S.publishLive) else null,
        .commit_own = if (@hasDecl(S, "commitOwn")) adapt(*const fn (*pc_abi.HotPrefixCacheOpaque, *sched_abi.SlotViewOpaque, ?*generate_types.GeneratorOpaque, []const u32, ?[]trunk_types.SSMCheckpoint, usize) bool, S.commitOwn) else null,
        .cancelled_needs_checkpoints = if (@hasDecl(S, "cancelledNeedsCheckpoints")) &S.cancelledNeedsCheckpoints else null,
        .prepare_commit_label = if (@hasDecl(S, "prepare_commit_label")) S.prepare_commit_label else null,
        .cancelled_entry_label = if (@hasDecl(S, "cancelled_entry_label")) S.cancelled_entry_label else null,
        .log_checkpoints_kept = if (@hasDecl(S, "logCheckpointsKept")) &S.logCheckpointsKept else null,
        .handoff_history = if (@hasDecl(S, "handoffHistory")) adapt(*const fn (*sched_abi.SlotViewOpaque, []trunk_types.SSMCheckpoint) void, S.handoffHistory) else null,
        .mtp_head_commit = if (@hasDecl(S, "mtpHeadCommit")) adapt(*const fn (*TrunkOpaque, bool) ?sched_abi.HeadParts, S.mtpHeadCommit) else null,
        .restore_target = if (@hasDecl(S, "restoreTarget")) adapt(*const fn (*sched_abi.SlotViewOpaque, *TrunkOpaque) ?sched_abi.RestoreTarget, S.restoreTarget) else null,
        .restore_end = if (@hasDecl(S, "restoreEnd")) adapt(*const fn (*sched_abi.SlotViewOpaque, *TrunkOpaque) void, S.restoreEnd) else null,
        .restore_pause = if (@hasDecl(S, "restorePause")) adapt(*const fn (*sched_abi.SlotViewOpaque, *TrunkOpaque) void, S.restorePause) else null,
        .restore_resume = if (@hasDecl(S, "restoreResume")) adapt(*const fn (*sched_abi.SlotViewOpaque, *TrunkOpaque) void, S.restoreResume) else null,
        .write_through = if (@hasDecl(S, "writeThrough")) adapt(*const fn (*pc_abi.HotPrefixCacheOpaque, *sched_abi.SlotViewOpaque, *?u64, []const u32, pc_abi.MediaStamp, []trunk_types.SSMCheckpoint, bool, mlx.mlx_stream) bool, S.writeThrough) else null,
        .thought_grid = if (@hasDecl(S, "thoughtGrid")) adapt(*const fn (*const generate_types.GeneratorOpaque) ?u32, S.thoughtGrid) else null,
        .arm_thought_point = if (@hasDecl(S, "armThoughtPoint")) adapt(*const fn (*sched_abi.SlotViewOpaque, *generate_types.GeneratorOpaque, bool) void, S.armThoughtPoint) else null,
        .arm_decode_end_point = if (@hasDecl(S, "armDecodeEndPoint")) adapt(*const fn (*sched_abi.SlotViewOpaque, *generate_types.GeneratorOpaque, bool) void, S.armDecodeEndPoint) else null,
        .take_decode_end_point = if (@hasDecl(S, "takeDecodeEndPoint")) adapt(*const fn (*sched_abi.SlotViewOpaque, *pc_abi.HotPrefixCacheOpaque, *generate_types.GeneratorOpaque) ?generate_types.EndPoint, S.takeDecodeEndPoint) else null,
        .after_spec_block = if (@hasDecl(S, "afterSpecBlock")) adapt(*const fn (*sched_abi.SlotViewOpaque, *generate_types.GeneratorOpaque, []const u32) void, S.afterSpecBlock) else null,
        .end_request = if (@hasDecl(S, "endRequest")) &S.endRequest else null,
        .reset_for_retry = if (@hasDecl(S, "resetForRetry")) adapt(*const fn (*const sched_abi.SlotConstViewOpaque, *TrunkOpaque) void, S.resetForRetry) else null,
        .flush_resident = if (@hasDecl(S, "flushResident")) adapt(*const fn (*const sched_abi.LoadedViewOpaque, []const u8) void, S.flushResident) else null,
    };
}

fn buildKvOffload(comptime Mod: type) vtable.KvOffloadVTable {
    if (!@hasDecl(Mod, "kv_offload")) return .{};
    const K = Mod.kv_offload;
    return .{
        .declared = true,
        .policy = if (@hasDecl(K, "policy")) K.policy else .host_predictive_exact,
        .page_geometry = if (@hasDecl(K, "pageGeometry")) &K.pageGeometry else null,
        .spill_bytes_per_request = if (@hasDecl(K, "spillBytesPerRequest")) &K.spillBytesPerRequest else null,
    };
}

fn buildMemoryBill(comptime Mod: type) vtable.MemoryBillVTable {
    if (!@hasDecl(Mod, "memory_bill")) return .{};
    const MB = Mod.memory_bill;
    const has_opt = @hasDecl(MB, "OptionState");
    return .{
        .envelope_arch = if (@hasDecl(MB, "envelope_arch")) MB.envelope_arch else null,
        .has_mtp_tensors_for_config = if (@hasDecl(MB, "hasMtpTensorsForConfig")) &MB.hasMtpTensorsForConfig else null,
        .has_mtp_tensors = if (@hasDecl(MB, "hasMtpTensors")) &MB.hasMtpTensors else null,
        .disable_drafter = if (@hasDecl(MB, "disableDrafter")) &MB.disableDrafter else null,
        .catalog_resident_split = if (@hasDecl(MB, "catalogResidentSplit")) &struct {
            fn call(
                allocator: std.mem.Allocator,
                catalog: *const catalog_mod.CheckpointCatalog,
                config: *const ModelConfig,
                streamed: bool,
                want_vision: bool,
                mtp_on: bool,
                engine: bool,
                vision_bf16: bool,
            ) err_name.Result(?model_weights.ResidentSplit) {
                const param_count = @typeInfo(@TypeOf(MB.catalogResidentSplit)).@"fn".param_types.len;
                comptime std.debug.assert(param_count == 7 or param_count == 8);
                const res = if (comptime param_count == 8)
                    MB.catalogResidentSplit(allocator, catalog, config, streamed, want_vision, mtp_on, engine, vision_bf16)
                else
                    MB.catalogResidentSplit(allocator, catalog, config, streamed, want_vision, mtp_on, engine);
                return err_name.Result(?model_weights.ResidentSplit).from(res);
            }
        }.call else null,
        .parse_flag = if (has_opt and @hasDecl(MB, "parseFlag")) &struct {
            fn call(box: *handles.OptionStateBox, args: []const []const u8, i: *usize) ?config_types.FlagParseResult {
                return MB.parseFlag(box.ensure(MB.OptionState), args, i);
            }
        }.call else null,
        .fill_flag_use = if (has_opt and @hasDecl(MB, "fillFlagUse")) &struct {
            fn call(box: *const handles.OptionStateBox, use: *config_types.LaunchFlagUse) void {
                const st: MB.OptionState = if (box.get(MB.OptionState)) |p| p.* else .{};
                MB.fillFlagUse(st, use);
            }
        }.call else null,
        .apply_config = if (has_opt and @hasDecl(MB, "applyConfig")) &struct {
            fn call(box: *const handles.OptionStateBox, cfg: *ModelConfig) void {
                const st: MB.OptionState = if (box.get(MB.OptionState)) |p| p.* else .{};
                MB.applyConfig(st, cfg);
            }
        }.call else null,
    };
}

fn buildOfflineHost(comptime Mod: type) vtable.OfflineVTable {
    if (!@hasDecl(Mod, "kld")) return .{};
    const K = Mod.kld;
    return .{
        .hidden_capture_width = if (@hasDecl(K, "hiddenCaptureWidth")) &K.hiddenCaptureWidth else null,
        .imatrix_naming = if (@hasDecl(K, "imatrix_naming")) K.imatrix_naming else null,
    };
}

fn buildOffline(comptime Mod: type) vtable.OfflineVTable {
    if (!@hasDecl(Mod, "kld")) return .{};
    const K = Mod.kld;
    return .{
        .hidden_capture_width = if (@hasDecl(K, "hiddenCaptureWidth")) &K.hiddenCaptureWidth else null,
        .refuse = if (@hasDecl(K, "refuse")) adapt(*const fn (*const ModelConfig, kld_abi.Options) err_name.Result(void), K.refuse) else null,
        .before_load = if (@hasDecl(K, "beforeLoad")) adapt(*const fn (*ModelConfig, kld_abi.Options) err_name.Result(void), K.beforeLoad) else null,
        .after_unload = if (@hasDecl(K, "afterUnload")) &K.afterUnload else null,
        .try_run = if (@hasDecl(K, "tryRun")) adapt(*const fn (std.mem.Allocator, std.Io, kld_abi.Options, *kld_abi.Out) err_name.Result(bool), K.tryRun) else null,
        .after_load = if (@hasDecl(K, "afterLoad")) adapt(*const fn (*TrunkOpaque, ModelConfig, KVQuantConfig) err_name.Result(void), K.afterLoad) else null,
        .set_loop_arm = if (@hasDecl(K, "setLoopArm")) adapt(*const fn (std.mem.Allocator, *TrunkOpaque, *ModelConfig, loop_spec.SweepArm) err_name.Result(void), K.setLoopArm) else null,
        .capture_prompt_chunks = if (@hasDecl(K, "capturePromptChunks")) &struct {
            fn call(a: std.mem.Allocator, loaded_opaque: *kld_abi.LoadedOpaque, ctx: *ForwardCtx, ids: []const u32, writer: *hidden_capture.Writer, chunk: usize) err_name.Result(?mlx.mlx_array) {
                const loaded = kld.Loaded.fromOpaque(loaded_opaque);
                const saved_io = loaded.io;
                loaded.io = io_util.local(saved_io);
                defer loaded.io = saved_io;
                return .from(K.capturePromptChunks(a, loaded, ctx, ids, writer, chunk));
            }
        }.call else null,
        .imatrix_naming = if (@hasDecl(K, "imatrix_naming")) K.imatrix_naming else null,
    };
}
