//! The scheduler's view of an arch. `scheduler.zig` and `slot_admission.zig` keep the ticks, the queues and the
//! admission order; what differs per arch (what batches, what a request owns, how it commits, restores and writes
//! through) is dispatched at runtime through `arch/vtable.zig` (`SchedVTable`), passing zero-allocation
//! `sched_types.SlotView` / `sched_types.LoadedView` adapters so no arch module ever imports `scheduler.zig`
//! or `model_registry.zig`.
//!
//! Inference thread only, except `facts`, `batches` and `rowCap`, which read a config.
const std = @import("std");
const arch_config = @import("config.zig");
const arch_handle = @import("handle.zig");
const arch_prefix = @import("prefix.zig");
const meta = @import("meta.zig");
const sched_types = @import("sched_types.zig");
const sched_parked = @import("sched_parked.zig");
const vtable = @import("vtable.zig");
const ablation = @import("../ablation.zig");
const cache_transfer = @import("../cache_transfer.zig");
const generate = @import("../generate.zig");
const kv_quant = @import("../kv_quant.zig");
const mlx = @import("../tensor.zig");
const model = @import("../model.zig");
const model_handle = @import("../model_handle.zig");
const model_registry = @import("../model_registry.zig");
const pc = @import("../prefix_cache_client.zig");
const sampler = @import("../sampler_types.zig");
const scheduler = @import("../scheduler/state.zig");
const vision_queue = @import("../media_types.zig");
const split = @import("../unit_split.zig");
const billing_call = @import("../billing/engine_call.zig");
const trunk = @import("../trunk.zig");

const Tag = meta.Tag;
const Slot = scheduler.Slot;
const Scheduler = scheduler.Scheduler;
const Generator = generate.Generator;
const Trunk = trunk.Trunk;
const ForwardCtx = model_handle.ForwardCtx;
const ModelConfig = model.ModelConfig;

pub const NativeRequest = sched_types.NativeRequest;
pub const ThoughtPoint = sched_types.ThoughtPoint;
pub const Facts = sched_types.Facts;
pub const TickClass = sched_types.TickClass;
pub const BatchArm = sched_types.BatchArm;
pub const RestoreTarget = sched_types.RestoreTarget;
pub const ColdLoad = sched_types.ColdLoad;
pub const HeadParts = sched_types.HeadParts;
pub const CoolerRows = sched_types.CoolerRows;
pub const RowCapOverride = sched_types.RowCapOverride;
pub const hwJoinedRowsMax = sched_types.hwJoinedRowsMax;
pub const streamed_cold_headroom = sched_types.streamed_cold_headroom;
pub const streamedRowsCap = sched_types.streamedRowsCap;
pub const JoinedRowsSpec = sched_types.JoinedRowsSpec;
pub const joinedCoolerRows = sched_types.joinedCoolerRows;
pub const ParkedAsk = sched_types.ParkedAsk;
pub const LoadedView = sched_types.LoadedView;
pub const SlotView = sched_types.SlotView;
pub const SlotConstView = sched_types.SlotConstView;
pub const PublishCtx = sched_types.PublishCtx;
pub const BatchCtx = sched_types.BatchCtx;

fn syncParkedRaw(raw: *anyopaque) callconv(.c) void {
    const entry: *model_registry.LoadedModel = @ptrCast(@alignCast(raw));
    if (comptime split.call_model_load_billing_extern) {
        billing_call.staticBillSyncParked(entry);
    } else {
        @import("module_root").model_load_billing_backend.static_bill.syncParked(entry);
    }
}

fn setFusedSampleRaw(raw: *anyopaque, has_token: bool, token: i32) callconv(.c) void {
    const slot: *Slot = @ptrCast(@alignCast(raw));
    slot.setFusedSample(if (has_token) token else null);
}

fn publishSpecBlockRaw(sch_raw: *anyopaque, slot_raw: *anyopaque, gen: *Generator, tokens_ptr: [*]const u32, tokens_len: usize) callconv(.c) void {
    if (comptime split.call_scheduler_extern) unreachable;
    const sch: *Scheduler = @ptrCast(@alignCast(sch_raw));
    const slot: *Slot = @ptrCast(@alignCast(slot_raw));
    @import("module_root").scheduler_backend.scheduler.publishSpeculativeBlock(sch, slot, gen, tokens_ptr[0..tokens_len]);
}

pub fn batchCtx(sch: *Scheduler) BatchCtx {
    return .{
        .io = sch.io,
        .sch_raw = @ptrCast(sch),
        .publish_spec_block_fn = &publishSpecBlockRaw,
    };
}

pub fn loadedView(entry: *model_registry.LoadedModel) LoadedView {
    return .{
        .raw = @ptrCast(entry),
        .config = entry.config,
        .trunk = if (entry.handle) |h| arch_handle.trunk(h) else null,
        .prefix_cache = if (entry.prefix_cache) |*hc| hc else null,
        .tokenizer = entry.tokenizer,
        .sync_parked_fn = &syncParkedRaw,
    };
}

pub fn publishCtx(sch: *Scheduler) PublishCtx {
    return .{
        .io = sch.io,
        .live_unflushed = &sch.live_unflushed,
    };
}

pub fn slotView(slot: *Slot, orig_idx: u16) SlotView {
    const pref_driver_started = switch (slot.exec_phase) {
        .prefilling => |p| if (p.driver) |sp| sp.hasStartedWork() else false,
        else => false,
    };
    const pref_hot_matched = switch (slot.exec_phase) {
        .prefilling => |p| if (p.driver) |sp| sp.hot_matched != 0 else false,
        else => false,
    };
    const skip_pc: ?*bool = switch (slot.exec_phase) {
        .prefilling => |*p| &p.skip_prefix_cache,
        else => null,
    };
    return .{
        .raw = @ptrCast(slot),
        .orig_idx = orig_idx,
        .model = loadedView(slot.model),
        .allocator = slot.allocator,
        .eos_token_ids = slot.eos_token_ids,
        .request_id = slot.request_id,
        .cache = &slot.cache,
        .moe_seq_offset = &slot.moe_seq_offset,
        .ssm_entries = slot.ssm_entries,
        .request = &slot.request,
        .ctx = &slot.ctx,
        .legacy_gen = &slot.legacy_gen,
        .full_prompt = slot.full_prompt,
        .sampling = slot.sampling,
        .max_tokens = slot.max_tokens,
        .has_tools = slot.has_tools,
        .enable_thinking = slot.enable_thinking,
        .enable_mtp = slot.enable_mtp,
        .has_mtp = slot.mtp != null,
        .vision_key = slot.vision_key,
        .cache_key = slot.cache_key,
        .media_start = slot.media_start,
        .media_chain = slot.media_chain,
        .mrope_pos = slot.mrope.pos,
        .has_vision_embeddings = slot.vision_embeddings != null,
        .has_deferred_media = slot.deferred_media != null,
        .prefill_driver_started = pref_driver_started,
        .prefill_hot_matched = pref_hot_matched,
        .share_prefill = if (slot.prefillDriver()) |sp| sp.sharedPrefix() else false,
        .skip_prefix_cache = skip_pc,
        .no_store_prefix_cache = slot.no_store_prefix_cache,
        .restored_disk = slot.restored_disk,
        .top_logprobs = slot.top_logprobs,
        .error_code = &slot.error_code,
        .cancelled = &slot.cancelled,
        .is_decoding = slot.state == .decoding,
        .finished = slot.finished,
        .cached_tokens = slot.cached_tokens,
        .ledger_state_bytes = if (slot.ledger) |lg| lg.state() else 0,
        .set_fused_sample_fn = &setFusedSampleRaw,
    };
}

pub fn slotViewConst(slot: *const Slot) SlotConstView {
    const pref_driver_started = switch (slot.exec_phase) {
        .prefilling => |p| if (p.driver) |sp| sp.hasStartedWork() else false,
        else => false,
    };
    const pref_hot_matched = switch (slot.exec_phase) {
        .prefilling => |p| if (p.driver) |sp| sp.hot_matched != 0 else false,
        else => false,
    };
    return .{
        .orig_idx = 0,
        .model = loadedView(slot.model),
        .request_id = slot.request_id,
        .cache = &slot.cache,
        .moe_seq_offset = &slot.moe_seq_offset,
        .ssm_entries = slot.ssm_entries,
        .request = &slot.request,
        .ctx = &slot.ctx,
        .legacy_gen = &slot.legacy_gen,
        .full_prompt = slot.full_prompt,
        .sampling = slot.sampling,
        .max_tokens = slot.max_tokens,
        .has_tools = slot.has_tools,
        .enable_thinking = slot.enable_thinking,
        .enable_mtp = slot.enable_mtp,
        .has_mtp = slot.mtp != null,
        .vision_key = slot.vision_key,
        .cache_key = slot.cache_key,
        .media_start = slot.media_start,
        .media_chain = slot.media_chain,
        .mrope_pos = slot.mrope.pos,
        .has_vision_embeddings = slot.vision_embeddings != null,
        .has_deferred_media = slot.deferred_media != null,
        .prefill_driver_started = pref_driver_started,
        .prefill_hot_matched = pref_hot_matched,
        .skip_prefix_cache = slot.skipPrefixCache(),
        .no_store_prefix_cache = slot.no_store_prefix_cache,
        .restored_disk = slot.restored_disk,
        .top_logprobs = slot.top_logprobs,
        .cancelled = &slot.cancelled,
        .is_decoding = slot.state == .decoding,
        .finished = slot.finished,
        .cached_tokens = slot.cached_tokens,
        .ledger_state_bytes = if (slot.ledger) |lg| lg.state() else 0,
    };
}

fn tagOfConfig(config: ?*const ModelConfig) ?Tag {
    return arch_config.tagOf(config orelse return null);
}

fn tagOfSlot(slot: *const Slot) ?Tag {
    if (slot.model.handle) |h| return tagOfModel(arch_handle.trunk(h));
    return tagOfConfig(slot.model.config);
}

fn tagOfModel(xfm: *const Trunk) ?Tag {
    return tagOfConfig(&xfm.config);
}

/// Whether `slot`'s queued prompt may join a packed multi-prompt prefill group (the arch's own eligibility,
/// `packedPrefillEligible`); false for archs that declare none. Read by the inference loop's group formation.
pub fn packedPrefillEligible(slot: *const Slot) bool {
    return packedPrefillTokens(slot) != null;
}

/// Pure estimate helper behind `packedPrefillTokens`: defaults `estimate` to `full_prompt.len -| cached_tokens`,
/// passes `&estimate` via `packed_tokens_hint`, and returns the (possibly narrowed) estimate when `eligibleFn` accepts.
pub fn packedPrefillTokensWith(
    slot: *const Slot,
    comptime eligibleFn: fn (*const sched_types.SlotConstView) bool,
) ?usize {
    var view = slotViewConst(slot);
    var estimate = view.full_prompt.len -| view.cached_tokens;
    view.packed_tokens_hint = &estimate;
    return if (eligibleFn(&view)) estimate else null;
}

/// Estimated uncached width for recruitment. Only PackedGroup.arrive, after
/// prefix lookup, can admit the actual chunk and tail against both limits.
pub fn packedPrefillTokens(slot: *const Slot) ?usize {
    const tag = tagOfSlot(slot) orelse return null;
    const f = vtable.get(tag).sched.packed_prefill_eligible orelse return null;
    var view = slotViewConst(slot);
    var estimate = view.full_prompt.len -| view.cached_tokens;
    view.packed_tokens_hint = &estimate;
    return if (f(view.toOpaqueConst())) estimate else null;
}

/// Maximum total tokens one packed prefill group may pack for `xfm` without exceeding Cooler's wide arena / ids cap.
pub fn packedMaxTokens(xfm: *const Trunk) usize {
    const tag = tagOfModel(xfm) orelse return 0;
    const f = vtable.get(tag).sched.packed_max_tokens orelse return 0;
    return f(xfm.toOpaqueConst());
}

/// Packed multi-prompt prefill dispatch routed through the model's arch.
pub fn forwardPrefillRows(
    xfm: *Trunk,
    token_rows: []const mlx.mlx_array,
    ctxs: []const *ForwardCtx,
    rows: []const *model_handle.PrefilledRow,
) !void {
    const tag = tagOfModel(xfm) orelse return error.PackedPrefillUnsupported;
    const f = vtable.get(tag).sched.forward_prefill_rows orelse return error.PackedPrefillUnsupported;
    return f(xfm.toOpaque(), token_rows, ctxs, rows).unwrap();
}

pub fn facts(config: *const ModelConfig) Facts {
    const tag = tagOfConfig(config) orelse return .{};
    var f: Facts = if (vtable.get(tag).sched.facts) |fn_ptr| fn_ptr(config) else .{};
    f.row_cap = rowCap(config);
    f.pads_batch = padsBatch(config);
    return f;
}

/// An arch's explicit decode row-cap override below `hwJoinedRowsMax()`, if it declares one.
pub fn rowCapOverride(config: *const ModelConfig) ?RowCapOverride {
    const tag = tagOfConfig(config) orelse return null;
    return vtable.get(tag).sched.row_cap_override;
}

/// An arch's static/hardware decode row cap before a model is loaded, independent of runtime cache slots or residency.
pub fn staticRowCap(config: *const ModelConfig) ?usize {
    const tag = tagOfConfig(config) orelse return null;
    const sv = vtable.get(tag).sched;
    const hw_max = hwJoinedRowsMax();
    var cap: usize = if (sv.row_cap_override) |ov|
        @min(hw_max, ov.rows)
    else if (sv.has_cooler_rows)
        hw_max
    else
        return null;
    if (sv.max_concurrent_slots) |mc| cap = @min(cap, mc);
    return cap;
}

const no_cooler_rows = "its arch declares no Cooler rows";

/// The rows of a Cooler load of `config`. An arch with Sushi Cooler declares them (a compile error otherwise,
/// `arch/vtable_builder.zig`); only an arch that is never a Cooler load takes the one-row default.
pub fn coolerRows(config: *const ModelConfig) CoolerRows {
    const tag = tagOfConfig(config) orelse return .{ .rows = 1, .why = no_cooler_rows };
    const f = vtable.get(tag).sched.cooler_rows orelse return .{ .rows = 1, .why = no_cooler_rows };
    return f(config);
}

/// A load on Sushi Cooler batches when its arch batches and its Cooler rows are more than one; on MLX the arch answers.
pub fn coolerBatches(on_engine: bool, rows: CoolerRows, arch_batches: bool) bool {
    return arch_batches and (!on_engine or rows.rows > 1);
}

/// A load on Sushi Cooler carries at most its Cooler rows, under the arch's own cap; on MLX the arch's cap stands.
pub fn coolerRowCap(on_engine: bool, rows: CoolerRows, arch_cap: ?usize) ?usize {
    if (!on_engine) return arch_cap;
    return @min(arch_cap orelse rows.rows, rows.rows);
}

/// True when `config` is a single-request streamed load whose arch suppresses joined rows at `--max-concurrent 1`
/// (declared by the arch via `single_request_streamed_one_row = true`). Non-streamed resident loads and arches
/// that keep joined rows at `max_concurrent <= 1` return false.
pub fn singleRequestStreamedOneRow(config: *const ModelConfig) bool {
    if (!config.expert_streaming or config.expert_resident or config.max_concurrent > 1) return false;
    const tag = tagOfConfig(config) orelse return false;
    return vtable.get(tag).sched.single_request_streamed_one_row;
}

/// The load line of a Cooler load's rows; null for a load on MLX.
pub fn coolerRowsLine(buf: []u8, config: *const ModelConfig) ?[]const u8 {
    var rows = coolerRows(config);
    // A scheduling ceiling can exceed the shared forward's row buffers.
    rows.rows = @min(rows.rows, trunk.MAX_BATCH_ROWS);
    if (singleRequestStreamedOneRow(config) and rows.rows > 1) {
        return coolerRowsLineOf(buf, true, .{
            .rows = 1,
            .why = "single-request streamed load (--max-concurrent 1)",
        });
    }
    return coolerRowsLineOf(buf, true, rows);
}

pub fn coolerRowsLineOf(buf: []u8, on_engine: bool, rows: CoolerRows) ?[]const u8 {
    if (!on_engine) return null;
    if (rows.rows > 1) return std.fmt.bufPrint(buf, "[cooler] one forward carries {d} rows{s}{s}", .{ rows.rows, if (rows.note != null) "; " else "", rows.note orelse "" }) catch null;
    return std.fmt.bufPrint(buf, "[cooler] one forward carries one row: {s}", .{rows.why orelse no_cooler_rows}) catch null;
}

/// Does this config decode concurrent slots as one batch? A Cooler load answers through its Cooler rows.
pub fn batches(config: *const ModelConfig) bool {
    const tag = tagOfConfig(config) orelse return false;
    const f = vtable.get(tag).sched.batches orelse return false;
    if (!f(config)) return false;
    return coolerBatches(true, coolerRows(config), true);
}

/// The rows one batched forward carries for this config, bounded by its Cooler rows.
pub fn rowCap(config: *const ModelConfig) ?usize {
    const tag = tagOfConfig(config) orelse return null;
    const cap = if (vtable.get(tag).sched.row_cap) |f| f(config) else null;
    return coolerRowCap(true, coolerRows(config), cap);
}

/// The loaded model batches (the config's answer, and the layers it built) through its Cooler rows.
pub fn modelBatches(xfm: *const Trunk) bool {
    const tag = tagOfModel(xfm) orelse return false;
    const f = vtable.get(tag).sched.model_batches orelse return false;
    if (!f(xfm.toOpaqueConst())) return false;
    return coolerBatches(true, coolerRows(&xfm.config), true);
}

/// Whether the slot whose context this is can merge into this tick's batch; one that cannot yet decodes serially.
pub fn readyToBatch(xfm: *const Trunk, ctx: *ForwardCtx) bool {
    const tag = tagOfModel(xfm) orelse return true;
    const f = vtable.get(tag).sched.ready_to_batch orelse return true;
    return f(xfm.toOpaqueConst(), ctx);
}

/// A batched group's slots each carry their own length; the forward pads them to the longest unless the arch's
/// rows read each slot's own cache.
pub fn padsBatch(config: *const ModelConfig) bool {
    const tag = tagOfConfig(config) orelse return true;
    const f = vtable.get(tag).sched.pads_batch orelse return true;
    return f(config);
}

/// The kernel the group takes this tick, null when the arch has none ready.
pub fn batchArm(xfm: *Trunk, ctxs: []const *ForwardCtx) ?BatchArm {
    const tag = tagOfModel(xfm) orelse return null;
    const f = vtable.get(tag).sched.batch_arm orelse return null;
    return f(xfm.toOpaque(), ctxs);
}

/// One batched forward over `batch`. Returns each remaining row's logits, in the order of the (possibly shortened)
/// `batch`.
pub fn batchedForward(
    sch: *Scheduler,
    allocator: std.mem.Allocator,
    xfm: *Trunk,
    batch: *[]*Slot,
    next_tokens: []const u32,
    ctxs: []const *ForwardCtx,
    rope_offsets: []const u32,
    arm: BatchArm,
    hidden_rows: ?*?[]mlx.mlx_array,
) ![]mlx.mlx_array {
    const tag = tagOfModel(xfm) orelse return error.NoBatchedKernel;
    const f = vtable.get(tag).sched.batched_forward orelse return error.NoBatchedKernel;
    const n = batch.*.len;
    if (n > trunk.MAX_BATCH_ROWS) return error.BatchTooWide;
    var views_storage: [trunk.MAX_BATCH_ROWS]SlotView = undefined;
    var view_ptrs_storage: [trunk.MAX_BATCH_ROWS]*SlotView = undefined;
    var orig_slots: [trunk.MAX_BATCH_ROWS]*Slot = undefined;
    for (batch.*, 0..) |s, i| {
        orig_slots[i] = s;
        views_storage[i] = slotView(s, @intCast(i));
        view_ptrs_storage[i] = &views_storage[i];
    }
    var view_batch: []*SlotView = view_ptrs_storage[0..n];
    const bctx = batchCtx(sch);
    const logits = try f(bctx.toOpaqueConst(), allocator, xfm.toOpaque(), @ptrCast(&view_batch), next_tokens, ctxs, rope_offsets, arm, hidden_rows).unwrap();
    for (view_batch, 0..) |v, i| {
        batch.*[i] = orig_slots[v.orig_idx];
    }
    batch.* = batch.*[0..view_batch.len];
    return logits;
}

/// A joined tick's draws on a load whose arch plans its samples: each row through its own request's planned root.
/// True when the arch drew every row; false leaves the tick to `sampler.sampleRows`.
pub fn sampleJoinedRows(xfm: *Trunk, gens: []const *generate.Generator, rows: []const mlx.mlx_array, params: []sampler.SamplingParams, out: []i32) !bool {
    const tag = tagOfModel(xfm) orelse return false;
    const f = vtable.get(tag).sched.sample_joined_rows orelse return false;
    const opaque_gens: []const *generate.GeneratorOpaque = @as([*]const *generate.GeneratorOpaque, @ptrCast(gens.ptr))[0..gens.len];
    return f(xfm.toOpaque(), opaque_gens, rows, params, out).unwrap();
}

/// Completes batched tick cost/gate observation after sampling and token-sink emit finish.
pub fn observeBatchedTick(xfm: *Trunk, tick_ns: u64) void {
    const tag = tagOfModel(xfm) orelse return;
    if (vtable.get(tag).sched.observe_batched_tick) |f| f(xfm.toOpaque(), tick_ns);
}

/// Whether the arch runs joined decode rows outside a scheduler (`rowsForward`); one whose rows need a request's
/// own state from the scheduler does not.
pub fn hasRowsForward(xfm: *const Trunk) bool {
    const tag = tagOfModel(xfm) orelse return false;
    return vtable.get(tag).sched.has_rows_forward;
}

/// One forward of joined decode rows outside a scheduler (a Cooler load's served warm), as `batchedForward` runs
/// them for `arm`, for an arch with `hasRowsForward`.
pub fn rowsForward(xfm: *Trunk, next_tokens: []const u32, ctxs: []const *ForwardCtx, rope_offsets: []const u32, arm: BatchArm, hidden_rows: ?*?[]mlx.mlx_array) ![]mlx.mlx_array {
    const tag = tagOfModel(xfm) orelse return error.NoBatchedKernel;
    const f = vtable.get(tag).sched.rows_forward orelse return error.NoBatchedKernel;
    return f(xfm.toOpaque(), next_tokens, ctxs, rope_offsets, arm, hidden_rows).unwrap();
}

/// Plain decode rows are priced by the grouped-MTP planner as they run (its cost table learns from them).
pub fn plannerObservesPlainRows(xfm: *const Trunk) bool {
    const tag = tagOfModel(xfm) orelse return false;
    const f = vtable.get(tag).sched.planner_observes_plain_rows orelse return false;
    return f(xfm.toOpaqueConst());
}

pub fn tickClass(slot: *const Slot) TickClass {
    const tag = tagOfSlot(slot) orelse return .none;
    const f = vtable.get(tag).sched.tick_class orelse return .none;
    const view = slotViewConst(slot);
    return f(view.toOpaqueConst());
}

/// Can this slot's MTP round join the grouped verify?
pub fn mtpGroupable(slot: *const Slot) bool {
    const tag = tagOfSlot(slot) orelse return false;
    const f = vtable.get(tag).sched.mtp_groupable orelse return false;
    const view = slotViewConst(slot);
    return f(view.toOpaqueConst());
}

/// Whether this slot's next decode tick is strictly narrow (never invokes `beginWide` or wide-phase fallback) and
/// safe to execute inside a hosted fill-wait tick while another model's Cooler execution is suspended.
pub fn allowsHostedNarrow(slot: *const Slot) bool {
    const tag = tagOfSlot(slot) orelse return true;
    const f = vtable.get(tag).sched.allows_hosted_narrow orelse return true;
    const view = slotViewConst(slot);
    return f(view.toOpaqueConst());
}

/// Does another slot of this one's model decode this tick (a drafting slot or a plain batchable one)?
pub fn rowsInCompany(slot: *const Slot, drafting: []const *Slot, plain: []const *Slot) bool {
    var company: usize = 0;
    for (drafting) |other| company += @intFromBool(other.model == slot.model);
    for (plain) |other| company += @intFromBool(other.model == slot.model);
    return company >= rowsCompanyMin(slot);
}

/// How many slots of one model decoding at once make a drafting slot ride a plain row: the arch's crossover, else two.
fn rowsCompanyMin(slot: *const Slot) usize {
    const tag = tagOfSlot(slot) orelse return 2;
    return vtable.get(tag).sched.rows_company_min;
}

/// The fewest rows one joined forward of the model runs, one or two: a group the tick's filter leaves narrower ticks its
/// row as a single slot.
pub fn joinedRowsMin(xfm: *const Trunk) usize {
    const tag = tagOfModel(xfm) orelse return 1;
    return vtable.get(tag).sched.joined_rows_min;
}

/// The state a new slot owns beside its KV cache; null where the arch keeps none per request.
pub fn initRequest(allocator: std.mem.Allocator, config: *const ModelConfig) !?NativeRequest {
    const tag = tagOfConfig(config) orelse return null;
    const sr = vtable.get(tag).state.slot_request orelse return null;
    const f = sr.init_request orelse return null;
    return try f(allocator, config).unwrap();
}

/// The arch refuses a KV scheme it does not hold.
pub fn checkKvQuant(config: *const ModelConfig, kv: kv_quant.KVQuantConfig) !void {
    const tag = tagOfConfig(config) orelse return;
    if (vtable.get(tag).sched.check_kv_quant) |f| try f(config, kv).unwrap();
}

/// The arch's cold-load bill; null leaves the generic one.
pub fn coldLoadBill(load: ColdLoad) !?u64 {
    const tag = tagOfConfig(load.config) orelse return null;
    const f = vtable.get(tag).sched.cold_load_bill orelse return null;
    return try f(load).unwrap();
}

/// Resident bytes of the request state the slot owns beside its KV cache.
pub fn requestBytes(slot: *const Slot) u64 {
    return if (slot.request) |*request| request.residentBytes() else 0;
}

/// Bytes of request state that live in the model, not in the slot.
pub const modelStateBytes = sched_parked.modelStateBytes;

/// Bytes of the state a model keeps between requests for the next one to take over; a live slot of the model bills
/// them as `modelStateBytes`.
pub const parkedStateBytes = sched_parked.parkedStateBytes;

/// Admission takes the room of the state a model parks: it reaches SSD where it keeps restore points, and is released.
/// An arch that parks several conversations (`arch/seats.zig`) releases the least recently used until `ask.bytes` went.
pub const releaseParked = sched_parked.releaseParked;

/// What the model parks beside its running requests, which none of them bills (`modelStateBytes`): the other
/// conversations of a load that keeps one a request. 0 for a model that parks one state, which its request takes.
pub const parkedBesideLive = sched_parked.parkedBesideLive;

fn configOfSlot(slot: *const Slot) ?*const ModelConfig {
    if (slot.model.handle) |h| return &arch_handle.trunk(h).config;
    return slot.model.config;
}

/// Frees the slot's GPU-backed KV, SSM/QSA, Generator, ring-checkpoint, and vision buffers before
/// the ledger reservation is returned, so queued requests never race with a draining slot's VRAM.
fn releaseSlotGpuState(slot: *Slot) void {
    if (slot.legacy_gen) |*gen| gen.releaseGpuState(slot.allocator);
    slot.exec_phase.deinitSalvage();
    slot.cache.ring_marks = &.{};
    slot.ring_cps.deinit();
    for (slot.cache.entries) |*e| trunk.resetKVEntry(e);
    slot.cache.step = 0;
    if (slot.ssm_entries) |entries| {
        for (entries) |*e| {
            trunk.ssmFreeSpecCapture(e);
            trunk.ssm_cache.ssmFreeFixed(e);
            if (e.conv_state.ctx != null) {
                _ = mlx.mlx_array_free(e.conv_state);
                e.conv_state = .{ .ctx = null };
            }
            if (e.ssm_state.ctx != null) {
                _ = mlx.mlx_array_free(e.ssm_state);
                e.ssm_state = .{ .ctx = null };
            }
            arch_prefix.aux.ssmFreeQsaState(e);
            e.initialized = false;
        }
        // Detach from any `PersistentSsmGroup` (leaving `group.layers` intact for siblings) so
        // repacks skip this dead slot while `drainSlots` still drops it by `entries.ptr`.
        trunk.ssm_cache.ssmDetachFromGroup(entries);
    }
    if (slot.vision_embeddings) |ve| {
        vision_queue.freeVisionArray(ve);
        slot.vision_embeddings = null;
        slot.ctx.vision_embeddings = null;
    }
}

/// A slot the inference thread stops touching releases the state a later admission would otherwise read as held: an
/// arch that keeps a conversation's state for its next turn parks it first (`parkState`, or its request's own `reset`).
pub fn releaseState(slot: *Slot) void {
    if (tagOfSlot(slot)) |tag| {
        if (vtable.get(tag).sched.park_state) |f| {
            var view = slotView(slot, 0);
            f(view.toOpaque());
        }
    }
    if (slot.request) |*request| request.reset();
    releaseSlotGpuState(slot);
    if (configOfSlot(slot) != null) {
        mlx.engine.close();
        mlx.engine.trim();
    }
}

/// A cancelled decode-phase slot commits at the cull when its request state is reset right after, or is the model's
/// own (an arch's `commitsAtCull`): the next exclusive request takes that state over.
pub fn commitsAtCull(slot: *const Slot) bool {
    if (slot.request != null) return true;
    const tag = tagOfSlot(slot) orelse return false;
    const f = vtable.get(tag).sched.commits_at_cull orelse return false;
    const view = slotViewConst(slot);
    return f(view.toOpaqueConst());
}

/// Readies the slot's state for a commit; an error leaves the request uncommitted.
pub fn prepareCommit(slot: *Slot) !void {
    const tag = tagOfSlot(slot) orelse return;
    if (vtable.get(tag).sched.prepare_commit) |f| {
        var view = slotView(slot, 0);
        try f(view.toOpaque()).unwrap();
    }
}

/// The request over the arch's model state finished with `tokens`.
pub fn publishLive(sch: *Scheduler, slot: *Slot, hc: *pc.HotPrefixCache, tokens: []const u32) void {
    const tag = tagOfSlot(slot) orelse return;
    if (vtable.get(tag).sched.publish_live) |f| {
        var view = slotView(slot, 0);
        f(publishCtx(sch), view.toOpaque(), hc.toOpaque(), tokens);
    }
}

/// The arch commits the slot its own way (true), or leaves the generic commit to the caller (false). `gen` is null
/// for a prefill the client cancelled.
pub fn commitOwn(
    hc: *pc.HotPrefixCache,
    slot: *Slot,
    gen: ?*Generator,
    tokens: []const u32,
    cps: ?[]trunk.SSMCheckpoint,
    prompt_len: usize,
) bool {
    const tag = tagOfSlot(slot) orelse return false;
    const f = vtable.get(tag).sched.commit_own orelse return false;
    var view = slotView(slot, 0);
    return f(hc.toOpaque(), view.toOpaque(), if (gen) |g| g.toOpaque() else null, tokens, cps, prompt_len);
}

/// A prefill the client cancelled keeps nothing unless it salvaged checkpoints.
pub fn cancelledNeedsCheckpoints(slot: *const Slot) bool {
    const tag = tagOfSlot(slot) orelse return false;
    const f = vtable.get(tag).sched.cancelled_needs_checkpoints orelse return false;
    return f();
}

/// What the arch's `prepareCommit` readies, for the line that says it failed.
pub fn prepareCommitLabel(slot: *const Slot) []const u8 {
    const tag = tagOfSlot(slot) orelse return "commit preparation";
    return vtable.get(tag).sched.prepare_commit_label orelse "commit preparation";
}

/// Who the cancelled-prefill line says would restore as a miss.
pub fn cancelledEntryLabel(slot: *const Slot) []const u8 {
    const tag = tagOfSlot(slot) orelse return "an entry";
    return vtable.get(tag).sched.cancelled_entry_label orelse "an entry";
}

/// A request keeps `kept` of the `max` checkpoints its admission would bill: the arch says so in the log.
pub fn logCheckpointsKept(slot: *const Slot, kept: u32, max: u32) void {
    const tag = tagOfSlot(slot) orelse return;
    if (vtable.get(tag).sched.log_checkpoints_kept) |f| f(kept, max, slot.full_prompt.len);
}

/// The newest checkpoint takes the slot's live indexer history as a view of its capacity buffer.
pub fn handoffHistory(slot: *Slot, cps: []trunk.SSMCheckpoint) void {
    const tag = tagOfSlot(slot) orelse return;
    if (vtable.get(tag).sched.handoff_history) |f| {
        var view = slotView(slot, 0);
        f(view.toOpaque(), cps);
    }
}

/// The in-checkpoint head's rows a commit stores beside the KV; null refuses the head's history.
pub fn mtpHeadCommit(slot: *const Slot, head: *Trunk, own_rows: bool) ?HeadParts {
    const tag = tagOfSlot(slot) orelse return .{};
    const f = vtable.get(tag).sched.mtp_head_commit orelse return .{};
    return f(head.toOpaque(), own_rows);
}

/// Where the lookup restores this slot's state, when the arch keeps it outside the SSM entries.
pub fn restoreTarget(slot: *Slot, xfm: *Trunk) ?RestoreTarget {
    const tag = tagOfSlot(slot) orelse return null;
    const f = vtable.get(tag).sched.restore_target orelse return null;
    var view = slotView(slot, 0);
    return f(view.toOpaque(), xfm.toOpaque());
}

/// The restore `restoreTarget` named is over: an arch that lent it a state takes the lend back.
pub fn restoreEnd(slot: *Slot, xfm: *Trunk) void {
    const tag = tagOfModel(xfm) orelse return;
    if (vtable.get(tag).sched.restore_end) |f| {
        var view = slotView(slot, 0);
        f(view.toOpaque(), xfm.toOpaque());
    }
}

/// The restore `restoreTarget` named has reads left that touch no state (`pc.PendingRestore`): an arch that lent it a
/// state takes the lend back until `restoreResume`, and the request keeps what it took.
pub fn restorePause(slot: *Slot, xfm: *Trunk) void {
    const tag = tagOfModel(xfm) orelse return;
    if (vtable.get(tag).sched.restore_pause) |f| {
        var view = slotView(slot, 0);
        f(view.toOpaque(), xfm.toOpaque());
    }
}

/// The lend `restorePause` took back, made again: for the restore's end, which `restoreEnd` follows.
pub fn restoreResume(slot: *Slot, xfm: *Trunk) void {
    const tag = tagOfModel(xfm) orelse return;
    if (vtable.get(tag).sched.restore_resume) |f| {
        var view = slotView(slot, 0);
        f(view.toOpaque(), xfm.toOpaque());
    }
}

/// A write-through prefill chunk the arch stores its own way (true), or the generic hybrid write (false).
/// `prompt_end`: the chunk is the prefill's last (`Generator.WriteThroughHook`).
pub fn writeThrough(
    hc: *pc.HotPrefixCache,
    slot: *Slot,
    entry_id: *?u64,
    prompt: []const u32,
    media: pc.MediaStamp,
    cps: []trunk.SSMCheckpoint,
    prompt_end: bool,
    s: mlx.mlx_stream,
) bool {
    const tag = tagOfSlot(slot) orelse return false;
    const f = vtable.get(tag).sched.write_through orelse return false;
    var view = slotView(slot, 0);
    return f(hc.toOpaque(), view.toOpaque(), entry_id, prompt, media, cps, prompt_end, s);
}

/// The pool grid of the arch's thought point; null leaves the head-driven grid.
pub fn thoughtGrid(slot: *const Slot, gen: *const Generator) ?u32 {
    const tag = tagOfSlot(slot) orelse return null;
    const f = vtable.get(tag).sched.thought_grid orelse return null;
    return f(gen.toOpaqueConst());
}

/// The arch's own thought point after prefill.
pub fn armThoughtPoint(slot: *Slot, gen: *Generator, tier_takes_points: bool) void {
    const tag = tagOfSlot(slot) orelse return;
    if (vtable.get(tag).sched.arm_thought_point) |f| {
        var view = slotView(slot, 0);
        f(view.toOpaque(), gen.toOpaque(), tier_takes_points);
    }
}

/// The arch's own decode-end restore point after prefill.
pub fn armDecodeEndPoint(slot: *Slot, gen: *Generator, checkpoints_on: bool) void {
    const tag = tagOfSlot(slot) orelse return;
    if (vtable.get(tag).sched.arm_decode_end_point) |f| {
        var view = slotView(slot, 0);
        f(view.toOpaque(), gen.toOpaque(), checkpoints_on);
    }
}

/// Captures the arch's own decode-end restore point before commit; null falls through to the shared SSM handover.
pub fn takeDecodeEndPoint(slot: *Slot, hc: *pc.HotPrefixCache, gen: *Generator) ?@import("../mtp_plan.zig").EndPoint {
    const tag = tagOfSlot(slot) orelse return null;
    const f = vtable.get(tag).sched.take_decode_end_point orelse return null;
    var view = slotView(slot, 0);
    return f(view.toOpaque(), hc.toOpaque(), gen.toOpaque());
}

/// A speculative block was published.
pub fn afterSpecBlock(slot: *Slot, gen: *Generator, block: []const u32) void {
    const tag = tagOfSlot(slot) orelse return;
    if (vtable.get(tag).sched.after_spec_block) |f| {
        var view = slotView(slot, 0);
        f(view.toOpaque(), gen.toOpaque(), block);
    }
}

/// A request ended on this model.
pub fn endRequest(config: *const ModelConfig) void {
    closeRequest(config);
    arch_handle.rest(config);
}

/// A request ended on this model, its slot still to be freed: the pool comes to rest once it is (`cooler.rest`).
pub fn closeRequest(config: *const ModelConfig) void {
    defer arch_handle.closeRequest(config);
    const tag = tagOfConfig(config) orelse return;
    if (vtable.get(tag).sched.end_request) |f| f(config);
}

/// A prefill is retried cold: what the arch holds across requests goes back to its start.
pub fn resetForRetry(slot: *const Slot, xfm: *Trunk) void {
    const tag = tagOfSlot(slot) orelse return;
    if (vtable.get(tag).sched.reset_for_retry) |f| {
        const view = slotViewConst(slot);
        f(view.toOpaqueConst(), xfm.toOpaque());
    }
}

/// The live restore points of a resident model reach SSD.
pub fn flushResident(entry: *model_registry.LoadedModel, why: []const u8) void {
    const tag = tagOfConfig(entry.config) orelse return;
    if (vtable.get(tag).sched.flush_resident) |f| {
        const lv = loadedView(entry);
        f(lv.toOpaqueConst(), why);
    }
}

pub fn capture(lm: LoadedView, a: std.mem.Allocator, session: []const u8, budget: cache_transfer.Budget) !cache_transfer.Snapshot {
    const t = lm.trunk orelse return error.UnsupportedModel;
    const f = vtable.get(t.arch).runtime.adaptive_capture orelse return error.UnsupportedModel;
    return f(lm.toOpaqueConst(), a, session, budget).unwrap();
}

pub fn parkAll(lm: LoadedView, a: std.mem.Allocator, io: std.Io, dst: *cache_transfer.ParkedExportStore, budget: cache_transfer.Budget) usize {
    const t = lm.trunk orelse return 0;
    const f = vtable.get(t.arch).runtime.adaptive_park_all orelse return 0;
    return f(lm.toOpaqueConst(), a, io, dst, budget);
}

pub fn attach(lm: LoadedView, session: []const u8, view: cache_transfer.Decoded, budget: cache_transfer.Budget, reg: ?*const ablation.Registry) !void {
    const t = lm.trunk orelse return error.UnsupportedModel;
    const f = vtable.get(t.arch).runtime.adaptive_attach orelse return error.UnsupportedModel;
    return f(lm.toOpaqueConst(), session, view, budget, reg).unwrap();
}

/// A slot of `config` over a transformer, for a face's own test.
pub fn testSlot(xfm: *Trunk, lm: *model_registry.LoadedModel, config: ModelConfig) Slot {
    xfm.config = config;
    lm.handle = arch_handle.fixtureHandle(xfm);
    lm.config = null;
    var slot = Slot.initForTest(std.testing.io, std.testing.allocator, lm);
    slot.model = lm;
    slot.request = null;
    slot.legacy_gen = null;
    return slot;
}

test "an unclaimed config has no facts, batches nothing and caps no rows" {
    var config = ModelConfig{ .model_type = "mistral" };
    try std.testing.expectEqual(Facts{}, facts(&config));
    try std.testing.expect(!batches(&config));
    try std.testing.expectEqual(@as(?usize, null), rowCap(&config));
}

test "batching per model type: what batches, and the rows one forward carries" {
    const Row = struct { model_type: []const u8, batches: bool, cap: ?usize };
    const qwen4_cap: ?usize = hwJoinedRowsMax();
    const rows = [_]Row{
        .{ .model_type = "qwen4_exp", .batches = true, .cap = qwen4_cap },
        .{ .model_type = "deepseek_v41", .batches = false, .cap = 1 },
        .{ .model_type = "mistral", .batches = false, .cap = null },
    };
    for (rows) |r| {
        if (meta.ofModelType(r.model_type) == null and model.isServedArch(r.model_type)) continue;
        var config = ModelConfig{ .model_type = r.model_type, .full_attention_interval = 4 };
        try std.testing.expectEqual(r.batches, batches(&config));
        try std.testing.expectEqual(r.cap, rowCap(&config));
    }
    if (meta.ofModelType("qwen4_exp") != null) {
        var cooler_q4 = ModelConfig{
            .model_type = "qwen4_exp",
            .full_attention_interval = 4,
            .expert_layout = .trellis_k4,
            .expert_quant_codebook = .spec1,
        };
        try std.testing.expect(batches(&cooler_q4));
        try std.testing.expectEqual(@as(?usize, hwJoinedRowsMax()), rowCap(&cooler_q4));
    }
}

test "Cooler rows: an arch that declares none serves one row on Sushi Cooler, and says why" {
    var config = ModelConfig{ .model_type = "mistral" };
    const r = coolerRows(&config);
    try std.testing.expectEqual(@as(usize, 1), r.rows);
    try std.testing.expectEqualStrings("its arch declares no Cooler rows", r.why.?);
}

test "Cooler rows gate admission on a Cooler load only: one row batches nothing, more rows cap the arch's own" {
    const one: CoolerRows = .{ .rows = 1, .why = "one" };
    const four: CoolerRows = .{ .rows = 4 };
    try std.testing.expect(coolerBatches(false, one, true));
    try std.testing.expect(!coolerBatches(false, four, false));
    try std.testing.expectEqual(@as(?usize, 8), coolerRowCap(false, one, 8));
    try std.testing.expectEqual(@as(?usize, null), coolerRowCap(false, four, null));
    try std.testing.expect(!coolerBatches(true, one, true));
    try std.testing.expect(!coolerBatches(true, four, false));
    try std.testing.expect(coolerBatches(true, four, true));
    try std.testing.expectEqual(@as(?usize, 4), coolerRowCap(true, four, 8));
    try std.testing.expectEqual(@as(?usize, 4), coolerRowCap(true, four, null));
    try std.testing.expectEqual(@as(?usize, 2), coolerRowCap(true, four, 2));
    try std.testing.expectEqual(@as(?usize, 1), coolerRowCap(true, one, 8));
}

test "Cooler rows: the load line names the rows, and at one row why; a load on MLX has none" {
    var buf: [256]u8 = undefined;
    try std.testing.expectEqualStrings("[cooler] one forward carries 4 rows", coolerRowsLineOf(&buf, true, .{ .rows = 4 }).?);
    try std.testing.expectEqualStrings("[cooler] one forward carries 4 rows; a cost", coolerRowsLineOf(&buf, true, .{ .rows = 4, .note = "a cost" }).?);
    try std.testing.expectEqualStrings("[cooler] one forward carries one row: its arch declares no Cooler rows", coolerRowsLineOf(&buf, true, .{ .rows = 1, .why = "its arch declares no Cooler rows" }).?);
    try std.testing.expect(coolerRowsLineOf(&buf, false, .{ .rows = 4 }) == null);
}

test "Cooler rows: singleRequestStreamedOneRow scopes strictly to opted-in streamed arches at max_concurrent <= 1" {
    var buf: [256]u8 = undefined;
    if (comptime meta.has("qwen4")) {
        var qwen_cfg = ModelConfig{
            .model_type = "qwen4_exp",
            .full_attention_interval = 4,
            .expert_layout = .trellis_k4,
            .expert_quant_codebook = .spec1,
            .max_concurrent = 1,
        };
        try std.testing.expect(!singleRequestStreamedOneRow(&qwen_cfg));
        const qline = coolerRowsLine(&buf, &qwen_cfg).?;
        try std.testing.expect(std.mem.indexOf(u8, qline, "single-request streamed load") == null);
        try std.testing.expect(std.mem.startsWith(u8, qline, "[cooler] one forward carries "));
    }
    if (comptime meta.has("dsv41")) {
        var ds_cfg = ModelConfig{
            .model_type = "deepseek_v41",
            .expert_streaming = true,
            .expert_resident = false,
            .expert_cache_slots = 113,
            .max_concurrent = 1,
        };
        try arch_config.populateReleaseStqForTest(&ds_cfg, "dsv41");
        try std.testing.expect(singleRequestStreamedOneRow(&ds_cfg));
        try std.testing.expectEqualStrings(
            "[cooler] one forward carries one row: single-request streamed load (--max-concurrent 1)",
            coolerRowsLine(&buf, &ds_cfg).?,
        );
        ds_cfg.max_concurrent = 4;
        try std.testing.expect(!singleRequestStreamedOneRow(&ds_cfg));
        try std.testing.expect(std.mem.startsWith(u8, coolerRowsLine(&buf, &ds_cfg).?, "[cooler] one forward carries 6 rows"));
        ds_cfg.expert_resident = true;
        ds_cfg.max_concurrent = 1;
        try std.testing.expect(!singleRequestStreamedOneRow(&ds_cfg));
        try std.testing.expect(std.mem.indexOf(u8, coolerRowsLine(&buf, &ds_cfg).?, "single-request streamed load") == null);
    }
}

test "Cooler rows: a streamed DeepSeek load serves one row and names why; a fully resident one joins rows and names their cost" {
    var config = ModelConfig{ .model_type = "deepseek_v41" };
    if (meta.ofModelType(config.model_type) == null) return error.SkipZigTest;
    config.expert_streaming = true;
    const streamed = coolerRows(&config);
    try std.testing.expectEqual(@as(usize, 1), streamed.rows);
    try std.testing.expect(std.mem.indexOf(u8, streamed.why.?, "stream") != null);
    config.expert_resident = true;
    const resident = coolerRows(&config);
    try std.testing.expect(resident.rows >= 8);
    try std.testing.expect(resident.why == null);
    try std.testing.expect(std.mem.indexOf(u8, resident.note.?, "exact arm") != null);
}

test "only Flash-Next gates its long-context rules and caps its checkpoints; only the thinking-point archs arm one" {
    const Row = struct { model_type: []const u8, long_ctx: bool, caps: bool, thought: ThoughtPoint, release: bool, always: bool };
    const rows = [_]Row{
        .{ .model_type = "qwen4_exp", .long_ctx = true, .caps = true, .thought = .with_mtp, .release = false, .always = false },
        .{ .model_type = "deepseek_v41", .long_ctx = false, .caps = false, .thought = .off, .release = false, .always = true },
    };
    for (rows) |r| {
        if (meta.ofModelType(r.model_type) == null) continue;
        var config = ModelConfig{ .model_type = r.model_type };
        const f = facts(&config);
        try std.testing.expectEqual(r.long_ctx, f.long_ctx);
        try std.testing.expectEqual(config.longCtxGated(), f.long_ctx);
        try std.testing.expectEqual(r.caps, f.caps_ssm_checkpoints);
        try std.testing.expectEqual(r.thought, f.thought_point);
        try std.testing.expectEqual(r.release, f.releases_checkpoints);
        try std.testing.expectEqual(r.always, f.always_write_through);
        try std.testing.expectEqual(rowCap(&config), f.row_cap);
        try std.testing.expectEqual(padsBatch(&config), f.pads_batch);
    }
}

test "an arch with no request state restores into the SSM entries and commits the generic way" {
    inline for (.{"qwen4_exp"}) |model_type| {
        if (meta.ofModelType(model_type) != null) {
            var xfm: Trunk = undefined;
            var lm: model_registry.LoadedModel = undefined;
            var slot = testSlot(&xfm, &lm, .{ .model_type = model_type });
            try std.testing.expect(restoreTarget(&slot, &xfm) == null);
            try std.testing.expect(!cancelledNeedsCheckpoints(&slot));
            try std.testing.expect(!commitsAtCull(&slot));
            try std.testing.expectEqual(@as(u64, 0), requestBytes(&slot));
            try std.testing.expectEqual(TickClass.none, tickClass(&slot));
        }
    }
}

test "row-width policy: hwJoinedRowsMax matches matrix-unit capability" {
    const exl3 = @import("sushi_trellis");
    try std.testing.expectEqual(@as(usize, @intCast(exl3.project_rows.rowsMax(.{ .exact = true, .wide = true }))), hwJoinedRowsMax());
    {
        const scope = exl3.device.forceMatrix(false);
        defer scope.end();
        try std.testing.expectEqual(@as(usize, 16), hwJoinedRowsMax());
    }
    const scope = exl3.device.forceMatrix(true);
    defer scope.end();
    try std.testing.expectEqual(@as(usize, 64), hwJoinedRowsMax());
}

test "row-width policy: streamedRowsCap bounds streamed caches across edge cases" {
    try std.testing.expectEqual(@as(usize, 1), streamedRowsCap(0, 8, 128, 16));
    try std.testing.expectEqual(@as(usize, 1), streamedRowsCap(384, 0, 128, 16));
    try std.testing.expectEqual(@as(usize, 1), streamedRowsCap(384, 8, 128, 0));
    try std.testing.expectEqual(@as(usize, 1), streamedRowsCap(384, 8, 128, 1));
    try std.testing.expectEqual(@as(usize, 1), streamedRowsCap(384, 8, 0, 16));
    try std.testing.expectEqual(@as(usize, 1), streamedRowsCap(384, 8, 55, 16));
    try std.testing.expectEqual(@as(usize, 1), streamedRowsCap(8, 3, 5, 16));
    try std.testing.expectEqual(@as(usize, 1), streamedRowsCap(8, 2, 3, 16));
    try std.testing.expectEqual(@as(usize, 1), streamedRowsCap(512, 16, 103, 16));
    try std.testing.expectEqual(@as(usize, 2), streamedRowsCap(384, 8, 56, 16));
    try std.testing.expectEqual(@as(usize, 2), streamedRowsCap(8, 3, 6, 16));
    try std.testing.expectEqual(@as(usize, 3), streamedRowsCap(8, 2, 6, 16));
    try std.testing.expectEqual(@as(usize, 2), streamedRowsCap(512, 16, 104, 16));
    try std.testing.expectEqual(@as(usize, 2), streamedRowsCap(384, 8, 64, 16));
    try std.testing.expectEqual(@as(usize, 5), streamedRowsCap(384, 8, 128, 16));
    try std.testing.expectEqual(@as(usize, 1), streamedRowsCap(384, 6, 34, 32));
    try std.testing.expectEqual(@as(usize, 2), streamedRowsCap(384, 6, 44, 32));
    try std.testing.expectEqual(@as(usize, 3), streamedRowsCap(384, 6, 65, 32));
    try std.testing.expectEqual(@as(usize, 6), streamedRowsCap(384, 6, 113, 32));
    try std.testing.expectEqual(@as(usize, 13), streamedRowsCap(384, 6, 192, 32));
    try std.testing.expectEqual(@as(usize, 16), streamedRowsCap(384, 8, 262, 16));
    try std.testing.expectEqual(@as(usize, 8), streamedRowsCap(384, 8, 262, 8));
    try std.testing.expectEqual(@as(usize, 4), streamedRowsCap(384, 8, 262, 4));
}

test "row-width policy: joinedCoolerRows handles residency, cache cap, side, exactness, and overrides" {
    const hw = hwJoinedRowsMax();
    const base: JoinedRowsSpec = .{
        .expert_resident = true,
        .experts = 384,
        .top_k = 6,
        .cache_slots = 0,
        .on_engine = true,
        .width_exact = true,
        .width_exact_why = "non-exact layout",
        .resident_note = "resident note",
        .streamed_note = "streamed note",
        .streamed_why = "streamed tight",
        .mlx_why = "runs on MLX",
    };

    const resident = joinedCoolerRows(base);
    try std.testing.expectEqual(hw, resident.rows);
    try std.testing.expect(resident.why == null);
    try std.testing.expectEqualStrings("resident note", resident.note.?);

    var off_engine = base;
    off_engine.on_engine = false;
    const mlx_res = joinedCoolerRows(off_engine);
    try std.testing.expectEqual(@as(usize, 1), mlx_res.rows);
    try std.testing.expectEqualStrings("runs on MLX", mlx_res.why.?);
    try std.testing.expect(mlx_res.note == null);

    var non_exact = base;
    non_exact.width_exact = false;
    const ne_res = joinedCoolerRows(non_exact);
    try std.testing.expectEqual(@as(usize, 1), ne_res.rows);
    try std.testing.expectEqualStrings("non-exact layout", ne_res.why.?);
    try std.testing.expect(ne_res.note == null);

    var tight = base;
    tight.expert_resident = false;
    tight.cache_slots = 34;
    tight.on_engine = false;
    const tight_res = joinedCoolerRows(tight);
    try std.testing.expectEqual(@as(usize, 1), tight_res.rows);
    try std.testing.expectEqualStrings("streamed tight", tight_res.why.?);

    var roomy = base;
    roomy.expert_resident = false;
    roomy.cache_slots = 113;
    const roomy_res = joinedCoolerRows(roomy);
    try std.testing.expectEqual(@min(hw, @as(usize, 6)), roomy_res.rows);
    try std.testing.expect(roomy_res.why == null);
    try std.testing.expectEqualStrings("streamed note", roomy_res.note.?);

    var roomy_mlx = roomy;
    roomy_mlx.on_engine = false;
    try std.testing.expectEqualStrings("runs on MLX", joinedCoolerRows(roomy_mlx).why.?);

    var roomy_ne = roomy;
    roomy_ne.width_exact = false;
    try std.testing.expectEqualStrings("non-exact layout", joinedCoolerRows(roomy_ne).why.?);

    var capped = base;
    capped.override = .{ .rows = 4, .why = "4-row tile cap" };
    const capped_res = joinedCoolerRows(capped);
    try std.testing.expectEqual(@as(usize, 4), capped_res.rows);
    try std.testing.expect(capped_res.why == null);
    try std.testing.expectEqualStrings("resident note", capped_res.note.?);

    var capped_streamed = roomy;
    capped_streamed.override = .{ .rows = 4, .why = "4-row tile cap" };
    try std.testing.expectEqual(@as(usize, 4), joinedCoolerRows(capped_streamed).rows);
    capped_streamed.cache_slots = 65;
    try std.testing.expectEqual(@as(usize, 3), joinedCoolerRows(capped_streamed).rows);

    for ([_]usize{ 0, 1 }) |ov_rows| {
        for ([_]bool{ true, false }) |resident_flag| {
            var cap_one = base;
            cap_one.expert_resident = resident_flag;
            cap_one.cache_slots = if (resident_flag) 0 else 96;
            cap_one.override = .{ .rows = ov_rows, .why = "serial only" };
            const cap_one_res = joinedCoolerRows(cap_one);
            try std.testing.expectEqual(@as(usize, 1), cap_one_res.rows);
            try std.testing.expectEqualStrings("serial only", cap_one_res.why.?);
            try std.testing.expect(cap_one_res.note == null);

            var cap_one_mlx = cap_one;
            cap_one_mlx.on_engine = false;
            const cap_one_mlx_res = joinedCoolerRows(cap_one_mlx);
            try std.testing.expectEqual(@as(usize, 1), cap_one_mlx_res.rows);
            try std.testing.expectEqualStrings("runs on MLX", cap_one_mlx_res.why.?);

            var cap_one_ne = cap_one;
            cap_one_ne.width_exact = false;
            const cap_one_ne_res = joinedCoolerRows(cap_one_ne);
            try std.testing.expectEqual(@as(usize, 1), cap_one_ne_res.rows);
            try std.testing.expectEqualStrings("non-exact layout", cap_one_ne_res.why.?);
        }
    }
}

test "row-width policy: every arch row_cap_override names a positive cap and non-empty reason" {
    for (vtable.all()) |vt| {
        if (vt.sched.row_cap_override) |ov| {
            try std.testing.expect(ov.rows >= 1);
            try std.testing.expect(ov.why.len > 0);
        }
    }
    const Case = struct { model_type: []const u8, override_rows: ?usize };
    const cases = [_]Case{
        .{ .model_type = "qwen4_exp", .override_rows = null },
        .{ .model_type = "deepseek_v41", .override_rows = null },
        .{ .model_type = "mistral", .override_rows = null },
    };
    for (cases) |c| {
        if (meta.ofModelType(c.model_type) == null and model.isServedArch(c.model_type)) continue;
        const cfg = ModelConfig{ .model_type = c.model_type };
        const ov = rowCapOverride(&cfg);
        if (c.override_rows) |want| {
            try std.testing.expect(ov != null);
            try std.testing.expectEqual(want, ov.?.rows);
            try std.testing.expect(ov.?.why.len > 0);
        } else {
            try std.testing.expect(ov == null);
        }
    }
}
