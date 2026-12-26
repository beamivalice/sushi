//! Vtable wrappers for parked/model state byte accounting (`parkedStateBytes`,
//! `parkedBesideLive`, `releaseParked`, `modelStateBytes`).
//! Kept free of `scheduler/state.zig`, `scheduler/slot.zig`, and `billing/static_bill.zig`
//! so `billing/static_bill.zig` can query and release parked arch state without a cycle
//! into the scheduler domain.
const model_mod = @import("../model.zig");
const model_registry = @import("../model_registry.zig");
const arch_config = @import("config.zig");
const arch_handle = @import("handle.zig");
const meta = @import("meta.zig");
const sched_types = @import("sched_types.zig");
const vtable = @import("vtable.zig");

const ModelConfig = model_mod.ModelConfig;
pub const Tag = meta.Tag;
pub const ParkedAsk = sched_types.ParkedAsk;
pub const LoadedView = sched_types.LoadedView;
pub const SlotConstView = sched_types.SlotConstView;

fn tagOfConfig(config: ?*const ModelConfig) ?Tag {
    return arch_config.tagOf(config orelse return null);
}

pub fn loadedViewWith(entry: *model_registry.LoadedModel, sync_parked_fn: ?*const fn (*anyopaque) callconv(.c) void) LoadedView {
    return .{
        .raw = @ptrCast(entry),
        .config = entry.config,
        .trunk = if (entry.handle) |h| arch_handle.trunk(h) else null,
        .prefix_cache = if (entry.prefix_cache) |*hc| hc else null,
        .tokenizer = entry.tokenizer,
        .sync_parked_fn = sync_parked_fn,
    };
}

pub fn slotViewConstWith(slot: anytype, sync_parked_fn: ?*const fn (*anyopaque) callconv(.c) void) SlotConstView {
    const pref_driver_started = switch (slot.exec_phase) {
        .prefilling => |p| if (p.driver) |sp| blk: {
            const D = @TypeOf(sp.*);
            break :blk if (@hasDecl(D, "hasStartedWork")) sp.hasStartedWork() else (sp.lookup != null or sp.job != null);
        } else false,
        else => false,
    };
    const pref_hot_matched = switch (slot.exec_phase) {
        .prefilling => |p| if (p.driver) |sp| sp.hot_matched != 0 else false,
        else => false,
    };
    return .{
        .orig_idx = 0,
        .model = loadedViewWith(slot.model, sync_parked_fn),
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
        .restored_disk = slot.restored_disk,
        .top_logprobs = slot.top_logprobs,
        .cancelled = &slot.cancelled,
        .is_decoding = slot.state == .decoding,
        .finished = slot.finished,
        .cached_tokens = slot.cached_tokens,
        .ledger_state_bytes = if (slot.ledger) |lg| lg.state() else 0,
    };
}

/// Bytes of request state that live in the model, not in the slot.
pub fn modelStateBytes(slot: anytype) u64 {
    const tag = blk: {
        if (slot.model.handle) |h| break :blk tagOfConfig(&arch_handle.trunk(h).config) orelse return 0;
        break :blk tagOfConfig(slot.model.config) orelse return 0;
    };
    const f = vtable.get(tag).sched.model_state_bytes orelse return 0;
    const view = slotViewConstWith(slot, null);
    return f(view.toOpaqueConst());
}

/// Bytes of the state a model keeps between requests for the next one to take over; a live slot of the model bills
/// them as `modelStateBytes`.
pub fn parkedStateBytes(entry: *model_registry.LoadedModel) u64 {
    const tag = tagOfConfig(entry.config) orelse return 0;
    const f = vtable.get(tag).sched.parked_state_bytes orelse return 0;
    const lv = loadedViewWith(entry, null);
    return f(lv.toOpaqueConst());
}

/// Admission takes the room of the state a model parks: it reaches SSD where it keeps restore points, and is released.
/// An arch that parks several conversations (`arch/seats.zig`) releases the least recently used until `ask.bytes` went.
pub fn releaseParked(entry: *model_registry.LoadedModel, ask: ParkedAsk) void {
    const tag = tagOfConfig(entry.config) orelse return;
    if (vtable.get(tag).sched.release_parked) |f| {
        const lv = loadedViewWith(entry, null);
        f(lv.toOpaqueConst(), ask);
    }
}

/// What the model parks beside its running requests, which none of them bills (`modelStateBytes`): the other
/// conversations of a load that keeps one a request. 0 for a model that parks one state, which its request takes.
pub fn parkedBesideLive(entry: *model_registry.LoadedModel) u64 {
    const tag = tagOfConfig(entry.config) orelse return 0;
    const f = vtable.get(tag).sched.parked_beside_live orelse return 0;
    const lv = loadedViewWith(entry, null);
    return f(lv.toOpaqueConst());
}
