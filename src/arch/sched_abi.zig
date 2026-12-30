//! Pure scheduler ABI value types and opaque view handles shared across
//! `src/arch/vtable.zig`, `src/arch/traits.zig`, and `src/arch/sched_types.zig`.
//!
//! Never imports `trunk.zig`, `generate.zig`, `prefix_cache.zig`, `kv_disk_cache.zig`,
//! `sampler.zig`, `text/tokenizer.zig`, or `sushi_trellis`.
const std = @import("std");
const handles = @import("handles.zig");
const meta = @import("meta.zig");
const prefix_aux = @import("prefix_aux_types.zig");
const model = @import("../model.zig");
const trunk_types = @import("../trunk_types.zig");
const kv_disk_types = @import("../kv_disk_types.zig");
const kv_quant_config = @import("../kv_quant_config.zig");
const sched_policy = @import("../sched_policy.zig");

pub const Tag = meta.Tag;
pub const NativeRequest = handles.SlotRequest;
pub const TickClass = sched_policy.TickClass;

/// Type-erased handles to `sched_types.{BatchCtx, LoadedView, SlotView, SlotConstView}` across vtable boundaries.
pub const BatchCtxOpaque = opaque {};
pub const LoadedViewOpaque = opaque {};
pub const SlotViewOpaque = opaque {};
pub const SlotConstViewOpaque = opaque {};

/// Whether and when an arch records a thought restore point behind `</think>`.
pub const ThoughtPoint = enum {
    off,
    always,
    /// Only a request that runs the arch's MTP head.
    with_mtp,
};

/// Per-config facts the scheduler reads on every tick, so a slot holds them from admission (`Slot.facts`).
pub const Facts = struct {
    /// Batched rows pad to the attention layers' true kv length, and the pad-waste cap sorts by it.
    long_ctx: bool = false,
    /// With an SSD tier behind the cache, a request lists at most `SSM_RESIDENT_MAX` checkpoints.
    caps_ssm_checkpoints: bool = false,
    thought_point: ThoughtPoint = .off,
    /// Admission bills the request's recurrent checkpoints, and fewer where they do not fit.
    bills_checkpoints: bool = false,
    /// A write-through prefill moves each checkpoint to SSD and drops its RAM copy.
    releases_checkpoints: bool = false,
    /// A restore point is a full copy of the state, so it goes to SSD however short the new span.
    always_write_through: bool = false,
    /// The rows one batched forward carries, when the arch bounds it (`rowCap`).
    row_cap: ?usize = null,
    /// A batched group's forward pads every slot to the longest (`padsBatch`).
    pads_batch: bool = true,
};

/// The batched kernel a group takes this tick. `arm` is the arch's own id for it, handed back to `batchedForward`.
pub const BatchArm = struct {
    arm: u8 = 0,
    /// Rows are positioned by each slot's `moe_seq_offset`, not by `cache.step`.
    moe_positions: bool = true,
    /// The batched forward leaves each slot's `moe_seq_offset` where it was; the tick moves it by one.
    advances_offset: bool = true,
};

/// Where a hot-cache lookup restores an arch whose state is not the slot's SSM entries.
pub const RestoreTarget = struct {
    rec: trunk_types.Recurrent,
    /// The restore carries the MTP head's history.
    takes_mtp: bool = false,
    /// The restore log line's prefix.
    log_tag: []const u8 = "[prefix]",
};

/// Serving memory requirement summary computed during model preflight/load.
pub const LoadServingBill = struct {
    requested_context: u32,
    needed: u64,
    max_context: u32,
    kv_bits: u64,
    chunk: u64,
};

/// Callback computing a model's serving memory requirement at a given budget.
pub const LoadServingBillFn = *const fn (config: *const model.ModelConfig, budget: u64, out: *LoadServingBill) callconv(.c) bool;

pub fn wrapLoadServingBill(comptime f: fn (*const model.ModelConfig, u64) ?LoadServingBill) LoadServingBillFn {
    return struct {
        fn call(config: *const model.ModelConfig, budget: u64, out: *LoadServingBill) callconv(.c) bool {
            if (f(config, budget)) |b| {
                out.* = b;
                return true;
            }
            return false;
        }
    }.call;
}

pub inline fn callLoadServingBill(f: LoadServingBillFn, config: *const model.ModelConfig, budget: u64) ?LoadServingBill {
    var out: LoadServingBill = undefined;
    if (!f(config, budget, &out)) return null;
    return out;
}

/// What a loaded model's cold-load bill needs from the loader.
pub const ColdLoad = struct {
    io: std.Io,
    allocator: std.mem.Allocator,
    config: *model.ModelConfig,
    path: []const u8,
    load_vision: bool,
    mtp_on: bool,
    load_serving_bill: ?LoadServingBillFn = null,
};

/// The committed MTP head of an arch whose head rides the trunk's own cache.
pub const HeadParts = struct {
    entry: ?*const trunk_types.SSMCacheEntry = null,
    pos_base: c_int = 0,
    marks: []const prefix_aux.QsaHeadMark = &.{},
};

/// What one forward of a Sushi Cooler load carries: its rows, and at one, why.
pub const CoolerRows = struct {
    rows: usize,
    /// Why the load serves one row; null when it serves more.
    why: ?[]const u8 = null,
    /// What serving more rows costs or changes, for the load line; null when nothing.
    note: ?[]const u8 = null,
};

/// An arch-explicit decode row cap below the hardware joined-row ceiling (`hwJoinedRowsMax`), with the reason.
pub const RowCapOverride = struct {
    rows: usize,
    why: []const u8,
};

/// What admission asks a model's parked state for: the bytes a waiting request is short of, and its prompt, whose own
/// conversation an arch that parks several gives up last.
pub const ParkedAsk = struct {
    bytes: u64 = std.math.maxInt(u64),
    prompt: []const u32 = &.{},
    has_tools: bool = false,
    media_limits: kv_disk_types.MediaLimits = .{},
    kv: ?kv_quant_config.KVQuantConfig = null,
    protect_ids: []const u64 = &.{},
    ablated: bool = false,
    /// False for admin cache clears (`POST /v1/prefix-cache/clear`): drop parked RAM state without
    /// flushing its live points to SSD so `tier: "ram"` never mutates SSD and `tier: "all"` avoids
    /// staging SSD writes right before `clearDisk`.
    flush_to_disk: bool = true,
};

/// Minimal scheduler context passed to arch `publishLive` hooks without exposing `*Scheduler`.
pub const PublishCtx = struct {
    io: std.Io,
    live_unflushed: *std.atomic.Value(bool),
};

pub const RequestChunkFn = *const fn (
    config: *const model.ModelConfig,
    prompt_len: usize,
    max_tokens: u32,
    kv_cfg: *const kv_quant_config.KVQuantConfig,
    unchunked_prefill: bool,
    warm_matched: u64,
    warm_capacity: u64,
    warm_will_donate: bool,
    enable_mtp: bool,
    ablated: bool,
) callconv(.c) u32;

pub fn wrapRequestChunk(comptime f: anytype) RequestChunkFn {
    const param_count = @typeInfo(@TypeOf(f)).@"fn".param_types.len;
    comptime std.debug.assert(param_count == 9 or param_count == 10);
    return struct {
        fn call(
            config: *const model.ModelConfig,
            prompt_len: usize,
            max_tokens: u32,
            kv_cfg: *const kv_quant_config.KVQuantConfig,
            unchunked_prefill: bool,
            warm_matched: u64,
            warm_capacity: u64,
            warm_will_donate: bool,
            enable_mtp: bool,
            ablated: bool,
        ) callconv(.c) u32 {
            if (comptime param_count == 10) {
                return f(config, prompt_len, max_tokens, kv_cfg.*, unchunked_prefill, warm_matched, warm_capacity, warm_will_donate, enable_mtp, ablated);
            }
            return f(config, prompt_len, max_tokens, kv_cfg.*, unchunked_prefill, warm_matched, warm_capacity, warm_will_donate, enable_mtp);
        }
    }.call;
}
