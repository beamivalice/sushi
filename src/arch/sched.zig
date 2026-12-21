//! The scheduler's view of an arch. `scheduler.zig` and `slot_admission.zig` keep the ticks, the queues and the
//! admission order; what differs per arch (what batches, what a request owns, how it commits, restores and writes
//! through) is declared by the arch's `sched` module (`<arch>_sched.zig`) and reached here, `inline else` over the
//! enabled archs. A module omits a hook to get the default stated on its dispatch function. Inference thread only,
//! except `facts`, `batches` and `rowCap`, which read a config.
//!
//! Dispatch reads the arch tag of the slot's (or model's) config, never the loaded handle, so a slot built by a
//! test needs only its config.
const std = @import("std");
const arch_handle = @import("handle.zig");
const arch_prefix = @import("prefix.zig");
const cooler_side = @import("../cooler_side.zig");
const mlx = @import("../mlx.zig");
const model = @import("../model.zig");
const registry = @import("registry.zig");
const arch_config = @import("config.zig");
const arch_state = @import("handle.zig");
const pc = @import("../prefix_cache.zig");
const kv_disk_cache = @import("../kv_disk_cache.zig");
const kv_quant = @import("../kv_quant.zig");
const model_handle = @import("../model_handle.zig");
const trunk = @import("../trunk.zig");
const model_registry = @import("../model_registry.zig");
const generate = @import("../generate.zig");
const scheduler = @import("../scheduler.zig");

const Tag = registry.Tag;
const Slot = scheduler.Slot;
const Scheduler = scheduler.Scheduler;
const Generator = generate.Generator;
const Trunk = trunk.Trunk;
const ForwardCtx = model_handle.ForwardCtx;
const ModelConfig = model.ModelConfig;

/// The request state a slot owns beside its KV cache (`arch_state.SlotRequest`).
pub const NativeRequest = arch_state.SlotRequest;

pub const ThoughtPoint = @import("../scheduler/slot.zig").ThoughtPoint;

/// Per-config facts the scheduler reads on every tick, so a slot holds them from admission (`Slot.facts`).
pub const Facts = @import("../scheduler/slot.zig").Facts;

pub const TickClass = @import("../sched_policy.zig").TickClass;

/// The batched kernel a group takes this tick. `arm` is the arch's own id for it, handed back to `batchedForward`.
pub const BatchArm = struct {
    arm: u8 = 0,
    /// Rows are positioned by each slot's `moe_seq_offset`, not by `cache.step`.
    moe_positions: bool = true,
    /// The batched forward leaves each slot's `moe_seq_offset` where it was; the tick moves it by one.
    advances_offset: bool = true,
};

/// Where a hot-cache lookup restores an arch whose state is not the slot's SSM entries.
pub const RestoreTarget = @import("../scheduler/prefill_driver.zig").RestoreTarget;

/// What a loaded model's cold-load bill needs from the loader.
pub const ColdLoad = struct {
    io: std.Io,
    allocator: std.mem.Allocator,
    config: *ModelConfig,
    path: []const u8,
    load_vision: bool,
    mtp_on: bool,
    no_drafter: bool,
    drafter_dir: []const u8,
    load_serving_bill: ?@import("../scheduler/services.zig").LoadServingBillFn = null,
};

/// The committed MTP head of an arch whose head rides the trunk's own cache.
pub const HeadParts = @import("../scheduler/prefix_ops.zig").HeadParts;

fn S(comptime t: Tag) type {
    return registry.Mod(t).sched;
}

fn has(comptime t: Tag, comptime name: []const u8) bool {
    return @hasDecl(S(t), name);
}

fn tagOfConfig(config: ?*const ModelConfig) ?Tag {
    return arch_config.tagOf(config orelse return null);
}

fn tagOfSlot(slot: *const Slot) ?Tag {
    if (slot.model.handle) |h| return tagOfModel(arch_handle.trunk(h));
    return tagOfConfig(slot.model.config);
}

/// Whether `slot`'s queued prompt may join a packed multi-prompt prefill group (the arch's own eligibility,
/// `packedPrefillEligible`); false for archs that declare none. Read by the inference loop's group formation.
pub fn packedPrefillEligible(slot: *const Slot) bool {
    const tag = tagOfSlot(slot) orelse return false;
    return switch (tag) {
        inline else => |t| if (comptime has(t, "packedPrefillEligible")) S(t).packedPrefillEligible(slot) else false,
    };
}

/// Maximum total tokens one packed prefill group may pack for `xfm` without exceeding Cooler's wide arena / ids cap.
pub fn packedMaxTokens(xfm: *const Trunk) usize {
    const tag = tagOfModel(xfm) orelse return 0;
    return switch (tag) {
        inline else => |t| if (comptime has(t, "packedMaxTokens")) S(t).packedMaxTokens(xfm) else 0,
    };
}

/// Packed multi-prompt prefill dispatch routed through the model's arch.
pub fn forwardPrefillRows(
    xfm: *Trunk,
    token_rows: []const mlx.mlx_array,
    ctxs: []const *ForwardCtx,
    rows: []const *@import("../model_handle.zig").PrefilledRow,
) !void {
    const tag = tagOfModel(xfm) orelse return error.PackedPrefillUnsupported;
    return switch (tag) {
        inline else => |t| if (comptime has(t, "forwardPrefillRows"))
            S(t).forwardPrefillRows(xfm, token_rows, ctxs, rows)
        else
            error.PackedPrefillUnsupported,
    };
}

fn tagOfModel(xfm: *const Trunk) ?Tag {
    return tagOfConfig(&xfm.config);
}

pub fn facts(config: *const ModelConfig) Facts {
    const tag = tagOfConfig(config) orelse return .{};
    var f: Facts = switch (tag) {
        inline else => |t| if (comptime has(t, "facts")) S(t).facts(config) else .{},
    };
    f.row_cap = rowCap(config);
    f.pads_batch = padsBatch(config);
    return f;
}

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

/// Hardware ceiling on joined decode rows:
/// 64 with matrix units (NAX; EXL3 chunks 17..64 over its 16-row BF16 / 32-row INT8 arms), 16 without (SIMD).
pub fn hwJoinedRowsMax() usize {
    return @intCast(@import("sushi_exl3").project_rows.rowsMax(.{ .exact = true, .wide = true }));
}

/// Extra working-set headroom multiplier for uncached experts on streamed MoE caches:
/// each joined row budgets `top_k` active slots plus `streamed_cold_headroom * top_k * ((experts -| slots) -| top_k) / experts`
/// reuse-headroom slots, interpolating from `4 * top_k` when `slots << experts` down to `1 * top_k` as `slots -> experts - top_k`.
pub const streamed_cold_headroom: usize = 3;

/// Maximum joined decode rows for a streamed Cooler load whose expert cache holds `slots` experts per layer:
/// budgets `per_row = top_k + (streamed_cold_headroom * top_k * ((experts -| slots) -| top_k)) / experts` slots per
/// row so concurrent decode rows retain multi-token working-set reuse without thrashing the cache across ticks.
/// Tighter caches (`slots / per_row < 2` or unset) stay exclusive (1 row).
pub fn streamedRowsCap(experts: usize, top_k: usize, slots: usize, hw_max: usize) usize {
    if (experts == 0 or top_k == 0 or hw_max <= 1) return 1;
    const cold_excess = (experts -| slots) -| top_k;
    const per_row = top_k + (streamed_cold_headroom * top_k * cold_excess) / experts;
    const by_slots = slots / per_row;
    if (by_slots < 2) return 1;
    return @min(hw_max, by_slots);
}

/// Inputs to `joinedCoolerRows`: the single row-width & streamed-cap policy for Cooler loads that join decode rows.
pub const JoinedRowsSpec = struct {
    expert_resident: bool,
    experts: usize,
    top_k: usize,
    cache_slots: usize,
    on_engine: bool,
    width_exact: bool = true,
    width_exact_why: []const u8 = "",
    override: ?RowCapOverride = null,
    resident_note: ?[]const u8 = null,
    streamed_note: ?[]const u8 = null,
    streamed_why: []const u8,
    mlx_why: []const u8,
};

/// Shared row-width & streamed-cap policy for Cooler loads that join concurrent decode rows.
pub fn joinedCoolerRows(spec: JoinedRowsSpec) CoolerRows {
    const hw_max = hwJoinedRowsMax();
    const hw = if (spec.override) |ov| @min(hw_max, ov.rows) else hw_max;
    const stream_cap = if (!spec.expert_resident)
        streamedRowsCap(spec.experts, spec.top_k, spec.cache_slots, hw_max)
    else
        hw_max;
    if (!spec.expert_resident and stream_cap <= 1) return .{ .rows = 1, .why = spec.streamed_why };
    if (!spec.on_engine) return .{ .rows = 1, .why = spec.mlx_why };
    if (!spec.width_exact) return .{ .rows = 1, .why = spec.width_exact_why };
    if (hw <= 1) return .{ .rows = 1, .why = if (spec.override) |ov| ov.why else spec.mlx_why };
    return .{
        .rows = if (!spec.expert_resident) @min(stream_cap, hw) else hw,
        .note = if (!spec.expert_resident) spec.streamed_note else spec.resident_note,
    };
}

/// An arch's explicit decode row-cap override below `hwJoinedRowsMax()`, if it declares one.
pub fn rowCapOverride(config: *const ModelConfig) ?RowCapOverride {
    const tag = tagOfConfig(config) orelse return null;
    return switch (tag) {
        inline else => |t| if (comptime has(t, "row_cap_override")) S(t).row_cap_override else null,
    };
}

/// An arch's static/hardware decode row cap before a model is loaded, independent of runtime cache slots or residency.
pub fn staticRowCap(config: *const ModelConfig) ?usize {
    const tag = tagOfConfig(config) orelse return null;
    const hw_max = hwJoinedRowsMax();
    return switch (tag) {
        inline else => |t| blk: {
            var cap: usize = if (comptime has(t, "row_cap_override"))
                @min(hw_max, S(t).row_cap_override.rows)
            else if (comptime has(t, "coolerRows"))
                hw_max
            else
                break :blk null;
            if (comptime has(t, "max_concurrent_slots")) cap = @min(cap, S(t).max_concurrent_slots);
            break :blk cap;
        },
    };
}

const no_cooler_rows = "its arch declares no Cooler rows";

/// The rows of a Cooler load of `config`. An arch with Sushi Cooler declares them (a compile error otherwise,
/// `arch/config.zig`); only an arch that is never a Cooler load takes the one-row default.
pub fn coolerRows(config: *const ModelConfig) CoolerRows {
    const tag = tagOfConfig(config) orelse return .{ .rows = 1, .why = no_cooler_rows };
    return switch (tag) {
        inline else => |t| if (comptime has(t, "coolerRows")) S(t).coolerRows(config) else .{ .rows = 1, .why = no_cooler_rows },
    };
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
    return switch (tag) {
        inline else => |t| if (comptime has(t, "single_request_streamed_one_row")) S(t).single_request_streamed_one_row else false,
    };
}

/// The load line of a Cooler load's rows; null for a load on MLX.
pub fn coolerRowsLine(buf: []u8, config: *const ModelConfig) ?[]const u8 {
    var rows = coolerRows(config);
    // A scheduling ceiling can exceed the shared forward's row buffers.
    rows.rows = @min(rows.rows, trunk.MAX_BATCH_ROWS);
    if (singleRequestStreamedOneRow(config) and rows.rows > 1) {
        return coolerRowsLineOf(buf, cooler_side.onEngine(config), .{
            .rows = 1,
            .why = "single-request streamed load (--max-concurrent 1)",
        });
    }
    return coolerRowsLineOf(buf, cooler_side.onEngine(config), rows);
}

pub fn coolerRowsLineOf(buf: []u8, on_engine: bool, rows: CoolerRows) ?[]const u8 {
    if (!on_engine) return null;
    if (rows.rows > 1) return std.fmt.bufPrint(buf, "[cooler] one forward carries {d} rows{s}{s}", .{ rows.rows, if (rows.note != null) "; " else "", rows.note orelse "" }) catch null;
    return std.fmt.bufPrint(buf, "[cooler] one forward carries one row: {s}", .{rows.why orelse no_cooler_rows}) catch null;
}

/// Does this config decode concurrent slots as one batch? A Cooler load answers through its Cooler rows.
pub fn batches(config: *const ModelConfig) bool {
    const tag = tagOfConfig(config) orelse return false;
    const arch_batches = switch (tag) {
        inline else => |t| if (comptime has(t, "batches")) S(t).batches(config) else false,
    };
    if (!arch_batches) return false;
    return coolerBatches(cooler_side.onEngine(config), coolerRows(config), true);
}

/// The rows one batched forward carries for this config, when the arch bounds it below `MAX_BATCH_GROUP`; a Cooler
/// load is bounded by its Cooler rows as well.
pub fn rowCap(config: *const ModelConfig) ?usize {
    const tag = tagOfConfig(config) orelse return null;
    const cap = switch (tag) {
        inline else => |t| if (comptime has(t, "rowCap")) S(t).rowCap(config) else null,
    };
    if (!cooler_side.onEngine(config)) return cap;
    return coolerRowCap(true, coolerRows(config), cap);
}

/// The loaded model batches (the config's answer, and the layers it built); a Cooler load through its Cooler rows.
pub fn modelBatches(xfm: *const Trunk) bool {
    const tag = tagOfModel(xfm) orelse return false;
    const arch_batches = switch (tag) {
        inline else => |t| if (comptime has(t, "modelBatches")) S(t).modelBatches(xfm) else false,
    };
    if (!arch_batches) return false;
    return coolerBatches(cooler_side.onEngine(&xfm.config), coolerRows(&xfm.config), true);
}

/// Whether the slot whose context this is can merge into this tick's batch; one that cannot yet decodes serially.
pub fn readyToBatch(xfm: *const Trunk, ctx: *ForwardCtx) bool {
    const tag = tagOfModel(xfm) orelse return true;
    return switch (tag) {
        inline else => |t| if (comptime has(t, "readyToBatch")) S(t).readyToBatch(xfm, ctx) else true,
    };
}

/// A batched group's slots each carry their own length; the forward pads them to the longest unless the arch's
/// rows read each slot's own cache.
pub fn padsBatch(config: *const ModelConfig) bool {
    const tag = tagOfConfig(config) orelse return true;
    return switch (tag) {
        inline else => |t| if (comptime has(t, "padsBatch")) S(t).padsBatch(config) else true,
    };
}

/// The kernel the group takes this tick, null when the arch has none ready.
pub fn batchArm(xfm: *Trunk, ctxs: []const *ForwardCtx) ?BatchArm {
    const tag = tagOfModel(xfm) orelse return null;
    return switch (tag) {
        inline else => |t| if (comptime has(t, "batchArm")) S(t).batchArm(xfm, ctxs) else null,
    };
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
    return switch (tag) {
        inline else => |t| if (comptime has(t, "batchedForward"))
            S(t).batchedForward(sch, allocator, xfm, batch, next_tokens, ctxs, rope_offsets, arm, hidden_rows)
        else
            error.NoBatchedKernel,
    };
}

/// A joined tick's draws on a load whose arch plans its samples: each row through its own request's planned root.
/// True when the arch drew every row; false leaves the tick to `sampler.sampleRows`.
pub fn sampleJoinedRows(xfm: *Trunk, gens: []const *generate.Generator, rows: []const mlx.mlx_array, params: []@import("../sampler.zig").SamplingParams, out: []i32) !bool {
    const tag = tagOfModel(xfm) orelse return false;
    return switch (tag) {
        inline else => |t| if (comptime has(t, "sampleJoinedRows")) S(t).sampleJoinedRows(xfm, gens, rows, params, out) else false,
    };
}

/// Completes batched tick cost/gate observation after sampling and token-sink emit finish.
pub fn observeBatchedTick(xfm: *Trunk, tick_ns: u64) void {
    const tag = tagOfModel(xfm) orelse return;
    switch (tag) {
        inline else => |t| if (comptime has(t, "observeBatchedTick")) S(t).observeBatchedTick(xfm, tick_ns),
    }
}

/// Whether the arch runs joined decode rows outside a scheduler (`rowsForward`); one whose rows need a request's
/// own state from the scheduler does not.
pub fn hasRowsForward(xfm: *const Trunk) bool {
    const tag = tagOfModel(xfm) orelse return false;
    return switch (tag) {
        inline else => |t| comptime has(t, "rowsForward"),
    };
}

/// One forward of joined decode rows outside a scheduler (a Cooler load's served warm), as `batchedForward` runs
/// them for `arm`, for an arch with `hasRowsForward`.
pub fn rowsForward(xfm: *Trunk, next_tokens: []const u32, ctxs: []const *ForwardCtx, rope_offsets: []const u32, arm: BatchArm, hidden_rows: ?*?[]mlx.mlx_array) ![]mlx.mlx_array {
    const tag = tagOfModel(xfm) orelse return error.NoBatchedKernel;
    return switch (tag) {
        inline else => |t| if (comptime has(t, "rowsForward")) S(t).rowsForward(xfm, next_tokens, ctxs, rope_offsets, arm, hidden_rows) else error.NoBatchedKernel,
    };
}

/// Plain decode rows are priced by the grouped-MTP planner as they run (its cost table learns from them).
pub fn plannerObservesPlainRows(xfm: *const Trunk) bool {
    const tag = tagOfModel(xfm) orelse return false;
    return switch (tag) {
        inline else => |t| if (comptime has(t, "plannerObservesPlainRows")) S(t).plannerObservesPlainRows(xfm) else false,
    };
}

pub fn tickClass(slot: *const Slot) TickClass {
    const tag = tagOfSlot(slot) orelse return .none;
    return switch (tag) {
        inline else => |t| if (comptime has(t, "tickClass")) S(t).tickClass(slot) else .none,
    };
}

/// Can this slot's MTP round join the grouped verify?
pub fn mtpGroupable(slot: *const Slot) bool {
    const tag = tagOfSlot(slot) orelse return false;
    return switch (tag) {
        inline else => |t| if (comptime has(t, "mtpGroupable")) S(t).mtpGroupable(slot) else false,
    };
}

/// Whether this slot's next decode tick is strictly narrow (never invokes `beginWide` or wide-phase fallback) and
/// safe to execute inside a hosted fill-wait tick while another model's Cooler execution is suspended.
pub fn allowsHostedNarrow(slot: *const Slot) bool {
    const tag = tagOfSlot(slot) orelse return true;
    return switch (tag) {
        inline else => |t| if (comptime has(t, "allowsHostedNarrow")) S(t).allowsHostedNarrow(slot) else true,
    };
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
    return switch (tag) {
        inline else => |t| if (comptime has(t, "rows_company_min")) S(t).rows_company_min else 2,
    };
}

/// The fewest rows one joined forward of the model runs, one or two: a group the tick's filter leaves narrower ticks its
/// row as a single slot.
pub fn joinedRowsMin(xfm: *const Trunk) usize {
    const tag = tagOfModel(xfm) orelse return 1;
    return switch (tag) {
        inline else => |t| if (comptime has(t, "joined_rows_min")) S(t).joined_rows_min else 1,
    };
}

/// The state a new slot owns beside its KV cache; null where the arch keeps none per request.
pub fn initRequest(allocator: std.mem.Allocator, config: *const ModelConfig) !?NativeRequest {
    const tag = tagOfConfig(config) orelse return null;
    return switch (tag) {
        inline else => |t| if (comptime has(t, "initRequest") and arch_state.keepsRequest(t))
            NativeRequest.of(t, try S(t).initRequest(allocator, config) orelse return null)
        else
            null,
    };
}

/// The arch refuses a KV scheme it does not hold.
pub fn checkKvQuant(config: *const ModelConfig, kv: kv_quant.KVQuantConfig) !void {
    const tag = tagOfConfig(config) orelse return;
    switch (tag) {
        inline else => |t| if (comptime has(t, "checkKvQuant")) try S(t).checkKvQuant(kv),
    }
}

/// The arch's cold-load bill; null leaves the generic one.
pub fn coldLoadBill(load: ColdLoad) !?u64 {
    const tag = tagOfConfig(load.config) orelse return null;
    return switch (tag) {
        inline else => |t| if (comptime has(t, "coldLoadBill")) try S(t).coldLoadBill(load) else null,
    };
}

/// Resident bytes of the request state the slot owns beside its KV cache.
pub fn requestBytes(slot: *const Slot) u64 {
    return if (slot.request) |*request| request.residentBytes() else 0;
}

/// Bytes of request state that live in the model, not in the slot.
pub fn modelStateBytes(slot: *const Slot) u64 {
    const tag = tagOfSlot(slot) orelse return 0;
    return switch (tag) {
        inline else => |t| if (comptime has(t, "modelStateBytes")) S(t).modelStateBytes(slot) else 0,
    };
}

/// Bytes of the state a model keeps between requests for the next one to take over; a live slot of the model bills
/// them as `modelStateBytes`.
pub fn parkedStateBytes(entry: *model_registry.LoadedModel) u64 {
    const tag = tagOfConfig(entry.config) orelse return 0;
    return switch (tag) {
        inline else => |t| if (comptime has(t, "parkedStateBytes")) S(t).parkedStateBytes(entry) else 0,
    };
}

/// What admission asks a model's parked state for: the bytes a waiting request is short of, and its prompt, whose own
/// conversation an arch that parks several gives up last.
pub const ParkedAsk = struct {
    bytes: u64 = std.math.maxInt(u64),
    prompt: []const u32 = &.{},
    has_tools: bool = false,
    media_limits: kv_disk_cache.MediaLimits = .{},
    kv: ?kv_quant.KVQuantConfig = null,
    protect_ids: []const u64 = &.{},
};

/// Admission takes the room of the state a model parks: it reaches SSD where it keeps restore points, and is released.
/// An arch that parks several conversations (`arch/seats.zig`) releases the least recently used until `ask.bytes` went.
pub fn releaseParked(entry: *model_registry.LoadedModel, ask: ParkedAsk) void {
    const tag = tagOfConfig(entry.config) orelse return;
    switch (tag) {
        inline else => |t| if (comptime has(t, "releaseParked")) S(t).releaseParked(entry, ask),
    }
}

/// What the model parks beside its running requests, which none of them bills (`modelStateBytes`): the other
/// conversations of a load that keeps one a request. 0 for a model that parks one state, which its request takes.
pub fn parkedBesideLive(entry: *model_registry.LoadedModel) u64 {
    const tag = tagOfConfig(entry.config) orelse return 0;
    return switch (tag) {
        inline else => |t| if (comptime has(t, "parkedBesideLive")) S(t).parkedBesideLive(entry) else 0,
    };
}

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
        scheduler.freeVisionArray(ve);
        slot.vision_embeddings = null;
        slot.ctx.vision_embeddings = null;
    }
}

/// A slot the inference thread stops touching releases the state a later admission would otherwise read as held: an
/// arch that keeps a conversation's state for its next turn parks it first (`parkState`, or its request's own `reset`).
pub fn releaseState(slot: *Slot) void {
    if (tagOfSlot(slot)) |tag| switch (tag) {
        inline else => |t| if (comptime has(t, "parkState")) S(t).parkState(slot),
    };
    if (slot.request) |*request| request.reset();
    releaseSlotGpuState(slot);
    if (configOfSlot(slot)) |cfg| {
        if (cooler_side.onEngine(cfg)) {
            mlx.engine.close();
            mlx.engine.trim();
        } else if (cfg.reservesKvCapacity() and !mlx.engine.active) {
            _ = mlx.mlx_clear_cache();
        }
    }
}

/// A cancelled decode-phase slot commits at the cull when its request state is reset right after, or is the model's
/// own (an arch's `commitsAtCull`): the next exclusive request takes that state over.
pub fn commitsAtCull(slot: *const Slot) bool {
    if (slot.request != null) return true;
    const tag = tagOfSlot(slot) orelse return false;
    return switch (tag) {
        inline else => |t| if (comptime has(t, "commitsAtCull")) S(t).commitsAtCull(slot) else false,
    };
}

/// Readies the slot's state for a commit; an error leaves the request uncommitted.
pub fn prepareCommit(slot: *Slot) !void {
    const tag = tagOfSlot(slot) orelse return;
    switch (tag) {
        inline else => |t| if (comptime has(t, "prepareCommit")) try S(t).prepareCommit(slot),
    }
}

/// The request over the arch's model state finished with `tokens`.
pub fn publishLive(sch: *Scheduler, slot: *Slot, hc: *pc.HotPrefixCache, tokens: []const u32) void {
    const tag = tagOfSlot(slot) orelse return;
    switch (tag) {
        inline else => |t| if (comptime has(t, "publishLive")) S(t).publishLive(sch, slot, hc, tokens),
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
    return switch (tag) {
        inline else => |t| if (comptime has(t, "commitOwn")) S(t).commitOwn(hc, slot, gen, tokens, cps, prompt_len) else false,
    };
}

/// A prefill the client cancelled keeps nothing unless it salvaged checkpoints.
pub fn cancelledNeedsCheckpoints(slot: *const Slot) bool {
    const tag = tagOfSlot(slot) orelse return false;
    return switch (tag) {
        inline else => |t| if (comptime has(t, "cancelledNeedsCheckpoints")) S(t).cancelledNeedsCheckpoints() else false,
    };
}

/// What the arch's `prepareCommit` readies, for the line that says it failed.
pub fn prepareCommitLabel(slot: *const Slot) []const u8 {
    const tag = tagOfSlot(slot) orelse return "commit preparation";
    return switch (tag) {
        inline else => |t| if (comptime has(t, "prepare_commit_label")) S(t).prepare_commit_label else "commit preparation",
    };
}

/// Who the cancelled-prefill line says would restore as a miss.
pub fn cancelledEntryLabel(slot: *const Slot) []const u8 {
    const tag = tagOfSlot(slot) orelse return "an entry";
    return switch (tag) {
        inline else => |t| if (comptime has(t, "cancelled_entry_label")) S(t).cancelled_entry_label else "an entry",
    };
}

/// A request keeps `kept` of the `max` checkpoints its admission would bill: the arch says so in the log.
pub fn logCheckpointsKept(slot: *const Slot, kept: u32, max: u32) void {
    const tag = tagOfSlot(slot) orelse return;
    switch (tag) {
        inline else => |t| if (comptime has(t, "logCheckpointsKept")) S(t).logCheckpointsKept(kept, max, slot.full_prompt.len),
    }
}

/// The newest checkpoint takes the slot's live indexer history as a view of its capacity buffer.
pub fn handoffHistory(slot: *Slot, cps: []trunk.SSMCheckpoint) void {
    const tag = tagOfSlot(slot) orelse return;
    switch (tag) {
        inline else => |t| if (comptime has(t, "handoffHistory")) S(t).handoffHistory(slot, cps),
    }
}

/// The in-checkpoint head's rows a commit stores beside the KV; null refuses the head's history.
pub fn mtpHeadCommit(slot: *const Slot, head: *Trunk, own_rows: bool) ?HeadParts {
    const tag = tagOfSlot(slot) orelse return .{};
    return switch (tag) {
        inline else => |t| if (comptime has(t, "mtpHeadCommit")) S(t).mtpHeadCommit(head, own_rows) else HeadParts{},
    };
}

/// Where the lookup restores this slot's state, when the arch keeps it outside the SSM entries.
pub fn restoreTarget(slot: *Slot, xfm: *Trunk) ?RestoreTarget {
    const tag = tagOfSlot(slot) orelse return null;
    return switch (tag) {
        inline else => |t| if (comptime has(t, "restoreTarget")) S(t).restoreTarget(slot, xfm) else null,
    };
}

/// The restore `restoreTarget` named is over: an arch that lent it a state takes the lend back.
pub fn restoreEnd(slot: *Slot, xfm: *Trunk) void {
    const tag = tagOfModel(xfm) orelse return;
    switch (tag) {
        inline else => |t| if (comptime has(t, "restoreEnd")) S(t).restoreEnd(slot, xfm),
    }
}

/// The restore `restoreTarget` named has reads left that touch no state (`pc.PendingRestore`): an arch that lent it a
/// state takes the lend back until `restoreResume`, and the request keeps what it took.
pub fn restorePause(slot: *Slot, xfm: *Trunk) void {
    const tag = tagOfModel(xfm) orelse return;
    switch (tag) {
        inline else => |t| if (comptime has(t, "restorePause")) S(t).restorePause(slot, xfm),
    }
}

/// The lend `restorePause` took back, made again: for the restore's end, which `restoreEnd` follows.
pub fn restoreResume(slot: *Slot, xfm: *Trunk) void {
    const tag = tagOfModel(xfm) orelse return;
    switch (tag) {
        inline else => |t| if (comptime has(t, "restoreResume")) S(t).restoreResume(slot, xfm),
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
    return switch (tag) {
        inline else => |t| if (comptime has(t, "writeThrough")) S(t).writeThrough(hc, slot, entry_id, prompt, media, cps, prompt_end, s) else false,
    };
}

/// The assistant sidecar drafts for this request by the arch's own rule.
pub fn nativeDflashArmed(slot: *const Slot) bool {
    const tag = tagOfSlot(slot) orelse return false;
    return switch (tag) {
        inline else => |t| if (comptime has(t, "nativeDflashArmed")) S(t).nativeDflashArmed(slot) else false,
    };
}

/// The pool grid of the arch's thought point; null leaves the head-driven grid.
pub fn thoughtGrid(slot: *const Slot, gen: *const Generator) ?u32 {
    const tag = tagOfSlot(slot) orelse return null;
    return switch (tag) {
        inline else => |t| if (comptime has(t, "thoughtGrid")) S(t).thoughtGrid(gen) else null,
    };
}

/// The arch's own thought point after prefill.
pub fn armThoughtPoint(slot: *Slot, gen: *Generator, tier_takes_points: bool) void {
    const tag = tagOfSlot(slot) orelse return;
    switch (tag) {
        inline else => |t| if (comptime has(t, "armThoughtPoint")) S(t).armThoughtPoint(slot, gen, tier_takes_points),
    }
}

/// The arch's own decode-end restore point after prefill.
pub fn armDecodeEndPoint(slot: *Slot, gen: *Generator, checkpoints_on: bool) void {
    const tag = tagOfSlot(slot) orelse return;
    switch (tag) {
        inline else => |t| if (comptime has(t, "armDecodeEndPoint")) S(t).armDecodeEndPoint(slot, gen, checkpoints_on),
    }
}

/// Captures the arch's own decode-end restore point before commit; null falls through to the shared SSM handover.
pub fn takeDecodeEndPoint(slot: *Slot, hc: *pc.HotPrefixCache, gen: *Generator) ?@import("../mtp_plan.zig").EndPoint {
    const tag = tagOfSlot(slot) orelse return null;
    return switch (tag) {
        inline else => |t| if (comptime has(t, "takeDecodeEndPoint")) S(t).takeDecodeEndPoint(slot, hc, gen) else null,
    };
}

/// A speculative block was published.
pub fn afterSpecBlock(slot: *Slot, gen: *Generator, block: []const u32) void {
    const tag = tagOfSlot(slot) orelse return;
    switch (tag) {
        inline else => |t| if (comptime has(t, "afterSpecBlock")) S(t).afterSpecBlock(slot, gen, block),
    }
}

/// A request ended on this model.
pub fn endRequest(config: *const ModelConfig) void {
    closeRequest(config);
    @import("handle.zig").rest(config);
}

/// A request ended on this model, its slot still to be freed: the pool comes to rest once it is (`cooler.rest`).
pub fn closeRequest(config: *const ModelConfig) void {
    defer @import("handle.zig").closeRequest(config);
    const tag = tagOfConfig(config) orelse return;
    switch (tag) {
        inline else => |t| if (comptime has(t, "endRequest")) S(t).endRequest(config),
    }
}

/// A prefill is retried cold: what the arch holds across requests goes back to its start.
pub fn resetForRetry(slot: *const Slot, xfm: *Trunk) void {
    const tag = tagOfSlot(slot) orelse return;
    switch (tag) {
        inline else => |t| if (comptime has(t, "resetForRetry")) S(t).resetForRetry(slot, xfm),
    }
}

/// The live restore points of a resident model reach SSD.
pub fn flushResident(entry: *model_registry.LoadedModel, why: []const u8) void {
    const tag = tagOfConfig(entry.config) orelse return;
    switch (tag) {
        inline else => |t| if (comptime has(t, "flushResident")) S(t).flushResident(entry, why),
    }
}

const known_hooks = [_][]const u8{
    "facts",              "batches",              "rowCap",                          "row_cap_override",          "max_concurrent_slots", "modelBatches",     "padsBatch",                "batchArm",
    "readyToBatch",       "coolerRows",           "sampleJoinedRows",                "observeBatchedTick",        "batchedForward",       "rowsForward",      "plannerObservesPlainRows", "tickClass",
    "mtpGroupable",       "initRequest",          "checkKvQuant",                    "coldLoadBill",              "modelStateBytes",      "parkedStateBytes", "releaseParked",            "commitsAtCull",
    "prepareCommit",      "publishLive",          "commitOwn",                       "cancelledNeedsCheckpoints", "handoffHistory",       "mtpHeadCommit",    "restoreTarget",            "restoreEnd",
    "writeThrough",       "nativeDflashArmed",    "thoughtGrid",                     "armThoughtPoint",           "armDecodeEndPoint",    "takeDecodeEndPoint", "afterSpecBlock",       "endRequest",       "resetForRetry",            "flushResident",
    "logCheckpointsKept", "prepare_commit_label", "cancelled_entry_label",           "rows_company_min",          "joined_rows_min",      "parkState",        "parkedBesideLive",         "restorePause",
    "restoreResume",      "allowsHostedNarrow",   "single_request_streamed_one_row", "packedPrefillEligible", "packedMaxTokens", "forwardPrefillRows",
};

fn isHook(comptime name: []const u8) bool {
    @setEvalBranchQuota(100_000);
    inline for (known_hooks) |h| if (std.mem.eql(u8, h, name)) return true;
    return false;
}

/// Arch-internal grouped-scheduler exports read by an arch's own state/tests (not dispatch hooks).
const internal_exports = [_][]const u8{
    "evalGroupVerdicts",
    // The grouped planner's host tests exercise these decisions without running a forward.
    "groupBudget",
    "allocateDraftWidthsWithFloor",
    "groupCostPolicy",
    "PackedLayout",
    "slotCopyEligible",
};

fn isInternalExport(comptime name: []const u8) bool {
    @setEvalBranchQuota(100_000);
    inline for (internal_exports) |h| if (std.mem.eql(u8, h, name)) return true;
    return false;
}

test "every enabled arch publishes a sched module, with only its known public declarations" {
    inline for (comptime std.meta.tags(Tag)) |t| {
        const M = S(t);
        inline for (comptime std.meta.declarations(M)) |d| {
            if (comptime !isHook(d) and !isInternalExport(d)) @compileError(@tagName(t) ++ " sched module declares " ++ d ++ ", which no dispatch function reads");
        }
    }
}

test "an unclaimed config has no facts, batches nothing and caps no rows" {
    var config = ModelConfig{ .model_type = "mistral" };
    try std.testing.expectEqual(Facts{}, facts(&config));
    try std.testing.expect(!batches(&config));
    try std.testing.expectEqual(@as(?usize, null), rowCap(&config));
}

test "batching per model type: what batches, and the rows one forward carries" {
    const Row = struct { model_type: []const u8, batches: bool, cap: ?usize };
    const qwen4_cap: ?usize = @min(hwJoinedRowsMax(), 16);
    const rows = [_]Row{
        .{ .model_type = "qwen4_exp", .batches = true, .cap = qwen4_cap },
        .{ .model_type = "mimo_v2", .batches = true, .cap = 4 },
        .{ .model_type = "glm5_next", .batches = true, .cap = 4 },
        .{ .model_type = "deepseek_v41", .batches = false, .cap = null },
        .{ .model_type = "mistral", .batches = false, .cap = null },
    };
    for (rows) |r| {
        if (registry.ofModelType(r.model_type) == null and model.isServedArch(r.model_type)) continue;
        var config = ModelConfig{ .model_type = r.model_type, .full_attention_interval = 4 };
        try std.testing.expectEqual(r.batches, batches(&config));
        try std.testing.expectEqual(r.cap, rowCap(&config));
    }
    if (registry.ofModelType("qwen4_exp") != null) {
        var cooler_q4 = ModelConfig{
            .model_type = "qwen4_exp",
            .full_attention_interval = 4,
            .expert_layout = .exl3_k4,
            .expert_quant_codebook = .spec1,
        };
        @import("../cooler_side.zig").forTest(&cooler_q4, true);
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
    // On MLX the arch's answers stand, whatever its Cooler rows.
    try std.testing.expect(coolerBatches(false, one, true));
    try std.testing.expect(!coolerBatches(false, four, false));
    try std.testing.expectEqual(@as(?usize, 8), coolerRowCap(false, one, 8));
    try std.testing.expectEqual(@as(?usize, null), coolerRowCap(false, four, null));
    // On Sushi Cooler a batch needs the arch's batching and more than one row; the cap is the smaller.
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
    // Non-streamed resident Qwen4 (expert_streaming=false, expert_resident=false default, max_concurrent=1)
    // must keep its joined-rows line and never report single-request streamed fallback.
    if (comptime @hasField(Tag, "qwen4")) {
        var qwen_cfg = ModelConfig{
            .model_type = "qwen4_exp",
            .full_attention_interval = 4,
            .expert_layout = .exl3_k4,
            .expert_quant_codebook = .spec1,
            .max_concurrent = 1,
            .cooler = .{ .for_test = true },
        };
        try std.testing.expect(!singleRequestStreamedOneRow(&qwen_cfg));
        const qline = coolerRowsLine(&buf, &qwen_cfg).?;
        try std.testing.expect(std.mem.indexOf(u8, qline, "single-request streamed load") == null);
        try std.testing.expect(std.mem.startsWith(u8, qline, "[cooler] one forward carries "));
    }
    // Streamed Hy4-Flash at max_concurrent=1 keeps joined rows (arch does not suppress joined rows at C=1).
    if (comptime @hasField(Tag, "hy4flash")) {
        var hy4_cfg = ModelConfig{
            .model_type = "hy_v4_flash",
            .expert_streaming = true,
            .expert_resident = false,
            .expert_cache_slots = 256,
            .max_concurrent = 1,
            .cooler = .{ .for_test = true },
        };
        hy4_cfg.hy4flash = try @import("../hy4flash/hy4_config.zig").parseText(@import("../hy4flash/hy4_config.zig").release_file);
        try std.testing.expect(!singleRequestStreamedOneRow(&hy4_cfg));
        try std.testing.expect(std.mem.startsWith(u8, coolerRowsLine(&buf, &hy4_cfg).?, "[cooler] one forward carries 6 rows"));
    }
    // Streamed Step-5 at max_concurrent=1 keeps joined rows (arch does not suppress joined rows at C=1).
    if (comptime @hasField(Tag, "step5")) {
        var s5_cfg = ModelConfig{
            .model_type = "step5_vl",
            .expert_streaming = true,
            .expert_resident = false,
            .expert_cache_slots = 128,
            .max_concurrent = 1,
            .cooler = .{ .for_test = true },
        };
        s5_cfg.step5 = try @import("../step5/step5_config.zig").parseText(@import("../step5/step5_fixtures.zig").config);
        try std.testing.expect(!singleRequestStreamedOneRow(&s5_cfg));
        try std.testing.expect(std.mem.startsWith(u8, coolerRowsLine(&buf, &s5_cfg).?, "[cooler] one forward carries 5 rows"));
    }
    // Streamed DSv4.1 suppresses joined rows only when expert_streaming && !expert_resident && max_concurrent <= 1.
    if (comptime @hasField(Tag, "dsv41")) {
        var ds_cfg = ModelConfig{
            .model_type = "deepseek_v41",
            .expert_streaming = true,
            .expert_resident = false,
            .expert_cache_slots = 113,
            .max_concurrent = 1,
            .cooler = .{ .for_test = true },
        };
        ds_cfg.dsv41 = try @import("../dsv41/dsv41_config.zig").releaseStqForTest();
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
    if (registry.ofModelType(config.model_type) == null) return error.SkipZigTest;
    config.expert_streaming = true;
    const streamed = coolerRows(&config);
    try std.testing.expectEqual(@as(usize, 1), streamed.rows);
    try std.testing.expect(std.mem.indexOf(u8, streamed.why.?, "stream") != null);
    // A resident plan still runs through the stream engine: the plan's answer is `expert_resident`.
    config.expert_resident = true;
    // Rows are Sushi Cooler's: a resident load on MLX keeps one row.
    try std.testing.expectEqual(@as(usize, 1), coolerRows(&config).rows);
    config.cooler.for_test = true;
    const resident = coolerRows(&config);
    try std.testing.expect(resident.rows >= 8);
    try std.testing.expect(resident.why == null);
    try std.testing.expect(std.mem.indexOf(u8, resident.note.?, "exact arm") != null);
}

test "only Flash-Next gates its long-context rules and caps its checkpoints; only the thinking-point archs arm one" {
    const Row = struct { model_type: []const u8, long_ctx: bool, caps: bool, thought: ThoughtPoint, release: bool, always: bool };
    const rows = [_]Row{
        .{ .model_type = "qwen4_exp", .long_ctx = true, .caps = true, .thought = .with_mtp, .release = false, .always = false },
        .{ .model_type = "glm5_next", .long_ctx = false, .caps = false, .thought = .always, .release = true, .always = false },
        .{ .model_type = "deepseek_v41", .long_ctx = false, .caps = false, .thought = .off, .release = false, .always = true },
        .{ .model_type = "mimo_v2", .long_ctx = false, .caps = false, .thought = .off, .release = false, .always = false },
        .{ .model_type = "hy_v4_flash", .long_ctx = false, .caps = false, .thought = .off, .release = false, .always = true },
        .{ .model_type = "step5_vl", .long_ctx = false, .caps = false, .thought = .off, .release = false, .always = true },
    };
    for (rows) |r| {
        if (registry.ofModelType(r.model_type) == null) continue;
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

test "an arch with no request state restores into the SSM entries and commits the generic way" {
    inline for (.{ "qwen4_exp", "mimo_v2" }) |model_type| {
        if (registry.ofModelType(model_type) != null) {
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

test "a slot's own request state is billed, released and culled with no config to name its arch" {
    if (comptime !@hasField(Tag, "glm5")) return error.SkipZigTest;
    var lm: model_registry.LoadedModel = undefined;
    lm.handle = null;
    lm.config = null;
    var slot = Slot.initForTest(std.testing.io, std.testing.allocator, &lm);
    slot.bindCtxForTest();
    slot.model = &lm;
    slot.request = null;
    try std.testing.expectEqual(@as(u64, 0), requestBytes(&slot));
    try std.testing.expect(!commitsAtCull(&slot));
    slot.request = NativeRequest.of(.glm5, try arch_state.RequestType(.glm5).init(std.testing.allocator, 2));
    defer slot.request.?.deinit();
    slot.request.?.as(.glm5).?.offset = 4;
    try std.testing.expectEqual(slot.request.?.residentBytes(), requestBytes(&slot));
    try std.testing.expect(commitsAtCull(&slot));
    releaseState(&slot);
    try std.testing.expectEqual(@as(usize, 0), slot.request.?.as(.glm5).?.offset);
}

test "row-width policy: hwJoinedRowsMax matches matrix-unit capability" {
    const exl3 = @import("sushi_exl3");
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
    // Zero experts, zero top_k, or hw_max <= 1 always stay exclusive (1 row).
    try std.testing.expectEqual(@as(usize, 1), streamedRowsCap(0, 8, 128, 16));
    try std.testing.expectEqual(@as(usize, 1), streamedRowsCap(384, 0, 128, 16));
    try std.testing.expectEqual(@as(usize, 1), streamedRowsCap(384, 8, 128, 0));
    try std.testing.expectEqual(@as(usize, 1), streamedRowsCap(384, 8, 128, 1));
    // Unset or tighter than 2 * per_row (with cold working-set headroom) stays exclusive (1 row).
    try std.testing.expectEqual(@as(usize, 1), streamedRowsCap(384, 8, 0, 16));
    try std.testing.expectEqual(@as(usize, 1), streamedRowsCap(384, 8, 55, 16));
    try std.testing.expectEqual(@as(usize, 1), streamedRowsCap(8, 3, 5, 16));
    try std.testing.expectEqual(@as(usize, 1), streamedRowsCap(8, 2, 3, 16));
    try std.testing.expectEqual(@as(usize, 1), streamedRowsCap(512, 16, 103, 16));
    // Roomy streamed caches scale smoothly with working-set headroom up to hw_max.
    try std.testing.expectEqual(@as(usize, 2), streamedRowsCap(384, 8, 56, 16));
    try std.testing.expectEqual(@as(usize, 2), streamedRowsCap(8, 3, 6, 16));
    try std.testing.expectEqual(@as(usize, 3), streamedRowsCap(8, 2, 6, 16));
    try std.testing.expectEqual(@as(usize, 2), streamedRowsCap(512, 16, 104, 16));
    try std.testing.expectEqual(@as(usize, 2), streamedRowsCap(384, 8, 64, 16));
    try std.testing.expectEqual(@as(usize, 5), streamedRowsCap(384, 8, 128, 16));
    // Release DSv4.1 (384 experts, top_k=6): 48 GB tight (~34) stays 1; 64 GB (~65) -> 3; 96 GB (113) -> 6; 128 GB (192) -> 13.
    try std.testing.expectEqual(@as(usize, 1), streamedRowsCap(384, 6, 34, 32));
    try std.testing.expectEqual(@as(usize, 2), streamedRowsCap(384, 6, 44, 32));
    try std.testing.expectEqual(@as(usize, 3), streamedRowsCap(384, 6, 65, 32));
    try std.testing.expectEqual(@as(usize, 6), streamedRowsCap(384, 6, 113, 32));
    try std.testing.expectEqual(@as(usize, 13), streamedRowsCap(384, 6, 192, 32));
    // Past hw_max, clamps to hw_max.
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

    // Resident on engine, width-exact -> full hardware ceiling with resident note.
    const resident = joinedCoolerRows(base);
    try std.testing.expectEqual(hw, resident.rows);
    try std.testing.expect(resident.why == null);
    try std.testing.expectEqualStrings("resident note", resident.note.?);

    // Non-engine load -> 1 row with mlx_why.
    var off_engine = base;
    off_engine.on_engine = false;
    const mlx_res = joinedCoolerRows(off_engine);
    try std.testing.expectEqual(@as(usize, 1), mlx_res.rows);
    try std.testing.expectEqualStrings("runs on MLX", mlx_res.why.?);
    try std.testing.expect(mlx_res.note == null);

    // Non-width-exact load -> 1 row with width_exact_why.
    var non_exact = base;
    non_exact.width_exact = false;
    const ne_res = joinedCoolerRows(non_exact);
    try std.testing.expectEqual(@as(usize, 1), ne_res.rows);
    try std.testing.expectEqualStrings("non-exact layout", ne_res.why.?);
    try std.testing.expect(ne_res.note == null);

    // Streamed tight (below multi-row working-set headroom) -> 1 row with streamed_why even when off-engine.
    var tight = base;
    tight.expert_resident = false;
    tight.cache_slots = 34;
    tight.on_engine = false;
    const tight_res = joinedCoolerRows(tight);
    try std.testing.expectEqual(@as(usize, 1), tight_res.rows);
    try std.testing.expectEqualStrings("streamed tight", tight_res.why.?);

    // Streamed roomy on engine -> min(hw, streamedRowsCap) with streamed_note.
    var roomy = base;
    roomy.expert_resident = false;
    roomy.cache_slots = 113;
    const roomy_res = joinedCoolerRows(roomy);
    try std.testing.expectEqual(@min(hw, @as(usize, 6)), roomy_res.rows);
    try std.testing.expect(roomy_res.why == null);
    try std.testing.expectEqualStrings("streamed note", roomy_res.note.?);

    // Streamed roomy off engine -> 1 row with mlx_why.
    var roomy_mlx = roomy;
    roomy_mlx.on_engine = false;
    try std.testing.expectEqualStrings("runs on MLX", joinedCoolerRows(roomy_mlx).why.?);

    // Streamed roomy non-exact -> 1 row with width_exact_why.
    var roomy_ne = roomy;
    roomy_ne.width_exact = false;
    try std.testing.expectEqualStrings("non-exact layout", joinedCoolerRows(roomy_ne).why.?);

    // Explicit RowCapOverride below hwJoinedRowsMax caps both resident and streamed roomy loads.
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

    // Explicit RowCapOverride <= 1 forces 1 row and surfaces override.why on engine/exact loads,
    // while keeping on_engine/width_exact precedence symmetric across resident and streamed roomy loads.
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
    inline for (comptime std.meta.tags(Tag)) |t| {
        if (comptime has(t, "row_cap_override")) {
            const ov: RowCapOverride = S(t).row_cap_override;
            try std.testing.expect(ov.rows >= 1);
            try std.testing.expect(ov.why.len > 0);
        }
    }
    const Case = struct { model_type: []const u8, override_rows: ?usize };
    const cases = [_]Case{
        .{ .model_type = "glm5_next", .override_rows = 4 },
        .{ .model_type = "mimo_v2", .override_rows = 4 },
        .{ .model_type = "qwen4_exp", .override_rows = null },
        .{ .model_type = "deepseek_v41", .override_rows = null },
        .{ .model_type = "hy_v4_flash", .override_rows = null },
        .{ .model_type = "step5_vl", .override_rows = null },
        .{ .model_type = "mistral", .override_rows = null },
    };
    for (cases) |c| {
        if (registry.ofModelType(c.model_type) == null and model.isServedArch(c.model_type)) continue;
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
