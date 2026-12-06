//! A load on the static bill's ledger (docs/bill_redesign.md parts 4 and 9): its budget, read once while its weights are
//! resident and before its chunk is chosen; its model bill, committed at the seal from the engine's own counts; its
//! context in closed form; and each request's admission and end, decided on the ledger's lines. A load is on it when
//! its arch answers `ledgerTerms` (it plans) and it warms (its plans are built in the warm).
const std = @import("std");
const ledger = @import("ledger.zig");
const bills = @import("bills.zig");
const bills_policy = @import("bills_policy.zig");
const bills_ledger = @import("bills_ledger.zig");
const bills_machine = @import("bills_machine.zig");
const bills_refusal = @import("bills_refusal.zig");
const streaming_budget = @import("streaming_budget.zig");
const gpu_mem = @import("gpu_mem.zig");
const model_mod = @import("model.zig");
const expert_io = @import("expert_io.zig");
const sched = @import("arch/sched.zig");
const log = @import("log.zig");
const metrics = @import("status.zig");
const scheduler_mod = @import("scheduler.zig");
const forward_refusal = @import("forward_refusal.zig");
const request_media = @import("request_media.zig");
const vision_queue = @import("vision_queue.zig");
const arch_media = @import("arch/media.zig");
const slot_admission = @import("slot_admission.zig");
const model_registry = @import("model_registry.zig");
const kv_quant = @import("kv_quant.zig");
const pc = @import("prefix_cache.zig");
const arch_flags = @import("arch/flags.zig");

const ModelConfig = model_mod.ModelConfig;
const mb: u64 = 1 << 20;

/// The engine's counts at a load's start: what the load holds is what they gained since.
pub const Before = struct {
    held: gpu_mem.EngineHeld,
    weights: u64,
    slots: u64,
    metal: u64,
    mlx: u64,
    /// The active bytes (`gpu_mem.activeBytes`), MLX's and the engine's.
    active: u64,

    pub fn now() Before {
        const m = gpu_mem.metalAllocated();
        return .{ .held = gpu_mem.engineHeld(), .weights = model_mod.owned_bytes.load(.monotonic), .slots = expert_io.slab_bytes.load(.monotonic), .metal = m.metal, .mlx = m.mlx, .active = gpu_mem.activeBytes() };
    }

    /// What Metal allocated for the load past every buffer the engine and MLX count: the pipelines the warm compiled
    /// before the seal, with whatever else the driver keeps for them. A remainder, so never below 0. The pool's free
    /// buffers from before the load that it released (the warm's trim) left Metal's count, not the load's. Aliased
    /// buffers (`EngineHeld.aliased`, e.g. expert slabs mapped over the static arena's tail) appear in Metal's count
    /// under both the backing buffer and each aliased buffer, so their delta is excluded here rather than charged to
    /// pipelines.
    pub fn pipelinesSince(b: Before) u64 {
        const m = gpu_mem.metalAllocated();
        const h = gpu_mem.engineHeld();
        return pipelinesRemainder(
            b.heldSinceFrom(h, model_mod.owned_bytes.load(.monotonic), expert_io.slab_bytes.load(.monotonic)),
            b.metal,
            m.metal,
            b.mlx,
            m.mlx,
            b.held.free -| h.free,
            b.held.aliased,
            h.aliased,
        );
    }

    fn heldSinceFrom(b: Before, h: gpu_mem.EngineHeld, weights_now: u64, slots_now: u64) u64 {
        return (h.pool -| b.held.pool) +| (h.free -| b.held.free) +| (h.arena -| b.held.arena) +| (weights_now -| b.weights) +| (slots_now -| b.slots);
    }

    /// Pure remainder calculation behind `pipelinesSince`, kept pure so host-tier tests can verify every signed delta
    /// (free-pool trims, MLX delta, and aliased Metal buffer delta across initial loads, multi-model loads, and
    /// rollbacks) without a live GPU.
    fn pipelinesRemainder(
        held_since: u64,
        metal_before: u64,
        metal_now: u64,
        mlx_before: u64,
        mlx_now: u64,
        released_free: u64,
        aliased_before: u64,
        aliased_now: u64,
    ) u64 {
        const counted = @as(i128, held_since) +
            (@as(i128, mlx_now) - @as(i128, mlx_before)) +
            (@as(i128, aliased_now) - @as(i128, aliased_before)) -
            @as(i128, released_free);
        const rest = @as(i128, metal_now) - @as(i128, metal_before) - counted;
        if (rest <= 0) return 0;
        return @intCast(@min(rest, @as(i128, std.math.maxInt(u64))));
    }

    /// What this load holds as Metal holds it: the pool buffers it took into use and the free ones added since (a free
    /// buffer it reused was the pool's before it), its arena, and the regions the loader mapped and the expert slabs,
    /// whole pages (the engine's mapped count is the arrays' bytes).
    pub fn heldSince(b: Before) u64 {
        return b.heldSinceFrom(gpu_mem.engineHeld(), model_mod.owned_bytes.load(.monotonic), expert_io.slab_bytes.load(.monotonic));
    }

    /// What this load added to the active bytes (`gpu_mem.activeBytes`), whose mapped part is the arrays' bytes.
    fn activeSince(b: Before) u64 {
        return gpu_mem.engineHeld().total() -| b.held.total();
    }

    /// The load's model bill from the engine's own counts (part 4): the weights the loader mapped, the expert slabs,
    /// the arena, what the pool keeps (`static`), and what Metal allocated past them (`pipelines`); the margin is
    /// the S6 per-GPU constant (`bills_machine.billMarginBytes()`, D7).
    pub fn modelBill(b: Before) ledger.ModelBill {
        const h = gpu_mem.engineHeld();
        return .{
            .weights = model_mod.owned_bytes.load(.monotonic) -| b.weights,
            .slots = expert_io.slab_bytes.load(.monotonic) -| b.slots,
            .static = h.pool -| b.held.pool,
            .arena = h.arena -| b.held.arena,
            .pipelines = b.pipelinesSince(),
            .margin = bills_machine.billMarginBytes(),
        };
    }
};

/// Whether a load of `config` serves on the ledger: its arch bills only there (`bills_ledger.ledgerArch`) and it warms.
pub fn onLedger(config: *const ModelConfig, warms: bool) bool {
    return warms and bills_ledger.ledgerArch(config);
}

/// B (part 9): the static-bill planning ceiling (`bills_machine.ceilingNowStatic`, 0 GiB default wired margin unless
/// overridden) less what the process held before this load: what MLX holds, its cache too, and the other resident
/// models (only the pre-load engine free-pool bytes still sitting idle in `engineFree()`, since any byte trimmed back
/// to Metal is gone and any byte reused by this load is already counted in `activeSince()`/`heldSince()`), and the
/// decoder pools lent out of it.
pub fn budgetFor(b: Before) u64 {
    const engine_free = gpu_mem.engineFree();
    const mlx_cache = gpu_mem.cacheBytes() -| engine_free;
    const others = (bills_machine.promisedActive(gpu_mem.activeBytes(), null) -| b.activeSince()) +| mlx_cache +| @min(b.held.free, engine_free);
    return bills_machine.ceilingNowStatic().planning() -| others;
}

/// Exact unsigned bytes donors must cede so `budgetFor(b) >= target`, preserving any saturation deficit
/// when `others > ceilingNowStatic().planning()`.
pub fn budgetShortfall(b: Before, target: u64) u64 {
    const engine_free = gpu_mem.engineFree();
    const mlx_cache = gpu_mem.cacheBytes() -| engine_free;
    const others = (bills_machine.promisedActive(gpu_mem.activeBytes(), null) -| b.activeSince()) +| mlx_cache +| @min(b.held.free, engine_free);
    return (others +| target) -| bills_machine.ceilingNowStatic().planning();
}

/// The budget of a load's ledger inside `room` (`budgetFor`): `--memory-budget-gb`, the whole of what the user gave this
/// model, bounds it where given, so the load's bill and its requests together stay under it. The machine's room bounds
/// it otherwise, and always from above.
pub fn budgetWithin(room: u64, config: *const ModelConfig) u64 {
    const given = streaming_budget.memoryBudgetTenthsToBytes(config.expert_memory_budget_tenths);
    return if (given > 0) @min(room, given) else room;
}

/// The load's ledger opens with its budget, read once here. Returns the room its chunk and context are chosen in: the
/// budget less what the load holds now and its margin.
pub fn open(config: *ModelConfig, b: Before) error{OutOfMemory}!u64 {
    // Release idle load-time temporary pool buffers (e.g. stacked STQ fuse, ownBuiltWeights, coarse rerank build)
    // before reading `heldSince` so dead freed buffers are not charged against the ledger's prefill/context room.
    if (comptime !@import("build_options").host_tier) {
        if (@import("cooler_side.zig").onEngine(config)) {
            const mlx = @import("mlx.zig");
            mlx.engine.close();
            mlx.engine.trim();
        }
    }
    const l = try std.heap.c_allocator.create(ledger.Ledger);
    l.* = .{};
    const room = budgetFor(b);
    l.setBudget(budgetWithin(room, config));
    config.static_ledger = l;
    const held = b.heldSince();
    if (l.budget() < room)
        log.info("[ledger] budget {d} MB (--memory-budget-gb, inside the {d} MB the planning ceiling leaves beside MLX and the other models); the load holds {d} MB so far\n", .{ l.budget() / mb, room / mb, held / mb })
    else
        log.info("[ledger] budget {d} MB (the planning ceiling less what MLX and the other models hold); the load holds {d} MB so far\n", .{ l.budget() / mb, held / mb });
    return l.budget() -| held -| bills_machine.billMarginBytes() -| bills_policy.heldPointsBill(config);
}

/// The load ends or fails: its ledger goes with it.
pub fn close(config: *ModelConfig) void {
    const l = config.static_ledger orelse return;
    config.static_ledger = null;
    l.letGo();
    std.heap.c_allocator.destroy(l);
}

const SealContext = struct {
    ctx: bills_ledger.LedgerContext,
    fits: u32,
    auto_window: u32,
    window: u32,
};

fn sealContext(config: *const ModelConfig, room: u64, terms: ledger.RequestTerms) SealContext {
    const auto_window = bills_ledger.ledgerAutoWindow(config);
    const window = bills_ledger.ledgerWindow(config);
    const auto_fits = ledger.contextFor(room, terms, auto_window);
    const ctx = bills_ledger.ledgerContext(config, auto_fits);
    const fits = if (window == auto_window) auto_fits else ledger.contextFor(room, terms, window);
    return .{ .ctx = ctx, .fits = fits, .auto_window = auto_window, .window = window };
}

/// The load's warm ended: its plans are built and its pool keeps only what the load made. Its model bill is committed
/// on the ledger, and its context computed once in closed form beside it (`ledger.contextFor`) and kept on the ledger
/// (`Ledger.context`). The static and pipelines the warm added were not known when the chunk was chosen, so a fixed
/// context (`--ctx-size`, the model's `ctx_size`, a pinned one) the lines no longer hold refuses the load by name, with
/// the widest narrower chunk that holds it (`bills.chunkHoldingContext`, its arena measured dry from the plans).
pub fn seal(config: *ModelConfig, b: Before, arena: bills.ArenaAt) !void {
    const l = config.static_ledger.?;
    var bill = b.modelBill();
    // The restore points the SSD tier holds in RAM: a fixed budget, never released for an admission.
    bill.host = bills_policy.heldPointsBill(config);
    var why: ledger.Refusal = undefined;
    bill.reserveOn(l, &why) catch {
        log.err("[ledger] the model bill of {d} MB is past the budget of {d} MB ({t} refused at {d} MB committed)\n", .{ bill.sum() / mb, l.budget() / mb, why.line, why.committed / mb });
        return error.ModelBillPastBudget;
    };
    const terms = l.terms.?;
    const room = l.room();
    const sc = sealContext(config, room, terms);
    const ctx = sc.ctx;
    const fits = sc.fits;
    if (ctx.tokens == 0 or ctx.tokens > fits) {
        var rung: ?u32 = null;
        var chunks_buf: [256]u8 = undefined;
        var min: u32 = 0;
        switch (bills_ledger.prefillChunkBounds(&chunks_buf, config)) {
            .bounds => |bounds| {
                min = bounds.min;
                rung = try bills_ledger.chunkHoldingContext(config, bounds, config.static_prefill_chunk, @max(ctx.tokens, 1), bill.sum() - bill.arena, l.budget(), arena);
            },
            .refused => {},
        }
        var line: [640]u8 = undefined;
        log.err("{s}\n", .{contextRefusalLine(&line, .{ .context = ctx, .needed = terms.at(@max(ctx.tokens, 1)), .bill = bill.sum(), .budget = l.budget(), .room = room, .fits = fits, .chunk = config.static_prefill_chunk, .min = min, .rung = rung })});
        return error.ContextDoesNotFit;
    }
    if (ctx.source == .auto) config.pinned_context = ctx.tokens;
    l.context.store(fits, .release);
    // `bill.sum()` already includes `bill.host = bills.heldPointsBill(config)`.
    const floor = sealFloorBytes(config, l.budget(), bill.sum(), terms, ctx.tokens);
    l.sealFloor(bill.sum(), ctx.tokens, sc.window, floor);
    l.holdWhole(gpu_mem.activeBytes() -| b.active);
    if (ctx.source == .auto and config.expert_memory_budget_tenths > 0 and config.expert_resident and ctx.tokens < sc.auto_window) {
        var tbuf: [16]u8 = undefined;
        log.info("[ledger] kept all routed experts resident inside --memory-budget-gb {s} GiB by trading down context from {d} default to {d} tokens\n", .{
            bills_refusal.formatTenthsGb(&tbuf, config.expert_memory_budget_tenths),
            sc.auto_window,
            ctx.tokens,
        });
    }
    const margin_info = bills_machine.billMarginNow();
    log.info("[ledger] model bill {d} MB: weights {d} MB, slots {d} MB, static {d} MB, pipelines {d} MB, arena {d} MB, host {d} MB, margin {d} MB ({s}); budget {d} MB (floor {d} MB, cedable {d} MB); context {d} tokens ({t}) at {d} B a token beside {d} MB fixed and {d} MB of restore points a request, chunk {d}; Metal holds {d} MB for the process, its footprint is {d} MB\n", .{
        bill.sum() / mb,  bill.weights / mb,          bill.slots / mb,   bill.static / mb,            bill.pipelines / mb,                 bill.arena / mb,                bill.host / mb,
        bill.margin / mb, margin_info.source.label(), l.budget() / mb,   floor / mb,                  l.cedableNow() / mb,                 ctx.tokens,                     ctx.source,
        terms.per_token,  terms.fixed / mb,           terms.points / mb, config.static_prefill_chunk, gpu_mem.metalAllocated().metal / mb, metrics.getAppMemFootprintMb(),
    });
}

/// Non-cedable seal floor for a static-ledger load: `model_bill` plus `max(1, max_concurrent)` full-context
/// requests and, when a vision tower is kept resident (`config.keeps_tower`), the largest single-image encode/media
/// headroom so donor ceding cannot invalidate an already-admitted media request.
pub fn sealFloorBytes(
    config: *const ModelConfig,
    budget: u64,
    model_bill_bytes: u64,
    terms: ledger.RequestTerms,
    served_ctx: u32,
) u64 {
    const vision_headroom: u64 = if (config.keeps_tower) arch_media.largestImageEncodeBytes(config) else 0;
    return @min(budget, model_bill_bytes +| @as(u64, @max(1, config.max_concurrent)) *| terms.at(served_ctx) +| vision_headroom);
}

/// What a seal's refusal of a context says: the context and where it came from, what it needs beside the model bill at
/// the load's chunk, the room the budget leaves and the tokens that hold, and the widest narrower chunk (down to `min`)
/// that would hold it.
const ContextRefusal = struct { context: bills_ledger.LedgerContext, needed: u64, bill: u64, budget: u64, room: u64, fits: u32, chunk: u64, min: u32, rung: ?u32 };

fn contextRefusalLine(buf: []u8, r: ContextRefusal) []const u8 {
    var remedy_buf: [192]u8 = undefined;
    const label = r.context.source.label();
    const remedy = if (r.rung) |rung|
        std.fmt.bufPrint(&remedy_buf, "a prefill chunk of {d} rows holds it: pass --prefill-chunk-max {d}", .{ rung, rung }) catch "a narrower prefill chunk holds it"
    else switch (r.context.source) {
        .flag, .setting => std.fmt.bufPrint(&remedy_buf, "no prefill chunk down to the min of {d} rows holds it: lower {s}", .{ r.min, label }) catch "lower the context",
        .pinned => "no prefill chunk holds it, and the session keeps the context it advertised: free memory, or restart the server",
        .auto => "not one token fits at any prefill chunk: free memory",
    };
    return std.fmt.bufPrint(buf, "[ledger] {s} of {d} tokens needs {d} MB beside the model bill of {d} MB at a prefill chunk of {d} rows; the budget of {d} MB leaves {d} MB, which holds {d} tokens; {s}", .{ label, r.context.tokens, bills_policy.mbUp(r.needed), r.bill / mb, r.chunk, r.budget / mb, r.room / mb, r.fits, remedy }) catch "[ledger] the context does not fit";
}

/// Why a request's `kv_quant` is refused, in one text (D103), or null when the load takes it. A load on the ledger serves
/// only its own width, since it sized its context and its region and planned its forwards there: a request naming another
/// is refused by that width, and by the arch's own words too when its cache cannot store the width at all. Any other load
/// is refused only by its arch. The text is written into `buf`.
pub fn kvRefusal(buf: []u8, config: *const ModelConfig, kv: kv_quant.KVQuantConfig) !?[]const u8 {
    const arch_says = arch_flags.kvQuantRequestRefusal(config, kv);
    if (config.static_ledger == null) return arch_says;
    const own = bills_policy.configuredKvQuantFor(config);
    if (kv.scheme == own.scheme and (kv.scheme == .off or kv.bits == own.bits)) return arch_says;
    return try std.fmt.bufPrint(buf, "This model serves only kv_quant {s}, the width it was loaded with (--kv-quant): a request may not name another.{s}{s}", .{ own.wireName(), if (arch_says != null) " " else "", arch_says orelse "" });
}

/// What a request reserves on its load's ledger, priced once by `reservation`: every reader of a request's bill (its
/// admission, the connection thread's check, the scheduler's hold, a refusal's figures) reads this.
pub const Reservation = struct {
    /// The load's terms at the request's reach (prompt and max_tokens), device.
    reach: u64,
    projection: u64 = 0,
    /// The rows its images' encode writes, device.
    encode: u64 = 0,
    /// Its images' decoded pixels, host.
    media: u64 = 0,

    /// What goes on the ledger's `state` line.
    pub fn state(r: Reservation) u64 {
        return r.reach +| r.encode +| r.projection;
    }

    pub fn total(r: Reservation) u64 {
        return r.state() +| r.media;
    }

    fn take(r: Reservation, l: *ledger.Ledger, why: *ledger.Refusal) error{OverBudget}!void {
        try l.reserveMany(&.{ .{ .state, r.state() }, .{ .media, r.media } }, why);
    }

    fn give(r: Reservation, l: *ledger.Ledger) void {
        l.release(.state, r.state());
        l.release(.media, r.media);
    }
};

/// A request's bill on a load on the ledger, from the terms the load fixed (`Ledger.terms`) and the media it brings.
pub fn reservation(config: *const ModelConfig, prompt_len: usize, max_tokens: u32, media: ?*const vision_queue.DeferredMedia) Reservation {
    var r: Reservation = .{ .reach = config.static_ledger.?.terms.?.at(@as(u64, prompt_len) +| max_tokens) };
    if (bills_policy.pricing_ablation) r.projection = bills_policy.archHook("ablationWorkspace", u64, config, .{ prompt_len, max_tokens }) orelse std.math.maxInt(u64);
    if (media) |d| {
        const in = request_media.mediaInputs(config, d.images, d.videos);
        var rows: usize = 0;
        for (d.blocks) |b| rows += b.rows;
        r.encode = arch_media.mediaBill(config, in.worst, 0, rows) orelse 0;
        r.media = in.input_bytes;
    }
    return r;
}

/// The connection thread's answer for a request on a load on the ledger: what admission would decide on the lines now.
pub const Check = union(enum) {
    /// Admit, release the parked state, or wait: the scheduler holds a wait.
    proceed,
    /// It does not fit even once the running request ends: the figures the client is told.
    refused: model_registry.MemoryContextRefusal,
};

/// Off-ledger media encode fit check (`request_media.towerFitFault` against `visionEncodeAvailable`),
/// returning the refusal when an oversized image/video would fail mid-stream in `vision_queue`.
pub fn offLedgerMediaFault(config: *const ModelConfig, media: *const vision_queue.DeferredMedia) ?request_media.MediaFault {
    var rows: usize = 0;
    for (media.blocks) |b| rows += b.rows;
    return request_media.towerFitFault(config, media.images, media.videos, rows, request_media.visionEncodeAvailable(config));
}

pub fn check(config: *const ModelConfig, prompt_len: usize, max_tokens: u32, media: ?*const vision_queue.DeferredMedia) Check {
    const l = config.static_ledger.?;
    const r = reservation(config, prompt_len, max_tokens, media);
    const s = l.snapshot();
    if (ledger.decide(s, r.total()) != .refuse) return .proceed;
    const room = s.roomAfter(.running);
    // The reach that fits is what the room leaves past the encode's rows and the pixels.
    const maximum = ledger.contextFor(room -| r.encode -| r.media -| r.projection, l.terms.?, bills_ledger.ledgerWindow(config));
    const prompt: u64 = prompt_len;
    log.warn("  prompt {d} tokens needs {d} MB, {d} MB is free once the running request ends and the parked state is released - rejecting\n", .{ prompt_len, r.total() / mb, room / mb });
    return .{ .refused = .{
        .requested = prompt +| max_tokens,
        .maximum = maximum,
        .needed = r.total(),
        .available = room,
        .kv_bits = bills_policy.defaultKvBits(config),
        .chunk = config.static_prefill_chunk,
        .asked_max_tokens = max_tokens,
        .fitting_max_tokens = @intCast(@min(@as(u64, max_tokens), @as(u64, maximum) -| prompt)),
        .smaller_pack = config.smaller_pack,
    } };
}

/// Bytes held in `entry.prefix_cache` by non-checked-out RAM entries whose immutable `id` appears in `protect_ids`
/// (shared/restored by live slots and therefore un-evictable until those slots finish or COW).
pub fn protectedParkedBytes(entry: *const model_registry.LoadedModel, protect_ids: []const u64) u64 {
    if (protect_ids.len == 0) return 0;
    const hc = if (entry.prefix_cache) |*p| p else return 0;
    var total: u64 = 0;
    for (hc.entries.items) |e| {
        if (e.checkout == null and e.id != 0 and std.mem.indexOfScalar(u64, protect_ids, e.id) != null) {
            total +|= e.kv_bytes;
        }
    }
    return total;
}

/// The scheduler's hold of a pending request on a load on the ledger: its reservation against the room `ledger.decide`
/// admits it in once evictable parked state is released, excluding parked hot-cache entries currently protected by live
/// slots (`protect_ids`). Null for a load off the ledger.
pub fn holdBillProtecting(
    config: *const ModelConfig,
    model: ?*const model_registry.LoadedModel,
    prompt_len: usize,
    max_tokens: u32,
    media: ?*const vision_queue.DeferredMedia,
    protect_ids: []const u64,
) ?slot_admission.MemoryBill {
    const l = config.static_ledger orelse return null;
    const r = reservation(config, prompt_len, max_tokens, media);
    const protected = if (model) |m| protectedParkedBytes(m, protect_ids) else 0;
    return .{ .needed = r.total(), .available = l.snapshot().roomAfter(.parked) -| protected, .held = r.total() };
}

/// Convenience wrapper over `holdBillProtecting` with no live-protected parked entries.
pub fn holdBill(config: *const ModelConfig, prompt_len: usize, max_tokens: u32, media: ?*const vision_queue.DeferredMedia) ?slot_admission.MemoryBill {
    return holdBillProtecting(config, null, prompt_len, max_tokens, media, &.{});
}

const too_big = "This request does not fit in this model's memory budget; nothing ran.\nTo serve it:\n- Lower max_tokens, shorten the prompt or send fewer or smaller images.";
const must_wait = "This request fits this model's memory budget only once the running request ends; nothing ran.\nTo serve it:\n- Retry once the running request ends.";

/// Bytes held parked in `entry.prefix_cache`: its non-checked-out RAM entries. The SSD tier's held points are the
/// load's host line (`bills.heldPointsBill`). Checked-out entries belong to an active slot already reserved on
/// `.state` and are never evicted on admission.
fn hotCacheParkedBytes(entry: *const model_registry.LoadedModel) u64 {
    const hc = if (entry.prefix_cache) |*p| p else return 0;
    var total: u64 = 0;
    for (hc.entries.items) |e| {
        if (e.checkout == null) total +|= e.kv_bytes;
    }
    return total;
}

/// All parked state bytes a model holds on the static ledger: arch-owned parked state plus unpinned hot-cache RAM.
/// While a request holds `.state > 0`, queries `sched.parkedBesideLive` so single-row models (`!serves_rows` /
/// `!serves_requests`) never double-count their live request's sole state onto `.parked`.
pub fn parkedBytes(entry: *model_registry.LoadedModel) u64 {
    const live = if (entry.config) |c| if (c.static_ledger) |l| l.of(.state) > 0 else false else false;
    const arch_parked = if (live) sched.parkedBesideLive(entry) else sched.parkedStateBytes(entry);
    return arch_parked +| hotCacheParkedBytes(entry);
}

/// Admission reclaims `.parked` memory until `ask.bytes` went: what the arch parks, then the RAM tier's sessions,
/// each least recently used first with the waiting prompt's own last. What that covers stays. The SSD tier's held
/// points are the load's fixed host line and stay too.
fn releaseParked(entry: *model_registry.LoadedModel, ask: sched.ParkedAsk) void {
    const before = parkedBytes(entry);
    var left = ask.bytes;
    sched.releaseParked(entry, .{
        .bytes = left,
        .prompt = ask.prompt,
        .has_tools = ask.has_tools,
        .media_limits = ask.media_limits,
        .kv = ask.kv,
        .protect_ids = ask.protect_ids,
    });
    left = ask.bytes -| (before -| parkedBytes(entry));
    if (left == 0) return;
    if (entry.prefix_cache) |*hc| {
        if (hc.releaseSessions(left, ask.prompt, ask.has_tools, ask.media_limits, ask.kv, ask.protect_ids, "admission") > 0) @import("mlx.zig").engine.trim();
    }
}

/// Decides after `releaseParked` + `syncParked` have drained every evictable parked item:
/// an unreleasable `.parked` shortfall while another request is running (`.state > 0`) that fits
/// once running ends refuses with `must_wait` instead of `too_big`.
pub fn postReleaseRefusal(after: ledger.Snapshot, need: u64) ?[]const u8 {
    if (after.committed +| need <= after.budget) return null;
    if (after.of(.state) > 0 and (after.committed -| after.freeable(.running)) +| need <= after.budget) return must_wait;
    return too_big;
}

/// Outcome of donor ceding (`cedeFromDonorWith` / `cedeFromDonor`): exact bytes ceded and whether parked-state
/// flush ran (so callers refresh `Before.now()` whenever `flush_fn` touched Metal/pool state, even if `.parked`
/// lagged before `syncParked`).
pub const CedeDonorResult = struct {
    given: u64 = 0,
    flushed: bool = false,
};

fn logDonorCede(id: []const u8, given: u64, l: *const ledger.Ledger) void {
    log.info("[ledger] donor {s} ceded {d} MB (budget now {d} MB, floor {d} MB, context {d} tokens)\n", .{
        id,
        given / mb,
        l.budget() / mb,
        l.floorBytes() / mb,
        l.context.load(.acquire),
    });
}

/// Pure core of donor ceding with parked-state flush (D90 amendment): if `l.cedableNow() < want` while
/// `l.cedableAfterParked() > l.cedableNow()`, invokes `flush_fn(flush_ctx, flush_bytes)` first (releasing parked
/// state above the seal floor via D86), then atomically calls `l.cede(want)`. Returns exact bytes ceded and
/// whether `flush_fn` ran.
pub fn cedeFromDonorWith(
    l: *ledger.Ledger,
    want: u64,
    flush_ctx: anytype,
    comptime flush_fn: fn (@TypeOf(flush_ctx), u64) void,
) CedeDonorResult {
    if (want == 0) return .{};
    var flushed = false;
    const now = l.cedableNow();
    if (now < want) {
        const after = l.cedableAfterParked();
        if (after > now) {
            flush_fn(flush_ctx, @min(want - now, after - now));
            flushed = true;
        }
    }
    return .{ .given = l.cede(want), .flushed = flushed };
}

/// Flushes `donor`'s parked state above its seal floor (D86) if needed, then atomically cedes up to `want` bytes
/// from `donor`'s static ledger. Inference thread only (switches engine turn to `donor` while releasing parked state).
/// Guards single-row donors with an active request (`l.of(.state) > 0` and nothing parked beside live) so live
/// state is never synced onto `.parked` or wiped, while idle headroom above `@max(floor, committed)` still cedes.
pub fn cedeFromDonor(donor: *model_registry.LoadedModel, want: u64, protect_ids: []const u64) CedeDonorResult {
    if (want == 0) return .{};
    const config = donor.config orelse return .{};
    const l = config.static_ledger orelse return .{};
    const has_backing = donor.handle != null or donor.prefix_cache != null;
    if (has_backing) syncParked(donor);
    if (has_backing and l.of(.state) > 0 and sched.parkedBesideLive(donor) == 0 and hotCacheParkedBytes(donor) == 0) {
        const given = l.cede(want);
        if (given > 0) logDonorCede(donor.id, given, l);
        return .{ .given = given, .flushed = false };
    }
    const Ctx = struct { donor: *model_registry.LoadedModel, protect_ids: []const u64 };
    const res = cedeFromDonorWith(l, want, Ctx{ .donor = donor, .protect_ids = protect_ids }, struct {
        fn flush(ctx: Ctx, bytes: u64) void {
            const turn = @import("arch/handle.zig").turnFor(ctx.donor.handle, ctx.donor.config);
            defer turn.end();
            releaseParked(ctx.donor, .{
                .bytes = bytes,
                .protect_ids = ctx.protect_ids,
            });
            syncParked(ctx.donor);
        }
    }.flush);
    if (res.given > 0) logDonorCede(donor.id, res.given, l);
    return res;
}

/// Synchronizes the ledger's `.parked` line after an out-of-band prefix-cache eviction/spill (e.g. `spillIdleEntries`).
pub fn syncParked(entry: *model_registry.LoadedModel) void {
    const config = entry.config orelse return;
    const l = config.static_ledger orelse return;
    const now = parkedBytes(entry);
    if (!l.setLine(.parked, now)) return;
    l.publish();
}

/// The request in `slot` begins its prefill on a load on the ledger: its reservation is admitted on the ledger's lines
/// (`ledger.decide`), the parked state released when it must be (protecting `protect_ids` held live by sibling slots),
/// the reservation taken, and free RAM checked as an advisory warning only (never refuses a request within budget;
/// macOS may compress or swap other apps' memory, #109). Inference thread, before the request allocates anything, its
/// encode included.
pub fn admit(slot: *scheduler_mod.Slot) error{PrefillDoesNotFit}!void {
    return admitProtecting(slot, &.{});
}

pub fn admitProtecting(slot: *scheduler_mod.Slot, protect_ids: []const u64) error{PrefillDoesNotFit}!void {
    const config = slot.model.config orelse return;
    const l = config.static_ledger orelse return;
    // A slot holds one reservation: a prefill run again (a retry) is admitted again from nothing.
    if (slot.ledger) |held| held.give(l);
    slot.ledger = null;
    const pricing = bills_policy.priceAblation(@import("arch/adaptive.zig").requestAblated(&slot.request));
    defer bills_policy.pricing_ablation = pricing;
    const r = reservation(config, slot.full_prompt.len, slot.max_tokens, slot.deferred_media);
    // The parked line as held now: a release is sized from it, so one that lags would leave the request short.
    syncParked(slot.model);
    const s = l.snapshot();
    const verdict = ledger.decide(s, r.total());
    log.info("[admission] needed={d} MB committed={d} MB budget={d} MB verdict={t} req={d}\n", .{ r.total() / mb, s.committed / mb, s.budget / mb, verdict, slot.request_id });
    switch (verdict) {
        .admit => {},
        .release_parked => {
            const media_rule: pc.MediaRule = .{
                .vision_key = slot.vision_key,
                .media_start = slot.media_start,
                .chain = slot.media_chain,
            };
            releaseParked(slot.model, .{
                .bytes = (s.committed +| r.total()) -| s.budget,
                .prompt = slot.full_prompt,
                .has_tools = slot.has_tools,
                .media_limits = media_rule.limits(),
                .kv = slot.cache.config,
                .protect_ids = protect_ids,
            });
            syncParked(slot.model);
            if (postReleaseRefusal(l.snapshot(), r.total())) |why_text| return refuse(why_text);
        },
        // The scheduler holds a request the lines would make wait (`slot_admission.memoryAdmitCount`), so a wait here
        // is a request the ledger cannot cover while another still holds its reservation.
        .wait => return refuse(must_wait),
        .refuse => return refuse(too_big),
    }
    var why: ledger.Refusal = undefined;
    r.take(l, &why) catch return refuse(postReleaseRefusal(l.snapshot(), r.total()) orelse too_big);
    const free_ram = metrics.getAvailableMemBytes();
    if (ledger.freeRamBelowNeed(free_ram, r.total())) {
        log.warn("[admission] free RAM {d} MB is below the {d} MB reservation; admitting within budget (macOS may compress/swap other apps) req={d}\n", .{ free_ram / mb, r.total() / mb, slot.request_id });
    }
    slot.ledger = r;
}

fn refuse(text: []const u8) error{PrefillDoesNotFit} {
    forward_refusal.record(text);
    return error.PrefillDoesNotFit;
}

/// Test-only counter incremented whenever `requestEnded` fires the over-park drift alarm (`held > r.state() +| was`).
pub var over_park_alarms_for_test: u64 = 0;

/// The request in `slot` ended on the inference thread (finished, failed, cancelled), or its slot is cleaned up (a client
/// that left mid-decode never reaches the first): its reservation and the state it took over give way to what the model
/// now parks for the next one (`parkedBytes`), in one step. A slot that holds no reservation (never
/// admitted, or already ended) changes nothing. State held past the bill is said, by name.
pub fn requestEnded(slot: *scheduler_mod.Slot) void {
    const config = slot.model.config orelse return;
    const l = config.static_ledger orelse return;
    const r = slot.ledger orelse return;
    slot.ledger = null;
    const was = l.of(.parked);
    const remaining_state = l.of(.state) -| r.state();
    // Single-row loads (`!serves_rows` / `!serves_requests`) still hold `.state = r.state()` until `replaceLine`
    // drops it atomically below, so when the last request ends (`remaining_state == 0`), fall back to
    // `modelStateBytes` so the newly-parked single-row state is recorded on `.parked`.
    const arch_parked = if (remaining_state > 0)
        sched.parkedBesideLive(slot.model)
    else
        @max(sched.parkedStateBytes(slot.model), sched.modelStateBytes(slot));
    const held = arch_parked +| hotCacheParkedBytes(slot.model);
    if (held > r.state() +| was) {
        if (@import("builtin").is_test) over_park_alarms_for_test += 1;
        log.err("[ledger] the model parks {d} MB, past the {d} MB its request and the state it took over were billed\n", .{ held / mb, (r.state() +| was) / mb });
    }
    l.replaceLine(&.{ .{ .state, r.state() }, .{ .media, r.media } }, .parked, held);
    const committed = l.snapshot().committed;
    l.publish();
    log.info("[ledger] request end: {d} tokens; it reserved {d} MB and the model parks {d} MB; {d} MB committed at its end of the {d} MB budget; Metal holds {d} MB for the process, its footprint is {d} MB req={d}\n", .{ slot.full_prompt.len +| slot.completion_tokens, r.state() / mb, held / mb, committed / mb, l.budget() / mb, gpu_mem.metalAllocated().metal / mb, metrics.getAppMemFootprintMb(), slot.request_id });
}

/// `/props` `memory.ledger` of a load on the ledger; null for any other.
pub fn propsJson(allocator: std.mem.Allocator, config: *const ModelConfig) !?[]u8 {
    const l = config.static_ledger orelse return null;
    var out: std.Io.Writer.Allocating = .init(allocator);
    errdefer out.deinit();
    try ledger.writeJson(l.snapshot(), &out.writer);
    return try out.toOwnedSlice();
}

const testing = std.testing;

test "static bill: a load given --memory-budget-gb opens its ledger at that budget, never past the room the machine leaves" {
    const gib: u64 = 1 << 30;
    var config: ModelConfig = .{};
    try testing.expectEqual(100 * gib, budgetWithin(100 * gib, &config));
    config.expert_memory_budget_tenths = 480;
    try testing.expectEqual(48 * gib, budgetWithin(100 * gib, &config));
    try testing.expectEqual(40 * gib, budgetWithin(40 * gib, &config));
}

test "static bill: a request at another KV width than its load's is refused naming the load's width on a load on the ledger, and passes at the load's width or on a load off it" {
    var config: ModelConfig = .{};
    var buf: [384]u8 = undefined;
    const own = bills_policy.configuredKvQuantFor(&config);
    const other: kv_quant.KVQuantConfig = if (own.scheme == .off) .affine(8) else .dense;
    try testing.expect(try kvRefusal(&buf, &config, other) == null);
    var l: ledger.Ledger = .{};
    config.static_ledger = &l;
    try testing.expect(try kvRefusal(&buf, &config, own) == null);
    const why = (try kvRefusal(&buf, &config, other)).?;
    var want: [32]u8 = undefined;
    try testing.expect(std.mem.indexOf(u8, why, try std.fmt.bufPrint(&want, "serves only kv_quant {s},", .{own.wireName()})) != null);
}

test "static bill: a refused context names where it came from, and the widest chunk that holds it or that none does" {
    var buf: [640]u8 = undefined;
    const base: ContextRefusal = .{ .context = .{ .tokens = 65536, .source = .setting }, .needed = 9000 * mb, .bill = 40000 * mb, .budget = 48000 * mb, .room = 8000 * mb, .fits = 60000, .chunk = 8192, .min = 512, .rung = 2048 };
    const setting = contextRefusalLine(&buf, base);
    try testing.expect(std.mem.indexOf(u8, setting, "the model's ctx_size setting of 65536 tokens") != null);
    try testing.expect(std.mem.indexOf(u8, setting, "--ctx-size") == null);
    try testing.expect(std.mem.indexOf(u8, setting, "a prefill chunk of 2048 rows holds it: pass --prefill-chunk-max 2048") != null);
    var flag = base;
    flag.context.source = .flag;
    flag.rung = null;
    const none = contextRefusalLine(&buf, flag);
    try testing.expect(std.mem.indexOf(u8, none, "--ctx-size of 65536 tokens") != null);
    try testing.expect(std.mem.indexOf(u8, none, "no prefill chunk down to the min of 512 rows holds it: lower --ctx-size") != null);
}

test "static bill: a context one byte short of the room names a need above the room it names" {
    var buf: [640]u8 = undefined;
    const line = contextRefusalLine(&buf, .{ .context = .{ .tokens = 65536, .source = .setting }, .needed = 8000 * mb + 1, .bill = 40000 * mb, .budget = 48000 * mb, .room = 8000 * mb, .fits = 65535, .chunk = 8192, .min = 512, .rung = null });
    try testing.expect(std.mem.indexOf(u8, line, "needs 8001 MB beside the model bill") != null);
    try testing.expect(std.mem.indexOf(u8, line, "leaves 8000 MB") != null);
}

test "static bill: postReleaseRefusal yields wait when unreleasable .parked short falls while another request runs" {
    const num_lines = std.enums.values(ledger.Line).len;
    var by_line: [num_lines]u64 = @splat(0);
    by_line[@backingInt(ledger.Line.weights)] = 40 * mb;
    by_line[@backingInt(ledger.Line.state)] = 10 * mb;
    by_line[@backingInt(ledger.Line.parked)] = 25 * mb;
    const pinned_running: ledger.Snapshot = .{ .budget = 100 * mb, .committed = 75 * mb, .by_line = by_line };
    try testing.expect(postReleaseRefusal(pinned_running, 25 * mb) == null);
    try testing.expectEqualStrings(must_wait, postReleaseRefusal(pinned_running, 40 * mb).?);
    try testing.expectEqualStrings(too_big, postReleaseRefusal(pinned_running, 61 * mb).?);

    var idle_by_line: [num_lines]u64 = @splat(0);
    idle_by_line[@backingInt(ledger.Line.weights)] = 40 * mb;
    idle_by_line[@backingInt(ledger.Line.parked)] = 25 * mb;
    const pinned_idle: ledger.Snapshot = .{ .budget = 100 * mb, .committed = 65 * mb, .by_line = idle_by_line };
    try testing.expectEqualStrings(too_big, postReleaseRefusal(pinned_idle, 40 * mb).?);
}

test "static bill: pipelinesRemainder excludes aliased Metal buffer delta across initial loads, multi-model loads, and rollbacks" {
    // 1. Plain load (no arena-tail aliasing): Metal delta past held + MLX is real pipelines.
    const held_plain: u64 = (8_579 + 102_725 + 498 + 2_167) * mb;
    try testing.expectEqual(29 * mb, Before.pipelinesRemainder(
        held_plain,
        4 * mb,
        4 * mb + held_plain + 29 * mb,
        0,
        0,
        0,
        0,
        0,
    ));

    // 2. Arena-tail aliased load (reproducing streamed DS4.1 at --ssd-budget-gb 108):
    //    Metal counts both the 2,167 MB arena and the 1,894 MB aliased layer slabs wrapped over its tail.
    const held_aliased: u64 = (8_579 + 96_823 + 497 + 2_167) * mb;
    const aliased_layer: u64 = 1_894 * mb;
    try testing.expectEqual(29 * mb, Before.pipelinesRemainder(
        held_aliased,
        4 * mb,
        4 * mb + held_aliased + aliased_layer + 29 * mb,
        0,
        0,
        0,
        0,
        aliased_layer,
    ));

    // 3. Combined with free-pool trim (`released_free`) and MLX delta.
    try testing.expectEqual(29 * mb, Before.pipelinesRemainder(
        held_aliased,
        500 * mb,
        500 * mb + held_aliased + aliased_layer + 16 * mb - 128 * mb + 29 * mb,
        64 * mb,
        80 * mb,
        128 * mb,
        0,
        aliased_layer,
    ));

    // 4. Multi-model baseline: model A already holds `aliased_layer` at `Before.now()`.
    //    4a. Model B does not alias: aliased delta is 0.
    const base_metal: u64 = 110_000 * mb;
    const held_b: u64 = 12_000 * mb;
    try testing.expectEqual(12 * mb, Before.pipelinesRemainder(
        held_b,
        base_metal,
        base_metal + held_b + 12 * mb,
        0,
        0,
        0,
        aliased_layer,
        aliased_layer,
    ));
    //    4b. Model B also aliases 512 MB: only B's +512 MB delta is excluded.
    const aliased_b: u64 = 512 * mb;
    try testing.expectEqual(12 * mb, Before.pipelinesRemainder(
        held_b,
        base_metal,
        base_metal + held_b + aliased_b + 12 * mb,
        0,
        0,
        0,
        aliased_layer,
        aliased_layer + aliased_b,
    ));

    // 5. Mid-window unalias / rollback (`aliased_now < aliased_before`): signed delta cancels Metal's drop.
    try testing.expectEqual(29 * mb, Before.pipelinesRemainder(
        held_b,
        base_metal,
        base_metal - aliased_layer + held_b + 29 * mb,
        0,
        0,
        0,
        aliased_layer,
        0,
    ));

    // 6. Negative remainder clamps cleanly to 0.
    try testing.expectEqual(@as(u64, 0), Before.pipelinesRemainder(
        held_b,
        base_metal,
        base_metal,
        0,
        0,
        0,
        0,
        aliased_layer,
    ));
}

test "cedeFromDonorWith: flushes parked state above seal floor before atomic cede and skips flush when idle suffices" {
    const base_unseen = ledger.unseenBeside(null);

    var l: ledger.Ledger = .{};
    defer l.letGo();
    const terms: ledger.RequestTerms = .{ .per_token = 10, .fixed = 1_000 };
    l.terms = terms;
    // Budget 120_000: model bill 49_300, max_concurrent 2 * terms.at(500) (6_000) = 12_000 -> floor 61_300.
    l.setBudget(120_000);
    try l.reserve(.weights, 49_300, null);
    l.context.store(ledger.contextFor(120_000 - 49_300, terms, 500), .release);
    l.sealFloor(49_300, 500, 500, 61_300);
    l.holdWhole(49_300);

    // Park 25_000 bytes (total = 74_300 > floor 61_300): cedableNow = 45_700, cedableAfterParked = 58_700.
    try l.reserve(.parked, 25_000, null);
    l.publish();
    try testing.expectEqual(@as(u64, 45_700), l.cedableNow());
    try testing.expectEqual(@as(u64, 58_700), l.cedableAfterParked());

    const Probe = struct {
        l: *ledger.Ledger,
        flushes: u32 = 0,
        asked_bytes: u64 = 0,
        fn flush(self: *@This(), bytes: u64) void {
            self.flushes += 1;
            self.asked_bytes += bytes;
            const parked_now = self.l.of(.parked);
            const drop = @min(bytes, parked_now);
            self.l.release(.parked, drop);
            self.l.publish();
        }
    };

    // 1. Asking 30_000 <= cedableNow (45_700): cedes immediately without flushing parked cache.
    var p = Probe{ .l = &l };
    const r1 = cedeFromDonorWith(&l, 30_000, &p, Probe.flush);
    try testing.expectEqual(@as(u64, 30_000), r1.given);
    try testing.expect(!r1.flushed);
    try testing.expectEqual(@as(u32, 0), p.flushes);
    try testing.expectEqual(@as(u64, 90_000), l.budget());
    try testing.expectEqual(@as(u64, 15_700), l.cedableNow());
    try testing.expectEqual(@as(u64, 28_700), l.cedableAfterParked());

    // 2. Asking 28_000 > cedableNow (15_700), <= cedableAfterParked (28_700): flushes exact 12_300 shortfall first, then cedes 28_000.
    const r2 = cedeFromDonorWith(&l, 28_000, &p, Probe.flush);
    try testing.expectEqual(@as(u64, 28_000), r2.given);
    try testing.expect(r2.flushed);
    try testing.expectEqual(@as(u32, 1), p.flushes);
    try testing.expectEqual(@as(u64, 12_300), p.asked_bytes);
    try testing.expectEqual(@as(u64, 62_000), l.budget());
    try testing.expect(l.budget() >= l.floorBytes());
    try testing.expect(l.context.load(.acquire) >= 500);

    // 3. Rollback restores all ceded bytes cleanly.
    l.restoreCeded(r1.given + r2.given);
    try testing.expectEqual(@as(u64, 120_000), l.budget());

    // 4. Even if `flush_fn` runs while parked bytes are protected/unchanged, `res.flushed` reports true so
    //    callers refresh `Before.now()` whenever `flush_fn` ran.
    const NoopFlush = struct {
        ran: bool = false,
        fn flush(self: *@This(), _: u64) void {
            self.ran = true;
        }
    };
    var nf: NoopFlush = .{};
    const r3 = cedeFromDonorWith(&l, 58_700, &nf, NoopFlush.flush);
    try testing.expect(nf.ran);
    try testing.expect(r3.flushed);
    l.restoreCeded(r3.given);
    try testing.expectEqual(@as(u64, 120_000), l.budget());
    l.letGo();
    try testing.expectEqual(base_unseen, ledger.unseenBeside(null));
}

test "static bill: sealFloorBytes preserves vision headroom when keeps_tower is true so donor cede cannot break admitted media requests" {
    const gib: u64 = 1 << 30;
    const mib: u64 = 1 << 20;
    var cfg = ModelConfig{
        .model_type = "qwen4_exp",
        .has_vision = true,
        .qwen_vision = true,
        .qv_heads = 16,
        .qv_head_dim = 72,
        .qv_hidden = 1152,
        .qv_intermediate = 4304,
        .qv_out_hidden = 2048,
        .qv_patch = 16,
        .qv_temporal_patch = 2,
        .qv_merge = 2,
    };
    const terms: ledger.RequestTerms = .{ .per_token = 1 * mib, .fixed = 0 };
    const ctx: u32 = 10240; // 10 GiB
    const model_bill: u64 = 10 * gib;
    const budget: u64 = 30 * gib;

    // Text-only (keeps_tower == false): floor is model_bill + terms.at(ctx).
    cfg.keeps_tower = false;
    const text_floor = sealFloorBytes(&cfg, budget, model_bill, terms, ctx);
    try testing.expectEqual(model_bill + terms.at(ctx), text_floor);

    // Vision resident (keeps_tower == true): floor includes largestImageEncodeBytes.
    cfg.keeps_tower = true;
    const media_headroom = arch_media.largestImageEncodeBytes(&cfg);
    try testing.expect(media_headroom > 0);
    const vlm_floor = sealFloorBytes(&cfg, budget, model_bill, terms, ctx);
    try testing.expectEqual(@min(budget, text_floor +| media_headroom), vlm_floor);

    // After donor cede down to vlm_floor, an already-HTTP-admitted full-context + single-image request still admits.
    var l: ledger.Ledger = .{};
    defer l.letGo();
    l.terms = terms;
    l.setBudget(budget);
    try l.reserve(.weights, model_bill, null);
    l.sealFloor(model_bill, ctx, ctx, vlm_floor);
    l.holdWhole(model_bill);
    _ = l.cede(budget);
    try testing.expectEqual(ledger.Verdict.admit, ledger.decide(l.snapshot(), terms.at(ctx) +| media_headroom));
}

test "static bill: holdBillProtecting subtracts live-protected parked entries from available headroom" {
    const a = testing.allocator;
    const gib: u64 = 1 << 30;
    const mib: u64 = 1 << 20;
    var l: ledger.Ledger = .{};
    defer l.letGo();
    l.setBudget(20 * gib);
    try l.reserve(.weights, 8 * gib, null);
    try l.reserve(.state, 4 * gib, null);
    try l.reserve(.parked, 6 * gib, null);
    l.terms = .{ .per_token = 1 * mib };

    var cfg = ModelConfig{ .model_type = "qwen4_exp", .max_position_embeddings = 65536 };
    cfg.static_ledger = &l;

    var hc = pc.HotPrefixCache.initWithMem(a, 4, 8 * gib);
    const toks = try a.dupe(u32, &.{ 1, 2, 3, 4 });
    defer a.free(toks);
    try hc.entries.append(a, .{
        .id = 7,
        .tokens = toks,
        .has_tools = false,
        .snapshot = .{ .entries = &.{}, .step = 4, .allocator = a, .config = .dense },
        .last_used = 1,
        .quant_config = .dense,
        .kv_bytes = 6 * gib,
        .checkout = null,
    });
    var lm: model_registry.LoadedModel = undefined;
    lm.config = &cfg;
    lm.prefix_cache = hc;
    defer lm.prefix_cache.?.entries.deinit(a);

    // Without protect_ids, full roomAfter(.parked) = 8 GiB is available.
    const unprotected = holdBillProtecting(&cfg, &lm, 1, 6143, null, &.{}).?;
    try testing.expectEqual(@as(u64, 6 * gib), unprotected.needed);
    try testing.expectEqual(@as(u64, 8 * gib), unprotected.available);

    // With entry 7 protected by a live slot, available drops to 8 - 6 = 2 GiB so scheduler holds the candidate.
    const protected = holdBillProtecting(&cfg, &lm, 1, 6143, null, &.{7}).?;
    try testing.expectEqual(@as(u64, 6 * gib), protected.needed);
    try testing.expectEqual(@as(u64, 2 * gib), protected.available);
}

test "static bill: DSV4.1 RAM checkpoint counts clamp 0 and 16 to 4 across lazy-disk and RAM-only modes, and ledgerTerms stays unchanged when RAM tier is off" {
    const dsv41_bill = @import("dsv41/dsv41_bill.zig");
    const dsv41_config = @import("dsv41/dsv41_config.zig");
    const dsv41_prefix = @import("dsv41/dsv41_prefix.zig");
    const server_state = @import("server_state.zig");

    const saved_cp_max = server_state.ssm_checkpoint_max;
    const saved_cp_stride = server_state.ssm_checkpoint_stride;
    const saved_wt = pc.disk_write_through_override;
    defer {
        server_state.ssm_checkpoint_max = saved_cp_max;
        server_state.ssm_checkpoint_stride = saved_cp_stride;
        pc.disk_write_through_override = saved_wt;
    }
    server_state.ssm_checkpoint_stride = 4096;
    pc.disk_write_through_override = false;

    var config = ModelConfig{ .model_type = "deepseek_v41", .expert_streaming = true, .stream_mtp_head = true };
    config.dsv41 = try dsv41_config.parseText(dsv41_config.release_config);
    config.serve_defaults = dsv41_config.Config.serveDefaults(model_mod.ServeDefaults);
    config.max_position_embeddings = 1_048_576;
    @import("cooler_side.zig").forTest(&config, true);
    defer @import("cooler_side.zig").forTest(&config, false);
    config.prefix_cache.stamped = true;

    // 1. RAM tier OFF (SSD-first default): zero RAM checkpoint copies; disk writer permit on copy_cap.
    config.prefix_cache.plan.ram = .{ .enabled = false, .bytes = 0, .source = .default };
    config.prefix_cache.plan.disk = .{ .mode = .cap, .bytes = 20 << 30, .source = .flag };
    try testing.expectEqual(@as(u64, 0), dsv41_bill.ramCheckpointCount(&config, 2048));
    try testing.expectEqual(@as(u64, 0), dsv41_bill.hotEntryCheckpointsKept(&config, 2048));
    const base_terms = dsv41_bill.ledgerTerms(&config, 16, 2048).?;
    try testing.expectEqual(server_state.disk_writer_permit_bytes, base_terms.copy_cap);

    // 2. RAM tier ON: both default lazy-disk-persist RAM+SSD AND RAM-only keep `checkpointMax` (4) checkpoints
    //    for both `ssm_checkpoint_max = 0` and `16`, and honor smaller explicit caps like `2`.
    config.prefix_cache.plan.ram = .{ .enabled = true, .bytes = 16 << 30, .source = .flag };
    for ([_]bool{ true, false }) |disk_on| {
        config.prefix_cache.plan.disk = if (disk_on)
            .{ .mode = .cap, .bytes = 20 << 30, .source = .flag }
        else
            .{ .mode = .off, .bytes = 0, .source = .flag };

        for ([_]u32{ 0, 16 }) |raw_max| {
            server_state.ssm_checkpoint_max = raw_max;
            const want: u64 = dsv41_prefix.checkpointMax(raw_max);
            try testing.expectEqual(@as(u64, 4), want);
            try testing.expectEqual(want, dsv41_bill.ramCheckpointCount(&config, 2048));
            try testing.expectEqual(want, dsv41_bill.hotEntryCheckpointsKept(&config, 2048));
            const ram_terms = dsv41_bill.ledgerTerms(&config, 16, 2048).?;
            try testing.expectEqual((1 + want) * base_terms.per_token, ram_terms.per_token);
            try testing.expect(ram_terms.points > base_terms.points);
            try testing.expectEqual(@as(u64, 0), ram_terms.copy_cap);
        }

        server_state.ssm_checkpoint_max = 2;
        try testing.expectEqual(@as(u64, 2), dsv41_bill.ramCheckpointCount(&config, 2048));
        try testing.expectEqual(@as(u64, 2), dsv41_bill.hotEntryCheckpointsKept(&config, 2048));
    }

    // 3. Explicit eager write-through (`lazy_disk_persist == false`) on RAM+SSD: prefill still holds `checkpointMax`
    //    (4) copies while `hot_keeps_newest` trims the committed hot entry to `CHECKPOINT_HOT_KEPT` (2).
    config.prefix_cache.plan.disk = .{ .mode = .cap, .bytes = 20 << 30, .source = .flag };
    pc.disk_write_through_override = true;
    server_state.ssm_checkpoint_max = 16;
    try testing.expectEqual(@as(u64, 4), dsv41_bill.ramCheckpointCount(&config, 2048));
    try testing.expectEqual(@as(u64, pc.CHECKPOINT_HOT_KEPT), dsv41_bill.hotEntryCheckpointsKept(&config, 2048));

    // 4. Stride disabled (`0`): zero checkpoints billed even when RAM tier is on.
    server_state.ssm_checkpoint_stride = 0;
    try testing.expectEqual(@as(u64, 0), dsv41_bill.ramCheckpointCount(&config, 2048));
    try testing.expectEqual(@as(u64, 0), dsv41_bill.hotEntryCheckpointsKept(&config, 2048));
}

test "static bill: sealContext keeps serve_defaults.context for auto, admits explicit --ctx-size up to window, and preserves donor cede invariants" {
    const server_state = @import("server_state.zig");
    const saved_ctx = server_state.server_config.max_context_size;
    defer server_state.server_config.max_context_size = saved_ctx;
    server_state.server_config.max_context_size = 0;

    var cfg = ModelConfig{
        .model_type = "deepseek_v41",
        .max_position_embeddings = 1_048_576,
        .serve_defaults = .{ .context = 1_000_000 },
    };
    const terms: ledger.RequestTerms = .{ .per_token = 1000, .fixed = 100 * mb };
    const plenty: u64 = 4 << 30;

    // 1. Omitted --ctx-size seals at serve_defaults.context (1,000,000).
    const auto_sc = sealContext(&cfg, plenty, terms);
    try testing.expectEqual(bills_ledger.ContextSource.auto, auto_sc.ctx.source);
    try testing.expectEqual(@as(u32, 1_000_000), auto_sc.ctx.tokens);
    try testing.expectEqual(@as(u32, 1_000_000), auto_sc.fits);
    try testing.expectEqual(@as(u32, 1_000_000), auto_sc.window);

    // 2. Explicit --ctx-size 1,048,576 seals at 1,048,576 with window=1,048,576 so donor cede preserves next_ctx >= served_context.
    server_state.server_config.max_context_size = 1_048_576;
    const full_sc = sealContext(&cfg, plenty, terms);
    try testing.expectEqual(bills_ledger.ContextSource.flag, full_sc.ctx.source);
    try testing.expectEqual(@as(u32, 1_048_576), full_sc.ctx.tokens);
    try testing.expectEqual(@as(u32, 1_048_576), full_sc.fits);
    try testing.expectEqual(@as(u32, 1_048_576), full_sc.window);

    var l: ledger.Ledger = .{};
    defer l.letGo();
    l.terms = terms;
    const model_bill_bytes: u64 = 10 << 30;
    const budget: u64 = model_bill_bytes + plenty;
    l.setBudget(budget);
    try l.reserve(.weights, model_bill_bytes, null);
    l.context.store(full_sc.fits, .release);
    const floor = sealFloorBytes(&cfg, budget, model_bill_bytes, terms, full_sc.ctx.tokens);
    l.sealFloor(model_bill_bytes, full_sc.ctx.tokens, full_sc.window, floor);
    l.holdWhole(model_bill_bytes);
    const ceded = l.cede(budget);
    try testing.expect(ceded > 0);
    try testing.expectEqual(@as(u32, 1_048_576), l.context.load(.acquire));

    // 3. Tight room holding 1,020,000 tokens refuses --ctx-size 1,048,576 with accurate fits=1,020,000 (not capped at 1M).
    const room_1020k = terms.at(1_020_000);
    const tight_sc = sealContext(&cfg, room_1020k, terms);
    try testing.expectEqual(@as(u32, 1_048_576), tight_sc.ctx.tokens);
    try testing.expectEqual(@as(u32, 1_020_000), tight_sc.fits);
    try testing.expect(tight_sc.ctx.tokens > tight_sc.fits);

    // 4. static_bill.check() under --ctx-size 1,048,576 reports maximum up to 1,048,576 (not falsely capped at 1,000,000).
    var l_check: ledger.Ledger = .{};
    defer l_check.letGo();
    l_check.terms = terms;
    l_check.setBudget(model_bill_bytes + room_1020k);
    try l_check.reserve(.weights, model_bill_bytes, null);
    cfg.static_ledger = &l_check;
    defer cfg.static_ledger = null;
    const chk = check(&cfg, 1_020_000, 28_576, null);
    try testing.expect(chk == .refused);
    try testing.expectEqual(@as(u32, 1_020_000), chk.refused.maximum);
}
