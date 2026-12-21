//! Sushi Cooler pipeline manifest bring-up, static-bill ledger open/seal, `JobTurn`, `LoadTransaction`
//! rollback/commit ownership, and multi-model ledger donor-cede lifecycle.
const std = @import("std");
const settings = @import("settings.zig");
const weights_mod = @import("weights.zig");
const mlx = @import("../mlx.zig");
const trunk = @import("../trunk.zig");
const model_mod = @import("../model.zig");
const model_weights = @import("../model_weights.zig");
const tokenizer_mod = @import("../text/tokenizer.zig");
const chat_mod = @import("../chat.zig");
const vision_mod = @import("../vision.zig");
const dflash_mod = @import("../dflash.zig");
const generate_mod = @import("../generate.zig");
const spec_kind = @import("../spec_kind.zig");
const mtp_policy = @import("../mtp_policy.zig");
const depth_bounds = @import("../mtp_depth_bounds.zig");
const model_registry_mod = @import("../model_registry.zig");
const catalog_mod = @import("../checkpoint_catalog.zig");
const gpu_mem = @import("../gpu_mem.zig");
const bills = @import("../billing/root.zig");
const bills_policy = @import("../billing/policy.zig");
const bills_ledger = @import("../billing/ledger_plan.zig");
const bills_machine = @import("../billing/machine.zig");
const static_bill = @import("../billing/static_bill.zig");
const ledger_mod = @import("../billing/ledger.zig");
const load_clock = @import("../load_clock.zig");
const log = @import("../log.zig");
const arch_config = @import("../arch/config.zig");
const arch_handle = @import("../arch/handle.zig");
const arch_load = @import("../arch/handle.zig");
const arch_serve = @import("../arch/handle.zig");
const arch_media = @import("../arch/media.zig");
const arch_cooler = @import("../arch/handle.zig");
const cooler_pipelines = @import("../arch/cooler_pipelines.zig");

const ModelConfig = model_mod.ModelConfig;
const Weights = model_weights.Weights;
const Trunk = trunk.Trunk;
const Tokenizer = tokenizer_mod.Tokenizer;
const ChatConfig = chat_mod.ChatConfig;
const VisionEncoder = vision_mod.VisionEncoder;
const DflashModel = dflash_mod.DflashModel;
const ModelRegistry = model_registry_mod.ModelRegistry;
const LoadedModel = model_registry_mod.LoadedModel;
const CheckpointCatalog = catalog_mod.CheckpointCatalog;
const testing = std.testing;

/// Starts preloading a Cooler load's pipeline manifest asynchronously on worker threads so weight I/O can overlap.
/// Caller must call `plan.await()` before the first Metal dispatch (or `plan.deinit()` on error).
pub fn beginPipelinesAsync(io: std.Io, a: std.mem.Allocator, config: *const ModelConfig) ?cooler_pipelines.Plan {
    if (!arch_handle.onEngine(null, config)) return null;
    var plan = cooler_pipelines.beginFor(a, io, config) orelse return null;
    plan.startAsync();
    return plan;
}

/// A Cooler load's pipeline manifest, opened before anything it lists is needed: it first makes what the manifest
/// lists (the warm's and what earlier requests compiled late), on worker threads, so the warm makes nothing it lists;
/// the kept shapes of the load's plans sit beside it. null off Cooler.
pub fn beginPipelines(io: std.Io, a: std.mem.Allocator, config: *const ModelConfig) ?cooler_pipelines.Plan {
    var plan = beginPipelinesAsync(io, a, config) orelse return null;
    _ = plan.await();
    return plan;
}

/// The arena a load on the ledger holds at a candidate chunk, from the plans it recorded (`arch/cooler.zig` `planArena`).
pub const PlanArena = struct {
    xfm: *Trunk,

    pub fn arena(self: *PlanArena) bills.ArenaAt {
        return .{ .ctx = self, .at = at };
    }

    fn at(ctx: *anyopaque, chunk: u32) anyerror!u64 {
        const self: *PlanArena = @ptrCast(@alignCast(ctx));
        return (try arch_cooler.planArena(self.xfm, chunk)) orelse error.LedgerLoadRecordedNoPlans;
    }
};

/// A load that warms, of an arch on the ledger (`static_bill.onLedger`): its ledger opens with its budget, read once, its
/// plans are recorded, its prefill chunk is fixed on the arena they measure (D98), and that arena is made, so its warm
/// runs what a request runs (D107). The trunk's copy of the config takes the chunk. Any other load is left as it is.
pub fn openLedger(config: *ModelConfig, xfm: *Trunk, before: static_bill.Before, warms: bool, tower: ?*arch_media.Tower) !void {
    const plan_t0 = load_clock.now();
    defer load_clock.planDone(plan_t0);
    const room: ?u64 = if (static_bill.onLedger(config, warms)) try static_bill.open(config, before) else null;
    var measured: PlanArena = .{ .xfm = xfm };
    if (room) |r| {
        try bills.refuseStaticChunkBeforePlans(config, r);
        try arch_cooler.planRecord(xfm, tower);
    }
    const chunk = try bills.fixStaticPrefillChunk(config, if (room) |r| .{ .room = r, .arena = measured.arena() } else null);
    if (chunk == 0) return;
    xfm.config.static_prefill_chunk = chunk;
    xfm.config.pinned_prefill_chunk = chunk;
    xfm.config.interleave_prefill_chunk = config.interleave_prefill_chunk;
    xfm.config.tail_alias_wide_arena = config.tail_alias_wide_arena;
    config.static_ledger.?.terms = bills_ledger.ledgerTermsAt(config, bills_policy.defaultKvBits(config), chunk).?;
    try arch_cooler.planLoad(xfm);
}

/// A load on the ledger whose warm ended is sealed: its model bill is committed and its context fixed
/// (`static_bill.seal`), and the trunk's copy of the config takes both. Any other load is left as it is.
pub fn sealLedger(config: *ModelConfig, xfm: *Trunk, before: static_bill.Before) !void {
    if (config.static_ledger == null) return;
    var measured: PlanArena = .{ .xfm = xfm };
    try static_bill.seal(config, before, measured.arena());
    xfm.config.static_ledger = config.static_ledger;
    xfm.config.pinned_context = config.pinned_context;
}

/// One model's load or unload job on the inference thread. A model on the engine's own stream has the job held to
/// its end, so what the job does around the model itself (a pool clear, a limit) asks MLX nothing; beside such a
/// model, any other model's job steps out of the held scope for its span.
pub const JobTurn = struct {
    turn: mlx.engine.Turn,
    own: bool,

    pub fn begin(handle: ?arch_handle.Handle, config: ?*const ModelConfig) JobTurn {
        const own = arch_handle.onEngine(handle, config);
        const turn = mlx.engine.turnTo(own);
        if (own) mlx.engine.hold();
        return .{ .turn = turn, .own = own };
    }

    pub fn end(self: JobTurn) void {
        if (self.own) arch_handle.engineHoldEnd();
        self.turn.end();
    }
};

/// Value-owned transaction owning all transient and staged resources of an in-flight serving load.
/// Replaces scattered `errdefer`s with a single deterministic `errdefer txn.rollback();` tearing down
/// acquired resources in reverse dependency order, and a single infallible `commit()` transferring
/// ownership onto `LoadedModel` and disarming rollback.
pub const LoadTransaction = struct {
    allocator: std.mem.Allocator,
    config: *ModelConfig,
    own_load: bool,
    engine_before: static_bill.Before,
    static_bill_open: bool = true,
    pool_capped: bool = false,
    expert_source_assigned: bool = false,
    drafter_path_owned: []u8 = &[_]u8{},
    cooler_load_entered: bool = false,
    cooler_manifest_settled: bool = false,
    pipelines: ?cooler_pipelines.Plan = null,
    weights_ptr: ?*Weights = null,
    xfm_ptr: ?*Trunk = null,
    vision_ptr: ?*VisionEncoder = null,
    dflash_ptr: ?*DflashModel = null,
    aux_head: ?*anyopaque = null,
    /// Donor ledgers that ceded budget room to admit this load (`errdefer txn.rollback()` restores them via
    /// `restoreCeded`; `commit()` disarms restoration).
    ceded: [16]CededDonor = undefined,
    ceded_len: usize = 0,
    committed: bool = false,
    /// Optional trace sink for deterministic rollback-order unit tests (null in production).
    rollback_trace: ?*RollbackTrace = null,

    pub const CededDonor = struct {
        ledger: *ledger_mod.Ledger,
        bytes: u64,
    };

    pub const RollbackStep = enum {
        aux_head,
        dflash,
        vision,
        trunk,
        weights,
        pipelines,
        cooler_abort,
        pool_cap,
        expert_source_dir,
        drafter_path,
        static_bill,
        ceded_restore,
    };

    pub const RollbackTrace = struct {
        steps: [16]RollbackStep = undefined,
        len: usize = 0,

        pub fn record(self: *RollbackTrace, step: RollbackStep) void {
            if (self.len < self.steps.len) {
                self.steps[self.len] = step;
                self.len += 1;
            }
        }

        pub fn slice(self: *const RollbackTrace) []const RollbackStep {
            return self.steps[0..self.len];
        }
    };

    pub const CommitArgs = struct {
        entry: *LoadedModel,
        tok: *Tokenizer,
        chat_config: *ChatConfig,
        drafter_block_size: u32,
        mtp_enabled: bool,
        mtp_depth: u32,
        mtp_cost_surface: spec_kind.MtpCostSurface,
    };

    pub fn init(allocator: std.mem.Allocator, config: *ModelConfig, own_load: bool) LoadTransaction {
        return .{
            .allocator = allocator,
            .config = config,
            .own_load = own_load,
            .engine_before = static_bill.Before.now(),
        };
    }

    /// True when `l` can be tracked in `ceded` without overflowing the fixed rollback table.
    pub fn canRecordCeded(self: *const LoadTransaction, l: *const ledger_mod.Ledger) bool {
        if (self.ceded_len < self.ceded.len) return true;
        for (self.ceded[0..self.ceded_len]) |c| {
            if (c.ledger == l) return true;
        }
        return false;
    }

    /// Records `bytes` ceded by `l` so `rollback()` restores them if this load fails before `commit()`.
    pub fn recordCeded(self: *LoadTransaction, l: *ledger_mod.Ledger, bytes: u64) void {
        if (bytes == 0) return;
        for (self.ceded[0..self.ceded_len]) |*c| {
            if (c.ledger == l) {
                c.bytes +|= bytes;
                return;
            }
        }
        if (self.ceded_len < self.ceded.len) {
            self.ceded[self.ceded_len] = .{ .ledger = l, .bytes = bytes };
            self.ceded_len += 1;
        }
    }

    /// Arms Cooler pool/manifest abort on rollback once the load enters GPU/pipeline bring-up,
    /// so early CPU-side refusals (launch flags, budget, preflight) never touch Metal pool state.
    pub fn armCoolerAbort(self: *LoadTransaction) void {
        self.cooler_load_entered = true;
    }

    pub fn settlePipelines(self: *LoadTransaction) void {
        self.cooler_load_entered = true;
        self.cooler_manifest_settled = true;
        if (self.pipelines) |*p| _ = p.await();
    }

    fn settlePipelinesCb(ctx: *anyopaque) void {
        const self: *LoadTransaction = @ptrCast(@alignCast(ctx));
        self.settlePipelines();
    }

    pub fn deinitPipelines(self: *LoadTransaction) void {
        if (self.pipelines) |*p| {
            p.deinit();
            self.pipelines = null;
        }
    }

    /// Loads `Weights` + `Trunk` directly against `self.config` (temporarily scoping `overrides.mtp` without
    /// duplicating `ModelConfig`), settling preloaded pipelines right before `initTrunk`.
    pub fn loadTrunk(
        self: *LoadTransaction,
        io: std.Io,
        model_dir: []const u8,
        catalog: ?*const CheckpointCatalog,
        load_vision: bool,
        mtp_override: ?bool,
    ) !void {
        self.cooler_load_entered = true;
        const w = try self.allocator.create(Weights);
        errdefer if (self.weights_ptr == null) self.allocator.destroy(w);
        const x = try self.allocator.create(Trunk);
        errdefer if (self.xfm_ptr == null) self.allocator.destroy(x);
        try weights_mod.loadTrunkCore(io, self.allocator, .{
            .profile = .serve,
            .model_dir = model_dir,
            .config = self.config,
            .catalog = catalog,
            .load_vision = load_vision,
            .mtp_override = mtp_override,
            .on_before_trunk = settlePipelinesCb,
            .on_before_trunk_ctx = self,
            .out_weights = w,
            .out_xfm = x,
        });
        self.weights_ptr = w;
        self.xfm_ptr = x;
    }

    /// Deterministic reverse-dependency teardown of all staged/transient resources on failure.
    /// Idempotent and no-op once `commit()` has disarmed the transaction.
    pub fn rollback(self: *LoadTransaction) void {
        if (self.committed) return;
        if (self.aux_head) |h| {
            if (self.rollback_trace) |tr| tr.record(.aux_head);
            arch_load.freeHead(self.config, self.allocator, h);
            self.aux_head = null;
        }
        if (self.dflash_ptr) |d| {
            if (self.rollback_trace) |tr| tr.record(.dflash);
            d.deinit();
            self.allocator.destroy(d);
            self.dflash_ptr = null;
        }
        if (self.vision_ptr) |v| {
            if (self.rollback_trace) |tr| tr.record(.vision);
            v.deinit();
            self.allocator.destroy(v);
            self.vision_ptr = null;
        }
        if (self.xfm_ptr) |x| {
            if (self.rollback_trace) |tr| tr.record(.trunk);
            x.deinit();
            self.allocator.destroy(x);
            self.xfm_ptr = null;
        }
        if (self.weights_ptr) |w| {
            if (self.rollback_trace) |tr| tr.record(.weights);
            w.deinit();
            self.allocator.destroy(w);
            self.weights_ptr = null;
        }
        if (self.pipelines != null) {
            if (self.rollback_trace) |tr| tr.record(.pipelines);
            self.deinitPipelines();
        }
        if (self.own_load and self.cooler_load_entered) {
            if (self.rollback_trace) |tr| tr.record(.cooler_abort);
            arch_cooler.abortFailedLoad(self.config, self.cooler_manifest_settled);
            self.own_load = false;
            self.cooler_load_entered = false;
            self.cooler_manifest_settled = false;
        } else if (self.pool_capped) {
            if (self.rollback_trace) |tr| tr.record(.pool_cap);
            arch_serve.unloadModel(self.config);
            self.pool_capped = false;
        }
        if (self.expert_source_assigned) {
            if (self.rollback_trace) |tr| tr.record(.expert_source_dir);
            if (self.config.expert_source_dir) |dir| {
                self.allocator.free(dir);
                self.config.expert_source_dir = null;
            }
            self.expert_source_assigned = false;
        }
        if (self.drafter_path_owned.len > 0) {
            if (self.rollback_trace) |tr| tr.record(.drafter_path);
            self.allocator.free(self.drafter_path_owned);
            self.drafter_path_owned = &[_]u8{};
        }
        if (self.static_bill_open) {
            if (self.rollback_trace) |tr| tr.record(.static_bill);
            static_bill.close(self.config);
            self.static_bill_open = false;
        }
        if (self.ceded_len > 0) {
            if (self.rollback_trace) |tr| tr.record(.ceded_restore);
            for (self.ceded[0..self.ceded_len]) |c| c.ledger.restoreCeded(c.bytes);
            self.ceded_len = 0;
        }
    }

    pub fn deinit(self: *LoadTransaction) void {
        self.rollback();
    }

    /// Infallibly transfers ownership of all staged load resources onto `args.entry`, closes the transient
    /// `pipelines` plan, and disarms rollback.
    pub fn commit(self: *LoadTransaction, args: CommitArgs) void {
        self.deinitPipelines();
        const entry = args.entry;
        if (self.weights_ptr) |w| entry.weights = w;
        if (self.xfm_ptr) |xfm_ptr| {
            entry.handle = arch_handle.adopt(xfm_ptr);
            entry.mtp = generate_mod.MtpHeadRef.fromModel(xfm_ptr, args.mtp_enabled, self.aux_head);
            entry.mtp_depth = mtp_policy.resolveMtpDepthCapForSurface(args.mtp_depth, args.mtp_cost_surface);
            xfm_ptr.spec.mtp_depth_free = mtp_policy.mtpDepthCapFree(args.mtp_depth);
            if (self.aux_head) |h| if (arch_load.headDepthCap(self.config, h)) |cap| {
                entry.mtp_depth = @min(entry.mtp_depth, cap);
                xfm_ptr.spec.mtp_depth_free = @min(xfm_ptr.spec.mtp_depth_free, cap);
            };
            const verify_drafts = mtp_policy.mtpVerifyDraftsMax(self.config);
            entry.mtp_depth = @min(entry.mtp_depth, verify_drafts);
            xfm_ptr.spec.mtp_depth_free = @min(xfm_ptr.spec.mtp_depth_free, verify_drafts);
            if (entry.mtp != null and !arch_config.fact(self.config, "no_mtp_head")) log.info("[mtp] depth range {d}..{d} ({s})\n", .{
                depth_bounds.floorFor(depth_bounds.active, entry.mtp_depth),
                entry.mtp_depth,
                if (depth_bounds.active.explicit()) "--mtp-min-depth/--mtp-max-depth" else "default",
            });
        }
        entry.vision_encoder = self.vision_ptr;
        entry.dflash = self.dflash_ptr;
        entry.drafter_block_size = args.drafter_block_size;
        entry.drafter_path = self.drafter_path_owned;
        entry.releaseRetainedCpuState();
        entry.config = self.config;
        entry.tokenizer = args.tok;
        entry.chat_config = args.chat_config;

        self.weights_ptr = null;
        self.xfm_ptr = null;
        self.vision_ptr = null;
        self.dflash_ptr = null;
        self.aux_head = null;
        self.drafter_path_owned = &[_]u8{};
        self.expert_source_assigned = false;
        self.pool_capped = false;
        self.own_load = false;
        self.cooler_load_entered = false;
        self.cooler_manifest_settled = false;
        self.static_bill_open = false;
        self.ceded_len = 0;
        self.committed = true;
    }
};

/// Optional callback supplied by the scheduler coordinator to enumerate live request-protected
/// hot-cache entry IDs for a donor before Pass 2 flushes donor parked state (keeps this leaf
/// free of `scheduler.zig` and `slot_admission.zig`).
pub const LiveDonorProtect = struct {
    ctx: *anyopaque,
    collect: *const fn (ctx: *anyopaque, allocator: std.mem.Allocator, donor: *LoadedModel, out: *std.ArrayList(u64)) void,
};

/// Pass 1 of donor ceding: atomically cedes idle budget room (`cedableNow`) from ready ledger donors (excluding
/// `exclude_id`) without touching GPU/pool state. Safe both before weight load and right before `static_bill.open`.
pub fn cedeDonorsIdleOnly(registry: *ModelRegistry, exclude_id: []const u8, txn: *LoadTransaction, want: u64) u64 {
    if (want == 0) return 0;
    var donors_buf: [16]*LoadedModel = undefined;
    const donors = registry.collectLedgerDonors(exclude_id, &donors_buf);
    var left: u64 = want;
    var total_given: u64 = 0;
    for (donors) |donor| {
        if (left == 0) break;
        const l = (donor.config orelse continue).static_ledger orelse continue;
        if (!txn.canRecordCeded(l)) continue;
        const given = l.cede(left);
        if (given > 0) {
            txn.recordCeded(l, given);
            left -|= given;
            total_given +|= given;
            log.info("[ledger] donor {s} ceded {d} MB (budget now {d} MB, floor {d} MB, context {d} tokens)\n", .{
                donor.id, given >> 20, l.budget() >> 20, l.floorBytes() >> 20, l.context.load(.acquire),
            });
        }
    }
    return total_given;
}

/// Cedes up to `want` bytes from ready ledger donors (excluding `exclude_id`): takes already-idle room (`cedableNow`)
/// across donors first, then flushes donor parked state above seal floor via D86 (`static_bill.cedeFromDonor`,
/// protecting any live slots) only for any remaining shortfall. Records every `(donor, given)` on `txn` so
/// `errdefer txn.rollback()` restores them if this load fails before `commit()`.
/// Call only BEFORE this load allocates Metal/engine buffers, and refresh `txn.engine_before` afterwards when
/// `flushed` is true.
pub fn cedeDonorsForLoad(
    allocator: std.mem.Allocator,
    registry: *ModelRegistry,
    exclude_id: []const u8,
    txn: *LoadTransaction,
    want: u64,
    protect_live: ?LiveDonorProtect,
) static_bill.CedeDonorResult {
    if (want == 0) return .{};
    var given = cedeDonorsIdleOnly(registry, exclude_id, txn, want);
    if (given >= want) return .{ .given = given, .flushed = false };
    var donors_buf: [16]*LoadedModel = undefined;
    const donors = registry.collectLedgerDonors(exclude_id, &donors_buf);
    var left: u64 = want - given;
    var flushed = false;
    for (donors) |donor| {
        if (left == 0) break;
        const l = (donor.config orelse continue).static_ledger orelse continue;
        if (!txn.canRecordCeded(l)) continue;
        var protect: std.ArrayList(u64) = .empty;
        defer protect.deinit(allocator);
        if (protect_live) |p| p.collect(p.ctx, allocator, donor, &protect);
        const res = static_bill.cedeFromDonor(donor, left, protect.items);
        if (res.flushed) flushed = true;
        if (res.given > 0) {
            txn.recordCeded(l, res.given);
            left -|= res.given;
            given +|= res.given;
        }
    }
    return .{ .given = given, .flushed = flushed };
}

/// Unified pre-load donor-cede loop (D90/D86): iteratively reads unclamped `RawMemoryReadings` and cedes
/// unused budget room above ready ledger donors' seal floors (`cedeDonorsForLoad`, refreshing `txn.engine_before`
/// if parked state flushed) whenever donors can feasibly supply `min_want` toward `target_want`.
/// Returns true if any donor ceded bytes.
pub fn cedeDonorsToFit(
    allocator: std.mem.Allocator,
    registry: *ModelRegistry,
    exclude_id: []const u8,
    txn: *LoadTransaction,
    config: *const ModelConfig,
    warmup_eager: bool,
    target_want: u64,
    min_want: u64,
    for_streamed_fit: bool,
    protect_live: ?LiveDonorProtect,
) bool {
    const is_ledger = bills_ledger.ledgerArch(config);
    const on_ledger = static_bill.onLedger(config, warmup_eager);
    var any_given = false;
    for (0..2) |_| {
        const engine_free = gpu_mem.engineFree();
        const extra_others: u64 = if (on_ledger)
            (gpu_mem.cacheBytes() -| engine_free) +| @min(txn.engine_before.held.free, engine_free)
        else
            0;
        const raw = bills_machine.RawMemoryReadings.nowFor(is_ledger);
        const cedable = registry.cedableLedgerBytes(exclude_id);
        const shortfall = raw.cedeShortfall(target_want, extra_others);
        if (shortfall == 0 or cedable == 0) break;
        if (!raw.feasibleWithCedable(min_want, cedable, for_streamed_fit)) break;
        const res = cedeDonorsForLoad(allocator, registry, exclude_id, txn, shortfall, protect_live);
        if (res.flushed) {
            if (txn.own_load) {
                mlx.engine.close();
                mlx.engine.trim();
            }
            txn.engine_before = static_bill.Before.now();
        }
        if (res.given == 0) break;
        any_given = true;
    }
    return any_given;
}

// ── Cooler lifecycle & LoadTransaction tests ──

const TestCpuStub = struct {
    config: *ModelConfig,
    tok: *Tokenizer,
    chat_config: *ChatConfig,
};

fn testStubCpuState(allocator: std.mem.Allocator, config_value: ModelConfig) !TestCpuStub {
    const config = try allocator.create(ModelConfig);
    errdefer allocator.destroy(config);
    config.* = config_value;

    const tok = try allocator.create(Tokenizer);
    errdefer allocator.destroy(tok);
    var byte_map: [256]u21 = undefined;
    for (0..256) |b| byte_map[b] = @intCast(b);
    tok.* = .{
        .vocab = std.StringHashMap(u32).init(allocator),
        .id_to_token = std.AutoHashMap(u32, []const u8).init(allocator),
        .merge_ranks = @TypeOf(tok.merge_ranks).init(allocator),
        .allocator = allocator,
        .special_tokens = std.StringHashMap(u32).init(allocator),
        .byte_to_unicode = byte_map,
        .unicode_to_byte = std.AutoHashMap(u21, u8).init(allocator),
        .bos_id = null,
        .eos_id = null,
        .parsed_json = null,
    };
    errdefer tok.deinit();

    const cc = try allocator.create(ChatConfig);
    errdefer allocator.destroy(cc);
    cc.* = .{
        .chat_template = try allocator.dupe(u8, ""),
        .bos_token = null,
        .eos_token = null,
        .add_bos_token = false,
        .allocator = allocator,
    };

    return .{ .config = config, .tok = tok, .chat_config = cc };
}

test "cooler abortFailedLoad preserves resident manifest before await and clears settled state after await" {
    const manifest = @import("../pipeline_manifest.zig");
    const registry = mlx.engine.pipeline_registry;
    const io = std.Io.Threaded.global_single_threaded.io();

    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();

    const prev_hook = cooler_pipelines.root_hook;
    cooler_pipelines.root_hook = tmp.dir;
    defer cooler_pipelines.root_hook = prev_hook;
    defer cooler_pipelines.modelUnloaded();
    registry.resetForTest();
    defer registry.resetForTest();

    const key: manifest.Key = .{ .scope = @splat('c'), .build = @splat('1') };
    try manifest.write(testing.allocator, io, tmp.dir, key, &.{});

    // Simulate an already-resident Cooler model A with a settled and stored pipeline manifest.
    var plan_a = cooler_pipelines.begin(testing.allocator, io, tmp.dir, "", key, 0);
    _ = plan_a.settle();
    plan_a.store();
    plan_a.deinit();
    try testing.expect(cooler_pipelines.writtenKey() != null);
    try testing.expect(cooler_pipelines.settledScope() != null);

    // Second Cooler load fails BEFORE pipelines.await() (manifest_settled = false):
    // abortFailedLoad must NOT clobber resident model A's writtenKey/settledScope.
    const cfg: ModelConfig = .{ .model_type = "hy_v4_flash" };
    var early_plan = cooler_pipelines.begin(testing.allocator, io, tmp.dir, "", key, 0);
    early_plan.deinit();
    arch_cooler.abortFailedLoad(&cfg, false);
    try testing.expect(cooler_pipelines.writtenKey() != null);
    try testing.expect(cooler_pipelines.settledScope() != null);

    // Load fails AFTER pipelines.await() (manifest_settled = true):
    // unwind order matches doLoadOnInferenceThread: plan.deinit() then abortFailedLoad(&cfg, true).
    var plan_b = cooler_pipelines.begin(testing.allocator, io, tmp.dir, "", key, 0);
    _ = plan_b.settle();
    plan_b.store();
    plan_b.deinit();
    arch_cooler.abortFailedLoad(&cfg, true);

    try testing.expect(cooler_pipelines.writtenKey() == null);
    try testing.expect(cooler_pipelines.settledScope() == null);

    // Verify pipeline_registry.settled was cleared: a marker recorded now is treated as an early marker
    // and survives the next load's settleMarkers(true).
    registry.recordMarker("vision tower", "post_failed_load_marker");
    registry.settleMarkers(true);
    const survived = for (registry.recipes()) |r| {
        if (r.kind == .marker and std.mem.eql(u8, r.key, "post_failed_load_marker")) break true;
    } else false;
    try testing.expect(survived);
}

test "LoadTransaction: deterministic rollback order, manifest preservation before settle, and commit disarmament" {
    const manifest = @import("../pipeline_manifest.zig");
    const registry = mlx.engine.pipeline_registry;
    const io = std.Io.Threaded.global_single_threaded.io();
    const a = testing.allocator;

    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const prev_hook = cooler_pipelines.root_hook;
    cooler_pipelines.root_hook = tmp.dir;
    defer cooler_pipelines.root_hook = prev_hook;
    defer cooler_pipelines.modelUnloaded();
    registry.resetForTest();
    defer registry.resetForTest();

    const key_a: manifest.Key = .{ .scope = @splat('a'), .build = @splat('1') };
    try manifest.write(a, io, tmp.dir, key_a, &.{});

    {
        var plan_a = cooler_pipelines.begin(a, io, tmp.dir, "", key_a, 0);
        defer plan_a.deinit();
        _ = plan_a.settle();
        plan_a.store();
    }
    try testing.expectEqual(key_a, cooler_pipelines.writtenKey().?);
    try testing.expect(cooler_pipelines.settledScope() != null);

    // 1a0. Early CPU-side refusal BEFORE armCoolerAbort
    {
        var cfg: ModelConfig = .{ .model_type = "hy_v4_flash" };
        defer cfg.deinit(a);
        var trace: LoadTransaction.RollbackTrace = .{};
        var txn = LoadTransaction.init(a, &cfg, true);
        txn.rollback_trace = &trace;
        cfg.expert_source_dir = try a.dupe(u8, "/tmp/test-early-src");
        txn.expert_source_assigned = true;
        txn.drafter_path_owned = try a.dupe(u8, "/tmp/test-early-drafter");

        txn.rollback();

        try testing.expectEqualSlices(LoadTransaction.RollbackStep, &.{
            .expert_source_dir,
            .drafter_path,
            .static_bill,
        }, trace.slice());
        try testing.expect(cfg.expert_source_dir == null);
        try testing.expectEqual(@as(usize, 0), txn.drafter_path_owned.len);
        try testing.expectEqual(key_a, cooler_pipelines.writtenKey().?);
        try testing.expect(cooler_pipelines.settledScope() != null);
    }

    // 1a. Failed Cooler load AFTER armCoolerAbort and BEFORE settlePipelines
    {
        var cfg: ModelConfig = .{ .model_type = "hy_v4_flash" };
        defer cfg.deinit(a);
        var trace: LoadTransaction.RollbackTrace = .{};
        var txn = LoadTransaction.init(a, &cfg, true);
        txn.rollback_trace = &trace;
        txn.armCoolerAbort();
        txn.pipelines = cooler_pipelines.begin(a, io, tmp.dir, "", .{ .scope = @splat('b'), .build = @splat('2') }, 0);
        cfg.expert_source_dir = try a.dupe(u8, "/tmp/test-src");
        txn.expert_source_assigned = true;
        txn.drafter_path_owned = try a.dupe(u8, "/tmp/test-drafter");

        try testing.expect(!txn.cooler_manifest_settled);
        txn.rollback();

        try testing.expectEqualSlices(LoadTransaction.RollbackStep, &.{
            .pipelines,
            .cooler_abort,
            .expert_source_dir,
            .drafter_path,
            .static_bill,
        }, trace.slice());
        try testing.expect(txn.pipelines == null);
        try testing.expect(cfg.expert_source_dir == null);
        try testing.expectEqual(@as(usize, 0), txn.drafter_path_owned.len);
        try testing.expect(cooler_pipelines.writtenKey() != null);
        try testing.expectEqual(key_a, cooler_pipelines.writtenKey().?);
        try testing.expect(cooler_pipelines.settledScope() != null);

        // Idempotent second rollback does nothing.
        const len_after = trace.len;
        txn.rollback();
        try testing.expectEqual(len_after, trace.len);
    }

    // 1b. Failed non-Cooler load with lowered MLX pool cap
    {
        var cfg: ModelConfig = .{ .model_type = "qwen4_exp" };
        defer cfg.deinit(a);
        var trace: LoadTransaction.RollbackTrace = .{};
        var txn = LoadTransaction.init(a, &cfg, false);
        txn.rollback_trace = &trace;
        txn.pool_capped = true;
        cfg.expert_source_dir = try a.dupe(u8, "/tmp/test-mlx-src");
        txn.expert_source_assigned = true;
        txn.drafter_path_owned = try a.dupe(u8, "/tmp/test-mlx-drafter");

        txn.rollback();

        try testing.expectEqualSlices(LoadTransaction.RollbackStep, &.{
            .pool_cap,
            .expert_source_dir,
            .drafter_path,
            .static_bill,
        }, trace.slice());
        try testing.expect(!txn.pool_capped);
        try testing.expect(cfg.expert_source_dir == null);
        try testing.expectEqual(@as(usize, 0), txn.drafter_path_owned.len);
        try testing.expect(cooler_pipelines.writtenKey() != null);
        try testing.expectEqual(key_a, cooler_pipelines.writtenKey().?);
    }

    // 2. Failed load AFTER settlePipelines
    {
        var cfg: ModelConfig = .{ .model_type = "hy_v4_flash" };
        defer cfg.deinit(a);
        var txn = LoadTransaction.init(a, &cfg, true);
        txn.pipelines = cooler_pipelines.begin(a, io, tmp.dir, "", .{ .scope = @splat('c'), .build = @splat('3') }, 0);
        txn.settlePipelines();
        try testing.expect(txn.cooler_manifest_settled);
        txn.rollback();

        try testing.expect(txn.pipelines == null);
        try testing.expect(cooler_pipelines.writtenKey() == null);
        try testing.expect(cooler_pipelines.settledScope() == null);
    }

    // 3. Commit transfers ownership onto LoadedModel, closes transient pipelines, and disarms rollback.
    {
        var reg = try ModelRegistry.init(a, io, null, 3, 0, null);
        defer reg.deinit();
        const entry = try reg.registerStub("txn-test", "/tmp/txn-test", 1);
        const cpu = try testStubCpuState(a, .{ .model_type = "hy_v4_flash" });
        const key_c: manifest.Key = .{ .scope = @splat('d'), .build = @splat('4') };

        var trace: LoadTransaction.RollbackTrace = .{};
        var txn = LoadTransaction.init(a, cpu.config, true);
        txn.rollback_trace = &trace;
        txn.pipelines = cooler_pipelines.begin(a, io, tmp.dir, "", key_c, 0);
        txn.settlePipelines();
        txn.pipelines.?.store();
        cpu.config.expert_source_dir = try a.dupe(u8, "/tmp/committed-src");
        txn.expert_source_assigned = true;
        txn.drafter_path_owned = try a.dupe(u8, "/tmp/committed-drafter");
        txn.pool_capped = true;

        txn.commit(.{
            .entry = entry,
            .tok = cpu.tok,
            .chat_config = cpu.chat_config,
            .drafter_block_size = 8,
            .mtp_enabled = false,
            .mtp_depth = 0,
            .mtp_cost_surface = .generic,
        });

        try testing.expect(txn.committed);
        try testing.expect(!txn.own_load);
        try testing.expect(!txn.cooler_load_entered);
        try testing.expect(!txn.cooler_manifest_settled);
        try testing.expect(txn.pipelines == null);
        try testing.expect(cooler_pipelines.activeManifestKey() == null);
        try testing.expectEqual(key_c, cooler_pipelines.writtenKey().?);
        try testing.expectEqualStrings("/tmp/committed-drafter", entry.drafter_path);
        try testing.expectEqualStrings("/tmp/committed-src", entry.config.?.expert_source_dir.?);

        txn.rollback();
        try testing.expectEqual(@as(usize, 0), trace.len);
        try testing.expectEqualStrings("/tmp/committed-drafter", entry.drafter_path);
        try testing.expectEqualStrings("/tmp/committed-src", entry.config.?.expert_source_dir.?);
        try testing.expectEqual(key_c, cooler_pipelines.writtenKey().?);
    }

    // 4. LoadProfile contract: only serving and contract_test publish expert-stream borrow pointers onto config.
    try testing.expect(settings.LoadProfile.serve.publishesEngine());
    try testing.expect(settings.LoadProfile.contract_test.publishesEngine());
    try testing.expect(!settings.LoadProfile.offline.publishesEngine());
    try testing.expect(!settings.LoadProfile.kld.publishesEngine());
}

test "LoadTransaction ceded donor rollback, commit disarmament, and symmetric load orders (D90 amendment)" {
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const base_unseen = ledger_mod.unseenBeside(null);

    const reg = try ModelRegistry.init(a, io, null, 4, 0, null);
    defer reg.deinit();

    const qwen_entry = try reg.registerStub("qwen", "/tmp/qwen", 50);
    var qwen_cfg: ModelConfig = .{};
    var qwen_ledger: ledger_mod.Ledger = .{};
    defer qwen_ledger.letGo();
    const qwen_terms: ledger_mod.RequestTerms = .{ .per_token = 1, .fixed = 1 };
    qwen_ledger.terms = qwen_terms;
    qwen_ledger.setBudget(121);
    try qwen_ledger.reserve(.weights, 50, null);
    qwen_ledger.context.store(ledger_mod.contextFor(71, qwen_terms, 4), .release);
    qwen_ledger.sealFloor(50, 4, 4, 60);
    qwen_ledger.holdWhole(50);
    qwen_cfg.static_ledger = &qwen_ledger;
    qwen_entry.config = &qwen_cfg;
    reg.mutex.lockUncancelable(io);
    reg.markReadyLocked(qwen_entry, 50);
    reg.mutex.unlock(io);
    try testing.expectEqual(base_unseen + 71, ledger_mod.unseenBeside(null));

    {
        var hy4_cfg: ModelConfig = .{};
        var trace: LoadTransaction.RollbackTrace = .{};
        var txn = LoadTransaction.init(a, &hy4_cfg, false);
        txn.rollback_trace = &trace;
        const ceded = cedeDonorsForLoad(a, reg, "hy4", &txn, 58, null);
        try testing.expectEqual(@as(u64, 58), ceded.given);
        try testing.expectEqual(@as(u64, 63), qwen_ledger.budget());
        try testing.expect(qwen_ledger.budget() >= qwen_ledger.floorBytes());
        try testing.expectEqual(base_unseen + 13, ledger_mod.unseenBeside(null));

        txn.rollback();
        try testing.expectEqualSlices(LoadTransaction.RollbackStep, &.{ .static_bill, .ceded_restore }, trace.slice());
        try testing.expectEqual(@as(u64, 121), qwen_ledger.budget());
        try testing.expectEqual(base_unseen + 71, ledger_mod.unseenBeside(null));
    }

    const hy4_entry = try reg.registerStub("hy4", "/tmp/hy4", 58);
    const hy4_cpu = try testStubCpuState(a, .{});
    {
        var trace: LoadTransaction.RollbackTrace = .{};
        var txn = LoadTransaction.init(a, hy4_cpu.config, false);
        txn.rollback_trace = &trace;
        const ceded = cedeDonorsForLoad(a, reg, "hy4", &txn, 58, null);
        try testing.expectEqual(@as(u64, 58), ceded.given);
        txn.commit(.{
            .entry = hy4_entry,
            .tok = hy4_cpu.tok,
            .chat_config = hy4_cpu.chat_config,
            .drafter_block_size = 8,
            .mtp_enabled = false,
            .mtp_depth = 0,
            .mtp_cost_surface = .generic,
        });
        txn.rollback();
        try testing.expectEqual(@as(usize, 0), trace.len);
        try testing.expectEqual(@as(u64, 63), qwen_ledger.budget());
    }

    var hy4_ledger: ledger_mod.Ledger = .{};
    defer hy4_ledger.letGo();
    hy4_ledger.terms = qwen_terms;
    hy4_ledger.setBudget(58);
    try hy4_ledger.reserve(.weights, 50, null);
    hy4_ledger.context.store(ledger_mod.contextFor(8, qwen_terms, 4), .release);
    hy4_ledger.sealFloor(50, 4, 4, 55);
    hy4_ledger.holdWhole(50);
    hy4_entry.config.?.static_ledger = &hy4_ledger;
    qwen_entry.config = null;
    qwen_ledger.letGo();
    reg.mutex.lockUncancelable(io);
    reg.markReadyLocked(hy4_entry, 50);
    reg.mutex.unlock(io);
    {
        var q2_cfg: ModelConfig = .{};
        var txn = LoadTransaction.init(a, &q2_cfg, false);
        defer txn.rollback();
        const ceded = cedeDonorsForLoad(a, reg, "qwen", &txn, 10, null);
        try testing.expectEqual(@as(u64, 3), ceded.given);
        try testing.expectEqual(@as(u64, 55), hy4_ledger.budget());
    }
    try testing.expectEqual(@as(u64, 58), hy4_ledger.budget());
    hy4_entry.config.?.static_ledger = null;
    hy4_ledger.letGo();
    try testing.expectEqual(base_unseen, ledger_mod.unseenBeside(null));
}

test "LoadTransaction: skips ceding from donors past rollback table capacity (16) without panicking and rolls back exact" {
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const base_unseen = ledger_mod.unseenBeside(null);

    const reg = try ModelRegistry.init(a, io, null, 20, 0, null);
    defer reg.deinit();

    const terms: ledger_mod.RequestTerms = .{ .per_token = 1, .fixed = 1 };
    const n_donors = 17;
    var cfgs: [n_donors]ModelConfig = undefined;
    var ledgers: [n_donors]ledger_mod.Ledger = undefined;
    var entries: [n_donors]*LoadedModel = undefined;
    var names_buf: [n_donors][16]u8 = undefined;
    var paths_buf: [n_donors][24]u8 = undefined;
    var made: usize = 0;
    defer {
        for (0..made) |i| {
            entries[i].config = null;
            ledgers[i].letGo();
        }
    }
    for (0..n_donors) |i| {
        const id = std.fmt.bufPrint(&names_buf[i], "donor-{d}", .{i}) catch unreachable;
        const path = std.fmt.bufPrint(&paths_buf[i], "/tmp/donor-{d}", .{i}) catch unreachable;
        entries[i] = try reg.registerStub(id, path, 10);
        cfgs[i] = .{};
        ledgers[i] = .{};
        ledgers[i].terms = terms;
        ledgers[i].setBudget(30);
        try ledgers[i].reserve(.weights, 10, null);
        ledgers[i].context.store(ledger_mod.contextFor(20, terms, 4), .release);
        ledgers[i].sealFloor(10, 4, 4, 20);
        ledgers[i].holdWhole(10);
        cfgs[i].static_ledger = &ledgers[i];
        entries[i].config = &cfgs[i];
        made = i + 1;
        reg.mutex.lockUncancelable(io);
        reg.markReadyLocked(entries[i], 10);
        reg.mutex.unlock(io);
    }

    var in_cfg: ModelConfig = .{};
    var txn = LoadTransaction.init(a, &in_cfg, false);
    const res1 = cedeDonorsForLoad(a, reg, "incoming", &txn, 160, null);
    try testing.expectEqual(@as(u64, 160), res1.given);
    try testing.expectEqual(@as(usize, 16), txn.ceded_len);

    const res2 = cedeDonorsForLoad(a, reg, "incoming", &txn, 10, null);
    try testing.expectEqual(@as(u64, 0), res2.given);
    try testing.expectEqual(@as(usize, 16), txn.ceded_len);

    txn.rollback();
    for (0..n_donors) |i| {
        try testing.expectEqual(@as(u64, 30), ledgers[i].budget());
    }
    for (0..n_donors) |i| {
        entries[i].config = null;
        ledgers[i].letGo();
    }
    try testing.expectEqual(base_unseen, ledger_mod.unseenBeside(null));
}

test "cedeDonorsToFit deducts active transfer_bytes exactly once" {
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const GiB: u64 = 1 << 30;
    const status = @import("../status.zig");

    const prev_wired = bills_machine.wired_limit_mb_override.*;
    const prev_ceil = bills_machine.static_ceiling_override.*;
    const prev_avail = status.available_mem_override;
    const prev_active = gpu_mem.active_bytes_override;
    const prev_cache = gpu_mem.cache_bytes_override;
    const prev_transfer = bills_machine.transfer_bytes.swap(0, .acq_rel);
    defer {
        bills_machine.wired_limit_mb_override.* = prev_wired;
        bills_machine.static_ceiling_override.* = prev_ceil;
        status.available_mem_override = prev_avail;
        gpu_mem.active_bytes_override = prev_active;
        gpu_mem.cache_bytes_override = prev_cache;
        bills_machine.transfer_bytes.store(prev_transfer, .release);
    }

    bills_machine.wired_limit_mb_override.* = 0;
    bills_machine.static_ceiling_override.* = 96 * GiB;
    status.available_mem_override = 128 * GiB;
    gpu_mem.active_bytes_override = 40 * GiB;
    gpu_mem.cache_bytes_override = 0;

    const reg = try ModelRegistry.init(a, io, null, 4, 0, null);
    defer reg.deinit();

    const donor_entry = try reg.registerStub("donor", "/tmp/donor", 40 * GiB);
    var donor_cfg: ModelConfig = .{};
    var donor_ledger: ledger_mod.Ledger = .{};
    defer {
        donor_entry.config = null;
        donor_ledger.letGo();
    }
    const terms: ledger_mod.RequestTerms = .{ .per_token = 1, .fixed = 1 };
    donor_ledger.terms = terms;
    donor_ledger.setBudget(60 * GiB);
    try donor_ledger.reserve(.weights, 40 * GiB, null);
    donor_ledger.context.store(ledger_mod.contextFor(20 * GiB, terms, 4), .release);
    donor_ledger.sealFloor(40 * GiB, 4, 4, 40 * GiB);
    donor_ledger.holdWhole(40 * GiB);
    donor_cfg.static_ledger = &donor_ledger;
    donor_entry.config = &donor_cfg;
    reg.mutex.lockUncancelable(io);
    reg.markReadyLocked(donor_entry, 40 * GiB);
    reg.mutex.unlock(io);

    // 96 GiB ceiling - 60 GiB donor - 12 GiB transfer_bytes = 24 GiB available before cede.
    // Requesting 36 GiB target must cede exactly 12 GiB (not 0 and not 24 GiB).
    bills_machine.transfer_bytes.store(12 * GiB, .release);
    var in_cfg: ModelConfig = .{};
    var txn = LoadTransaction.init(a, &in_cfg, false);
    defer txn.rollback();

    const ceded = cedeDonorsToFit(a, reg, "incoming", &txn, &in_cfg, false, 36 * GiB, 36 * GiB, false, null);
    try testing.expect(ceded);
    try testing.expectEqual(48 * GiB, donor_ledger.budget());
}
