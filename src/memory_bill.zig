//! Offline dry-load memory breakdown (`sushi memory-bill <pack>`, docs/bill_redesign.md Stage 8 / D6).
//!
//! Reads a pack's `config.json`, safetensors shard headers (`CheckpointCatalog`), and any matching
//! checksum-verified cached `.plan.bin` envelope without starting a server, waking MLX, or loading
//! weights onto the GPU. Pure Zig / MLX-free (safe for `test-host`) and architecture-agnostic:
//! every architecture-specific behavior dispatches through `src/arch/memory_bill.zig`.
const std = @import("std");
const model_mod = @import("model.zig");
const model_parse = @import("model_parse.zig");
const model_weights = @import("model_weights.zig");
const catalog_mod = @import("checkpoint_catalog.zig");
const bills_policy = @import("billing/policy.zig");
const bills_ledger = @import("billing/ledger_plan.zig");
const bills_machine = @import("billing/machine.zig");
const bills_refusal = @import("billing/refusal.zig");
const streaming_budget = @import("billing/budget.zig");
const ledger = @import("billing/ledger.zig");

/// Explicit per-evaluation billing environment threaded into pure billing evaluators
/// (replaces the old global-mutating `ScopedGlobals` pattern).
pub const BillingEnv = bills_policy.BillingEnv;
const expert_store = @import("expert_store_types.zig");
const expert_plan = @import("expert_plan_types.zig");
const expert_quant = @import("expert_quant.zig");
const expert_usage = @import("expert_usage.zig");
const arch_config = @import("arch/config.zig");
const arch_admission = @import("arch/config.zig");
const arch_flags = @import("arch/flags.zig");
const arch_media = @import("arch/media.zig");
const arch_memory_bill = @import("arch/memory_bill.zig");
const arch_kv_offload = @import("arch/kv_offload.zig");
const kv_offload_types = @import("kv_offload/types.zig");
const disk_placement = @import("disk_placement_client.zig");
const kv_quant = @import("kv_quant.zig");
const model_settings = @import("model_settings.zig");
const settings_schema = @import("settings_schema.zig");
const loop_spec = @import("loop_spec.zig");
const load_settings = @import("model_load/settings.zig");
const prefix_policy = @import("prefix_policy.zig");
const settings_resolve = @import("settings_resolve.zig");
const server_state = @import("runtime_state.zig");
const pipeline_manifest = @import("pipeline_manifest.zig");
const plan_region = @import("tensor/plan/plan_region.zig");
const pool_class = @import("tensor/pool_class.zig");
const status = @import("status.zig");
const json_text = @import("text/json_text.zig");
const flag_value = @import("flag_value.zig");
const help = @import("help.zig");
const log = @import("log.zig");
const device = @import("sushi_device");

const ModelConfig = model_mod.ModelConfig;
const CheckpointCatalog = catalog_mod.CheckpointCatalog;

const MiB: u64 = 1 << 20;
const GiB: u64 = 1 << 30;

pub const Options = struct {
    pack: []const u8 = "",
    ctx_size: u32 = 0,
    memory_budget_tenths: u32 = 0,
    weight_budget_tenths: u32 = 0,
    table_cache: flag_value.TableCacheFlags = .{},
    ssd_budget_bytes: u64 = 0,
    kv_quant_flag: ?kv_quant.KVQuantConfig = null,
    mtp_head_kv_quant: bool = false,
    vision_flag: ?bool = null,
    vision_dynamic_flag: ?bool = null,
    vision_bf16: bool = false,
    mtp_flag: ?bool = null,
    prefill_chunk_max: ?u32 = null,
    prefill_chunk_min: ?u32 = null,
    max_concurrent: u32 = 1,
    prefix_cache_disk: ?prefix_policy.DiskCacheAsk = null,
    prefix_cache_mem: ?prefix_policy.RamCacheAsk = null,
    wired_margin_bytes: ?u64 = null,
    drop_expert: u16 = 0,
    loop: loop_spec.LoopSpec = .{},
    lora: @import("lora_spec.zig").LoraSpec = .{},
    kv_offload_mode: kv_offload_types.Mode = .off,
    kv_offload_dir: ?[]const u8 = null,
    /// Optional synthetic free-bytes override for deterministic unit tests (null = probe host volume).
    kv_offload_free_bytes_override: ?u64 = null,
    arch: arch_memory_bill.Options = .{},
    plan_envelope_path: ?[]const u8 = null,
    json: bool = false,
    /// Raw `--ssm-checkpoint-stride` the offline bill prices restore points at (the serve default).
    ssm_checkpoint_stride: u32 = server_state.SSM_CHECKPOINT_STRIDE_DEFAULT,
};

pub const ParseResult = union(enum) {
    help,
    ok: Options,
    err: struct {
        code: ParseError,
        flag: []const u8 = "",
        detail: []const u8 = "",
    },
};

pub const ParseError = error{
    MissingPack,
    UnexpectedArgument,
    UnknownFlag,
    MissingValue,
    BadValue,
    ConflictingFlags,
};

/// Returns true iff `args[start..]` contains at least one positional (non-flag) argument
/// after skipping all known flags and their values. Used so `--loop <pack> --json` never
/// swallows `<pack>` as `opts.loop.dir` while `--loop <adapter> <pack>` still binds `<adapter>`.
fn hasTrailingPositional(args: []const []const u8, start: usize) bool {
    var dummy_arch: arch_memory_bill.Options = .{};
    var j: usize = start;
    while (j < args.len) : (j += 1) {
        const tok = args[j];
        if (flag_value.isHelp(tok)) return false;
        if (settings_schema.memoryBillTakesValue(tok)) {
            if (flag_value.follows(args, j)) j += 1;
        } else if (std.mem.eql(u8, tok, "--loop")) {
            if (flag_value.follows(args, j) and std.mem.eql(u8, args[j + 1], "off")) j += 1;
        } else if (arch_memory_bill.parseFlag(&dummy_arch, args, &j) != null) {
            // `parseFlag` already advanced `j` past any arch-flag value.
        } else if (tok.len > 0 and tok[0] == '-') {
            // Boolean flag or unknown flag: skip token without treating it as a positional pack.
        } else {
            return true;
        }
    }
    return false;
}

pub fn parseArgs(args: []const []const u8) ParseResult {
    var opts: Options = .{};
    var flags: settings_schema.BillFlagState = .{};

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (flag_value.isHelp(a)) return .help;
        if (settings_schema.parseMemoryBillFlag(&flags, args, &i)) |res| {
            switch (res) {
                .consumed => {},
                .err => |e| return .{ .err = .{
                    .code = switch (e.code) {
                        .missing_value => error.MissingValue,
                        .bad_value => error.BadValue,
                    },
                    .flag = e.flag,
                    .detail = e.detail,
                } },
            }
        } else if (std.mem.eql(u8, a, "--loop")) {
            flags.loop.loop_flag_given = true;
            if (flag_value.follows(args, i)) {
                const next = args[i + 1];
                // Consume `next` as `flags.loop.dir` only when it is `"off"`, when `<pack>` was already seen,
                // or when another positional `<pack>` remains after it (so `--loop <pack> --json` never
                // swallows `<pack>` as the loop adapter directory).
                if (std.mem.eql(u8, next, "off")) {
                    i += 1;
                    flags.loop.no_loop = true;
                    flags.loop.enabled = false;
                    flags.loop.dir = null;
                } else if (opts.pack.len > 0 or hasTrailingPositional(args, i + 2)) {
                    i += 1;
                    flags.loop.enabled = true;
                    flags.loop.no_loop = false;
                    flags.loop.dir = next;
                } else {
                    flags.loop.enabled = true;
                    flags.loop.no_loop = false;
                }
            } else {
                flags.loop.enabled = true;
                flags.loop.no_loop = false;
            }
        } else if (arch_memory_bill.parseFlag(&opts.arch, args, &i)) |res| {
            switch (res) {
                .consumed => {},
                .err => |e| return .{ .err = .{
                    .code = switch (e.code) {
                        .missing_value => error.MissingValue,
                        .bad_value => error.BadValue,
                    },
                    .flag = e.flag,
                    .detail = e.detail,
                } },
            }
        } else if (a.len > 0 and a[0] == '-') {
            return .{ .err = .{ .code = error.UnknownFlag, .flag = a } };
        } else {
            if (opts.pack.len > 0) return .{ .err = .{ .code = error.UnexpectedArgument, .flag = a } };
            opts.pack = a;
        }
    }

    if (opts.pack.len == 0) return .{ .err = .{ .code = error.MissingPack } };
    if (flags.weight_budget_tenths > 0 and flags.ssd_budget_bytes > 0) {
        return .{ .err = .{ .code = error.ConflictingFlags, .flag = "--weight-budget-gb / --ssd-budget-gb", .detail = streaming_budget.budget_flags_conflict_msg } };
    }
    const eff_w_tenths: u32 = if (flags.weight_budget_tenths > 0)
        flags.weight_budget_tenths
    else if (flags.ssd_budget_bytes > 0)
        streaming_budget.bytesToMemoryBudgetTenthsCeil(flags.ssd_budget_bytes)
    else
        0;
    if (flags.memory_budget_tenths > 0 and eff_w_tenths > flags.memory_budget_tenths) {
        const wflag: []const u8 = if (flags.weight_from_legacy_ssd) "--ssd-budget-gb / --memory-budget-gb" else "--weight-budget-gb / --memory-budget-gb";
        return .{ .err = .{ .code = error.ConflictingFlags, .flag = wflag, .detail = streaming_budget.weight_exceeds_memory_msg } };
    }
    if (flags.visionConflict()) |c| {
        return .{ .err = .{ .code = error.ConflictingFlags, .flag = c.flag, .detail = c.detail } };
    }
    if (flags.mtp_on and flags.mtp_off) {
        return .{ .err = .{ .code = error.ConflictingFlags, .flag = "--mtp / --no-mtp", .detail = "pass one of --mtp or --no-mtp" } };
    }
    if (flags.prefill_chunk_min != null and flags.prefill_chunk_max != null and flags.prefill_chunk_min.? > flags.prefill_chunk_max.?) {
        return .{ .err = .{ .code = error.ConflictingFlags, .flag = "--prefill-chunk-min / --prefill-chunk-max", .detail = "--prefill-chunk-min cannot exceed --prefill-chunk-max" } };
    }
    if (@import("lora_spec.zig").comboRefusal(flags.lora, flags.loop)) |why| {
        return .{ .err = .{ .code = error.ConflictingFlags, .flag = "--lora / --loop", .detail = why } };
    }
    opts.ctx_size = flags.ctx_size;
    opts.memory_budget_tenths = flags.memory_budget_tenths;
    opts.weight_budget_tenths = flags.weight_budget_tenths;
    opts.table_cache = flags.table_cache;
    opts.ssd_budget_bytes = flags.ssd_budget_bytes;
    opts.kv_quant_flag = flags.kv_quant_flag;
    opts.mtp_head_kv_quant = flags.mtp_head_kv_quant;
    opts.vision_flag = if (flags.vision_on) true else if (flags.vision_off) false else null;
    opts.vision_dynamic_flag = flags.visionDynamicFlag() catch unreachable;
    opts.vision_bf16 = flags.vision_bf16;
    opts.mtp_flag = if (flags.mtp_on) true else if (flags.mtp_off) false else null;
    opts.prefill_chunk_max = flags.prefill_chunk_max;
    opts.prefill_chunk_min = flags.prefill_chunk_min;
    opts.max_concurrent = flags.max_concurrent;
    opts.prefix_cache_disk = flags.prefix_cache_disk;
    opts.prefix_cache_mem = flags.prefix_cache_mem;
    opts.wired_margin_bytes = flags.wired_margin_bytes;
    opts.drop_expert = flags.drop_expert;
    opts.loop = flags.loop;
    opts.lora = flags.lora;
    opts.kv_offload_mode = flags.kv_offload_mode;
    opts.kv_offload_dir = flags.kv_offload_dir;
    opts.plan_envelope_path = flags.plan_envelope_path;
    opts.json = flags.json;
    return .{ .ok = opts };
}

/// Host hardware/ceiling snapshot (injected in unit tests, read MLX-free from the live Mac on CLI runs).
pub const MachineProfile = struct {
    gpu_arch_buf: [64]u8 = @splat(0),
    gpu_arch_len: usize = 0,
    total_ram_bytes: u64 = 0,
    working_set_bytes: u64 = 0,
    wired_limit_declared_bytes: ?u64 = null,
    user_wire_limit_bytes: u64 = 0,
    gpu_floor_bytes: u64 = 0,
    margin: bills_machine.BillMargin = .{
        .bytes = bills_machine.DEFAULT_BILL_MARGIN_BYTES,
        .source = .conservative_unmeasured,
    },

    pub fn gpuArch(self: *const MachineProfile) []const u8 {
        return self.gpu_arch_buf[0..self.gpu_arch_len];
    }

    pub fn fromSynthetic(
        arch: []const u8,
        total_ram_bytes: u64,
        working_set_bytes: u64,
        wired_limit_declared_bytes: ?u64,
    ) MachineProfile {
        var m: MachineProfile = .{
            .total_ram_bytes = total_ram_bytes,
            .working_set_bytes = working_set_bytes,
            .wired_limit_declared_bytes = wired_limit_declared_bytes,
            .margin = bills_machine.billMarginFor(
                device.Profile.from(arch, .{ .major = 27, .minor = 0 }, false),
                total_ram_bytes,
            ),
        };
        const n = @min(arch.len, m.gpu_arch_buf.len);
        @memcpy(m.gpu_arch_buf[0..n], arch[0..n]);
        m.gpu_arch_len = n;
        return m;
    }

    /// Reads this Mac's memory limits and GPU profile without touching MLX or waking Cooler's command queue.
    pub fn detectHost() MachineProfile {
        var m: MachineProfile = .{};
        const arch = device.archName(&m.gpu_arch_buf);
        m.gpu_arch_len = arch.len;
        m.total_ram_bytes = status.getTotalMemBytes();
        const wire = bills_machine.wireLimitsNow();
        m.wired_limit_declared_bytes = if (wire.iogpu_mb > 0) wire.iogpu_mb *| MiB else null;
        m.user_wire_limit_bytes = if (wire.global_user_bytes > 0 and wire.user_bytes > 0)
            @min(wire.global_user_bytes, wire.user_bytes)
        else
            @max(wire.global_user_bytes, wire.user_bytes);
        m.working_set_bytes = bills_machine.metalRecommendedWorkingSet();
        m.margin = bills_machine.billMarginNow();
        return m;
    }
};

pub const EngineKind = enum {
    cooler_static_bill,
    mlx,

    pub fn name(self: EngineKind) []const u8 {
        return switch (self) {
            .cooler_static_bill => "cooler_static_bill",
            .mlx => "mlx",
        };
    }

    pub fn label(self: EngineKind) []const u8 {
        return switch (self) {
            .cooler_static_bill => "Sushi Cooler (static bill)",
            .mlx => "MLX",
        };
    }
};

pub const ArenaSource = enum {
    cached_plan_envelope,
    analytical_preload_bound,
    mlx_transient_reserve,

    pub fn name(self: ArenaSource) []const u8 {
        return switch (self) {
            .cached_plan_envelope => "cached_plan_envelope",
            .analytical_preload_bound => "analytical_preload_bound",
            .mlx_transient_reserve => "mlx_transient_reserve",
        };
    }

    pub fn label(self: ArenaSource) []const u8 {
        return switch (self) {
            .cached_plan_envelope => "cached .plan.bin (D97 measured)",
            .analytical_preload_bound => "analytical pre-load bound",
            .mlx_transient_reserve => "MLX prefill transient reserve",
        };
    }
};

pub const Report = struct {
    pack_path: []u8,
    model_type: []u8,
    gpu_arch: []u8,
    budget_source: []u8,
    kv_quant_name: []u8,
    refusal_reason: ?[]u8 = null,

    engine: EngineKind = .mlx,
    kv_bits: u64 = 16,
    vision_on: bool = false,
    vision_dynamic: bool = false,
    vision_attach_bytes: u64 = 0,
    mtp_on: bool = false,
    max_concurrent: u32 = 1,

    shard_count: usize = 0,
    tensor_count: usize = 0,
    pack_disk_bytes: u64 = 0,

    total_ram_bytes: u64 = 0,
    working_set_bytes: u64 = 0,
    wired_limit_declared_bytes: ?u64 = null,
    wired_margin_bytes: u64 = 0,
    planning_ceiling_bytes: u64 = 0,
    effective_budget_bytes: u64 = 0,
    weight_budget_cap_bytes: u64 = 0,
    weight_budget_cap_tenths: u32 = 0,
    weight_from_legacy_ssd: bool = false,

    resident_experts: bool = true,
    streaming_layout: ?expert_quant.Layout = null,
    weights_trunk_bytes: u64 = 0,
    weights_mtp_bytes: u64 = 0,
    weights_vision_bytes: u64 = 0,
    weights_extra_bytes: u64 = 0,
    weights_resident_total_bytes: u64 = 0,

    expert_all_bytes: u64 = 0,
    expert_cache_bytes: u64 = 0,
    expert_slots_per_layer: u16 = 0,
    expert_total_per_layer: u16 = 0,
    expert_stream_scratch_bytes: u64 = 0,
    weights_and_slots_total_bytes: u64 = 0,

    arena_source: ArenaSource = .mlx_transient_reserve,
    narrow_arena_bytes: u64 = 0,
    wide_arena_bytes: u64 = 0,
    arena_total_bytes: u64 = 0,
    vision_encode_bytes: u64 = 0,
    vision_encode_covered_by_arena: bool = false,
    host_restore_points_bytes: u64 = 0,
    host_overhead_bytes: u64 = 0,

    margin_bytes: u64 = 0,
    margin_source: bills_machine.BillMarginSource = .conservative_unmeasured,

    request_fixed_bytes: u64 = 0,
    request_points_bytes: u64 = 0,
    kv_bytes_per_token: u64 = 0,
    kv_per_request_bytes: u64 = 0,
    kv_total_bytes: u64 = 0,
    kv_offload_active: bool = false,
    kv_offload_slab_bytes: u64 = 0,
    kv_offload_ssd: kv_offload_types.SsdSpillBill = .{},
    kv_offload_dir: ?[]u8 = null,

    window_tokens: u32 = 0,
    requested_context_tokens: u32 = 0,
    max_fitting_context_tokens: u32 = 0,
    effective_context_tokens: u32 = 0,
    admitted_chunk_rows: u32 = 0,
    chunk_min_rows: u32 = 0,
    chunk_max_rows: u32 = 0,

    model_bill_bytes: u64 = 0,
    total_need_bytes: u64 = 0,
    remaining_bytes: u64 = 0,
    shortfall_bytes: u64 = 0,
    fits: bool = false,
    min_budget_tenths: ?u32 = null,

    pub fn deinit(self: *Report, allocator: std.mem.Allocator) void {
        allocator.free(self.pack_path);
        allocator.free(self.model_type);
        allocator.free(self.gpu_arch);
        allocator.free(self.budget_source);
        allocator.free(self.kv_quant_name);
        if (self.kv_offload_dir) |d| allocator.free(d);
        if (self.refusal_reason) |r| allocator.free(r);
        self.* = undefined;
    }
};

// ── Pure MLX-Free Catalog Weight Accounting ──

const pad_prefix = @import("sushi_trellis").group_layout.pad_prefix;

fn unindexedCatalogSplit(
    catalog: *const CheckpointCatalog,
    want_vision: bool,
    mtp_on: bool,
) model_weights.ResidentSplit {
    var trunk: u64 = 0;
    var mtp: u64 = 0;
    var vision_bytes: u64 = 0;
    for (catalog.tensors) |*entry| {
        if (catalog.get(entry.name) != entry) continue;
        const k = entry.name;
        if (std.mem.startsWith(u8, k, pad_prefix)) continue;
        if (std.mem.startsWith(u8, k, "language_model.mtp.") or std.mem.startsWith(u8, k, "model.mtp.") or std.mem.startsWith(u8, k, "mtp.")) {
            if (mtp_on) mtp +|= entry.nbytes;
            continue;
        }
        if (std.mem.startsWith(u8, k, "visual.") or
            std.mem.startsWith(u8, k, "vision_tower.") or
            std.mem.startsWith(u8, k, "vision.") or
            std.mem.startsWith(u8, k, "model.visual."))
        {
            if (want_vision) vision_bytes +|= entry.nbytes;
            continue;
        }
        trunk +|= entry.nbytes;
    }
    return .{ .trunk = trunk, .mtp = mtp, .vision = vision_bytes };
}

/// Computes `(trunk, mtp, vision)` resident weights purely from `catalog` (zero MLX, zero extra shard opens).
fn catalogResidentSplit(
    allocator: std.mem.Allocator,
    catalog: *const CheckpointCatalog,
    config: *const ModelConfig,
    streaming_layout: ?expert_quant.Layout,
    want_vision: bool,
    mtp_on: bool,
    vision_bf16: bool,
) !model_weights.ResidentSplit {
    const engine = true;
    if (try arch_memory_bill.catalogResidentSplit(allocator, catalog, config, streaming_layout != null, want_vision, mtp_on, engine, vision_bf16)) |split| {
        return split;
    }
    if (!catalog.has_index) {
        return unindexedCatalogSplit(catalog, want_vision, mtp_on);
    }
    const split = try model_weights.indexedResidentSplitFromCatalogWithVisionBf16(catalog, streaming_layout, mtp_on, engine, vision_bf16);
    return .{
        .trunk = split.trunk,
        .mtp = split.mtp,
        .vision = if (want_vision) split.vision else 0,
        .stq_head = split.stq_head,
    };
}

// ── Cached D97 Plan Envelope Discovery (Read-Only) ──

fn alignArenaPage(bytes: u64) u64 {
    if (bytes == 0) return 0;
    const page: u64 = @max(pool_class.page_bytes, std.heap.pageSize());
    return std.mem.alignForward(u64, bytes, page);
}

const CachedEnvelope = struct {
    loaded: pipeline_manifest.LoadedPlanEnvelope,
    alignment: u64 = plan_region.default_alignment,

    pub fn deinit(self: *CachedEnvelope, allocator: std.mem.Allocator) void {
        self.loaded.deinit(allocator);
    }

    pub fn narrowBytes(self: *const CachedEnvelope) u64 {
        const n = plan_region.withNarrowHeadroom(
            .{ .scratch = self.loaded.narrow.scratch, .host = self.loaded.narrow.host },
            self.alignment,
        );
        const lay: plan_region.Layout = .{ .g = n.scratch, .h = n.host, .replicas = 2, .alignment = self.alignment };
        return alignArenaPage(lay.arenaBytes());
    }

    pub fn encodeBytes(self: *const CachedEnvelope) u64 {
        const e = plan_region.withWideHeadroom(
            .{ .scratch = self.loaded.encode.scratch, .host = self.loaded.encode.host },
            self.alignment,
        );
        const lay: plan_region.Layout = .{ .g = e.scratch, .h = e.host, .replicas = 2, .alignment = self.alignment };
        return alignArenaPage(lay.arenaBytes());
    }

    /// Combined shared wide arena bytes for `chunk_rows` (covering narrow baseline, wide prefill at `chunk_rows`,
    /// and encode when `vision_on`). Returns null if the cached envelope has no wide entry covering `chunk_rows`.
    pub fn wideBytesForChunk(self: *const CachedEnvelope, chunk_rows: u32, vision_on: bool) ?u64 {
        var matched: ?pipeline_manifest.EnvelopeNeed = null;
        for (self.loaded.wide) |entry| {
            if (entry.rows == chunk_rows) {
                matched = entry.need;
                break;
            }
        }
        const wide_raw = matched orelse return null;
        var combined: plan_region.Need = .{ .scratch = wide_raw.scratch, .host = wide_raw.host };
        if (vision_on) {
            combined = combined.max(.{ .scratch = self.loaded.encode.scratch, .host = self.loaded.encode.host });
        }
        const n = plan_region.withNarrowHeadroom(
            .{ .scratch = self.loaded.narrow.scratch, .host = self.loaded.narrow.host },
            self.alignment,
        );
        const w = plan_region.withWideHeadroom(combined, self.alignment);
        const lay: plan_region.Layout = .{
            .g = @max(n.scratch, w.scratch),
            .h = @max(n.host, w.host),
            .replicas = 2,
            .alignment = self.alignment,
        };
        return alignArenaPage(@max(lay.arenaBytes(), 1));
    }
};

fn tryLoadCachedEnvelope(
    allocator: std.mem.Allocator,
    io: std.Io,
    config: *const ModelConfig,
    explicit_path: ?[]const u8,
    vision_on: bool,
) !?CachedEnvelope {
    const arch_name = arch_memory_bill.envelopeArchName(config) orelse {
        if (explicit_path != null) return error.EnvelopeArch;
        return null;
    };
    if (explicit_path) |path| {
        const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(4 << 20));
        defer allocator.free(bytes);
        const loaded = try pipeline_manifest.inspectPlanEnvelope(allocator, bytes, arch_name);
        return .{ .loaded = loaded };
    }
    const root_path = pipeline_manifest.configuredRoot() orelse return null;
    const scope = arch_memory_bill.scopeHexForConfig(config) orelse return null;
    var root_dir = std.Io.Dir.cwd().openDir(io, root_path, .{ .iterate = true }) catch return null;
    defer root_dir.close(io);

    var prefix_buf: [17]u8 = undefined;
    @memcpy(prefix_buf[0..16], &scope);
    prefix_buf[16] = '-';

    var best_env: ?pipeline_manifest.LoadedPlanEnvelope = null;
    var best_mtime: i128 = std.math.minInt(i128);
    var it = root_dir.iterate();
    while (it.next(io) catch null) |entry| {
        if (entry.kind != .directory) continue;
        if (!std.mem.startsWith(u8, entry.name, &prefix_buf)) continue;
        var sub = root_dir.openDir(io, entry.name, .{ .iterate = true }) catch continue;
        defer sub.close(io);
        var sit = sub.iterate();
        while (sit.next(io) catch null) |fe| {
            if (fe.kind != .file) continue;
            if (!std.mem.endsWith(u8, fe.name, pipeline_manifest.envelope_suffix)) continue;
            const st = sub.statFile(io, fe.name, .{}) catch continue;
            const mtime_ns: i128 = st.mtime.nanoseconds;
            if (mtime_ns < best_mtime) continue;
            const bytes = sub.readFileAlloc(io, fe.name, allocator, .limited(4 << 20)) catch continue;
            defer allocator.free(bytes);
            var loaded = pipeline_manifest.inspectPlanEnvelope(allocator, bytes, arch_name) catch continue;
            // Never auto-bind a `--no-vision` envelope (encode scratch == 0) onto a `--vision` dry-load.
            if (vision_on and loaded.encode.scratch == 0) {
                loaded.deinit(allocator);
                continue;
            }
            if (best_env) |*old| old.deinit(allocator);
            best_env = loaded;
            best_mtime = mtime_ns;
        }
    }
    return if (best_env) |loaded| .{ .loaded = loaded } else null;
}

// ── Core Dry-Load Bill Computation Helpers ──

fn resolveEnvFor(opts: Options, machine: MachineProfile) settings_resolve.ResolveEnv {
    return .{
        .max_concurrent_flag = opts.max_concurrent,
        .server_max_concurrent = null,
        .prefix_cache_disk_flag = opts.prefix_cache_disk,
        .server_disk_cache_gb = null,
        .prefix_cache_mem_flag = opts.prefix_cache_mem,
        .server_ram_cache_tenths = null,
        .prefill_chunk_max = opts.prefill_chunk_max,
        .prefill_chunk_min = opts.prefill_chunk_min,
        .loop_flag = opts.loop,
        .lora_flag = opts.lora,
        .total_mem_bytes = if (machine.total_ram_bytes > 0) machine.total_ram_bytes else null,
    };
}

/// Builds an explicit `BillingEnv` from dry-load options and host profile with zero global state reads/writes.
pub fn billingEnvFor(opts: Options, machine: MachineProfile, resolve_env: settings_resolve.ResolveEnv) BillingEnv {
    return .{
        .ctx_size = opts.ctx_size,
        .kv_quant_flag = opts.kv_quant_flag,
        .mtp_flag = opts.mtp_flag,
        .mtp_head_kv_quant = opts.mtp_head_kv_quant,
        .vision_bf16 = opts.vision_bf16,
        .margin_bytes = machine.margin.bytes,
        .resolve_env = resolve_env,
        .ssm_checkpoint_stride = opts.ssm_checkpoint_stride,
    };
}

fn applyBillOptions(
    config: *ModelConfig,
    opts: Options,
    bill_env: arch_memory_bill.BillEnv,
    resolve_env: settings_resolve.ResolveEnv,
) void {
    bill_env.applyToConfig(config);
    config.max_concurrent = opts.max_concurrent;
    config.drop_expert = opts.drop_expert;
    arch_flags.configureKv(config, opts.kv_quant_flag);
    settings_resolve.resolvePrefixCacheWith(config, resolve_env);
}

fn resolvePackDir(allocator: std.mem.Allocator, io: std.Io, path: []const u8) ![]u8 {
    var dir = try std.Io.Dir.cwd().openDir(io, path, .{});
    defer dir.close(io);
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const n = try dir.realPath(io, &buf);
    return allocator.dupe(u8, buf[0..n]);
}

/// Checks early refusal conditions (wired margin, arch flag / KV quant compatibility,
/// and `--ctx-size` window bounds) that still emit the full weight/machine breakdown.
fn resolveEarlyRefusal(
    allocator: std.mem.Allocator,
    config: *const ModelConfig,
    opts: Options,
    bill_env: arch_memory_bill.BillEnv,
    ceiling: bills_machine.Ceiling,
    window_tokens: u32,
) !?[]u8 {
    // 1) Wired margin refusal (e.g. `--wired-margin-gib` consumes all of `iogpu.wired_limit_mb`).
    var wired_buf: [bills_machine.WIRED_MARGIN_REFUSAL_MAX]u8 = undefined;
    if (bills_machine.wiredMarginRefusal(&wired_buf, ceiling)) |msg| {
        return try allocator.dupe(u8, msg);
    }

    // 2) Arch flag / KV quant compatibility checks.
    if (arch_flags.archFlagRefusal(config, bill_env.flag_use)) |why| {
        return try allocator.dupe(u8, why);
    }
    if (opts.kv_quant_flag) |kv_req| {
        if (arch_flags.kvQuantRequestRefusal(config, kv_req)) |why| {
            return try allocator.dupe(u8, why);
        }
    }

    // 3) Requested `--ctx-size` above model window.
    if (opts.ctx_size > 0) {
        if (window_tokens > 0 and opts.ctx_size > window_tokens) {
            return try std.fmt.allocPrint(
                allocator,
                "--ctx-size {d} exceeds the model's {d}-token window; lower --ctx-size to {d} or less",
                .{ opts.ctx_size, window_tokens, window_tokens },
            );
        }
    }
    return null;
}

fn handleStreamedMtpFallback(
    allocator: std.mem.Allocator,
    report: *Report,
    config: *ModelConfig,
    billing_env: *BillingEnv,
    mtp_choice: model_settings.MtpChoice,
    early_refusal: *?[]u8,
) !void {
    switch (expert_plan.mtpUnderStreaming(mtp_choice.on, false, mtp_choice.source == .default, false)) {
        .refuse => {
            if (early_refusal.* == null) {
                early_refusal.* = try std.fmt.allocPrint(allocator, "{s}; MTP is on (--mtp), pass --no-mtp", .{expert_plan.MTP_UNSUPPORTED});
            }
        },
        .drop_default, .drop_settings, .off => {
            report.mtp_on = false;
            billing_env.mtp_flag = false;
            config.stream_mtp_head = false;
            arch_memory_bill.disableDrafter(config);
        },
        .keep => {},
    }
}

/// Legacy weights-only `--ssd-budget-gb` streaming planner; returns true when budget is too small.
fn planSsdBudgetStreaming(
    allocator: std.mem.Allocator,
    report: *Report,
    config: *ModelConfig,
    billing_env: *BillingEnv,
    pack: *const streaming_budget.StreamingPack,
    pack_res: ?*const streaming_budget.StreamingPack,
    raw_split: model_weights.ResidentSplit,
    opts: Options,
    mtp_on: bool,
    streamed_mtp_supported: bool,
    needs_resident_mtp_probe: bool,
    vision_on: bool,
    mtp_choice: model_settings.MtpChoice,
    early_refusal: *?[]u8,
) !bool {
    const weight_cap_bytes = if (opts.weight_budget_tenths > 0)
        streaming_budget.memoryBudgetTenthsToBytes(opts.weight_budget_tenths)
    else
        opts.ssd_budget_bytes;
    var chosen_plan: ?streaming_budget.StreamingPlan = null;
    var kept_resident_mtp = false;
    if (pack_res) |pr| {
        if (streaming_budget.planFromPack(pr, weight_cap_bytes, vision_on)) |p_res| {
            if (p_res.cache.resident) {
                chosen_plan = p_res;
                kept_resident_mtp = true;
            }
        } else |_| {}
    }
    if (chosen_plan == null) {
        chosen_plan = streaming_budget.planFromPack(pack, weight_cap_bytes, vision_on) catch |err| {
            if (early_refusal.* == null) {
                const flag_name: []const u8 = if (opts.weight_budget_tenths > 0) "--weight-budget-gb" else "--ssd-budget-gb";
                var wbuf: [16]u8 = undefined;
                const w_str = if (opts.weight_budget_tenths > 0)
                    bills_refusal.formatTenthsGb(&wbuf, opts.weight_budget_tenths)
                else
                    std.fmt.bufPrint(&wbuf, "{d}", .{weight_cap_bytes >> 30}) catch "?";
                early_refusal.* = try std.fmt.allocPrint(allocator, "{s} {s} GiB is too small ({s})", .{ flag_name, w_str, @errorName(err) });
            }
            return true;
        };
    }
    const p = chosen_plan.?;
    if (kept_resident_mtp) config.stream_mtp_head = true;
    streaming_budget.applyStreamingPlan(config, p, weight_cap_bytes);
    if (mtp_on and !streamed_mtp_supported and !kept_resident_mtp and (!p.cache.resident or needs_resident_mtp_probe)) {
        try handleStreamedMtpFallback(allocator, report, config, billing_env, mtp_choice, early_refusal);
    }
    report.resident_experts = p.cache.resident;
    report.weights_trunk_bytes = raw_split.trunk;
    report.weights_extra_bytes = p.split.trunk -| raw_split.trunk;
    report.weights_mtp_bytes = p.split.mtp;
    report.weights_vision_bytes = p.split.vision;
    report.weights_resident_total_bytes = p.split.trunk +| p.split.mtp +| p.split.vision;
    report.expert_slots_per_layer = p.cache.slots_per_layer;
    if (p.resolved.ledger) |led| {
        report.expert_cache_bytes = led.cache_bytes;
        report.expert_stream_scratch_bytes = led.workspace_bytes +| led.selected_bytes +| led.bounce_bytes +| led.pool_bytes +| led.kept_bytes;
    } else {
        const selected_bytes = @as(u64, @min(config.num_experts_per_tok, config.keptExperts())) *| pack.per_expert;
        report.expert_cache_bytes = p.cache.cache_bytes;
        report.expert_stream_scratch_bytes = if (p.cache.resident)
            pack.streamed.expert_shape.pool_bytes
        else
            p.cache.workspace_bytes +| selected_bytes +| p.cache.bounce_bytes +| pack.streamed.expert_shape.pool_bytes +| pack.streamed.expert_shape.kept_bytes;
    }
    return false;
}

/// Unified total-memory budget solver (`--memory-budget-gb` and ceiling); returns true when budget is too small.
fn planMemoryBudgetStreaming(
    allocator: std.mem.Allocator,
    report: *Report,
    config: *ModelConfig,
    billing_env: *BillingEnv,
    pack: *const streaming_budget.StreamingPack,
    pack_res: ?*const streaming_budget.StreamingPack,
    raw_split: model_weights.ResidentSplit,
    bill_env: arch_memory_bill.BillEnv,
    effective_budget: u64,
    mtp_on: bool,
    streamed_mtp_supported: bool,
    needs_resident_mtp_probe: bool,
    vision_on: bool,
    mtp_choice: model_settings.MtpChoice,
    early_refusal: *?[]u8,
) !bool {
    const solve_budget = effective_budget;
    const constraints: streaming_budget.SolveConstraints = .{
        .max_weights_bytes = if (report.weight_budget_cap_bytes > 0) report.weight_budget_cap_bytes else null,
        .machine_room_bytes = if (report.planning_ceiling_bytes > 0) report.planning_ceiling_bytes else null,
        .env = billing_env.*,
    };
    var chosen_eval: ?streaming_budget.TotalMemoryEval = null;
    var kept_resident_mtp = false;
    if (pack_res) |pr| {
        const solved_res = try streaming_budget.solveMemoryBudgetForPackWith(pr, solve_budget, vision_on, 0, mtp_on, constraints);
        switch (solved_res) {
            .fits => |ev_res| if (ev_res.breakdown.resident) {
                chosen_eval = ev_res;
                kept_resident_mtp = true;
            },
            .too_small => {},
        }
    }
    const solved: streaming_budget.TotalMemorySolve = if (chosen_eval) |ev|
        .{ .fits = ev }
    else
        try streaming_budget.solveMemoryBudgetForPackWith(pack, solve_budget, vision_on, 0, mtp_on and streamed_mtp_supported, constraints);
    switch (solved) {
        .fits => |ev| {
            config.* = ev.config;
            // Re-apply pure dry-load arch overrides after config copy from `solveMemoryBudgetForPack`.
            bill_env.reapplyAfterSolve(config);
            if (mtp_on and !streamed_mtp_supported and !kept_resident_mtp and (!ev.breakdown.resident or needs_resident_mtp_probe)) {
                try handleStreamedMtpFallback(allocator, report, config, billing_env, mtp_choice, early_refusal);
            }
            report.resident_experts = ev.breakdown.resident;
            report.weights_trunk_bytes = raw_split.trunk;
            report.weights_extra_bytes = ev.plan.split.trunk -| raw_split.trunk;
            report.weights_mtp_bytes = ev.plan.split.mtp;
            report.weights_vision_bytes = ev.plan.split.vision;
            report.weights_resident_total_bytes = ev.breakdown.resident_bytes;
            report.expert_slots_per_layer = ev.plan.cache.slots_per_layer;
            report.expert_cache_bytes = ev.breakdown.cache_bytes;
            report.expert_stream_scratch_bytes = ev.breakdown.scratch_bytes;
            return false;
        },
        .too_small => |ts| {
            report.min_budget_tenths = if (ts.below_weight_budget) ts.min_weight_tenths else ts.min_tenths;
            report.resident_experts = ts.floor.resident;
            report.weights_trunk_bytes = raw_split.trunk;
            report.weights_extra_bytes = pack.split.trunk -| raw_split.trunk;
            report.weights_mtp_bytes = pack.split.mtp;
            report.weights_vision_bytes = if (vision_on and !config.vision_dynamic) pack.split.vision else 0;
            report.weights_resident_total_bytes = ts.floor.resident_bytes;
            report.expert_slots_per_layer = ts.floor.slots_per_layer;
            report.expert_cache_bytes = ts.floor.cache_bytes;
            report.expert_stream_scratch_bytes = ts.floor.scratch_bytes;
            if (mtp_on and !streamed_mtp_supported and mtp_choice.source == .default) {
                report.mtp_on = false;
                billing_env.mtp_flag = false;
            }
            if (early_refusal.* == null) {
                var min_buf: [16]u8 = undefined;
                if (ts.below_weight_budget) {
                    var tbuf: [640]u8 = undefined;
                    const text = bills_refusal.weightBudgetBelowText(&tbuf, report.weight_budget_cap_tenths, ts.min_weight_tenths, .flag);
                    early_refusal.* = try allocator.dupe(u8, text);
                } else {
                    const min_str = bills_refusal.formatTenthsGb(&min_buf, ts.min_tenths);
                    if (ts.below_vision) {
                        early_refusal.* = try std.fmt.allocPrint(
                            allocator,
                            "budget ({d} MiB) is too small with vision enabled; need at least {s} GiB (or pass --no-vision)",
                            .{ solve_budget / MiB, min_str },
                        );
                    } else {
                        early_refusal.* = try std.fmt.allocPrint(
                            allocator,
                            "budget ({d} MiB) is too small for this pack; minimum is {s} GiB",
                            .{ solve_budget / MiB, min_str },
                        );
                    }
                }
            }
            return true;
        },
    }
}

/// Plans resident vs. streamed weights and routed expert caches; returns true when budget is too small.
fn planWeightsAndExperts(
    allocator: std.mem.Allocator,
    report: *Report,
    config: *ModelConfig,
    billing_env: *BillingEnv,
    catalog: *const CheckpointCatalog,
    streaming_layout: ?expert_quant.Layout,
    opts: Options,
    bill_env: arch_memory_bill.BillEnv,
    effective_budget: u64,
    wants_stream_plan: bool,
    vision_on: bool,
    mtp_on: bool,
    streamed_mtp_supported: bool,
    mtp_choice: model_settings.MtpChoice,
    early_refusal: *?[]u8,
) !bool {
    const extra_resident = arch_admission.residentExtra(config);
    report.weights_extra_bytes = extra_resident;

    var budget_too_small_refusal = false;
    if (wants_stream_plan) {
        const lay = streaming_layout.?;
        var geometry = config.expertGeometry();
        if (opts.drop_expert != 0 and !arch_admission.expertStream(config).drop_expert) {
            if (early_refusal.* == null) {
                early_refusal.* = try allocator.dupe(u8, "--drop-expert is not supported on this architecture");
            }
        }
        var drop_set: ?expert_usage.Drop = if (opts.drop_expert != 0 and arch_admission.expertStream(config).drop_expert)
            expert_store.loadDropFromCatalog(allocator, catalog, geometry, lay, config.expertDropRequest()) catch |err| blk: {
                if (early_refusal.* == null) early_refusal.* = try allocator.dupe(u8, expert_usage.describe(err));
                break :blk null;
            }
        else
            null;
        defer if (drop_set) |*d| d.deinit();
        if (opts.drop_expert != 0 and drop_set == null) {
            if (!report.mtp_on) arch_memory_bill.disableDrafter(config);
            return false;
        }
        if (drop_set) |*d| geometry.drop = d;

        const raw_split = try catalogResidentSplit(allocator, catalog, config, lay, true, mtp_on, opts.vision_bf16);
        const expert_bill = try expert_plan.expertBillFromCatalog(allocator, catalog, geometry, lay);

        const geom: streaming_budget.StreamingGeometry = .{
            .layout = lay,
            .raw_split = raw_split,
            .bill = expert_bill,
        };
        const pack = streaming_budget.packFromGeometry(&geom, config, 0);
        // When the pack ships an MTP head that stays resident on resident loads but cannot stream beside routed
        // experts (`!streamed_mtp_supported`), probe resident viability WITH `raw_split.mtp` first so resident loads
        // neither under-bill nor falsely pick resident when `resident + mtp` exceeds budget.
        const needs_resident_mtp_probe = mtp_on and !streamed_mtp_supported and raw_split.mtp > 0;
        const pack_res: ?streaming_budget.StreamingPack = if (needs_resident_mtp_probe) blk: {
            var cfg_res = config.*;
            cfg_res.stream_mtp_head = true;
            break :blk streaming_budget.packFromGeometry(&geom, &cfg_res, 0);
        } else null;
        const pack_res_ptr: ?*const streaming_budget.StreamingPack = if (pack_res != null) &pack_res.? else null;

        report.expert_all_bytes = raw_split.expertCharge(vision_on, expert_bill.shape.all_bytes);
        report.expert_total_per_layer = @intCast(config.keptExperts());
        report.weights_trunk_bytes = raw_split.trunk;
        report.weights_extra_bytes = pack.split.trunk -| raw_split.trunk;
        report.weights_mtp_bytes = if (mtp_on) raw_split.mtp else 0;
        report.weights_vision_bytes = if (vision_on and !config.vision_dynamic) raw_split.vision else 0;
        report.weights_resident_total_bytes = pack.split.trunk +| report.weights_mtp_bytes +| report.weights_vision_bytes;

        if (opts.memory_budget_tenths == 0 and (opts.weight_budget_tenths > 0 or opts.ssd_budget_bytes > 0)) {
            budget_too_small_refusal = try planSsdBudgetStreaming(
                allocator,
                report,
                config,
                billing_env,
                &pack,
                pack_res_ptr,
                raw_split,
                opts,
                mtp_on,
                streamed_mtp_supported,
                needs_resident_mtp_probe,
                vision_on,
                mtp_choice,
                early_refusal,
            );
        } else {
            budget_too_small_refusal = try planMemoryBudgetStreaming(
                allocator,
                report,
                config,
                billing_env,
                &pack,
                pack_res_ptr,
                raw_split,
                bill_env,
                effective_budget,
                mtp_on,
                streamed_mtp_supported,
                needs_resident_mtp_probe,
                vision_on,
                mtp_choice,
                early_refusal,
            );
        }
    } else {
        // Non-streaming (resident dense or resident MoE when no budget flag forces streaming).
        const resident_vision = vision_on and !config.vision_dynamic;
        const split = try catalogResidentSplit(allocator, catalog, config, null, resident_vision, mtp_on, opts.vision_bf16);
        config.expert_resident = true;
        config.stream_mtp_head = mtp_on;
        arch_config.adoptPlan(config);
        report.resident_experts = true;
        report.weights_mtp_bytes = split.mtp;
        report.weights_vision_bytes = split.vision;
        if (streaming_layout) |lay| {
            // Separate routed expert banks from trunk so resident MoE output matches the streamed breakdown layout.
            const raw_split = try catalogResidentSplit(allocator, catalog, config, lay, resident_vision, mtp_on, opts.vision_bf16);
            const routed_all = raw_split.expertCharge(resident_vision, split.trunk -| raw_split.trunk);
            report.weights_trunk_bytes = if (raw_split.trunk <= split.trunk) raw_split.trunk else split.trunk;
            if (raw_split.resident_experts != null) {
                report.weights_mtp_bytes = raw_split.mtp;
                report.weights_vision_bytes = raw_split.vision;
            }
            report.weights_resident_total_bytes = report.weights_trunk_bytes +| report.weights_mtp_bytes +| report.weights_vision_bytes +| extra_resident;
            report.expert_all_bytes = routed_all;
            report.expert_cache_bytes = routed_all;
            report.expert_slots_per_layer = @intCast(config.keptExperts());
            report.expert_total_per_layer = @intCast(config.keptExperts());
        } else {
            report.weights_trunk_bytes = split.trunk;
            report.weights_resident_total_bytes = split.trunk +| split.mtp +| split.vision +| extra_resident;
        }
    }

    if (!report.mtp_on) arch_memory_bill.disableDrafter(config);
    return budget_too_small_refusal;
}

const ArenaChoice = struct {
    narrow: u64,
    wide: u64,
    cached: bool,
};

fn arenaBytesForChunk(env: ?*const CachedEnvelope, cfg: *const ModelConfig, kv_bits: u64, vision_on: bool, rows: u32, billing_env: BillingEnv) ArenaChoice {
    if (env) |e| {
        if (e.wideBytesForChunk(rows, vision_on)) |w| {
            return .{ .narrow = e.narrowBytes(), .wide = w, .cached = true };
        }
    }
    return .{ .narrow = 0, .wide = bills_policy.warmChunkPeakBytesEnv(cfg, kv_bits, rows, billing_env), .cached = false };
}

/// Static-bill Cooler admission: closed-form ledger terms + D97 cached envelope or pre-load analytical arena bound.
fn sizeLedgerAdmission(
    allocator: std.mem.Allocator,
    report: *Report,
    config: *const ModelConfig,
    billing_env: BillingEnv,
    opts: Options,
    kv_bits: u64,
    effective_budget: u64,
    chunk_bounds: settings_resolve.ChunkBounds,
    env_ptr: ?*const CachedEnvelope,
    vision_on: bool,
    budget_too_small_refusal: bool,
    early_refusal: *?[]u8,
) !void {
    const conc: u64 = @max(1, report.max_concurrent);
    const fixed_before_arena = report.weights_and_slots_total_bytes +| report.kv_offload_slab_bytes +| report.host_restore_points_bytes +| report.host_overhead_bytes +| report.margin_bytes;
    const room_before_arena = effective_budget -| fixed_before_arena;

    const narrow_terms = bills_ledger.ledgerTermsAtEnv(config, kv_bits, chunk_bounds.min, billing_env).?;
    const tail_alias = bills_ledger.tailAliasesWideArena(config);
    const mount_room: ?u64 = if (tail_alias and report.planning_ceiling_bytes > 0)
        report.planning_ceiling_bytes -| report.weights_and_slots_total_bytes -| report.kv_offload_slab_bytes
    else
        null;
    const ladder_min: u32 = settings_resolve.static_chunk_rungs[settings_resolve.static_chunk_rungs.len - 1];
    const base_chunk: u32 = @min(chunk_bounds.min, ladder_min);
    const base_arena = arenaBytesForChunk(env_ptr, config, kv_bits, vision_on, base_chunk, billing_env);
    const base_arena_total = base_arena.narrow +| base_arena.wide;
    const min_arena = if (chunk_bounds.min == base_chunk) base_arena else arenaBytesForChunk(env_ptr, config, kv_bits, vision_on, chunk_bounds.min, billing_env);
    const min_arena_raw = min_arena.narrow +| min_arena.wide;
    const min_arena_total = if (tail_alias and (mount_room == null or min_arena_raw <= mount_room.?))
        (if (min_arena.cached)
            bills_ledger.tailAliasedMeasuredArenaBytes(config, min_arena_raw, base_arena_total)
        else
            bills_ledger.tailAliasedArenaBytes(config, min_arena_raw, base_arena_total, base_arena_total))
    else
        min_arena_raw;
    const room_at_min = room_before_arena -| min_arena_total;
    const max_fits_single = ledger.contextFor(room_at_min, narrow_terms, report.window_tokens);
    const max_fits_conc = ledger.contextFor(room_at_min / conc, narrow_terms, report.window_tokens);
    report.max_fitting_context_tokens = max_fits_conc;

    const auto_window = bills_ledger.ledgerAutoWindow(config);
    const auto_conc_floor: u64 = @min(@as(u64, auto_window), bills_ledger.AUTO_CONC_FLOOR_TOKENS);
    const streamed = bills_ledger.isStreamedExperts(config);
    const pref_cap = bills_ledger.streamedPreferredChunkCapFor(config, chunk_bounds);
    const fallback_auto: u32 = @min(max_fits_single, auto_window);
    var target_ctx: u32 = if (opts.ctx_size > 0) opts.ctx_size else @min(max_fits_conc, auto_window);

    var cands_buf: [settings_resolve.static_chunk_rungs.len]u32 = undefined;
    const cands = bills_ledger.staticChunkCandidates(chunk_bounds, &cands_buf);

    var chosen_chunk: u32 = 0;
    var chosen_narrow: u64 = min_arena.narrow;
    var chosen_wide: u64 = min_arena_total -| min_arena.narrow;
    var chosen_cached: bool = min_arena.cached;
    var chosen_terms: ledger.RequestTerms = narrow_terms;

    if (!budget_too_small_refusal and early_refusal.* == null and (if (opts.ctx_size > 0) target_ctx > 0 else fallback_auto > 0)) {
        for (cands) |rows| {
            const a = arenaBytesForChunk(env_ptr, config, kv_bits, vision_on, rows, billing_env);
            const a_raw = a.narrow +| a.wide;
            const t = bills_ledger.ledgerTermsAtEnv(config, kv_bits, rows, billing_env).?;
            const req_need: u64 = if (opts.ctx_size > 0)
                conc *| t.at(target_ctx)
            else
                bills_ledger.autoChunkReqNeed(streamed, chunk_bounds, pref_cap, rows, t, conc, auto_window, auto_conc_floor, fallback_auto);
            const eff_arena = if (a_raw +| req_need <= room_before_arena)
                a_raw
            else if (tail_alias and rows <= pref_cap and (mount_room == null or a_raw <= mount_room.?))
                (if (a.cached)
                    bills_ledger.tailAliasedMeasuredArenaBytes(config, a_raw, base_arena_total)
                else
                    bills_ledger.tailAliasedArenaBytes(config, a_raw, base_arena_total, base_arena_total))
            else
                a_raw;
            const need_beside = eff_arena +| req_need;
            if (need_beside <= room_before_arena and fixed_before_arena <= effective_budget) {
                chosen_chunk = rows;
                chosen_narrow = a.narrow;
                chosen_wide = eff_arena -| a.narrow;
                chosen_cached = a.cached;
                chosen_terms = t;
                if (opts.ctx_size == 0) {
                    const room_at_chosen = room_before_arena -| eff_arena;
                    const max_fits_chosen = ledger.contextFor(room_at_chosen / conc, t, report.window_tokens);
                    report.max_fitting_context_tokens = max_fits_chosen;
                    target_ctx = @min(max_fits_chosen, auto_window);
                }
                break;
            }
        }
        // Mirror `chooseLedgerPrefillChunkDetailed`'s `conc > 1` fallback to `b.min` when no rung holds
        // `autoChunkReqNeed` (`max(t(auto_window), conc * t(auto_conc_floor))`) but 1 request fits at `b.min`.
        if (chosen_chunk == 0 and opts.ctx_size == 0 and conc > 1 and cands.len > 0 and
            fixed_before_arena <= effective_budget and min_arena_total +| narrow_terms.at(fallback_auto) <= room_before_arena)
        {
            const eff_min = if (min_arena_raw +| narrow_terms.at(fallback_auto) <= room_before_arena)
                min_arena_raw
            else
                min_arena_total;
            chosen_chunk = chunk_bounds.min;
            chosen_narrow = min_arena.narrow;
            chosen_wide = eff_min -| min_arena.narrow;
            chosen_cached = min_arena.cached;
            chosen_terms = narrow_terms;
            const room_at_chosen = room_before_arena -| eff_min;
            const max_fits_chosen = ledger.contextFor(room_at_chosen / conc, narrow_terms, report.window_tokens);
            report.max_fitting_context_tokens = max_fits_chosen;
            target_ctx = @min(max_fits_chosen, auto_window);
        }
    }

    report.arena_source = if (chosen_cached) .cached_plan_envelope else .analytical_preload_bound;
    if (chosen_cached and vision_on and env_ptr.?.encodeBytes() > 0) {
        report.vision_encode_bytes = env_ptr.?.encodeBytes();
        report.vision_encode_covered_by_arena = true;
    }
    report.narrow_arena_bytes = chosen_narrow;
    report.wide_arena_bytes = chosen_wide;
    report.arena_total_bytes = chosen_narrow +| chosen_wide;
    report.request_fixed_bytes = chosen_terms.fixed;
    report.request_points_bytes = chosen_terms.points;
    report.kv_bytes_per_token = chosen_terms.per_token;
    report.effective_context_tokens = target_ctx;
    report.kv_per_request_bytes = if (target_ctx > 0) chosen_terms.at(target_ctx) else chosen_terms.fixed +| chosen_terms.points;
    report.kv_total_bytes = conc *| report.kv_per_request_bytes;
    report.admitted_chunk_rows = chosen_chunk;
    report.model_bill_bytes = fixed_before_arena +| report.arena_total_bytes;
    report.total_need_bytes = report.model_bill_bytes +| report.kv_total_bytes;

    if (early_refusal.*) |msg| {
        report.fits = false;
        report.refusal_reason = msg;
        early_refusal.* = null;
    } else if (chosen_chunk == 0 or target_ctx == 0 or report.total_need_bytes > effective_budget) {
        report.fits = false;
        if (report.model_bill_bytes > effective_budget) {
            report.refusal_reason = try std.fmt.allocPrint(
                allocator,
                "model bill ({d} MiB) exceeds budget ({d} MiB) by {d} MiB",
                .{ report.model_bill_bytes / MiB, effective_budget / MiB, (report.model_bill_bytes -| effective_budget) / MiB },
            );
        } else if (opts.ctx_size > 0) {
            report.refusal_reason = try std.fmt.allocPrint(
                allocator,
                "--ctx-size {d} needs {d} MiB for {d} slot(s) beside model bill ({d} MiB); budget ({d} MiB) leaves {d} MiB (max fitting context: {d} tokens at chunk {d}; single-slot max: {d})",
                .{
                    opts.ctx_size,
                    bills_policy.mbUp(report.kv_total_bytes),
                    report.max_concurrent,
                    report.model_bill_bytes / MiB,
                    effective_budget / MiB,
                    room_at_min / MiB,
                    max_fits_conc,
                    chunk_bounds.min,
                    max_fits_single,
                },
            );
        } else {
            report.refusal_reason = try std.fmt.allocPrint(
                allocator,
                "not one token fits inside budget ({d} MiB) beside model bill ({d} MiB) at chunk {d}",
                .{ effective_budget / MiB, report.model_bill_bytes / MiB, chunk_bounds.min },
            );
        }
    } else {
        report.fits = true;
    }
}

/// Off-ledger / MLX admission (dense checkpoints, non-ledger MoE architectures, or Cooler opt-out flags).
fn sizeOffLedgerAdmission(
    allocator: std.mem.Allocator,
    report: *Report,
    config: *const ModelConfig,
    billing_env: BillingEnv,
    opts: Options,
    kv_bits: u64,
    effective_budget: u64,
    chunk_bounds: settings_resolve.ChunkBounds,
    early_refusal: *?[]u8,
) !void {
    const conc: u64 = @max(1, report.max_concurrent);
    report.arena_source = .mlx_transient_reserve;
    const per_tok = bills_policy.sessionBytesPerTokenEnv(config, kv_bits, billing_env);
    const fixed_req = bills_policy.slotRingBytes(config, kv_bits);
    report.kv_bytes_per_token = per_tok;
    report.request_fixed_bytes = fixed_req;
    report.request_points_bytes = 0;

    const base_weights = report.weights_and_slots_total_bytes +| report.kv_offload_slab_bytes;
    const sizer_chunk: u32 = bills_ledger.billedPrefillChunkEnv(
        config,
        kv_bits,
        effective_budget,
        base_weights,
        bills_ledger.sizerCtxKvBytesEnv(config, kv_bits, billing_env),
        0,
        0,
        billing_env,
    );
    const pick = bills_ledger.loadChunkWithin(chunk_bounds, sizer_chunk);
    var chosen_chunk: u32 = switch (pick) {
        .chunk => |c| c,
        .refused => 0,
    };
    const eval_chunk: u32 = if (chosen_chunk > 0) chosen_chunk else chunk_bounds.min;
    const transient = bills_policy.prefillTransientReserveEnv(config, kv_bits, eval_chunk, billing_env);
    report.wide_arena_bytes = transient;
    report.arena_total_bytes = transient;
    report.model_bill_bytes = base_weights +| transient;

    const max_fits_raw = bills_ledger.memoryContextAtChunkEnv(config, kv_bits, effective_budget, base_weights, eval_chunk, billing_env);
    const room_for_kv = effective_budget -| report.model_bill_bytes;
    const max_fits_exact: u32 = if (per_tok == 0)
        report.window_tokens
    else blk: {
        const per_slot_room = room_for_kv / conc;
        const toks_u64 = (per_slot_room -| fixed_req) / per_tok;
        const clamped: u32 = @intCast(@min(toks_u64, std.math.maxInt(u32)));
        break :blk if (report.window_tokens > 0) @min(clamped, report.window_tokens) else clamped;
    };
    const max_fits = @min(max_fits_raw, max_fits_exact);
    report.max_fitting_context_tokens = max_fits;

    const target_ctx: u32 = if (opts.ctx_size > 0) opts.ctx_size else max_fits;
    report.effective_context_tokens = target_ctx;
    report.kv_per_request_bytes = fixed_req +| per_tok *| target_ctx;
    report.kv_total_bytes = conc *| report.kv_per_request_bytes;
    report.total_need_bytes = report.model_bill_bytes +| report.kv_total_bytes;

    if (early_refusal.*) |msg| {
        report.fits = false;
        report.admitted_chunk_rows = 0;
        report.refusal_reason = msg;
        early_refusal.* = null;
    } else if (pick == .refused) {
        report.fits = false;
        report.admitted_chunk_rows = 0;
        report.refusal_reason = try std.fmt.allocPrint(
            allocator,
            "prefill chunk minimum {d} rows does not fit budget ({d} MiB); widest fitting chunk is {d} rows",
            .{ pick.refused.min, effective_budget / MiB, pick.refused.fits },
        );
    } else if (report.total_need_bytes > effective_budget or (opts.ctx_size > 0 and opts.ctx_size > max_fits) or target_ctx == 0) {
        report.fits = false;
        chosen_chunk = if (report.model_bill_bytes <= effective_budget and target_ctx > 0) chosen_chunk else 0;
        report.admitted_chunk_rows = chosen_chunk;
        if (report.model_bill_bytes > effective_budget) {
            report.refusal_reason = try std.fmt.allocPrint(
                allocator,
                "model bill ({d} MiB) exceeds budget ({d} MiB) by {d} MiB",
                .{ report.model_bill_bytes / MiB, effective_budget / MiB, (report.model_bill_bytes -| effective_budget) / MiB },
            );
        } else if (opts.ctx_size > 0) {
            report.refusal_reason = try std.fmt.allocPrint(
                allocator,
                "--ctx-size {d} needs {d} MiB for {d} slot(s) beside model bill ({d} MiB); budget ({d} MiB) holds at most {d} tokens",
                .{ opts.ctx_size, bills_policy.mbUp(report.kv_total_bytes), report.max_concurrent, report.model_bill_bytes / MiB, effective_budget / MiB, max_fits },
            );
        } else {
            report.refusal_reason = try std.fmt.allocPrint(
                allocator,
                "not one token fits inside budget ({d} MiB) beside model bill ({d} MiB) at chunk {d}",
                .{ effective_budget / MiB, report.model_bill_bytes / MiB, eval_chunk },
            );
        }
    } else {
        report.fits = true;
        report.admitted_chunk_rows = chosen_chunk;
        if (!chunk_bounds.max_given and chosen_chunk > report.chunk_max_rows) {
            report.chunk_max_rows = chosen_chunk;
        }
    }
}

// ── Core Dry-Load Bill Computation ──

/// Computes the complete dry-load memory bill for `pack_dir` under `opts` and `machine`.
/// Never opens Metal command queues, allocates GPU weight buffers, calls MLX, or mutates process globals.
pub fn compute(
    allocator: std.mem.Allocator,
    io: std.Io,
    pack_dir: []const u8,
    opts: Options,
    machine: MachineProfile,
) !Report {
    var abs_dir_owned: ?[]u8 = try resolvePackDir(allocator, io, pack_dir);
    errdefer if (abs_dir_owned) |d| allocator.free(d);
    const abs_dir = abs_dir_owned.?;

    var config = try model_parse.parseConfig(io, allocator, abs_dir);
    defer config.deinit(allocator);
    const bill_env = arch_memory_bill.BillEnv.fromOptions(opts.arch, opts.kv_quant_flag, opts.mtp_head_kv_quant, opts.drop_expert != 0, opts.loop).withKvOffload(.{
        .mode = opts.kv_offload_mode,
        .dir = opts.kv_offload_dir,
    }).withLora(opts.lora);
    const resolve_env = resolveEnvFor(opts, machine);
    var billing_env = billingEnvFor(opts, machine, resolve_env);
    if (machine.total_ram_bytes > 0) config.host_total_mem_bytes = machine.total_ram_bytes;
    applyBillOptions(&config, opts, bill_env, resolve_env);
    load_settings.applyTableCacheSettings(&config, opts.table_cache, model_settings.overrideFor(allocator, io, abs_dir));

    // Open checkpoint headers in a single pass (zero weight I/O).
    var catalog = try CheckpointCatalog.openWithOptions(allocator, io, abs_dir, .{
        .tolerate_bad_index = true,
        .strict_file_bounds = opts.mtp_flag orelse true,
    });
    defer catalog.deinit();
    if (catalog.shards.len == 0) return error.NoWeightFiles;
    const cat_scope = catalog.enter();
    defer cat_scope.end();

    var pack_disk_bytes: u64 = 0;
    for (catalog.shards) |s| pack_disk_bytes +|= s.file_size;

    // Probe streaming layout (if the arch supports expert streaming and the pack ships routed expert banks).
    var streaming_layout: ?expert_quant.Layout = null;
    if (config.supportsExpertStreaming()) {
        const geom = config.expertGeometry();
        streaming_layout = expert_store.streamingLayoutOfCatalogRange(&catalog, config.model_type, geom.layers, geom.first_moe_layer, geom.last_moe_layer_excl) catch null;
    }
    if (streaming_layout) |lay| {
        config.expert_layout = lay;
        arch_config.adoptLayout(&config);
    }
    settings_resolve.resolveLoopWith(&config, arch_flags.supportsLoop(&config), resolve_env);
    load_settings.stampLoopAvailability(io, &config, abs_dir);

    // Resolve MTP / drafter before probing `--lora` so `--no-mtp` skips MTP LoRA billing accurately.
    const mtp_choice = model_settings.MtpChoice.resolve(opts.mtp_flag, null, model_settings.default_mtp);
    const has_mtp_tensors = arch_memory_bill.hasMtpTensors(&config, &catalog);
    const mtp_on = mtp_choice.on and has_mtp_tensors and !arch_config.fact(&config, "no_mtp_head");
    const streamed_mtp_supported = if (streaming_layout) |lay| arch_admission.streamedMtpHead(&config, lay) else false;
    config.stream_mtp_head = mtp_on and streamed_mtp_supported;
    if (!mtp_on) {
        billing_env.mtp_flag = false;
        config.overrides.mtp = false;
    }
    load_settings.stampLoraAvailabilityWith(io, &config, abs_dir, resolve_env.lora_flag, "", resolve_env.loop_flag.anyFlagGiven());

    const is_ledger = bills_ledger.ledgerArch(&config);
    const wired_margin = opts.wired_margin_bytes orelse if (is_ledger)
        server_state.STATIC_WIRED_LIMIT_MARGIN_BYTES
    else
        server_state.WIRED_LIMIT_MARGIN_BYTES;

    const ceiling = bills_machine.ceilingOffline(
        machine.wired_limit_declared_bytes,
        machine.total_ram_bytes,
        machine.working_set_bytes,
        wired_margin,
        machine.gpu_floor_bytes,
    );
    const planning_ceiling = ceiling.planning();

    const budget_choice = try streaming_budget.resolveBudgetDual(
        opts.memory_budget_tenths,
        opts.weight_budget_tenths,
        opts.ssd_budget_bytes,
        0,
        0,
        0,
        streaming_layout != null,
    );
    const given_mem_budget = streaming_budget.memoryBudgetTenthsToBytes(opts.memory_budget_tenths);
    if (opts.memory_budget_tenths > 0) config.expert_memory_budget_tenths = opts.memory_budget_tenths;
    config.expert_weight_budget_tenths = budget_choice.weight_cap_tenths;
    const effective_budget: u64 = if (given_mem_budget > 0)
        @min(planning_ceiling, given_mem_budget)
    else
        planning_ceiling;

    const budget_source_str: []const u8 = if (given_mem_budget > 0 and budget_choice.weight_cap_tenths > 0)
        (if (given_mem_budget <= planning_ceiling)
            (if (budget_choice.weight_from_legacy_ssd) "--memory-budget-gb + --ssd-budget-gb" else "--memory-budget-gb + --weight-budget-gb")
        else
            (if (budget_choice.weight_from_legacy_ssd) "--memory-budget-gb (capped by machine ceiling) + --ssd-budget-gb" else "--memory-budget-gb (capped by machine ceiling) + --weight-budget-gb"))
    else if (given_mem_budget > 0)
        (if (given_mem_budget <= planning_ceiling) "--memory-budget-gb" else "--memory-budget-gb (capped by machine ceiling)")
    else if (opts.weight_budget_tenths > 0)
        "--weight-budget-gb"
    else if (opts.ssd_budget_bytes > 0)
        "--ssd-budget-gb"
    else
        "machine planning ceiling";

    // Vision mode follows serve rules (3-state: off / resident / dynamic) with zero-I/O missing-weights degradation.
    const wants_stream_plan = streaming_layout != null and (opts.memory_budget_tenths > 0 or budget_choice.weight_cap_tenths > 0 or config.expertStreamingRequired());
    const vision_mode = load_settings.visionModeForFlags(&config, wants_stream_plan, opts.vision_flag, opts.vision_dynamic_flag);
    var vision_on = config.has_vision and vision_mode.on();
    var vision_dynamic = vision_on and vision_mode.isDynamic();
    if (vision_on and !arch_media.hasVisionWeights(&catalog, &config)) {
        vision_on = false;
        vision_dynamic = false;
    }
    if (vision_dynamic and !arch_media.supportsDynamicVision(&config)) {
        vision_dynamic = false;
    }
    var vision_attach_bytes: u64 = 0;
    if (vision_dynamic) {
        vision_attach_bytes = arch_media.visionAttachBytes(&catalog, &config, opts.vision_bf16) orelse blk: {
            const split_est = catalogResidentSplit(allocator, &catalog, &config, streaming_layout, true, false, opts.vision_bf16) catch null;
            break :blk if (split_est) |sp| sp.vision else 0;
        };
    }
    config.keeps_tower = vision_on and !vision_dynamic;
    config.vision_dynamic = vision_dynamic;
    config.vision_attach_bytes = vision_attach_bytes;
    settings_resolve.resolveConcurrencyWith(&config, resolve_env);
    const available = resolve_env.total_mem_bytes orelse status.getTotalMemBytes();
    const kv_offload_budget: u64 = if (given_mem_budget > 0) effective_budget else if (budget_choice.weight_cap_bytes > 0) budget_choice.weight_cap_bytes else effective_budget;
    if (arch_flags.archFlagRefusal(&config, bill_env.flag_use) == null) {
        bill_env.planKvOffload(&config, @intCast(bills_policy.defaultKvBitsEnv(&config, billing_env)), if (wants_stream_plan) @min(available, kv_offload_budget) / 4 else available);
    }

    const kv_cfg = bills_policy.configuredKvQuantForEnv(&config, billing_env);
    const kv_bits = bills_policy.defaultKvBitsEnv(&config, billing_env);
    const kv_name = arch_flags.kvFormat(&config) orelse if (arch_config.fact(&config, "own_kv_state")) "own" else kv_cfg.wireName();

    var model_type_owned: ?[]u8 = try allocator.dupe(u8, config.model_type);
    errdefer if (model_type_owned) |s| allocator.free(s);
    var gpu_arch_owned: ?[]u8 = try allocator.dupe(u8, if (machine.gpuArch().len > 0) machine.gpuArch() else "unknown");
    errdefer if (gpu_arch_owned) |s| allocator.free(s);
    var budget_source_owned: ?[]u8 = try allocator.dupe(u8, budget_source_str);
    errdefer if (budget_source_owned) |s| allocator.free(s);
    var kv_quant_owned: ?[]u8 = try allocator.dupe(u8, kv_name);
    errdefer if (kv_quant_owned) |s| allocator.free(s);

    var report: Report = .{
        .pack_path = abs_dir_owned.?,
        .model_type = model_type_owned.?,
        .gpu_arch = gpu_arch_owned.?,
        .budget_source = budget_source_owned.?,
        .kv_quant_name = kv_quant_owned.?,
        .engine = if (is_ledger) .cooler_static_bill else .mlx,
        .kv_bits = kv_bits,
        .vision_on = vision_on,
        .vision_dynamic = vision_dynamic,
        .vision_attach_bytes = vision_attach_bytes,
        .mtp_on = mtp_on,
        .max_concurrent = @max(1, config.max_concurrent),
        .shard_count = catalog.shards.len,
        .tensor_count = catalog.tensors.len,
        .pack_disk_bytes = pack_disk_bytes,
        .total_ram_bytes = machine.total_ram_bytes,
        .working_set_bytes = machine.working_set_bytes,
        .wired_limit_declared_bytes = machine.wired_limit_declared_bytes,
        .wired_margin_bytes = wired_margin,
        .planning_ceiling_bytes = planning_ceiling,
        .effective_budget_bytes = effective_budget,
        .weight_budget_cap_bytes = budget_choice.weight_cap_bytes,
        .weight_budget_cap_tenths = budget_choice.weight_cap_tenths,
        .weight_from_legacy_ssd = budget_choice.weight_from_legacy_ssd,
        .streaming_layout = streaming_layout,
        .margin_bytes = if (is_ledger) machine.margin.bytes else 0,
        .margin_source = machine.margin.source,
        .window_tokens = config.contextCap(),
        .requested_context_tokens = opts.ctx_size,
    };
    abs_dir_owned = null;
    model_type_owned = null;
    gpu_arch_owned = null;
    budget_source_owned = null;
    kv_quant_owned = null;
    errdefer report.deinit(allocator);

    var early_refusal: ?[]u8 = try resolveEarlyRefusal(allocator, &config, opts, bill_env, ceiling, report.window_tokens);
    errdefer if (early_refusal) |r| allocator.free(r);

    const budget_too_small_refusal = try planWeightsAndExperts(
        allocator,
        &report,
        &config,
        &billing_env,
        &catalog,
        streaming_layout,
        opts,
        bill_env,
        effective_budget,
        wants_stream_plan,
        vision_on,
        mtp_on,
        streamed_mtp_supported,
        mtp_choice,
        &early_refusal,
    );

    settings_resolve.resolveConcurrencyWith(&config, resolve_env);
    report.weights_and_slots_total_bytes = report.weights_resident_total_bytes +| report.expert_cache_bytes +| report.expert_stream_scratch_bytes;
    const reserved_slab = config.kv_offload_slab_bytes;
    const held = @max(
        load_settings.streamedHeldBytes(&config, report.weights_resident_total_bytes),
        report.weights_and_slots_total_bytes,
    );
    const kv_bits_u8: u8 = @intCast(bills_policy.defaultKvBitsEnv(&config, billing_env));
    bill_env.planKvOffload(&config, kv_bits_u8, effective_budget -| held);
    const min_slab: u64 = if (arch_kv_offload.minSlabPool(&config, kv_bits_u8)) |m| m.min_bytes else 0;
    const cap_slab = @max(reserved_slab, min_slab);
    if (config.expert_streaming and reserved_slab > 0 and bill_env.kv_offload_ram_override_bytes == 0)
        config.kv_offload_slab_bytes = @min(cap_slab, config.kv_offload_slab_bytes);
    settings_resolve.resolvePrefixCacheWith(&config, resolve_env);
    report.max_concurrent = @max(1, config.max_concurrent);
    report.kv_offload_active = config.kv_offload_active;
    report.kv_offload_slab_bytes = config.kv_offload_slab_bytes;
    report.host_restore_points_bytes = if (is_ledger) bills_policy.heldPointsBillEnv(&config, billing_env) else 0;
    report.host_overhead_bytes = if (is_ledger) bills_policy.hostOverheadBytes(&config) else 0;
    report.vision_encode_bytes = if (vision_on) arch_media.largestImageEncodeBytes(&config) else 0;

    // Resolve chunk bounds (`--prefill-chunk-min` / `--prefill-chunk-max` or arch defaults).
    var bounds_buf: [256]u8 = undefined;
    const chunk_bounds: settings_resolve.ChunkBounds = switch (bills_ledger.prefillChunkBoundsEnv(&bounds_buf, &config, billing_env)) {
        .bounds => |b| b,
        .refused => |msg| blk: {
            if (early_refusal == null) early_refusal = try allocator.dupe(u8, msg);
            break :blk .{ .min = 512, .max = 512 };
        },
    };
    report.chunk_min_rows = chunk_bounds.min;
    report.chunk_max_rows = chunk_bounds.max;

    // Optional read-only lookup of a cached D97 `.plan.bin` envelope.
    var cached_env: ?CachedEnvelope = if (is_ledger)
        try tryLoadCachedEnvelope(allocator, io, &config, opts.plan_envelope_path, vision_on)
    else if (opts.plan_envelope_path != null)
        return error.EnvelopeArch
    else
        null;
    defer if (cached_env) |*e| e.deinit(allocator);

    if (is_ledger) {
        const env_ptr: ?*const CachedEnvelope = if (cached_env != null) &cached_env.? else null;
        try sizeLedgerAdmission(
            allocator,
            &report,
            &config,
            billing_env,
            opts,
            kv_bits,
            effective_budget,
            chunk_bounds,
            env_ptr,
            vision_on,
            budget_too_small_refusal,
            &early_refusal,
        );
    } else {
        try sizeOffLedgerAdmission(
            allocator,
            &report,
            &config,
            billing_env,
            opts,
            kv_bits,
            effective_budget,
            chunk_bounds,
            &early_refusal,
        );
    }

    if (config.kv_offload_active) {
        var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
        const offload_dir = disk_placement.kvOffloadDir(opts.kv_offload_dir, &dir_buf);
        report.kv_offload_dir = try allocator.dupe(u8, offload_dir);
        const free_bytes: ?u64 = opts.kv_offload_free_bytes_override orelse (if (disk_placement.volumeSpaceNear(offload_dir)) |v| v.free else null);
        var ssd_bill = arch_kv_offload.ssdSpillBill(&config, @intCast(kv_bits), report.effective_context_tokens, report.max_concurrent, free_bytes);
        if (!ssd_bill.fits and report.fits) {
            if (opts.ctx_size == 0 and ssd_bill.max_fitting_context >= 256) {
                report.effective_context_tokens = ssd_bill.max_fitting_context;
                report.max_fitting_context_tokens = @min(report.max_fitting_context_tokens, ssd_bill.max_fitting_context);
                const conc: u64 = @max(1, report.max_concurrent);
                const capped_ctx = report.effective_context_tokens;
                if (is_ledger) {
                    if (bills_ledger.ledgerTermsAtEnv(&config, kv_bits, report.admitted_chunk_rows, billing_env)) |terms| {
                        report.kv_per_request_bytes = if (capped_ctx > 0) terms.at(capped_ctx) else terms.fixed +| terms.points;
                    } else {
                        report.kv_per_request_bytes = report.request_fixed_bytes +| report.request_points_bytes +| report.kv_bytes_per_token *| capped_ctx;
                    }
                } else {
                    report.kv_per_request_bytes = report.request_fixed_bytes +| report.kv_bytes_per_token *| capped_ctx;
                }
                report.kv_total_bytes = conc *| report.kv_per_request_bytes;
                report.total_need_bytes = report.model_bill_bytes +| report.kv_total_bytes;
                ssd_bill = arch_kv_offload.ssdSpillBill(&config, @intCast(kv_bits), report.effective_context_tokens, report.max_concurrent, free_bytes);
            } else {
                report.fits = false;
                var rbuf: [2048]u8 = undefined;
                const rtext = bills_refusal.kvOffloadDiskRefusalText(&rbuf, ssd_bill, offload_dir);
                if (report.refusal_reason == null) report.refusal_reason = try allocator.dupe(u8, rtext);
            }
        }
        report.kv_offload_ssd = ssd_bill;
    }

    report.remaining_bytes = report.effective_budget_bytes -| report.total_need_bytes;
    report.shortfall_bytes = report.total_need_bytes -| report.effective_budget_bytes;
    return report;
}

// ── Human-Readable & JSON Formatters ──

fn fmtSize(buf: *[32]u8, bytes: u64) []const u8 {
    if (bytes >= GiB) {
        const gib_f: f64 = @as(f64, @floatFromInt(bytes)) / @as(f64, @floatFromInt(GiB));
        return std.fmt.bufPrint(buf, "{d:.2} GiB", .{gib_f}) catch "?";
    }
    const mib_f: f64 = @as(f64, @floatFromInt(bytes)) / @as(f64, @floatFromInt(MiB));
    if (bytes >= MiB) return std.fmt.bufPrint(buf, "{d:.1} MiB", .{mib_f}) catch "?";
    if (bytes >= 1024) return std.fmt.bufPrint(buf, "{d} KiB", .{bytes >> 10}) catch "?";
    return std.fmt.bufPrint(buf, "{d} B", .{bytes}) catch "?";
}

pub fn writeText(r: *const Report, w: *std.Io.Writer) !void {
    var b1: [32]u8 = undefined;
    var b2: [32]u8 = undefined;
    var b3: [32]u8 = undefined;

    try w.print("sushi memory-bill (dry load — no GPU allocation)\n", .{});
    try w.print("  pack:        {s}\n", .{r.pack_path});
    try w.print("  arch:        {s}  ({s})\n", .{ r.model_type, r.engine.label() });
    try w.print("  shards:      {d} files, {d} tensors ({s} on disk)\n", .{ r.shard_count, r.tensor_count, fmtSize(&b1, r.pack_disk_bytes) });
    try w.print("  options:     kv-quant={s} ({d}-bit), vision={s}, mtp={s}, max-concurrent={d}\n", .{
        r.kv_quant_name,
        r.kv_bits,
        if (r.vision_dynamic) "dynamic" else if (r.vision_on) "on" else "off",
        if (r.mtp_on) "on" else "off",
        r.max_concurrent,
    });
    try w.print("\nMachine & Budget:\n", .{});
    try w.print("  gpu:         {s}  (RAM {s}, working set {s})\n", .{
        r.gpu_arch,
        fmtSize(&b1, r.total_ram_bytes),
        fmtSize(&b2, r.working_set_bytes),
    });
    if (r.wired_limit_declared_bytes) |wl| {
        try w.print("  wired limit: {s} declared (wired margin {s})\n", .{ fmtSize(&b1, wl), fmtSize(&b2, r.wired_margin_bytes) });
    } else {
        try w.print("  wired limit: undeclared (using Metal working set)\n", .{});
    }
    try w.print("  ceiling:     {s}  ->  effective budget: {s} ({s})\n", .{
        fmtSize(&b1, r.planning_ceiling_bytes),
        fmtSize(&b2, r.effective_budget_bytes),
        r.budget_source,
    });
    if (r.weight_budget_cap_bytes > 0) {
        const wflag: []const u8 = if (r.weight_from_legacy_ssd) "--ssd-budget-gb" else "--weight-budget-gb";
        try w.print("  weight cap:  {s}  ({s}; max resident + streamed expert cache/scratch)\n", .{
            fmtSize(&b1, r.weight_budget_cap_bytes),
            wflag,
        });
    }

    try w.print("\nMemory Breakdown:\n", .{});
    try w.print("  weights (resident):   {s:>10}  (trunk {s}", .{
        fmtSize(&b1, r.weights_resident_total_bytes),
        fmtSize(&b2, r.weights_trunk_bytes),
    });
    if (r.weights_mtp_bytes > 0) try w.print(", mtp {s}", .{fmtSize(&b1, r.weights_mtp_bytes)});
    if (r.weights_vision_bytes > 0) try w.print(", vision {s}", .{fmtSize(&b1, r.weights_vision_bytes)});
    if (r.weights_extra_bytes > 0) try w.print(", extra {s}", .{fmtSize(&b1, r.weights_extra_bytes)});
    try w.print(")\n", .{});

    if (r.streaming_layout != null or r.expert_cache_bytes > 0 or r.expert_all_bytes > 0) {
        const mode_lbl = if (r.resident_experts) "resident" else "streamed";
        try w.print("  routed experts:       {s:>10}  ({s}, {d}/{d} slots/layer", .{
            fmtSize(&b1, r.expert_cache_bytes),
            mode_lbl,
            r.expert_slots_per_layer,
            r.expert_total_per_layer,
        });
        if (r.expert_all_bytes > 0 and !r.resident_experts) {
            try w.print(" of {s} total", .{fmtSize(&b2, r.expert_all_bytes)});
        }
        try w.print(")\n", .{});
        if (r.expert_stream_scratch_bytes > 0) {
            const scratch_lbl = if (r.resident_experts) "pool" else "workspace + selected + bounce + pool";
            try w.print("  stream workspace:     {s:>10}  ({s})\n", .{ fmtSize(&b1, r.expert_stream_scratch_bytes), scratch_lbl });
        }
    }

    if (r.kv_offload_active and r.kv_offload_slab_bytes > 0) {
        try w.print("  KV offload slab pool: {s:>10}  (RAM page pool for --kv-offload on)\n", .{fmtSize(&b1, r.kv_offload_slab_bytes)});
    }
    try w.print("  arenas / scratch:     {s:>10}  ({s}", .{ fmtSize(&b1, r.arena_total_bytes), r.arena_source.label() });
    if (r.narrow_arena_bytes > 0) {
        try w.print(": narrow {s} + wide {s}", .{ fmtSize(&b1, r.narrow_arena_bytes), fmtSize(&b2, r.wide_arena_bytes) });
    }
    try w.print(")\n", .{});

    if (r.host_restore_points_bytes > 0) {
        try w.print("  host restore points:  {s:>10}\n", .{fmtSize(&b1, r.host_restore_points_bytes)});
    }
    if (r.host_overhead_bytes > 0) {
        try w.print("  host overhead:        {s:>10}\n", .{fmtSize(&b1, r.host_overhead_bytes)});
    }
    if (r.vision_dynamic and r.vision_attach_bytes > 0) {
        try w.print("  vision attach peak:   {s:>10}  (dynamic; 0 B resident at rest, loaded on demand)\n", .{
            fmtSize(&b1, r.vision_attach_bytes),
        });
    }
    if (r.vision_on and r.vision_encode_bytes > 0) {
        try w.print("  vision encode peak:   {s:>10}  (largest single image; {s})\n", .{
            fmtSize(&b1, r.vision_encode_bytes),
            if (r.vision_encode_covered_by_arena) "covered by shared wide arena" else "transient peak",
        });
    }
    if (r.engine == .cooler_static_bill) {
        try w.print("  S6 Metal margin:      {s:>10}  ({s})\n", .{ fmtSize(&b1, r.margin_bytes), r.margin_source.label() });
    }
    try w.print("  model bill subtotal:  {s:>10}\n", .{fmtSize(&b1, r.model_bill_bytes)});
    try w.print("  KV / request state:   {s:>10}  ({d} slot(s) x {s}; {d} B/tok + {s} fixed", .{
        fmtSize(&b1, r.kv_total_bytes),
        r.max_concurrent,
        fmtSize(&b2, r.kv_per_request_bytes),
        r.kv_bytes_per_token,
        fmtSize(&b3, r.request_fixed_bytes +| r.request_points_bytes),
    });
    try w.print(")\n", .{});

    try w.print("\nAdmission:\n", .{});
    if (r.admitted_chunk_rows > 0) {
        try w.print("  prefill chunk:        {d} rows  (bounds {d}..{d})\n", .{ r.admitted_chunk_rows, r.chunk_min_rows, r.chunk_max_rows });
    } else {
        try w.print("  prefill chunk:        refused  (bounds {d}..{d})\n", .{ r.chunk_min_rows, r.chunk_max_rows });
    }
    try w.print("  context:              {d} tokens  (max fitting {d}, window {d}", .{
        r.effective_context_tokens,
        r.max_fitting_context_tokens,
        r.window_tokens,
    });
    if (r.requested_context_tokens > 0) try w.print(", requested {d}", .{r.requested_context_tokens});
    try w.print(")\n", .{});
    if (r.kv_offload_active) {
        const s = r.kv_offload_ssd;
        const dir = r.kv_offload_dir orelse "";
        if (s.live_spill_bytes == 0) {
            try w.print("  SSD KV offload:       0 B spill  ({d}x{d} ctx needs {s}, fits in {s} RAM pool; dir={s})\n", .{
                s.max_concurrent,
                s.context_tokens,
                fmtSize(&b1, s.total_bytes),
                fmtSize(&b2, s.slab_pool_bytes),
                dir,
            });
        } else if (s.avail_bytes) |avail| {
            try w.print("  SSD KV offload:       up to {s}  ({s}/req, {s} available after 4 GiB reserve, max ctx {d}; dir={s})\n", .{
                fmtSize(&b1, s.live_spill_bytes),
                fmtSize(&b2, s.per_request_bytes),
                fmtSize(&b3, avail),
                s.max_fitting_context,
                dir,
            });
        } else {
            try w.print("  SSD KV offload:       up to {s}  ({s}/req; dir={s})\n", .{
                fmtSize(&b1, s.live_spill_bytes),
                fmtSize(&b2, s.per_request_bytes),
                dir,
            });
        }
    }

    if (r.fits) {
        try w.print("  verdict:              FITS  (total {s} / budget {s}, headroom {s})\n", .{
            fmtSize(&b1, r.total_need_bytes),
            fmtSize(&b2, r.effective_budget_bytes),
            fmtSize(&b3, r.remaining_bytes),
        });
    } else {
        try w.print("  verdict:              REFUSED  (total {s} / budget {s}, shortfall {s})\n", .{
            fmtSize(&b1, r.total_need_bytes),
            fmtSize(&b2, r.effective_budget_bytes),
            fmtSize(&b3, r.shortfall_bytes),
        });
        if (r.refusal_reason) |why| {
            try w.print("  reason:               {s}\n", .{why});
        }
    }
}

pub fn writeJson(r: *const Report, w: *std.Io.Writer) !void {
    var jw = json_text.JsonWriter.init(w);
    try jw.beginObject();
    try jw.fieldStr("pack", r.pack_path);
    try jw.fieldStr("model_type", r.model_type);
    try jw.fieldStr("engine", r.engine.name());
    try jw.fieldStr("kv_quant", r.kv_quant_name);
    try jw.fieldInt("kv_bits", r.kv_bits);
    try jw.fieldBool("vision", r.vision_on);
    try jw.fieldBool("vision_dynamic", r.vision_dynamic);
    try jw.fieldInt("vision_attach_bytes", r.vision_attach_bytes);
    try jw.fieldBool("mtp", r.mtp_on);
    try jw.fieldInt("max_concurrent", r.max_concurrent);
    try jw.fieldInt("shards", r.shard_count);
    try jw.fieldInt("tensors", r.tensor_count);
    try jw.fieldInt("pack_disk_bytes", r.pack_disk_bytes);

    try jw.beginObjectField("machine");
    try jw.fieldStr("gpu_arch", r.gpu_arch);
    try jw.fieldInt("total_ram_bytes", r.total_ram_bytes);
    try jw.fieldInt("working_set_bytes", r.working_set_bytes);
    try jw.fieldOptInt("wired_limit_declared_bytes", r.wired_limit_declared_bytes);
    try jw.fieldInt("wired_margin_bytes", r.wired_margin_bytes);
    try jw.fieldInt("planning_ceiling_bytes", r.planning_ceiling_bytes);
    try jw.fieldInt("effective_budget_bytes", r.effective_budget_bytes);
    try jw.fieldInt("weight_budget_cap_bytes", r.weight_budget_cap_bytes);
    try jw.fieldStr("budget_source", r.budget_source);
    try jw.endObject();

    try jw.beginObjectField("breakdown");
    try jw.fieldBool("resident_experts", r.resident_experts);
    try jw.fieldInt("weights_trunk_bytes", r.weights_trunk_bytes);
    try jw.fieldInt("weights_mtp_bytes", r.weights_mtp_bytes);
    try jw.fieldInt("weights_vision_bytes", r.weights_vision_bytes);
    try jw.fieldInt("weights_extra_bytes", r.weights_extra_bytes);
    try jw.fieldInt("weights_resident_total_bytes", r.weights_resident_total_bytes);
    try jw.fieldInt("expert_all_bytes", r.expert_all_bytes);
    try jw.fieldInt("expert_cache_bytes", r.expert_cache_bytes);
    try jw.fieldInt("expert_slots_per_layer", r.expert_slots_per_layer);
    try jw.fieldInt("expert_total_per_layer", r.expert_total_per_layer);
    try jw.fieldInt("expert_stream_scratch_bytes", r.expert_stream_scratch_bytes);
    try jw.fieldInt("weights_and_slots_total_bytes", r.weights_and_slots_total_bytes);
    try jw.fieldStr("arena_source", r.arena_source.name());
    try jw.fieldInt("narrow_arena_bytes", r.narrow_arena_bytes);
    try jw.fieldInt("wide_arena_bytes", r.wide_arena_bytes);
    try jw.fieldInt("arena_total_bytes", r.arena_total_bytes);
    try jw.fieldInt("vision_encode_bytes", r.vision_encode_bytes);
    try jw.fieldInt("host_restore_points_bytes", r.host_restore_points_bytes);
    try jw.fieldInt("host_overhead_bytes", r.host_overhead_bytes);
    try jw.fieldInt("margin_bytes", r.margin_bytes);
    try jw.fieldStr("margin_source", r.margin_source.label());
    try jw.fieldInt("request_fixed_bytes", r.request_fixed_bytes);
    try jw.fieldInt("request_points_bytes", r.request_points_bytes);
    try jw.fieldInt("kv_bytes_per_token", r.kv_bytes_per_token);
    try jw.fieldInt("kv_per_request_bytes", r.kv_per_request_bytes);
    try jw.fieldInt("kv_total_bytes", r.kv_total_bytes);
    try jw.fieldInt("kv_offload_slab_bytes", r.kv_offload_slab_bytes);
    try jw.fieldInt("model_bill_bytes", r.model_bill_bytes);
    try jw.fieldInt("total_need_bytes", r.total_need_bytes);
    try jw.endObject();

    try jw.beginObjectField("admission");
    try jw.fieldBool("fits", r.fits);
    try jw.fieldInt("admitted_chunk_rows", r.admitted_chunk_rows);
    try jw.fieldInt("chunk_min_rows", r.chunk_min_rows);
    try jw.fieldInt("chunk_max_rows", r.chunk_max_rows);
    try jw.fieldInt("window_tokens", r.window_tokens);
    try jw.fieldInt("requested_context_tokens", r.requested_context_tokens);
    try jw.fieldInt("max_fitting_context_tokens", r.max_fitting_context_tokens);
    try jw.fieldInt("effective_context_tokens", r.effective_context_tokens);
    try jw.fieldInt("remaining_bytes", r.remaining_bytes);
    try jw.fieldInt("shortfall_bytes", r.shortfall_bytes);
    if (r.min_budget_tenths) |t| {
        try jw.fieldPrintRaw("min_budget_gb", "{d}.{d}", .{ t / 10, t % 10 });
    } else {
        try jw.fieldNull("min_budget_gb");
    }
    try jw.fieldOptStr("refusal_reason", r.refusal_reason);
    try jw.beginObjectField("kv_offload");
    try jw.fieldBool("active", r.kv_offload_active);
    try jw.fieldInt("slab_pool_bytes", r.kv_offload_slab_bytes);
    try jw.fieldOptStr("dir", r.kv_offload_dir);
    try jw.fieldInt("per_request_bytes", r.kv_offload_ssd.per_request_bytes);
    try jw.fieldInt("total_bytes", r.kv_offload_ssd.total_bytes);
    try jw.fieldInt("live_spill_bytes", r.kv_offload_ssd.live_spill_bytes);
    try jw.fieldOptInt("avail_bytes", r.kv_offload_ssd.avail_bytes);
    try jw.fieldInt("max_fitting_context", r.kv_offload_ssd.max_fitting_context);
    try jw.fieldBool("fits", r.kv_offload_ssd.fits);
    try jw.endObject();
    try jw.endObject();
    try jw.endObject();
    try w.writeByte('\n');
}

// ── CLI Entrypoint ──

pub fn cmdMemoryBill(allocator: std.mem.Allocator, io: std.Io, args: []const []const u8) !void {
    const opts = switch (parseArgs(args)) {
        .help => {
            var buf: [2048]u8 = undefined;
            var w = std.Io.File.stdout().writerStreaming(io, &buf);
            w.interface.writeAll(help.memory_bill_usage) catch {};
            w.interface.flush() catch {};
            return;
        },
        .ok => |o| o,
        .err => |e| {
            switch (e.code) {
                error.MissingPack => log.err("sushi memory-bill: <pack> directory is required (see `sushi memory-bill --help`)\n", .{}),
                error.UnexpectedArgument => log.err("sushi memory-bill: unexpected argument '{s}' (see `sushi memory-bill --help`)\n", .{e.flag}),
                error.UnknownFlag => log.err("sushi memory-bill: unknown option '{s}' (see `sushi memory-bill --help`)\n", .{e.flag}),
                error.MissingValue => log.err("sushi memory-bill: {s} requires a value ({s})\n", .{ e.flag, e.detail }),
                error.BadValue => log.err("sushi memory-bill: invalid value for {s} ({s})\n", .{ e.flag, e.detail }),
                error.ConflictingFlags => log.err("sushi memory-bill: conflicting flags {s}: {s}\n", .{ e.flag, e.detail }),
            }
            std.process.exit(1);
        },
    };

    const saved_level = log.getLevel();
    log.setLevel(.err);
    defer log.setLevel(saved_level);

    const machine = MachineProfile.detectHost();
    var report = compute(allocator, io, opts.pack, opts, machine) catch |err| {
        switch (err) {
            error.FileNotFound, error.NotDir => log.err("sushi memory-bill: '{s}' is not a readable model pack directory (missing directory or config.json)\n", .{opts.pack}),
            error.NoWeightFiles => log.err("sushi memory-bill: '{s}' contains no readable safetensors shards\n", .{opts.pack}),
            else => log.err("sushi memory-bill: failed to inspect '{s}': {s}\n", .{ opts.pack, @errorName(err) }),
        }
        std.process.exit(1);
    };
    defer report.deinit(allocator);

    var out_buf: [8192]u8 = undefined;
    var stdout_w = std.Io.File.stdout().writerStreaming(io, &out_buf);
    if (opts.json) {
        try writeJson(&report, &stdout_w.interface);
    } else {
        try writeText(&report, &stdout_w.interface);
    }
    try stdout_w.interface.flush();

    if (!report.fits) std.process.exit(1);
}

// ── Generic Host-Tier Unit Tests ──
// Architecture-geometry fixture tests live in `src/memory_bill_test.zig` so this file remains
// strictly free of concrete architecture names and imports (enforced by `memory-bill-arch-seam`).

const testing = std.testing;
const expectError = @import("test_expect.zig").expectError;

fn writeSyntheticSafetensors(
    allocator: std.mem.Allocator,
    io: std.Io,
    dir: std.Io.Dir,
    name: []const u8,
    header_json: []const u8,
    payload_len: usize,
) !void {
    const total = 8 + header_json.len + payload_len;
    const buf = try allocator.alloc(u8, total);
    defer allocator.free(buf);
    @memset(buf, 0);
    std.mem.writeInt(u64, buf[0..8], header_json.len, .little);
    @memcpy(buf[8 .. 8 + header_json.len], header_json);
    try dir.writeFile(io, .{ .sub_path = name, .data = buf });
}

fn createDenseFixture(allocator: std.mem.Allocator, io: std.Io, dir: std.Io.Dir) !void {
    const cfg =
        \\{
        \\  "model_type": "llama",
        \\  "vocab_size": 1024,
        \\  "hidden_size": 256,
        \\  "intermediate_size": 512,
        \\  "num_hidden_layers": 4,
        \\  "num_attention_heads": 4,
        \\  "num_key_value_heads": 2,
        \\  "head_dim": 64,
        \\  "max_position_embeddings": 8192
        \\}
    ;
    try dir.writeFile(io, .{ .sub_path = "config.json", .data = cfg });
    // Two BF16 tensors totaling 64 MiB payload (2 * 32 MiB) so totals are clear in MiB.
    const t_bytes: usize = 32 * MiB;
    const elems: usize = t_bytes / 2;
    const hdr = try std.fmt.allocPrint(
        allocator,
        "{{\"model.embed_tokens.weight\":{{\"dtype\":\"BF16\",\"shape\":[{d}],\"data_offsets\":[0,{d}]}},\"lm_head.weight\":{{\"dtype\":\"BF16\",\"shape\":[{d}],\"data_offsets\":[{d},{d}]}}}}",
        .{ elems, t_bytes, elems, t_bytes, 2 * t_bytes },
    );
    defer allocator.free(hdr);
    try writeSyntheticSafetensors(allocator, io, dir, "model.safetensors", hdr, 2 * t_bytes);
}

test "memory-bill: parseArgs handles flags, help, missing pack, invalid values, and conflicts" {
    try testing.expect(parseArgs(&.{"--help"}) == .help);
    try testing.expect(parseArgs(&.{ "/tmp/pack", "-h" }) == .help);
    try testing.expectEqual(error.MissingPack, parseArgs(&.{}).err.code);
    try testing.expectEqual(error.UnknownFlag, parseArgs(&.{ "/tmp/pack", "--bogus" }).err.code);
    try testing.expectEqual(error.UnexpectedArgument, parseArgs(&.{ "/tmp/a", "/tmp/b" }).err.code);
    try testing.expectEqual(error.MissingValue, parseArgs(&.{ "/tmp/pack", "--ctx-size" }).err.code);
    try testing.expectEqual(error.BadValue, parseArgs(&.{ "/tmp/pack", "--ctx-size", "abc" }).err.code);
    try testing.expectEqual(error.BadValue, parseArgs(&.{ "/tmp/pack", "--memory-budget-gb", "12.34" }).err.code);
    try testing.expectEqual(error.BadValue, parseArgs(&.{ "/tmp/pack", "--kv-quant", "3" }).err.code);
    try testing.expectEqual(error.BadValue, parseArgs(&.{ "/tmp/pack", "--kv-offload", "maybe" }).err.code);
    try testing.expectEqual(error.MissingValue, parseArgs(&.{ "/tmp/pack", "--kv-offload" }).err.code);
    try testing.expectEqual(error.MissingValue, parseArgs(&.{ "/tmp/pack", "--kv-offload-dir" }).err.code);
    const kvo_ok = parseArgs(&.{ "/tmp/pack", "--kv-offload", "on", "--kv-offload-dir", "/tmp/kvo" }).ok;
    try testing.expectEqual(kv_offload_types.Mode.on, kvo_ok.kv_offload_mode);
    try testing.expectEqualStrings("/tmp/kvo", kvo_ok.kv_offload_dir.?);
    try testing.expectEqual(error.BadValue, parseArgs(&.{ "/tmp/pack", "--prefill-chunk-max", "777" }).err.code);
    try testing.expectEqual(error.BadValue, parseArgs(&.{ "/tmp/pack", "--max-concurrent", "0" }).err.code);
    try testing.expectEqual(error.MissingValue, parseArgs(&.{ "/tmp/pack", "--prefix-cache-disk" }).err.code);
    try testing.expectEqual(error.BadValue, parseArgs(&.{ "/tmp/pack", "--prefix-cache-disk", "bogus" }).err.code);
    try testing.expectEqual(error.MissingValue, parseArgs(&.{ "/tmp/pack", "--prefix-cache-mem" }).err.code);
    try testing.expectEqual(error.BadValue, parseArgs(&.{ "/tmp/pack", "--prefix-cache-mem", "bogus" }).err.code);
    try testing.expectEqual(error.ConflictingFlags, parseArgs(&.{ "/tmp/pack", "--weight-budget-gb", "20", "--ssd-budget-gb", "16" }).err.code);
    try testing.expectEqual(error.ConflictingFlags, parseArgs(&.{ "/tmp/pack", "--memory-budget-gb", "16", "--weight-budget-gb", "20" }).err.code);
    try testing.expectEqual(error.ConflictingFlags, parseArgs(&.{ "/tmp/pack", "--memory-budget-gb", "16", "--ssd-budget-gb", "20" }).err.code);
    try testing.expectEqual(error.ConflictingFlags, parseArgs(&.{ "/tmp/pack", "--vision", "--no-vision" }).err.code);
    try testing.expectEqual(error.ConflictingFlags, parseArgs(&.{ "/tmp/pack", "--mtp", "--no-mtp" }).err.code);
    try testing.expectEqual(error.ConflictingFlags, parseArgs(&.{ "/tmp/pack", "--prefill-chunk-min", "2048", "--prefill-chunk-max", "1024" }).err.code);

    const ok = parseArgs(&.{
        "/tmp/pack",
        "--ctx-size",
        "4096",
        "--memory-budget-gb",
        "48.5",
        "--kv-quant",
        "8",
        "--no-vision",
        "--no-mtp",
        "--max-concurrent",
        "2",
        "--prefix-cache-disk",
        "off",
        "--prefix-cache-mem",
        "4GB",
        "--prefill-chunk-min",
        "512",
        "--prefill-chunk-max",
        "4096",
        "--wired-margin-gib",
        "2",
        "--json",
    }).ok;
    try testing.expectEqualStrings("/tmp/pack", ok.pack);
    try testing.expectEqual(@as(u32, 4096), ok.ctx_size);
    try testing.expectEqual(@as(u32, 485), ok.memory_budget_tenths);
    try testing.expectEqual(@as(u8, 8), ok.kv_quant_flag.?.bits);
    try testing.expectEqual(@as(?bool, false), ok.vision_flag);
    try testing.expectEqual(@as(?bool, false), ok.mtp_flag);
    try testing.expectEqual(@as(u32, 2), ok.max_concurrent);
    try testing.expectEqual(.off, ok.prefix_cache_disk.?.mode);
    try testing.expectEqual(@as(u64, 0), ok.prefix_cache_disk.?.bytes);
    try testing.expect(ok.prefix_cache_mem.?.enabled);
    try testing.expectEqual(@as(u64, 4 * GiB), ok.prefix_cache_mem.?.bytes);
    try testing.expectEqual(@as(?u32, 512), ok.prefill_chunk_min);
    try testing.expectEqual(@as(?u32, 4096), ok.prefill_chunk_max);
    try testing.expectEqual(@as(?u64, 2 * GiB), ok.wired_margin_bytes);
    try testing.expect(ok.json);
}

test "memory-bill: dense fixture computes resident breakdown, JSON parses cleanly, and tight budgets refuse with full details" {
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try createDenseFixture(a, io, tmp.dir);
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_path = path_buf[0..try tmp.dir.realPath(io, &path_buf)];

    const mac = MachineProfile.fromSynthetic("applegpu_g17d", 256 * GiB, 240 * GiB, 240 * GiB);

    // 1. Comfortable fit with JSON + text formatting verification.
    var rep = try compute(a, io, dir_path, .{ .pack = dir_path, .ctx_size = 4096, .kv_quant_flag = kv_quant.KVQuantConfig.affine(8) }, mac);
    defer rep.deinit(a);
    try testing.expect(rep.fits);
    try testing.expectEqual(EngineKind.mlx, rep.engine);
    try testing.expectEqual(@as(u64, 64 * MiB), rep.weights_resident_total_bytes);
    try testing.expectEqual(@as(u32, 4096), rep.effective_context_tokens);
    try testing.expect(rep.admitted_chunk_rows >= 512);
    try testing.expect(rep.kv_total_bytes > 0);
    try testing.expectEqual(rep.model_bill_bytes + rep.kv_total_bytes, rep.total_need_bytes);
    try testing.expect(rep.refusal_reason == null);

    var json_out: std.Io.Writer.Allocating = .init(a);
    defer json_out.deinit();
    try writeJson(&rep, &json_out.writer);
    const parsed = try std.json.parseFromSlice(std.json.Value, a, json_out.written(), .{});
    defer parsed.deinit();
    try testing.expect(parsed.value.object.get("admission").?.object.get("fits").?.bool);
    try testing.expectEqual(@as(i64, 64 * MiB), parsed.value.object.get("breakdown").?.object.get("weights_resident_total_bytes").?.integer);

    var txt_out: std.Io.Writer.Allocating = .init(a);
    defer txt_out.deinit();
    try writeText(&rep, &txt_out.writer);
    try testing.expect(std.mem.indexOf(u8, txt_out.written(), "verdict:              FITS") != null);
    try testing.expect(std.mem.indexOf(u8, txt_out.written(), "MiBB") == null);
    try testing.expect(std.mem.indexOf(u8, txt_out.written(), "GiBiB") == null);
    try testing.expect(std.mem.indexOf(u8, txt_out.written(), "total 239.") == null);

    // 2. Context above model window refuses cleanly while retaining the breakdown.
    var over_win = try compute(a, io, dir_path, .{ .pack = dir_path, .ctx_size = 99_999 }, mac);
    defer over_win.deinit(a);
    try testing.expect(!over_win.fits);
    try testing.expect(over_win.refusal_reason != null);
    try testing.expectEqual(@as(u64, 64 * MiB), over_win.weights_resident_total_bytes);

    // 3. Tight machine ceiling below resident weights refuses with non-zero shortfall.
    const tiny_mac = MachineProfile.fromSynthetic("applegpu_g13c", 32 * GiB, 32 * MiB, null);
    var too_tight = try compute(a, io, dir_path, .{ .pack = dir_path, .ctx_size = 512 }, tiny_mac);
    defer too_tight.deinit(a);
    try testing.expect(!too_tight.fits);
    try testing.expect(too_tight.shortfall_bytes > 0);
    try testing.expect(too_tight.refusal_reason != null);
}

test "memory-bill: off-ledger dense path refuses zero-token fits cleanly and rejects ctx above max_fits" {
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try createDenseFixture(a, io, tmp.dir);
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_path = path_buf[0..try tmp.dir.realPath(io, &path_buf)];

    // 1. Measure baseline model bill on a comfortable machine, then construct a machine ceiling just above
    //    `model_bill_bytes` (leaving < 1 token of KV room) with `ctx_size == 0` -> must say "not one token fits",
    //    never "--ctx-size 0".
    const mac_big = MachineProfile.fromSynthetic("applegpu_g17d", 256 * GiB, 240 * GiB, 240 * GiB);
    var r_ref = try compute(a, io, dir_path, .{ .pack = dir_path, .prefill_chunk_max = 512 }, mac_big);
    defer r_ref.deinit(a);
    try testing.expect(r_ref.fits);
    try testing.expect(r_ref.kv_bytes_per_token > 0);

    const barely_model_bill = r_ref.model_bill_bytes + (r_ref.kv_bytes_per_token / 2);
    const mac_zero_tok = MachineProfile.fromSynthetic("applegpu_g13c", 32 * GiB, barely_model_bill, null);
    var r_zero = try compute(a, io, dir_path, .{ .pack = dir_path, .prefill_chunk_max = 512 }, mac_zero_tok);
    defer r_zero.deinit(a);
    try testing.expect(!r_zero.fits);
    try testing.expectEqual(@as(u32, 0), r_zero.max_fitting_context_tokens);
    try testing.expect(r_zero.refusal_reason != null);
    try testing.expect(std.mem.indexOf(u8, r_zero.refusal_reason.?, "not one token fits") != null);
    try testing.expect(std.mem.indexOf(u8, r_zero.refusal_reason.?, "--ctx-size 0") == null);

    // 2. When `memoryContextAtChunk` caps `max_fits` below `max_fits_exact` (e.g. 0.64x safety margin on dense),
    //    requesting `ctx_size` in `(max_fits, max_fits_exact]` must REFUSE (never contradictory FITS).
    const room_for_4k: u64 = r_ref.model_bill_bytes + r_ref.request_fixed_bytes + 4096 * r_ref.kv_bytes_per_token;
    const mac_tight_ctx = MachineProfile.fromSynthetic("applegpu_g13c", 32 * GiB, room_for_4k, null);
    var r_auto = try compute(a, io, dir_path, .{ .pack = dir_path, .prefill_chunk_max = 512 }, mac_tight_ctx);
    defer r_auto.deinit(a);
    try testing.expect(r_auto.fits);
    try testing.expect(r_auto.max_fitting_context_tokens > 0 and r_auto.max_fitting_context_tokens < 4096);

    const over_admitted = r_auto.max_fitting_context_tokens + 64;
    var r_over = try compute(a, io, dir_path, .{
        .pack = dir_path,
        .prefill_chunk_max = 512,
        .ctx_size = over_admitted,
    }, mac_tight_ctx);
    defer r_over.deinit(a);
    try testing.expect(!r_over.fits);
    try testing.expect(r_over.refusal_reason != null);
    try testing.expect(std.mem.indexOf(u8, r_over.refusal_reason.?, "--ctx-size ") != null);
}

test "memory-bill: sizeOffLedgerAdmission includes kv_offload_slab_bytes in model bill and total need" {
    const a = testing.allocator;
    var cfg: ModelConfig = .{ .model_type = "dense_test", .max_position_embeddings = 32768 };
    var report: Report = .{
        .pack_path = try a.dupe(u8, ""),
        .model_type = try a.dupe(u8, "dense_test"),
        .gpu_arch = try a.dupe(u8, "applegpu_g17d"),
        .budget_source = try a.dupe(u8, "test"),
        .kv_quant_name = try a.dupe(u8, "fp16"),
        .engine = .mlx,
        .kv_bits = 16,
        .window_tokens = 32768,
        .weights_and_slots_total_bytes = 8 * GiB,
        .kv_offload_slab_bytes = 1 * GiB,
        .max_concurrent = 1,
    };
    defer report.deinit(a);
    var early: ?[]u8 = null;
    defer if (early) |e| a.free(e);
    try sizeOffLedgerAdmission(a, &report, &cfg, .{ .ctx_size = 1024 }, .{ .ctx_size = 1024 }, 16, 32 * GiB, .{ .min = 512, .max = 512 }, &early);
    try testing.expectEqual(9 * GiB + report.wide_arena_bytes, report.model_bill_bytes);
    try testing.expectEqual(report.model_bill_bytes + report.kv_total_bytes, report.total_need_bytes);
}

test "memory-bill: compute rejects empty pack directory with error.NoWeightFiles" {
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const cfg =
        \\{
        \\  "model_type": "llama",
        \\  "vocab_size": 1024,
        \\  "hidden_size": 256,
        \\  "intermediate_size": 512,
        \\  "num_hidden_layers": 4,
        \\  "num_attention_heads": 4,
        \\  "num_key_value_heads": 2,
        \\  "head_dim": 64,
        \\  "max_position_embeddings": 8192
        \\}
    ;
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = cfg });
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_path = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
    const mac = MachineProfile.fromSynthetic("applegpu_g17d", 256 * GiB, 240 * GiB, 240 * GiB);
    try expectError(error.NoWeightFiles, compute(a, io, dir_path, .{ .pack = dir_path }, mac));
}

test "memory-bill: BillingEnv eliminates ScopedGlobals and leaves all process globals untouched" {
    comptime {
        std.debug.assert(!@hasDecl(@This(), "ScopedGlobals"));
    }
    const gpu_mem = @import("gpu_mem.zig");
    const trunk_mod = @import("trunk.zig");
    const vision_common = @import("vision_common_types.zig");

    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try createDenseFixture(a, io, tmp.dir);
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_path = path_buf[0..try tmp.dir.realPath(io, &path_buf)];

    const mac = MachineProfile.fromSynthetic("applegpu_g17d", 256 * GiB, 240 * GiB, 240 * GiB);
    const opts: Options = .{
        .pack = dir_path,
        .ctx_size = 4096,
        .kv_quant_flag = kv_quant.KVQuantConfig.affine(8),
        .mtp_flag = false,
        .prefill_chunk_max = 2048,
        .prefill_chunk_min = 512,
        .max_concurrent = 2,
    };

    // Baseline with clean globals (both explicit flags and auto/null defaults).
    var clean = try compute(a, io, dir_path, opts, mac);
    defer clean.deinit(a);
    const auto_opts: Options = .{ .pack = dir_path };
    var clean_auto = try compute(a, io, dir_path, auto_opts, mac);
    defer clean_auto.deinit(a);

    // Save and poison every global that ScopedGlobals previously mutated.
    const saved_ctx = server_state.shared().server_config.max_context_size;
    const saved_conc = server_state.shared().max_concurrent_flag;
    const saved_kv = server_state.shared().configured_kv_quant;
    const saved_mtp = server_state.shared().configured_mtp;
    const saved_cmax = settings_resolve.shared().launch.prefill_chunk_max;
    const saved_cmin = settings_resolve.shared().launch.prefill_chunk_min;
    const saved_mtp_kv = trunk_mod.Trunk.mtpHeadKvQuantFlag().*;
    const saved_vbf16 = vision_common.shared().vision_bf16;
    const saved_margin = bills_machine.billMarginOverride().*;
    const saved_static_ceil = bills_machine.staticCeilingOverride().*;
    const saved_wired_mb = bills_machine.wiredLimitMbOverride().*;
    const saved_total_mem = status.shared().total_mem_override;
    const saved_gpu_active = gpu_mem.shared().active_bytes_override;
    const saved_gpu_cache = gpu_mem.shared().cache_bytes_override;
    const saved_log = log.getLevel();
    defer {
        server_state.shared().server_config.max_context_size = saved_ctx;
        server_state.shared().max_concurrent_flag = saved_conc;
        server_state.shared().configured_kv_quant = saved_kv;
        server_state.shared().configured_mtp = saved_mtp;
        settings_resolve.shared().launch.prefill_chunk_max = saved_cmax;
        settings_resolve.shared().launch.prefill_chunk_min = saved_cmin;
        trunk_mod.Trunk.mtpHeadKvQuantFlag().* = saved_mtp_kv;
        vision_common.shared().vision_bf16 = saved_vbf16;
        bills_machine.billMarginOverride().* = saved_margin;
        bills_machine.staticCeilingOverride().* = saved_static_ceil;
        bills_machine.wiredLimitMbOverride().* = saved_wired_mb;
        status.shared().total_mem_override = saved_total_mem;
        gpu_mem.shared().active_bytes_override = saved_gpu_active;
        gpu_mem.shared().cache_bytes_override = saved_gpu_cache;
        log.setLevel(saved_log);
    }

    const sentinel_kv = kv_quant.KVQuantConfig.affine(4);
    server_state.shared().server_config.max_context_size = 7777;
    server_state.shared().max_concurrent_flag = 9;
    server_state.shared().configured_kv_quant = sentinel_kv;
    server_state.shared().configured_mtp = true;
    settings_resolve.shared().launch.prefill_chunk_max = 1024;
    settings_resolve.shared().launch.prefill_chunk_min = 1024;
    trunk_mod.Trunk.mtpHeadKvQuantFlag().* = true;
    vision_common.shared().vision_bf16 = true;
    bills_machine.billMarginOverride().* = 123456;
    bills_machine.staticCeilingOverride().* = 234567;
    bills_machine.wiredLimitMbOverride().* = 345678;
    status.shared().total_mem_override = 456789;
    gpu_mem.shared().active_bytes_override = 567890;
    gpu_mem.shared().cache_bytes_override = 678901;
    log.setLevel(.warn);

    var dirty = try compute(a, io, dir_path, opts, mac);
    defer dirty.deinit(a);
    var dirty_auto = try compute(a, io, dir_path, auto_opts, mac);
    defer dirty_auto.deinit(a);

    // 1. Both explicit-flag and auto-default reports match clean baselines bit-for-bit (zero ambient global leakage).
    try testing.expectEqual(clean.fits, dirty.fits);
    try testing.expectEqual(clean.kv_bits, dirty.kv_bits);
    try testing.expectEqual(clean.max_concurrent, dirty.max_concurrent);
    try testing.expectEqual(clean.admitted_chunk_rows, dirty.admitted_chunk_rows);
    try testing.expectEqual(clean.effective_context_tokens, dirty.effective_context_tokens);
    try testing.expectEqual(clean.model_bill_bytes, dirty.model_bill_bytes);
    try testing.expectEqual(clean.kv_total_bytes, dirty.kv_total_bytes);
    try testing.expectEqual(clean.total_need_bytes, dirty.total_need_bytes);
    try testing.expectEqual(clean_auto.fits, dirty_auto.fits);
    try testing.expectEqual(clean_auto.kv_bits, dirty_auto.kv_bits);
    try testing.expectEqual(clean_auto.max_concurrent, dirty_auto.max_concurrent);
    try testing.expectEqual(clean_auto.admitted_chunk_rows, dirty_auto.admitted_chunk_rows);
    try testing.expectEqual(clean_auto.effective_context_tokens, dirty_auto.effective_context_tokens);
    try testing.expectEqual(clean_auto.model_bill_bytes, dirty_auto.model_bill_bytes);
    try testing.expectEqual(clean_auto.kv_total_bytes, dirty_auto.kv_total_bytes);
    try testing.expectEqual(clean_auto.total_need_bytes, dirty_auto.total_need_bytes);

    // 2. Every process global retains its exact sentinel value.
    try testing.expectEqual(@as(u32, 7777), server_state.shared().server_config.max_context_size);
    try testing.expectEqual(@as(?u32, 9), server_state.shared().max_concurrent_flag);
    try testing.expectEqual(@as(?kv_quant.KVQuantConfig, sentinel_kv), server_state.shared().configured_kv_quant);
    try testing.expectEqual(@as(?bool, true), server_state.shared().configured_mtp);
    try testing.expectEqual(@as(?u32, 1024), settings_resolve.shared().launch.prefill_chunk_max);
    try testing.expectEqual(@as(?u32, 1024), settings_resolve.shared().launch.prefill_chunk_min);
    try testing.expectEqual(true, trunk_mod.Trunk.mtpHeadKvQuantFlag().*);
    try testing.expectEqual(true, vision_common.shared().vision_bf16);
    try testing.expectEqual(@as(?u64, 123456), bills_machine.billMarginOverride().*);
    try testing.expectEqual(@as(?u64, 234567), bills_machine.staticCeilingOverride().*);
    try testing.expectEqual(@as(?u64, 345678), bills_machine.wiredLimitMbOverride().*);
    try testing.expectEqual(@as(?u64, 456789), status.shared().total_mem_override);
    try testing.expectEqual(@as(?u64, 567890), gpu_mem.shared().active_bytes_override);
    try testing.expectEqual(@as(?u64, 678901), gpu_mem.shared().cache_bytes_override);
    try testing.expectEqual(log.Level.warn, log.getLevel());
}
