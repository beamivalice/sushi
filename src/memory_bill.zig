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
const bills_policy = @import("bills_policy.zig");
const bills_ledger = @import("bills_ledger.zig");
const bills_mlx = @import("bills_mlx.zig");
const bills_machine = @import("bills_machine.zig");
const bills_refusal = @import("bills_refusal.zig");
const gpu_mem = @import("gpu_mem.zig");
const streaming_budget = @import("streaming_budget.zig");
const ledger = @import("ledger.zig");
const expert_store = @import("expert_store.zig");
const expert_plan = @import("expert_plan.zig");
const expert_quant = @import("expert_quant.zig");
const expert_usage = @import("expert_usage.zig");
const cooler_side = @import("cooler_side.zig");
const arch_config = @import("arch/config.zig");
const arch_admission = @import("arch/admission.zig");
const arch_flags = @import("arch/flags.zig");
const arch_media = @import("arch/media.zig");
const arch_memory_bill = @import("arch/memory_bill.zig");
const kv_quant = @import("kv_quant.zig");
const model_settings = @import("model_settings.zig");
const loop_spec = @import("loop_spec.zig");
const load_settings = @import("model_load/settings.zig");
const prefix_policy = @import("prefix_policy.zig");
const settings_resolve = @import("settings_resolve.zig");
const server_state = @import("server_state.zig");
const trunk_mod = @import("trunk.zig");
const vision_common = @import("vision_common.zig");
const pipeline_manifest = @import("pipeline_manifest.zig");
const plan_region = @import("tensor/plan/plan_region.zig");
const pool_class = @import("tensor/pool_class.zig");
const status = @import("status.zig");
const json_text = @import("text/json_text.zig");
const flag_value = @import("flag_value.zig");
const help = @import("help.zig");
const log = @import("log.zig");
const device = @import("sushi_exl3").device;

const ModelConfig = model_mod.ModelConfig;
const CheckpointCatalog = catalog_mod.CheckpointCatalog;

const MiB: u64 = 1 << 20;
const GiB: u64 = 1 << 30;

pub const Options = struct {
    pack: []const u8 = "",
    ctx_size: u32 = 0,
    memory_budget_tenths: u32 = 0,
    ssd_budget_bytes: u64 = 0,
    kv_quant_flag: ?kv_quant.KVQuantConfig = null,
    mtp_head_kv_quant: bool = false,
    vision_flag: ?bool = null,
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
    arch: arch_memory_bill.Options = .{},
    plan_envelope_path: ?[]const u8 = null,
    json: bool = false,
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

fn memoryBillFlagTakesValue(a: []const u8) bool {
    const value_flags = [_][]const u8{
        "--ctx-size",
        "--memory-budget-gb",
        "--ssd-budget-gb",
        "--kv-quant",
        "--prefill-chunk-max",
        "--prefill-chunk-min",
        "--max-concurrent",
        "--prefix-cache-disk",
        "--prefix-cache-mem",
        "--wired-margin-gib",
        "--drop-expert",
        "--loop-depth",
        "--plan-envelope",
    };
    for (value_flags) |vf| if (std.mem.eql(u8, a, vf)) return true;
    return false;
}

/// Returns true iff `args[start..]` contains at least one positional (non-flag) argument
/// after skipping all known flags and their values. Used so `--loop <pack> --json` never
/// swallows `<pack>` as `opts.loop.dir` while `--loop <adapter> <pack>` still binds `<adapter>`.
fn hasTrailingPositional(args: []const []const u8, start: usize) bool {
    var dummy_arch: arch_memory_bill.Options = .{};
    var j: usize = start;
    while (j < args.len) : (j += 1) {
        const tok = args[j];
        if (flag_value.isHelp(tok)) return false;
        if (memoryBillFlagTakesValue(tok)) {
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
    var vision_on = false;
    var vision_off = false;
    var mtp_on = false;
    var mtp_off = false;

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (flag_value.isHelp(a)) return .help;
        if (std.mem.eql(u8, a, "--json")) {
            opts.json = true;
        } else if (std.mem.eql(u8, a, "--vision")) {
            vision_on = true;
        } else if (std.mem.eql(u8, a, "--no-vision")) {
            vision_off = true;
        } else if (std.mem.eql(u8, a, "--vision-bf16")) {
            opts.vision_bf16 = true;
        } else if (std.mem.eql(u8, a, "--mtp")) {
            mtp_on = true;
        } else if (std.mem.eql(u8, a, "--no-mtp")) {
            mtp_off = true;
        } else if (std.mem.eql(u8, a, "--mtp-head-kv-quant")) {
            opts.mtp_head_kv_quant = true;
        } else if (std.mem.eql(u8, a, "--ctx-size")) {
            if (!flag_value.follows(args, i)) return .{ .err = .{ .code = error.MissingValue, .flag = a, .detail = "expected integer token count" } };
            i += 1;
            opts.ctx_size = flag_value.parseDigits(u32, args[i]) orelse
                return .{ .err = .{ .code = error.BadValue, .flag = a, .detail = "expected non-negative integer" } };
        } else if (std.mem.eql(u8, a, "--memory-budget-gb")) {
            if (!flag_value.follows(args, i)) return .{ .err = .{ .code = error.MissingValue, .flag = a, .detail = "expected 0.1..512.0" } };
            i += 1;
            opts.memory_budget_tenths = streaming_budget.parseMemoryBudgetGbTenths(args[i]) catch
                return .{ .err = .{ .code = error.BadValue, .flag = a, .detail = "expected 0.1..512.0 with at most 1 decimal digit" } };
        } else if (std.mem.eql(u8, a, "--ssd-budget-gb")) {
            if (!flag_value.follows(args, i)) return .{ .err = .{ .code = error.MissingValue, .flag = a, .detail = "expected integer 1..512" } };
            i += 1;
            opts.ssd_budget_bytes = streaming_budget.parseSsdBudgetGb(args[i]) catch
                return .{ .err = .{ .code = error.BadValue, .flag = a, .detail = "expected integer in 1..512" } };
        } else if (std.mem.eql(u8, a, "--kv-quant")) {
            if (!flag_value.follows(args, i)) return .{ .err = .{ .code = error.MissingValue, .flag = a, .detail = "expected one of {16, 8, 6, 4, off}" } };
            i += 1;
            opts.kv_quant_flag = kv_quant.KVQuantConfig.fromJsonValue(.{ .string = args[i] }) orelse
                return .{ .err = .{ .code = error.BadValue, .flag = a, .detail = "expected one of {16, 8, 6, 4} (16 = BF16, also `off`)" } };
        } else if (std.mem.eql(u8, a, "--prefill-chunk-max")) {
            if (!flag_value.follows(args, i)) return .{ .err = .{ .code = error.MissingValue, .flag = a, .detail = settings_resolve.static_chunk_rungs_text } };
            i += 1;
            const n = flag_value.parseDigits(u32, args[i]) orelse
                return .{ .err = .{ .code = error.BadValue, .flag = a, .detail = settings_resolve.static_chunk_rungs_text } };
            if (!settings_resolve.isStaticChunkRung(n))
                return .{ .err = .{ .code = error.BadValue, .flag = a, .detail = settings_resolve.static_chunk_rungs_text } };
            opts.prefill_chunk_max = n;
        } else if (std.mem.eql(u8, a, "--prefill-chunk-min")) {
            if (!flag_value.follows(args, i)) return .{ .err = .{ .code = error.MissingValue, .flag = a, .detail = settings_resolve.static_chunk_rungs_text } };
            i += 1;
            const n = flag_value.parseDigits(u32, args[i]) orelse
                return .{ .err = .{ .code = error.BadValue, .flag = a, .detail = settings_resolve.static_chunk_rungs_text } };
            if (!settings_resolve.isStaticChunkRung(n))
                return .{ .err = .{ .code = error.BadValue, .flag = a, .detail = settings_resolve.static_chunk_rungs_text } };
            opts.prefill_chunk_min = n;
        } else if (std.mem.eql(u8, a, "--max-concurrent")) {
            if (!flag_value.follows(args, i)) return .{ .err = .{ .code = error.MissingValue, .flag = a, .detail = "expected integer in 1..64" } };
            i += 1;
            const n = flag_value.parseDigits(u32, args[i]) orelse
                return .{ .err = .{ .code = error.BadValue, .flag = a, .detail = "expected integer in 1..64" } };
            if (n == 0 or n > 64)
                return .{ .err = .{ .code = error.BadValue, .flag = a, .detail = "expected integer in 1..64" } };
            opts.max_concurrent = n;
        } else if (std.mem.eql(u8, a, "--prefix-cache-disk")) {
            if (!flag_value.follows(args, i)) return .{ .err = .{ .code = error.MissingValue, .flag = a, .detail = "expected '<n>{KB,MB,GB}' or '0'/'off'" } };
            i += 1;
            const bytes = prefix_policy.parseSizeArg(args[i]) catch
                return .{ .err = .{ .code = error.BadValue, .flag = a, .detail = "expected '<n>{KB,MB,GB}' or '0'/'off'" } };
            opts.prefix_cache_disk = .{
                .mode = if (bytes == 0) .off else .cap,
                .bytes = bytes,
                .source = .flag,
            };
        } else if (std.mem.eql(u8, a, "--prefix-cache-mem")) {
            if (!flag_value.follows(args, i)) return .{ .err = .{ .code = error.MissingValue, .flag = a, .detail = "expected '<n>{KB,MB,GB}' or '0'/'off'" } };
            i += 1;
            const bytes = prefix_policy.parseSizeArg(args[i]) catch
                return .{ .err = .{ .code = error.BadValue, .flag = a, .detail = "expected '<n>{KB,MB,GB}' or '0'/'off'" } };
            opts.prefix_cache_mem = .{
                .enabled = bytes > 0,
                .bytes = bytes,
                .source = .flag,
            };
        } else if (std.mem.eql(u8, a, "--wired-margin-gib")) {
            if (!flag_value.follows(args, i)) return .{ .err = .{ .code = error.MissingValue, .flag = a, .detail = "expected integer in 0..32" } };
            i += 1;
            opts.wired_margin_bytes = bills_machine.parseWiredMarginGib(args[i]) catch
                return .{ .err = .{ .code = error.BadValue, .flag = a, .detail = "expected integer in 0..32" } };
        } else if (std.mem.eql(u8, a, "--drop-expert")) {
            if (!flag_value.follows(args, i)) return .{ .err = .{ .code = error.MissingValue, .flag = a, .detail = "expected positive multiple of 8" } };
            i += 1;
            const n = flag_value.parseDigits(u16, args[i]) orelse
                return .{ .err = .{ .code = error.BadValue, .flag = a, .detail = "expected positive multiple of 8" } };
            if (n == 0 or n % 8 != 0 or n >= 512)
                return .{ .err = .{ .code = error.BadValue, .flag = a, .detail = "expected positive multiple of 8" } };
            opts.drop_expert = n;
        } else if (std.mem.eql(u8, a, "--loop")) {
            opts.loop.loop_flag_given = true;
            if (flag_value.follows(args, i)) {
                const next = args[i + 1];
                // Consume `next` as `opts.loop.dir` only when it is `"off"`, when `<pack>` was already seen,
                // or when another positional `<pack>` remains after it (so `--loop <pack> --json` never
                // swallows `<pack>` as the loop adapter directory).
                if (std.mem.eql(u8, next, "off")) {
                    i += 1;
                    opts.loop.no_loop = true;
                    opts.loop.enabled = false;
                    opts.loop.dir = null;
                } else if (opts.pack.len > 0 or hasTrailingPositional(args, i + 2)) {
                    i += 1;
                    opts.loop.enabled = true;
                    opts.loop.no_loop = false;
                    opts.loop.dir = next;
                } else {
                    opts.loop.enabled = true;
                    opts.loop.no_loop = false;
                }
            } else {
                opts.loop.enabled = true;
                opts.loop.no_loop = false;
            }
        } else if (std.mem.eql(u8, a, "--no-loop")) {
            opts.loop.no_loop = true;
            opts.loop.enabled = false;
            opts.loop.dir = null;
        } else if (std.mem.eql(u8, a, "--loop-depth")) {
            if (!flag_value.follows(args, i)) return .{ .err = .{ .code = error.MissingValue, .flag = a, .detail = "expected integer in 1..8" } };
            i += 1;
            const n = flag_value.parseDigits(u32, args[i]) orelse
                return .{ .err = .{ .code = error.BadValue, .flag = a, .detail = "expected integer in 1..8" } };
            if (n < 1 or n > loop_spec.max_depth)
                return .{ .err = .{ .code = error.BadValue, .flag = a, .detail = "expected integer in 1..8" } };
            opts.loop.depth = n;
        } else if (std.mem.eql(u8, a, "--plan-envelope")) {
            if (!flag_value.follows(args, i)) return .{ .err = .{ .code = error.MissingValue, .flag = a, .detail = "expected path to .plan.bin" } };
            i += 1;
            opts.plan_envelope_path = args[i];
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
    if (opts.memory_budget_tenths > 0 and opts.ssd_budget_bytes > 0) {
        return .{ .err = .{ .code = error.ConflictingFlags, .flag = "--memory-budget-gb / --ssd-budget-gb", .detail = streaming_budget.budget_flags_conflict_msg } };
    }
    if (vision_on and vision_off) {
        return .{ .err = .{ .code = error.ConflictingFlags, .flag = "--vision / --no-vision", .detail = "pass one of --vision or --no-vision" } };
    }
    if (mtp_on and mtp_off) {
        return .{ .err = .{ .code = error.ConflictingFlags, .flag = "--mtp / --no-mtp", .detail = "pass one of --mtp or --no-mtp" } };
    }
    if (opts.prefill_chunk_min != null and opts.prefill_chunk_max != null and opts.prefill_chunk_min.? > opts.prefill_chunk_max.?) {
        return .{ .err = .{ .code = error.ConflictingFlags, .flag = "--prefill-chunk-min / --prefill-chunk-max", .detail = "--prefill-chunk-min cannot exceed --prefill-chunk-max" } };
    }
    opts.vision_flag = if (vision_on) true else if (vision_off) false else null;
    opts.mtp_flag = if (mtp_on) true else if (mtp_off) false else null;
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

    margin_bytes: u64 = 0,
    margin_source: bills_machine.BillMarginSource = .conservative_unmeasured,

    request_fixed_bytes: u64 = 0,
    request_points_bytes: u64 = 0,
    kv_bytes_per_token: u64 = 0,
    kv_per_request_bytes: u64 = 0,
    kv_total_bytes: u64 = 0,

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
        if (self.refusal_reason) |r| allocator.free(r);
        self.* = undefined;
    }
};

// ── Pure MLX-Free Catalog Weight Accounting ──

const pad_prefix = @import("sushi_exl3").group_layout.pad_prefix;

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
) !model_weights.ResidentSplit {
    const engine = cooler_side.onEngine(config);
    if (try arch_memory_bill.catalogResidentSplit(allocator, catalog, config, streaming_layout != null, want_vision, mtp_on, engine)) |split| {
        return split;
    }
    if (!catalog.has_index) {
        return unindexedCatalogSplit(catalog, want_vision, mtp_on);
    }
    const split = try model_weights.indexedResidentSplitFromCatalog(catalog, streaming_layout, mtp_on, engine);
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

/// Saves and restores every global flag/machine override touched during `compute` so calls stay
/// pure, never wake MLX, and never leak info logs onto stderr.
const ScopedGlobals = struct {
    ctx: u32,
    max_conc: ?u32,
    kv: ?kv_quant.KVQuantConfig,
    mtp: ?bool,
    loop_flag: loop_spec.LoopSpec,
    prefix_disk_flag: ?prefix_policy.DiskCacheAsk,
    prefix_mem_flag: ?prefix_policy.RamCacheAsk,
    server_disk_gb: ?u32,
    server_ram_tenths: ?u32,
    chunk_max: ?u32,
    chunk_min: ?u32,
    mtp_kv: bool,
    vision_bf16: bool,
    margin: ?u64,
    static_ceil: ?u64,
    wired_mb: ?u64,
    wired_logged: bool,
    total_mem: ?u64,
    gpu_active: ?u64,
    gpu_cache: ?u64,
    log_level: log.Level,
    arch: arch_memory_bill.SavedGlobals,

    fn enter(machine: MachineProfile) ScopedGlobals {
        const saved: ScopedGlobals = .{
            .ctx = server_state.server_config.max_context_size,
            .max_conc = server_state.max_concurrent_flag,
            .kv = server_state.configured_kv_quant,
            .mtp = server_state.configured_mtp,
            .loop_flag = server_state.loop_flag,
            .prefix_disk_flag = server_state.prefix_cache_disk_flag,
            .prefix_mem_flag = server_state.prefix_cache_mem_flag,
            .server_disk_gb = server_state.serverDiskCacheGb(),
            .server_ram_tenths = server_state.serverRamCacheTenths(),
            .chunk_max = settings_resolve.launch.prefill_chunk_max,
            .chunk_min = settings_resolve.launch.prefill_chunk_min,
            .mtp_kv = trunk_mod.Trunk.mtp_head_kv_quant_flag,
            .vision_bf16 = vision_common.vision_bf16,
            .margin = bills_machine.bill_margin_override,
            .static_ceil = bills_machine.static_ceiling_override,
            .wired_mb = bills_machine.wired_limit_mb_override,
            .wired_logged = bills_machine.wired_floor_logged.load(.monotonic),
            .total_mem = status.total_mem_override,
            .gpu_active = gpu_mem.active_bytes_override,
            .gpu_cache = gpu_mem.cache_bytes_override,
            .log_level = log.getLevel(),
            .arch = arch_memory_bill.saveGlobals(),
        };
        log.setLevel(.err);
        server_state.setServerDiskCacheGb(null);
        server_state.setServerRamCacheTenths(null);
        bills_machine.static_ceiling_override = machine.working_set_bytes;
        bills_machine.wired_limit_mb_override = if (machine.wired_limit_declared_bytes) |w| w >> 20 else 0;
        bills_machine.wired_floor_logged.store(true, .monotonic);
        if (machine.total_ram_bytes > 0) status.total_mem_override = machine.total_ram_bytes;
        gpu_mem.active_bytes_override = 0;
        gpu_mem.cache_bytes_override = 0;
        return saved;
    }

    fn restore(self: ScopedGlobals) void {
        server_state.server_config.max_context_size = self.ctx;
        server_state.max_concurrent_flag = self.max_conc;
        server_state.configured_kv_quant = self.kv;
        server_state.configured_mtp = self.mtp;
        server_state.loop_flag = self.loop_flag;
        server_state.prefix_cache_disk_flag = self.prefix_disk_flag;
        server_state.prefix_cache_mem_flag = self.prefix_mem_flag;
        server_state.setServerDiskCacheGb(self.server_disk_gb);
        server_state.setServerRamCacheTenths(self.server_ram_tenths);
        settings_resolve.launch.prefill_chunk_max = self.chunk_max;
        settings_resolve.launch.prefill_chunk_min = self.chunk_min;
        trunk_mod.Trunk.mtp_head_kv_quant_flag = self.mtp_kv;
        vision_common.vision_bf16 = self.vision_bf16;
        bills_machine.bill_margin_override = self.margin;
        bills_machine.static_ceiling_override = self.static_ceil;
        bills_machine.wired_limit_mb_override = self.wired_mb;
        bills_machine.wired_floor_logged.store(self.wired_logged, .monotonic);
        status.total_mem_override = self.total_mem;
        gpu_mem.active_bytes_override = self.gpu_active;
        gpu_mem.cache_bytes_override = self.gpu_cache;
        log.setLevel(self.log_level);
        self.arch.restore();
    }
};

fn applyOptionGlobals(config: *ModelConfig, opts: Options, machine: MachineProfile) void {
    arch_memory_bill.applyCoolerSide(config, opts.arch);
    vision_common.vision_bf16 = opts.vision_bf16;
    config.max_concurrent = opts.max_concurrent;
    config.drop_expert = opts.drop_expert;

    server_state.server_config.max_context_size = opts.ctx_size;
    server_state.max_concurrent_flag = opts.max_concurrent;
    server_state.configured_kv_quant = opts.kv_quant_flag;
    server_state.configured_mtp = opts.mtp_flag;
    server_state.loop_flag = opts.loop;
    server_state.prefix_cache_disk_flag = opts.prefix_cache_disk;
    server_state.prefix_cache_mem_flag = opts.prefix_cache_mem;
    settings_resolve.launch.prefill_chunk_max = opts.prefill_chunk_max;
    settings_resolve.launch.prefill_chunk_min = opts.prefill_chunk_min;
    arch_memory_bill.applyGlobals(opts.arch);
    trunk_mod.Trunk.mtp_head_kv_quant_flag = opts.mtp_head_kv_quant;
    bills_machine.bill_margin_override = machine.margin.bytes;
    settings_resolve.resolvePrefixCache(config);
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
    ceiling: bills_machine.Ceiling,
    window_tokens: u32,
) !?[]u8 {
    // 1) Wired margin refusal (e.g. `--wired-margin-gib` consumes all of `iogpu.wired_limit_mb`).
    var wired_buf: [bills_machine.WIRED_MARGIN_REFUSAL_MAX]u8 = undefined;
    if (bills_machine.wiredMarginRefusal(&wired_buf, ceiling)) |msg| {
        return try allocator.dupe(u8, msg);
    }

    // 2) Arch flag / KV quant compatibility checks.
    var flag_use: arch_flags.LaunchFlagUse = .{
        .kv_quant = opts.kv_quant_flag != null,
        .mtp_head_kv_quant = opts.mtp_head_kv_quant,
        .drop_expert = opts.drop_expert != 0,
        .loop = opts.loop,
    };
    arch_memory_bill.fillFlagUse(opts.arch, &flag_use);
    if (arch_flags.archFlagRefusal(config, flag_use)) |why| {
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
            server_state.configured_mtp = false;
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
    var chosen_plan: ?streaming_budget.StreamingPlan = null;
    var kept_resident_mtp = false;
    if (pack_res) |pr| {
        if (streaming_budget.planFromPack(pr, opts.ssd_budget_bytes, vision_on)) |p_res| {
            if (p_res.cache.resident) {
                chosen_plan = p_res;
                kept_resident_mtp = true;
            }
        } else |_| {}
    }
    if (chosen_plan == null) {
        chosen_plan = streaming_budget.planFromPack(pack, opts.ssd_budget_bytes, vision_on) catch |err| {
            if (early_refusal.* == null) {
                early_refusal.* = try std.fmt.allocPrint(allocator, "--ssd-budget-gb {d} GiB is too small ({s})", .{ opts.ssd_budget_bytes >> 30, @errorName(err) });
            }
            return true;
        };
    }
    const p = chosen_plan.?;
    if (kept_resident_mtp) config.stream_mtp_head = true;
    streaming_budget.applyStreamingPlan(config, p, opts.ssd_budget_bytes);
    if (mtp_on and !streamed_mtp_supported and !kept_resident_mtp and (!p.cache.resident or needs_resident_mtp_probe)) {
        try handleStreamedMtpFallback(allocator, report, config, mtp_choice, early_refusal);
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
    pack: *const streaming_budget.StreamingPack,
    pack_res: ?*const streaming_budget.StreamingPack,
    raw_split: model_weights.ResidentSplit,
    opts: Options,
    effective_budget: u64,
    mtp_on: bool,
    streamed_mtp_supported: bool,
    needs_resident_mtp_probe: bool,
    vision_on: bool,
    mtp_choice: model_settings.MtpChoice,
    early_refusal: *?[]u8,
) !bool {
    const solve_budget = effective_budget;
    var chosen_eval: ?streaming_budget.TotalMemoryEval = null;
    var kept_resident_mtp = false;
    if (pack_res) |pr| {
        const solved_res = try streaming_budget.solveMemoryBudgetForPack(pr, solve_budget, vision_on, 0, mtp_on);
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
        try streaming_budget.solveMemoryBudgetForPack(pack, solve_budget, vision_on, 0, mtp_on and streamed_mtp_supported);
    switch (solved) {
        .fits => |ev| {
            config.* = ev.config;
            // Re-apply test-mode Cooler pin if needed (copied from pack.streamed).
            arch_memory_bill.reapplyTestCoolerSide(config, opts.arch);
            if (mtp_on and !streamed_mtp_supported and !kept_resident_mtp and (!ev.breakdown.resident or needs_resident_mtp_probe)) {
                try handleStreamedMtpFallback(allocator, report, config, mtp_choice, early_refusal);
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
            report.min_budget_tenths = ts.min_tenths;
            report.resident_experts = ts.floor.resident;
            report.weights_trunk_bytes = raw_split.trunk;
            report.weights_extra_bytes = pack.split.trunk -| raw_split.trunk;
            report.weights_mtp_bytes = pack.split.mtp;
            report.weights_vision_bytes = if (vision_on) pack.split.vision else 0;
            report.weights_resident_total_bytes = ts.floor.resident_bytes;
            report.expert_slots_per_layer = ts.floor.slots_per_layer;
            report.expert_cache_bytes = ts.floor.cache_bytes;
            report.expert_stream_scratch_bytes = ts.floor.scratch_bytes;
            if (mtp_on and !streamed_mtp_supported and mtp_choice.source == .default) {
                report.mtp_on = false;
                server_state.configured_mtp = false;
            }
            if (early_refusal.* == null) {
                var min_buf: [16]u8 = undefined;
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
            return true;
        },
    }
}

/// Plans resident vs. streamed weights and routed expert caches; returns true when budget is too small.
fn planWeightsAndExperts(
    allocator: std.mem.Allocator,
    report: *Report,
    config: *ModelConfig,
    catalog: *const CheckpointCatalog,
    streaming_layout: ?expert_quant.Layout,
    opts: Options,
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

        const raw_split = try catalogResidentSplit(allocator, catalog, config, lay, true, mtp_on);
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

        report.expert_all_bytes = expert_bill.shape.all_bytes;
        report.expert_total_per_layer = @intCast(config.keptExperts());
        report.weights_trunk_bytes = raw_split.trunk;
        report.weights_extra_bytes = pack.split.trunk -| raw_split.trunk;
        report.weights_mtp_bytes = if (mtp_on) raw_split.mtp else 0;
        report.weights_vision_bytes = if (vision_on) raw_split.vision else 0;
        report.weights_resident_total_bytes = pack.split.trunk +| report.weights_mtp_bytes +| report.weights_vision_bytes;

        if (opts.ssd_budget_bytes > 0) {
            budget_too_small_refusal = try planSsdBudgetStreaming(
                allocator,
                report,
                config,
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
                &pack,
                pack_res_ptr,
                raw_split,
                opts,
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
        const split = try catalogResidentSplit(allocator, catalog, config, null, vision_on, mtp_on);
        config.expert_resident = true;
        config.stream_mtp_head = mtp_on;
        arch_config.adoptPlan(config);
        report.resident_experts = true;
        report.weights_mtp_bytes = split.mtp;
        report.weights_vision_bytes = split.vision;
        if (streaming_layout) |lay| {
            // Separate routed expert banks from trunk so resident MoE output matches the streamed breakdown layout.
            const raw_split = try catalogResidentSplit(allocator, catalog, config, lay, vision_on, mtp_on);
            const routed_all = split.trunk -| raw_split.trunk;
            report.weights_trunk_bytes = if (raw_split.trunk <= split.trunk) raw_split.trunk else split.trunk;
            report.weights_resident_total_bytes = report.weights_trunk_bytes +| split.mtp +| split.vision +| extra_resident;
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

fn arenaBytesForChunk(env: ?*const CachedEnvelope, cfg: *const ModelConfig, kv_bits: u64, vision_on: bool, rows: u32) ArenaChoice {
    if (env) |e| {
        if (e.wideBytesForChunk(rows, vision_on)) |w| {
            return .{ .narrow = e.narrowBytes(), .wide = w, .cached = true };
        }
    }
    return .{ .narrow = 0, .wide = bills_mlx.warmChunkPeakBytes(cfg, kv_bits, rows), .cached = false };
}

/// Static-bill Cooler admission: closed-form ledger terms + D97 cached envelope or pre-load analytical arena bound.
fn sizeLedgerAdmission(
    allocator: std.mem.Allocator,
    report: *Report,
    config: *const ModelConfig,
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
    const fixed_before_arena = report.weights_and_slots_total_bytes +| report.host_restore_points_bytes +| report.margin_bytes;
    const room_before_arena = effective_budget -| fixed_before_arena;

    const narrow_terms = bills_ledger.ledgerTermsAt(config, kv_bits, chunk_bounds.min).?;
    const min_arena = arenaBytesForChunk(env_ptr, config, kv_bits, vision_on, chunk_bounds.min);
    const min_arena_total = min_arena.narrow +| min_arena.wide;
    const room_at_min = room_before_arena -| min_arena_total;
    const max_fits_single = ledger.contextFor(room_at_min, narrow_terms, report.window_tokens);
    const max_fits_conc = ledger.contextFor(room_at_min / conc, narrow_terms, report.window_tokens);
    report.max_fitting_context_tokens = max_fits_conc;

    const auto_window = bills_ledger.ledgerAutoWindow(config);
    const target_ctx: u32 = if (opts.ctx_size > 0) opts.ctx_size else @min(max_fits_conc, auto_window);

    var cands_buf: [settings_resolve.static_chunk_rungs.len]u32 = undefined;
    const cands = bills_ledger.staticChunkCandidates(chunk_bounds, &cands_buf);

    var chosen_chunk: u32 = 0;
    var chosen_narrow: u64 = min_arena.narrow;
    var chosen_wide: u64 = min_arena.wide;
    var chosen_cached: bool = min_arena.cached;
    var chosen_terms: ledger.RequestTerms = narrow_terms;

    if (!budget_too_small_refusal and early_refusal.* == null and target_ctx > 0) {
        for (cands) |rows| {
            const a = arenaBytesForChunk(env_ptr, config, kv_bits, vision_on, rows);
            const t = bills_ledger.ledgerTermsAt(config, kv_bits, rows).?;
            const need_beside = a.narrow +| a.wide +| conc *| t.at(target_ctx);
            if (need_beside <= room_before_arena and fixed_before_arena <= effective_budget) {
                chosen_chunk = rows;
                chosen_narrow = a.narrow;
                chosen_wide = a.wide;
                chosen_cached = a.cached;
                chosen_terms = t;
                break;
            }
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
    } else if (chosen_chunk == 0 or report.total_need_bytes > effective_budget) {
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
    opts: Options,
    kv_bits: u64,
    effective_budget: u64,
    chunk_bounds: settings_resolve.ChunkBounds,
    early_refusal: *?[]u8,
) !void {
    const conc: u64 = @max(1, report.max_concurrent);
    report.arena_source = .mlx_transient_reserve;
    const per_tok = bills_policy.sessionBytesPerToken(config, kv_bits);
    const fixed_req = bills_policy.slotRingBytes(config, kv_bits);
    report.kv_bytes_per_token = per_tok;
    report.request_fixed_bytes = fixed_req;
    report.request_points_bytes = 0;

    const base_weights = report.weights_and_slots_total_bytes;
    const sizer_chunk: u32 = bills_mlx.billedPrefillChunk(
        config,
        kv_bits,
        effective_budget,
        base_weights,
        bills_mlx.sizerCtxKvBytes(config, kv_bits),
        0,
        0,
    );
    const pick = bills_ledger.loadChunkWithin(chunk_bounds, sizer_chunk);
    var chosen_chunk: u32 = switch (pick) {
        .chunk => |c| c,
        .refused => 0,
    };
    const eval_chunk: u32 = if (chosen_chunk > 0) chosen_chunk else chunk_bounds.min;
    const transient = bills_mlx.prefillTransientReserve(config, kv_bits, eval_chunk);
    report.wide_arena_bytes = transient;
    report.arena_total_bytes = transient;
    report.model_bill_bytes = base_weights +| transient;

    const max_fits_raw = bills_mlx.memoryContextAtChunk(config, kv_bits, effective_budget, base_weights, eval_chunk);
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
/// Never opens Metal command queues, allocates GPU weight buffers, or calls MLX.
pub fn compute(
    allocator: std.mem.Allocator,
    io: std.Io,
    pack_dir: []const u8,
    opts: Options,
    machine: MachineProfile,
) !Report {
    const saved = ScopedGlobals.enter(machine);
    defer saved.restore();

    var abs_dir_owned: ?[]u8 = try resolvePackDir(allocator, io, pack_dir);
    errdefer if (abs_dir_owned) |d| allocator.free(d);
    const abs_dir = abs_dir_owned.?;

    var config = try model_parse.parseConfig(io, allocator, abs_dir);
    defer config.deinit(allocator);
    applyOptionGlobals(&config, opts, machine);

    // Open checkpoint headers in a single pass (zero weight I/O).
    var catalog = try CheckpointCatalog.openWithOptions(allocator, io, abs_dir, .{
        .tolerate_bad_index = true,
        .strict_file_bounds = opts.mtp_flag orelse true,
    });
    defer catalog.deinit();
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
    settings_resolve.resolveLoop(&config, arch_flags.supportsLoop(&config));
    load_settings.stampLoopAvailability(io, &config, abs_dir);

    // Resolve MTP / drafter, machine ceiling, budget, vision, and KV quant toggles.
    const mtp_choice = model_settings.MtpChoice.resolve(opts.mtp_flag, null, model_settings.default_mtp);
    const has_mtp_tensors = arch_memory_bill.hasMtpTensors(&config, &catalog);
    const mtp_on = mtp_choice.on and has_mtp_tensors and !arch_config.fact(&config, "no_mtp_head");
    const streamed_mtp_supported = if (streaming_layout) |lay| arch_admission.streamedMtpHead(&config, lay) else false;
    config.stream_mtp_head = mtp_on and streamed_mtp_supported;
    if (!mtp_on) server_state.configured_mtp = false;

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

    const given_mem_budget = streaming_budget.memoryBudgetTenthsToBytes(opts.memory_budget_tenths);
    if (opts.memory_budget_tenths > 0) config.expert_memory_budget_tenths = opts.memory_budget_tenths;
    const effective_budget: u64 = if (given_mem_budget > 0)
        @min(planning_ceiling, given_mem_budget)
    else
        planning_ceiling;

    const budget_source_str: []const u8 = if (given_mem_budget > 0)
        (if (given_mem_budget <= planning_ceiling) "--memory-budget-gb" else "--memory-budget-gb (capped by machine ceiling)")
    else if (opts.ssd_budget_bytes > 0)
        "--ssd-budget-gb"
    else
        "machine planning ceiling";

    // Vision default follows serve rules: on by default unless streaming without `vision_on_streamed`.
    const wants_stream_plan = streaming_layout != null and (opts.memory_budget_tenths > 0 or opts.ssd_budget_bytes > 0 or config.expertStreamingRequired());
    const vision_default = config.has_vision and (!wants_stream_plan or arch_config.fact(&config, "vision_on_streamed"));
    const vision_choice = model_settings.VisionChoice.resolve(opts.vision_flag, null, vision_default);
    const vision_on = config.has_vision and vision_choice.on;
    config.keeps_tower = vision_on;
    settings_resolve.resolveConcurrency(&config);

    const kv_cfg = bills_policy.configuredKvQuantFor(&config);
    const kv_bits = bills_policy.defaultKvBits(&config);
    const kv_name: []const u8 = if (arch_config.fact(&config, "own_kv_state")) "own" else kv_cfg.wireName();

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

    var early_refusal: ?[]u8 = try resolveEarlyRefusal(allocator, &config, opts, ceiling, report.window_tokens);
    errdefer if (early_refusal) |r| allocator.free(r);

    const budget_too_small_refusal = try planWeightsAndExperts(
        allocator,
        &report,
        &config,
        &catalog,
        streaming_layout,
        opts,
        effective_budget,
        wants_stream_plan,
        vision_on,
        mtp_on,
        streamed_mtp_supported,
        mtp_choice,
        &early_refusal,
    );

    settings_resolve.resolveConcurrency(&config);
    settings_resolve.resolvePrefixCache(&config);
    report.max_concurrent = @max(1, config.max_concurrent);

    report.weights_and_slots_total_bytes = report.weights_resident_total_bytes +| report.expert_cache_bytes +| report.expert_stream_scratch_bytes;
    report.host_restore_points_bytes = if (is_ledger) bills_policy.heldPointsBill(&config) else 0;
    report.vision_encode_bytes = if (vision_on) arch_media.largestImageEncodeBytes(&config) else 0;

    // Resolve chunk bounds (`--prefill-chunk-min` / `--prefill-chunk-max` or arch defaults).
    var bounds_buf: [256]u8 = undefined;
    const chunk_bounds: settings_resolve.ChunkBounds = switch (bills_ledger.prefillChunkBounds(&bounds_buf, &config)) {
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
            opts,
            kv_bits,
            effective_budget,
            chunk_bounds,
            &early_refusal,
        );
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
        if (r.vision_on) "on" else "off",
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

    try w.print("  arenas / scratch:     {s:>10}  ({s}", .{ fmtSize(&b1, r.arena_total_bytes), r.arena_source.label() });
    if (r.narrow_arena_bytes > 0) {
        try w.print(": narrow {s} + wide {s}", .{ fmtSize(&b1, r.narrow_arena_bytes), fmtSize(&b2, r.wide_arena_bytes) });
    }
    try w.print(")\n", .{});

    if (r.host_restore_points_bytes > 0) {
        try w.print("  host restore points:  {s:>10}\n", .{fmtSize(&b1, r.host_restore_points_bytes)});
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
    try w.writeAll("{");
    try w.print("\"pack\":{f}", .{json_text.Str{ .s = r.pack_path }});
    try w.print(",\"model_type\":{f}", .{json_text.Str{ .s = r.model_type }});
    try w.print(",\"engine\":{f}", .{json_text.Str{ .s = r.engine.name() }});
    try w.print(",\"kv_quant\":{f},\"kv_bits\":{d}", .{ json_text.Str{ .s = r.kv_quant_name }, r.kv_bits });
    try w.print(",\"vision\":{s},\"mtp\":{s},\"max_concurrent\":{d}", .{
        if (r.vision_on) "true" else "false",
        if (r.mtp_on) "true" else "false",
        r.max_concurrent,
    });
    try w.print(",\"shards\":{d},\"tensors\":{d},\"pack_disk_bytes\":{d}", .{ r.shard_count, r.tensor_count, r.pack_disk_bytes });

    try w.writeAll(",\"machine\":{");
    try w.print("\"gpu_arch\":{f}", .{json_text.Str{ .s = r.gpu_arch }});
    try w.print(",\"total_ram_bytes\":{d},\"working_set_bytes\":{d}", .{ r.total_ram_bytes, r.working_set_bytes });
    if (r.wired_limit_declared_bytes) |wl| {
        try w.print(",\"wired_limit_declared_bytes\":{d}", .{wl});
    } else {
        try w.writeAll(",\"wired_limit_declared_bytes\":null");
    }
    try w.print(",\"wired_margin_bytes\":{d},\"planning_ceiling_bytes\":{d},\"effective_budget_bytes\":{d},\"budget_source\":{f}", .{
        r.wired_margin_bytes,
        r.planning_ceiling_bytes,
        r.effective_budget_bytes,
        json_text.Str{ .s = r.budget_source },
    });
    try w.writeAll("}");

    try w.writeAll(",\"breakdown\":{");
    try w.print("\"resident_experts\":{s}", .{if (r.resident_experts) "true" else "false"});
    try w.print(",\"weights_trunk_bytes\":{d},\"weights_mtp_bytes\":{d},\"weights_vision_bytes\":{d},\"weights_extra_bytes\":{d},\"weights_resident_total_bytes\":{d}", .{
        r.weights_trunk_bytes,
        r.weights_mtp_bytes,
        r.weights_vision_bytes,
        r.weights_extra_bytes,
        r.weights_resident_total_bytes,
    });
    try w.print(",\"expert_all_bytes\":{d},\"expert_cache_bytes\":{d},\"expert_slots_per_layer\":{d},\"expert_total_per_layer\":{d},\"expert_stream_scratch_bytes\":{d},\"weights_and_slots_total_bytes\":{d}", .{
        r.expert_all_bytes,
        r.expert_cache_bytes,
        r.expert_slots_per_layer,
        r.expert_total_per_layer,
        r.expert_stream_scratch_bytes,
        r.weights_and_slots_total_bytes,
    });
    try w.print(",\"arena_source\":{f},\"narrow_arena_bytes\":{d},\"wide_arena_bytes\":{d},\"arena_total_bytes\":{d}", .{
        json_text.Str{ .s = r.arena_source.name() },
        r.narrow_arena_bytes,
        r.wide_arena_bytes,
        r.arena_total_bytes,
    });
    try w.print(",\"vision_encode_bytes\":{d},\"host_restore_points_bytes\":{d}", .{ r.vision_encode_bytes, r.host_restore_points_bytes });
    try w.print(",\"margin_bytes\":{d},\"margin_source\":{f}", .{ r.margin_bytes, json_text.Str{ .s = r.margin_source.label() } });
    try w.print(",\"request_fixed_bytes\":{d},\"request_points_bytes\":{d},\"kv_bytes_per_token\":{d},\"kv_per_request_bytes\":{d},\"kv_total_bytes\":{d}", .{
        r.request_fixed_bytes,
        r.request_points_bytes,
        r.kv_bytes_per_token,
        r.kv_per_request_bytes,
        r.kv_total_bytes,
    });
    try w.print(",\"model_bill_bytes\":{d},\"total_need_bytes\":{d}", .{ r.model_bill_bytes, r.total_need_bytes });
    try w.writeAll("}");

    try w.writeAll(",\"admission\":{");
    try w.print("\"fits\":{s},\"admitted_chunk_rows\":{d},\"chunk_min_rows\":{d},\"chunk_max_rows\":{d}", .{
        if (r.fits) "true" else "false",
        r.admitted_chunk_rows,
        r.chunk_min_rows,
        r.chunk_max_rows,
    });
    try w.print(",\"window_tokens\":{d},\"requested_context_tokens\":{d},\"max_fitting_context_tokens\":{d},\"effective_context_tokens\":{d}", .{
        r.window_tokens,
        r.requested_context_tokens,
        r.max_fitting_context_tokens,
        r.effective_context_tokens,
    });
    try w.print(",\"remaining_bytes\":{d},\"shortfall_bytes\":{d}", .{ r.remaining_bytes, r.shortfall_bytes });
    if (r.min_budget_tenths) |t| {
        try w.print(",\"min_budget_gb\":{d}.{d}", .{ t / 10, t % 10 });
    } else {
        try w.writeAll(",\"min_budget_gb\":null");
    }
    if (r.refusal_reason) |why| {
        try w.print(",\"refusal_reason\":{f}", .{json_text.Str{ .s = why }});
    } else {
        try w.writeAll(",\"refusal_reason\":null");
    }
    try w.writeAll("}}\n");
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
    try testing.expectEqual(error.BadValue, parseArgs(&.{ "/tmp/pack", "--prefill-chunk-max", "777" }).err.code);
    try testing.expectEqual(error.BadValue, parseArgs(&.{ "/tmp/pack", "--max-concurrent", "0" }).err.code);
    try testing.expectEqual(error.MissingValue, parseArgs(&.{ "/tmp/pack", "--prefix-cache-disk" }).err.code);
    try testing.expectEqual(error.BadValue, parseArgs(&.{ "/tmp/pack", "--prefix-cache-disk", "bogus" }).err.code);
    try testing.expectEqual(error.MissingValue, parseArgs(&.{ "/tmp/pack", "--prefix-cache-mem" }).err.code);
    try testing.expectEqual(error.BadValue, parseArgs(&.{ "/tmp/pack", "--prefix-cache-mem", "bogus" }).err.code);
    try testing.expectEqual(error.ConflictingFlags, parseArgs(&.{ "/tmp/pack", "--memory-budget-gb", "20", "--ssd-budget-gb", "16" }).err.code);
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
