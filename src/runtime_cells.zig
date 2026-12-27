//! Zero-tensor, zero-model, zero-arch process-wide runtime state cells owned by
//! `shared_cells.o` (`.shared_cells`).
//!
//! Keeps `shared_cells.o` strictly acyclic (`MaxSCC = 1`) and tensor/model/arch-free while
//! decentralizing all process-wide runtime/policy/settings/model/catalog/safetensors/gpu_mem
//! cells so `sushi`, `bento` (`sushi_unit = .link`), and `libsushi_engine.dylib` all link cleanly
//! without `shared_all.zig`.
const std = @import("std");
const shared_cell = @import("shared_cell.zig");
const kv_quant_config = @import("kv_quant_config.zig");
const prefix_policy = @import("prefix_policy.zig");
const loop_spec = @import("loop_spec.zig");
const flag_value = @import("flag_value.zig");
const kv_offload_types = @import("kv_offload/types.zig");
const expert_cache_bias = @import("expert_cache_bias.zig");
const mtp_lookup = @import("mtp_lookup.zig");

// ── arch/flags.zig ──
pub const ArchFlagsRefusalBufs = struct {
    mtp_depth: [192]u8 = undefined,
    loop: [192]u8 = undefined,
};
pub const arch_flags_refusal_bufs_tls = shared_cell.SharedThreadLocalOwned(.shared_cells, ArchFlagsRefusalBufs, "arch_flags_refusal_bufs", .{});

// ── arch/handle.zig ──
pub const ArchHandleState = struct {
    where_buf: [48]u8 = undefined,
    recordings: ?*anyopaque = null,
};
pub const arch_handle_state_cell = shared_cell.SharedOwned(.shared_cells, ArchHandleState, "arch_handle_state", .{});

// ── billing/machine.zig ──
pub const BillingMachineState = struct {
    transfer_bytes: std.atomic.Value(u64) = .init(0),
    wired_limit_bytes_cached: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    wired_limit_read: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    bill_margin_override: ?u64 = null,
    static_ceiling_override: ?u64 = null,
};
pub const billing_machine_state_cell = shared_cell.SharedOwned(.shared_cells, BillingMachineState, "billing_machine_state", .{});

// ── billing/ledger_plan.zig ──
pub const BillingLedgerPlanState = struct {
    per_request_chunk_override: ?bool = null,
    adaptive_chunk_override: ?bool = null,
    context_bills_priced: std.atomic.Value(u64) = .init(0),
};
pub const billing_ledger_plan_state_cell = shared_cell.SharedOwned(.shared_cells, BillingLedgerPlanState, "billing_ledger_plan_state", .{});

// ── mtp_depth_bounds.zig ──
pub const MtpDepthBounds = struct {
    min: u32 = 1,
    /// 0 = no flag: the planner's own cap (cost profile, per-silicon row) applies.
    max: u32 = 0,
    /// `--mtp-lookup-max-depth`: prompt-lookup copy-round cap, independent of the MTP head's `max` (`0` = follow `max`).
    lookup_max: u32 = 0,

    /// The one depth every round drafts when both flags name it.
    pub fn pinned(self: MtpDepthBounds) ?u32 {
        return if (self.max != 0 and self.min == self.max) self.min else null;
    }

    pub fn explicit(self: MtpDepthBounds) bool {
        return self.min != 1 or self.max != 0;
    }

    /// Whether the EV controller still picks the depth: a pinned depth leaves it nothing to choose.
    pub fn adaptive(self: MtpDepthBounds, enabled: bool) bool {
        return enabled and self.pinned() == null;
    }
};
pub const MtpDepthBoundsState = struct {
    active: MtpDepthBounds = .{},
};
pub const mtp_depth_bounds_state_cell = shared_cell.SharedOwned(.shared_cells, MtpDepthBoundsState, "mtp_depth_bounds_state", .{});

// ── settings_resolve.zig ──
pub const SettingsResolveLaunch = struct {
    /// `--prefill-chunk-max` / `--prefill-chunk-min`: the rows every model's prefill chunk is chosen within.
    prefill_chunk_max: ?u32 = null,
    prefill_chunk_min: ?u32 = null,
};
pub const SettingsResolveState = struct {
    launch: SettingsResolveLaunch = .{},
};
pub const settings_resolve_state_cell = shared_cell.SharedOwned(.shared_cells, SettingsResolveState, "settings_resolve_state", .{});

// ── model_settings.zig ──
pub const SsdPrefetchMode = union(enum) { pct: u8, auto };

pub const LaunchLock = struct {
    set: bool = false,
    buf: [std.fs.max_path_bytes]u8 = undefined,
    len: u16 = 0,

    pub fn pin(self: *LaunchLock, comptime fmt: []const u8, args: anytype) void {
        self.set = true;
        var w: std.Io.Writer = .fixed(&self.buf);
        w.print(fmt, args) catch {};
        self.len = @intCast(w.end);
    }

    pub fn text(self: *const LaunchLock) []const u8 {
        return self.buf[0..self.len];
    }
};

/// Exact names of `settings_schema.model_keys` (comptime-asserted equal in `model_settings.zig`).
pub const model_settings_model_key_names = [_][]const u8{
    "ctx_size",
    "kv_quant",
    "mtp",
    "memory_budget_gb",
    "weight_budget_gb",
    "ssd_budget_gb",
    "engram_cache_rows",
    "engram_resident_scales",
    "ssd_prefetch",
    "preserve_thinking",
    "vision",
    "vision_dynamic",
    "max_tokens",
    "temperature",
    "top_p",
    "top_k",
    "yarn_factor",
    "expert_cache_bias",
    "prefill_chunk_max",
    "prefill_chunk_min",
    "max_concurrent",
    "max_kv_tokens",
    "prefix_cache_disk_gb",
    "prefix_cache_mem_gb",
    "loop",
    "loop_depth",
    "loop_cd_omega",
    "loop_cd_ref",
    "loop_exit_cos",
};

pub const ModelSettingsLaunchLocks = struct {
    models: [model_settings_model_key_names.len]LaunchLock = @splat(.{}),
    models_dir: LaunchLock = .{},
    prefix_cache_disk_gb: LaunchLock = .{},
    prefix_cache_mem_gb: LaunchLock = .{},
    update_check: LaunchLock = .{},
    pack_update_check: LaunchLock = .{},
    skip_mem_preflight: LaunchLock = .{},
    port: LaunchLock = .{},
    mcp_port: LaunchLock = .{},
    wired_margin_gib: LaunchLock = .{},
    continue_after_thought: LaunchLock = .{},
    max_concurrent: LaunchLock = .{},
    hf_cache: LaunchLock = .{},
    ban_script: LaunchLock = .{},
    kv_offload: LaunchLock = .{},
    kv_offload_dir: LaunchLock = .{},
    fast_model: LaunchLock = .{},
    mcp_root: LaunchLock = .{},
    vision_dynamic: LaunchLock = .{},

    pub fn model(self: *const ModelSettingsLaunchLocks, name: []const u8) ?*const LaunchLock {
        for (model_settings_model_key_names, 0..) |k, i| if (std.mem.eql(u8, k, name)) return &self.models[i];
        return null;
    }

    pub fn modelMut(self: *ModelSettingsLaunchLocks, comptime name: []const u8) *LaunchLock {
        const idx = comptime blk: {
            for (model_settings_model_key_names, 0..) |k, i| if (std.mem.eql(u8, k, name)) break :blk i;
            @compileError("unknown model_settings key: " ++ name);
        };
        return &self.models[idx];
    }
};

pub const ModelSettingsState = struct {
    expert_cache_bias_flag: ?expert_cache_bias.ExpertCacheBias = null,
    /// `--preserve-thinking on|off`; null = not given.
    preserve_thinking_flag: ?bool = null,
    /// `--vision` (true) / `--no-vision` (false); null = neither given.
    vision_flag: ?bool = null,
    /// `--vision-dynamic` (true) / `--no-vision-dynamic` (false); null = neither given.
    vision_dynamic_flag: ?bool = null,
    write_mu: std.Io.Mutex = .init,
    launch_locks: ModelSettingsLaunchLocks = .{},
};
pub const model_settings_state_cell = shared_cell.SharedOwned(.shared_cells, ModelSettingsState, "model_settings_state", .{});

// ── runtime_state.zig ──
pub const DEFAULT_DISK_WRITER_PERMIT_BYTES: u64 = 1024 * 1024 * 1024;
pub const SSM_CHECKPOINT_STRIDE_DEFAULT: u32 = 256;
pub const default_thinking_watchdog_chars: usize = 64_000;
pub const prefill_decode_share_default: f32 = 0.25;
pub const no_server_cache_file: u32 = std.math.maxInt(u32);
pub const no_max_concurrent_file: u32 = std.math.maxInt(u32);
pub const no_ban_script_file: u8 = std.math.maxInt(u8);
pub const no_kv_offload_file: u8 = std.math.maxInt(u8);
pub const no_wired_margin_file: u32 = std.math.maxInt(u32);

pub const ServerConfig = struct {
    /// Starts an embedded client only after this process owns its listening socket.
    on_ready: ?*const fn (u16) anyerror!std.Thread = null,
    /// Starts a client that submits to the scheduler directly, once the model is loaded and the context is
    /// pinned. The server binds no socket; the client ends the run with `requestShutdown`.
    embedded_client: ?*const fn () anyerror!std.Thread = null,
    /// Serving inside a host process (the engine dylib): its SIGINT and SIGTERM stay the host's.
    hosted: bool = false,
    /// A test build's cold loads skip the served warm sweep (`cooler_warm.warmServed`); a release build ignores it.
    test_skip_warm: bool = false,
    /// Maximum context size (0 = unlimited). `--ctx-size N`.
    max_context_size: u32 = 0,
    /// Request timeout in seconds (0 = no timeout). `--timeout N`.
    request_timeout_sec: u32 = 300,
    /// Defaults for sampling fields the request OMITS, set by `--temp` / `--top-p` / `--top-k` in serve mode.
    default_temperature: ?f32 = null,
    default_top_p: ?f32 = null,
    default_top_k: ?u32 = null,
    /// Default `max_tokens` for a request that omits the field (`--max-tokens N` in serve mode).
    default_max_tokens: u32 = 0,
    /// `--mtp`: force the native MTP head ON for MoE targets too.
    default_force_mtp: bool = false,
};

pub const LiveSchedulerLaunch = struct {
    mtp: ?bool = null,
    kv_quant: ?kv_quant_config.KVQuantConfig = null,
    io: std.Io = undefined,
};

pub const RuntimeState = struct {
    shutdown_requested: std.atomic.Value(bool) align(std.atomic.cache_line) = .init(false),
    shutdown_wake_state: std.atomic.Value(u8) = .init(0),
    shutdown_wake_read: std.atomic.Value(std.posix.fd_t) = .init(-1),
    shutdown_wake_write: std.atomic.Value(std.posix.fd_t) = .init(-1),
    adaptive_tp: bool = false,
    tp_reconnect_ms_flag: ?u32 = null,
    server_config: ServerConfig = .{},
    configured_mtp: ?bool = null,
    configured_kv_quant: ?kv_quant_config.KVQuantConfig = null,
    live_scheduler_launch_fn: ?*const fn (*LiveSchedulerLaunch) callconv(.c) bool = null,
    pack_watch_fn: ?*const fn ([*]const u8, usize) callconv(.c) void = null,
    other_ready_arena_fn: ?*const fn (*const anyopaque) callconv(.c) bool = null,
    off_ledger_resident_bytes_fn: ?*const fn () callconv(.c) u64 = null,
    loop_flag: loop_spec.LoopSpec = .{},
    prefix_cache_disk_flag: ?prefix_policy.DiskCacheAsk = null,
    prefix_cache_mem_flag: ?prefix_policy.RamCacheAsk = null,
    server_disk_cache_gb: std.atomic.Value(u32) = .init(no_server_cache_file),
    server_ram_cache_tenths: std.atomic.Value(u32) = .init(no_server_cache_file),
    disk_writer_permit_bytes: u64 = DEFAULT_DISK_WRITER_PERMIT_BYTES,
    ssm_checkpoint_stride: u32 = SSM_CHECKPOINT_STRIDE_DEFAULT,
    ssm_checkpoint_max: u32 = 16,
    max_concurrent: u32 = 1,
    max_concurrent_flag: ?u32 = null,
    max_concurrent_file: std.atomic.Value(u32) = .init(no_max_concurrent_file),
    ban_script_flag_raw: ?u8 = null,
    ban_script_file: std.atomic.Value(u8) = .init(no_ban_script_file),
    kv_offload_flag: ?kv_offload_types.Mode = null,
    kv_offload_dir_flag: ?[]const u8 = null,
    kv_offload_file: std.atomic.Value(u8) = .init(no_kv_offload_file),
    kv_offload_dir_mu: std.Io.Mutex = .init,
    kv_offload_dir_buf: [std.fs.max_path_bytes]u8 = undefined,
    kv_offload_dir_len: usize = 0,
    wired_margin_flag_bytes: ?u64 = null,
    wired_margin_file_gib: std.atomic.Value(u32) = .init(no_wired_margin_file),
    skip_mem_preflight: std.atomic.Value(bool) = .init(false),
    prefill_decode_share: f32 = prefill_decode_share_default,
    prefill_decode_share_explicit: bool = false,
    thinking_watchdog_chars: std.atomic.Value(usize) = .init(default_thinking_watchdog_chars),
    /// Bumped every time a model becomes `.ready`; readers compare against the value they last acted on.
    model_load_generation: std.atomic.Value(u64) = .init(0),
};
pub const runtime_state_cell = shared_cell.SharedOwned(.shared_cells, RuntimeState, "runtime_state", .{});

// ── model.zig ──
pub const ModelState = struct {
    qwen_gdn_f32: bool = true,
    drop_expert: u16 = 0,
    ssd_prefetch: ?SsdPrefetchMode = null,
    engram_flags: flag_value.TableCacheFlags = .{},
    import_min_bytes: usize = 1 << 20,
    owned_bytes: std.atomic.Value(u64) = .init(0),
    refused_imports: std.atomic.Value(u64) = .init(0),
};
pub const model_state_cell = shared_cell.SharedOwned(.shared_cells, ModelState, "model_globals", .{});

// ── model_weights.zig ──
pub const WeightSpanRaw = struct {
    lo: usize,
    hi: usize,
    region: *anyopaque,
};
pub const WeightGlobals = struct {
    narrowed_1d: std.atomic.Value(usize) = .init(0),
    span_mu: std.c.pthread_mutex_t = .{},
    spans: std.ArrayList(WeightSpanRaw) = .empty,
    bg_pin_mu: std.c.pthread_mutex_t = .{},
    bg_pin_thread: ?std.Thread = null,
    bg_pin_running: bool = false,
    bg_pin_rescan: bool = false,
    bg_pin_stop: std.atomic.Value(bool) = .init(false),
};
pub const model_weights_state_cell = shared_cell.SharedOwned(.shared_cells, WeightGlobals, "model_weights_state", .{});

// ── kv_cache.zig ──
pub const kv_cache_cap_buf_grows_cell = shared_cell.SharedOwned(.shared_cells, usize, "kv_cache_cap_buf_grows", 0);

// ── ssm_cache.zig ──
pub const ssm_cache_member_gen_cell = prefix_policy.ssm_cache_member_gen_cell;

// ── spec/decode_state.zig ──
pub const spec_decode_tick_ubench_left_cell = shared_cell.SharedOwned(.shared_cells, ?u32, "spec_decode_tick_ubench_left", null);

// ── transient_peak.zig ──
pub const TransientPeakState = struct {
    enabled_cache: ?bool = null,
    depth: u32 = 0,
    in_use_at_begin: usize = 0,
    held_at_begin: usize = 0,
};
pub const transient_peak_state_cell = shared_cell.SharedOwned(.shared_cells, TransientPeakState, "transient_peak_state", .{});

// ── checkpoint_catalog.zig ──
pub const CheckpointCatalogState = struct {
    open_count: std.atomic.Value(u64) = .init(0),
    shard_parse_count: std.atomic.Value(u64) = .init(0),
};
pub const checkpoint_catalog_state_cell = shared_cell.SharedOwned(.shared_cells, CheckpointCatalogState, "checkpoint_catalog_state", .{});
pub const checkpoint_catalog_active_tls = shared_cell.SharedThreadLocalOwned(.shared_cells, ?*const anyopaque, "checkpoint_catalog_active", null);

// ── safetensors.zig ──
pub const SafetensorsState = struct {
    eval_count: std.atomic.Value(u64) = .init(0),
};
pub const safetensors_state_cell = shared_cell.SharedOwned(.shared_cells, SafetensorsState, "safetensors_state", .{});

// ── gpu_mem.zig ──
pub const GpuMemState = struct {
    active_bytes_override: ?usize = null,
    cache_bytes_override: ?usize = null,
    engine_free_override: ?usize = null,
    working_set_at_start: std.atomic.Value(u64) = .init(0),
    gpu_floor_bytes: std.atomic.Value(u64) = .init(0),
    lent_total: std.atomic.Value(u64) align(std.atomic.cache_line) = .init(0),
};
pub const gpu_mem_state_cell = shared_cell.SharedOwned(.shared_cells, GpuMemState, "gpu_mem_state", .{});

// ── vision_common_types.zig ──
pub const VisionCommonState = struct {
    vision_bf16: bool = false,
};
pub const vision_common_state_cell = shared_cell.SharedOwned(.shared_cells, VisionCommonState, "vision_common_state", .{});

// ── generate.zig ──
pub const GenerateState = struct {
    /// `--no-mtp-lookup`: no prompt-lookup drafts in MTP rounds.
    mtp_lookup_disabled: bool = false,
    /// `--max-mtp-ctx N`: MTP stays off past N context tokens (0 = unlimited). Read by the HTTP
    /// admission gate and by `nextMtp` per round (`mtp.mtpCtxWithinLimit`).
    max_mtp_ctx: u32 = 0,
    /// In tests, the most MLX held as a prefill's chunk starts: the cache and the state the forward carries in, none of a
    /// forward's transient.
    held_between_chunks_for_test: usize = 0,
};
pub const generate_state_cell = shared_cell.SharedOwned(.shared_cells, GenerateState, "generate_state", .{});

// ── lookup_spec.zig ──
pub const lookup_max_rows: usize = 16;
pub const lookup_edges = [_]u32{ 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16, 20, 24, 32, 48, 64 };
pub const lookup_nb: usize = lookup_edges.len;
pub const lookup_sentinel: u32 = std.math.maxInt(u32);
pub const lookup_prior_q = [2][lookup_nb]f32{
    .{ 0.72, 0.75, 0.68, 0.74, 0.79, 0.82, 0.85, 0.87, 0.89, 0.91, 0.93, 0.94, 0.95, 0.96, 0.97, 0.98, 0.985 },
    .{ 0.60, 0.66, 0.58, 0.65, 0.71, 0.75, 0.79, 0.82, 0.85, 0.88, 0.90, 0.92, 0.93, 0.95, 0.96, 0.97, 0.98 },
};
pub const lookup_prior_weight: f32 = 4.0;

pub const LookupParams = struct {
    min_match: u32 = 4,
    width_cap: u32 = 8,
    max_draft: u32 = 7,
    margin: f32 = 0.02,
    global_tokens: usize = 0,
    log_every: u32 = 256,
    hsa_spec: bool = true,
};

pub const LookupTally = struct {
    rounds: u64 = 0,
    drafted_rounds: u64 = 0,
    global_rounds: u64 = 0,
    drafted: u64 = 0,
    accepted: u64 = 0,
    tokens: u64 = 0,
    ms: f64 = 0,
    rows_hist: [lookup_max_rows + 1]u32 = @splat(0),
};

pub const LookupTriEntry = struct {
    key_hi: u64 = 0,
    tok1: u32 = lookup_sentinel,
    tok2: u32 = lookup_sentinel,
    cnt1: u16 = 0,
    cnt2: u16 = 0,
};

pub const LookupGlobalIndex = struct {
    toks: std.ArrayList(u32) = .empty,
    prev: std.ArrayList(u32) = .empty,
    next: mtp_lookup.Table = .{},

    pub const alloc = std.heap.page_allocator;
    const ngram: usize = mtp_lookup.NGRAM;
    const none: u32 = std.math.maxInt(u32);

    pub fn sameGram(toks: []const u32, p: usize, a: u32, b: u32, c: u32, d: u32) bool {
        return p >= ngram and p <= toks.len and toks[p - ngram] == a and toks[p - ngram + 1] == b and
            toks[p - ngram + 2] == c and toks[p - ngram + 3] == d;
    }

    pub fn lookup(self: *const LookupGlobalIndex, a: u32, b: u32, c: u32, d: u32) ?u32 {
        if (self.next.keys.len == 0) return null;
        const h = mtp_lookup.Table.hash4(a, b, c, d);
        var i = self.next.probeStart(h);
        while (true) : (i = self.next.nextSlot(i)) {
            const k = self.next.keys[i];
            if (k == 0) return null;
            if (k != h) continue;
            const p = self.next.vals[i];
            if (sameGram(self.toks.items, p, a, b, c, d)) return p;
        }
    }

    pub fn append(self: *LookupGlobalIndex, ids: []const u32) !void {
        const new_total = self.toks.items.len + ids.len;
        try self.toks.ensureUnusedCapacity(alloc, ids.len);
        try self.prev.ensureTotalCapacity(alloc, new_total);
        try self.next.ensureUnusedCapacity(alloc, ids.len);
        for (ids) |id| {
            self.toks.appendAssumeCapacity(id);
            const n = self.toks.items.len;
            self.prev.items.len = n;
            self.prev.items[n - 1] = none;
            if (n <= ngram or id == lookup_sentinel) continue;
            const toks = self.toks.items;
            const a = toks[n - 1 - ngram];
            const b = toks[n - ngram];
            const c = toks[n - ngram + 1];
            const d = toks[n - ngram + 2];
            if (a == lookup_sentinel or b == lookup_sentinel or c == lookup_sentinel or d == lookup_sentinel) continue;
            const h = mtp_lookup.Table.hash4(a, b, c, d);
            const pos = n - 1;
            var slot = self.next.probeStart(h);
            while (true) : (slot = self.next.nextSlot(slot)) {
                const k = self.next.keys[slot];
                if (k == h) {
                    const old = self.next.vals[slot];
                    if (sameGram(toks, old, a, b, c, d)) {
                        self.prev.items[pos] = old;
                        self.next.vals[slot] = @intCast(pos);
                        break;
                    }
                } else if (k == 0) {
                    self.next.keys[slot] = h;
                    self.next.vals[slot] = @intCast(pos);
                    self.next.len += 1;
                    break;
                }
            }
        }
    }

    pub fn trimToFit(self: *LookupGlobalIndex, incoming: usize, cap: usize) !void {
        while (self.toks.items.len + incoming > cap) {
            const n = self.toks.items.len;
            if (n == 0) return;
            const need_drop = self.toks.items.len + incoming - cap;
            const drop = @max(n / 2, @min(n, need_drop));
            if (drop >= n) {
                self.toks.items.len = 0;
                self.prev.items.len = 0;
                self.next.clearRetainingCapacity();
                return;
            }
            const kept = try alloc.dupe(u32, self.toks.items[drop..n]);
            defer alloc.free(kept);
            self.toks.items.len = 0;
            self.prev.items.len = 0;
            self.next.clearRetainingCapacity();
            try self.append(kept);
        }
    }

    pub fn deinit(self: *LookupGlobalIndex) void {
        self.toks.deinit(alloc);
        self.prev.deinit(alloc);
        self.next.deinit(alloc);
        self.* = .{};
    }
};

fn lookupInitCounts(comptime hits: bool) [2][lookup_nb]f32 {
    var out: [2][lookup_nb]f32 = undefined;
    for (0..2) |s| for (0..lookup_nb) |b| {
        out[s][b] = if (hits) lookup_prior_q[s][b] * lookup_prior_weight else lookup_prior_weight;
    };
    return out;
}

pub const CrossReqSuffixRing = struct {
    pub const max_entries: usize = 16;
    pub const max_entry_tokens: usize = 8192;
    pub const max_total_tokens: usize = 65536;
    pub const min_entry_tokens: usize = 16;
    pub const alloc = std.heap.page_allocator;

    const Entry = struct {
        tokens: []u32 = &.{},
        hash: u64 = 0,
    };

    entries: [max_entries]Entry = @splat(.{}),
    count: usize = 0,
    total_tokens: usize = 0,

    fn hashTokens(tokens: []const u32) u64 {
        var h: u64 = 0xcbf29ce484222325;
        for (tokens) |t| {
            h ^= @as(u64, t);
            h *%= 0x100000001b3;
        }
        return h;
    }

    pub fn publish(self: *CrossReqSuffixRing, raw: []const u32) void {
        if (raw.len < min_entry_tokens) return;
        const slice = if (raw.len > max_entry_tokens) raw[raw.len - max_entry_tokens ..] else raw;
        const h = hashTokens(slice);
        // Dedup exact matches and bump to newest (LRU tail).
        for (0..self.count) |i| {
            if (self.entries[i].hash == h and std.mem.eql(u32, self.entries[i].tokens, slice)) {
                if (i + 1 < self.count) {
                    const hit = self.entries[i];
                    std.mem.copyForwards(Entry, self.entries[i .. self.count - 1], self.entries[i + 1 .. self.count]);
                    self.entries[self.count - 1] = hit;
                }
                return;
            }
        }
        const duped = alloc.dupe(u32, slice) catch return;
        while (self.count > 0 and (self.count >= max_entries or self.total_tokens + duped.len > max_total_tokens)) {
            const oldest = self.entries[0];
            self.total_tokens -= oldest.tokens.len;
            alloc.free(oldest.tokens);
            std.mem.copyForwards(Entry, self.entries[0 .. self.count - 1], self.entries[1..self.count]);
            self.count -= 1;
            self.entries[self.count] = .{};
        }
        self.entries[self.count] = .{ .tokens = duped, .hash = h };
        self.count += 1;
        self.total_tokens += duped.len;
    }

    pub fn snapshot(self: *const CrossReqSuffixRing, allocator: std.mem.Allocator) !?[]u32 {
        if (self.count == 0 or self.total_tokens == 0) return null;
        const total_len = self.total_tokens + (self.count - 1);
        const out = try allocator.alloc(u32, total_len);
        var off: usize = 0;
        for (0..self.count) |i| {
            if (i > 0) {
                out[off] = lookup_sentinel;
                off += 1;
            }
            const t = self.entries[i].tokens;
            @memcpy(out[off .. off + t.len], t);
            off += t.len;
        }
        return out;
    }

    pub fn deinit(self: *CrossReqSuffixRing) void {
        for (0..self.count) |i| {
            if (self.entries[i].tokens.len > 0) alloc.free(self.entries[i].tokens);
            self.entries[i] = .{};
        }
        self.count = 0;
        self.total_tokens = 0;
    }
};

pub const LookupSpecShared = struct {
    requested_override: ?bool = null,
    params_inited: std.atomic.Value(bool) = .init(false),
    params_val: LookupParams = .{},
    lock: std.atomic.Mutex = .unlocked,
    hit: [2][lookup_nb]f32 = lookupInitCounts(true),
    tot: [2][lookup_nb]f32 = lookupInitCounts(false),
    ms: [lookup_max_rows + 1]f32 = @splat(0),
    window: LookupTally = .{},
    total: LookupTally = .{},
    index: LookupGlobalIndex = .{},
    tri: ?[][2]LookupTriEntry = null,
    index_failed: bool = false,
    cross_req_inited: std.atomic.Value(bool) = .init(false),
    cross_req_on: bool = false,
    cross_req_lock: std.atomic.Mutex = .unlocked,
    cross_req_ring: CrossReqSuffixRing = .{},
};
pub const lookup_spec_state_cell = shared_cell.SharedOwned(.shared_cells, LookupSpecShared, "lookup_spec_state", .{});

pub const cells = .{
    arch_flags_refusal_bufs_tls,
    arch_handle_state_cell,
    billing_machine_state_cell,
    billing_ledger_plan_state_cell,
    mtp_depth_bounds_state_cell,
    settings_resolve_state_cell,
    model_settings_state_cell,
    runtime_state_cell,
    model_state_cell,
    model_weights_state_cell,
    kv_cache_cap_buf_grows_cell,
    ssm_cache_member_gen_cell,
    spec_decode_tick_ubench_left_cell,
    transient_peak_state_cell,
    checkpoint_catalog_state_cell,
    checkpoint_catalog_active_tls,
    safetensors_state_cell,
    gpu_mem_state_cell,
    vision_common_state_cell,
    generate_state_cell,
    lookup_spec_state_cell,
};
